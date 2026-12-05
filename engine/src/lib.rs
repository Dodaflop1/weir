//! Run compiled [Weir](https://github.com/Dodaflop1/weir) signals from Rust.
//!
//! Signals are written and compiled in Python, which checks units and
//! lookahead, and saved with `signal.save("name.weir-ir")`. That file (IR 7
//! text, which names every input and output) loads here with
//! [`Program::load`] as a [`Program`];
//! a [`Stream`] runs it one tick at a time for live trading, and
//! [`Program::backtest`] runs it over whole columns. Both produce the same
//! bits, and the same bits as Weir's Python reference engine.
//!
//! ```
//! use weir_signals::Program;
//!
//! // `close - lag(close, 1)`, as `change.save(path)` writes it in Python
//! let ir = "weir-ir 7\nsignal change\ninput 0 close Price\noutput 0 value Price\n\
//!           inputs 1\nnodes 3\ninput 0 1 0.0\nlag 1 0 1 1.0\nsub 2 0 1 0\noutput 2\n";
//! let program = Program::from_ir(ir)?;  // or Program::load("change.weir-ir")?
//! assert_eq!(program.input_index("close"), Some(0));
//! let mut stream = program.stream();
//! assert!(stream.update(&[100.0])?.is_nan());
//! assert_eq!(stream.update(&[101.5])?, 1.5);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! Inputs are positional slices of `f64`, in the order [`Program::inputs`]
//! lists them. Timestamps are integer microseconds since the Unix epoch, held
//! in an `f64`. A NaN *value* is data and flows through the kernels; a call
//! the program can't accept (a wrong input count, a timestamp older than the
//! last one) is a [`TickError`] and leaves the stream untouched.
#![warn(missing_docs)]

mod batch;
mod broker;
mod ir;
mod kernels;
mod stream;

use std::fmt;
use std::path::Path;
use std::sync::Arc;

/// An immutable, validated program. Cheap to clone and share between threads.
#[derive(Clone, Debug)]
pub struct Program {
    inner: Arc<Inner>,
}

#[derive(Debug)]
struct Inner {
    ir: ir::Ir,
    inputs: Vec<InputSpec>,
    outputs: Vec<OutputSpec>,
    /// Indices of the timestamp inputs, ascending.
    time_inputs: Vec<usize>,
}

/// One input of a [`Program`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputSpec {
    name: String,
    unit: String,
    is_time: bool,
    tick: Option<(u64, u64)>,
}

impl InputSpec {
    /// The input's name. IR 1–6 files don't name inputs, so they are `x0`, `x1`, ….
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The unit's name as text, e.g. `"Price"`; empty when the IR doesn't declare it (IR 1–6).
    pub fn unit(&self) -> &str {
        &self.unit
    }

    /// Whether this input is a timestamp, which must never go backwards.
    pub fn is_time(&self) -> bool {
        self.is_time
    }

    /// For a fixed-point price input (`Price(tick=...)` in Python), its tick
    /// size as a fraction `(p, q)`, e.g. `(1, 100)` for 0.01. Such an input
    /// takes **whole tick counts**, not prices: feed `price * q / p`, rounded
    /// to the nearest integer. `None` for every other input, and in IR 1–6.
    pub fn tick(&self) -> Option<(u64, u64)> {
        self.tick
    }
}

/// One output of a [`Program`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputSpec {
    name: String,
    unit: String,
}

impl OutputSpec {
    /// The output's name. IR 1–6 files don't name outputs, so they are `y0`, `y1`, ….
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The unit's name as text; empty when the IR doesn't declare it (IR 1–6).
    pub fn unit(&self) -> &str {
        &self.unit
    }

    /// Whether this output is a timestamp. Always false for IR 1–6.
    pub fn is_time(&self) -> bool {
        false
    }
}

/// Fixed-point results that fell outside ±2^53 ticks during a run. Each one
/// is NaN in the output; the run itself succeeds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Overflows {
    /// How many results overflowed.
    pub count: u64,
    /// The first row with an overflow, if any.
    pub first_row: Option<usize>,
}

impl Program {
    /// Parse IR text: a file saved by Python's `signal.save(path)` (IR 7), or
    /// the text of `signal.ir.to_text()` (IR 1–6).
    ///
    /// IR 7 names every input and output and declares which inputs are
    /// timestamps. IR 1–6 has none of that: its inputs are called `x0`, `x1`,
    /// …, its outputs `y0`, `y1`, …, and no timestamp is checked unless you
    /// mark it with [`Program::with_time_inputs`]. Prefer IR 7 files.
    ///
    /// Never panics: any text gives either a program or a [`LoadError`].
    pub fn from_ir(text: &str) -> Result<Program, LoadError> {
        let ir = ir::parse(text).map_err(|e| match e {
            ir::ParseOutcome::Version(found, writer) => {
                LoadError::UnsupportedVersion { found, min: ir::MIN_VERSION, max: ir::MAX_VERSION, writer }
            }
            ir::ParseOutcome::NeedsPython(line, feature) => LoadError::NeedsPython { line, feature },
            ir::ParseOutcome::Parse(e) => match e.unsupported {
                Some(op) => LoadError::Unsupported { line: e.line, op },
                None => LoadError::Parse { line: e.line, message: e.message },
            },
        })?;
        let (inputs, outputs): (Vec<InputSpec>, Vec<OutputSpec>) = match &ir.decls {
            Some(d) => (
                d.inputs.iter()
                    .map(|i| InputSpec { name: i.name.clone(), unit: i.unit.clone(), is_time: i.time, tick: i.tick })
                    .collect(),
                d.outputs.iter().map(|o| OutputSpec { name: o.name.clone(), unit: o.unit.clone() }).collect(),
            ),
            None => (
                (0..ir.n_inputs)
                    .map(|i| InputSpec { name: format!("x{i}"), unit: String::new(), is_time: false, tick: None })
                    .collect(),
                (0..ir.outputs.len()).map(|j| OutputSpec { name: format!("y{j}"), unit: String::new() }).collect(),
            ),
        };
        let time_inputs = inputs.iter().enumerate().filter(|(_, s)| s.is_time).map(|(i, _)| i).collect();
        Ok(Program { inner: Arc::new(Inner { ir, inputs, outputs, time_inputs }) })
    }

    /// Parse IR from bytes, e.g. a file read by the caller. Bytes that are not
    /// UTF-8 text are a [`LoadError::Parse`] on the line where they occur.
    pub fn from_bytes(bytes: &[u8]) -> Result<Program, LoadError> {
        match std::str::from_utf8(bytes) {
            Ok(text) => Program::from_ir(text),
            Err(e) => {
                let at = e.valid_up_to();
                let line = 1 + bytes[..at].iter().filter(|&&b| b == b'\n').count();
                Err(LoadError::Parse { line, message: format!("not UTF-8 text (byte {at})") })
            }
        }
    }

    /// Read and parse an IR file, usually one saved by Python's
    /// `signal.save(path)`. See [`Program::from_ir`].
    pub fn load(path: impl AsRef<Path>) -> Result<Program, LoadError> {
        Program::from_bytes(&std::fs::read(path).map_err(LoadError::Io)?)
    }

    /// The same program with the given inputs marked as timestamps, replacing
    /// any earlier marks. A stream then rejects a tick whose timestamp is
    /// older than the last one it accepted, before any kernel runs.
    ///
    /// IR 1–6 files don't say which inputs are timestamps, so a caller that
    /// knows declares them here; Weir's Python package does this for you.
    /// IR 7 files declare them, so they need no call to this.
    pub fn with_time_inputs(&self, inputs: &[usize]) -> Result<Program, LoadError> {
        let n = self.inner.inputs.len();
        if let Some(&index) = inputs.iter().find(|&&i| i >= n) {
            return Err(LoadError::NoSuchInput { index, inputs: n });
        }
        let mut specs = self.inner.inputs.clone();
        for (i, spec) in specs.iter_mut().enumerate() {
            spec.is_time = inputs.contains(&i);
        }
        let time_inputs = (0..n).filter(|i| inputs.contains(i)).collect();
        Ok(Program {
            inner: Arc::new(Inner {
                ir: self.inner.ir.clone(),
                inputs: specs,
                outputs: self.inner.outputs.clone(),
                time_inputs,
            }),
        })
    }

    /// The inputs, in the order `update` and `backtest` take them.
    pub fn inputs(&self) -> &[InputSpec] {
        &self.inner.inputs
    }

    /// The outputs, in the order `update_into` and `backtest` write them.
    pub fn outputs(&self) -> &[OutputSpec] {
        &self.inner.outputs
    }

    /// The position of the input called `name`. Resolve names once, at start-up.
    pub fn input_index(&self, name: &str) -> Option<usize> {
        self.inner.inputs.iter().position(|s| s.name == name)
    }

    /// The position of the output called `name`.
    pub fn output_index(&self, name: &str) -> Option<usize> {
        self.inner.outputs.iter().position(|s| s.name == name)
    }

    /// The IR version the program was written in.
    pub fn ir_version(&self) -> u32 {
        self.inner.ir.version
    }

    /// The range of IR versions this engine reads: `(min, max)`.
    pub fn supported_ir_versions() -> (u32, u32) {
        (ir::MIN_VERSION, ir::MAX_VERSION)
    }

    /// The signal's name, from an IR 7 file's `signal` line.
    pub fn name(&self) -> Option<&str> {
        self.inner.ir.decls.as_ref()?.signal.as_deref()
    }

    /// What wrote the file, e.g. `"weir-signals 0.1.0"`, from an IR 7 file's
    /// `writer` line. For messages only: it never changes behaviour.
    pub fn writer(&self) -> Option<&str> {
        self.inner.ir.decls.as_ref()?.writer.as_deref()
    }

    /// A 64-bit fingerprint of the program: FNV-1a over its node lines and
    /// its input and output declarations, with whitespace normalised. The
    /// header, comments and the `writer` and `signal` lines don't count, so
    /// saving the same signal again, from a newer Weir, gives the same value.
    pub fn fingerprint(&self) -> u64 {
        self.inner.ir.fingerprint
    }

    /// A fresh live stream: no ticks seen yet.
    pub fn stream(&self) -> Stream {
        Stream {
            rows: stream::Rows::new(&self.inner.ir),
            last_time: vec![f64::NEG_INFINITY; self.inner.time_inputs.len()],
            ticks: 0,
            first: self.inner.ir.outputs[0],
            program: self.clone(),
        }
    }

    /// Run over whole columns (the backtest schedule). `inputs` holds one
    /// column per input, all the same length `t`; `out` holds `t` values per
    /// output, one output after another: output j at tick i is `out[j * t + i]`.
    /// A program with no inputs runs for `out.len() / outputs().len()` ticks.
    ///
    /// Gives the same bits as feeding the rows one by one to a fresh
    /// [`Stream`]. Timestamp inputs must not go backwards.
    pub fn backtest(&self, inputs: &[&[f64]], out: &mut [f64]) -> Result<Overflows, TickError> {
        let t = self.rows_of(inputs, out.len())?;
        check_columns(&self.inner.time_inputs, inputs, &[])?;
        let o = batch::run(&self.inner.ir, inputs, t, out);
        Ok(Overflows { count: o.count, first_row: (o.count > 0).then_some(o.first_row) })
    }

    /// The number of rows in `columns`, after checking their shapes and that
    /// `out_len` holds every output for each row.
    fn rows_of(&self, columns: &[&[f64]], out_len: usize) -> Result<usize, TickError> {
        let (n, k) = (self.inner.inputs.len(), self.inner.outputs.len());
        if columns.len() != n {
            return Err(TickError::InputCount { expected: n, got: columns.len() });
        }
        let t = columns.first().map_or(out_len / k, |c| c.len());
        if let Some((input, c)) = columns.iter().enumerate().find(|(_, c)| c.len() != t) {
            return Err(TickError::ColumnLength { input, expected: t, got: c.len() });
        }
        if out_len != t * k {
            return Err(TickError::OutputCount { expected: t * k, got: out_len });
        }
        Ok(t)
    }
}

/// Timestamp columns must not hold NaN or go backwards, starting from `last`
/// (one value per time input; empty for a backtest).
fn check_columns(time_inputs: &[usize], columns: &[&[f64]], last: &[f64]) -> Result<(), TickError> {
    for (k, &input) in time_inputs.iter().enumerate() {
        let mut prev = last.get(k).copied().unwrap_or(f64::NEG_INFINITY);
        for (row, &got) in columns[input].iter().enumerate() {
            if got.is_nan() {
                return Err(TickError::TimeIsNan { input, row: Some(row) });
            }
            if got < prev {
                return Err(TickError::TimeWentBack { input, row: Some(row), last: prev, got });
            }
            prev = got;
        }
    }
    Ok(())
}

/// Live state for one program: call [`Stream::update`] once per tick.
///
/// `Clone` makes an independent copy, which continues exactly as the
/// original would.
#[derive(Clone, Debug)]
pub struct Stream {
    program: Program,
    rows: stream::Rows,
    /// The latest accepted value of each timestamp input.
    last_time: Vec<f64>,
    ticks: u64,
    /// The node of the first output, read on every `update`.
    first: usize,
}

impl Stream {
    /// One tick: `inputs` holds one value per input. Returns the first output
    /// (the only one for most signals).
    ///
    /// A [`TickError`] leaves the stream exactly as it was.
    #[inline]
    pub fn update(&mut self, inputs: &[f64]) -> Result<f64, TickError> {
        self.accept(inputs)?;
        self.rows.tick(inputs);
        Ok(self.rows.value(self.first))
    }

    /// One tick, writing every output into `out` (one value per output).
    ///
    /// A [`TickError`] leaves the stream exactly as it was.
    #[inline]
    pub fn update_into(&mut self, inputs: &[f64], out: &mut [f64]) -> Result<(), TickError> {
        let k = self.program.inner.ir.outputs.len();
        if out.len() != k {
            return Err(TickError::OutputCount { expected: k, got: out.len() });
        }
        self.accept(inputs)?;
        self.rows.tick(inputs);
        for (o, &i) in out.iter_mut().zip(&self.program.inner.ir.outputs) {
            *o = self.rows.value(i);
        }
        Ok(())
    }

    /// Feed history tick by tick, e.g. at start-up to fill the windows.
    /// `columns` holds one column per input, all the same length. Everything
    /// is checked before the first tick runs, so an error changes nothing.
    pub fn warmup(&mut self, columns: &[&[f64]]) -> Result<(), TickError> {
        let t = self.rows_of_history(columns, None)?;
        self.feed(columns, t, |_, _| {});
        Ok(())
    }

    /// [`Stream::warmup`], also writing every output: `out` is laid out as in
    /// [`Program::backtest`].
    pub fn warmup_into(&mut self, columns: &[&[f64]], out: &mut [f64]) -> Result<(), TickError> {
        let t = self.rows_of_history(columns, Some(out.len()))?;
        let outputs = self.program.inner.ir.outputs.clone();
        self.feed(columns, t, |rows, i| {
            for (j, &node) in outputs.iter().enumerate() {
                out[j * t + i] = rows.value(node);
            }
        });
        Ok(())
    }

    /// The number of ticks this stream has accepted.
    pub fn ticks(&self) -> u64 {
        self.ticks
    }

    /// The number of fixed-point results that overflowed ±2^53 ticks so far.
    pub fn overflowed(&self) -> u64 {
        self.rows.overflow.count
    }

    /// The program this stream runs.
    pub fn program(&self) -> &Program {
        &self.program
    }

    /// Check one tick and, if it is accepted, record its timestamps. Nothing
    /// changes on an error, and no kernel has run yet.
    #[inline]
    fn accept(&mut self, inputs: &[f64]) -> Result<(), TickError> {
        let inner = &self.program.inner;
        if inputs.len() != inner.inputs.len() {
            return Err(TickError::InputCount { expected: inner.inputs.len(), got: inputs.len() });
        }
        for (&input, &last) in inner.time_inputs.iter().zip(&self.last_time) {
            let got = inputs[input];
            if got.is_nan() {
                return Err(TickError::TimeIsNan { input, row: None });
            }
            if got < last {
                return Err(TickError::TimeWentBack { input, row: None, last, got });
            }
        }
        for (&input, last) in inner.time_inputs.iter().zip(&mut self.last_time) {
            *last = inputs[input];
        }
        self.ticks += 1;
        Ok(())
    }

    fn rows_of_history(&self, columns: &[&[f64]], out_len: Option<usize>) -> Result<usize, TickError> {
        let k = self.program.inner.outputs.len();
        let t = self.program.rows_of(columns, out_len.unwrap_or(columns.first().map_or(0, |c| c.len()) * k))?;
        check_columns(&self.program.inner.time_inputs, columns, &self.last_time)?;
        Ok(t)
    }

    /// Run `t` checked rows, calling `each(rows, i)` after row `i`.
    fn feed(&mut self, columns: &[&[f64]], t: usize, mut each: impl FnMut(&stream::Rows, usize)) {
        let mut row = vec![0.0f64; columns.len()];
        for i in 0..t {
            for (r, c) in row.iter_mut().zip(columns) {
                *r = c[i];
            }
            self.rows.tick(&row);
            each(&self.rows, i);
        }
        for (&input, last) in self.program.inner.time_inputs.iter().zip(&mut self.last_time) {
            if let Some(&v) = columns[input].last() {
                *last = v;
            }
        }
        self.ticks += t as u64;
    }
}

/// Why a program could not be loaded.
#[derive(Debug)]
#[non_exhaustive]
pub enum LoadError {
    /// The file could not be read.
    Io(std::io::Error),
    /// The IR version is outside the range this engine reads.
    UnsupportedVersion {
        /// The file's version.
        found: u32,
        /// The oldest version this engine reads.
        min: u32,
        /// The newest version this engine reads.
        max: u32,
        /// What wrote the file, from its `writer` line, if it has one.
        writer: Option<String>,
    },
    /// The IR text is malformed.
    Parse {
        /// The 1-based line, or 0 when the problem is not on one line.
        line: usize,
        /// What is wrong.
        message: String,
    },
    /// The IR is well formed but uses a feature this engine does not run yet:
    /// a cross-sectional (panel) program from design 0004, whose `cs_*` ops
    /// and `lanes` line only the Python reference engine runs for now.
    Unsupported {
        /// The 1-based line of the first unsupported op.
        line: usize,
        /// The op, e.g. `"cs_rank"`, or `"lanes"` for a panel program's `lanes` line.
        op: String,
    },
    /// The program needs something only Weir's Python package computes: a
    /// calendar field such as `hour(t, tz)` (a `derived` line). Python
    /// computes calendar fields with its time-zone database (design 0003,
    /// D3), so `signal.save()` refuses such signals; a file with a `derived`
    /// line was written by hand or by a newer Weir.
    NeedsPython {
        /// The 1-based line of the `derived` line.
        line: usize,
        /// The calendar field, e.g. `"hour"`.
        feature: String,
    },
    /// [`Program::with_time_inputs`] named an input the program doesn't have.
    NoSuchInput {
        /// The index given.
        index: usize,
        /// How many inputs the program has.
        inputs: usize,
    },
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::Io(e) => write!(f, "cannot read the IR file: {e}"),
            LoadError::UnsupportedVersion { found, min, max, writer } => {
                write!(f, "unsupported IR version {found}: this engine reads IR {min} to {max}")?;
                if let Some(w) = writer {
                    write!(f, "; the file was written by {w}")?;
                }
                if found > max {
                    f.write_str("; upgrade weir-signals")?;
                }
                Ok(())
            }
            LoadError::NeedsPython { line, feature } => write!(
                f,
                "line {line}: the calendar field `{feature}` is computed by Weir's Python package, \
                 so this engine can't run the program yet; run it from Python"
            ),
            LoadError::Parse { line: 0, message } => f.write_str(message),
            LoadError::Parse { line, message } => write!(f, "line {line}: {message}"),
            LoadError::Unsupported { line, op } => write!(
                f,
                "line {line}: `{op}` is a cross-sectional (panel) op that this engine does not run yet; \
                 use the Python engine"
            ),
            LoadError::NoSuchInput { index, inputs } => {
                write!(f, "input {index} does not exist: the program has {inputs} inputs")
            }
        }
    }
}

impl std::error::Error for LoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            LoadError::Io(e) => Some(e),
            _ => None,
        }
    }
}

/// Why a tick, a warm-up or a backtest was rejected. Nothing has run and no
/// state has changed.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum TickError {
    /// The call passed the wrong number of input values or columns.
    InputCount {
        /// The program's input count.
        expected: usize,
        /// What the call passed.
        got: usize,
    },
    /// The output buffer has the wrong length.
    OutputCount {
        /// The length it must have.
        expected: usize,
        /// Its length.
        got: usize,
    },
    /// An input column's length differs from the first column's.
    ColumnLength {
        /// The input.
        input: usize,
        /// The first column's length.
        expected: usize,
        /// This column's length.
        got: usize,
    },
    /// A timestamp is older than the one before it.
    TimeWentBack {
        /// The timestamp input.
        input: usize,
        /// For history (`warmup`, `backtest`), the row; row 0 is compared
        /// with the stream's last tick. `None` for a single tick.
        row: Option<usize>,
        /// The previous timestamp, in microseconds.
        last: f64,
        /// The rejected timestamp.
        got: f64,
    },
    /// A timestamp is NaN.
    TimeIsNan {
        /// The timestamp input.
        input: usize,
        /// For history, the row; `None` for a single tick.
        row: Option<usize>,
    },
}

impl fmt::Display for TickError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TickError::InputCount { expected, got } => write!(f, "expected {expected} inputs, got {got}"),
            TickError::OutputCount { expected, got } => {
                write!(f, "the output buffer must hold {expected} values, but holds {got}")
            }
            TickError::ColumnLength { input, expected, got } => {
                write!(f, "input columns must all have the same length: column {input} has {got} rows, not {expected}")
            }
            TickError::TimeWentBack { input, row: None | Some(0), last, got } => write!(
                f,
                "timestamp input {input} went backwards: {got:.0} us is before the previous tick ({last:.0} us)"
            ),
            TickError::TimeWentBack { input, row: Some(row), last, got } => write!(
                f,
                "timestamp input {input} goes backwards at row {row} ({got:.0} us after {last:.0} us); sort the data by time"
            ),
            TickError::TimeIsNan { input, row: None } => write!(f, "timestamp input {input} is NaN"),
            TickError::TimeIsNan { input, row: Some(row) } => write!(f, "timestamp input {input} is NaN at row {row}"),
        }
    }
}

impl std::error::Error for TickError {}

#[cfg(test)]
mod tests;
