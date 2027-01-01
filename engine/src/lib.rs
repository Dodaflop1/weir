//! Run compiled [Weir](https://github.com/Dodaflop1/weir) signals from Rust.
//!
//! Signals are written and compiled in Python, which checks units and
//! lookahead, and saved with `signal.save("name.weir-ir")`. That file (text,
//! IR 7 to 33, which names every input and output) loads here with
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
//! **Many instruments** (a *panel*, design 0004): [`Program::backtest_panel`]
//! runs lane-major grids with a presence mask, [`Program::backtest_panel_long`]
//! the same run from the present cells only (memory proportional to the
//! bars, for sparse panels), and a [`PanelStream`] takes one cross-section
//! per call. Each instrument (*lane*) has its own kernel
//! state and steps only on its own rows; the `cs_*` ops (`cs_rank`,
//! `cs_zscore`, ...) compare the lanes present at the same row. A panel
//! strategy (IR 8) runs one broker per lane, each with its own sleeve of the
//! capital, and sums the sleeves into the account with `cs_account`. A
//! portfolio (IR 9, design 0015) trades target weights across the lanes from
//! one shared cash account, with one `portfolio` node: in whole lots, above a
//! minimum notional, and on a tick grid (IR 11) if its prices are ticked.
//!
//! **Two exits in one bar** (IR 10, design 0016): a stop-and-reverse broker
//! with a market-on-close argument (`exit_on_close=`, or a panel strategy's
//! delisting) can reverse at a bar's open and close the new position at its
//! close. Its broker has 18 outputs instead of 15: the second exit is in
//! `exit2_price`, `exit2_reason` and `exit2_pnl`.
//!
//! **Higher timeframes** (IR 12, design 0018): `day.last(close)` and its
//! indicators (`rolling_mean(day.last(close), 20)`, stepping once per day)
//! run from saved files, calendars included. A file carries each calendar's
//! table of buckets over its whole range, compressed into runs of evenly
//! spaced sessions, so the engine needs no time-zone database; a row outside
//! the table, or closer to the last than the timeframe's bar, is a
//! [`TickError`] (`CalendarRange`, `TooClose`). On a panel each lane steps on
//! its own rows; `day.fresh` (IR 13) marks the lanes whose last completed
//! bucket is the calendar's latest ended one, for a cross-section's `among`.
//!
//! **Rolling order statistics and regression** (IR 14, design 0019): rolling
//! medians, quantiles and ranks, covariances, correlations and regressions,
//! mean deviations and fixed-weight sums, on count and time windows, bit for
//! bit the same as Python's reference engine.
//!
//! **Capacity** (IR 15, design 0021): a strategy with `capacity=` caps each
//! bar's fills by a share of a reference volume (the decision bar's for fills
//! at the open, the bar's own for fills inside it or at its close), cancels an
//! entry's unfilled rest, carries an exit's rest to the next open (exit reason
//! 6, `rest`) until flat, and charges square-root price impact. With margin
//! (below) the rest keeps its liquidation level, so it can be liquidated on the
//! same bar, in full whatever the volume, as a delisting closes. Its broker
//! reads three more inputs (the open reference volume, `volume` and the
//! delisting flag) and has 22 outputs: the 18 of a two-exit broker, then
//! `entry_req`, `exit_qty`, `exit2_qty` and `impact`. Its line in the file
//! carries design 0022's broker flag word with bit 0 set.
//!
//! **Margin, liquidation and financing** (IR 16, design 0022): a strategy with
//! `margin=` cuts each entry to what its equity supports at the initial rate,
//! and liquidates a position in full when its equity reaches the maintenance
//! requirement, on the bar's adverse extreme at the exact level (exit reason
//! 7, `liquidation`); with financing it charges funding, borrow and carry at
//! each close. Bits 2 and 3 of the flag word; the broker reads the margin
//! series, the clock and the borrow and funding series as inputs, and appends
//! 5 outputs for margin (`liq_price`, `maintenance`, `margin_capped`,
//! `margin_clamped`, `forgiven`) and 4 for financing (`funding`, `borrow`,
//! `carry`, `borrow_refused`).
//!
//! **Stop entries, expiry and cancel** (IR 19, design 0036): a strategy with
//! `entry_type=stop(price)` or `stop_limit(stop, limit)` enters when the price
//! reaches a level (at the open on a gap through it), and `expire=` and
//! `cancel=` end a resting entry. Bit 7 of the flag word; the broker reads the
//! stop level and `cancel` as inputs, and appends 3 outputs (`entry_stop`,
//! `entry_bars_left`, `stop_limit_refused`). IR 18 is adjusted prices
//! (design 0020): the `adjust` op reads the adjust kernel of the `actions`
//! event input, which folds splits, dividends and rolls into each
//! instrument's factors (`Stream::reserve_actions`).
//!
//! **Event inputs** (IR 17, design 0023): tables of events, each with the
//! time it became known, joined to the rows causally: an event becomes
//! visible on the first row whose end reaches `known_at + delay`. A program
//! declares them ([`Program::event_inputs`]); a backtest takes their tables
//! ([`Program::backtest_events`]), and a live stream takes each event as it
//! arrives ([`Stream::push_event`]) and applies it at the next row that
//! reaches it.
//!
//! **Trade management** (IR 22, design 0036 phase 2): a strategy with
//! `exits_on_fill_bar=True` lets its stop and target act on the entry's bar,
//! along TradingView's intrabar path; `stop=trail(...)` trails the best price
//! since the fill, never loosening; `Breakeven(trigger, moves="stop")` floors
//! the stop at the entry price once the trade has gone far enough. Bit 9 of
//! the flag word; the broker reads the activation level and the offset as
//! inputs, and appends 2 outputs (`best_price`, `stop_floor`).
//!
//! **Sizing** (IR 29, design 0036 phase 3): a strategy's size may be a series,
//! read at the close that decides the entry; `size_at="decision"` fixes the
//! quantity there, and `lot=` rounds it toward zero to whole lots. Bit 14 of
//! the flag word; the broker reads the size and the lot as inputs, and appends
//! 4 outputs (`entry_size`, `size_invalid`, `size_zero`, `cash_short`).
//!
//! **Trade state** (IR 30, design 0036 phase 4): a strategy's rules may read
//! their own trade (its side, entry price, bars, open profit, R, best price,
//! ...). The `trade` op runs its broker's fills and gives the trade at the
//! bar's close; the broker then places the orders the rules return. Bit 15 of
//! the flag word; no inputs or outputs of its own. A backtest runs the nodes
//! between the two row by row, and every other node as before.
//!
//! **Scaling** (IR 31, design 0036 phase 5): a strategy may add to its position
//! (`pyramiding=`), close a fraction of it at the next open (`part()`), and
//! have up to three targets that each close a part (`leg()`). Bit 16 of the
//! flag word; the broker reads the legs' fractions and levels as inputs, and
//! appends 6 to 29 outputs: a slot for each exit a bar can have, the entries,
//! and what each leg still has to close.
//!
//! **Restarts** (design 0006, D7): [`Stream::snapshot`] saves a stream's
//! exact state as bytes and [`Stream::restore`] brings it back, continuing
//! bit for bit as if it had never stopped, so a live process needn't replay
//! its history. [`PanelStream`] has the same pair. Bytes of another program,
//! changed or cut short are a [`SnapshotError`], never a panic.
//!
//! **Futures** (IR 26, design 0038) are **provisional**: the items that run a
//! chain of contracts ([`Program::run_chain`], [`Program::backtest_chain`],
//! [`Stream::update_chain`] and the others marked so) may change in a 1.x
//! feature release, with a changelog entry. Saved futures programs and
//! their snapshots keep working, with the same outputs.
//!
//! Inputs are positional slices of `f64`, in the order [`Program::inputs`]
//! lists them. Timestamps are integer microseconds since the Unix epoch, held
//! in an `f64`. A NaN *value* is data and flows through the kernels; a call
//! the program can't accept (a wrong input count, a timestamp older than the
//! last one) is a [`TickError`] and leaves the stream untouched.
//!
//! **The tick path** ([`Stream::update`], [`Stream::update_into`],
//! [`PanelStream::update`]) never allocates and never panics, for any input
//! values (NaN, ±inf, any bits), on any program that loaded (design 0006,
//! D6). Two exceptions. A count window longer than 4,096 steps
//! (`rolling_mean(x, 100_000)`) is not reserved whole when the program loads,
//! so a file can declare one without taking its memory up front: it grows
//! while it warms up, during its own first `n` steps, and never allocates
//! after that (nor once restored from a snapshot of a full window). Its steps
//! are the stream's ticks, but a gated window's are its completed bars and a
//! panel lane's the cross-sections it is present in, so warm up on history. A time window
//! (`rolling_*(x, "5min", t=t)`) allocates when it holds more points than it
//! ever has before; reserve them at start-up with
//! [`Stream::reserve_time_windows`] or by warming up on representative
//! history. A [`PanelStream`] also allocates when it adds a lane. An event
//! input's queue (design 0023) holds 64 events until
//! [`Stream::reserve_events`] reserves more: a push beyond it is
//! [`TickError::EventQueueFull`]; its count windows (`eps.count("90D")`)
//! allocate as time windows do, and an input declared with revisions keeps one
//! number per period. Rejected calls ([`TickError`]) don't allocate either: the error
//! holds numbers only, and its message is built by `Display`.
//!
//! The [crate README](https://github.com/Dodaflop1/weir/blob/main/engine/README.md)
//! walks through all of this with runnable examples, and
//! [`docs/rust.md`](https://github.com/Dodaflop1/weir/blob/main/docs/rust.md)
//! is the full guide, with the file format and the C header.
#![warn(missing_docs)]

// The README's examples run as doctests, so the crates.io page can't go stale.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

// Design 0042, D3: what the crate returns can gain a field or a variant in 1.x, so code outside it can't name every
// one. The first block compiles, so each of the others fails for its missing `..` or `_` alone.
/// ```
/// use weir_signals::*;
/// fn overflows(v: Overflows) { let Overflows { count, first_row, .. } = v; }
/// fn panel_overflows(v: PanelOverflows) { let PanelOverflows { count, first, .. } = v; }
/// fn chain_run(v: ChainRun) { let ChainRun { rows, columns, rolls, pending, forced, deferred, carried, first_forced,
///                                            first_deferred, first_carried, .. } = v; }
/// fn chain_roll(v: ChainRoll) { let ChainRoll { from, to, factor, decided_row, decided, known_at, forced, reason,
///                                               carried, filled_row, filled, .. } = v; }
/// fn event_push(v: EventPush) { let EventPush { seq, late, .. } = v; }
/// fn taken_event(v: TakenEvent) { let TakenEvent { e, seq, known_at, late_for_open, values, .. } = v; }
/// fn roll_reason(v: RollReason) {
///     match v { RollReason::Rule | RollReason::Backstop | RollReason::BackstopNoFactor => {} _ => {} }
/// }
/// ```
/// ```compile_fail
/// use weir_signals::Overflows;
/// fn f(v: Overflows) { let Overflows { count, first_row } = v; }
/// ```
/// ```compile_fail
/// use weir_signals::PanelOverflows;
/// fn f(v: PanelOverflows) { let PanelOverflows { count, first } = v; }
/// ```
/// ```compile_fail
/// use weir_signals::ChainRun;
/// fn f(v: ChainRun) { let ChainRun { rows, columns, rolls, pending, forced, deferred, carried, first_forced,
///                                first_deferred, first_carried } = v; }
/// ```
/// ```compile_fail
/// use weir_signals::ChainRoll;
/// fn f(v: ChainRoll) { let ChainRoll { from, to, factor, decided_row, decided, known_at, forced, reason, carried,
///                                  filled_row, filled } = v; }
/// ```
/// ```compile_fail
/// use weir_signals::EventPush;
/// fn f(v: EventPush) { let EventPush { seq, late } = v; }
/// ```
/// ```compile_fail
/// use weir_signals::TakenEvent;
/// fn f(v: TakenEvent) { let TakenEvent { e, seq, known_at, late_for_open, values } = v; }
/// ```
/// ```compile_fail
/// use weir_signals::RollReason;
/// fn f(v: RollReason) { match v { RollReason::Rule | RollReason::Backstop | RollReason::BackstopNoFactor => {} } }
/// ```
#[cfg(doctest)]
pub struct NonExhaustiveDoctests;

mod batch;
mod broker;
mod calendar;
mod chain;
mod chain_api;
mod client_order_id;
mod chunks;
mod cs;
mod event_api;
mod events;
mod ir;
mod kernels;
mod panel;
mod portfolio;
mod rolling;
mod snapshot;
mod stream;

pub use chain::{ContractBar, Refusal as ChainRefusal, Roll as ChainRoll, RollReason, STAGE_COLUMNS};
pub use chain_api::{ChainBars, ChainOpenInterest, ChainRun, DEFAULT_CHAIN_BARS, DEFAULT_OPEN_INTEREST};
pub use client_order_id::order_id;
pub use chunks::{BatchRun, PanelBatchRun};
pub use event_api::{EventColumns, EventField, EventInput, EventPush, EventRowReason, GlobalEventReason, TakenEvent};
pub use events::DEFAULT_EVENT_CAPACITY;
#[doc(hidden)]
pub use panel::AbsentFill;
pub use snapshot::SnapshotError;
/// The bits every output NaN is written as (LUC-137): for the tests, not part of the API.
#[doc(hidden)]
pub use kernels::OUTPUT_NAN;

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
    /// The event inputs (design 0023).
    event_inputs: Vec<EventInput>,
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
#[non_exhaustive]
pub struct Overflows {
    /// How many results overflowed.
    pub count: u64,
    /// The first row with an overflow, if any.
    pub first_row: Option<usize>,
}

/// Fixed-point results that fell outside ±2^53 ticks during a panel run.
/// Each one is NaN in the output; the run itself succeeds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct PanelOverflows {
    /// How many results overflowed.
    pub count: u64,
    /// The earliest `(row, lane)` with an overflow (the lowest lane on a tie), if any.
    pub first: Option<(usize, usize)>,
}

impl Program {
    /// Parse IR text: a file saved by Python's `signal.save(path)` (IR 7
    /// to 33: a higher number has more features, and a file's is that of the
    /// newest feature its program uses), or the text of
    /// `signal.ir.to_text()` (IR 1–6).
    ///
    /// A calendar field (IR 24) is computed here from the timestamp input it
    /// reads, with the zone's UTC offsets or the session calendar the file
    /// carries over 1970 to 2099: it isn't among [`Program::inputs`], and a
    /// row outside that range is a [`TickError::CalendarRange`].
    ///
    /// IR 7 and later name every input and output and declare which inputs are
    /// timestamps. IR 1–6 has none of that: its inputs are called `x0`, `x1`,
    /// …, its outputs `y0`, `y1`, …, and no timestamp is checked unless you
    /// mark it with [`Program::with_time_inputs`]. Prefer saved files.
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
        let event_inputs = ir.events.iter().map(EventInput::of).collect();
        Ok(Program { inner: Arc::new(Inner { ir, inputs, outputs, time_inputs, event_inputs }) })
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
                event_inputs: self.inner.event_inputs.clone(),
            }),
        })
    }

    /// The event inputs (design 0023), in the order [`Program::backtest_events`] takes their tables and
    /// [`Stream::push_event`] numbers them. Empty for a program without one.
    pub fn event_inputs(&self) -> &[EventInput] {
        &self.inner.event_inputs
    }

    /// The index of the event input called `name`.
    pub fn event_input(&self, name: &str) -> Option<usize> {
        self.inner.event_inputs.iter().position(|e| e.name() == name)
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

    /// The lowest and highest IR versions this engine reads: `(min, max)`. [`Program::reads_ir_version`] says
    /// which of them are read (all, now).
    pub fn supported_ir_versions() -> (u32, u32) {
        (ir::MIN_VERSION, ir::MAX_VERSION)
    }

    /// Whether this engine reads files of IR `version`: one from [`Program::supported_ir_versions`]'s range that
    /// isn't reserved for a design this engine doesn't have yet (none is, now).
    pub fn reads_ir_version(version: u32) -> bool {
        (ir::MIN_VERSION..=ir::MAX_VERSION).contains(&version) && !ir::RESERVED_VERSIONS.contains(&version)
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
            events: event_api::StreamEvents::new(&self.inner.ir),
            split_memo: Vec::new(),
            chain: self.chain_live(),
        }
    }

    /// Run over whole columns (the backtest schedule). `inputs` holds one
    /// column per input, all the same length `t`; `out` holds `t` values per
    /// output, one output after another: output j at tick i is `out[j * t + i]`.
    /// A program with no inputs runs for `out.len() / outputs().len()` ticks.
    ///
    /// Gives the same bits as feeding the rows one by one to a fresh
    /// [`Stream`], NaNs included: every output NaN is written as the positive
    /// quiet NaN (`f64::NAN`'s bits), whatever NaN the computation gave, in
    /// every schedule and on every platform. Timestamp inputs must not go
    /// backwards.
    ///
    /// ```
    /// use weir_signals::Program;
    ///
    /// // `close - lag(close, 1)`
    /// let ir = "weir-ir 7\nsignal change\ninput 0 close Price\noutput 0 value Price\n\
    ///           inputs 1\nnodes 3\ninput 0 1 0.0\nlag 1 0 1 1.0\nsub 2 0 1 0\noutput 2\n";
    /// let program = Program::from_ir(ir)?;
    /// let close = [100.0, 101.5, 101.0];
    /// let mut out = [0.0; 3];
    /// let overflows = program.backtest(&[&close], &mut out)?;
    /// assert!(out[0].is_nan());
    /// assert_eq!(&out[1..], &[1.5, -0.5]);
    /// assert_eq!(overflows.count, 0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn backtest(&self, inputs: &[&[f64]], out: &mut [f64]) -> Result<Overflows, TickError> {
        self.batch_run().run(inputs, out)
    }

    /// A program with event inputs runs with their tables ([`Program::backtest_events`]).
    fn no_events(&self) -> Result<(), TickError> {
        let n = self.inner.ir.events.len();
        if n > 0 {
            return Err(TickError::EventTables { expected: n, got: 0 });
        }
        Ok(())
    }

    /// Whether this is a panel program: it compares instruments with `cs_*`
    /// ops (IR 6's `lanes 1` line). Any program runs on a panel, each
    /// instrument independently; a panel program run on one instrument
    /// ([`Program::backtest`], [`Stream`]) sees a cross-section of one.
    pub fn is_panel(&self) -> bool {
        self.inner.ir.lanes
    }

    /// Run over a whole panel (the backtest schedule): `lanes` instruments on
    /// a grid of `rows` timestamps. Each lane has its own kernel state and
    /// steps only on the rows where it is present, so a lane gives exactly
    /// what [`Program::backtest`] gives on that instrument's present rows
    /// alone, except where `cs_*` ops compare it with the other lanes.
    ///
    /// Everything is lane-major, one lane's rows after another:
    ///
    /// - `inputs` holds one slice of `lanes * rows` values per input: input
    ///   c of lane l at row r is `inputs[c][l * rows + r]`.
    /// - `presence[l * rows + r]` says whether lane l has row r. Values in
    ///   absent cells are ignored.
    /// - `out` holds `outputs().len() * lanes * rows` values: output j of
    ///   lane l at row r is `out[(j * lanes + l) * rows + r]`, NaN where the
    ///   lane is absent.
    ///
    /// Gives the same bits as feeding the rows one by one to a fresh
    /// [`PanelStream`], NaNs included (see [`Program::backtest`]). Each
    /// lane's timestamps must not go backwards.
    ///
    /// ```
    /// use weir_signals::Program;
    ///
    /// // `cs_demean(close)`: each lane's close minus the mean of the lanes present
    /// let ir = "weir-ir 7\nsignal demeaned\ninput 0 close Price\noutput 0 value Price\n\
    ///           inputs 1\nlanes 1\nnodes 4\ninput 0 1 0.0\nconst 0 1 nan\nconst 0 1 nan\n\
    ///           cs_demean 3 0 1 2 0\noutput 3\n";
    /// let program = Program::from_ir(ir)?;
    /// let (lanes, rows) = (2, 2);
    /// let close = [10.0, 11.0, /* lane 1: */ 20.0, 0.0];
    /// let presence = [true, true, /* lane 1: */ true, false];
    /// let mut out = [0.0; 4];
    /// program.backtest_panel(&[&close], &presence, lanes, rows, &mut out)?;
    /// assert_eq!(&out[..3], &[-5.0, 0.0, 5.0]); // row 1 has lane 0 alone
    /// assert!(out[3].is_nan()); // lane 1 is absent at row 1
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn backtest_panel(&self, inputs: &[&[f64]], presence: &[bool], lanes: usize, rows: usize, out: &mut [f64])
                          -> Result<PanelOverflows, TickError> {
        self.no_events()?;
        let (n, k) = (self.inner.inputs.len(), self.inner.outputs.len());
        let cells = lanes.checked_mul(rows).ok_or(TickError::PresenceLength { expected: usize::MAX, got: presence.len() })?;
        if inputs.len() != n {
            return Err(TickError::InputCount { expected: n, got: inputs.len() });
        }
        if let Some((input, c)) = inputs.iter().enumerate().find(|(_, c)| c.len() != cells) {
            return Err(TickError::ColumnLength { input, expected: cells, got: c.len() });
        }
        if presence.len() != cells {
            return Err(TickError::PresenceLength { expected: cells, got: presence.len() });
        }
        if out.len() != cells.saturating_mul(k) {
            return Err(TickError::OutputCount { expected: cells.saturating_mul(k), got: out.len() });
        }
        for &input in &self.inner.time_inputs {
            for lane in 0..lanes {
                let mut last = f64::NEG_INFINITY;
                for row in 0..rows {
                    let cell = lane * rows + row;
                    if !presence[cell] {
                        continue;
                    }
                    let got = inputs[input][cell];
                    if got.is_nan() {
                        return Err(TickError::LaneTimeIsNan { input, lane, row: Some(row) });
                    }
                    if got < last {
                        return Err(TickError::LaneTimeWentBack { input, lane, row: Some(row), last, got });
                    }
                    last = got;
                }
            }
        }
        if !self.inner.ir.tf.is_empty() {
            let lane_rows = |lane: usize| (0..rows).filter(move |&r| presence[lane * rows + r]).map(move |r| (r, lane * rows + r));
            self.check_panel_timeframes(inputs, lanes, lane_rows, |_, _| f64::NEG_INFINITY)?;
        }
        let o = panel::run(&self.inner.ir, inputs, presence, lanes, rows, out);
        Ok(PanelOverflows { count: o.count, first: o.first })
    }

    /// Run over a whole panel given as its present cells only (the
    /// backtest schedule, LUC-57): the same run as
    /// [`Program::backtest_panel`], with memory proportional to the cells
    /// rather than to `lanes * rows`. For sparse panels (instruments that
    /// list and delist over a long history) the dense grid is mostly absent
    /// cells; this layout never builds it.
    ///
    /// Cell i sits at grid row `row[i]` of lane `lane[i]`, and the cells are
    /// **timestamp-major**: `row` never decreases. Within a row the lanes may
    /// come in any order, each at most once. Grid rows with no cell are
    /// allowed: they are rows where no lane is present.
    ///
    /// - `inputs` holds one slice of `row.len()` values per input: input c
    ///   of cell i is `inputs[c][i]`.
    /// - `out` holds `outputs().len() * row.len()` values: output j of cell i
    ///   is `out[j * row.len() + i]`, the same bits [`Program::backtest_panel`]
    ///   writes to that cell.
    ///
    /// Each lane's timestamps must not go backwards. Overflows are reported
    /// by grid row and lane, as [`Program::backtest_panel`] reports them.
    ///
    /// ```
    /// use weir_signals::Program;
    ///
    /// // `cs_demean(close)`, on the panel of `backtest_panel`'s example, cell by cell
    /// let ir = "weir-ir 7\nsignal demeaned\ninput 0 close Price\noutput 0 value Price\n\
    ///           inputs 1\nlanes 1\nnodes 4\ninput 0 1 0.0\nconst 0 1 nan\nconst 0 1 nan\n\
    ///           cs_demean 3 0 1 2 0\noutput 3\n";
    /// let program = Program::from_ir(ir)?;
    /// let (lanes, rows) = (2, 2);
    /// let row = [0, 0, 1];  // grid row 0 holds lanes 1 and 0, row 1 lane 0 alone
    /// let lane = [1, 0, 0];
    /// let close = [20.0, 10.0, 11.0];
    /// let mut out = [0.0; 3];
    /// program.backtest_panel_long(&[&close], &row, &lane, lanes, rows, &mut out)?;
    /// assert_eq!(out, [5.0, -5.0, 0.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn backtest_panel_long(&self, inputs: &[&[f64]], row: &[usize], lane: &[usize], lanes: usize, rows: usize,
                               out: &mut [f64]) -> Result<PanelOverflows, TickError> {
        self.panel_long(inputs, row, lane, lanes, rows, None, out)
    }

    /// [`Program::backtest_panel_long`], storing only the outputs listed in
    /// `outputs` (design 0017, phase 5): a parameter sweep reduces each
    /// setting to a few columns, and on a sparse intraday panel every output
    /// column is as long as the cells.
    ///
    /// `outputs` holds indices into [`Program::outputs`], in the order they
    /// are written: output `outputs[m]` of cell i goes to
    /// `out[m * row.len() + i]`, so `out` holds `outputs.len() * row.len()`
    /// values. An index may appear more than once. The other outputs are
    /// computed but not stored: every node still runs, in the same order on
    /// the same values, so each stored column has exactly the bits
    /// [`Program::backtest_panel_long`] gives it, and the overflow report is
    /// the same. What it saves is the output buffer: the run's own working
    /// memory (its inputs gathered lane by lane, and a column for each node
    /// whose value is still needed, a broker's or portfolio's outputs all at
    /// once) is the same.
    ///
    /// Errors as [`Program::backtest_panel_long`], plus
    /// [`TickError::OutputIndex`] for an index that is not an output.
    ///
    /// ```
    /// use weir_signals::Program;
    ///
    /// // two outputs: `cs_demean(close)` and `close` itself
    /// let ir = "weir-ir 7\nsignal demeaned\ninput 0 close Price\noutput 0 value Price\n\
    ///           output 1 close Price\ninputs 1\nlanes 1\nnodes 4\ninput 0 1 0.0\nconst 0 1 nan\n\
    ///           const 0 1 nan\ncs_demean 3 0 1 2 0\noutputs 2 3 0\n";
    /// let program = Program::from_ir(ir)?;
    /// let (row, lane, close) = ([0, 0, 1], [1, 0, 0], [20.0, 10.0, 11.0]);
    /// let mut all = [0.0; 6];
    /// program.backtest_panel_long(&[&close], &row, &lane, 2, 2, &mut all)?;
    /// let mut value = [0.0; 3]; // output 0 alone
    /// program.backtest_panel_long_outputs(&[&close], &row, &lane, 2, 2, &[0], &mut value)?;
    /// assert_eq!(value, [5.0, -5.0, 0.0]);
    /// assert_eq!(value, all[..3]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn backtest_panel_long_outputs(&self, inputs: &[&[f64]], row: &[usize], lane: &[usize], lanes: usize,
                                       rows: usize, outputs: &[usize], out: &mut [f64])
                                       -> Result<PanelOverflows, TickError> {
        self.panel_long(inputs, row, lane, lanes, rows, Some(outputs), out)
    }

    /// `backtest_panel_long` with an optional output selection: the checks, then the run.
    #[allow(clippy::too_many_arguments)]
    fn panel_long(&self, inputs: &[&[f64]], row: &[usize], lane: &[usize], lanes: usize, rows: usize,
                  select: Option<&[usize]>, out: &mut [f64]) -> Result<PanelOverflows, TickError> {
        self.no_events()?;
        self.check_panel_long(inputs, row, lane, lanes, rows, select, out.len(), &[])?;
        let o = panel::run_long(&self.inner.ir, inputs, row, lane, lanes, rows, select, out, None);
        Ok(PanelOverflows { count: o.count, first: o.first })
    }

    /// The checks of a long panel's backtest, before anything runs. `last`:
    /// each lane's last value of every time input, lane after lane, where the
    /// cells continue a run in chunks (empty for a backtest).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn check_panel_long(&self, inputs: &[&[f64]], row: &[usize], lane: &[usize], lanes: usize,
                                   rows: usize, select: Option<&[usize]>, out_len: usize, last: &[f64])
                                   -> Result<(), TickError> {
        let (n, cells) = (self.inner.inputs.len(), row.len());
        let k = select.map_or(self.inner.outputs.len(), |s| s.len());
        if inputs.len() != n {
            return Err(TickError::InputCount { expected: n, got: inputs.len() });
        }
        if lane.len() != cells {
            return Err(TickError::CellsLength { expected: cells, got: lane.len() });
        }
        if let Some((input, c)) = inputs.iter().enumerate().find(|(_, c)| c.len() != cells) {
            return Err(TickError::ColumnLength { input, expected: cells, got: c.len() });
        }
        if let Some(&index) = select.and_then(|s| s.iter().find(|&&j| j >= self.inner.outputs.len())) {
            return Err(TickError::OutputIndex { index, outputs: self.inner.outputs.len() });
        }
        if out_len != cells.saturating_mul(k) {
            return Err(TickError::OutputCount { expected: cells.saturating_mul(k), got: out_len });
        }
        // each lane's last row so far: a repeat at the same row is a duplicate (rows never decrease)
        let mut seen = vec![usize::MAX; lanes];
        let mut previous = 0;
        for (cell, (&r, &l)) in row.iter().zip(lane).enumerate() {
            if r >= rows || l >= lanes {
                return Err(TickError::CellOutOfRange { cell, row: r, lane: l, rows, lanes });
            }
            if r < previous {
                return Err(TickError::CellsOutOfOrder { cell, row: r, previous });
            }
            if seen[l] == r {
                return Err(TickError::DuplicateCell { cell, row: r, lane: l });
            }
            seen[l] = r;
            previous = r;
        }
        drop(seen);
        // timestamps lane by lane, in row order: the same checks, in the same order, as `backtest_panel`
        if !self.inner.time_inputs.is_empty() {
            let mut first = vec![0usize; lanes + 1];
            for &l in lane {
                first[l + 1] += 1;
            }
            for l in 0..lanes {
                first[l + 1] += first[l];
            }
            let mut by_lane = vec![0usize; cells];
            let mut cursor = first[..lanes].to_vec();
            for (i, &l) in lane.iter().enumerate() {
                by_lane[cursor[l]] = i;
                cursor[l] += 1;
            }
            let k = self.inner.time_inputs.len();
            let before = |l: usize, j: usize| last.get(l * k + j).copied().unwrap_or(f64::NEG_INFINITY);
            for (j, &input) in self.inner.time_inputs.iter().enumerate() {
                for l in 0..lanes {
                    let mut last = before(l, j);
                    for &i in &by_lane[first[l]..first[l + 1]] {
                        let got = inputs[input][i];
                        if got.is_nan() {
                            return Err(TickError::LaneTimeIsNan { input, lane: l, row: Some(row[i]) });
                        }
                        if got < last {
                            return Err(TickError::LaneTimeWentBack { input, lane: l, row: Some(row[i]), last, got });
                        }
                        last = got;
                    }
                }
            }
            if !self.inner.ir.tf.is_empty() {
                let lane_rows = |l: usize| by_lane[first[l]..first[l + 1]].iter().map(|&i| (row[i], i));
                self.check_panel_timeframes(inputs, lanes, lane_rows, before)?;
            }
        }
        Ok(())
    }

    /// A fresh live panel: no lanes and no rows yet. See [`PanelStream`].
    pub fn panel_stream(&self) -> PanelStream {
        PanelStream {
            rows: panel::Rows::new(&self.inner.ir),
            last_time: Vec::new(),
            ticks: 0,
            program: self.clone(),
            events: event_api::PanelEvents::new(&self.inner.ir),
            split_memo: Vec::new(),
        }
    }

    /// The timeframes' checks on whole timestamp columns (design 0018, §3.6
    /// and §3.7), continuing from `last` (one per time input; empty for a
    /// backtest): no two rows closer than the timeframe's bar, then every row
    /// inside each calendar table's range.
    fn check_timeframes(&self, columns: &[&[f64]], last: &[f64]) -> Result<(), TickError> {
        let inner = &self.inner;
        for c in &inner.ir.tf {
            if let Some(k) = inner.time_inputs.iter().position(|&i| i == c.input) {
                let mut prev = last.get(k).copied().unwrap_or(f64::NEG_INFINITY);
                for (row, &got) in columns[c.input].iter().enumerate() {
                    if got - prev < c.bar {
                        return Err(TickError::TooClose { input: c.input, lane: None, row: Some(row), last: prev, got,
                                                         bar: c.bar });
                    }
                    prev = got;
                }
            }
        }
        for c in &inner.ir.tf {
            for (lo, hi, from) in c.ranges() {
                for (row, &got) in columns[c.input].iter().enumerate() {
                    if (got >= from || got.is_nan()) && !(lo <= got && got < hi) {
                        return Err(TickError::CalendarRange { input: c.input, lane: None, row: Some(row), got,
                                                              lo, hi });
                    }
                }
            }
        }
        Ok(())
    }

    /// The same checks on a panel: `lane_rows(l)` lists lane l's present
    /// cells in time order as `(grid row, index in the columns)`. The spacing
    /// is checked lane by lane, the range in time order, as the Python engine
    /// reports them. `before(l, j)`: lane l's last value of time input j
    /// (a position in `time_inputs`) before these cells.
    fn check_panel_timeframes<I: Iterator<Item = (usize, usize)>>(&self, columns: &[&[f64]], lanes: usize,
                                                                   lane_rows: impl Fn(usize) -> I,
                                                                   before: impl Fn(usize, usize) -> f64)
                                                                   -> Result<(), TickError> {
        let inner = &self.inner;
        for c in &inner.ir.tf {
            let Some(j) = inner.time_inputs.iter().position(|&i| i == c.input) else { continue };
            for lane in 0..lanes {
                let mut prev = before(lane, j);
                for (row, i) in lane_rows(lane) {
                    let got = columns[c.input][i];
                    if got - prev < c.bar {
                        return Err(TickError::TooClose { input: c.input, lane: Some(lane), row: Some(row), last: prev,
                                                         got, bar: c.bar });
                    }
                    prev = got;
                }
            }
        }
        // the range: the earliest row outside it, in time order (the lowest lane on a tie), as Python reports it
        for c in &inner.ir.tf {
            for (lo, hi, from) in c.ranges() {
                let mut first: Option<(usize, usize, f64)> = None;
                for lane in 0..lanes {
                    for (row, i) in lane_rows(lane) {
                        let got = columns[c.input][i];
                        if (got >= from || got.is_nan()) && !(lo <= got && got < hi) {
                            let earlier = match first {
                                Some((r, l, _)) => (row, lane) < (r, l),
                                None => true,
                            };
                            if earlier {
                                first = Some((row, lane, got));
                            }
                            break; // later rows of this lane come later in time
                        }
                    }
                }
                if let Some((row, lane, got)) = first {
                    return Err(TickError::CalendarRange { input: c.input, lane: Some(lane), row: Some(row), got,
                                                          lo, hi });
                }
            }
        }
        Ok(())
    }

    /// The timeframes' checks on one tick (or one lane's row), against the
    /// last accepted timestamps: nothing has changed yet.
    #[inline]
    fn check_tick(&self, values: &[f64], last: &[f64], lane: Option<usize>) -> Result<(), TickError> {
        let inner = &self.inner;
        for c in &inner.ir.tf {
            if let Some(k) = inner.time_inputs.iter().position(|&i| i == c.input) {
                let (got, prev) = (values[c.input], last.get(k).copied().unwrap_or(f64::NEG_INFINITY));
                if got - prev < c.bar {
                    return Err(TickError::TooClose { input: c.input, lane, row: None, last: prev, got, bar: c.bar });
                }
            }
        }
        for c in &inner.ir.tf {
            for (lo, hi, from) in c.ranges() {
                let got = values[c.input];
                if (got >= from || got.is_nan()) && !(lo <= got && got < hi) {
                    return Err(TickError::CalendarRange { input: c.input, lane, row: None, got, lo, hi });
                }
            }
        }
        Ok(())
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
/// original would, and keeps the room reserved by
/// [`Stream::reserve_time_windows`].
///
/// **Allocation and panics.** `update` and `update_into` never allocate and
/// never panic, including when they reject a call, except that a time window
/// allocates when it holds more points than it ever has (see
/// [`Stream::reserve_time_windows`]). `warmup`, `warmup_into` and `clone`
/// may allocate.
#[derive(Clone, Debug)]
pub struct Stream {
    program: Program,
    rows: stream::Rows,
    /// The latest accepted value of each timestamp input.
    last_time: Vec<f64>,
    ticks: u64,
    /// The node of the first output, read on every `update`.
    first: usize,
    /// The event inputs' state (design 0023); `None` for a program without one.
    events: Option<Box<event_api::StreamEvents>>,
    /// Design 0020, phase 3: what a live process derives a bar's `_split` from (opaque bytes Weir's Python package
    /// writes), kept in snapshots of a program whose broker splits.
    split_memo: Vec<u8>,
    /// Design 0038, phase 3: the futures chain stage's live state; `None` for a program without a chain.
    chain: Option<Box<chain_api::ChainLive>>,
}

#[deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable)]
impl Stream {
    /// One tick: `inputs` holds one value per input. Returns the first output
    /// (the only one for most signals).
    ///
    /// A [`TickError`] leaves the stream exactly as it was.
    #[inline]
    pub fn update(&mut self, inputs: &[f64]) -> Result<f64, TickError> {
        self.accept(inputs)?;
        self.tick_row(inputs);
        Ok(self.rows.output(self.first))
    }

    /// One accepted row; a program with event inputs first takes the visible events (design 0023, §3.3).
    #[inline]
    fn tick_row(&mut self, inputs: &[f64]) {
        match &mut self.events {
            Some(ev) => ev.tick(&self.program.inner.ir, &mut self.rows, inputs),
            None => self.rows.tick(inputs),
        }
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
        self.tick_row(inputs);
        for (o, &i) in out.iter_mut().zip(&self.program.inner.ir.outputs) {
            *o = self.rows.output(i);
        }
        Ok(())
    }

    /// Feed history tick by tick, e.g. at start-up to fill the windows.
    /// `columns` holds one column per input, all the same length. Everything
    /// is checked before the first tick runs, so an error changes nothing.
    ///
    /// ```
    /// use weir_signals::Program;
    ///
    /// // `close - lag(close, 1)`
    /// let ir = "weir-ir 7\nsignal change\ninput 0 close Price\noutput 0 value Price\n\
    ///           inputs 1\nnodes 3\ninput 0 1 0.0\nlag 1 0 1 1.0\nsub 2 0 1 0\noutput 2\n";
    /// let mut stream = Program::from_ir(ir)?.stream();
    /// stream.warmup(&[&[99.0, 100.0]])?;
    /// assert_eq!(stream.ticks(), 2);
    /// assert_eq!(stream.update(&[101.5])?, 1.5); // the first live tick already has history
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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
                out[j * t + i] = rows.output(node);
            }
        });
        Ok(())
    }

    /// Reserve room for `n` points in every time window (`TimeSum`,
    /// `TimeVar`, `TimeExt`: the rolling sums, means, variances, minima and
    /// maxima over a duration), so that `update` doesn't allocate until a
    /// window holds more than `n` points. A window over `w` microseconds
    /// holds at most as many points as ticks arrive within `w`.
    ///
    /// Growth past `n` stays correct, just not allocation-free. Programs
    /// without time windows have nothing to reserve. Call it once, at
    /// start-up; it allocates.
    pub fn reserve_time_windows(&mut self, n: usize) {
        self.rows.reserve_time_windows(n);
        self.reserve_event_windows(n);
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

    /// The splits memo (design 0020, phase 3): opaque bytes a live process keeps in this stream's snapshots, for a
    /// program whose broker or portfolio splits. What Weir's Python package derives `_split` from live.
    #[doc(hidden)]
    pub fn split_memo(&self) -> &[u8] {
        &self.split_memo
    }

    /// Replace the splits memo. Allocates; never on the tick path.
    #[doc(hidden)]
    pub fn set_split_memo(&mut self, memo: &[u8]) {
        self.split_memo.clear();
        self.split_memo.extend_from_slice(memo);
    }

    /// The stream's exact state as bytes: a snapshot (design 0006, D7).
    /// [`Stream::restore`] turns it back into a stream that continues bit
    /// for bit as this one would, so a live process can restart without
    /// replaying its history. The bytes hold every kernel's state, the
    /// timestamps last seen, the tick and overflow counts, and the program's
    /// fingerprint, under a checksum; the format is in `docs/rust.md`.
    ///
    /// Allocates the returned vector; [`Stream::snapshot_into`] writes into
    /// a buffer of yours instead. Never on the tick path.
    pub fn snapshot(&self) -> Vec<u8> {
        let mut out = vec![0u8; self.snapshot_len()];
        let n = self.write_snapshot(&mut out);
        out.truncate(n);
        out
    }

    /// The length in bytes of the snapshot [`Stream::snapshot`] would give
    /// now. It changes as the windows that keep a varying number of points
    /// (time windows, rolling minima and maxima) gain or lose them, by 16
    /// bytes a point. Doesn't allocate.
    pub fn snapshot_len(&self) -> usize {
        self.write_snapshot(&mut [])
    }

    /// Write the snapshot into `out` and return its length; the bytes after
    /// it are left as they were. A buffer shorter than the snapshot is
    /// [`SnapshotError::BufferTooSmall`], with the length needed (its
    /// contents are then unspecified). Never allocates.
    pub fn snapshot_into(&self, out: &mut [u8]) -> Result<usize, SnapshotError> {
        let got = out.len();
        let needed = self.write_snapshot(out);
        if needed > got {
            return Err(SnapshotError::BufferTooSmall { needed, got });
        }
        Ok(needed)
    }

    /// A stream with the state in `bytes`, a snapshot taken by
    /// [`Stream::snapshot`] from a stream of `program` (the same program:
    /// the fingerprints must match). It continues bit for bit as the stream
    /// that took the snapshot would have.
    ///
    /// Any bytes give a stream or a [`SnapshotError`], never a panic: a
    /// snapshot of another program is [`SnapshotError::WrongProgram`], any
    /// changed byte (the checksum) or impossible state is
    /// [`SnapshotError::Corrupt`], and cut-short bytes are
    /// [`SnapshotError::Truncated`]. Restoring allocates, and doesn't keep a
    /// reservation made with [`Stream::reserve_time_windows`]: reserve again
    /// after restoring.
    pub fn restore(program: &Program, bytes: &[u8]) -> Result<Stream, SnapshotError> {
        let inner = &program.inner;
        let (mut r, header) =
            snapshot::open(bytes, snapshot::Kind::Stream, inner.ir.fingerprint, &inner.time_inputs)?;
        let mut stream = program.stream();
        stream.ticks = header.ticks;
        stream.rows.overflow = kernels::Overflow { count: header.overflow.0, first_row: header.overflow.1 };
        for last in &mut stream.last_time {
            *last = r.f64()?;
            r.check(!last.is_nan(), "a NaN timestamp")?;
        }
        ir::load_ops(&mut stream.rows.ops, &mut r)?;
        stream.restore_events(&mut r)?;
        if ir::splits(&inner.ir.ops) {
            stream.split_memo = ir::load_splits_memo(&mut r)?;
        }
        stream.restore_chain_state(&mut r)?;
        r.finish()?;
        Ok(stream)
    }

    /// Write the snapshot into `out`, as far as it fits; returns its full length.
    fn write_snapshot(&self, out: &mut [u8]) -> usize {
        let inner = &self.program.inner;
        let mut w = snapshot::Writer::new(out);
        let o = &self.rows.overflow;
        w.header(snapshot::Kind::Stream, inner.ir.fingerprint, &inner.time_inputs, self.ticks, (o.count, o.first_row));
        for &t in &self.last_time {
            w.f64(t);
        }
        ir::save_ops(&self.rows.ops, &mut w);
        self.snapshot_events(&mut w);
        if ir::splits(&inner.ir.ops) {
            ir::save_splits_memo(&self.split_memo, &mut w);
        }
        self.snapshot_chain(&mut w);
        w.seal()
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
        if !inner.ir.tf.is_empty() {
            self.program.check_tick(inputs, &self.last_time, None)?;
        }
        if let Some(ev) = &mut self.events {
            ev.accept(&inner.ir, &inner.time_inputs, inputs, &self.last_time)?;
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
        self.program.check_timeframes(columns, &self.last_time)?;
        if let Some(ev) = &self.events {
            // each row joined to the event inputs (design 0023, §3.1), from the stream's last row
            let inner = &self.program.inner;
            let mut last = self.last_time.clone();
            let mut row = vec![0.0f64; columns.len()];
            for i in 0..t {
                for (r, c) in row.iter_mut().zip(columns) {
                    *r = c[i];
                }
                ev.check_row(&inner.ir, &inner.time_inputs, &row, &last, i)?;
                for (l, &input) in last.iter_mut().zip(&inner.time_inputs) {
                    *l = row[input];
                }
            }
            ev.check_actions(&inner.ir, &inner.time_inputs, columns, &self.last_time, t)?;
        }
        Ok(t)
    }

    /// Run `t` checked rows, calling `each(rows, i)` after row `i`.
    fn feed(&mut self, columns: &[&[f64]], t: usize, mut each: impl FnMut(&stream::Rows, usize)) {
        let mut row = vec![0.0f64; columns.len()];
        let mut last = self.last_time.clone();
        for i in 0..t {
            for (r, c) in row.iter_mut().zip(columns) {
                *r = c[i];
            }
            if let Some(ev) = &mut self.events {
                let inner = &self.program.inner;
                // checked by `rows_of_history`
                let _ = ev.accept(&inner.ir, &inner.time_inputs, &row, &last);
                for (l, &input) in last.iter_mut().zip(&inner.time_inputs) {
                    *l = row[input];
                }
            }
            self.tick_row(&row);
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

/// Live state for a panel (design 0004): one call per timestamp, with the
/// cross-section of instruments present at it.
///
/// Each instrument is a *lane*, numbered in the order it was first seen; that
/// order breaks ties in `cs_top` / `cs_bottom` and orders the sums, so a
/// backtest must number its lanes the same way (Weir's Python package does:
/// by first timestamp, then by name). A lane has its own kernel state and
/// steps only when it is present. A new lane starts with fresh state, exactly
/// the state a backtest gives an instrument before its first row; a delisted
/// lane simply stays absent.
///
/// `Clone` makes an independent copy.
///
/// **Allocation and panics.** `update` never panics. It allocates only when
/// it adds lanes (each new lane's kernel state; [`PanelStream::reserve_lanes`]
/// reserves the shared scratch space) and when a time window grows past the
/// most points it has held ([`PanelStream::reserve_time_windows`]). Steady
/// state cross-sections, and rejected calls, allocate nothing.
#[derive(Clone, Debug)]
pub struct PanelStream {
    program: Program,
    rows: panel::Rows,
    /// The latest accepted value of each timestamp input, per lane.
    last_time: Vec<Vec<f64>>,
    ticks: u64,
    /// The event inputs' state (design 0023); `None` for a program without one.
    events: Option<Box<event_api::PanelEvents>>,
    /// Design 0020, phase 3: as `Stream`'s.
    split_memo: Vec<u8>,
}

#[deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable)]
impl PanelStream {
    /// One timestamp's cross-section. `presence` has one entry per lane and
    /// says which lanes are in it; giving more lanes than the stream has adds
    /// lanes with fresh state (a listing), fewer is a [`TickError::LaneCount`].
    /// With N lanes, `values` holds N rows of inputs, lane-major (input c of
    /// lane l is `values[l * inputs + c]`; absent lanes' values are ignored),
    /// and `out` gets N rows of outputs (output j of lane l is
    /// `out[l * outputs + j]`, NaN for an absent lane).
    ///
    /// A [`TickError`] leaves the stream exactly as it was. Adding a lane
    /// allocates (see [`PanelStream::reserve_lanes`]); otherwise the call
    /// allocates no more than [`Stream::update`] does: nothing, unless a time
    /// window grows past the most points it has held.
    ///
    /// ```
    /// use weir_signals::{Program, TickError};
    ///
    /// // `cs_demean(close)`: each lane's close minus the mean of the lanes present
    /// let ir = "weir-ir 7\nsignal demeaned\ninput 0 close Price\noutput 0 value Price\n\
    ///           inputs 1\nlanes 1\nnodes 4\ninput 0 1 0.0\nconst 0 1 nan\nconst 0 1 nan\n\
    ///           cs_demean 3 0 1 2 0\noutput 3\n";
    /// let mut live = Program::from_ir(ir)?.panel_stream();
    ///
    /// let mut out = [0.0; 2];
    /// live.update(&[10.0, 20.0], &[true, true], &mut out)?;
    /// assert_eq!(out, [-5.0, 5.0]);
    ///
    /// // A third instrument lists; lane 0 is absent from this cross-section.
    /// let mut out = [0.0; 3];
    /// live.update(&[0.0, 21.0, 31.0], &[false, true, true], &mut out)?;
    /// assert!(out[0].is_nan());
    /// assert_eq!(&out[1..], &[-5.0, 5.0]);
    /// assert_eq!(live.lanes(), 3);
    ///
    /// // Lanes are never removed: fewer than before is rejected, and nothing changes.
    /// let err = live.update(&[1.0, 2.0], &[true, true], &mut [0.0; 2]).unwrap_err();
    /// assert_eq!(err, TickError::LaneCount { lanes: 3, got: 2 });
    /// assert_eq!(live.ticks(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn update(&mut self, values: &[f64], presence: &[bool], out: &mut [f64]) -> Result<(), TickError> {
        self.update_listings(values, presence, &[], out)
    }

    /// [`PanelStream::update`] for a program with event inputs whose new lanes take listings (design 0023, D7):
    /// `listings` pairs a new lane (one this cross-section adds) with a listing ([`PanelStream::push_listing`]),
    /// whose events become the lane's, all visible on its first row; those listings are removed (the others
    /// move down). Besides `update`'s checks, rejected before anything changes: a present lane's row that its
    /// event inputs can't join ([`TickError::EventRow`]), a cross-section a global input can't step on
    /// ([`TickError::GlobalEventRows`]), and a listing given to a lane that isn't new, or twice
    /// ([`TickError::BadListing`]).
    pub fn update_listings(&mut self, values: &[f64], presence: &[bool], listings: &[(usize, usize)],
                           out: &mut [f64]) -> Result<(), TickError> {
        let inner = &self.program.inner;
        let (n_in, k, lanes) = (inner.inputs.len(), inner.outputs.len(), presence.len());
        if lanes < self.rows.lanes() {
            return Err(TickError::LaneCount { lanes: self.rows.lanes(), got: lanes });
        }
        let n_values = lanes.saturating_mul(n_in);
        if values.len() != n_values {
            return Err(TickError::InputCount { expected: n_values, got: values.len() });
        }
        let n_out = lanes.saturating_mul(k);
        if out.len() != n_out {
            return Err(TickError::OutputCount { expected: n_out, got: out.len() });
        }
        for (lane, _) in presence.iter().enumerate().filter(|(_, &p)| p) {
            for (t, &input) in inner.time_inputs.iter().enumerate() {
                let got = values[lane * n_in + input];
                let last = self.last_time.get(lane).map_or(f64::NEG_INFINITY, |v| v[t]);
                if got.is_nan() {
                    return Err(TickError::LaneTimeIsNan { input, lane, row: None });
                }
                if got < last {
                    return Err(TickError::LaneTimeWentBack { input, lane, row: None, last, got });
                }
            }
            if !inner.ir.tf.is_empty() {
                // a timeframe's checks (design 0018), lane by lane after the lane's timestamps, as Python's
                let last = self.last_time.get(lane).map_or(&[][..], |v| &v[..]);
                self.program.check_tick(&values[lane * n_in..(lane + 1) * n_in], last, Some(lane))?;
            }
        }
        self.accept_events(values, presence, listings)?;
        let n_time = self.program.inner.time_inputs.len();
        while self.rows.lanes() < lanes {
            let lane = self.rows.lanes();
            self.rows.add_lane();
            self.last_time.push(vec![f64::NEG_INFINITY; n_time]);
            let sources = listings.iter().find(|&&(l, _)| l == lane).and_then(|&(_, j)| self.listing_sources(j));
            self.add_lane_events(sources);
        }
        self.retire_listings(listings);
        let inner = &self.program.inner;
        for (lane, _) in presence.iter().enumerate().filter(|(_, &p)| p) {
            for (t, &input) in inner.time_inputs.iter().enumerate() {
                self.last_time[lane][t] = values[lane * n_in + input];
            }
        }
        self.advance_events(values, presence);
        match &self.events {
            Some(ev) => self.rows.tick(ev.row_values(), presence),
            None => self.rows.tick(values, presence),
        }
        self.done_events(presence);
        self.ticks += 1;
        let inner = &self.program.inner;
        for (lane, &p) in presence.iter().enumerate() {
            for (j, &node) in inner.ir.outputs.iter().enumerate() {
                out[lane * k + j] = if p { self.rows.output(lane, node) } else { f64::NAN };
            }
        }
        Ok(())
    }

    /// Add a lane with fresh state (a listing) and return its number. Allocates.
    pub fn add_lane(&mut self) -> usize {
        self.rows.add_lane();
        self.last_time.push(vec![f64::NEG_INFINITY; self.program.inner.time_inputs.len()]);
        self.add_lane_events(None);
        self.rows.lanes() - 1
    }

    /// A live portfolio's orders for the next open (design 0015, D13), one
    /// per lane, into `out`: the signed units to send, 0 for none. They are
    /// the `order` output of each lane (the rebalance just decided), except
    /// after the account went bust: then every lane still holding units, an
    /// absent one included, has `-units` (its liquidation), until it fills.
    /// Read them after [`PanelStream::update`]. Returns `Ok(false)`, writing
    /// nothing, for a program without a portfolio, and a
    /// [`TickError::OutputCount`] unless `out` has one entry per lane.
    /// Never allocates or panics.
    ///
    /// ```
    /// # use weir_signals::Program;
    /// # let ir = "weir-ir 7\nsignal demeaned\ninput 0 close Price\noutput 0 value Price\n\
    /// #           inputs 1\nlanes 1\nnodes 4\ninput 0 1 0.0\nconst 0 1 nan\nconst 0 1 nan\n\
    /// #           cs_demean 3 0 1 2 0\noutput 3\n";
    /// let live = Program::from_ir(ir)?.panel_stream();
    /// let mut orders = vec![0.0; live.lanes()];
    /// assert!(!live.portfolio_orders(&mut orders)?); // not a portfolio
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn portfolio_orders(&self, out: &mut [f64]) -> Result<bool, TickError> {
        let lanes = self.rows.lanes();
        if out.len() != lanes {
            return Err(TickError::OutputCount { expected: lanes, got: out.len() });
        }
        Ok(self.rows.portfolio_orders(out))
    }

    /// Reserve room for `lanes` lanes in total, so that the scratch space
    /// doesn't grow when they are added. Each new lane still allocates its
    /// own kernel state.
    pub fn reserve_lanes(&mut self, lanes: usize) {
        self.rows.reserve(lanes);
        self.last_time.reserve(lanes.saturating_sub(self.last_time.len()));
    }

    /// Reserve room for `n` points in every time window of every lane, and of
    /// every lane added later (see [`Stream::reserve_time_windows`]).
    pub fn reserve_time_windows(&mut self, n: usize) {
        self.rows.reserve_time_windows(n);
        self.reserve_event_windows(n);
    }

    /// The panel's exact state as bytes: a snapshot, as [`Stream::snapshot`].
    /// It holds every lane (every instrument that has listed, present now or
    /// not) with its kernels' state and last timestamps, so lanes listing
    /// after a restore get the numbers they would have had.
    pub fn snapshot(&self) -> Vec<u8> {
        let mut out = vec![0u8; self.snapshot_len()];
        let n = self.write_snapshot(&mut out);
        out.truncate(n);
        out
    }

    /// The length of [`PanelStream::snapshot`]'s bytes now. Doesn't allocate.
    pub fn snapshot_len(&self) -> usize {
        self.write_snapshot(&mut [])
    }

    /// Write the snapshot into `out`, as [`Stream::snapshot_into`]. Never allocates.
    pub fn snapshot_into(&self, out: &mut [u8]) -> Result<usize, SnapshotError> {
        let got = out.len();
        let needed = self.write_snapshot(out);
        if needed > got {
            return Err(SnapshotError::BufferTooSmall { needed, got });
        }
        Ok(needed)
    }

    /// A panel stream with the state in `bytes`, a snapshot taken by
    /// [`PanelStream::snapshot`] from a panel stream of `program`. As
    /// [`Stream::restore`]: never panics, allocates, and doesn't keep
    /// reservations ([`PanelStream::reserve_lanes`],
    /// [`PanelStream::reserve_time_windows`]).
    pub fn restore(program: &Program, bytes: &[u8]) -> Result<PanelStream, SnapshotError> {
        let inner = &program.inner;
        let (mut r, header) = snapshot::open(bytes, snapshot::Kind::Panel, inner.ir.fingerprint, &inner.time_inputs)?;
        let mut panel = program.panel_stream();
        panel.ticks = header.ticks;
        panel.rows.overflow = kernels::Overflow { count: header.overflow.0, first_row: header.overflow.1 };
        // each lane takes at least a tag per node, so the count can't ask for more than the bytes hold
        let lanes = r.len(inner.ir.ops.len())?;
        panel.reserve_lanes(lanes);
        for lane in 0..lanes {
            panel.add_lane();
            for last in &mut panel.last_time[lane] {
                *last = r.f64()?;
                r.check(!last.is_nan(), "a NaN timestamp")?;
            }
            ir::load_ops(panel.rows.lane_ops_mut(lane), &mut r)?;
            panel.restore_lane_events(lane, &mut r)?;
        }
        panel.restore_events(&mut r)?;
        if ir::splits(&inner.ir.ops) {
            // before the portfolios, which `portfolio.snapshot_state` reads at the end
            panel.split_memo = ir::load_splits_memo(&mut r)?;
        }
        panel.rows.load_cross(&mut r)?;
        r.finish()?;
        Ok(panel)
    }

    fn write_snapshot(&self, out: &mut [u8]) -> usize {
        let inner = &self.program.inner;
        let mut w = snapshot::Writer::new(out);
        let o = &self.rows.overflow;
        w.header(snapshot::Kind::Panel, inner.ir.fingerprint, &inner.time_inputs, self.ticks, (o.count, o.first_row));
        w.usize(self.rows.lanes());
        for (lane, last) in self.last_time.iter().enumerate() {
            for &t in last {
                w.f64(t);
            }
            ir::save_ops(self.rows.lane_ops(lane), &mut w);
            self.snapshot_lane_events(lane, &mut w);
        }
        self.snapshot_events(&mut w);
        if ir::splits(&inner.ir.ops) {
            ir::save_splits_memo(&self.split_memo, &mut w); // before the portfolios (`portfolio.snapshot_state`)
        }
        self.rows.save_cross(&mut w);
        w.seal()
    }

    /// The number of lanes (instruments) so far.
    pub fn lanes(&self) -> usize {
        self.rows.lanes()
    }

    /// The splits memo (design 0020, phase 3): opaque bytes a live process keeps in this stream's snapshots, for a
    /// program whose broker or portfolio splits. What Weir's Python package derives `_split` from live.
    #[doc(hidden)]
    pub fn split_memo(&self) -> &[u8] {
        &self.split_memo
    }

    /// Replace the splits memo. Allocates; never on the tick path.
    #[doc(hidden)]
    pub fn set_split_memo(&mut self, memo: &[u8]) {
        self.split_memo.clear();
        self.split_memo.extend_from_slice(memo);
    }

    /// The number of cross-sections this stream has accepted.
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
    /// The IR is well formed but uses a feature this engine does not run.
    /// No program this engine reads gives it today (cross-sectional `cs_*`
    /// ops, the last such feature, run since design 0004's phase 3); it is
    /// kept for features added later.
    Unsupported {
        /// The 1-based line of the first unsupported op.
        line: usize,
        /// The op.
        op: String,
    },
    /// The program needs something only Weir's Python package computes: a
    /// calendar field such as `hour(t, tz)` given by a `derived` line in a
    /// file older than IR 24. Since IR 24 (LUC-119) `signal.save()` writes
    /// each field with its zone's offsets or its session calendar, and this
    /// engine computes it; a pre-24 file with a `derived` line was written by
    /// hand.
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
                if (*min..=*max).contains(found) && ir::RESERVED_VERSIONS.contains(found) {
                    // numbers other designs hold: no released engine reads them yet
                    write!(f, " except {}, which are reserved for designs this engine doesn't have yet",
                           ir::RESERVED_VERSIONS.map(|v| v.to_string()).join(" and "))?;
                }
                if let Some(w) = writer {
                    write!(f, "; the file was written by {w}")?;
                }
                if found > max || ir::RESERVED_VERSIONS.contains(found) {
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
            LoadError::Unsupported { line, op } => {
                write!(f, "line {line}: `{op}` is not supported by this engine; use the Python engine")
            }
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
    /// A panel's presence mask has the wrong length (it must hold `lanes * rows` values).
    PresenceLength {
        /// The length it must have.
        expected: usize,
        /// Its length.
        got: usize,
    },
    /// A [`PanelStream`] call gave fewer lanes than the stream already has.
    /// Lanes are never removed: a delisted instrument stays, absent.
    LaneCount {
        /// The stream's lanes.
        lanes: usize,
        /// The lanes the call gave.
        got: usize,
    },
    /// One lane's timestamp is older than that lane's previous one.
    LaneTimeWentBack {
        /// The timestamp input.
        input: usize,
        /// The lane.
        lane: usize,
        /// For a backtest, the grid row; `None` for a single cross-section.
        row: Option<usize>,
        /// The lane's previous timestamp, in microseconds.
        last: f64,
        /// The rejected timestamp.
        got: f64,
    },
    /// A present lane's timestamp is NaN.
    LaneTimeIsNan {
        /// The timestamp input.
        input: usize,
        /// The lane.
        lane: usize,
        /// For a backtest, the grid row; `None` for a single cross-section.
        row: Option<usize>,
    },
    /// [`Program::backtest_panel_long`]: the lane list's length differs from the row list's.
    CellsLength {
        /// The row list's length (the number of cells).
        expected: usize,
        /// The lane list's length.
        got: usize,
    },
    /// [`Program::backtest_panel_long`]: a cell's row or lane is outside the grid.
    CellOutOfRange {
        /// The cell.
        cell: usize,
        /// Its grid row.
        row: usize,
        /// Its lane.
        lane: usize,
        /// The grid's rows.
        rows: usize,
        /// The grid's lanes.
        lanes: usize,
    },
    /// [`Program::backtest_panel_long`]: the cells are not timestamp-major (a
    /// cell's row is before the previous cell's).
    CellsOutOfOrder {
        /// The cell.
        cell: usize,
        /// Its grid row.
        row: usize,
        /// The previous cell's grid row.
        previous: usize,
    },
    /// [`Program::backtest_panel_long`]: two cells at the same row and lane.
    DuplicateCell {
        /// The second of the two cells.
        cell: usize,
        /// Their grid row.
        row: usize,
        /// Their lane.
        lane: usize,
    },
    /// [`Program::backtest_panel_long_outputs`]: an index in the output
    /// selection that is not one of the program's outputs.
    OutputIndex {
        /// The index given.
        index: usize,
        /// The program's output count.
        outputs: usize,
    },
    /// A timestamp outside the range of a timeframe's calendar table
    /// (design 0018, §3.7): a row there can't be put in a bucket. A program
    /// saved with a calendar whose range covers the data runs it. A cost
    /// timetable's range (design 0039), a calendar field's zone (1970 to
    /// 2099 in its local time) or session calendar (LUC-119), and the calendar
    /// table of a broker's account rules (design 0037) are checked the same way.
    CalendarRange {
        /// The timestamp input.
        input: usize,
        /// The lane, for a panel; `None` otherwise.
        lane: Option<usize>,
        /// For history, the row (a panel's grid row); `None` for a single tick.
        row: Option<usize>,
        /// The rejected timestamp, in microseconds.
        got: f64,
        /// The table's range, `lo <= t < hi`.
        lo: f64,
        /// The end of the table's range (excluded).
        hi: f64,
    },
    /// A timestamp closer to the previous one than a timeframe's base bar
    /// (design 0018, §3.6): `bar` declares the base bars' length, and a
    /// shorter gap would close higher-timeframe bars early.
    TooClose {
        /// The timestamp input.
        input: usize,
        /// The lane, for a panel; `None` otherwise.
        lane: Option<usize>,
        /// For history, the row (a panel's grid row); `None` for a single tick.
        row: Option<usize>,
        /// The previous timestamp, in microseconds.
        last: f64,
        /// The rejected timestamp.
        got: f64,
        /// The bar length, in microseconds.
        bar: f64,
    },
    /// Design 0023: no event input with this index (or the program has none).
    NoEventInput {
        /// The index given.
        input: usize,
        /// The program's event inputs.
        inputs: usize,
    },
    /// An event with the wrong number of values ([`EventInput::values`]), or a table with the wrong number of
    /// field columns.
    EventValues {
        /// The event input.
        input: usize,
        /// The number it takes.
        expected: usize,
        /// The number given.
        got: usize,
    },
    /// An event's `known_at` is NaN, infinite, not a whole number of microseconds, or beyond 2^53 with the
    /// input's delay.
    EventTime {
        /// The event input.
        input: usize,
        /// For a table, the row; `None` for a push.
        row: Option<usize>,
        /// The rejected `known_at`.
        known_at: f64,
    },
    /// A push's `known_at` is before the last one pushed to the same input (and lane): within one input and
    /// instrument, events are pushed in order of `known_at`.
    EventTimeWentBack {
        /// The event input.
        input: usize,
        /// The last `known_at` pushed, in µs.
        last: f64,
        /// The rejected one.
        got: f64,
    },
    /// A revision lower than one already pushed (or earlier in the table) for the same period.
    EventRevision {
        /// The event input.
        input: usize,
        /// For a table, the row; `None` for a push.
        row: Option<usize>,
        /// The period.
        period: f64,
        /// The highest revision so far.
        last: f64,
        /// The rejected one.
        got: f64,
    },
    /// The event input's queue is full: the rows haven't taken its events yet. Reserve more with
    /// [`Stream::reserve_events`].
    EventQueueFull {
        /// The event input.
        input: usize,
        /// The queue's capacity.
        capacity: usize,
    },
    /// The adjust kernel of a program with adjusted prices (design 0020, §6.1) would hold more actions announced
    /// but not yet effective than its capacity after this row: 8 per lane unless reserved
    /// ([`Stream::reserve_actions`], [`PanelStream::reserve_actions`], or a backtest's
    /// [`Program::backtest_events_with_actions`]). Live, the update is refused and nothing changes; a backtest
    /// refuses the same row before running.
    ActionsFull {
        /// The `actions` event input.
        event: usize,
        /// The lane, for a panel.
        lane: Option<usize>,
        /// For a backtest, the row (a panel's grid row); `None` for a single tick.
        row: Option<usize>,
        /// The capacity.
        capacity: usize,
    },
    /// A capacity of 0 given to `reserve_actions` or `backtest_events_with_actions` (design 0020, §6.1): the adjust
    /// kernel holds at least one pending action. Nothing changes.
    ActionCapacity {
        /// The capacity given.
        capacity: usize,
    },
    /// An action pushed to, or in the table of, the `actions` input of a program with adjusted prices has an
    /// invalid field (design 0020): `effective` must be whole microseconds of at most 2^53 in magnitude, `split`
    /// and `roll` finite and positive, `cash` finite and at least 0, `gap` (a program with back-adjusted prices)
    /// finite.
    ActionValue {
        /// The `actions` event input.
        input: usize,
        /// For a table, the row; `None` for a push.
        row: Option<usize>,
        /// The field: 0 `effective`, 1 `split`, 2 `cash`, 3 `roll`, 4 `gap`.
        field: usize,
        /// The value given.
        value: f64,
    },
    /// A panel push for the wrong lane: a per-instrument input needs one of the lanes (an instrument with no
    /// lane yet takes [`PanelStream::push_listing`]), a global input none.
    EventLane {
        /// The event input.
        input: usize,
        /// The lane given.
        lane: Option<usize>,
        /// The panel's lanes.
        lanes: usize,
    },
    /// No listing with this number ([`PanelStream::push_listing`]).
    NoListing {
        /// The listing given.
        listing: usize,
        /// How many there are.
        listings: usize,
    },
    /// [`PanelStream::update_listings`]: a listing given to a lane this cross-section doesn't add, a lane or a
    /// listing given twice, or a listing that doesn't exist.
    BadListing {
        /// The lane.
        lane: usize,
        /// The listing.
        listing: usize,
    },
    /// A row its event input can't join (design 0023, §3.1); see [`EventRowReason`].
    EventRow {
        /// The event input.
        event: usize,
        /// Its timestamp input.
        input: usize,
        /// The lane, for a panel.
        lane: Option<usize>,
        /// For history, the row (a panel's grid row); `None` for a single tick.
        row: Option<usize>,
        /// The previous row's timestamp (`-inf` for none).
        last: f64,
        /// The rejected timestamp.
        got: f64,
        /// Why.
        reason: EventRowReason,
    },
    /// A cross-section a global event input can't step on (design 0023, D7); see [`GlobalEventReason`].
    GlobalEventRows {
        /// The event input.
        event: usize,
        /// Why.
        reason: GlobalEventReason,
    },
    /// A backtest of a program with event inputs needs one table per input ([`Program::backtest_events`]);
    /// [`Program::backtest`] and the other backtests take none.
    EventTables {
        /// The program's event inputs.
        expected: usize,
        /// The tables given.
        got: usize,
    },
    /// An event table's columns have different lengths.
    EventColumnLength {
        /// The event input.
        event: usize,
        /// The column: a field's index, then the period, the revision and the lanes.
        column: usize,
        /// The length of `known_at`.
        expected: usize,
        /// This column's length.
        got: usize,
    },
    /// An event table's lane column on a panel: an event for a lane outside the panel (`lane` `usize::MAX`: a
    /// per-instrument input's table without one on a panel, or one with lanes on a single instrument or for a
    /// global input).
    EventTableLane {
        /// The event input.
        event: usize,
        /// The row.
        row: usize,
        /// Its lane.
        lane: usize,
        /// The panel's lanes.
        lanes: usize,
    },
    /// An event's `period` is NaN, for an input that declares one.
    EventPeriod {
        /// The event input.
        event: usize,
        /// For a table, the row; `None` for a push.
        row: Option<usize>,
    },
    /// Design 0038: the chain stage refused a row (a backtest names the chain bar, `row`; live, nothing changed).
    Chain {
        /// The chain bar's index in a backtest's columns; `None` live.
        row: Option<usize>,
        /// The row's bar start, µs.
        t: f64,
        /// Why.
        reason: chain::Refusal,
    },
    /// Design 0038: input `input` of a futures program isn't one the chain stage gives (`usize::MAX`: the stream's
    /// program has such an input).
    ChainInput {
        /// The input.
        input: usize,
    },
}

impl fmt::Display for TickError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TickError::Chain { row: Some(row), reason, .. } => write!(f, "chain bar {row}: {reason}"),
            TickError::Chain { row: None, reason, .. } => write!(f, "{reason}"),
            TickError::ChainInput { input } => {
                write!(f, "input {input} isn't one a futures chain gives (the stage's columns, a timestamp or `_split`)")
            }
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
            TickError::PresenceLength { expected, got } => {
                write!(f, "the presence mask must hold {expected} values (lanes x rows), but holds {got}")
            }
            TickError::LaneCount { lanes, got } => write!(
                f,
                "the panel stream has {lanes} lanes, but the call gave {got}; lanes are never removed \
                 (a delisted instrument stays absent)"
            ),
            TickError::LaneTimeWentBack { input, lane, row, last, got } => {
                write!(f, "timestamp input {input} of lane {lane} went backwards")?;
                if let Some(row) = row {
                    write!(f, " at row {row}")?;
                }
                write!(f, ": {got:.0} us is before that lane's previous row ({last:.0} us)")
            }
            TickError::LaneTimeIsNan { input, lane, row: None } => {
                write!(f, "timestamp input {input} of lane {lane} is NaN")
            }
            TickError::LaneTimeIsNan { input, lane, row: Some(row) } => {
                write!(f, "timestamp input {input} of lane {lane} is NaN at row {row}")
            }
            TickError::CellsLength { expected, got } => {
                write!(f, "the lane list must hold one lane per cell ({expected}), but holds {got}")
            }
            TickError::CellOutOfRange { cell, row, lane, rows, lanes } => write!(
                f,
                "cell {cell} is at row {row} of lane {lane}, outside the grid of {rows} rows and {lanes} lanes"
            ),
            TickError::CellsOutOfOrder { cell, row, previous } => write!(
                f,
                "cell {cell} is at row {row}, before the previous cell's row {previous}: cells must be \
                 timestamp-major (sorted by row)"
            ),
            TickError::DuplicateCell { cell, row, lane } => {
                write!(f, "cell {cell} repeats row {row} of lane {lane}: each lane has at most one cell per row")
            }
            TickError::OutputIndex { index, outputs } => {
                write!(f, "output {index} was selected, but the program has {outputs} outputs (0 to {})",
                       outputs.saturating_sub(1))
            }
            TickError::CalendarRange { input, lane, row, got, lo, hi } => {
                write!(f, "timestamp input {input}")?;
                if let Some(lane) = lane {
                    write!(f, " of lane {lane}")?;
                }
                if let Some(row) = row {
                    write!(f, " at row {row}")?;
                }
                write!(f, " ({got:.0} us) is outside the calendar table of a timeframe, a cost timetable, a \
                           calendar field's zone or sessions, or account rules, which covers {lo:.0} to {hi:.0} us: \
                           save the program with a calendar whose range covers the data")
            }
            TickError::TooClose { input, lane, row, last, got, bar } => {
                write!(f, "timestamp input {input}")?;
                if let Some(lane) = lane {
                    write!(f, " of lane {lane}")?;
                }
                if let Some(row) = row {
                    write!(f, " at row {row}")?;
                }
                write!(f, " comes {:.0} us after the previous one ({last:.0} us), closer than a timeframe's bar \
                           ({bar:.0} us), which would close its bars early", got - last)
            }
            TickError::NoEventInput { input, inputs } => {
                write!(f, "no event input {input}: the program has {inputs}")
            }
            TickError::EventValues { input, expected, got } => {
                write!(f, "an event of event input {input} takes {expected} values (its fields, then its period and \
                           revision if declared), got {got}")
            }
            TickError::EventTime { input, row, known_at } => {
                write!(f, "event input {input}")?;
                if let Some(row) = row {
                    write!(f, " at row {row}")?;
                }
                write!(f, ": `known_at` must be whole microseconds below 2^53 (with the delay), not {known_at}")
            }
            TickError::EventTimeWentBack { input, last, got } => write!(
                f,
                "event input {input}: `known_at` went back ({got:.0} us after {last:.0} us); within one input and \
                 instrument, events are pushed in order of `known_at`"
            ),
            TickError::EventRevision { input, row, period, last, got } => {
                write!(f, "event input {input}")?;
                if let Some(row) = row {
                    write!(f, " at row {row}")?;
                }
                write!(f, ": `revision` goes down within the period {period:.0} ({got} after {last})")
            }
            TickError::EventQueueFull { input, capacity } => write!(
                f,
                "event input {input}'s queue is full ({capacity} events not yet visible): reserve more with \
                 `reserve_events`"
            ),
            TickError::ActionsFull { event, lane, row, capacity } => {
                write!(f, "event input {event} (actions)")?;
                if let Some(lane) = lane {
                    write!(f, ", lane {lane}")?;
                }
                if let Some(row) = row {
                    write!(f, ", row {row}")?;
                }
                write!(f, ": more than {capacity} actions announced and not yet effective; reserve more with \
                           `reserve_actions`")
            }
            TickError::ActionCapacity { capacity } => {
                write!(f, "`reserve_actions` takes a whole number of actions, at least 1, not {capacity}")
            }
            TickError::ActionValue { input, row, field, value } => {
                let (name, rule) = match field {
                    0 => ("effective", "whole microseconds of at most 2^53"),
                    1 => ("split", "finite and positive"),
                    2 => ("cash", "finite and at least 0"),
                    4 => ("gap", "finite"),
                    _ => ("roll", "finite and positive"),
                };
                write!(f, "event input {input} (actions)")?;
                if let Some(row) = row {
                    write!(f, " at row {row}")?;
                }
                write!(f, ": `{name}` must be {rule}, not {value}")
            }
            TickError::EventLane { input, lane: Some(lane), lanes } => write!(
                f,
                "event input {input} can't take an event for lane {lane}: it is global (push it without a lane), \
                 or the panel has {lanes} lanes (an instrument with no lane yet takes `push_listing`)"
            ),
            TickError::EventLane { input, lane: None, .. } => {
                write!(f, "event input {input} is per instrument: push its events to a lane, or a listing")
            }
            TickError::NoListing { listing, listings } => {
                write!(f, "no listing {listing}: there are {listings}")
            }
            TickError::BadListing { lane, listing } => write!(
                f,
                "listing {listing} for lane {lane}: a listing goes to a lane the cross-section adds, once"
            ),
            TickError::EventRow { event, input, lane, row, last, got, reason } => {
                write!(f, "timestamp input {input}")?;
                if let Some(lane) = lane {
                    write!(f, " of lane {lane}")?;
                }
                if let Some(row) = row {
                    write!(f, " at row {row}")?;
                }
                match reason {
                    EventRowReason::TooClose { bar } => write!(
                        f,
                        " comes {:.0} us after the previous one ({last:.0} us), closer than event input {event}'s \
                         bar ({bar:.0} us): a longer bar would make events visible early", got - last
                    ),
                    EventRowReason::CalendarRange { lo, hi } => write!(
                        f,
                        " ({got:.0} us) is outside event input {event}'s session calendar, which covers {lo:.0} to \
                         {hi:.0} us"
                    ),
                    EventRowReason::OutsideSession => write!(
                        f,
                        " ({got:.0} us) is outside every session of event input {event}'s calendar: with \
                         `bar=\"session\"` rows start inside their session"
                    ),
                    EventRowReason::SameSession => write!(
                        f,
                        " ({got:.0} us) is in the same session as the previous row ({last:.0} us): \
                         `bar=\"session\"` declares one row per session"
                    ),
                }
            }
            TickError::GlobalEventRows { event, reason } => {
                write!(f, "the global event input {event} is one state for every instrument, so ")?;
                match reason {
                    GlobalEventReason::EndsDiffer => {
                        write!(f, "the instruments of a cross-section must end their rows at the same time")
                    }
                    GlobalEventReason::StartsDiffer => write!(
                        f,
                        "the instruments of a cross-section must start their rows at the same time (the program \
                         reads its `at_open` values)"
                    ),
                    GlobalEventReason::NotAfter => {
                        write!(f, "each cross-section must end its rows after the previous one's")
                    }
                }
            }
            TickError::EventTables { expected, got } => write!(
                f,
                "the program has {expected} event inputs, but {got} event tables were given (use \
                 `backtest_events` for a program with event inputs)"
            ),
            TickError::EventColumnLength { event, column, expected, got } => write!(
                f,
                "event input {event}'s table: column {column} has {got} rows, not {expected} as `known_at`"
            ),
            TickError::EventTableLane { event, row, lane, lanes } => {
                if *lane == usize::MAX {
                    write!(f, "event input {event}'s table: a per-instrument input on a panel gives each event's \
                               lane, and no other table does")
                } else {
                    write!(f, "event input {event}'s table: row {row} is for lane {lane}, outside the panel's \
                               {lanes} lanes")
                }
            }
            TickError::EventPeriod { event, row: Some(row) } => {
                write!(f, "event input {event}'s table: `period` is NaN at row {row}")
            }
            TickError::EventPeriod { event, row: None } => {
                write!(f, "an event of event input {event} needs its `period`, the end of the period it describes")
            }
        }
    }
}

impl std::error::Error for TickError {}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod panel_tests;
#[cfg(test)]
mod cs_tests;
#[cfg(test)]
mod portfolio_tests;
#[cfg(test)]
mod tf_tests;
#[cfg(test)]
mod rolling_tests;
#[cfg(test)]
mod events_tests;
#[cfg(test)]
mod adjust_tests;
#[cfg(test)]
mod split_tests;
#[cfg(test)]
mod dividend_tests;
#[cfg(test)]
mod trade_tests;
#[cfg(test)]
mod scaling_tests;
#[cfg(test)]
mod chunks_tests;
