//! A backtest in chunks (design 0032, D3 and D4): the column schedule with
//! its state kept between calls, so that a history too large for memory runs
//! piece by piece. The schedules are `batch::Run` and `panel::Run`, the ones
//! [`Program::backtest`] and [`Program::backtest_panel_long`] run in one call.

use crate::panel::AbsentFill;
use crate::{batch, check_columns, panel, Overflows, PanelOverflows, Program, TickError};

impl Program {
    /// A backtest to be given its rows in chunks: see [`BatchRun`].
    pub fn batch_run(&self) -> BatchRun {
        BatchRun { run: batch::Run::new(&self.inner.ir), last_time: Vec::new(), program: self.clone() }
    }

    /// A panel backtest to be given its rows in chunks, over `lanes`
    /// instruments: see [`PanelBatchRun`].
    pub fn panel_batch_run(&self, lanes: usize) -> PanelBatchRun {
        PanelBatchRun {
            run: panel::Run::new(&self.inner.ir, lanes),
            last_time: vec![f64::NEG_INFINITY; self.inner.time_inputs.len() * lanes],
            program: self.clone(),
        }
    }
}

/// [`Program::backtest`] in several calls: each [`BatchRun::run`] takes the
/// next rows, starting from the state the call before left. However the rows
/// are cut, the outputs have the bits of one call with all of them, so a
/// history larger than memory can be read and run in chunks.
///
/// A chunk costs what the same rows cost in a whole backtest; very short
/// chunks (well below a thousand rows) pay for each call. To run one row at a
/// time, use a [`Stream`](crate::Stream).
///
/// ```
/// use weir_signals::Program;
///
/// // `close - lag(close, 1)`
/// let ir = "weir-ir 7\nsignal change\ninput 0 close Price\noutput 0 value Price\n\
///           inputs 1\nnodes 3\ninput 0 1 0.0\nlag 1 0 1 1.0\nsub 2 0 1 0\noutput 2\n";
/// let mut run = Program::from_ir(ir)?.batch_run();
/// let mut out = [0.0; 2];
/// run.run(&[&[100.0, 101.5]], &mut out)?;
/// assert_eq!(out[1], 1.5);
/// run.run(&[&[101.0]], &mut out[..1])?; // the next chunk: its lag is the last one's close
/// assert_eq!(out[0], -0.5);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct BatchRun {
    program: Program,
    run: batch::Run,
    /// The last value of each timestamp input; empty before the first row.
    last_time: Vec<f64>,
}

impl BatchRun {
    /// Run the next rows. `inputs` and `out` are laid out as in
    /// [`Program::backtest`], for these rows only, and the rows an
    /// [`Overflows`] or a [`TickError`] names count from 0 at each call.
    ///
    /// Timestamp inputs must not go back, from one call to the next either.
    /// Everything is checked before the first row runs, so an error changes
    /// nothing. A program with event inputs is refused
    /// ([`TickError::EventTables`]).
    pub fn run(&mut self, inputs: &[&[f64]], out: &mut [f64]) -> Result<Overflows, TickError> {
        self.program.no_events()?;
        let t = self.program.rows_of(inputs, out.len())?;
        let inner = &self.program.inner;
        check_columns(&inner.time_inputs, inputs, &self.last_time)?;
        self.program.check_timeframes(inputs, &self.last_time)?;
        if t > 0 {
            self.last_time.clear();
            self.last_time.extend(inner.time_inputs.iter().map(|&i| inputs[i][t - 1]));
        }
        let o = self.run.run(&inner.ir, inputs, t, out);
        Ok(Overflows { count: o.count, first_row: (o.count > 0).then_some(o.first_row) })
    }

    /// The program this run is of.
    pub fn program(&self) -> &Program {
        &self.program
    }
}

/// [`Program::backtest_panel_long`] in several calls: each
/// [`PanelBatchRun::run`] takes the next grid rows, starting from the state
/// the call before left: every lane's kernels, and the account's and the
/// portfolio's. However the rows are cut, the outputs have the bits of one
/// call with all of them.
///
/// Two things are the caller's to keep, since no call sees more than its own
/// rows:
///
/// - **A chunk never splits a timestamp.** The `cs_*` ops and the portfolio
///   read a grid row's whole cross-section, so all its cells go in one call.
/// - **A lane is the same instrument in every call.** The lanes' order is
///   part of a `cs_*` sum's bits and of a portfolio's order of fills, so it
///   must be the whole backtest's: number the lanes before the first call.
///
/// ```
/// use weir_signals::Program;
///
/// // `close - lag(close, 1)`, each instrument on its own rows
/// let ir = "weir-ir 7\nsignal change\ninput 0 close Price\noutput 0 value Price\n\
///           inputs 1\nnodes 3\ninput 0 1 0.0\nlag 1 0 1 1.0\nsub 2 0 1 0\noutput 2\n";
/// let mut run = Program::from_ir(ir)?.panel_batch_run(2);
/// let mut out = [0.0; 2];
/// run.run(&[&[10.0, 20.0]], &[0, 0], &[0, 1], 1, &mut out)?;
/// // the next two rows: lane 1 alone, then lane 0 alone
/// run.run(&[&[21.0, 12.0]], &[0, 1], &[1, 0], 2, &mut out)?;
/// assert_eq!(out, [1.0, 2.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct PanelBatchRun {
    program: Program,
    run: panel::Run,
    /// The last value of each lane's timestamp inputs, lane after lane.
    last_time: Vec<f64>,
}

impl PanelBatchRun {
    /// Run the next `rows` grid rows. The other arguments are those of
    /// [`Program::backtest_panel_long`], for these rows only: `row` counts
    /// from 0 at each call, as do the rows a [`PanelOverflows`] or a
    /// [`TickError`] names.
    ///
    /// Each lane's timestamps must not go back, from one call to the next
    /// either. Everything is checked before the first row runs, so an error
    /// changes nothing. A program with event inputs is refused
    /// ([`TickError::EventTables`]).
    pub fn run(&mut self, inputs: &[&[f64]], row: &[usize], lane: &[usize], rows: usize, out: &mut [f64])
               -> Result<PanelOverflows, TickError> {
        self.chunk(inputs, row, lane, rows, out, None)
    }

    /// [`PanelBatchRun::run`], with the fills a portfolio with
    /// `absent="last_close"` made in lanes without a cell on the row
    /// (LUC-172), by grid row, then lane. For Weir's Python package.
    #[doc(hidden)]
    pub fn run_absent_fills(&mut self, inputs: &[&[f64]], row: &[usize], lane: &[usize], rows: usize,
                            out: &mut [f64]) -> Result<(PanelOverflows, Vec<AbsentFill>), TickError> {
        let mut fills = Vec::new();
        let o = self.chunk(inputs, row, lane, rows, out, Some(&mut fills))?;
        Ok((o, fills))
    }

    fn chunk(&mut self, inputs: &[&[f64]], row: &[usize], lane: &[usize], rows: usize, out: &mut [f64],
             absent: Option<&mut Vec<AbsentFill>>) -> Result<PanelOverflows, TickError> {
        self.program.no_events()?;
        self.program.check_panel_long(inputs, row, lane, self.run.lanes(), rows, None, out.len(), &self.last_time)?;
        let inner = &self.program.inner;
        let k = inner.time_inputs.len();
        for (j, &input) in inner.time_inputs.iter().enumerate() {
            for (&l, &t) in lane.iter().zip(inputs[input]) {
                self.last_time[l * k + j] = t;
            }
        }
        let o = self.run.run_long(&inner.ir, inputs, row, lane, rows, None, out, absent, panel::BLOCK_CELLS);
        Ok(PanelOverflows { count: o.count, first: o.first })
    }

    /// Add `n` lanes after the ones it has, each with the state a backtest
    /// gives an instrument before its first row. Allocates.
    pub fn add_lanes(&mut self, n: usize) {
        self.run.add_lanes(n);
        self.last_time.resize(self.program.inner.time_inputs.len() * self.run.lanes(), f64::NEG_INFINITY);
    }

    /// The number of lanes.
    pub fn lanes(&self) -> usize {
        self.run.lanes()
    }

    /// The program this run is of.
    pub fn program(&self) -> &Program {
        &self.program
    }
}
