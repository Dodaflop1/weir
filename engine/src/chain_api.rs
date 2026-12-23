//! Design 0038, phase 3: running a futures program on its chain. [`Program::backtest_chain`] runs the chain
//! stage over a chain's contract bars (long format) and the program on the stage's rows; [`Stream::update_chain`]
//! does one live row, allocation-free; [`Program::run_chain`] gives the stage's columns and roll schedule alone.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable)]

use crate::chain::{ChainSpec, ContractBar, Core, Refusal, Roll, Stage, STAGE_COLUMNS};
use crate::event_api::EventColumns;
use crate::snapshot::{Reader, SnapshotError, Writer};
use crate::kernels::clone_vec;
use crate::{Overflows, Program, Stream, TickError};

/// The most contract bars a live row may hold unless [`Stream::reserve_chain`] says otherwise (design 0038, §6.2).
///
/// **Provisional**, with futures: may change in a 1.x feature release.
pub const DEFAULT_CHAIN_BARS: usize = 4;
/// The most open-interest values a live stream holds before they become known, unless reserved.
///
/// **Provisional**, with futures: may change in a 1.x feature release.
pub const DEFAULT_OPEN_INTEREST: usize = 64;

/// A chain's contract bars in long format (design 0038, §5.2): one bar per `(t, contract)`, sorted by `t` (a row's
/// bars together), `contract` an index into the program's contract table ([`Program::contracts`]).
///
/// **Provisional**, with futures: may change in a 1.x feature release.
#[derive(Clone, Copy, Debug)]
pub struct ChainBars<'a> {
    /// Each bar's start, µs.
    pub t: &'a [f64],
    /// Each bar's contract.
    pub contract: &'a [usize],
    /// Each bar's open.
    pub open: &'a [f64],
    /// Each bar's high.
    pub high: &'a [f64],
    /// Each bar's low.
    pub low: &'a [f64],
    /// Each bar's close.
    pub close: &'a [f64],
    /// Each bar's volume.
    pub volume: &'a [f64],
}

/// Open-interest values with the instant each became known (`Roll.open_interest`), in any order.
///
/// **Provisional**, with futures: may change in a 1.x feature release.
#[derive(Clone, Copy, Debug)]
pub struct ChainOpenInterest<'a> {
    /// When each value became known, µs.
    pub known_at: &'a [f64],
    /// Each value's contract.
    pub contract: &'a [usize],
    /// The open interest.
    pub value: &'a [f64],
}

/// What the chain stage made of a chain: the program's rows and the stage's other columns, the roll schedule and
/// the warnings' counts.
///
/// **Provisional**, with futures: may change in a 1.x feature release.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ChainRun {
    /// The rows that reached the program.
    pub rows: usize,
    /// [`STAGE_COLUMNS`], column after column: column `j` at row `i` is `columns[j * rows + i]`.
    pub columns: Vec<f64>,
    /// Every roll filled, in order.
    pub rolls: Vec<Roll>,
    /// A roll decided but not filled when the chain ends.
    pub pending: Option<Roll>,
    /// Rolls forced by the backstop (W0964).
    pub forced: u64,
    /// Bars a decision waited for two positive closes (W0966).
    pub deferred: u64,
    /// Bars a fill waited for an open of both contracts (W0969).
    pub carried: u64,
    /// The first row a roll was forced on.
    pub first_forced: Option<u64>,
    /// The first row a decision waited on.
    pub first_deferred: Option<u64>,
    /// The first row a fill waited on.
    pub first_carried: Option<u64>,
}

/// A price on a tick grid `(p, q)` as its tick count (`weir.ticks.tick_counts`: the chain's prices are checked on
/// the grid first), NaN as NaN.
#[inline]
fn tick_count(v: f64, p: f64, q: f64) -> f64 {
    crate::kernels::rint((v * q) / p)
}

fn refuse(row: Option<usize>, t: f64, reason: Refusal) -> TickError {
    TickError::Chain { row, t, reason }
}

fn first(v: i64) -> Option<u64> {
    u64::try_from(v).ok()
}

/// Where each program input comes from on a chain: a stage column, a constant 1 (`_split`: a chain has no
/// splits), or nothing the program reads (a saved file's calendar field, computed by the engine).
#[derive(Clone, Copy, Debug)]
enum Src {
    Col(usize),
    /// A stage column given to a price input on a tick grid `(p, q)`: its tick count.
    Ticks(usize, f64, f64),
    One,
    Unread,
}

impl Program {
    /// The contract table of a program that trades a futures chain (design 0038): its contracts' names, in order;
    /// `None` for any other program.
    ///
    /// **Provisional**, with futures: may change in a 1.x feature release.
    pub fn contracts(&self) -> Option<&[Box<str>]> {
        self.inner.ir.chain.as_ref().map(|c| &c.names[..])
    }

    /// The index in [`Program::contracts`] of the contract called `name`, which its bars are given with; `None` for
    /// no such contract, or a program that doesn't trade a chain. Resolve names once, at start-up.
    ///
    /// ```
    /// use weir_signals::{ChainBars, Program};
    ///
    /// // the close of the contract held, on hourly bars of NQZ26 then NQH27
    /// let ir = "weir-ir 26\nsignal held\ninput 0 close Price tick=1/4\noutput 0 value Price\ninputs 1\n\
    ///           calendar 0 1 1\nshape 1 0 82800000000\ngroup 5 604800000000 1 1\n\
    ///           run 5 1796598000000000 86400000000 20794 1 0\n\
    ///           chain 0 3600000000 0 1 1 30600000000 1 4 2\n\
    ///           contract 0 NQZ26 1797604200000000 nan 1797544800000000 1796913000000000\n\
    ///           contract 1 NQH27 1805463000000000 nan 1805403600000000 1804775400000000\n\
    ///           nodes 2\ninput 0 1 0.0\nt2p 1 0 2 1 4\noutput 1\n";
    /// let program = Program::from_ir(ir)?;
    /// let (z26, h27) = (program.contract_index("NQZ26").unwrap(), program.contract_index("NQH27").unwrap());
    /// assert_eq!((z26, h27), (0, 1));
    /// assert_eq!(program.contract_index("NQM27"), None);
    ///
    /// // one bar of each contract, in the session of 7 December 2026: the chain holds NQZ26
    /// let (t, price) = ([1_796_598_000_000_000.0; 2], [21_000.25, 21_285.0]);
    /// let bars = ChainBars { t: &t, contract: &[z26, h27], open: &price, high: &price, low: &price, close: &price,
    ///                        volume: &[900.0, 100.0] };
    /// let mut out = [0.0; 2];
    /// let (run, _) = program.backtest_chain(&bars, None, &mut out)?;
    /// assert_eq!((run.rows, out[0]), (1, 21_000.25));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// **Provisional**, with futures: may change in a 1.x feature release.
    pub fn contract_index(&self, name: &str) -> Option<usize> {
        self.contracts()?.iter().position(|n| &**n == name)
    }

    /// Each contract's last trade and first notice (NaN for none), in µs, as the IR gives them.
    ///
    /// **Provisional**, with futures: may change in a 1.x feature release.
    pub fn contract_dates(&self, k: usize) -> Option<(f64, f64)> {
        let c = self.inner.ir.chain.as_ref()?;
        Some((*c.last_trade.get(k)?, *c.first_notice.get(k)?))
    }

    fn chain_spec(&self) -> Result<&ChainSpec, TickError> {
        self.inner.ir.chain.as_ref().ok_or(refuse(None, f64::NAN, Refusal::NoChain))
    }

    /// Each input's source on a chain.
    fn chain_sources(&self) -> Result<Vec<Src>, TickError> {
        let inner = &self.inner;
        // a saved file's calendar fields (IR 24) are the last inputs, computed by the engine from a timestamp
        let derived = inner.ir.decls.as_ref().map_or(0, |d| d.derived.len());
        let first_derived = inner.inputs.len().saturating_sub(derived);
        let mut out = Vec::with_capacity(inner.inputs.len());
        for (i, spec) in inner.inputs.iter().enumerate() {
            let src = if spec.is_time {
                Src::Col(0)
            } else if i >= first_derived {
                Src::Unread
            } else if let Some(j) = STAGE_COLUMNS.iter().position(|c| *c == spec.name && *c != "t") {
                match spec.tick {
                    Some((p, q)) => Src::Ticks(j, p as f64, q as f64),
                    None => Src::Col(j),
                }
            } else if spec.name == "_split" {
                Src::One
            } else {
                return Err(TickError::ChainInput { input: i });
            };
            out.push(src);
        }
        Ok(out)
    }

    /// The chain stage over `bars` (and the open interest a `Roll.open_interest` rule reads): the program's rows,
    /// the stage's other columns and the roll schedule (design 0038, §3.2–§3.3), as Weir's Python
    /// `weir.futures.run` gives them. The bars are checked first (each contract in the table, no bar at or after
    /// its last trade, prices on the tick grid, each contract's bars at least `bar` apart, rows in order); a
    /// contract the chain must hold with no bars at all is a gap. Errors name the bar's index.
    ///
    /// **Provisional**, with futures: may change in a 1.x feature release.
    pub fn run_chain(&self, bars: &ChainBars, oi: Option<&ChainOpenInterest>) -> Result<ChainRun, TickError> {
        let spec = self.chain_spec()?;
        let n = bars.t.len();
        for (column, len) in [bars.contract.len(), bars.open.len(), bars.high.len(), bars.low.len(),
                              bars.close.len(), bars.volume.len()].into_iter().enumerate() {
            if len != n {
                return Err(TickError::ColumnLength { input: column + 1, expected: n, got: len });
            }
        }
        let nc = spec.len();
        let mut has = vec![false; nc];
        let mut last = vec![f64::NAN; nc];
        for i in 0..n {
            let (t, k) = (bars.t[i], bars.contract[i]);
            if !t.is_finite() {
                return Err(TickError::TimeIsNan { input: 0, row: Some(i) });
            }
            if i > 0 && t < bars.t[i - 1] {
                return Err(refuse(Some(i), t, Refusal::NotAfterLast { last: bars.t[i - 1], t }));
            }
            if k >= nc {
                return Err(refuse(Some(i), t, Refusal::NotAContract { contract: k }));
            }
            if t >= spec.last_trade[k] {
                return Err(refuse(Some(i), t, Refusal::AfterLastTrade { contract: k, last_trade: spec.last_trade[k] }));
            }
            for (field, v) in [bars.open[i], bars.high[i], bars.low[i], bars.close[i]].into_iter().enumerate() {
                if !spec.on_grid(v) {
                    return Err(refuse(Some(i), t, Refusal::OffGrid { contract: k, field, value: v }));
                }
            }
            if last[k] == t {
                return Err(refuse(Some(i), t, Refusal::Duplicate { contract: k }));
            }
            if last[k].is_nan() {
                if spec.daily {
                    spec.check_daily(t).map_err(|e| refuse(Some(i), t, e))?;
                }
            } else {
                spec.check_spacing(last[k], t).map_err(|e| refuse(Some(i), t, e))?;
            }
            last[k] = t;
            has[k] = true;
        }
        let mut order: Vec<usize> = Vec::new();
        if let Some(oi) = oi {
            let m = oi.known_at.len();
            for (column, len) in [oi.contract.len(), oi.value.len()].into_iter().enumerate() {
                if len != m {
                    return Err(TickError::ColumnLength { input: column + 1, expected: m, got: len });
                }
            }
            if let Some(j) = oi.contract.iter().position(|&k| k >= nc) {
                return Err(refuse(None, f64::NAN, Refusal::NotAContract { contract: oi.contract[j] }));
            }
            order = (0..m).collect();
            order.sort_by(|&a, &b| oi.known_at[a].total_cmp(&oi.known_at[b]));
        }
        let mut stage = Stage::new(spec);
        let mut cols: [Vec<f64>; 13] = Default::default();
        let mut rolls = Vec::new();
        let mut row_bars: Vec<ContractBar> = Vec::with_capacity(8);
        let (mut i, mut j) = (0, 0);
        while i < n {
            let t = bars.t[i];
            let mut b = i;
            row_bars.clear();
            while b < n && bars.t[b] == t {
                row_bars.push((bars.contract[b], [bars.open[b], bars.high[b], bars.low[b], bars.close[b], bars.volume[b]]));
                b += 1;
            }
            if let Some(oi) = oi {
                let end = spec.end(t, 0).map_err(|e| refuse(Some(i), t, e))?;
                while j < order.len() && oi.known_at[order[j]] <= end {
                    let q = order[j];
                    stage.open_interest(oi.known_at[q], oi.contract[q], oi.value[q]);
                    j += 1;
                }
            }
            let out = stage.update(spec, t, &row_bars, Some(&has)).map_err(|e| refuse(Some(i), t, e))?;
            if let Some(row) = out {
                for (c, v) in cols.iter_mut().zip(row) {
                    c.push(v);
                }
                if stage.core.filled_now {
                    if let Some(p) = stage.core.last_fill {
                        rolls.push(p);
                    }
                }
            }
            i = b;
        }
        let rows = cols[0].len();
        let mut columns = Vec::with_capacity(13 * rows);
        for c in &cols {
            columns.extend_from_slice(c);
        }
        let s: &Core = &stage.core;
        Ok(ChainRun { rows, columns, rolls, pending: stage.pending(), forced: s.forced, deferred: s.deferred,
                      carried: s.carried, first_forced: first(s.first_forced), first_deferred: first(s.first_deferred),
                      first_carried: first(s.first_carried) })
    }

    /// Run a futures program on its chain (design 0038): the chain stage ([`Program::run_chain`]), then the program
    /// on the stage's rows, its rolls into the adjust kernel as design 0020's actions. `out` holds at least
    /// `rows * outputs` values (`bars.t.len() * outputs` always suffices); output `j` at row `i` is
    /// `out[j * rows + i]`. A program with event inputs of its own besides the rolls' isn't run here.
    ///
    /// **Provisional**, with futures: may change in a 1.x feature release.
    pub fn backtest_chain(&self, bars: &ChainBars, oi: Option<&ChainOpenInterest>, out: &mut [f64])
                          -> Result<(ChainRun, Overflows), TickError> {
        let run = self.run_chain(bars, oi)?;
        let sources = self.chain_sources()?;
        let rows = run.rows;
        let k = self.inner.outputs.len();
        if out.len() < rows * k {
            return Err(TickError::OutputCount { expected: rows * k, got: out.len() });
        }
        let ones = vec![1.0; rows];
        let nans = vec![f64::NAN; rows];
        let ticked: Vec<Vec<f64>> = sources.iter().map(|s| match *s {
            Src::Ticks(j, p, q) => run.columns[j * rows..(j + 1) * rows].iter().map(|&v| tick_count(v, p, q)).collect(),
            _ => Vec::new(),
        }).collect();
        let inputs: Vec<&[f64]> = sources.iter().zip(&ticked).map(|(s, tc)| match *s {
            Src::Col(j) => &run.columns[j * rows..(j + 1) * rows],
            Src::Ticks(..) => &tc[..],
            Src::One => &ones[..],
            Src::Unread => &nans[..],
        }).collect();
        let ir = &self.inner.ir;
        let out = &mut out[..rows * k];
        let o = if ir.events.is_empty() {
            self.backtest(&inputs, out)?
        } else {
            let adjust: Vec<bool> = ir.events.iter().map(|d| d.needs[0].as_ref().map_or(false, |n| n.adjust)).collect();
            if adjust.iter().filter(|a| **a).count() != 1 || ir.events.len() != 1 {
                return Err(TickError::EventTables { expected: ir.events.len(), got: 1 });
            }
            let known: Vec<f64> = run.rolls.iter().map(|p| p.known_at).collect();
            let effective: Vec<f64> = run.rolls.iter().map(|p| p.filled).collect();
            let split = vec![1.0; run.rolls.len()];
            let cash = vec![0.0; run.rolls.len()];
            let roll: Vec<f64> = run.rolls.iter().map(|p| p.factor).collect();
            let fields: [&[f64]; 4] = [&effective, &split, &cash, &roll];
            let table = EventColumns { known_at: &known, fields: &fields, period: None, revision: None, lane: None };
            self.backtest_events(&inputs, &[table], out)?
        };
        Ok((run, o))
    }

    /// The live chain state a stream of this program starts with.
    pub(crate) fn chain_live(&self) -> Option<Box<ChainLive>> {
        let spec = self.inner.ir.chain.as_ref()?;
        let n = spec.len();
        let actions = self.inner.ir.events.iter().position(|d| d.needs[0].as_ref().map_or(false, |x| x.adjust));
        let width = actions.and_then(|a| self.inner.ir.events.get(a)).map_or(0, |d| d.width());
        let sources = self.chain_sources().ok();
        Some(Box::new(ChainLive {
            stage: Stage::new(spec),
            core_backup: Stage::new(spec).core,
            oi_backup: vec![f64::NAN; n],
            known_backup: vec![f64::NAN; n],
            last_bar: vec![f64::NAN; n],
            queue: Vec::with_capacity(DEFAULT_OPEN_INTEREST),
            capacity: DEFAULT_OPEN_INTEREST,
            seq: 0,
            max_bars: DEFAULT_CHAIN_BARS,
            inputs: vec![f64::NAN; self.inner.inputs.len()],
            sources,
            actions,
            action: vec![f64::NAN; width],
            row: [f64::NAN; 13],
            ran: false,
            last_row: f64::NAN,
            pushed: 0,
            broker: self.inner.ir.ops.iter().any(|op| matches!(op, crate::ir::Op::Broker(_))),
            position: f64::NAN,
        }))
    }
}

/// A stream's chain state (design 0038, phase 3): the stage, each contract's last bar, the open interest not yet
/// known, and scratch space, all sized when the stream is made.
#[derive(Debug)]
pub(crate) struct ChainLive {
    stage: Stage,
    core_backup: Core,
    oi_backup: Vec<f64>,
    known_backup: Vec<f64>,
    last_bar: Vec<f64>,
    /// Open interest not yet known: `(known_at, sequence, contract, value)`, sorted.
    queue: Vec<(f64, u64, usize, f64)>,
    capacity: usize,
    seq: u64,
    max_bars: usize,
    inputs: Vec<f64>,
    sources: Option<Vec<Src>>,
    actions: Option<usize>,
    action: Vec<f64>,
    row: [f64; 13],
    ran: bool,
    /// The last row accepted, whether or not it reached the program (NaN before the first): a row must come after it.
    last_row: f64,
    /// Open-interest values pushed since the last row accepted (what `retract_open_interest` may take back).
    pushed: usize,
    /// Whether the program is a strategy, whose first output is its position.
    broker: bool,
    /// A strategy's position after the last row that reached the program (NaN before it, or without a broker): what
    /// a live runner labels the next fill bar's roll legs with, so a snapshot carries it.
    position: f64,
}

/// Keeps the open-interest queue's room.
impl Clone for ChainLive {
    fn clone(&self) -> Self {
        ChainLive {
            stage: self.stage.clone(),
            oi_backup: self.oi_backup.clone(),
            known_backup: self.known_backup.clone(),
            last_bar: self.last_bar.clone(),
            queue: clone_vec(&self.queue),
            inputs: self.inputs.clone(),
            sources: self.sources.clone(),
            action: self.action.clone(),
            ..*self
        }
    }
}

impl ChainLive {
    pub(crate) fn save(&self, w: &mut Writer) {
        self.stage.save(w);
        for &t in &self.last_bar {
            w.f64(canonical_nan(t));
        }
        w.u64(self.seq);
        w.u64(self.queue.len() as u64);
        for &(known, seq, k, v) in &self.queue {
            w.f64(known);
            w.u64(seq);
            w.u64(k as u64);
            w.f64(v);
        }
        w.f64(canonical_nan(self.last_row));
        w.f64(canonical_nan(self.position));
    }

    pub(crate) fn load(&mut self, spec: &ChainSpec, r: &mut Reader) -> Result<(), SnapshotError> {
        self.stage.load(spec, r)?;
        for t in &mut self.last_bar {
            *t = r.f64()?;
            r.check(written_nan(*t), "a chain's last bar isn't one a snapshot writes")?;
        }
        self.seq = r.u64()?;
        let m = r.u64()?;
        r.check(m <= 1 << 20, "a chain's open-interest queue is too long")?;
        self.queue.clear();
        for _ in 0..m {
            let (known, seq, k, v) = (r.f64()?, r.u64()?, r.u64()?, r.f64()?);
            r.check(k < spec.len() as u64 && known.is_finite(), "a chain's open interest out of range")?;
            self.queue.push((known, seq, k as usize, v));
        }
        if self.queue.len() > self.capacity {
            self.capacity = self.queue.len();
        }
        self.last_row = r.f64()?;
        r.check(written_nan(self.last_row) && !self.last_row.is_infinite(), "a chain's last row out of range")?;
        self.position = r.f64()?;
        r.check(written_nan(self.position), "a chain's position isn't one a snapshot writes")?;
        self.pushed = 0;
        Ok(())
    }
}

/// A NaN as a snapshot writes it (every NaN the same bits), so both engines write the same bytes.
fn canonical_nan(v: f64) -> f64 {
    if v.is_nan() {
        f64::NAN
    } else {
        v
    }
}

/// Not a NaN a snapshot doesn't write: one with other bits would come back as another value's bytes.
fn written_nan(v: f64) -> bool {
    !v.is_nan() || v.to_bits() == f64::NAN.to_bits()
}

/// The most open-interest values a stream may hold waiting (as a snapshot may).
const MAX_OPEN_INTEREST: usize = 1 << 20;
/// The contract bars a row may be reserved whatever the program's table; a longer table may reserve its length.
const MAX_CHAIN_BARS: usize = 64;

/// The tag before a stream's chain state in a snapshot, after the splits memo (Python's `TAG_CHAIN`).
pub(crate) const TAG_CHAIN: u8 = 49;

impl Stream {
    fn chain_live(&mut self) -> Result<(&ChainSpec, &mut ChainLive), TickError> {
        let spec = self.program.inner.ir.chain.as_ref().ok_or(refuse(None, f64::NAN, Refusal::NoChain))?;
        let live = self.chain.as_deref_mut().ok_or(refuse(None, f64::NAN, Refusal::NoChain))?;
        Ok((spec, live))
    }

    /// Room for `bars` contract bars per row (4 until then; at most 64, or the number of contracts in the
    /// program's table if that is more) and `open_interest` values waiting to become known (64 until then, at most
    /// 2^20). Call it at start-up; it allocates.
    ///
    /// **Provisional**, with futures: may change in a 1.x feature release.
    pub fn reserve_chain(&mut self, bars: usize, open_interest: usize) -> Result<(), TickError> {
        let (spec, live) = self.chain_live()?;
        let most = MAX_CHAIN_BARS.max(spec.len());
        if bars > most {
            return Err(refuse(None, f64::NAN, Refusal::TooManyBars { max: most }));
        }
        if open_interest > MAX_OPEN_INTEREST {
            return Err(refuse(None, f64::NAN, Refusal::OpenInterestFull { capacity: MAX_OPEN_INTEREST }));
        }
        live.max_bars = bars.max(1);
        live.capacity = open_interest.max(live.queue.len());
        live.queue.reserve(live.capacity.saturating_sub(live.queue.len()));
        Ok(())
    }

    /// An open-interest value of contract `contract` that becomes known at `known_at` (µs), for
    /// `Roll.open_interest`: the stage reads it from the first row whose end reaches `known_at`.
    ///
    /// **Provisional**, with futures: may change in a 1.x feature release.
    pub fn open_interest(&mut self, contract: usize, known_at: f64, value: f64) -> Result<(), TickError> {
        let (spec, live) = self.chain_live()?;
        if contract >= spec.len() {
            return Err(refuse(None, known_at, Refusal::NotAContract { contract }));
        }
        if !known_at.is_finite() {
            return Err(TickError::EventTime { input: usize::MAX, row: None, known_at });
        }
        if live.queue.len() >= live.capacity {
            return Err(refuse(None, known_at, Refusal::OpenInterestFull { capacity: live.capacity }));
        }
        let key = (known_at, live.seq);
        let at = live.queue.partition_point(|e| (e.0, e.1) <= key);
        live.queue.insert(at, (known_at, live.seq, contract, value));
        live.seq += 1;
        live.pushed += 1;
        Ok(())
    }

    /// Take back the last `n` open-interest values pushed since the last row accepted: a live runner pushes a row's
    /// own values before [`Stream::update_chain`] (a row reads them when they're published before it ends), and
    /// takes them back if the row is refused, so a refused row leaves the stream as it was.
    ///
    /// **Provisional**, with futures: may change in a 1.x feature release.
    pub fn retract_open_interest(&mut self, n: usize) -> Result<(), TickError> {
        let (_, live) = self.chain_live()?;
        if n > live.pushed {
            return Err(refuse(None, f64::NAN, Refusal::Retract { pushed: live.pushed }));
        }
        let first = live.seq - n as u64;
        live.queue.retain(|e| e.1 < first);
        live.seq = first;
        live.pushed -= n;
        Ok(())
    }

    /// One live row of a futures program (design 0038, §3.2, §6.2): the row's contract bars, `(contract index,
    /// [open, high, low, close, volume])`, a contract left out having no bar. The chain stage turns them into the
    /// program's inputs, then the program runs and `out` gets every output (one value per output). Returns
    /// whether the program ran: a row where neither the held nor the next contract has a bar doesn't reach it.
    ///
    /// The row is checked first (at most the reserved number of bars, each contract in the table and once, no bar
    /// at or after its last trade, prices on the tick grid, each contract's bars at least `bar` apart and, on a
    /// daily chain, its first bar inside a session, after the last row): a [`TickError`] leaves the stream exactly as it was. Allocates nothing.
    ///
    /// **Provisional**, with futures: may change in a 1.x feature release.
    pub fn update_chain(&mut self, t: f64, bars: &[ContractBar], out: &mut [f64]) -> Result<bool, TickError> {
        let k_out = self.program.inner.ir.outputs.len();
        if out.len() != k_out {
            return Err(TickError::OutputCount { expected: k_out, got: out.len() });
        }
        let (spec, live) = self.chain_live()?;
        if !t.is_finite() {
            return Err(TickError::TimeIsNan { input: 0, row: None });
        }
        if bars.len() > live.max_bars {
            return Err(refuse(None, t, Refusal::TooManyBars { max: live.max_bars }));
        }
        for (i, &(k, b)) in bars.iter().enumerate() {
            if k >= spec.len() {
                return Err(refuse(None, t, Refusal::NotAContract { contract: k }));
            }
            if bars[..i].iter().any(|(c, _)| *c == k) {
                return Err(refuse(None, t, Refusal::Duplicate { contract: k }));
            }
            if t >= spec.last_trade[k] {
                return Err(refuse(None, t, Refusal::AfterLastTrade { contract: k, last_trade: spec.last_trade[k] }));
            }
            for (field, &v) in b[..4].iter().enumerate() {
                if !spec.on_grid(v) {
                    return Err(refuse(None, t, Refusal::OffGrid { contract: k, field, value: v }));
                }
            }
            if !live.last_bar[k].is_nan() {
                spec.check_spacing(live.last_bar[k], t).map_err(|e| refuse(None, t, e))?;
            } else if spec.daily {
                // a contract's first daily bar inside a session, as a backtest checks it, whether or not it
                // reaches the stage
                spec.check_daily(t).map_err(|e| refuse(None, t, e))?;
            }
        }
        // after the last row accepted, whether or not it reached the program (the stage's `last_t` is only those)
        if !live.last_row.is_nan() && t <= live.last_row {
            return Err(refuse(None, t, Refusal::NotAfterLast { last: live.last_row, t }));
        }
        let Some(sources) = live.sources.as_ref() else {
            return Err(TickError::ChainInput { input: usize::MAX });
        };
        // the stage, on a copy of its state to restore on a refusal
        live.core_backup = live.stage.core;
        live.stage.save_oi(&mut live.oi_backup, &mut live.known_backup);
        let end = spec.end(t, 0).map_err(|e| refuse(None, t, e))?;
        let visible = live.queue.partition_point(|e| e.0 <= end);
        for &(known, _, k, v) in &live.queue[..visible] {
            live.stage.open_interest(known, k, v);
        }
        let res = live.stage.update(spec, t, bars, None);
        let row = match res {
            Err(e) => {
                live.stage.core = live.core_backup;
                live.stage.load_oi(&live.oi_backup, &live.known_backup);
                return Err(refuse(None, t, e));
            }
            Ok(None) => {
                live.queue.drain(..visible);
                live.pushed = 0;
                for &(k, _) in bars {
                    live.last_bar[k] = t;
                }
                live.last_row = t;
                live.ran = false;
                return Ok(false);
            }
            Ok(Some(row)) => row,
        };
        for (v, s) in live.inputs.iter_mut().zip(sources) {
            *v = match *s {
                Src::Col(j) => row[j],
                Src::Ticks(j, p, q) => tick_count(row[j], p, q),
                Src::One => 1.0,
                Src::Unread => f64::NAN,
            };
        }
        let filled = if live.stage.core.filled_now { live.stage.core.last_fill } else { None };
        let mut pushed = None;
        let actions = live.actions;
        if let (Some(p), Some(a)) = (filled, actions) {
            live.action.iter_mut().for_each(|v| *v = f64::NAN);
            if live.action.len() >= 4 {
                live.action[..4].copy_from_slice(&[p.filled, 1.0, 0.0, p.factor]);
            }
            let values = std::mem::take(&mut live.action);
            let r = self.push_roll(a, p.known_at, &values);
            if let Some(l) = self.chain.as_deref_mut() {
                l.action = values;
            }
            match r {
                Ok(prev) => pushed = Some((a, prev)),
                Err(e) => {
                    self.restore_chain();
                    return Err(e);
                }
            }
        }
        let inputs = match self.chain.as_deref_mut() {
            Some(l) => std::mem::take(&mut l.inputs),
            None => return Err(refuse(None, t, Refusal::NoChain)),
        };
        let r = self.update_into(&inputs, out);
        if let Some(l) = self.chain.as_deref_mut() {
            l.inputs = inputs;
        }
        if let Err(e) = r {
            if let Some((a, prev)) = pushed {
                self.unpush_roll(a, prev);
            }
            self.restore_chain();
            return Err(e);
        }
        if let Some(l) = self.chain.as_deref_mut() {
            l.queue.drain(..visible);
            l.pushed = 0;
            for &(k, _) in bars {
                l.last_bar[k] = t;
            }
            l.row = row;
            l.ran = true;
            l.last_row = t;
            if l.broker {
                l.position = out[0];
            }
        }
        Ok(true)
    }

    fn restore_chain(&mut self) {
        if let Some(l) = self.chain.as_deref_mut() {
            l.stage.core = l.core_backup;
            l.stage.load_oi(&l.oi_backup, &l.known_backup);
        }
    }

    /// The stage's columns for the last row that reached the program ([`STAGE_COLUMNS`]); `None` before
    /// the first, or for a program without a chain.
    ///
    /// **Provisional**, with futures: may change in a 1.x feature release.
    pub fn chain_row(&self) -> Option<&[f64; 13]> {
        let l = self.chain.as_deref()?;
        (!l.row[0].is_nan()).then_some(&l.row)
    }

    /// The roll decided and waiting for its fill, if any (`step.roll`).
    ///
    /// **Provisional**, with futures: may change in a 1.x feature release.
    pub fn pending_roll(&self) -> Option<Roll> {
        self.chain.as_deref()?.stage.pending()
    }

    /// The last roll filled, and whether it filled on the last row.
    ///
    /// **Provisional**, with futures: may change in a 1.x feature release.
    pub fn last_roll(&self) -> Option<(Roll, bool)> {
        let l = self.chain.as_deref()?;
        l.stage.core.last_fill.map(|p| (p, l.stage.core.filled_now && l.ran))
    }

    /// The contract held, after the last row (None before the first).
    ///
    /// **Provisional**, with futures: may change in a 1.x feature release.
    pub fn held_contract(&self) -> Option<usize> {
        self.chain.as_deref()?.stage.held()
    }

    /// The stage's warning counts so far: rolls forced, bars a decision waited, bars a fill waited.
    ///
    /// **Provisional**, with futures: may change in a 1.x feature release.
    pub fn chain_counts(&self) -> Option<[u64; 3]> {
        let c = &self.chain.as_deref()?.stage.core;
        Some([c.forced, c.deferred, c.carried])
    }

    /// The live chain's bookkeeping: the last row accepted (NaN before the first), a strategy's position after the
    /// last row that reached the program (NaN otherwise), the open-interest values waiting and the room for them.
    ///
    /// **Provisional**, with futures: may change in a 1.x feature release.
    pub fn chain_live_state(&self) -> Option<[f64; 4]> {
        let l = self.chain.as_deref()?;
        Some([l.last_row, l.position, l.queue.len() as f64, l.capacity as f64])
    }

    pub(crate) fn snapshot_chain(&self, w: &mut Writer) {
        if let Some(l) = self.chain.as_deref() {
            w.u8(TAG_CHAIN);
            l.save(w);
            for &v in &l.row {
                w.f64(canonical_nan(v));
            }
        }
    }

    pub(crate) fn restore_chain_state(&mut self, r: &mut Reader) -> Result<(), SnapshotError> {
        let Some(spec) = self.program.inner.ir.chain.clone() else { return Ok(()) };
        let Some(l) = self.chain.as_deref_mut() else { return Ok(()) };
        let tag = r.u8()?;
        r.check(tag == TAG_CHAIN, "a chain's tag is missing")?;
        l.load(&spec, r)?;
        for v in &mut l.row {
            *v = r.f64()?;
            r.check(written_nan(*v), "a chain's stage column isn't one a snapshot writes")?;
        }
        Ok(())
    }
}
