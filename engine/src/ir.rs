//! The IR text format: parsing and validation. Nothing here is public API;
//! `lib.rs` wraps the result in `Program`.

use crate::broker::{self, Broker};
use crate::calendar::{self, CalField, FlatBy, Table, Timetable};
use crate::cs::{self, Cs, CsOp};
use crate::events::{Bar, EvRead, EventDecl, FieldDecl, Need, Periods, ADJUST, ADJUST_CHANNELS, AGE, ARRIVED, COUNT, GAP,
                    HELD, LIMIT,
                    MAX_PERIODS_AGO, NEW_COUNT, NEW_SUM, TAG_PERIODS};
use crate::kernels::{BarsSince, BinOp, CumExt, CumProd, CumSum, Ema, ExpStats, FFill, Fixed, IntRollSum, Lag,
                     Overflow, Retick, RollArgExt, RollCount, RollExt, RollSum, RollVar, Stateful, Tf, TickScale,
                     TimeEma, TimeExt, TimeSum, TimeVar, Timed, UnOp, ValueWhen, MAX_OCCURRENCE, NAN, TAG_VALUEWHEN,
                     TF_COUNT, TF_DATE, TF_FRESH};
use crate::kernels::{binary, select, unary};
use crate::portfolio::{self, Portfolio};
use crate::rolling::{Co, Order, RollCo, RollMeanDev, RollMoment, RollOrder, RollWeighted, TimeCo, TimeOrder};
use crate::snapshot::{Reader, SnapshotError, Writer};
use crate::stream::run_row;

/// The IR versions this engine reads. Versions 2 to 6 only add ops
/// (2: scans, 3: time windows, 4: conditions, 5: fixed point, 6: panels), so
/// their node lines all parse the same way. IR 7 (design 0006, §5.1) adds
/// declaration lines before `inputs`: the signal's name, each input and output
/// with its name and unit, which inputs are timestamps, and the writer.
/// IR 6's panel programs (a `lanes 1` line and `cs_*` ops, design 0004) run
/// on one instrument as a panel of one lane, and on many through the panel
/// schedules in `panel.rs`. IR 8 is IR 7 plus `cs_account`, the account
/// total of a panel strategy (design 0004, phase 5). IR 9 is IR 8 plus
/// `portfolio`, the portfolio broker (design 0015). IR 10 is IR 9 plus
/// brokers with two exit slots: the "reverse" policy with a market-on-close
/// argument, 18 outputs (design 0016, `broker::TWO_EXITS_VERSION`). IR 11
/// is IR 10 plus portfolios on a tick grid: a `portfolio` line with two more
/// params, the tick's numerator and denominator (design 0015, phase 3).
/// IR 12 is IR 11 plus higher timeframes (design 0018, phase 3): `calendar`
/// tables before `nodes`, the `tf` op and the `on <node>` gate. IR 13 is IR
/// 12 plus the `fresh` accessor, `tf` kind 7 (design 0018, phase 4), which IR
/// 12 reserved and refused. IR 14 is IR 13 plus design 0019's rolling ops:
/// order statistics (`rord`, `trord`), co-moments and regression (`rco`,
/// `trco`), the mean deviation (`rmdev`) and fixed-weight sums (`rwsum`).
/// IR 15 is IR 14 plus capacity brokers (design 0021, `broker::CAPACITY_VERSION`):
/// a `broker` line with design 0022's flag word after the tick pair, bit 0
/// set, three more params and args, and 22 outputs. IR 16 is IR 15 plus
/// margin and financing brokers (design 0022, `broker::MARGIN_VERSION`): bits
/// 2 and 3 of the flag word, each with its params, args and outputs. IR 17
/// adds event inputs (design 0023, phase 3, `EVENTS_VERSION`): `event`,
/// `field` and `evprog` lines before `nodes`, the `ev` read in the main
/// program and `evper` in event programs. IR 18 adds adjusted prices (design
/// 0020, phase 2, `ADJUSTED_VERSION`): the `adjust` op, a read of the adjust
/// kernel of the `actions` event input, whose `event` line has `bar 0.0`
/// (`make_adjust`, `check_adjust`). IR 19 adds brokers with entry orders (design 0036, phase 1,
/// `broker::ENTRY_ORDERS_VERSION`; like every feature, they need a file of at
/// least that version): bit 7 of the flag word, two more params
/// (the stop type and `expire`), two more args (the stop level and `cancel`)
/// and three more outputs. IR 20 adds design 0040's everyday operators
/// (`OPERATORS_VERSION`): `mod`, `floor`, `ceil`, `round`, `cumprod`, `rmom`,
/// `rargext` and `valuewhen`. IR 21 adds brokers with percent costs (design
/// 0039, phase 1, `broker::PERCENT_COSTS_VERSION`): bit 8 of the flag word,
/// four more params (the slippage and half-spread fractions, the off-grid
/// constant slippage and half spread) and one more output per slot. IR 22
/// adds brokers with trade management (design 0036, phase 2,
/// `broker::MANAGEMENT_VERSION`): bit 9 of the flag word, five more params
/// (fill-bar brackets, the trail flag, the activation level's mode,
/// breakeven-moves-the-stop, the offset's mode), two more args (the activation
/// level and the offset) and two more outputs (`best_price`, `stop_floor`).
/// IR 23 adds brokers with cost series (design 0039, phase 2,
/// `broker::COST_SERIES_VERSION`): bit 10 of the flag word, ten more params,
/// one arg per series field and `t` with a timetable, and `timetable` sections
/// after the calendar tables (`parse_timetable`). IR 24 is calendar fields
/// (LUC-119, `CALENDAR_VERSION`). IR 25 adds brokers with account rules
/// (design 0037, phase 2, `broker::ACCOUNT_RULES_VERSION`): bit 11 of the flag
/// word, eighteen more params (the calendar table they name among them), one
/// arg (the bar's time, a timestamp input), sixteen outputs, and `flatby`
/// sections after the timetables (`parse_flatby`). IR 26 adds futures chains
/// (design 0038, phase 3, `CHAIN_VERSION`): a `chain` section after the
/// flat-by tables (`chain::ChainSpec`) and bit 12 of the flag word, the
/// roll block: nine params, three args (`_roll`, `_roll_old_open`,
/// `_expire`) and four outputs. IR 27 marks two corrections, so that a
/// program saved before keeps its results (design 0042, D9): a portfolio's
/// absent rule 2 (LUC-176, `portfolio::HOLD_WHOLE_VERSION`) and bit 13 of the
/// broker's flag word (LUC-178, `broker::REST_FUNDING_VERSION`). IR 28 adds
/// cash dividends (design 0020, phase 4, `broker::DIVIDEND_VERSION`): bit 4 of
/// the `broker` and `portfolio` flag words, no params and one arg (the bar's
/// `_cash`); and back-adjusted prices (phase 5, `GAP_VERSION`): the `actions` input's fifth field `gap` and the
/// `adjust` channel 4 that sums it.
/// IR 29 adds brokers with sizing (design 0036, phase 3, `broker::SIZING_VERSION`): bit 14 of
/// the flag word, two more params (whether the size is a series, whether the quantity is fixed at the decision), two
/// more args (the size, the lot) and four more outputs. IR 30 adds the trade state (design 0036, phase 4,
/// `broker::TRADE_VERSION`): the `trade` op, whose args are those its broker reads during a bar's fills and whose 17
/// outputs are the trade at the bar's close, and bit 15 of the flag word, one more arg (the `trade` node).
/// IR 31 adds brokers with scaling (design 0036, phase 5, `broker::SCALING_VERSION`): bit 16 of the flag word, five more
/// params, four more args and up to 24 more outputs.
/// IR 32 adds
/// the cross-sectional research ops (design 0024, `CS_RESEARCH_VERSION`):
/// `cs_quantile`, `cs_std`, `cs_winsorize` and `cs_bucket`, with the three
/// args of every `cs_*` op, and `cs_reg`, a regression with
/// `(y, by, among, absorb, x1 .. xp)`.
/// IR 33 adds design 0026's stresses to the broker's flag
/// word (`broker::STRESSED_VERSION`): bit 5, the worst fill, with nothing of
/// its own, and bit 6, the delay, with one param (its bars).
pub(crate) const MIN_VERSION: u32 = 1;
pub(crate) const MAX_VERSION: u32 = 33;

/// The first version with `CS_RESEARCH_OPS` (design 0024, phase 3).
pub(crate) const CS_RESEARCH_VERSION: u32 = 32;

/// The first version with futures chains (design 0038, phase 3): the `chain` section and the broker's roll block
/// (bit 12 of its flag word, `broker::ROLL_VERSION`).
pub(crate) const CHAIN_VERSION: u32 = 26;

/// The first version whose saved files carry calendar fields (LUC-119): `derived`, `zone` and `sessions`
/// declaration lines, and `label` lines naming the outputs.
pub(crate) const CALENDAR_VERSION: u32 = 24;
/// Versions between `MIN_VERSION` and `MAX_VERSION` this engine doesn't read (none now).
pub(crate) const RESERVED_VERSIONS: [u32; 0] = [];

/// The first version with adjusted prices: `adjust` and the `actions` input (design 0020, phase 2).
pub(crate) const ADJUSTED_VERSION: u32 = 18;

/// The first version with back-adjusted prices: difference rolls, the `actions` input's `gap` field (design 0020,
/// phase 5).
pub(crate) const GAP_VERSION: u32 = broker::DIVIDEND_VERSION; // with design 0020's phase 4: one number

/// The first version with event inputs (design 0023, phase 3).
pub(crate) const EVENTS_VERSION: u32 = 17;

/// The most inputs a program may have (far above what any signal declares).
pub(crate) const MAX_INPUTS: usize = 1 << 16;

/// The first version with declaration lines (`input`, `output`, `signal`, `writer`).
pub(crate) const DECLS_VERSION: u32 = 7;

/// The cross-sectional ops of IR 6 (design 0004).
const CS_OPS: [&str; 9] =
    ["cs_rank", "cs_mean", "cs_demean", "cs_zscore", "cs_count", "cs_top", "cs_bottom", "cs_sum", "cs_account"];

/// The cross-sectional ops of IR 32 (design 0024).
const CS_RESEARCH_OPS: [&str; 5] = ["cs_quantile", "cs_std", "cs_winsorize", "cs_bucket", "cs_reg"];

fn is_cs(op: &str) -> bool {
    CS_OPS.contains(&op) || CS_RESEARCH_OPS.contains(&op)
}

/// The first version with `cs_account` (design 0004, phase 5).
pub(crate) const ACCOUNT_VERSION: u32 = 8;

/// The first version with `portfolio` (design 0015).
pub(crate) const PORTFOLIO_VERSION: u32 = 9;

/// The first version with a `portfolio` on a tick grid (design 0015, phase 3).
pub(crate) const TICKED_PORTFOLIO_VERSION: u32 = 11;

/// The first version with higher timeframes: `calendar`, `tf` and `on` (design 0018, phase 3).
pub(crate) const TIMEFRAMES_VERSION: u32 = 12;

/// The first version with `fresh`, `tf` kind 7 (design 0018, phase 4).
pub(crate) const FRESH_VERSION: u32 = 13;

/// The first version with design 0019's rolling ops (`rord`, `trord`, `rco`, `trco`, `rmdev`, `rwsum`).
pub(crate) const ROLLING_VERSION: u32 = 14;

/// Design 0019's ops (IR 14).
const ROLLING_OPS: [&str; 6] = ["rord", "trord", "rco", "trco", "rmdev", "rwsum"];

/// The first version with design 0040's everyday operators.
pub(crate) const OPERATORS_VERSION: u32 = 20;

/// Design 0040's ops (IR 20).
const OPERATORS_OPS: [&str; 8] = ["mod", "floor", "ceil", "round", "cumprod", "rmom", "rargext", "valuewhen"];

/// The most `round` decimals, either way: `10^15` is exact (design 0040, §3.7).
const MAX_DECIMALS: f64 = 15.0;

/// A parse error: the 1-based line it is on (0 when it is about the whole
/// text) and a message. `unsupported` names a well-formed feature this engine
/// does not run (none today; kept for features added later).
#[derive(Debug)]
pub(crate) struct ParseError {
    pub line: usize,
    pub message: String,
    pub unsupported: Option<String>,
}

fn perr(line: usize, message: impl Into<String>) -> ParseError {
    ParseError { line, message: message.into(), unsupported: None }
}

type Res<T> = Result<T, ParseError>;

/// Deepest allowed nesting of `scan` bodies (guards the recursive parser).
const MAX_DEPTH: usize = 32;

#[derive(Clone, Debug)]
pub(crate) enum Op {
    Input(usize),
    Const(f64),
    Un(UnOp, usize),
    Bin(BinOp, usize, usize),
    Where(usize, usize, usize),
    St(Stateful, usize),
    Fixed(Box<Fixed>, usize, Option<usize>),
    /// A time window (#3): the value, then the timestamp it was observed at.
    Tw(Timed, usize, usize),
    /// Recursive state; writes its k outputs to its own slot and the k-1 `Slot`s after it.
    Scan(Box<Scan>),
    /// Output j of the multi-output node at index `i - j`; written by that node.
    Slot(usize),
    /// The order layer's broker (#14): 15 outputs, 18 with two exit slots
    /// (design 0016), or 22 with capacity (design 0021), like a scan.
    Broker(Box<Broker>),
    /// A cross-sectional op (design 0004): one value per lane from every
    /// present lane's value at the same row.
    Cs(Cs),
    /// The portfolio broker (design 0015): a cross-lane node with one shared
    /// account, `portfolio::N_OUT` outputs per lane, like a scan.
    Portfolio(Box<Portfolio>),
    /// A higher timeframe's accessor (design 0018): the value, then the timestamp.
    Tf(Box<Tf>, usize, usize),
    /// Co-moments and regression (design 0019): `y`, `x` (a constant NaN
    /// without `x=`), and the timestamp of a time window.
    Co(Box<Co>, usize, usize, Option<usize>),
    /// `valuewhen` (design 0040): the condition, then the value it captures.
    When(Box<ValueWhen>, usize, usize),
    /// `evper` (design 0023, §3.5), in an event program only: the value, then its period.
    Per(Box<Periods>, usize, usize),
    /// A stateful node on a higher timeframe (design 0018, D7): it steps only
    /// on the rows where its gate is true, and holds its outputs in between.
    Gated(Box<Gated>),
    /// A broker's trade as its rules read it (design 0036, phase 4): `broker::N_TRADE` outputs, like a scan. Its step
    /// is the first half of its broker's, whose state it is (`stream::run_node`). Main program only.
    Trade(Box<Trade>),
    /// A calendar field of a timestamp input (LUC-119): a saved file's hidden input column, computed in the
    /// engine from its zone's offsets or its session table. Main program only; it reads its input in place.
    Cal(Box<CalField>),
}

/// A `trade` node (design 0036, phase 4): its args, which are those its broker's fills read (`Broker::fill_args`),
/// and its broker's node.
#[derive(Clone, Debug)]
pub(crate) struct Trade {
    pub args: Vec<usize>,
    pub broker: usize,
}

/// The feedback region of a program with a `trade` node (design 0036, D11): the nodes that read the trade, by any
/// path, and that its broker reads, with the `trade` node, the broker and their slots. A bar's trade depends on the
/// orders the bar before it, so the column schedule runs these row by row, at the `trade` node's place in `order`.
#[derive(Clone, Debug)]
pub(crate) struct Region {
    /// The order the column schedule runs the nodes in: those that don't read the trade, the `trade` node (for the
    /// whole region), then the others that read it.
    pub order: Vec<usize>,
    pub trade: usize,
    /// The region's nodes, in order (their slots are written with them).
    pub nodes: Vec<usize>,
    /// The nodes outside it that it reads.
    pub reads: Vec<usize>,
    /// The nodes (slots too) read after it, or outputs of the program.
    pub exports: Vec<usize>,
}

/// A gated node: `op` steps on the rows where node `gate` (a completed `tf
/// ... closed`) is true, and `held` keeps its outputs (NaN before its first
/// step) for the rows in between. The row schedule keeps them in the node
/// values too; the column schedule carries them from one block to the next;
/// a snapshot writes them after the kernel's state.
#[derive(Clone, Debug)]
pub(crate) struct Gated {
    pub gate: usize,
    pub op: Op,
    pub held: Vec<f64>,
}

impl Op {
    /// Values produced per tick. A node with k > 1 is followed by k-1 `Slot`s.
    pub(crate) fn n_outputs(&self) -> usize {
        match self {
            Op::Scan(s) => s.k,
            Op::Broker(b) => b.n_out(),
            Op::Portfolio(_) => portfolio::N_OUT,
            Op::Trade(_) => broker::N_TRADE,
            Op::Gated(g) => g.op.n_outputs(),
            _ => 1,
        }
    }
}

/// Give every portfolio among `ops` its one lane, for a panel program run on
/// one instrument (always present). Allocates; streams and backtests call it
/// once, before their first row.
pub(crate) fn one_lane(ops: &mut [Op]) {
    for op in ops {
        if let Op::Portfolio(p) = op {
            p.add_lanes(1);
        }
    }
}

/// Recursive state: a nested program (the body) run once per tick on
/// `[previous state..., captures...]`, whose outputs become the new state.
/// If any capture is NaN the outputs are NaN and the state is kept (like `Ema`).
/// Mirrors `Scan` in `python/weir/engine_py.py`.
#[derive(Clone, Debug)]
pub(crate) struct Scan {
    pub caps: Vec<usize>,
    pub k: usize,
    state: Vec<f64>,
    pub out: Vec<f64>,
    pub buf: Vec<f64>,
    ops: Vec<Op>,
    vals: Vec<f64>,
    yields: Vec<usize>,
    /// The body as flat instructions, when every node in it is pure (no
    /// kernel state, no overflow): the column schedule's fast path.
    pure: Option<Vec<Ins>>,
}

/// One node of a pure scan body, with its operands resolved: `vals[d] = ...`.
/// Each computes exactly what `run_row` computes for that node, with the same
/// `unary` / `binary` / `select`, so the two paths agree bit for bit. Constant
/// nodes have no instruction: their value is written once per block.
#[derive(Clone, Copy, Debug)]
enum Ins {
    State(usize, usize),
    Cap(usize, usize),
    Un(UnOp, usize, usize),
    Bin(BinOp, usize, usize, usize),
    Where(usize, usize, usize, usize),
}

/// `ops` as instructions, or `None` if a node keeps state or can overflow.
fn pure_body(ops: &[Op], k: usize) -> Option<Vec<Ins>> {
    let mut prog = Vec::with_capacity(ops.len());
    for (d, op) in ops.iter().enumerate() {
        prog.push(match *op {
            Op::Input(c) if c < k => Ins::State(d, c),
            Op::Input(c) => Ins::Cap(d, c - k),
            Op::Const(_) => continue,
            Op::Un(u, a) => Ins::Un(u, d, a),
            Op::Bin(b, x, y) => Ins::Bin(b, d, x, y),
            Op::Where(c, x, y) => Ins::Where(d, c, x, y),
            Op::St(..) | Op::Fixed(..) | Op::Tw(..) | Op::Scan(_) | Op::Slot(_) | Op::Broker(_) | Op::Cs(_)
            | Op::Portfolio(_) | Op::Tf(..) | Op::Gated(_) | Op::Co(..) | Op::When(..) | Op::Per(..) | Op::Cal(_)
            | Op::Trade(_) => {
                return None
            }
        });
    }
    Some(prog)
}

impl Scan {
    /// One tick. The caller has written the captures into `buf[k..]`.
    #[inline]
    pub fn tick(&mut self, overflow: &mut Overflow, row: usize) {
        let k = self.k;
        if self.buf[k..].iter().any(|v| v.is_nan()) {
            self.out.fill(NAN);
            return;
        }
        self.buf[..k].copy_from_slice(&self.state);
        run_row(&mut self.ops, &mut self.vals, &self.buf, overflow, row);
        for (s, &y) in self.state.iter_mut().zip(&self.yields) {
            *s = self.vals[y];
        }
        self.out.copy_from_slice(&self.state);
    }

    /// Its state variables, then its body's kernels. `out`, `buf` and the
    /// body's node values are rewritten by every tick before they are read.
    fn save(&self, w: &mut Writer) {
        w.f64s(&self.state);
        save_ops(&self.ops, w);
    }

    fn load(&mut self, r: &mut Reader) -> Result<(), SnapshotError> {
        r.f64s_into(&mut self.state)?;
        load_ops(&mut self.ops, r)
    }

    /// The column schedule: `len` ticks, capture m of tick r at `caps[m][r]`,
    /// state variable j written to `outs[j][r]`; `start` is the first tick's row.
    pub fn run(&mut self, caps: &[&[f64]], outs: &mut [&mut [f64]], len: usize, overflow: &mut Overflow, start: usize) {
        if let Some(prog) = self.pure.take() {
            self.run_pure(&prog, caps, outs, len);
            self.pure = Some(prog);
            return;
        }
        let k = self.k;
        for r in 0..len {
            for (m, c) in caps.iter().enumerate() {
                self.buf[k + m] = c[r];
            }
            self.tick(overflow, start + r);
            for (o, &y) in outs.iter_mut().zip(&self.out) {
                o[r] = y;
            }
        }
    }

    /// `run` for a pure body: the same ticks as `tick`, without the generic
    /// node dispatch or the copies through `buf`.
    fn run_pure(&mut self, prog: &[Ins], caps: &[&[f64]], outs: &mut [&mut [f64]], len: usize) {
        let vals = &mut self.vals[..];
        for (d, op) in self.ops.iter().enumerate() {
            if let Op::Const(c) = *op {
                vals[d] = c;
            }
        }
        let mut last_nan = false;
        'tick: for r in 0..len {
            for c in caps {
                if c[r].is_nan() {
                    for o in outs.iter_mut() {
                        o[r] = NAN;
                    }
                    last_nan = true;
                    continue 'tick;
                }
            }
            last_nan = false;
            for ins in prog {
                match *ins {
                    Ins::State(d, j) => vals[d] = self.state[j],
                    Ins::Cap(d, m) => vals[d] = caps[m][r],
                    Ins::Un(u, d, a) => vals[d] = unary(u, vals[a]),
                    Ins::Bin(b, d, x, y) => vals[d] = binary(b, vals[x], vals[y]),
                    Ins::Where(d, c, x, y) => vals[d] = select(vals[c], vals[x], vals[y]),
                }
            }
            for ((s, &y), o) in self.state.iter_mut().zip(&self.yields).zip(outs.iter_mut()) {
                *s = vals[y];
                o[r] = *s;
            }
        }
        if len > 0 {
            if last_nan {
                self.out.fill(NAN);
            } else {
                self.out.copy_from_slice(&self.state);
            }
        }
    }
}

/// Reserve room for `n` points in every time window among `ops`, scan bodies
/// included (`Stream::reserve_time_windows`).
pub(crate) fn reserve_time_windows(ops: &mut [Op], n: usize) {
    for op in ops {
        reserve_one(op, n);
    }
}

fn reserve_one(op: &mut Op, n: usize) {
    match op {
        Op::Tw(k, ..) => k.reserve(n),
        Op::Co(k, ..) => k.reserve(n),
        Op::Scan(sc) => reserve_time_windows(&mut sc.ops, n),
        Op::Gated(g) => reserve_one(&mut g.op, n),
        // no time window (a new variant must be added here: no wildcard, audit 0.8 finding 5)
        Op::Input(_)
        | Op::Const(_)
        | Op::Un(..)
        | Op::Bin(..)
        | Op::Where(..)
        | Op::St(..)
        | Op::Fixed(..)
        | Op::Slot(_)
        | Op::Broker(_)
        | Op::Cs(_)
        | Op::Portfolio(_)
        | Op::Tf(..)
        | Op::When(..)
        | Op::Per(..)
        | Op::Trade(_)
        | Op::Cal(_) => {}
    }
}

/// The snapshot tag of a node: which kernel's state follows it (0: none).
/// `load_ops` refuses a node whose tag differs from the program's.
fn tag(op: &Op) -> u8 {
    match op {
        Op::St(k, _) => k.tag(),
        Op::Fixed(k, ..) => k.tag(),
        Op::Tw(k, ..) => k.tag(),
        Op::Scan(_) => 40,
        Op::Broker(_) => 41,
        Op::Cs(c) if matches!(c.op, CsOp::Account { .. }) => 42,
        Op::Portfolio(_) => 43,
        Op::Tf(..) => Tf::TAG,
        Op::Co(k, ..) => k.tag(),
        Op::When(..) => TAG_VALUEWHEN,
        Op::Per(..) => TAG_PERIODS,
        Op::Gated(g) => tag(&g.op),
        Op::Input(_) | Op::Const(_) | Op::Un(..) | Op::Bin(..) | Op::Where(..) | Op::Slot(_) | Op::Cs(_) => 0,
        Op::Trade(_) => 0, // its state is its broker's
        Op::Cal(_) => 0, // stateless: a program reading the column as an input restores into it (LUC-119)
    }
}

/// Every node's state, in order: its tag, then what its kernel's `save`
/// writes (scan bodies recursively). Node values aren't saved: every tick
/// computes each node before any node reads it, except a gated node's, which
/// it holds (design 0018): those follow its kernel's state.
pub(crate) fn save_ops(ops: &[Op], w: &mut Writer) {
    for op in ops {
        w.u8(tag(op));
        save_op(op, w);
    }
}

fn save_op(op: &Op, w: &mut Writer) {
    match op {
        Op::St(k, _) => k.save(w),
        Op::Fixed(k, ..) => k.save(w),
        Op::Tw(k, ..) => k.save(w),
        Op::Scan(sc) => sc.save(w),
        Op::Broker(b) => b.save(w),
        Op::Cs(c) if matches!(c.op, CsOp::Account { .. }) => w.f64(c.held),
        // on one instrument, its one lane; in a panel, each lane's copy is
        // never stepped (0 lanes): the panel's portfolio follows the lanes
        Op::Portfolio(p) => p.save(w),
        Op::Tf(k, ..) => k.save(w),
        Op::Co(k, ..) => k.save(w),
        Op::When(k, ..) => k.save(w),
        Op::Per(k, ..) => k.save(w),
        Op::Gated(g) => {
            save_op(&g.op, w);
            w.f64s(&g.held);
        }
        // no state (a new variant must be added here: no wildcard, audit 0.8 finding 5)
        Op::Input(_) | Op::Const(_) | Op::Un(..) | Op::Bin(..) | Op::Where(..) | Op::Slot(_) | Op::Cs(_) => {}
        Op::Cal(_) | Op::Trade(_) => {}
    }
}

/// Load what `save_ops` wrote into `ops`, a fresh copy of the same program's nodes.
/// Whether a program's broker or portfolio rescales across splits (design 0020, phase 3: flag bit 1) or is paid cash
/// dividends (phase 4: bit 4); its streams' snapshots then end with the splits memo (`TAG_SPLITS`).
pub(crate) fn splits(ops: &[Op]) -> bool {
    ops.iter().any(|op| match op {
        Op::Broker(b) => b.splits() || b.dividends(),
        Op::Portfolio(p) => p.splits() || p.dividends(),
        _ => false,
    })
}

/// The tag of a splits memo in a snapshot (design 0020, phase 3): what a live process derives a bar's `_split` from
/// (Weir's Python package writes it, as opaque bytes), after everything else.
pub(crate) const TAG_SPLITS: u8 = 48;

/// Write a program's splits memo (`splits`): its tag, length and bytes.
pub(crate) fn save_splits_memo(memo: &[u8], w: &mut Writer) {
    w.u8(TAG_SPLITS);
    w.usize(memo.len());
    w.bytes(memo);
}

/// Read a splits memo written by `save_splits_memo`.
pub(crate) fn load_splits_memo(r: &mut Reader) -> Result<Vec<u8>, SnapshotError> {
    let tag = r.u8()?;
    r.check(tag == TAG_SPLITS, "a splits memo's tag is missing")?;
    let n = r.len(1)?;
    Ok(r.bytes(n)?.to_vec())
}

pub(crate) fn load_ops(ops: &mut [Op], r: &mut Reader) -> Result<(), SnapshotError> {
    for op in ops {
        let found = r.u8()?;
        r.check(found == tag(op), "a node's kernel differs from the program's")?;
        load_op(op, r)?;
    }
    Ok(())
}

fn load_op(op: &mut Op, r: &mut Reader) -> Result<(), SnapshotError> {
    match op {
        Op::St(k, _) => k.load(r)?,
        Op::Fixed(k, ..) => k.load(r)?,
        Op::Tw(k, ..) => k.load(r)?,
        Op::Scan(sc) => sc.load(r)?,
        Op::Broker(b) => b.load(r)?,
        Op::Cs(c) if matches!(c.op, CsOp::Account { .. }) => c.held = r.f64()?,
        Op::Portfolio(p) => p.load(r)?,
        Op::Tf(k, ..) => k.load(r)?,
        Op::Co(k, ..) => k.load(r)?,
        Op::When(k, ..) => k.load(r)?,
        Op::Per(k, ..) => k.load(r)?,
        Op::Gated(g) => {
            load_op(&mut g.op, r)?;
            r.f64s_into(&mut g.held)?;
        }
        // no state (a new variant must be added here: no wildcard, audit 0.8 finding 5)
        Op::Input(_) | Op::Const(_) | Op::Un(..) | Op::Bin(..) | Op::Where(..) | Op::Slot(_) | Op::Cs(_) => {}
        Op::Cal(_) | Op::Trade(_) => {}
    }
    Ok(())
}

/// One `input <i> <name> <unit> [time] [tick=p/q]` line of IR 7.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct InputDecl {
    pub name: String,
    pub unit: String,
    pub time: bool,
    /// A ticked price input's tick size p/q: its values are whole tick counts.
    pub tick: Option<(u64, u64)>,
}

/// One `output <j> <name> <unit>` line of IR 7.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct OutputDecl {
    pub name: String,
    pub unit: String,
}

/// The declaration lines of an IR 7 file.
#[derive(Clone, Debug, Default)]
pub(crate) struct Decls {
    pub writer: Option<String>,
    pub signal: Option<String>,
    pub inputs: Vec<InputDecl>,
    pub outputs: Vec<OutputDecl>,
    /// IR 24's `label <j> <name>` lines: output j's name, where the `output` line names it `out<j>`.
    pub labels: Vec<(usize, usize, String)>,
    /// IR 24's calendar fields, in input order: the hidden input columns the engine computes.
    pub derived: Vec<Derived>,
}

/// One `derived <input> <field> <src> zone|sessions <id>` line of IR 24, its table resolved.
#[derive(Clone, Debug)]
pub(crate) struct Derived {
    pub line: usize,
    pub input: usize,
    pub cal: CalField,
    /// The zone's name or the session calendar's key, as the input's name spells it.
    pub key: String,
}

/// A parsed, validated program.
#[derive(Clone, Debug)]
pub(crate) struct Ir {
    pub version: u32,
    /// IR 7's declarations; `None` for IR 1–6.
    pub decls: Option<Decls>,
    /// FNV-1a 64 over the normalised lines, without the header, `writer`,
    /// `signal` and comments (§5.1).
    pub fingerprint: u64,
    pub n_inputs: usize,
    pub ops: Vec<Op>,
    /// One node index per signal output.
    pub outputs: Vec<usize>,
    /// For each node, the last node that reads it in the column schedule's order (`usize::MAX` for outputs); the
    /// `trade` node for one last read in the feedback region.
    pub last_use: Vec<usize>,
    /// Design 0036, phase 4: the feedback region of a program with a `trade` node.
    pub region: Option<Region>,
    /// A panel program (IR 6's `lanes 1` line, design 0004).
    pub lanes: bool,
    /// The timeframes' checks, per timestamp input (design 0018).
    pub tf: Vec<TfCheck>,
    /// The event inputs (design 0023), in order.
    pub events: Vec<EventDecl>,
    /// The main program's `ev` reads: read j is input column `n_inputs + j`.
    pub reads: Vec<EvRead>,
    /// Design 0038, phase 3: the futures chain the program trades (IR 26's `chain` section), or None.
    pub chain: Option<crate::chain::ChainSpec>,
}

impl Ir {
    /// Values per row the nodes read: the program's inputs, then one per `ev` read (design 0023).
    pub(crate) fn width(&self) -> usize {
        self.n_inputs + self.reads.len()
    }
}

fn window(params: &[f64], line: usize) -> Res<usize> {
    let p = *params.first().ok_or_else(|| perr(line, "missing window parameter"))?;
    if !(p >= 1.0 && p.fract() == 0.0 && p < 1e9) {
        return Err(perr(line, format!("invalid window {p}")));
    }
    Ok(p as usize)
}

/// A time window or half-life in microseconds: a whole number, at least 1 us,
/// small enough that `t - w` is exact.
fn duration(params: &[f64], line: usize) -> Res<f64> {
    let p = *params.first().ok_or_else(|| perr(line, "missing duration parameter"))?;
    if !(p >= 1.0 && p.fract() == 0.0 && p < 9_007_199_254_740_992.0) {
        return Err(perr(line, format!("invalid duration {p} (whole microseconds, at least 1)")));
    }
    Ok(p)
}

type Lines<'a> = dyn Iterator<Item = (usize, &'a str)> + 'a;

fn parse_usize(tok: Option<&str>, what: &str, ln: usize) -> Res<usize> {
    tok.ok_or_else(|| perr(ln, format!("missing {what}")))?.parse().map_err(|_| perr(ln, format!("bad {what}")))
}

/// The sections after the calendar tables that a broker line names: the cost timetables (IR 23) and the account
/// rules' flat-by tables (IR 25).
#[derive(Default)]
pub(crate) struct Sections {
    pub timetables: Vec<Timetable>,
    pub flats: Vec<FlatBy>,
}

/// Where node lines are parsed (design 0023): the main program, which may read
/// event inputs through `ev` lines (`reads` collects them; `evlens` are the
/// event programs' lengths, whose nodes they name), an event program
/// (`event`: exactly `limit` nodes, `evper` allowed, nothing that steps on
/// the bars), or a scan body inside either.
pub(crate) struct Scope<'a> {
    reads: Option<&'a mut Vec<EvRead>>,
    evlens: &'a [usize],
    event: bool,
    limit: Option<usize>,
}

/// Parse node lines until `end` ("output"/"outputs" at top level, "yield" in
/// a scan body), or, in an event program, until it has `scope.limit` nodes.
/// Returns the ops and the indices listed on the end line.
/// `tables` are the program's calendar tables (IR 12), which `tf` nodes name.
#[allow(clippy::too_many_arguments)]
fn parse_ops(lines: &mut Lines, n_inputs: usize, end: &str, depth: usize, version: u32, tables: &[Table],
             extra: &Sections, scope: &mut Scope) -> Res<(Vec<Op>, Vec<usize>)> {
    if depth > MAX_DEPTH {
        return Err(perr(0, format!("scan bodies nested more than {MAX_DEPTH} deep")));
    }
    let mut ops: Vec<Op> = Vec::new();
    loop {
        if scope.limit == Some(ops.len()) {
            check_slots(&ops)?;
            return Ok((ops, Vec::new()));
        }
        let (ln, line) = lines.next().ok_or_else(|| match scope.limit {
            Some(_) => perr(0, "IR ended inside an event program (`evprog`)"),
            None => perr(0, format!("IR ended before `{end}`")),
        })?;
        let ln = ln + 1;
        let mut tok = line.split_whitespace();
        let head = match tok.next() {
            Some(head) => head,
            None => continue, // blank lines are filtered out before this
        };
        if scope.limit.is_none() && (head == end || (end == "output" && head == "outputs")) {
            let count = if head == "output" { 1 } else { parse_usize(tok.next(), "output count", ln)? };
            if count == 0 {
                return Err(perr(ln, format!("`{head}` needs at least one index")));
            }
            if count > line.len() {
                return Err(perr(ln, format!("{count} indices is more than the line holds")));
            }
            let mut idx = Vec::with_capacity(count);
            for _ in 0..count {
                let i = parse_usize(tok.next(), "index", ln)?;
                if i >= ops.len() {
                    return Err(perr(ln, format!("`{end}` index %{i} out of range")));
                }
                idx.push(i);
            }
            check_slots(&ops)?;
            return Ok((ops, idx));
        }
        let nargs = parse_usize(tok.next(), "arg count", ln)?;
        // each argument and parameter takes at least two bytes of the line: a count beyond that can't be
        // right, and mustn't become an allocation's size
        if nargs > line.len() {
            return Err(perr(ln, format!("{nargs} args is more than the line holds")));
        }
        let mut args = Vec::with_capacity(nargs);
        for _ in 0..nargs {
            let a = parse_usize(tok.next(), "arg", ln)?;
            if a >= ops.len() {
                return Err(perr(ln, format!("argument %{a} is not defined before use")));
            }
            args.push(a);
        }
        let np = parse_usize(tok.next(), "param count", ln)?;
        if np > line.len() {
            return Err(perr(ln, format!("{np} params is more than the line holds")));
        }
        if scope.event && (matches!(head, "broker" | "portfolio" | "tf" | "trade") || is_cs(head)) {
            return Err(perr(ln, format!("`{head}` in an event program: an event program steps once per event, \
                                         on its fields alone (W0224)")));
        }
        if head == "ev" {
            // design 0023: a read of an event input, which becomes the input column after the program's own
            let params = (0..np).map(|_| tok.next().ok_or_else(|| perr(ln, "missing param"))?.parse::<f64>()
                .map_err(|_| perr(ln, "bad param"))).collect::<Res<Vec<f64>>>()?;
            if tok.next().is_some() {
                return Err(perr(ln, "unexpected tokens after an `ev` line's params"));
            }
            let reads = match (&mut scope.reads, depth) {
                (Some(reads), 0) => reads,
                _ => return Err(perr(ln, "`ev` outside the main program: an event program or a scan body reads \
                                          its own inputs (W0224)")),
            };
            let rd = make_ev(&args, &params, scope.evlens, version, ln)?;
            reads.push(rd);
            ops.push(Op::Input(n_inputs + reads.len() - 1));
            continue;
        }
        if head == "adjust" {
            // design 0020: a read of the adjust kernel, which becomes an input column as an `ev` read does
            let params = (0..np).map(|_| tok.next().ok_or_else(|| perr(ln, "missing param"))?.parse::<f64>()
                .map_err(|_| perr(ln, "bad param"))).collect::<Res<Vec<f64>>>()?;
            if tok.next().is_some() {
                return Err(perr(ln, "unexpected tokens after an `adjust` line's params"));
            }
            let reads = match (&mut scope.reads, depth) {
                (Some(reads), 0) => reads,
                _ => return Err(perr(ln, "`adjust` outside the main program: the adjust kernel is read by the \
                                          main program only")),
            };
            let rd = make_adjust(&args, &params, scope.evlens, version, ln)?;
            reads.push(rd);
            ops.push(Op::Input(n_inputs + reads.len() - 1));
            continue;
        }
        let op = {
            let tokens = (0..np).map(|_| tok.next().ok_or_else(|| perr(ln, "missing param")));
            if matches!(head, "iadd" | "isub" | "imul" | "icumsum" | "irsum" | "t2p" | "p2t") {
                let tokens = tokens.collect::<Res<Vec<_>>>()?;
                make_fixed(head, &args, &tokens, ln)?
            } else if head == "portfolio" && np == portfolio::N_PARAMS + 2 {
                // a portfolio on the tick grid (IR 11): the usual params, then the tick's numerator and denominator
                if depth > 0 {
                    return Err(perr(ln, "`portfolio` inside a scan body: a scan steps per lane"));
                }
                let tokens = tokens.collect::<Res<Vec<_>>>()?;
                let (params, tick) = tokens.split_at(portfolio::N_PARAMS);
                let params = params.iter().map(|p| p.parse().map_err(|_| perr(ln, "bad param")))
                    .collect::<Res<Vec<f64>>>()?;
                let scale = tick_scale("portfolio", tick[0], tick[1], ln)?;
                let p = Portfolio::with_ticks(&args, &params, Some(scale)).map_err(|e| perr(ln, e))?;
                Op::Portfolio(Box::new(p))
            } else if head == "portfolio" && np == portfolio::N_PARAMS + 3 {
                // design 0020, phase 3: design 0022's flag word on the portfolio line, after the tick pair (`0 0` off
                // a grid); a portfolio takes bit 1 (splits, IR 18) and bit 4 (phase 4's cash dividends, IR 28), each
                // with no params and one more arg
                if depth > 0 {
                    return Err(perr(ln, "`portfolio` inside a scan body: a scan steps per lane"));
                }
                let tokens = tokens.collect::<Res<Vec<_>>>()?;
                let (params, rest) = tokens.split_at(portfolio::N_PARAMS);
                let params = params.iter().map(|p| p.parse().map_err(|_| perr(ln, "bad param")))
                    .collect::<Res<Vec<f64>>>()?;
                let scale = if rest[..2] == ["0", "0"] { None } else { Some(tick_scale("portfolio", rest[0], rest[1], ln)?) };
                let flags = broker::parse_flag_word(rest[2], version).map_err(|e| perr(ln, e.replace("`broker`", "`portfolio`")))?;
                if flags & !(broker::FLAG_SPLIT | broker::FLAG_DIVIDEND) != 0 {
                    return Err(perr(ln, format!("`portfolio`: flag word {flags}: a portfolio takes only bits 1 (splits) \
                                                 and 4 (cash dividends, design 0020)")));
                }
                let (split, dividend) = (flags & broker::FLAG_SPLIT != 0, flags & broker::FLAG_DIVIDEND != 0);
                let p = Portfolio::with_flags(&args, &params, scale, split, dividend).map_err(|e| perr(ln, e))?;
                Op::Portfolio(Box::new(p))
            } else if head == "broker" && np == broker::N_PARAMS + 2 {
                // a broker on the tick grid: the usual params, then the tick's numerator and denominator
                let tokens = tokens.collect::<Res<Vec<_>>>()?;
                let (params, tick) = tokens.split_at(broker::N_PARAMS);
                let params = params.iter().map(|p| p.parse().map_err(|_| perr(ln, "bad param")))
                    .collect::<Res<Vec<f64>>>()?;
                let scale = if tick == ["0", "0"] { None } else { Some(tick_scale("broker", tick[0], tick[1], ln)?) };
                let b = Broker::with_ticks(&args, &params, scale).map_err(|e| perr(ln, e))?;
                Op::Broker(Box::new(b))
            } else if head == "broker" && np > broker::N_PARAMS + 2 {
                // design 0022's flag word after the tick pair: its bits fix every other count of the line
                let tokens = tokens.collect::<Res<Vec<_>>>()?;
                let op = make_flagged_broker(&args, &tokens, version, ln, tables, extra)?;
                if depth > 0 && matches!(&op, Op::Broker(b) if b.trade_state()) {
                    return Err(perr(ln, "`broker` with trade state inside a scan body: its `trade` node is in the main \
                                         program"));
                }
                op
            } else if head == "trade" {
                // design 0036, phase 4: checked against its broker once every node is read (`trade_region`)
                if version < broker::TRADE_VERSION {
                    return Err(perr(ln, format!("`trade` needs IR {} or later (this file is IR {version})",
                                                broker::TRADE_VERSION)));
                }
                if depth > 0 {
                    return Err(perr(ln, "`trade` inside a scan body: it is the main program's broker's"));
                }
                if np != 0 || !(5..=broker::N_TRADE_ARGS_MAX).contains(&args.len()) {
                    return Err(perr(ln, format!("`trade` takes 5 to {} args and no params", broker::N_TRADE_ARGS_MAX)));
                }
                Op::Trade(Box::new(Trade { args, broker: 0 }))
            } else {
                let params: Vec<f64> = tokens.map(|p| p?.parse().map_err(|_| perr(ln, "bad param")))
                    .collect::<Res<_>>()?;
                if is_cs(head) {
                    if depth > 0 {
                        return Err(perr(ln, format!("`{head}` inside a scan body: a scan steps per lane (W0306)")));
                    }
                    if CS_RESEARCH_OPS.contains(&head) && version < CS_RESEARCH_VERSION {
                        return Err(perr(ln, format!("`{head}` needs IR {CS_RESEARCH_VERSION} or later (this file is \
                                                     IR {version})")));
                    }
                    if head == "cs_reg" { make_cs_reg(&args, &params, &ops, ln)? }
                    else { make_cs(head, &args, &params, &ops, ln)? }
                } else if head == "portfolio" {
                    if depth > 0 {
                        return Err(perr(ln, "`portfolio` inside a scan body: a scan steps per lane"));
                    }
                    Op::Portfolio(Box::new(Portfolio::new(&args, &params).map_err(|e| perr(ln, e))?))
                } else if head == "tf" {
                    make_tf(&args, &params, &ops, tables, depth, version, ln)?
                } else if head == "evper" {
                    if !scope.event || depth > 0 {
                        return Err(perr(ln, "`evper` outside an event program: periods are on the event clock"));
                    }
                    make_evper(&args, &params, ln)?
                } else if ROLLING_OPS.contains(&head) {
                    make_rolling(head, &args, &params, version, ln)?
                } else if OPERATORS_OPS.contains(&head) {
                    make_operator(head, &args, &params, version, ln)?
                } else {
                    match head {
                        "scan" => {
                            let k = params.len();
                            if k == 0 {
                                return Err(perr(ln, "`scan` needs at least one initial value"));
                            }
                            match lines.next() {
                                Some((_, l)) if l.trim() == "{" => {}
                                _ => return Err(perr(ln, "`scan` must be followed by `{`")),
                            }
                            let n_body = k + args.len();
                            let mut inner = Scope { reads: None, evlens: scope.evlens, event: scope.event, limit: None };
                            let (body, yields) = parse_ops(lines, n_body, "yield", depth + 1, version, tables,
                                                           extra, &mut inner)?;
                            if yields.len() != k {
                                return Err(perr(ln, format!("scan has {k} state variables but its body yields {}",
                                                            yields.len())));
                            }
                            match lines.next() {
                                Some((_, l)) if l.trim() == "}" => {}
                                _ => return Err(perr(ln, "scan body must end with `}`")),
                            }
                            Op::Scan(Box::new(Scan {
                                caps: args,
                                k,
                                state: params.clone(),
                                out: vec![NAN; k],
                                buf: vec![NAN; n_body],
                                vals: vec![NAN; body.len()],
                                pure: pure_body(&body, k),
                                ops: body,
                                yields,
                            }))
                        }
                        "slot" => {
                            if args.len() != 1 || params.len() != 1 {
                                return Err(perr(ln, "`slot` takes 1 arg and 1 param"));
                            }
                            Op::Slot(args[0])
                        }
                        other => make(other, &args, &params, ln)?,
                    }
                }
            }
        };
        if let Op::Input(c) = op {
            if c >= n_inputs {
                return Err(perr(ln, format!("input column {c} out of range")));
            }
        }
        if let Op::Portfolio(p) = &op {
            p.check_version(version).map_err(|e| perr(ln, e))?;
        }
        // IR 12: `on <node>` gates a stateful node (design 0018); earlier versions ignore trailing tokens, as they did
        let op = if version >= TIMEFRAMES_VERSION {
            match tok.next() {
                Some("on") if scope.event => return Err(perr(ln, "`on` in an event program: it steps once per event")),
                Some("on") => {
                    let g = parse_usize(tok.next(), "gate", ln)?;
                    if tok.next().is_some() {
                        return Err(perr(ln, "unexpected tokens after the gate"));
                    }
                    gated(op, g, &ops, depth, ln)?
                }
                Some(other) => return Err(perr(ln, format!("unexpected `{other}` after the params (expected `on <node>`)"))),
                None => op,
            }
        } else {
            op
        };
        ops.push(op);
    }
}

/// A `tf` node (design 0018, §5.2): args `(x, t)`, `t` an input; params
/// `(kind, mode, period, origin, bar, table)`: `kind` 0 to 10 (`first`,
/// `last`, `max`, `min`, `sum`, `count`, `closed`, `fresh`, `start`, `end`,
/// `date`), `mode` 0 (completed) or 1 (so far, value kinds only), `period`
/// and `origin` in µs for `fmod` buckets (0 with a table), the base `bar` in
/// µs, and `table`, a calendar table's id or -1.
fn make_tf(a: &[usize], p: &[f64], ops: &[Op], tables: &[Table], depth: usize, version: u32, ln: usize) -> Res<Op> {
    if version < TIMEFRAMES_VERSION {
        return Err(perr(ln, format!("`tf` needs IR {TIMEFRAMES_VERSION} or later (this file is IR {version})")));
    }
    if depth > 0 {
        return Err(perr(ln, "`tf` inside a scan body: a timeframe steps on every base row (W0211)"));
    }
    if a.len() != 2 || p.len() != 6 {
        return Err(perr(ln, "`tf` takes 2 args (x, t) and 6 params (kind, mode, period, origin, bar, table)"));
    }
    if !matches!(ops[a[1]], Op::Input(_)) {
        return Err(perr(ln, "a timeframe's timestamp (its second argument) must be an input"));
    }
    let whole = |v: f64, lo: f64| v >= lo && v.fract() == 0.0 && v.abs() < calendar::LIMIT as f64;
    let (kind, mode, period, origin, bar, table) = (p[0], p[1], p[2], p[3], p[4], p[5]);
    if !(whole(kind, 0.0) && kind <= f64::from(TF_DATE)) {
        return Err(perr(ln, format!("`tf`: unknown kind {kind}")));
    }
    let kind = kind as u8;
    if kind == TF_FRESH && version < FRESH_VERSION {
        return Err(perr(ln, format!("`tf`: `fresh` (kind 7) needs IR {FRESH_VERSION} or later (this file is IR {version})")));
    }
    if !(mode == 0.0 || (mode == 1.0 && kind <= TF_COUNT)) {
        return Err(perr(ln, format!("`tf`: mode {mode} (0: completed; 1: so far, for first to count)")));
    }
    if !whole(bar, 1.0) {
        return Err(perr(ln, format!("`tf`: invalid bar {bar} (whole microseconds, at least 1)")));
    }
    let table = if table == -1.0 {
        if !whole(period, 1.0) || !whole(origin, -(calendar::LIMIT as f64)) || bar >= period {
            return Err(perr(ln, format!("`tf`: invalid period {period} or origin {origin} \
                                         (whole microseconds, a period longer than the bar)")));
        }
        None
    } else {
        if !(whole(table, 0.0) && (table as usize) < tables.len()) {
            return Err(perr(ln, format!("`tf`: calendar table {table} is not defined")));
        }
        if period != 0.0 || origin != 0.0 {
            return Err(perr(ln, "`tf`: a timeframe on a calendar table has period and origin 0"));
        }
        Some(tables[table as usize].clone())
    };
    Ok(Op::Tf(Box::new(Tf::new(kind, mode == 1.0, period, origin, bar, table)), a[0], a[1]))
}

/// A whole number of microseconds below 2^53 in magnitude, at least `min`.
fn whole_us(v: f64, min: f64) -> bool {
    v >= min && v.fract() == 0.0 && v.abs() < LIMIT
}

/// An `ev` read (design 0023, §5.2): no args; params `(input, kind, node, n, mode)`: `kind` 0 `held`, 1 `age`,
/// 2 `count`, 3 `arrived`, 4 `new_count`, 5 `new_sum`; `node` the event-program node `held` and `new_sum` read,
/// -1 for the others; `n` the window of `count` in µs (0 for all), 0 for the others; `mode` 0 (plain) or 1
/// (`at_open`).
fn make_ev(a: &[usize], p: &[f64], evlens: &[usize], version: u32, ln: usize) -> Res<EvRead> {
    if version < EVENTS_VERSION {
        return Err(perr(ln, format!("`ev` needs IR {EVENTS_VERSION} or later (this file is IR {version})")));
    }
    if !a.is_empty() || p.len() != 5 {
        return Err(perr(ln, "`ev` takes no args and 5 params (input, kind, node, n, mode)"));
    }
    let (k, kind, node, n, mode) = (p[0], p[1], p[2], p[3], p[4]);
    if !(whole_us(k, 0.0) && (k as usize) < evlens.len()) {
        return Err(perr(ln, format!("`ev`: event input {k} is not declared")));
    }
    let input = k as usize;
    if !(whole_us(kind, 0.0) && kind <= f64::from(NEW_SUM)) {
        return Err(perr(ln, format!("`ev`: unknown kind {kind} (0 to 5)")));
    }
    let kind = kind as u8;
    let node = if kind == HELD || kind == NEW_SUM {
        if !(whole_us(node, 0.0) && (node as usize) < evlens[input]) {
            return Err(perr(ln, format!("`ev`: node {node} is not in event input {input}'s program")));
        }
        node as usize
    } else if node == -1.0 {
        usize::MAX
    } else {
        return Err(perr(ln, format!("`ev`: kind {kind} reads no node (-1), found {node}")));
    };
    let window = kind == COUNT && whole_us(n, 0.0);
    if !(window || n == 0.0) {
        return Err(perr(ln, format!("`ev`: invalid window {n} (whole microseconds for `count`, 0 otherwise)")));
    }
    if !(mode == 0.0 || mode == 1.0) {
        return Err(perr(ln, format!("`ev`: mode {mode} (0: plain; 1: at_open)")));
    }
    debug_assert!(matches!(kind, HELD | AGE | COUNT | ARRIVED | NEW_COUNT | NEW_SUM));
    Ok(EvRead { input, kind, node, n, mode: mode as usize })
}

/// An `adjust` read (design 0020, §6.1): no args; params `(input, channel)`: the `actions` event input whose
/// adjust kernel it reads, and the channel, 0 the product of the splits, 1 of the rolls, 2 the cash due on the row,
/// 3 the row's step and (phase 5, IR 28) 4 the sum of the difference rolls' gaps. The input's shape is checked once the program is read (`check_adjust`).
fn make_adjust(a: &[usize], p: &[f64], evlens: &[usize], version: u32, ln: usize) -> Res<EvRead> {
    if version < ADJUSTED_VERSION {
        return Err(perr(ln, format!("`adjust` needs IR {ADJUSTED_VERSION} or later (this file is IR {version})")));
    }
    if !a.is_empty() || p.len() != 2 {
        return Err(perr(ln, "`adjust` takes no args and 2 params (input, channel)"));
    }
    let (k, channel) = (p[0], p[1]);
    if !(whole_us(k, 0.0) && (k as usize) < evlens.len()) {
        return Err(perr(ln, format!("`adjust`: event input {k} is not declared")));
    }
    let channels = if version < GAP_VERSION { ADJUST_CHANNELS } else { GAP as usize + 1 };
    if !(whole_us(channel, 0.0) && channel < channels as f64) {
        return Err(perr(ln, format!("`adjust`: unknown channel {channel} (0 to {})", channels - 1)));
    }
    Ok(EvRead { input: k as usize, kind: ADJUST, node: usize::MAX, n: channel, mode: 0 })
}

/// The fields of the `actions` input (design 0020, §4.2): name, unit, whether it is a time. The last one, `gap`, is
/// there only in a program with back-adjusted prices (phase 5).
const ACTION_FIELDS: [(&str, &str, bool); 5] =
    [("effective", "Time", true), ("split", "Ratio", false), ("cash", "Price", false), ("roll", "Ratio", false),
     ("gap", "Price", false)];

/// Whether an event input is the `actions` input the compiler adds for adjusted prices (design 0020): named
/// `actions`, per instrument, `bar 0.0` (visible from the first row starting at or after `known_at`), no delay,
/// period or revision, the four fields of §4.2 (and, with difference rolls, a fifth, `gap`) and an empty event program.
pub(crate) fn is_actions(d: &EventDecl) -> bool {
    d.name == "actions" && !d.global && matches!(d.bar, Bar::Fixed(b) if b == 0.0) && d.delay == 0.0 && !d.period
        && !d.revision && d.ops.is_empty()
        && matches!(d.fields.len(), 4 | 5)
        && d.fields.iter().zip(ACTION_FIELDS).all(|(f, (n, u, t))| f.name == n && f.unit == u && f.time == t
                                                   && f.tick.is_none())
}

/// Every `adjust` read names an `actions` input, and only such an input has `bar 0.0` (design 0020).
fn check_adjust(events: &[EventDecl], reads: &[EvRead], version: u32) -> Res<()> {
    for d in events.iter().filter(|d| is_actions(d) && d.fields.len() == 5) {
        if version < GAP_VERSION {
            return Err(perr(0, format!("the `{}` input's field `gap` (back-adjusted prices, design 0020) needs IR \
                                        {GAP_VERSION} or later (this file is IR {version})", d.name)));
        }
    }
    for rd in reads.iter().filter(|rd| rd.kind == ADJUST) {
        if !is_actions(&events[rd.input]) {
            return Err(perr(0, format!("`adjust` reads event input {}, which isn't an `actions` input (`event <k> \
                                        actions scope instrument bar 0.0 delay 0.0 period 0 revision 0 fields 4`, \
                                        fields effective, split, cash and roll, and no event program)", rd.input)));
        }
        if rd.n == f64::from(GAP) && events[rd.input].fields.len() != 5 {
            return Err(perr(0, format!("`adjust` reads channel {GAP} (the gaps of difference rolls) of event input {}, \
                                        which has no `gap` field", rd.input)));
        }
    }
    for (k, d) in events.iter().enumerate() {
        if matches!(d.bar, Bar::Fixed(b) if b == 0.0) && !is_actions(d) {
            return Err(perr(0, format!("event input {k} has `bar 0.0`, which only the `actions` input of adjusted \
                                        prices may have (IR {ADJUSTED_VERSION})")));
        }
    }
    Ok(())
}

/// `evper` (design 0023, §3.5), in an event program: args `(x, period)`; params `(n, which)`: the period `n`
/// before the newest (0 to 10,000), its first print (`which` 0) or its latest revision (1).
fn make_evper(a: &[usize], p: &[f64], ln: usize) -> Res<Op> {
    if a.len() != 2 || p.len() != 2 {
        return Err(perr(ln, "`evper` takes 2 args (x, period) and 2 params (n, which)"));
    }
    if !(whole_us(p[0], 0.0) && p[0] <= MAX_PERIODS_AGO as f64) {
        return Err(perr(ln, format!("`evper`: invalid n {} (0 to {MAX_PERIODS_AGO} periods)", p[0])));
    }
    if !(p[1] == 0.0 || p[1] == 1.0) {
        return Err(perr(ln, format!("`evper`: which {} (0: first print; 1: latest revision)", p[1])));
    }
    Ok(Op::Per(Box::new(Periods::new(p[0] as usize, p[1] as usize)), a[0], a[1]))
}

/// The lines of one event input (design 0023, §5.2), from its `event` line (`line`, at `ln`) to the end of its
/// event program: `event <k> <name> scope <instrument|global> bar <us | session calendar <id>> delay <us>
/// period <0|1> revision <0|1> fields <n> [t <input>]`, then `n` lines `field <k> <j> <name> <unit> [time]
/// [tick=p/q]`, then `evprog <k> <m>` and its `m` nodes, whose inputs are the fields, then `e`, then `period`.
fn parse_event(ln: usize, line: &str, lines: &mut Lines, k: usize, version: u32, tables: &[Table]) -> Res<EventDecl> {
    if version < EVENTS_VERSION {
        return Err(perr(ln, format!("`event` needs IR {EVENTS_VERSION} or later (this file is IR {version})")));
    }
    let shape = "expected `event <k> <name> scope <instrument|global> bar <us | session calendar <id>> delay <us> \
                 period <0|1> revision <0|1> fields <n> [t <input>]`";
    let mut tok = line.split_whitespace().skip(1);
    let found = parse_usize(tok.next(), "event id", ln)?;
    if found != k {
        return Err(perr(ln, format!("expected `event {k}`, found `event {found}`: number the inputs in order")));
    }
    let name = token(tok.next(), "event input name", ln)?.to_string();
    let word = |tok: &mut dyn Iterator<Item = &str>, w: &str| -> Res<()> {
        if tok.next() == Some(w) { Ok(()) } else { Err(perr(ln, shape)) }
    };
    word(&mut tok, "scope")?;
    let global = match tok.next() {
        Some("instrument") => false,
        Some("global") => true,
        _ => return Err(perr(ln, shape)),
    };
    word(&mut tok, "bar")?;
    let number = |t: Option<&str>| -> Res<f64> {
        t.ok_or_else(|| perr(ln, shape))?.parse::<f64>().map_err(|_| perr(ln, shape))
    };
    let bar = match tok.next() {
        Some("session") => {
            if tok.next() != Some("calendar") {
                return Err(perr(ln, shape));
            }
            let id = parse_usize(tok.next(), "calendar id", ln)?;
            Bar::Session(tables.get(id).cloned().ok_or_else(|| perr(ln, format!("calendar table {id} is not defined")))?)
        }
        t => {
            let b = number(t)?;
            // design 0020: the `actions` input has `bar 0.0` (IR 18; `check_adjust` checks its shape)
            let zero = b == 0.0 && version >= ADJUSTED_VERSION && name == "actions";
            if !(whole_us(b, 1.0) || zero) {
                return Err(perr(ln, format!("invalid bar {b} (whole microseconds, at least 1)")));
            }
            Bar::Fixed(b)
        }
    };
    if tok.next() != Some("delay") {
        return Err(perr(ln, shape));
    }
    let delay = number(tok.next())?;
    if !whole_us(delay, 0.0) {
        return Err(perr(ln, format!("invalid delay {delay} (whole microseconds, at least 0)")));
    }
    let flag = |tok: &mut dyn Iterator<Item = &str>, w: &str| -> Res<bool> {
        if tok.next() != Some(w) {
            return Err(perr(ln, shape));
        }
        match tok.next() {
            Some("0") => Ok(false),
            Some("1") => Ok(true),
            _ => Err(perr(ln, shape)),
        }
    };
    let period = flag(&mut tok, "period")?;
    let revision = flag(&mut tok, "revision")?;
    if revision && !period {
        return Err(perr(ln, "`revision 1` needs `period 1`: a revision is of a period"));
    }
    if tok.next() != Some("fields") {
        return Err(perr(ln, shape));
    }
    let nf = parse_usize(tok.next(), "field count", ln)?;
    if nf == 0 || nf > MAX_INPUTS {
        return Err(perr(ln, format!("an event input has 1 to {MAX_INPUTS} fields, not {nf}")));
    }
    let (t_input, t_named) = match tok.next() {
        None => (usize::MAX, false),
        Some("t") => (parse_usize(tok.next(), "time input", ln)?, true),
        Some(_) => return Err(perr(ln, shape)),
    };
    if tok.next().is_some() {
        return Err(perr(ln, shape));
    }
    let mut fields: Vec<FieldDecl> = Vec::new();
    for j in 0..nf {
        let (fl, l) = lines.next().ok_or_else(|| perr(0, "IR ended inside an event input's `field` lines"))?;
        let fl = fl + 1;
        let mut tok = l.split_whitespace();
        if tok.next() != Some("field") {
            return Err(perr(fl, format!("expected `field {k} {j} <name> <unit>`")));
        }
        let (fk, fj) = (parse_usize(tok.next(), "event id", fl)?, parse_usize(tok.next(), "field index", fl)?);
        if fk != k || fj != j {
            return Err(perr(fl, format!("expected `field {k} {j}`, found `field {fk} {fj}`: declare them in order")));
        }
        let fname = token(tok.next(), "field name", fl)?;
        let unit = token(tok.next(), "field unit", fl)?;
        let (mut time, mut tick) = (false, None);
        for f in tok {
            match f {
                "time" if !time => time = true,
                _ if f.starts_with("tick=") && tick.is_none() => tick = Some(decl_tick(&f[5..], fl)?),
                _ => return Err(perr(fl, format!("unknown field flag `{f}` (expected `time` or `tick=p/q`)"))),
            }
        }
        if time && tick.is_some() {
            return Err(perr(fl, "a time field can't have a tick"));
        }
        if fields.iter().any(|f| f.name == fname) {
            return Err(perr(fl, format!("field `{fname}` is declared twice")));
        }
        fields.push(FieldDecl { name: fname.to_string(), unit: unit.to_string(), time, tick });
    }
    let (pl, l) = lines.next().ok_or_else(|| perr(0, "IR ended before an event input's `evprog` line"))?;
    let pl = pl + 1;
    let mut tok = l.split_whitespace();
    if tok.next() != Some("evprog") || parse_usize(tok.next(), "event id", pl)? != k {
        return Err(perr(pl, format!("expected `evprog {k} <nodes>`")));
    }
    let m = parse_usize(tok.next(), "node count", pl)?;
    if tok.next().is_some() {
        return Err(perr(pl, format!("expected `evprog {k} <nodes>`")));
    }
    let mut scope = Scope { reads: None, evlens: &[], event: true, limit: Some(m) };
    let (ops, _) = parse_ops(lines, nf + 2, "", 0, version, tables, &Sections::default(), &mut scope)?;
    Ok(EventDecl { name, global, bar, delay, period, revision, fields, t_input, t_named, ops, needs: [None, None] })
}

/// What each visibility of each event input keeps, from the main program's reads (`event_read_needs` in Python).
fn event_needs(events: &mut [EventDecl], reads: &[EvRead]) {
    for rd in reads {
        let gaps = events[rd.input].fields.len() == 5; // of the `actions` input (`check_adjust`)
        let need = events[rd.input].needs[rd.mode].get_or_insert_with(Need::default);
        if rd.kind == NEW_SUM && !need.sums.contains(&rd.node) {
            need.sums.push(rd.node);
            need.sums.sort_unstable();
        }
        need.adjust |= rd.kind == ADJUST;
        need.gaps = need.adjust && gaps;
        if rd.kind == COUNT && rd.n != 0.0 && !need.windows.contains(&rd.n) {
            need.windows.push(rd.n);
            need.windows.sort_by(f64::total_cmp);
        }
    }
}

/// One of design 0019's ops (§5.2): IR 14.
///
/// - `rord <x>` and `trord <x> <t>`: params `kind` (0 median, 1 quantile,
///   2 rank), `n` (or the window in µs), `q` in [0, 1], `interp` (0 to 5,
///   `nearest_rank` being 5), `method` (0 to 2), `ascending` and `pct` (0 or 1).
/// - `rco <y> <x>` and `trco <y> <x> <t>`: params `kind` (0 cov, 1 corr,
///   2 slope, 3 intercept, 4 fitted, 5 residual, 6 r2), `n` (at least 2) or the
///   window, `has_x` (0 or 1; without it, `x` is ignored).
/// - `rmdev <x>`: `n`. `rwsum <x>`: `n`, then the `n` weights, oldest first, finite.
fn make_rolling(op: &str, a: &[usize], p: &[f64], version: u32, ln: usize) -> Res<Op> {
    if version < ROLLING_VERSION {
        return Err(perr(ln, format!("`{op}` needs IR {ROLLING_VERSION} or later (this file is IR {version})")));
    }
    let (nargs, nparams) = match op {
        "rord" => (1, 7),
        "trord" => (2, 7),
        "rco" => (2, 3),
        "trco" => (3, 3),
        "rmdev" => (1, 1),
        "rwsum" => {
            (1, p.first().map_or(0, |&n| if n >= 1.0 && n.fract() == 0.0 && n < 1e9 { n as usize + 1 } else { 0 }))
        }
        _ => return Err(no_constructor(op, "ROLLING_OPS", ln)),
    };
    if a.len() != nargs {
        return Err(perr(ln, format!("`{op}` takes {nargs} args, got {}", a.len())));
    }
    if p.len() != nparams || nparams == 0 {
        return Err(perr(ln, match op {
            "rwsum" => "`rwsum` takes a window n of at least 1, then n weights".to_string(),
            _ => format!("`{op}` takes {nparams} params, got {}", p.len()),
        }));
    }
    let code = |v: f64, max: u8, what: &str| -> Res<u8> {
        if v >= 0.0 && v.fract() == 0.0 && v <= f64::from(max) {
            Ok(v as u8)
        } else {
            Err(perr(ln, format!("`{op}`: invalid {what} {v} (0 to {max})")))
        }
    };
    let timed = op.starts_with('t');
    Ok(match op {
        "rord" | "trord" => {
            let kind = code(p[0], 2, "kind")?;
            let q = p[2];
            if !(0.0..=1.0).contains(&q) {
                return Err(perr(ln, format!("`{op}`: q {q} is outside 0 to 1")));
            }
            let interp = code(p[3], 5, "interpolation")?;
            let method = code(p[4], 2, "rank method")?;
            let ascending = code(p[5], 1, "ascending flag")? == 1;
            let pct = code(p[6], 1, "pct flag")? == 1;
            if timed {
                let w = duration(&p[1..], ln)?;
                Op::Tw(Timed::Order(TimeOrder::new(w, Order::new(kind, q, interp, method, ascending, pct, 0))), a[0], a[1])
            } else {
                let n = window(&p[1..], ln)?;
                let o = Order::new(kind, q, interp, method, ascending, pct, 0); // room: `RollOrder::new`
                Op::St(Stateful::RollOrder(RollOrder::new(n, o)), a[0])
            }
        }
        "rco" | "trco" => {
            let kind = code(p[0], 6, "kind")?;
            let has_x = code(p[2], 1, "has_x flag")? == 1;
            if timed {
                Op::Co(Box::new(Co::Time(TimeCo::new(kind, duration(&p[1..], ln)?, has_x))), a[0], a[1], Some(a[2]))
            } else {
                let n = window(&p[1..], ln)?;
                if n < 2 {
                    return Err(perr(ln, format!("`{op}` needs a window of at least 2")));
                }
                Op::Co(Box::new(Co::Roll(RollCo::new(kind, n, has_x))), a[0], a[1], None)
            }
        }
        "rmdev" => Op::St(Stateful::RollMeanDev(RollMeanDev::new(window(p, ln)?)), a[0]),
        "rwsum" => {
            let w = &p[1..];
            if let Some(bad) = w.iter().find(|v| !v.is_finite()) {
                return Err(perr(ln, format!("`rwsum`: weight {bad} is not finite")));
            }
            Op::St(Stateful::RollWeighted(RollWeighted::new(w.to_vec())), a[0])
        }
        _ => return Err(no_constructor(op, "ROLLING_OPS", ln)),
    })
}

/// One of design 0040's ops (§5.2): IR 20.
///
/// - `mod <x> <y>`, `floor <x>`, `ceil <x>`: no params.
/// - `round <x>`: `decimals`, a whole number from -15 to 15.
/// - `cumprod <x>`: no params.
/// - `rmom <x>`: `n` (at least 3 for skew, 4 for kurtosis), `kind` (0 skew, 1 kurtosis).
/// - `rargext <x>`: `n`, `is_max` (0 or 1).
/// - `valuewhen <cond> <x>`: `occurrence`, a whole number from 0 to `MAX_OCCURRENCE`.
fn make_operator(op: &str, a: &[usize], p: &[f64], version: u32, ln: usize) -> Res<Op> {
    if version < OPERATORS_VERSION {
        return Err(perr(ln, format!("`{op}` needs IR {OPERATORS_VERSION} or later (this file is IR {version})")));
    }
    let (nargs, nparams) = match op {
        "mod" => (2, 0),
        "floor" | "ceil" | "cumprod" => (1, 0),
        "round" => (1, 1),
        "rmom" | "rargext" => (1, 2),
        "valuewhen" => (2, 1),
        _ => return Err(no_constructor(op, "OPERATORS_OPS", ln)),
    };
    if a.len() != nargs {
        return Err(perr(ln, format!("`{op}` takes {nargs} args, got {}", a.len())));
    }
    if p.len() != nparams {
        return Err(perr(ln, format!("`{op}` takes {nparams} params, got {}", p.len())));
    }
    let flag = |v: f64, what: &str| -> Res<bool> {
        if v == 0.0 || v == 1.0 {
            Ok(v == 1.0)
        } else {
            Err(perr(ln, format!("`{op}`: invalid {what} {v} (0 or 1)")))
        }
    };
    Ok(match op {
        "mod" => Op::Bin(BinOp::Mod, a[0], a[1]),
        "floor" => Op::Un(UnOp::Floor, a[0]),
        "ceil" => Op::Un(UnOp::Ceil, a[0]),
        "round" => {
            let d = p[0];
            if !(d.fract() == 0.0 && d.abs() <= MAX_DECIMALS) {
                return Err(perr(ln, format!("`round`: invalid decimals {d} (a whole number from -15 to 15)")));
            }
            // 10^|d| by exact multiplications (every power of ten up to 10^22 is a double)
            let scale = (0..d.abs() as u32).fold(1.0, |f, _| f * 10.0);
            Op::Un(UnOp::Round(scale, d >= 0.0), a[0])
        }
        "cumprod" => Op::St(Stateful::CumProd(CumProd::default()), a[0]),
        "rmom" => {
            let kurt = flag(p[1], "kind")?;
            let n = window(p, ln)?;
            if n < 3 + usize::from(kurt) {
                return Err(perr(ln, format!("`rmom` needs a window of at least {}", 3 + usize::from(kurt))));
            }
            Op::St(Stateful::RollMoment(RollMoment::new(n, kurt)), a[0])
        }
        "rargext" => Op::St(Stateful::RollArgExt(RollArgExt::new(window(p, ln)?, flag(p[1], "is_max")?)), a[0]),
        "valuewhen" => {
            let k = p[0];
            if !(k >= 0.0 && k.fract() == 0.0 && k <= MAX_OCCURRENCE as f64) {
                return Err(perr(ln, format!("`valuewhen`: invalid occurrence {k} (a whole number from 0 to \
                                             {MAX_OCCURRENCE})")));
            }
            Op::When(Box::new(ValueWhen::new(k as usize + 1)), a[0], a[1])
        }
        _ => return Err(no_constructor(op, "OPERATORS_OPS", ln)),
    })
}

/// The error for a name in `ROLLING_OPS` or `OPERATORS_OPS` that its constructor has no arm for: an engine bug,
/// refused loudly rather than parsed as another op (audit 0.8, finding 5).
fn no_constructor(op: &str, list: &str, ln: usize) -> ParseError {
    perr(ln, format!("`{op}` is in {list} but has no constructor (an engine bug)"))
}

/// `op` gated by node `g` (`on <g>`, design 0018, D7): a stateful node, and a
/// completed `tf ... closed` node defined before it.
fn gated(op: Op, g: usize, ops: &[Op], depth: usize, ln: usize) -> Res<Op> {
    if depth > 0 {
        return Err(perr(ln, "`on` inside a scan body: a body steps with its scan"));
    }
    match ops.get(g) {
        Some(Op::Tf(k, ..)) if k.is_closed_flag() => {}
        Some(_) => return Err(perr(ln, format!("gate %{g} is not a completed `tf ... closed` node"))),
        None => return Err(perr(ln, format!("gate %{g} is not defined before the node"))),
    }
    if !matches!(op, Op::St(..) | Op::Fixed(..) | Op::Tw(..) | Op::Scan(_) | Op::Co(..) | Op::When(..)) {
        return Err(perr(ln, "only a stateful node can have a gate (`on`)"));
    }
    let n = op.n_outputs();
    Ok(Op::Gated(Box::new(Gated { gate: g, op, held: vec![NAN; n] })))
}

/// A `timetable` section (design 0039, §3.4; `calendar::Timetable`): its header line, a `values` line, then
/// `offset` and `part` lines, as many as the header says (each bounded before anything is read).
fn parse_timetable(ln: usize, line: &str, lines: &mut Lines, id: usize) -> Res<Timetable> {
    let mut tok = line.split_whitespace().skip(1);
    let found = parse_usize(tok.next(), "timetable id", ln)?;
    if found != id {
        return Err(perr(ln, format!("expected `timetable {id}`, found `timetable {found}`: number them in order")));
    }
    let (lo, hi, bar, n_values, n_offsets, n_parts) = Timetable::header(tok).map_err(|e| perr(ln, e))?;
    let mut next_line = |what: &str| -> Res<(usize, Vec<&str>)> {
        let (l, text) = lines.next().ok_or_else(|| perr(0, "IR ended inside a timetable"))?;
        let toks: Vec<&str> = text.split_whitespace().collect();
        if toks.first() != Some(&what) {
            return Err(perr(l + 1, format!("expected a `{what}` line in timetable {id}")));
        }
        Ok((l + 1, toks))
    };
    let num = |t: &str, l: usize| t.parse::<f64>().map_err(|_| perr(l, format!("bad number {t:?}")));
    let (vl, vt) = next_line("values")?;
    if vt.len() != n_values + 1 {
        return Err(perr(vl, format!("timetable {id} has {n_values} values")));
    }
    let values = vt[1..].iter().map(|t| num(t, vl)).collect::<Res<Vec<f64>>>()?;
    let mut offsets = Vec::new();
    for _ in 0..n_offsets {
        let (l, t) = next_line("offset")?;
        let whole = |x: &str| x.parse::<i64>().ok().filter(|v| v.unsigned_abs() < 1 << 53).map(|v| v as f64)
            .ok_or_else(|| perr(l, format!("bad whole number {x:?}")));
        match t[..] {
            [_, a, b] => offsets.push((whole(a)?, whole(b)?)),
            _ => return Err(perr(l, "expected `offset <from> <µs>`")),
        }
    }
    let mut parts = Vec::new();
    for _ in 0..n_parts {
        let (l, t) = next_line("part")?;
        let whole = |x: &str| x.parse::<i64>().ok().filter(|v| (0..=1 << 53).contains(v)).map(|v| v as f64)
            .ok_or_else(|| perr(l, format!("bad whole number {x:?}")));
        match t[..] {
            [_, a, b, k] => parts.push((whole(a)?, whole(b)?, parse_usize(Some(k), "window index", l)?)),
            _ => return Err(perr(l, "expected `part <start> <end> <index>`")),
        }
    }
    Timetable::new(lo, hi, bar, values, offsets, parts).map_err(|e| perr(ln, format!("timetable {id}: {e}")))
}

/// The table after a `calendar <id> <shapes> <entries>` line (design 0018, §5.2).
fn parse_calendar(ln: usize, line: &str, lines: &mut Lines, id: usize) -> Res<Table> {
    let mut tok = line.split_whitespace().skip(1);
    let found = parse_usize(tok.next(), "calendar id", ln)?;
    if found != id {
        return Err(perr(ln, format!("expected `calendar {id}`, found `calendar {found}`: number the tables in order")));
    }
    let n_shapes = parse_usize(tok.next(), "shape count", ln)?;
    let n_entries = parse_usize(tok.next(), "entry count", ln)?;
    if tok.next().is_some() {
        return Err(perr(ln, "expected `calendar <id> <shapes> <entries>`"));
    }
    let mut b = calendar::Builder::new();
    for _ in 0..n_shapes {
        let (sl, l) = lines.next().ok_or_else(|| perr(0, "IR ended inside a calendar table"))?;
        let mut tok = l.split_whitespace();
        if tok.next() != Some("shape") {
            return Err(perr(sl + 1, "expected a `shape` line"));
        }
        b.shape(tok).map_err(|e| perr(sl + 1, e))?;
    }
    for _ in 0..n_entries {
        let (el, l) = lines.next().ok_or_else(|| perr(0, "IR ended inside a calendar table"))?;
        let mut tok = l.split_whitespace();
        match tok.next() {
            Some("run") => b.single(tok).map_err(|e| perr(el + 1, e))?,
            Some("group") => {
                let head = b.group(tok).map_err(|e| perr(el + 1, e))?;
                b.finish_group(head, lines).map_err(|(l, e)| perr(if l == 0 { el + 1 } else { l + 1 }, e))?;
            }
            _ => return Err(perr(el + 1, "expected a `run` or `group` line")),
        }
    }
    b.build().map_err(|e| perr(ln, e))
}

/// A `flatby` section (design 0037, D13): `flatby <id> <calendar id> <time of day µs> <n>`, then n
/// `from <session start µs> <before µs>` lines, on one of `tables`.
fn parse_flatby(ln: usize, line: &str, lines: &mut Lines, id: usize, tables: &[Table]) -> Res<FlatBy> {
    let mut tok = line.split_whitespace().skip(1);
    let found = parse_usize(tok.next(), "flatby id", ln)?;
    if found != id {
        return Err(perr(ln, format!("expected `flatby {id}`, found `flatby {found}`: number them in order")));
    }
    let (calendar, tod, n) = FlatBy::header(tok).map_err(|e| perr(ln, e))?;
    let table = tables.get(calendar).ok_or_else(|| perr(ln, format!("flatby {id}: calendar {calendar} is not declared")))?;
    let mut entries = Vec::with_capacity(n.min(1 << 10));
    for _ in 0..n {
        let (l, text) = lines.next().ok_or_else(|| perr(0, "IR ended inside a flat-by table"))?;
        let t: Vec<&str> = text.split_whitespace().collect();
        let whole = |x: &str| x.parse::<i64>().ok().filter(|v| v.unsigned_abs() < 1 << 53).map(|v| v as f64)
            .ok_or_else(|| perr(l + 1, format!("bad whole number {x:?}")));
        match t[..] {
            ["from", a, b] => entries.push((whole(a)?, whole(b)?)),
            _ => return Err(perr(l + 1, "expected `from <session start µs> <before µs>`")),
        }
    }
    FlatBy::new(calendar, tod, entries, table).map_err(|e| perr(ln, format!("flatby {id}: {e}")))
}

/// A `cs_*` node: three args `(x, by, among)`, where an empty slot is a
/// constant NaN, and its parameters: `pct` (0 or 1) for `cs_rank`, `n` for
/// `cs_top` / `cs_bottom`, `ddof` for `cs_zscore`, none for the others. IR 32's
/// (design 0024): `q` and the interpolation for `cs_quantile`, `ddof` for
/// `cs_std`, the two tails for `cs_winsorize` and `k` for `cs_bucket`.
fn make_cs(op: &str, args: &[usize], params: &[f64], ops: &[Op], ln: usize) -> Res<Op> {
    if args.len() != 3 {
        return Err(perr(ln, format!("`{op}` takes 3 args (x, by, among), got {}", args.len())));
    }
    let slot = |a: usize| -> Option<usize> { (!matches!(ops[a], Op::Const(c) if c.is_nan())).then_some(a) };
    let whole = |min: f64| -> Res<usize> {
        match params {
            [p] if *p >= min && p.fract() == 0.0 && *p < 1e9 => Ok(*p as usize),
            _ => Err(perr(ln, format!("`{op}` takes one whole-number parameter of at least {min}"))),
        }
    };
    let none = || -> Res<()> {
        if params.is_empty() { Ok(()) } else { Err(perr(ln, format!("`{op}` takes no parameters"))) }
    };
    let cs_op = match op {
        "cs_rank" => match params {
            [p] if *p == 0.0 || *p == 1.0 => CsOp::Rank { pct: *p == 1.0 },
            _ => return Err(perr(ln, "`cs_rank` takes one parameter, `pct` (0 or 1)")),
        },
        "cs_mean" => none().map(|()| CsOp::Mean)?,
        "cs_demean" => none().map(|()| CsOp::Demean)?,
        "cs_count" => none().map(|()| CsOp::Count)?,
        "cs_sum" => none().map(|()| CsOp::Sum)?,
        "cs_zscore" => CsOp::Zscore { ddof: whole(0.0)? },
        "cs_std" => match params {
            [ddof] if *ddof == 1.0 => CsOp::Std { ddof: 1 },
            _ => return Err(perr(ln, "`cs_std` takes one parameter, `ddof`, which is 1")),
        },
        "cs_quantile" => match params {
            [q, interp] if (0.0..=1.0).contains(q) && (0.0..=5.0).contains(interp) && interp.fract() == 0.0 => {
                CsOp::Quantile { q: q.to_bits(), interp: *interp as u8 }
            }
            _ => return Err(perr(ln, "`cs_quantile` takes two parameters: `q` from 0 to 1, and an interpolation from \
                                     0 to 5")),
        },
        "cs_winsorize" => match params {
            [lower, upper] if (0.0..0.5).contains(lower) && (0.0..0.5).contains(upper) => {
                CsOp::Winsorize { lower: lower.to_bits(), upper: upper.to_bits() }
            }
            _ => return Err(perr(ln, "`cs_winsorize` takes two parameters, its tails: each at least 0 and below 0.5")),
        },
        "cs_bucket" => match whole(2.0)? {
            k if k <= 1000 => CsOp::Bucket(k),
            k => return Err(perr(ln, format!("`cs_bucket` makes at most 1000 buckets, got {k}"))),
        },
        "cs_top" => CsOp::Top(whole(1.0)?),
        "cs_bottom" => CsOp::Bottom(whole(1.0)?),
        "cs_account" => match params {
            [n, sleeve] if *n >= 1.0 && n.fract() == 0.0 && *n < 1e9 && sleeve.is_finite() => {
                if slot(args[1]).is_some() || slot(args[2]).is_some() {
                    return Err(perr(ln, "`cs_account` takes no `by` or `among` (both slots must be a constant NaN)"));
                }
                CsOp::Account { n: *n as usize, sleeve: sleeve.to_bits() }
            }
            _ => return Err(perr(ln, "`cs_account` takes two parameters: a whole number of sleeves of at least 1, \
                                     and a finite sleeve")),
        },
        other => return Err(perr(ln, format!("unknown op `{other}`"))),
    };
    Ok(Op::Cs(Cs { op: cs_op, x: args[0], by: slot(args[1]), among: slot(args[2]), args: [args[0], args[1], args[2]],
                   more: Box::default(), absorbs: false, held: NAN }))
}

/// `cs_reg` (design 0024, §5.2): args `(y, by, among, absorb, x1 .. xp)`, an
/// empty slot a constant NaN, and params `(kind, i, p, min)`.
fn make_cs_reg(args: &[usize], params: &[f64], ops: &[Op], ln: usize) -> Res<Op> {
    let whole = |v: f64, lo: f64, hi: f64| v >= lo && v <= hi && v.fract() == 0.0;
    let [kind, i, p, min] = *params else {
        return Err(perr(ln, format!("`cs_reg` takes 4 parameters (kind, i, p, min), got {}", params.len())));
    };
    if !whole(kind, 0.0, f64::from(cs::REG_STATUS)) {
        return Err(perr(ln, format!("`cs_reg`: unknown kind {kind} (0 to {})", cs::REG_STATUS)));
    }
    if !whole(p, 1.0, cs::MAX_EXPOSURES as f64) {
        return Err(perr(ln, format!("`cs_reg` takes 1 to {} exposures, got p = {p}", cs::MAX_EXPOSURES)));
    }
    if !whole(i, 0.0, p - 1.0) {
        return Err(perr(ln, format!("`cs_reg`: exposure {i} is not one of its {p}")));
    }
    if !whole(min, p + 1.0, 1e9 - 1.0) {
        return Err(perr(ln, format!("`cs_reg`: the least number of members must be a whole number of at least p + 1 = \
                                     {}, got {min}", p + 1.0)));
    }
    if args.len() != 4 + p as usize {
        return Err(perr(ln, format!("`cs_reg` on {p} exposures takes {} args (y, by, among, absorb, x1 .. xp), got {}",
                                    4 + p as usize, args.len())));
    }
    let slot = |a: usize| -> Option<usize> { (!matches!(ops[a], Op::Const(c) if c.is_nan())).then_some(a) };
    let op = CsOp::Reg { kind: kind as u8, i: i as u8, p: p as u8, min: min as usize };
    Ok(Op::Cs(Cs { op, x: args[0], by: slot(args[1]), among: slot(args[2]), args: [args[0], args[1], args[2]],
                   more: args[3..].into(), absorbs: slot(args[3]).is_some(), held: NAN }))
}

/// An integer IR parameter: `Ok` if it fits in an `i64`, `Err(negative)` if
/// it is a whole number outside that range, `None` if it is not an integer.
fn int_param(s: &str) -> Option<Result<i64, bool>> {
    if let Ok(v) = s.parse::<i64>() {
        return Some(Ok(v));
    }
    let digits = s.strip_prefix(['-', '+']).unwrap_or(s);
    (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())).then_some(Err(s.starts_with('-')))
}

fn tick_int(op: &str, s: &str, ln: usize) -> Res<Result<i64, bool>> {
    int_param(s).ok_or_else(|| perr(ln, format!("`{op}` needs integer parameters")))
}

/// A tick size p/q: both components positive and at most 2^53 (W0210 in the compiler).
fn tick_scale(op: &str, p: &str, q: &str, ln: usize) -> Res<TickScale> {
    let (p, q) = (tick_int(op, p, ln)?, tick_int(op, q, ln)?);
    if matches!(p, Ok(..=0) | Err(true)) || matches!(q, Ok(..=0) | Err(true)) {
        return Err(perr(ln, format!("`{op}` needs positive tick components")));
    }
    p.ok().zip(q.ok()).and_then(|(p, q)| TickScale::new(p, q))
        .ok_or_else(|| perr(ln, format!("`{op}`: tick components must be at most 2^53")))
}

/// A broker line with design 0022's flag word (§5.1 there): the 15 params, the
/// tick pair (`0 0` off a grid), the flag word, then each set bit's params in
/// bit order. The word is read first and every count (params and args) follows
/// from its bits, never from the line's length. This engine runs bit 0,
/// capacity (design 0021, IR 15): 3 more params (max participation, `k`, the
/// open reference) and 3 more args (the open reference volume, `volume`, the
/// delisting flag); bit 1, splits (design 0020 phase 3, IR 18): no params
/// and 1 more arg (the bar's `_split`); bit 2, margin (design 0022, IR 16): 6 more params
/// (`initial`, `maintenance`, their short counterparts or NaN, the liquidation
/// fee, the deficit rule) and 2 more args (the initial and maintenance
/// series); and bit 3, financing (IR 16): 5 more params (borrow, carry,
/// funding, the funding interval and the bar length) and 3 more args (`t`, the
/// borrow and funding series); bit 4, cash dividends (design 0020 phase 4, IR 28): no params and 1 more arg (the
/// bar's `_cash`); bit 5, the worst fill (design 0026, IR 33): no
/// params or args; bit 6, the delay (design 0026, IR 33): 1 more param (its
/// bars) and no arg; bit 7, entry orders (design 0036, IR 19): 2
/// more params (the stop type and `expire`) and 2 more args (the stop level
/// and `cancel`); bit 8, percent costs (design 0039, IR 21): 4 more params
/// (the slippage and half-spread fractions, the off-grid constant slippage and
/// half spread) and no arg; bit 9, trade management (design 0036 phase 2,
/// IR 22): 5 more params (fill-bar brackets, the trail flag, the activation
/// level's mode, breakeven-moves-the-stop, the offset's mode) and 2 more args
/// (the activation level and the offset); and bit 10, cost series (design 0039
/// phase 2, IR 23): 10 more params (the scale, `max_age`, each field's kind and
/// timetable, which names one of `timetables`) and one arg per series field,
/// then `t` with a timetable; and bit 11, account rules (design 0037 phase 2,
/// IR 25): 18 more params (`tables` holds the calendar table they name, and
/// `extra` a `flatby` table) and one arg (the bar's time); and bit 14, sizing (design 0036 phase 3, IR 29): 2 more
/// params (whether the size is a series, whether the quantity is fixed at the decision) and 2 more args (the size,
/// the lot); and bit 15, trade state (design 0036 phase 4, IR 30): no params and 1 more arg (the `trade` node); and
/// bit 16, scaling (design 0036 phase 5, IR 31): 5 more params (`broker::Scaling`) and 4 more args (the legs' fractions
/// and levels). Any other bit is refused: one this file's IR can't have
/// says which IR it needs, a reserved one is refused as such.
fn make_flagged_broker(args: &[usize], tokens: &[&str], version: u32, ln: usize, tables: &[Table], extra: &Sections)
                       -> Res<Op> {
    let flags = broker::parse_flag_word(tokens[broker::N_PARAMS + 2], version).map_err(|e| perr(ln, e))?;
    let want = broker::flagged_params(flags);
    if tokens.len() != want {
        return Err(perr(ln, format!("`broker` with flag word {flags} has {want} params, not {}", tokens.len())));
    }
    let number = |p: &&str| p.parse::<f64>().map_err(|_| perr(ln, "bad param"));
    let params = tokens[..broker::N_PARAMS].iter().map(number).collect::<Res<Vec<f64>>>()?;
    let (p, q) = (tokens[broker::N_PARAMS], tokens[broker::N_PARAMS + 1]);
    let scale = if (p, q) == ("0", "0") { None } else { Some(tick_scale("broker", p, q, ln)?) };
    let block = tokens[broker::N_PARAMS + 3..].iter().map(number).collect::<Res<Vec<f64>>>()?;
    let mut rest = &block[..];
    let mut blocks = broker::Blocks::default();
    if flags & broker::FLAG_CAPACITY != 0 {
        let (mine, more) = rest.split_at(broker::CAPACITY_PARAMS);
        blocks.capacity = Some(broker::Capacity::new(mine[0], mine[1], mine[2]).map_err(|e| perr(ln, e))?);
        rest = more;
    }
    blocks.split = flags & broker::FLAG_SPLIT != 0; // design 0020, phase 3: no params, one arg (`_split`)
    if flags & broker::FLAG_MARGIN != 0 {
        let (mine, more) = rest.split_at(broker::MARGIN_PARAMS);
        blocks.margin = Some(broker::Margin::new(mine).map_err(|e| perr(ln, e))?);
        rest = more;
    }
    if flags & broker::FLAG_FINANCING != 0 {
        let (mine, more) = rest.split_at(broker::FINANCING_PARAMS);
        blocks.financing = Some(broker::Financing::new(mine).map_err(|e| perr(ln, e))?);
        rest = more;
    }
    blocks.dividend = flags & broker::FLAG_DIVIDEND != 0; // design 0020, phase 4: no params, one arg (`_cash`)
    blocks.worst_fill = flags & broker::FLAG_WORST_FILL != 0; // design 0026: no params, args or outputs
    if flags & broker::FLAG_DELAY != 0 {
        let (mine, more) = rest.split_at(broker::DELAY_PARAMS);
        blocks.delay = Some(broker::DelayLine::new(mine[0]).map_err(|e| perr(ln, e))?);
        rest = more;
    }
    if flags & broker::FLAG_ENTRY_ORDERS != 0 {
        let (mine, more) = rest.split_at(broker::ENTRY_ORDERS_PARAMS);
        blocks.entry_orders = Some(broker::EntryOrders::new(mine).map_err(|e| perr(ln, e))?);
        rest = more;
    }
    if flags & broker::FLAG_PERCENT_COSTS != 0 {
        let (mine, more) = rest.split_at(broker::PERCENT_COSTS_PARAMS);
        blocks.percent_costs = Some(broker::PercentCosts::new(mine).map_err(|e| perr(ln, e))?);
        rest = more;
    }
    if flags & broker::FLAG_MANAGEMENT != 0 {
        let (mine, more) = rest.split_at(broker::MANAGEMENT_PARAMS);
        blocks.management = Some(broker::Management::new(mine).map_err(|e| perr(ln, e))?);
        rest = more;
    }
    if flags & broker::FLAG_COST_SERIES != 0 {
        let (mine, more) = rest.split_at(broker::COST_SERIES_PARAMS);
        blocks.cost_series = Some(broker::CostSeries::new(mine, &extra.timetables).map_err(|e| perr(ln, e))?);
        rest = more;
    }
    if flags & broker::FLAG_ACCOUNT != 0 {
        let (mine, more) = rest.split_at(broker::ACCOUNT_PARAMS);
        blocks.account = Some(broker::AccountRules::new(mine, params[4], tables, &extra.flats).map_err(|e| perr(ln, e))?);
        rest = more;
    }
    if flags & broker::FLAG_ROLL != 0 {
        let (mine, more) = rest.split_at(broker::ROLL_PARAMS);
        blocks.roll = Some(broker::RollBlock::new(mine).map_err(|e| perr(ln, e))?);
        rest = more;
    }
    if flags & broker::FLAG_SIZING != 0 {
        let (mine, more) = rest.split_at(broker::SIZING_PARAMS);
        blocks.sizing = Some(broker::Sizing::new(mine).map_err(|e| perr(ln, e))?);
        rest = more;
    }
    if flags & broker::FLAG_SCALING != 0 {
        let (mine, _) = rest.split_at(broker::SCALING_PARAMS);
        blocks.scaling = Some(broker::Scaling::new(mine).map_err(|e| perr(ln, e))?);
    }
    blocks.rest_funding = flags & broker::FLAG_REST_FUNDING != 0; // LUC-178: no params, args or outputs
    blocks.trade = flags & broker::FLAG_TRADE != 0; // design 0036, phase 4: no params, one arg (the `trade` node)
    let b = Broker::with_blocks(args, &params, scale, blocks).map_err(|e| perr(ln, e))?;
    b.check_version(version).map_err(|e| perr(ln, e))?;
    Ok(Op::Broker(Box::new(b)))
}

fn make_fixed(op: &str, args: &[usize], params: &[&str], ln: usize) -> Res<Op> {
    let int = |s: &str| tick_int(op, s, ln);
    let tick = |p: &str, q: &str| tick_scale(op, p, q, ln);
    let kernel = match (op, args.len(), params) {
        ("iadd", 2, []) => Fixed::Add,
        ("isub", 2, []) => Fixed::Sub,
        ("imul", 1, [factor]) => Fixed::multiplier(int(factor)?),
        ("icumsum", 1, []) => Fixed::CumSum(0),
        ("irsum", 1, [n]) => {
            let n = n.parse().map_err(|_| perr(ln, format!("invalid window {n}")))?;
            Fixed::RollSum(IntRollSum::new(window(&[n], ln)?))
        }
        ("t2p", 1, [p, q]) => Fixed::TickToPrice(tick(p, q)?),
        ("p2t", 1, [p, q, "0"]) => Fixed::PriceToTick(tick(p, q)?),
        ("p2t", 1, [p, q, "0", sp, sq]) => Fixed::Retick(Retick::new(tick(sp, sq)?, tick(p, q)?)),
        _ => return Err(perr(ln, format!("invalid arguments or parameters for `{op}`"))),
    };
    Ok(Op::Fixed(Box::new(kernel), args[0], args.get(1).copied()))
}

/// Every node with k outputs must be followed by exactly k-1 slots that
/// point back at it (the engine writes all k as one block).
fn check_slots(ops: &[Op]) -> Res<()> {
    for (i, op) in ops.iter().enumerate() {
        if let Op::Slot(src) = op {
            let ok = matches!(ops.get(*src), Some(m) if i > *src && i - *src < m.n_outputs());
            if !ok {
                return Err(perr(0, format!("slot %{i} does not follow its multi-output node %{src}")));
            }
        }
        for j in 1..op.n_outputs() {
            match ops.get(i + j) {
                Some(Op::Slot(src)) if *src == i => {}
                _ => return Err(perr(0, format!("node %{i} has {} outputs, so it must be followed by {} slot nodes",
                                                op.n_outputs(), op.n_outputs() - 1))),
            }
        }
    }
    Ok(())
}

/// The feedback region of a program with a `trade` node (design 0036, D11), after checking the node against its broker:
/// one `trade`, named by exactly one broker with trade state as its last arg, with the args that broker's fills read, so
/// that the two halves of the step can't see different bars. `trade`'s broker index is filled in here. No
/// cross-sectional node may be in the region: each lane's runs row by row on its own. None without a `trade` node.
fn trade_region(ops: &mut [Op], outputs: &[usize]) -> Res<Option<Region>> {
    let trades: Vec<usize> = (0..ops.len()).filter(|&i| matches!(ops[i], Op::Trade(_))).collect();
    let brokers: Vec<usize> =
        (0..ops.len()).filter(|&i| matches!(&ops[i], Op::Broker(b) if b.trade_state())).collect();
    let (trade, broker) = match (&trades[..], &brokers[..]) {
        ([], []) => return Ok(None),
        ([t], [b]) => (*t, *b),
        _ => return Err(perr(0, format!("{} `trade` nodes and {} brokers with trade state: a program has one of each, or \
                                         neither", trades.len(), brokers.len()))),
    };
    let (named, fills) = match &ops[broker] {
        Op::Broker(b) => (b.trade_arg(), b.fill_args()),
        _ => (None, Vec::new()),
    };
    if named != Some(trade) {
        return Err(perr(0, format!("the broker %{broker} doesn't name the `trade` node %{trade} as its last arg")));
    }
    if let Op::Trade(t) = &mut ops[trade] {
        if t.args != fills {
            return Err(perr(0, format!("the `trade` node %{trade} must have the args its broker %{broker} reads during a \
                                        bar's fills, {fills:?}, not {:?}", t.args)));
        }
        t.broker = broker;
    }
    let mut reads = vec![false; ops.len()];
    let mut needed = vec![false; ops.len()];
    for i in 0..ops.len() {
        reads[i] = i == trade || args_of(&ops[i]).iter().any(|&a| reads[a]);
    }
    needed[broker] = true;
    for i in (0..=broker).rev() {
        if needed[i] {
            for a in args_of(&ops[i]) {
                needed[a] = true;
            }
        }
    }
    let nodes: Vec<usize> =
        (0..ops.len()).filter(|&i| reads[i] && needed[i] && !matches!(ops[i], Op::Slot(_))).collect();
    let mut inside = vec![false; ops.len()];
    for &i in &nodes {
        if matches!(ops[i], Op::Cs(_) | Op::Portfolio(_)) {
            return Err(perr(0, format!("%{i} compares instruments between the `trade` node and its broker: a program's \
                                        orders can't wait for every instrument's trade (W0231)")));
        }
        for j in 0..ops[i].n_outputs() {
            inside[i + j] = true;
        }
    }
    let mut order: Vec<usize> = (0..ops.len()).filter(|&i| !reads[i]).collect();
    order.push(trade);
    order.extend((0..ops.len()).filter(|&i| reads[i] && !inside[i]));
    let mut outside: Vec<usize> = nodes.iter().flat_map(|&i| args_of(&ops[i])).filter(|&a| !inside[a]).collect();
    outside.sort_unstable();
    outside.dedup();
    let mut exports: Vec<usize> = (0..ops.len()).filter(|&i| !inside[i]).flat_map(|i| args_of(&ops[i]))
        .chain(outputs.iter().copied()).filter(|&a| inside[a]).collect();
    exports.sort_unstable();
    exports.dedup();
    Ok(Some(Region { order, trade, nodes, reads: outside, exports }))
}

fn make(op: &str, a: &[usize], p: &[f64], ln: usize) -> Res<Op> {
    let need = |k: usize| -> Res<()> {
        if a.len() != k {
            Err(perr(ln, format!("`{op}` takes {k} args, got {}", a.len())))
        } else {
            Ok(())
        }
    };
    let un = |u: UnOp| -> Res<Op> {
        need(1)?;
        Ok(Op::Un(u, a[0]))
    };
    let bin = |b: BinOp| -> Res<Op> {
        need(2)?;
        Ok(Op::Bin(b, a[0], a[1]))
    };
    let tw = |k: Timed| -> Res<Op> {
        need(2)?;
        Ok(Op::Tw(k, a[0], a[1]))
    };
    let st = |s: Stateful| -> Res<Op> {
        need(1)?;
        Ok(Op::St(s, a[0]))
    };
    Ok(match op {
        "input" => Op::Input(window(&[p.first().copied().unwrap_or(-1.0) + 1.0], ln)? - 1),
        "const" => Op::Const(*p.first().ok_or_else(|| perr(ln, "const needs a value"))?),
        "neg" => un(UnOp::Neg)?,
        "abs" => un(UnOp::Abs)?,
        "sign" => un(UnOp::Sign)?,
        "log" => un(UnOp::Log)?,
        "exp" => un(UnOp::Exp)?,
        "sqrt" => un(UnOp::Sqrt)?,
        "not" => un(UnOp::Not)?,
        "isnan" => un(UnOp::IsNan)?,
        "pow" => un(UnOp::Pow(*p.first().ok_or_else(|| perr(ln, "pow needs an exponent"))?))?,
        "add" => bin(BinOp::Add)?,
        "sub" => bin(BinOp::Sub)?,
        "mul" => bin(BinOp::Mul)?,
        "div" => bin(BinOp::Div)?,
        "min2" => bin(BinOp::Min2)?,
        "max2" => bin(BinOp::Max2)?,
        "gt" => bin(BinOp::Gt)?,
        "ge" => bin(BinOp::Ge)?,
        "lt" => bin(BinOp::Lt)?,
        "le" => bin(BinOp::Le)?,
        "eq" => bin(BinOp::Eq)?,
        "ne" => bin(BinOp::Ne)?,
        "and" => bin(BinOp::And)?,
        "or" => bin(BinOp::Or)?,
        "where" => {
            need(3)?;
            Op::Where(a[0], a[1], a[2])
        }
        "lag" => st(Stateful::Lag(Lag::new(window(p, ln)?)))?,
        "rsum" => st(Stateful::RollSum(RollSum::new(window(p, ln)?, false)))?,
        "rmean" => st(Stateful::RollSum(RollSum::new(window(p, ln)?, true)))?,
        "rvar" | "rstd" => {
            let n = window(p, ln)?;
            if n < 2 {
                return Err(perr(ln, format!("`{op}` needs a window of at least 2")));
            }
            st(Stateful::RollVar(RollVar::new(n, op == "rstd")))?
        }
        "rmin" => st(Stateful::RollExt(RollExt::new(window(p, ln)?, false)))?,
        "rmax" => st(Stateful::RollExt(RollExt::new(window(p, ln)?, true)))?,
        "ema" => st(Stateful::Ema(Ema::new(window(p, ln)? as f64)))?,
        "cumsum" => st(Stateful::CumSum(CumSum::default()))?,
        "cummax" => st(Stateful::CumExt(CumExt::new(true)))?,
        "cummin" => st(Stateful::CumExt(CumExt::new(false)))?,
        "expmean" => st(Stateful::ExpStats(ExpStats::new(false)))?,
        "expstd" => st(Stateful::ExpStats(ExpStats::new(true)))?,
        "ffill" => st(Stateful::FFill(FFill::new()))?,
        "barssince" => st(Stateful::BarsSince(BarsSince::new()))?,
        "rcount" => st(Stateful::RollCount(RollCount::new(window(p, ln)?)))?,
        "trsum" => tw(Timed::Sum(TimeSum::new(duration(p, ln)?, false)))?,
        "trmean" => tw(Timed::Sum(TimeSum::new(duration(p, ln)?, true)))?,
        "trvar" => tw(Timed::Var(TimeVar::new(duration(p, ln)?, false)))?,
        "trstd" => tw(Timed::Var(TimeVar::new(duration(p, ln)?, true)))?,
        "trmin" => tw(Timed::Ext(TimeExt::new(duration(p, ln)?, false)))?,
        "trmax" => tw(Timed::Ext(TimeExt::new(duration(p, ln)?, true)))?,
        "tema" => tw(Timed::Ema(TimeEma::new(duration(p, ln)?)))?,
        "broker" => Op::Broker(Box::new(Broker::new(a, p).map_err(|e| perr(ln, e))?)),
        other => return Err(perr(ln, format!("unknown op `{other}`"))),
    })
}

/// Whether a line carries nothing: blank, or a comment (`#` first).
fn is_filler(line: &str) -> bool {
    let t = line.trim_start();
    t.is_empty() || t.starts_with('#')
}

/// Parse the IR text written by `weir.compiler.IR.to_text` (IR 1–6) or by
/// `Signal.save` (IR 7). Blank lines and comment lines (starting with `#`)
/// are ignored everywhere.
pub(crate) fn parse(text: &str) -> Result<Ir, ParseOutcome> {
    let lines: Vec<(usize, &str)> = text.lines().enumerate().filter(|(_, l)| !is_filler(l)).collect();
    let (hl, header) = *lines.first().ok_or(ParseOutcome::Parse(perr(0, "empty IR")))?;
    let version = header.trim().strip_prefix("weir-ir ").and_then(|v| v.trim().parse::<u32>().ok())
        .ok_or_else(|| ParseOutcome::Parse(perr(hl + 1, format!("expected a `weir-ir <version>` header, found {header:?}"))))?;
    if !(MIN_VERSION..=MAX_VERSION).contains(&version) || RESERVED_VERSIONS.contains(&version) {
        return Err(ParseOutcome::Version(version, writer_of(&lines[1..])));
    }
    let fingerprint = fingerprint(&lines[1..]);
    let mut rest = lines[1..].iter().copied().peekable();
    let mut decls = if version >= DECLS_VERSION { Some(parse_decls(&mut rest, version)?) } else { None };
    let mut ir = parse_body(&mut rest, version).map_err(ParseOutcome::Parse)?;
    if let Some(d) = &mut decls {
        check_decls(d, &ir, &lines).map_err(ParseOutcome::Parse)?;
        event_times(d, &mut ir, &lines).map_err(ParseOutcome::Parse)?;
        apply_derived(d, &mut ir).map_err(ParseOutcome::Parse)?;
    }
    ir.decls = decls;
    ir.fingerprint = fingerprint;
    Ok(ir)
}

/// The text of a `writer` line among the lines before `inputs`, for the
/// message about a version this engine does not read.
fn writer_of(lines: &[(usize, &str)]) -> Option<String> {
    for (_, l) in lines {
        let mut tok = l.split_whitespace();
        match tok.next() {
            Some("writer") => return Some(tok.collect::<Vec<_>>().join(" ")).filter(|w| !w.is_empty()),
            Some("inputs" | "nodes") => return None,
            _ => {}
        }
    }
    None
}

/// FNV-1a 64 over every line but `writer` and `signal` (the caller drops the
/// header, blank lines and comments), with whitespace normalised: tokens
/// joined by one space, lines ended by `\n`. Before the `inputs` line only
/// `input` and `output` lines count: IR 24's `label`, `zone`, `sessions` and
/// `derived` lines (LUC-119) are how this engine computes what the `input`
/// lines name, so a saved file has the fingerprint of the program Python runs.
fn fingerprint(lines: &[(usize, &str)]) -> u64 {
    let mut decls = true;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for (_, l) in lines {
        let mut tok = l.split_whitespace().peekable();
        decls = decls && !matches!(tok.peek(), Some(&"inputs"));
        if matches!(tok.peek(), Some(&("writer" | "signal"))) || (decls && !matches!(tok.peek(), Some(&("input" | "output")))) {
            continue;
        }
        let mut first = true;
        for t in tok {
            if !first {
                eat(b" ");
            }
            eat(t.as_bytes());
            first = false;
        }
        eat(b"\n");
    }
    h
}

/// Why `parse` failed.
pub(crate) enum ParseOutcome {
    /// A version outside `MIN_VERSION..=MAX_VERSION`, and the file's `writer`, if it names one.
    Version(u32, Option<String>),
    Parse(ParseError),
    /// A `derived` line (a calendar field, design 0003 D3): its line and field.
    NeedsPython(usize, String),
}

impl From<ParseError> for ParseOutcome {
    fn from(e: ParseError) -> Self {
        ParseOutcome::Parse(e)
    }
}

/// A name or unit token: printable, with no control characters.
fn token<'a>(tok: Option<&'a str>, what: &str, ln: usize) -> Res<&'a str> {
    let t = tok.ok_or_else(|| perr(ln, format!("missing {what}")))?;
    if t.chars().any(char::is_control) {
        return Err(perr(ln, format!("bad {what} {t:?}")));
    }
    Ok(t)
}

/// A tick size `p/q` in an `input` declaration.
fn decl_tick(s: &str, ln: usize) -> Res<(u64, u64)> {
    let (p, q) = s.split_once('/').unwrap_or((s, "1"));
    tick_scale("input", p, q, ln)?;
    // tick_scale accepted both as positive integers of at most 2^53
    match (p.parse::<u64>(), q.parse::<u64>()) {
        (Ok(p), Ok(q)) => Ok((p, q)),
        _ => Err(perr(ln, format!("bad tick {s:?}"))),
    }
}

/// IR 7's declaration lines, up to (not including) the `inputs` line.
fn parse_decls<'a, I: Iterator<Item = (usize, &'a str)> + 'a>(lines: &mut std::iter::Peekable<I>, version: u32)
                                                               -> Result<Decls, ParseOutcome> {
    let mut d = Decls::default();
    let (mut zones, mut sessions): (Vec<calendar::Zone>, Vec<(String, Table)>) = (Vec::new(), Vec::new());
    while let Some(&(ln, line)) = lines.peek() {
        let ln = ln + 1;
        let mut tok = line.split_whitespace();
        let head = tok.next().unwrap_or("");
        let index = |tok: Option<&str>, expected: usize, what: &str| -> Res<()> {
            let i = parse_usize(tok, &format!("{what} index"), ln)?;
            if i != expected {
                return Err(perr(ln, format!("expected `{what} {expected}`, found `{what} {i}`: declare them in order")));
            }
            Ok(())
        };
        match head {
            "inputs" => break,
            "writer" => {
                let w = tok.collect::<Vec<_>>().join(" ");
                if w.is_empty() || d.writer.is_some() {
                    return Err(perr(ln, "expected one `writer <name> <version>` line").into());
                }
                d.writer = Some(w);
            }
            "signal" => {
                let name = token(tok.next(), "signal name", ln)?;
                if tok.next().is_some() || d.signal.is_some() {
                    return Err(perr(ln, "expected one `signal <name>` line").into());
                }
                d.signal = Some(name.to_string());
            }
            "input" => {
                index(tok.next(), d.inputs.len(), "input")?;
                let name = token(tok.next(), "input name", ln)?;
                let unit = token(tok.next(), "input unit", ln)?;
                let (mut time, mut tick) = (false, None);
                for flag in tok {
                    match flag {
                        "time" if !time => time = true,
                        _ if flag.starts_with("tick=") && tick.is_none() => tick = Some(decl_tick(&flag[5..], ln)?),
                        _ => return Err(perr(ln, format!("unknown input flag `{flag}` (expected `time` or `tick=p/q`)")).into()),
                    }
                }
                if time && tick.is_some() {
                    return Err(perr(ln, "a timestamp input can't have a tick").into());
                }
                if d.inputs.iter().any(|i| i.name == name) {
                    return Err(perr(ln, format!("input `{name}` is declared twice")).into());
                }
                d.inputs.push(InputDecl { name: name.to_string(), unit: unit.to_string(), time, tick });
            }
            "output" => {
                index(tok.next(), d.outputs.len(), "output")?;
                let name = token(tok.next(), "output name", ln)?;
                let unit = token(tok.next(), "output unit", ln)?;
                if tok.next().is_some() {
                    return Err(perr(ln, "expected `output <j> <name> <unit>`").into());
                }
                if d.outputs.iter().any(|o| o.name == name) {
                    return Err(perr(ln, format!("output `{name}` is declared twice")).into());
                }
                d.outputs.push(OutputDecl { name: name.to_string(), unit: unit.to_string() });
            }
            "derived" if version < CALENDAR_VERSION => {
                // before IR 24, `derived <field> <tz> <input>`: a calendar field only Python computed (0003 D3)
                let field = token(tok.next(), "calendar field", ln)?;
                token(tok.next(), "time zone", ln)?;
                parse_usize(tok.next(), "input index", ln)?;
                return Err(ParseOutcome::NeedsPython(ln, field.to_string()));
            }
            "label" | "zone" | "sessions" | "derived" if version < CALENDAR_VERSION => {
                return Err(perr(ln, format!("`{head}` needs IR {CALENDAR_VERSION} or later (this file is IR \
                                             {version})")).into());
            }
            "label" => {
                // `label <j> <name>`: output j's name, when its `output` line names it `out<j>` (IR 24)
                let j = parse_usize(tok.next(), "output index", ln)?;
                let name = token(tok.next(), "output name", ln)?;
                if tok.next().is_some() || d.labels.iter().any(|(_, k, n)| *k == j || n == name) {
                    return Err(perr(ln, "expected `label <j> <name>`, once per output and name").into());
                }
                d.labels.push((ln, j, name.to_string()));
            }
            "zone" => {
                // `zone <id> <name> <lo> <hi> <n>`, then n `offset <from> <us>` lines (IR 24)
                let id = parse_usize(tok.next(), "zone id", ln)?;
                if id != zones.len() {
                    return Err(perr(ln, format!("expected `zone {}`, found `zone {id}`: number them in order",
                                                zones.len())).into());
                }
                let (name, lo, hi, n) = calendar::Zone::header(tok).map_err(|e| perr(ln, format!("zone {id}: {e}")))?;
                if zones.iter().any(|z| z.name == name) {
                    return Err(perr(ln, format!("zone {id} repeats zone `{name}`: one section per zone")).into());
                }
                lines.next();
                let mut offsets = Vec::with_capacity(n);
                for _ in 0..n {
                    let (ol, l) = lines.next().ok_or_else(|| perr(0, "IR ended inside a zone"))?;
                    let mut t = l.split_whitespace();
                    let (head, from, off) = (t.next(), t.next(), t.next());
                    let num = |v: Option<&str>| v.and_then(|v| v.parse::<i64>().ok())
                        .filter(|v| v.unsigned_abs() < 1 << 53).map(|v| v as f64);
                    match (head, num(from), num(off), t.next()) {
                        (Some("offset"), Some(a), Some(o), None) => offsets.push((a, o)),
                        _ => return Err(perr(ol + 1, "expected `offset <from µs> <offset µs>`").into()),
                    }
                }
                zones.push(calendar::Zone::new(name, lo, hi, offsets).map_err(|e| perr(ln, format!("zone {id}: {e}")))?);
                continue;
            }
            "sessions" => {
                // `sessions <id> <key>`, then that calendar's `"1D"` table as a `calendar <id> ...` section (IR 24)
                let id = parse_usize(tok.next(), "sessions id", ln)?;
                let key = token(tok.next(), "calendar key", ln)?;
                if id != sessions.len() || tok.next().is_some() {
                    return Err(perr(ln, format!("expected `sessions {} <key>`: number them in order",
                                                sessions.len())).into());
                }
                if sessions.iter().any(|(k, _)| k == key) {
                    return Err(perr(ln, format!("sessions {id} repeats calendar `{key}`: one section per calendar"))
                        .into());
                }
                lines.next();
                let (cl, l) = lines.next().ok_or_else(|| perr(0, "IR ended after a `sessions` line"))?;
                if l.split_whitespace().next() != Some("calendar") {
                    return Err(perr(cl + 1, "expected the session calendar's `calendar` section").into());
                }
                let table = parse_calendar(cl + 1, l, lines, id)?;
                sessions.push((key.to_string(), table));
                continue;
            }
            "derived" => {
                // `derived <input> <field> <src> zone|sessions <id>`: input column <input> is the calendar field
                // of timestamp input <src> (IR 24)
                let input = parse_usize(tok.next(), "input index", ln)?;
                let name = token(tok.next(), "calendar field", ln)?;
                let field = calendar::Field::parse(name)
                    .ok_or_else(|| perr(ln, format!("unknown calendar field `{name}`")))?;
                let src = parse_usize(tok.next(), "timestamp input", ln)?;
                let kind = tok.next();
                let id = parse_usize(tok.next(), "table id", ln)?;
                let (source, key) = match kind {
                    Some("zone") if !field.sessions() => {
                        let z = zones.get(id).ok_or_else(|| perr(ln, format!("zone {id} is not declared")))?;
                        (calendar::Source::Zone(z.clone()), z.name.clone())
                    }
                    Some("sessions") if field.sessions() => {
                        let (k, t) = sessions.get(id).ok_or_else(|| perr(ln, format!("sessions {id} is not declared")))?;
                        (calendar::Source::Sessions(t.clone()), k.clone())
                    }
                    _ => return Err(perr(ln, format!("`{name}` reads {}", if field.sessions() {
                        "a session calendar: `sessions <id>`" } else { "a zone: `zone <id>`" })).into()),
                };
                if tok.next().is_some() {
                    return Err(perr(ln, "expected `derived <input> <field> <src> zone|sessions <id>`").into());
                }
                d.derived.push(Derived { line: ln, input, cal: CalField { field, src, source }, key });
            }
            other => return Err(perr(ln, format!("unexpected `{other}` before `inputs` \
                                                  (expected `writer`, `signal`, `input` or `output`)")).into()),
        }
        lines.next();
    }
    Ok(d)
}

/// IR 24's calendar fields (LUC-119): each `derived` line names one of the last declared inputs, in order, as
/// the field of a declared timestamp input; the input's name is the field's identity as Python writes it
/// (`weekday(t,_America/New_York)`), so the fingerprint, which covers the `input` lines, covers which field each
/// column is. The columns leave the program's inputs: each main-program `input` node reading one becomes a `Cal`
/// node, the event reads after them move down, and the rows' timestamps are checked against each table's range.
fn apply_derived(d: &mut Decls, ir: &mut Ir) -> Res<()> {
    apply_labels(d)?;
    if d.derived.is_empty() {
        return Ok(());
    }
    let n_derived = d.derived.len();
    let n_user = d.inputs.len().checked_sub(n_derived)
        .ok_or_else(|| perr(d.derived[0].line, "more `derived` lines than inputs"))?;
    for (k, dv) in d.derived.iter().enumerate() {
        let ln = dv.line;
        if dv.input != n_user + k {
            return Err(perr(ln, format!("`derived` names input {}, expected {}: the calendar fields are the last \
                                         inputs, in order", dv.input, n_user + k)));
        }
        let src = d.inputs.get(dv.cal.src).filter(|i| dv.cal.src < n_user && i.time)
            .ok_or_else(|| perr(ln, format!("`derived` reads input {}, which isn't a declared `time` input before \
                                             the calendar fields", dv.cal.src)))?;
        let want = format!("{}({},_{})", dv.cal.field.name(), src.name, dv.key);
        let decl = &d.inputs[dv.input];
        if decl.name != want || decl.unit != "Ratio" || decl.time || decl.tick.is_some() {
            return Err(perr(ln, format!("input {} is `{} {}`, but its `derived` line makes it `{want} Ratio`",
                                        dv.input, decl.name, decl.unit)));
        }
    }
    for op in ir.ops.iter_mut() {
        if let Op::Input(c) = *op {
            if (n_user..n_user + n_derived).contains(&c) {
                *op = Op::Cal(Box::new(d.derived[c - n_user].cal.clone()));
            } else if c >= n_user + n_derived {
                *op = Op::Input(c - n_derived); // an event read (design 0023): read j is column n_inputs + j
            }
        }
    }
    ir.n_inputs = n_user;
    d.inputs.truncate(n_user);
    ir.tf = tf_checks(&ir.ops);
    Ok(())
}

/// IR 24's `label <j> <name>` lines (each output once, each name once, checked by the parser): output j, declared
/// `out<j>`, takes the name. A label for an output that doesn't exist or isn't named `out<j>`, or a name that
/// another output already has, is refused at its own line.
fn apply_labels(d: &mut Decls) -> Res<()> {
    for (ln, j, name) in std::mem::take(&mut d.labels) {
        if j >= d.outputs.len() || d.outputs[j].name != format!("out{j}") {
            return Err(perr(ln, format!("`label {j}` names an output that isn't declared as `out{j}`")));
        }
        if d.outputs.iter().any(|o| o.name == name) {
            return Err(perr(ln, format!("`label {j} {name}`: another output is named `{name}`")));
        }
        d.outputs[j].name = name;
    }
    Ok(())
}

/// IR 7 declares every input and every output.
fn check_decls(d: &Decls, ir: &Ir, lines: &[(usize, &str)]) -> Res<()> {
    for c in &ir.tf {
        if let Some(i) = d.inputs.get(c.input) {
            if !i.time {
                return Err(perr(0, format!("a timeframe reads input `{}`, which isn't declared `time`", i.name)));
            }
        }
    }
    let line_of = |head: &str| {
        lines.iter().find(|(_, l)| l.split_whitespace().next() == Some(head)).map_or(0, |(ln, _)| ln + 1)
    };
    if d.inputs.len() != ir.n_inputs {
        return Err(perr(line_of("inputs"), format!("the program has {} inputs but declares {} `input` lines",
                                                   ir.n_inputs, d.inputs.len())));
    }
    if d.outputs.len() != ir.outputs.len() {
        let line = lines.last().map_or(0, |(ln, _)| ln + 1);
        return Err(perr(line, format!("the program has {} outputs but declares {} `output` lines",
                                      ir.outputs.len(), d.outputs.len())));
    }
    Ok(())
}

/// Each event input's timestamp input (design 0023, §3.1): the one its line names, which must be declared
/// `time`, else the program's only `time` input.
fn event_times(d: &Decls, ir: &mut Ir, lines: &[(usize, &str)]) -> Res<()> {
    let line_of = |k: usize| {
        lines.iter().find(|(_, l)| {
            let mut t = l.split_whitespace();
            t.next() == Some("event") && t.next() == Some(&k.to_string()[..])
        }).map_or(0, |(ln, _)| ln + 1)
    };
    let times: Vec<usize> = d.inputs.iter().enumerate().filter(|(_, i)| i.time).map(|(i, _)| i).collect();
    for (k, ev) in ir.events.iter_mut().enumerate() {
        if ev.t_named {
            if !times.contains(&ev.t_input) {
                return Err(perr(line_of(k), format!("event input `{}` joins to input {}, which isn't declared `time`",
                                                    ev.name, ev.t_input)));
            }
        } else if let [t] = times[..] {
            ev.t_input = t;
        } else {
            return Err(perr(line_of(k), format!("event input `{}` needs `t <input>`: the program has {} `time` \
                                                 inputs", ev.name, times.len())));
        }
    }
    Ok(())
}

fn parse_body(lines: &mut Lines, version: u32) -> Res<Ir> {
    let (il, inputs_line) = lines.next().ok_or(perr(0, "IR has no `inputs` line"))?;
    let mut tok = inputs_line.split_whitespace();
    match tok.next() {
        Some("inputs") => {}
        Some(head @ ("writer" | "signal" | "input" | "output" | "derived")) => {
            return Err(perr(il + 1, format!("`{head}` declarations need IR {DECLS_VERSION} or later \
                                             (this file is IR {version})")))
        }
        _ => return Err(perr(il + 1, "IR has no `inputs` line")),
    }
    let n_inputs = parse_usize(tok.next(), "input count", il + 1)?;
    // IR 1-6 name no inputs, so their count alone sizes the program's input list: a bound keeps a tiny file
    // from asking for gigabytes (IR 7 lists each input on its own line as well)
    if n_inputs > MAX_INPUTS {
        return Err(perr(il + 1, format!("{n_inputs} inputs is more than the {MAX_INPUTS} a program may have")));
    }
    let mut next = lines.next();
    // IR 6: `lanes 1` marks a panel program. Name the first `cs_*` op it uses, else `lanes` itself.
    let mut lanes_line = None;
    if version >= 6 {
        if let Some((ll, l)) = next {
            let mut tok = l.split_whitespace();
            if tok.next() == Some("lanes") {
                if tok.next() != Some("1") || tok.next().is_some() {
                    return Err(perr(ll + 1, "expected `lanes 1`"));
                }
                lanes_line = Some(ll + 1);
                next = lines.next();
            }
        }
    }
    // IR 12: the calendar tables of the program's timeframes (design 0018, §5.2)
    let mut tables: Vec<Table> = Vec::new();
    while let Some((cl, l)) = next {
        if l.split_whitespace().next() != Some("calendar") {
            break;
        }
        if version < TIMEFRAMES_VERSION {
            return Err(perr(cl + 1, format!("`calendar` needs IR {TIMEFRAMES_VERSION} or later (this file is IR {version})")));
        }
        tables.push(parse_calendar(cl + 1, l, lines, tables.len())?);
        next = lines.next();
    }
    // IR 23: the cost timetables (design 0039, §3.4)
    let mut timetables: Vec<Timetable> = Vec::new();
    while let Some((tl, l)) = next {
        if l.split_whitespace().next() != Some("timetable") {
            break;
        }
        if version < broker::COST_SERIES_VERSION {
            return Err(perr(tl + 1, format!("`timetable` needs IR {} or later (this file is IR {version})",
                                            broker::COST_SERIES_VERSION)));
        }
        timetables.push(parse_timetable(tl + 1, l, lines, timetables.len())?);
        next = lines.next();
    }
    // IR 25: the flat-by tables of account rules (design 0037, D13)
    let mut flats: Vec<FlatBy> = Vec::new();
    while let Some((fl, l)) = next {
        if l.split_whitespace().next() != Some("flatby") {
            break;
        }
        if version < broker::ACCOUNT_RULES_VERSION {
            return Err(perr(fl + 1, format!("`flatby` needs IR {} or later (this file is IR {version})",
                                            broker::ACCOUNT_RULES_VERSION)));
        }
        flats.push(parse_flatby(fl + 1, l, lines, flats.len(), &tables)?);
        next = lines.next();
    }
    // IR 26: the futures chain (design 0038, phase 3)
    let mut chain = None;
    if let Some((cl, l)) = next {
        if l.split_whitespace().next() == Some("chain") {
            if version < CHAIN_VERSION {
                return Err(perr(cl + 1, format!("`chain` needs IR {CHAIN_VERSION} or later (this file is IR {version})")));
            }
            let (mut spec, n) = crate::chain::ChainSpec::header(l.split_whitespace().skip(1), &tables)
                .map_err(|e| perr(cl + 1, format!("`chain`: {e}")))?;
            let mut body = Vec::with_capacity(n.min(1 << 12));
            for _ in 0..n {
                let (ln, text) = lines.next().ok_or_else(|| perr(0, "IR ended inside a chain's contract table"))?;
                body.push((ln + 1, text));
            }
            spec.contracts(body.into_iter()).map_err(|(ln, e)| perr(ln, format!("`contract`: {e}")))?;
            chain = Some(spec);
            next = lines.next();
        }
    }
    // IR 17: the event inputs, each with its event program (design 0023, §5.2)
    let mut events: Vec<EventDecl> = Vec::new();
    while let Some((el, l)) = next {
        if l.split_whitespace().next() != Some("event") {
            break;
        }
        events.push(parse_event(el + 1, l, lines, events.len(), version, &tables)?);
        next = lines.next();
    }
    match next {
        Some((_, l)) if l.split_whitespace().next() == Some("nodes") => {}
        Some((nl, _)) => return Err(perr(nl + 1, "IR has no `nodes` line")),
        None => return Err(perr(0, "IR has no `nodes` line")),
    }
    if version < DECLS_VERSION && !events.is_empty() {
        return Err(perr(0, "event inputs need declarations"));
    }
    let evlens: Vec<usize> = events.iter().map(|e| e.ops.len()).collect();
    let mut reads = Vec::new();
    let mut scope = Scope { reads: Some(&mut reads), evlens: &evlens, event: false, limit: None };
    let extra = Sections { timetables, flats };
    let (mut ops, outputs) = parse_ops(lines, n_inputs, "output", 0, version, &tables, &extra, &mut scope)?;
    check_adjust(&events, &reads, version)?;
    event_needs(&mut events, &reads);
    if let Some((ln, l)) = lines.next() {
        return Err(perr(ln + 1, format!("unexpected line after the output line: {:?}", l.trim())));
    }
    if lanes_line.is_none() && ops.iter().any(|op| matches!(op, Op::Cs(_))) {
        return Err(perr(0, "a program with `cs_*` ops needs a `lanes 1` line after `inputs` (IR 6 or later)"));
    }
    if version < ACCOUNT_VERSION && ops.iter().any(|op| matches!(op, Op::Cs(c) if matches!(c.op, CsOp::Account { .. }))) {
        return Err(perr(0, format!("`cs_account` needs IR {ACCOUNT_VERSION} or later (this file is IR {version})")));
    }
    for op in &ops {
        if let Op::Broker(b) = op {
            b.check_version(version).map_err(|e| perr(0, e))?;
            if let Some(t) = b.timetable_clock() {
                // design 0039, §3.4: a timetable is looked up at a timestamp input, whose range is checked first
                if !matches!(ops.get(t), Some(Op::Input(_))) {
                    return Err(perr(0, "`broker`: a cost timetable's clock must be a timestamp input"));
                }
            }
            if let Some(t) = b.account_clock() {
                // design 0037: the day is the session of a calendar table holding the bar's time, checked first
                if !matches!(ops.get(t), Some(Op::Input(_))) {
                    return Err(perr(0, "`broker`: the account rules' clock must be a timestamp input"));
                }
            }
        }
    }
    if ops.iter().any(|op| matches!(op, Op::Portfolio(_))) {
        if version < PORTFOLIO_VERSION {
            return Err(perr(0, format!("`portfolio` needs IR {PORTFOLIO_VERSION} or later (this file is IR {version})")));
        }
        if lanes_line.is_none() {
            return Err(perr(0, "a program with `portfolio` needs a `lanes 1` line after `inputs`"));
        }
        if version < broker::SPLIT_VERSION && ops.iter().any(|op| matches!(op, Op::Portfolio(p) if p.splits())) {
            return Err(perr(0, format!("a `portfolio` with splits (design 0020) needs IR {} or later (this file is IR \
                                        {version})", broker::SPLIT_VERSION)));
        }
        if version < TICKED_PORTFOLIO_VERSION && ops.iter().any(|op| matches!(op, Op::Portfolio(p) if p.ticked())) {
            return Err(perr(0, format!("a `portfolio` on a tick grid needs IR {TICKED_PORTFOLIO_VERSION} or later \
                                        (this file is IR {version})")));
        }
    }
    let region = trade_region(&mut ops, &outputs)?;
    let mut last_use = vec![0usize; ops.len()];
    let mut note = |i: usize, by: usize| {
        for a in args_of(&ops[i]) {
            last_use[a] = by;
        }
    };
    match &region {
        None => (0..ops.len()).for_each(|i| note(i, i)),
        Some(g) => {
            for &i in &g.order {
                if i == g.trade {
                    g.nodes.iter().for_each(|&k| note(k, i));
                } else {
                    note(i, i);
                }
            }
        }
    }
    for &o in &outputs {
        last_use[o] = usize::MAX;
    }
    let tf = tf_checks(&ops);
    if chain.is_some() && events.iter().any(|d| is_actions(d) && d.fields.len() == 5) {
        return Err(perr(0, "a futures chain (design 0038) rolls by ratio: its `actions` input can't have a `gap` field"));
    }
    if chain.is_some() && lanes_line.is_some() {
        return Err(perr(0, "a futures chain (design 0038) runs on one instrument: a panel program can't have one"));
    }
    Ok(Ir { version, decls: None, fingerprint: 0, n_inputs, ops, outputs, last_use, region, lanes: lanes_line.is_some(), tf,
            events, reads, chain })
}

/// What the timeframes of a program need checked before any kernel steps
/// (design 0018, §3.6 and §3.7), per timestamp input they read, in input
/// order: the longest `bar` declared on it, and its calendar tables in order
/// of first use.
#[derive(Clone, Debug)]
pub(crate) struct TfCheck {
    pub input: usize,
    pub bar: f64,
    pub tables: Vec<Table>,
    /// The ranges of the cost timetables (design 0039, §3.4) and the calendar fields' zones and session tables
    /// (LUC-119) and the account rules' calendar tables (design 0037) read at this input, as
    /// `(lo, hi, from)`: a row at or after `from` (`-inf` but for account rules, design 0037: their `start=`) must
    /// be in `[lo, hi)`.
    pub spans: Vec<(f64, f64, f64)>,
}

impl TfCheck {
    /// Every range a row's timestamp must be in, `(lo, hi, from)`: each calendar table's, then each span's. A row
    /// before `from` is not checked (a NaN timestamp always is).
    pub(crate) fn ranges(&self) -> impl Iterator<Item = (f64, f64, f64)> + '_ {
        self.tables.iter().map(|t| (t.lo, t.hi, f64::NEG_INFINITY)).chain(self.spans.iter().copied())
    }
}

fn tf_checks(ops: &[Op]) -> Vec<TfCheck> {
    let mut out: Vec<TfCheck> = Vec::new();
    for op in ops {
        if let Op::Cal(c) = op {
            // a calendar field's zone or session table (LUC-119), checked like a timetable's range
            let i = match out.iter().position(|x| x.input == c.src) {
                Some(i) => i,
                None => {
                    out.push(TfCheck { input: c.src, bar: 0.0, tables: Vec::new(), spans: Vec::new() });
                    out.len() - 1
                }
            };
            let (lo, hi) = c.range();
            let span = (lo, hi, f64::NEG_INFINITY);
            if !out[i].spans.contains(&span) {
                out[i].spans.push(span);
            }
        }
        if let Op::Broker(b) = op {
            // design 0039, §3.4: a cost timetable's range, checked like a timeframe's calendar table
            if let Some(Op::Input(input)) = b.timetable_clock().and_then(|t| ops.get(t)) {
                let i = match out.iter().position(|c| c.input == *input) {
                    Some(i) => i,
                    None => {
                        out.push(TfCheck { input: *input, bar: 0.0, tables: Vec::new(), spans: Vec::new() });
                        out.len() - 1
                    }
                };
                for (lo, hi) in b.timetable_ranges() {
                    let span = (lo, hi, f64::NEG_INFINITY);
                    if !out[i].spans.contains(&span) {
                        out[i].spans.push(span);
                    }
                }
            }
            // design 0037: the account rules' calendar table, checked like a timeframe's from their start on (before
            // it the rules read no day: warm-up rows may lie outside the calendar, as on the Python engine)
            if let (Some(Op::Input(input)), Some(span)) = (b.account_clock().and_then(|t| ops.get(t)), b.account_range()) {
                let i = match out.iter().position(|c| c.input == *input) {
                    Some(i) => i,
                    None => {
                        out.push(TfCheck { input: *input, bar: 0.0, tables: Vec::new(), spans: Vec::new() });
                        out.len() - 1
                    }
                };
                if !out[i].spans.contains(&span) {
                    out[i].spans.push(span);
                }
            }
        }
        if let Op::Tf(k, _, t) = op {
            let input = match ops[*t] {
                Op::Input(c) => c,
                _ => continue, // checked by the parser
            };
            let i = match out.iter().position(|c| c.input == input) {
                Some(i) => i,
                None => {
                    out.push(TfCheck { input, bar: 0.0, tables: Vec::new(), spans: Vec::new() });
                    out.len() - 1
                }
            };
            let check = &mut out[i];
            check.bar = check.bar.max(k.bar());
            if let Some(tab) = k.table() {
                if !check.tables.iter().any(|x| x.same(tab)) {
                    check.tables.push(tab.clone());
                }
            }
        }
    }
    out.sort_by_key(|c| c.input);
    out
}

pub(crate) fn args_of(op: &Op) -> Vec<usize> {
    match op {
        Op::Input(_) | Op::Const(_) | Op::Cal(_) => vec![],
        Op::Un(_, a) | Op::St(_, a) | Op::Slot(a) => vec![*a],
        Op::Fixed(_, a, b) => std::iter::once(*a).chain(*b).collect(),
        Op::Bin(_, a, b) | Op::Tw(_, a, b) => vec![*a, *b],
        Op::Where(c, a, b) => vec![*c, *a, *b],
        Op::Scan(s) => s.caps.clone(),
        Op::Broker(b) => b.args().to_vec(),
        Op::Cs(c) => c.args.iter().chain(c.more.iter()).copied().collect(),
        Op::Portfolio(p) => p.args().to_vec(),
        Op::Trade(t) => t.args.clone(),
        Op::Tf(_, x, t) | Op::When(_, x, t) | Op::Per(_, x, t) => vec![*x, *t],
        Op::Co(_, y, x, t) => std::iter::once(*y).chain(std::iter::once(*x)).chain(*t).collect(),
        Op::Gated(g) => {
            let mut a = args_of(&g.op);
            a.push(g.gate);
            a
        }
    }
}


#[cfg(test)]
mod tests {
    use super::{parse, ParseOutcome};
    use super::{make_operator, make_rolling, Op, OPERATORS_OPS, OPERATORS_VERSION, ROLLING_OPS, ROLLING_VERSION};
    use crate::kernels::{BinOp, Stateful, Timed, UnOp};
    use crate::rolling::Co;

    /// An op's name, valid params for it, and whether a node is the one its constructor builds.
    type Case = (&'static str, &'static [f64], fn(&Op) -> bool);

    /// Every name in `ROLLING_OPS` and `OPERATORS_OPS` reaches its own constructor arm (audit 0.8, finding 5): a
    /// name added to a list without one is an error, never another op. Each case is a valid node of that op.
    #[test]
    fn every_listed_op_reaches_its_own_constructor() {
        let rolling: [Case; 6] = [
            ("rord", &[1.0, 5.0, 0.3, 0.0, 0.0, 1.0, 0.0], |o| matches!(o, Op::St(Stateful::RollOrder(_), _))),
            ("trord", &[2.0, 5e6, 0.0, 0.0, 0.0, 1.0, 0.0], |o| matches!(o, Op::Tw(Timed::Order(_), ..))),
            ("rco", &[6.0, 2.0, 1.0], |o| matches!(o, Op::Co(c, ..) if matches!(**c, Co::Roll(_)))),
            ("trco", &[0.0, 1e6, 0.0], |o| matches!(o, Op::Co(c, ..) if matches!(**c, Co::Time(_)))),
            ("rmdev", &[3.0], |o| matches!(o, Op::St(Stateful::RollMeanDev(_), _))),
            ("rwsum", &[3.0, 0.25, -1.0, 2.5], |o| matches!(o, Op::St(Stateful::RollWeighted(_), _))),
        ];
        assert_eq!(rolling.map(|(op, ..)| op), ROLLING_OPS, "a case per listed op, in order");
        for (op, p, is_own) in rolling {
            let nargs = match op { "trord" | "rco" => 2, "trco" => 3, _ => 1 };
            let a = (0..nargs).collect::<Vec<_>>();
            match make_rolling(op, &a, p, ROLLING_VERSION, 1) {
                Ok(node) => assert!(is_own(&node), "`{op}` built {node:?}"),
                Err(e) => panic!("`{op}`: {}", e.message),
            }
        }
        let operators: [Case; 8] = [
            ("mod", &[], |o| matches!(o, Op::Bin(BinOp::Mod, ..))),
            ("floor", &[], |o| matches!(o, Op::Un(UnOp::Floor, _))),
            ("ceil", &[], |o| matches!(o, Op::Un(UnOp::Ceil, _))),
            ("round", &[2.0], |o| matches!(o, Op::Un(UnOp::Round(..), _))),
            ("cumprod", &[], |o| matches!(o, Op::St(Stateful::CumProd(_), _))),
            ("rmom", &[5.0, 0.0], |o| matches!(o, Op::St(Stateful::RollMoment(_), _))),
            ("rargext", &[5.0, 1.0], |o| matches!(o, Op::St(Stateful::RollArgExt(_), _))),
            ("valuewhen", &[0.0], |o| matches!(o, Op::When(..))),
        ];
        assert_eq!(operators.map(|(op, ..)| op), OPERATORS_OPS, "a case per listed op, in order");
        for (op, p, is_own) in operators {
            let a: &[usize] = if matches!(op, "mod" | "valuewhen") { &[0, 1] } else { &[0] };
            match make_operator(op, a, p, OPERATORS_VERSION, 1) {
                Ok(node) => assert!(is_own(&node), "`{op}` built {node:?}"),
                Err(e) => panic!("`{op}`: {}", e.message),
            }
        }
        // a name in neither constructor is refused loudly, not parsed as `rwsum` or `valuewhen`
        for e in [make_rolling("rnew", &[0], &[1.0, 1.0], ROLLING_VERSION, 7).err(),
                  make_operator("onew", &[0, 1], &[0.0], OPERATORS_VERSION, 7).err()] {
            let e = e.expect("an unknown name is refused");
            assert!(e.line == 7 && e.message.contains("has no constructor"), "{}", e.message);
        }
    }

    #[test]
    fn fixed_point_ir_checks_arity_and_parameters() {
        let ir = |op: &str| format!("weir-ir 5\ninputs 1\nnodes 2\ninput 0 1 0.0\n{op}\noutput 1\n");
        for op in ["iadd 1 0 0", "imul 1 0 1 1.5", "irsum 1 0 1 0", "t2p 1 0 2 1 0",
                   "p2t 1 0 3 -1 100 0", "p2t 1 0 3 1 100 1", "p2t 1 0 4 1 100 0 1"] {
            assert!(parse(&ir(op)).is_err(), "{op}");
        }
    }

    #[test]
    fn panel_programs_parse_and_check_their_cs_nodes() {
        let cs = "weir-ir 6\ninputs 1\nlanes 1\nnodes 4\ninput 0 1 0.0\nconst 0 1 nan\nconst 0 1 nan\n\
                  cs_rank 3 0 1 2 1 0.0\noutput 3\n";
        let ir = parse(cs).ok().expect("a cs op parses");
        assert!(ir.lanes);
        // a `lanes` line with no cs op is a panel program too; IR 6 without one is not
        assert!(parse("weir-ir 6\ninputs 1\nlanes 1\nnodes 1\ninput 0 1 0.0\noutput 0\n").ok().expect("lanes").lanes);
        assert!(!parse("weir-ir 6\ninputs 1\nnodes 1\ninput 0 1 0.0\noutput 0\n").ok().expect("plain").lanes);
        let bad = |text: &str, needle: &str| match parse(text) {
            Err(ParseOutcome::Parse(e)) => {
                assert!(e.unsupported.is_none() && e.message.contains(needle), "{text}: {}", e.message)
            }
            _ => panic!("{text} was accepted"),
        };
        bad("weir-ir 6\ninputs 1\nlanes 2\nnodes 1\ninput 0 1 0.0\noutput 0\n", "expected `lanes 1`");
        bad("weir-ir 5\ninputs 1\nlanes 1\nnodes 1\ninput 0 1 0.0\noutput 0\n", "no `nodes` line");
        let node = |line: &str| format!("weir-ir 6\ninputs 1\nlanes 1\nnodes 2\ninput 0 1 0.0\n{line}\noutput 1\n");
        bad(&node("cs_rank 1 0 1 0.0"), "takes 3 args");
        bad(&node("cs_rank 3 0 0 0 1 0.5"), "`pct` (0 or 1)");
        bad(&node("cs_rank 3 0 0 0 0"), "`pct` (0 or 1)");
        bad(&node("cs_top 3 0 0 0 1 0.0"), "at least 1");
        bad(&node("cs_bottom 3 0 0 0 1 1.5"), "whole-number");
        bad(&node("cs_zscore 3 0 0 0 0"), "whole-number");
        bad(&node("cs_mean 3 0 0 0 1 1.0"), "takes no parameters");
        bad(&node("cs_sum 3 0 0 9 0"), "not defined before use");
        for op in ["cs_mean", "cs_demean", "cs_count", "cs_sum"] {
            assert!(parse(&node(&format!("{op} 3 0 0 0 0"))).is_ok(), "{op}");
        }
        // cs ops need the `lanes` line, and can't be inside a scan body (W0306)
        bad("weir-ir 6\ninputs 1\nnodes 2\ninput 0 1 0.0\ncs_sum 3 0 0 0 0\noutput 1\n", "`lanes 1` line");
        bad("weir-ir 6\ninputs 1\nlanes 1\nnodes 2\ninput 0 1 0.0\nscan 1 0 1 0.0\n{\ninput 0 1 0.0\n\
             input 0 1 1.0\ncs_sum 3 1 1 1 0\nyield 1 2\n}\noutput 1\n", "inside a scan body");
    }

    #[test]
    fn tick_components_above_2_pow_53_are_rejected() {
        let ir = |op: &str| format!("weir-ir 5\ninputs 1\nnodes 2\ninput 0 1 0.0\n{op}\noutput 1\n");
        for op in ["t2p 1 0 2 1 9007199254740993", "t2p 1 0 2 9007199254740993 1",
                   "t2p 1 0 2 1 100000000000000000000000000000", "p2t 1 0 3 1 9007199254740993 0",
                   "p2t 1 0 5 1 100 0 9007199254740993 1", "t2p 1 0 2 1 -100000000000000000000000000000"] {
            match parse(&ir(op)) {
                Err(ParseOutcome::Parse(e)) => assert_eq!(e.line, 5, "{op}: {}", e.message),
                _ => panic!("{op} was accepted"),
            }
        }
        for op in ["t2p 1 0 2 1 9007199254740992", "t2p 1 0 2 9007199254740992 1",
                   "imul 1 0 1 100000000000000000000000000000", "imul 1 0 1 -100000000000000000000000000000"] {
            assert!(parse(&ir(op)).is_ok(), "{op}");
        }
    }
}
