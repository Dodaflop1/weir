//! Design 0038, phase 3: the futures chain stage. It runs per row before the program and turns each row's
//! contract bars into the program's inputs: the held contract's bar, `chain_volume`, and the roll block's hidden
//! inputs (`_roll`, `_roll_old_open`, `_contract`, `_margin_close`, `_expire`). It mirrors Python's
//! `weir.futures.ChainStage` method for method, in the same arithmetic order: one division for a roll's factor,
//! the same comparisons, the same counters.
//!
//! The IR carries the stage as a `chain` section (IR 26, after the flat-by tables):
//!
//! ```text
//! chain <kind> <bar µs> <calendar id> <confirm> <exit_before> <published µs> <tick p> <tick q> <n>
//! contract <k> <name> <last_trade> <first_notice|nan> <cutoff|nan> <roll instant|nan>      (n lines)
//! ```
//!
//! `kind` is 0 `before_expiry`, 1 `volume`, 2 `open_interest`. Every instant a rule reads in the calendar's time
//! zone (the backstop's cutoff, `before_expiry`'s roll instant) is worked out by Python and written here, so the
//! engine does no time-zone arithmetic; the calendar table (a `"1D"` table: one bucket per session) gives the
//! sessions the volume rule sums over and the end of a daily bar. A `nan` cutoff or roll instant is one the
//! calendar can't place: the stage refuses a row that needs it, as Python's raises.
//!
//! **The tick path.** The stage's state is fixed-size once a stream exists (the held contract, the pending roll,
//! the rule's counters, the latest open interest of each contract), so a live row allocates nothing.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable)]

use std::fmt;
use std::sync::Arc;

use crate::calendar::{At, Table};
use crate::snapshot::{Reader, SnapshotError, Writer};

/// One day in µs.
const DAY_US: f64 = 86_400_000_000.0;
/// The most contracts a chain section may list (the parser's bound).
pub(crate) const MAX_CONTRACTS: usize = 1 << 16;
/// The chain stage's columns, in order: what `Program::run_chain` and `Stream::chain_row` give for each row that
/// reaches the program.
///
/// **Provisional**, with futures: may change in a 1.x feature release.
pub const STAGE_COLUMNS: [&str; 13] = ["t", "open", "high", "low", "close", "volume", "chain_volume", "_roll",
                                       "_roll_old_open", "_contract", "_margin_close", "_expire", "_roll_known"];

/// The roll rule (design 0038, D2, §3.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    BeforeExpiry,
    Volume,
    OpenInterest,
}

/// Why a roll was decided (`weir.futures`' `reason`): the rule, the backstop, or the backstop with no factor.
///
/// **Provisional**, with futures: may change in a 1.x feature release.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RollReason {
    /// The rule fired.
    Rule,
    /// The backstop decided it (W0964).
    Backstop,
    /// The backstop decided it without two positive closes: no factor (§3.4).
    BackstopNoFactor,
}

impl RollReason {
    fn code(self) -> u8 {
        match self {
            RollReason::Rule => 0,
            RollReason::Backstop => 1,
            RollReason::BackstopNoFactor => 2,
        }
    }

    fn of(code: u8) -> Option<RollReason> {
        match code {
            0 => Some(RollReason::Rule),
            1 => Some(RollReason::Backstop),
            2 => Some(RollReason::BackstopNoFactor),
            _ => None,
        }
    }
}

/// A chain's rule and contract table, as the IR's `chain` section gives them.
#[derive(Clone, Debug)]
pub(crate) struct ChainSpec {
    pub kind: Kind,
    pub bar: f64,
    pub daily: bool,
    /// The calendar table of the chain's sessions (a `"1D"` table).
    pub table: Table,
    pub confirm: u64,
    pub tick: (u64, u64),
    pub names: Arc<[Box<str>]>,
    pub last_trade: Arc<[f64]>,
    pub first_notice: Arc<[f64]>,
    pub deadline: Arc<[f64]>,
    pub cutoff: Arc<[f64]>,
    pub instant: Arc<[f64]>,
}

/// A whole number of µs below 2^53 in magnitude, or `nan` when `nan_ok`.
fn instant(tok: Option<&str>, what: &str, nan_ok: bool) -> Result<f64, String> {
    let s = tok.ok_or_else(|| format!("missing {what}"))?;
    if nan_ok && s == "nan" {
        return Ok(f64::NAN);
    }
    let v: i64 = s.parse().map_err(|_| format!("bad {what} {s:?} (whole microseconds{})",
                                                 if nan_ok { ", or nan" } else { "" }))?;
    if v.unsigned_abs() >= 1 << 53 {
        return Err(format!("{what} {v} is beyond 2^53"));
    }
    Ok(v as f64)
}

fn whole(tok: Option<&str>, what: &str, lo: u64, hi: u64) -> Result<u64, String> {
    let s = tok.ok_or_else(|| format!("missing {what}"))?;
    let v: u64 = s.parse().map_err(|_| format!("bad {what} {s:?}"))?;
    if v < lo || v > hi {
        return Err(format!("{what} {v} is outside [{lo}, {hi}]"));
    }
    Ok(v)
}

impl ChainSpec {
    /// The header's tokens (after `chain`), checked; `tables` are the file's calendar tables. Returns the spec
    /// without its contracts and their count.
    pub(crate) fn header<'a>(mut tok: impl Iterator<Item = &'a str>, tables: &[Table]) -> Result<(ChainSpec, usize), String> {
        let kind = match whole(tok.next(), "rule kind", 0, 2)? {
            0 => Kind::BeforeExpiry,
            1 => Kind::Volume,
            _ => Kind::OpenInterest,
        };
        let bar = instant(tok.next(), "bar", false)?;
        if bar < 1.0 {
            return Err(format!("a chain's bar {bar} is not a positive length"));
        }
        let calendar = whole(tok.next(), "calendar id", 0, u64::MAX)? as usize;
        let table = tables.get(calendar).cloned().ok_or_else(|| format!("calendar table {calendar} is not defined"))?;
        let confirm = whole(tok.next(), "confirm", 1, 1 << 32)?;
        let exit_before = whole(tok.next(), "exit_before", 0, 1 << 16)?;
        let published = instant(tok.next(), "published", false)?;
        if !(0.0..DAY_US).contains(&published) {
            return Err(format!("a publication time of day {published} is outside [0, 1 day)"));
        }
        let p = whole(tok.next(), "tick numerator", 1, 1 << 53)?;
        let q = whole(tok.next(), "tick denominator", 1, 1 << 53)?;
        let n = whole(tok.next(), "contract count", 1, MAX_CONTRACTS as u64)? as usize;
        if tok.next().is_some() {
            return Err("unexpected tokens after the chain's contract count".into());
        }
        let empty: Arc<[f64]> = Arc::from(Vec::new());
        // `exit_before` and `published` are in the file (and so the fingerprint) for what Python worked out from
        // them: the cutoffs, and the open interest's publication times it gives with its values
        let _ = (exit_before, published);
        Ok((ChainSpec { kind, bar, daily: bar >= DAY_US, table, confirm, tick: (p, q), names: Arc::from(Vec::new()), last_trade: empty.clone(),
                        first_notice: empty.clone(), deadline: empty.clone(), cutoff: empty.clone(), instant: empty },
            n))
    }

    /// The `contract` lines: `contract <k> <name> <last_trade> <first_notice|nan> <cutoff|nan> <instant|nan>`, in
    /// order of `last_trade` (strictly increasing), names distinct.
    pub(crate) fn contracts<'a>(&mut self, lines: impl Iterator<Item = (usize, &'a str)>) -> Result<(), (usize, String)> {
        let mut names: Vec<Box<str>> = Vec::new();
        let (mut last, mut first, mut cut, mut inst) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (k, (ln, line)) in lines.enumerate() {
            let mut tok = line.split_whitespace();
            let e = |m: String| (ln, m);
            if tok.next() != Some("contract") {
                return Err((ln, "expected a `contract` line".into()));
            }
            if whole(tok.next(), "contract index", 0, u64::MAX).map_err(e)? != k as u64 {
                return Err((ln, format!("expected `contract {k}`: number the contracts in order")));
            }
            let name = tok.next().filter(|s| !s.chars().any(char::is_control)).ok_or((ln, "missing contract name".to_string()))?;
            if names.iter().any(|n| &**n == name) {
                return Err((ln, format!("contract {name} is listed twice")));
            }
            let lt = instant(tok.next(), "last_trade", false).map_err(e)?;
            let fnot = instant(tok.next(), "first_notice", true).map_err(e)?;
            let c = instant(tok.next(), "cutoff", true).map_err(e)?;
            let i = instant(tok.next(), "roll instant", true).map_err(e)?;
            if tok.next().is_some() {
                return Err((ln, "unexpected tokens after a contract's roll instant".into()));
            }
            if last.last().map_or(false, |&p| lt <= p) {
                return Err((ln, "contracts are in order of their last trade, each after the one before".into()));
            }
            names.push(Box::from(name));
            last.push(lt);
            first.push(fnot);
            cut.push(c);
            inst.push(i);
        }
        let deadline: Vec<f64> = last.iter().zip(&first).map(|(&l, &f)| if f.is_nan() { l } else { f }).collect();
        self.names = names.into();
        self.last_trade = last.into();
        self.first_notice = first.into();
        self.deadline = deadline.into();
        self.cutoff = cut.into();
        self.instant = inst.into();
        Ok(())
    }

    /// The number of contracts in the table.
    pub(crate) fn len(&self) -> usize {
        self.names.len()
    }

    fn next(&self, k: usize) -> Option<usize> {
        (k + 1 < self.len()).then_some(k + 1)
    }

    /// The session whose close is after `t` (Python's `_Sessions.first_closing_after`): the one holding `t`, or
    /// the next.
    fn session_after(&self, t: f64) -> Result<At, Refusal> {
        let tab = &self.table;
        if t < tab.hi {
            let mut c = tab.locate(t);
            if tab.seek(&mut c, t) {
                return Ok(tab.at(&c));
            }
        }
        Err(Refusal::NoSession { after: t })
    }

    /// The end of the bar `ahead` bars after the one starting at `t` (Python's `ChainStage.end`): `t + (ahead +
    /// 1) · bar`, or for daily bars the close of the session `ahead` sessions after the one holding `t`.
    pub(crate) fn end(&self, t: f64, ahead: u32) -> Result<f64, Refusal> {
        if self.daily {
            self.session_after(t + f64::from(ahead + 7) * DAY_US)?; // Python loads the sessions after it
            let mut at = self.session_after(t)?;
            for _ in 0..ahead {
                at = self.session_after(at.end)?;
            }
            return Ok(at.end);
        }
        Ok(t + f64::from(ahead + 1) * self.bar)
    }

    /// When the bar `ahead` bars after the one at `t` starts (Python's `ChainStage.later_open`): 1, where a roll
    /// decided at this row's close fills; 2, where one decided at the next close would. Bars start inside the
    /// calendar's sessions. Any time from contract `k`'s deadline on may stand for a later one.
    fn later_open(&self, mut t: f64, k: usize, ahead: u32) -> Result<f64, Refusal> {
        for _ in 0..ahead {
            t = if self.daily { self.session_after(t)?.end } else { t + self.bar };
            if t >= self.deadline[k] {
                break;
            }
            if let Ok(at) = self.session_after(t) {
                t = t.max(at.part_start);
            }
        }
        Ok(t)
    }

    /// Whether the backstop decides the roll of contract `k` at this row's close (Python's `ChainStage.must_roll`).
    fn must_roll(&self, t: f64, k: usize) -> Result<bool, Refusal> {
        let (cutoff, deadline) = (self.cutoff(k)?, self.deadline[k]);
        if self.end(t, 1)? > cutoff {
            return Ok(true);
        }
        if cutoff < deadline {
            return Ok(self.later_open(t, k, 2)? >= deadline);
        }
        Ok(self.end(self.later_open(t, k, 1)?, 0)? > deadline) // `exit_before=0`: the next bar, after a break too
    }

    /// Whether the bar after the row at `t` is the last on which contract `k` can be closed before its deadline
    /// (Python's `ChainStage.last_chance`). `waiting`: a roll's fill waits, or there is no next contract.
    fn last_chance(&self, t: f64, k: usize, waiting: bool) -> Result<bool, Refusal> {
        let at = self.later_open(t, k, 2)?;
        Ok(at >= self.deadline[k] || (waiting && self.end(at, 0)? > self.deadline[k]))
    }

    /// The backstop's cutoff: the file's (a session's end), or the deadline when that is earlier (`exit_before=0`:
    /// the deadline's own session ends after it).
    fn cutoff(&self, k: usize) -> Result<f64, Refusal> {
        let c = self.cutoff[k];
        if c.is_nan() {
            return Err(Refusal::NoCutoff { contract: k });
        }
        Ok(c.min(self.deadline[k]))
    }

    fn roll_instant(&self, k: usize) -> Result<f64, Refusal> {
        let c = self.instant[k];
        if c.is_nan() {
            return Err(Refusal::NoRollDate { contract: k });
        }
        Ok(c)
    }

    /// Two rows `prev` and `t` closer than `bar` (two in one session, for daily bars) are refused (§3.3, design
    /// 0023's rule); a daily bar must start inside a session.
    pub(crate) fn check_spacing(&self, prev: f64, t: f64) -> Result<(), Refusal> {
        if self.daily {
            self.check_daily(t)?;
            if t > prev && self.session_after(prev)?.end == self.session_after(t)?.end {
                return Err(Refusal::SameSession { prev, t });
            }
        } else if t > prev && t - prev < self.bar {
            return Err(Refusal::TooClose { prev, t });
        }
        Ok(())
    }

    pub(crate) fn check_daily(&self, t: f64) -> Result<(), Refusal> {
        let at = self.session_after(t)?;
        if t < at.start {
            return Err(Refusal::BetweenSessions { t, open: at.start });
        }
        Ok(())
    }

    /// A price on the spec's tick grid, as `weir.ticks.tick_counts` accepts it (NaN allowed).
    pub(crate) fn on_grid(&self, v: f64) -> bool {
        if v.is_nan() {
            return true;
        }
        let (p, q) = (self.tick.0 as f64, self.tick.1 as f64);
        let scaled = (v * q) / p;
        if !scaled.is_finite() {
            return false;
        }
        let count = crate::kernels::rint(scaled);
        let ulp = |x: f64| {
            let a = x.abs();
            if a == 0.0 { f64::from_bits(1) } else { f64::from_bits(a.to_bits() + 1) - a }
        };
        let tol = (4.0 * ulp(count)).clamp(1e-6, 0.125);
        (scaled - count).abs() <= tol && count.abs() <= 9_007_199_254_740_992.0
    }
}

/// Why the stage refused a row (live: before anything changed; a backtest: naming the row). Each variant's fields
/// are the contract (an index into `Program::contracts`), instants in µs, or counts, as its text says.
///
/// **Provisional**, with futures: may change in a 1.x feature release.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
#[allow(missing_docs)]
pub enum Refusal {
    /// A contract index not in the table.
    NotAContract { contract: usize },
    /// A bar at or after its contract's last trade.
    AfterLastTrade { contract: usize, last_trade: f64 },
    /// A price off the spec's tick grid (`field`: 0 open, 1 high, 2 low, 3 close).
    OffGrid { contract: usize, field: usize, value: f64 },
    /// Two bars (rows, or one contract's bars) closer than the chain's bar.
    TooClose { prev: f64, t: f64 },
    /// Two daily bars in one session.
    SameSession { prev: f64, t: f64 },
    /// A daily bar that starts between two sessions (the next opens at `open`).
    BetweenSessions { t: f64, open: f64 },
    /// A row that doesn't come after the last one.
    NotAfterLast { last: f64, t: f64 },
    /// More contract bars in a row than the stream allows, or one contract twice.
    TooManyBars { max: usize },
    /// A contract given twice in one row.
    Duplicate { contract: usize },
    /// A roll known after its fill bar starts (bars closer than `bar`).
    KnownAfterFill { decided: f64, known_at: f64, t: f64 },
    /// No contract of the table can be held at the first row.
    NoInitial { t: f64 },
    /// The calendar can't place a contract's backstop cutoff.
    NoCutoff { contract: usize },
    /// The calendar can't place a contract's roll date.
    NoRollDate { contract: usize },
    /// The calendar has no session after `after`.
    NoSession { after: f64 },
    /// A backtest's chain has no bars of a contract it must hold (a gap in the chain).
    Gap { contract: usize, t: f64 },
    /// More open-interest values waiting than the stream holds.
    OpenInterestFull { capacity: usize },
    /// Taking back more open-interest values than were pushed since the last row accepted.
    Retract { pushed: usize },
    /// A program that doesn't trade a chain.
    NoChain,
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Refusal::NotAContract { contract } => write!(f, "contract {contract} isn't in the contract table"),
            Refusal::AfterLastTrade { contract, last_trade } => {
                write!(f, "a bar of contract {contract} starts at or after its last trade ({last_trade} µs)")
            }
            Refusal::OffGrid { contract, field, value } => {
                let name = ["open", "high", "low", "close"].get(field).copied().unwrap_or("price");
                write!(f, "the {name} of contract {contract} is {value}, off the chain's tick grid")
            }
            Refusal::TooClose { prev, t } => {
                write!(f, "bars at {prev} and {t} µs are closer than the chain's bar: `bar=` must be the bars' length \
                           (design 0038, §3.3)")
            }
            Refusal::SameSession { prev, t } => {
                write!(f, "the daily bars at {prev} and {t} µs are in one session, but the chain declares one bar per \
                           session (design 0038, §3.3)")
            }
            Refusal::BetweenSessions { t, open } => {
                write!(f, "the daily bar at {t} µs starts between two sessions of the chain's calendar (the next \
                           opens at {open} µs)")
            }
            Refusal::NotAfterLast { last, t } => write!(f, "row at {t} µs doesn't come after the last one ({last} µs)"),
            Refusal::TooManyBars { max } => write!(f, "more than {max} contract bars in one row"),
            Refusal::Duplicate { contract } => write!(f, "contract {contract} has two bars in one row"),
            Refusal::KnownAfterFill { decided, known_at, t } => {
                write!(f, "a roll decided at {decided} µs is known at {known_at} µs, after its fill bar at {t} µs: the \
                           chain's bars are closer than its bar")
            }
            Refusal::NoInitial { t } => {
                write!(f, "no contract of the table can be held at {t} µs: every one's roll cutoff has passed")
            }
            Refusal::NoCutoff { contract } => {
                write!(f, "the calendar has no session to place contract {contract}'s backstop cutoff")
            }
            Refusal::NoRollDate { contract } => {
                write!(f, "no trading date in the two weeks before contract {contract}'s roll date")
            }
            Refusal::NoSession { after } => write!(f, "the calendar has no session after {after} µs"),
            Refusal::Gap { contract, t } => {
                write!(f, "the chain has no bars of contract {contract}, which is the contract held from {t} µs: a \
                           gap in the chain")
            }
            Refusal::OpenInterestFull { capacity } => {
                write!(f, "more than {capacity} open-interest values waiting to become known")
            }
            Refusal::Retract { pushed } => {
                write!(f, "only {pushed} open-interest values were pushed since the last row accepted")
            }
            Refusal::NoChain => write!(f, "the program doesn't trade a futures chain"),
        }
    }
}

/// A decided roll, waiting for its fill (§3.2), or the last one filled.
///
/// **Provisional**, with futures: may change in a 1.x feature release.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Roll {
    /// The held contract's index.
    pub from: usize,
    /// The next contract's index.
    pub to: usize,
    /// The factor `r` (NaN: no factor, §3.4).
    pub factor: f64,
    /// The decision's row (rows that reached the program, from 0).
    pub decided_row: u64,
    /// The decision bar's start, µs.
    pub decided: f64,
    /// The decision bar's end, when the roll is known, µs.
    pub known_at: f64,
    /// Forced by the backstop (W0964).
    pub forced: bool,
    /// Why it was decided.
    pub reason: RollReason,
    /// Bars the fill waited for an open of both contracts (W0969).
    pub carried: u64,
    /// The fill's row (0 while pending).
    pub filled_row: u64,
    /// The fill bar's start, µs (NaN while pending).
    pub filled: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Acc {
    /// The session's close (its identity), the held and next contracts' volume summed over it, and whether it is
    /// partial (the session of a roll's fill).
    s: f64,
    sh: f64,
    sn: f64,
    partial: bool,
}

/// The stage's fixed-size state, apart from each contract's open interest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Core {
    held: i64,
    pending: Option<Roll>,
    wanted: bool,
    expire_next: bool,
    expired: bool,
    count: u64,
    acc: Option<Acc>,
    /// The rows that reached the program so far, less one (Python's `row`, -1 before the first).
    row: i64,
    last_t: f64,
    pub forced: u64,
    pub deferred: u64,
    pub carried: u64,
    pub first_forced: i64,
    pub first_deferred: i64,
    pub first_carried: i64,
    /// The last roll filled, and whether it filled on the last row.
    pub last_fill: Option<Roll>,
    pub filled_now: bool,
}

/// The chain stage (Python's `ChainStage`).
#[derive(Clone, Debug)]
pub(crate) struct Stage {
    pub core: Core,
    /// Each contract's latest visible open interest, and when it became known.
    oi: Vec<f64>,
    oi_known: Vec<f64>,
}

/// One row's contract bars: `(contract index, [open, high, low, close, volume])`.
///
/// **Provisional**, with futures: may change in a 1.x feature release.
pub type ContractBar = (usize, [f64; 5]);

fn bar_of(bars: &[ContractBar], k: Option<usize>) -> Option<[f64; 5]> {
    let k = k?;
    bars.iter().find(|(c, _)| *c == k).map(|(_, b)| *b)
}

impl Stage {
    pub(crate) fn new(spec: &ChainSpec) -> Stage {
        let n = spec.len();
        Stage {
            core: Core { held: -1, pending: None, wanted: false, expire_next: false, expired: false, count: 0, acc: None,
                         row: -1, last_t: f64::NAN, forced: 0, deferred: 0, carried: 0, first_forced: -1,
                         first_deferred: -1, first_carried: -1, last_fill: None, filled_now: false },
            oi: vec![f64::NAN; n],
            oi_known: vec![f64::NEG_INFINITY; n],
        }
    }

    /// The pending roll, if one is decided and not yet filled.
    pub(crate) fn pending(&self) -> Option<Roll> {
        self.core.pending
    }

    /// The contract held (None before the first row).
    pub(crate) fn held(&self) -> Option<usize> {
        usize::try_from(self.core.held).ok()
    }

    /// An open-interest value of contract `k` that becomes known at `known_at` (Python's `open_interest`): read
    /// from the first row whose end reaches it; a later `known_at` replaces an earlier one.
    pub(crate) fn open_interest(&mut self, known_at: f64, k: usize, value: f64) {
        if let (Some(kn), Some(v)) = (self.oi_known.get_mut(k), self.oi.get_mut(k)) {
            if known_at >= *kn {
                *kn = known_at;
                *v = value;
            }
        }
    }

    /// Copy the open interest into `oi`/`known` (a live row's backup: no allocation).
    pub(crate) fn save_oi(&self, oi: &mut [f64], known: &mut [f64]) {
        oi.copy_from_slice(&self.oi);
        known.copy_from_slice(&self.oi_known);
    }

    pub(crate) fn load_oi(&mut self, oi: &[f64], known: &[f64]) {
        self.oi.copy_from_slice(oi);
        self.oi_known.copy_from_slice(known);
    }

    /// One row (Python's `ChainStage.update`): `bars` holds the row's contract bars. Returns the stage's columns
    /// ([`STAGE_COLUMNS`]) for a row that reaches the program, or None for one where neither the held nor the
    /// next contract has a bar. `has_bars` (a backtest only) is which contracts the chain has bars of: a contract
    /// to hold with none is a gap. On a refusal the state may have changed: a live caller restores it.
    pub(crate) fn update(&mut self, spec: &ChainSpec, t: f64, bars: &[ContractBar], has_bars: Option<&[bool]>)
                         -> Result<Option<[f64; 13]>, Refusal> {
        let nan = f64::NAN;
        let s = &mut self.core;
        s.filled_now = false;
        if s.held < 0 {
            let k = Self::initial_of(&self.oi, spec, t)?;
            self.core.held = k as i64;
            Self::check_bars_of(has_bars, k, t)?;
        }
        let s = &mut self.core;
        let mut h = s.held as usize;
        let mut n = spec.next(h);
        let (mut hb, mut nb) = (bar_of(bars, Some(h)), bar_of(bars, n));
        if hb.is_none() && nb.is_none() {
            return Ok(None);
        }
        if !s.last_t.is_nan() {
            spec.check_spacing(s.last_t, t)?;
        } else if spec.daily {
            spec.check_daily(t)?;
        }
        s.last_t = t;
        s.row += 1;
        let (mut roll, mut old_open, mut after_expiry) = (1.0, nan, false);
        // 1. the fill of a pending roll, at the first row where both contracts have an open (§3.2)
        if let Some(mut p) = s.pending {
            let ho = hb.map_or(nan, |b| b[0]);
            let no = nb.map_or(nan, |b| b[0]);
            if (!s.expired && ho.is_finite() && no.is_finite()) || (s.expired && no.is_finite()) {
                if p.known_at > t || p.known_at.is_nan() {
                    return Err(Refusal::KnownAfterFill { decided: p.decided, known_at: p.known_at, t });
                }
                old_open = if !s.expired { ho } else { nan };
                after_expiry = s.expired;
                roll = p.factor;
                p.filled_row = s.row as u64;
                p.filled = t;
                s.last_fill = Some(p);
                s.filled_now = true;
                s.pending = None;
                s.expire_next = false;
                s.expired = false;
                s.held = p.to as i64;
                h = p.to;
                n = spec.next(h);
                hb = nb;
                nb = bar_of(bars, n);
                s.count = 0;
                s.wanted = false;
                s.acc = Some(Acc { s: spec.session_after(t)?.end, sh: 0.0, sn: 0.0, partial: true });
                Self::check_bars_of(has_bars, h, t)?;
            } else {
                s.carried += 1;
                if s.first_carried < 0 {
                    s.first_carried = s.row;
                }
                p.carried += 1;
                s.pending = Some(p);
            }
        }
        let [o, hi, lo, c, v] = hb.unwrap_or([nan; 5]);
        let nv = nb.map_or(nan, |b| b[4]);
        let chain_volume = if v.is_nan() && nv.is_nan() {
            nan
        } else {
            (if v.is_nan() { 0.0 } else { v }) + (if nv.is_nan() { 0.0 } else { nv })
        };
        let s = &mut self.core;
        if t >= spec.deadline[h] && !s.filled_now && !s.expired {
            s.expire_next = true; // rows missing up to the deadline: closed on the first one after them
        }
        let expire = if s.expire_next { 1.0 } else if after_expiry { 2.0 } else { 0.0 };
        if s.expire_next {
            s.expire_next = false;
            s.expired = true;
        }
        let margin_close = c;
        // 2. the decision, at the row's close (§3.3)
        if s.pending.is_none() {
            if let Some(nn) = n {
                let fired = self.rule(spec, t, h, nn, hb, nb)?;
                let s = &mut self.core;
                s.wanted = s.wanted || fired;
                let backstop = spec.must_roll(t, h)?;
                if s.wanted || backstop {
                    Self::check_next_of(has_bars, nn, t)?;
                    let nc = nb.map_or(nan, |b| b[3]);
                    if c > 0.0 && nc > 0.0 && c.is_finite() && nc.is_finite() {
                        let forced = backstop && !s.wanted;
                        let reason = if forced { RollReason::Backstop } else { RollReason::Rule };
                        self.decide(spec, t, nc / c, forced, reason)?;
                    } else if backstop {
                        self.decide(spec, t, nan, true, RollReason::BackstopNoFactor)?;
                    } else {
                        s.deferred += 1;
                        if s.first_deferred < 0 {
                            s.first_deferred = s.row;
                        }
                    }
                }
            }
        }
        // 3. a position that can't be rolled in time is closed at the next open (§3.3, `_expire`)
        let s = &mut self.core;
        if !s.expire_next && !s.expired {
            s.expire_next = spec.last_chance(t, h, s.pending.is_some() || n.is_none())?;
        }
        let known = if s.filled_now { s.last_fill.map_or(nan, |p| p.known_at) } else { nan };
        Ok(Some([t, o, hi, lo, c, v, chain_volume, roll, old_open, h as f64, margin_close, expire, known]))
    }

    fn initial_of(_oi: &[f64], spec: &ChainSpec, t: f64) -> Result<usize, Refusal> {
        for k in 0..spec.len() {
            if spec.deadline[k] > t && spec.cutoff(k)? > spec.end(t, 0)? {
                return Ok(k);
            }
        }
        Err(Refusal::NoInitial { t })
    }

    fn check_bars_of(has_bars: Option<&[bool]>, k: usize, t: f64) -> Result<(), Refusal> {
        match has_bars {
            Some(h) if !h.get(k).copied().unwrap_or(false) => Err(Refusal::Gap { contract: k, t }),
            _ => Ok(()),
        }
    }

    fn check_next_of(has_bars: Option<&[bool]>, n: usize, t: f64) -> Result<(), Refusal> {
        if let Some(h) = has_bars {
            let max = h.iter().rposition(|&b| b);
            if !h.get(n).copied().unwrap_or(false) && max.map_or(false, |m| m > n) {
                return Err(Refusal::Gap { contract: n, t });
            }
        }
        Ok(())
    }

    fn decide(&mut self, spec: &ChainSpec, t: f64, r: f64, forced: bool, reason: RollReason) -> Result<(), Refusal> {
        let known_at = spec.end(t, 0)?;
        let s = &mut self.core;
        let from = s.held as usize;
        s.pending = Some(Roll { from, to: from + 1, factor: r, decided_row: s.row as u64, decided: t, known_at, forced,
                                reason, carried: 0, filled_row: 0, filled: f64::NAN });
        s.wanted = false;
        if forced {
            s.forced += 1;
            if s.first_forced < 0 {
                s.first_forced = s.row;
            }
        }
        Ok(())
    }

    /// Whether the rule fires at this row's close (Python's `_rule`, before the positive-close check).
    fn rule(&mut self, spec: &ChainSpec, t: f64, h: usize, n: usize, hb: Option<[f64; 5]>, nb: Option<[f64; 5]>)
            -> Result<bool, Refusal> {
        if spec.kind == Kind::BeforeExpiry {
            return Ok(spec.end(t, 0)? >= spec.roll_instant(h)?);
        }
        let mut fired = false;
        let sess = spec.session_after(t)?;
        if self.core.acc.map_or(false, |a| a.s != sess.end) {
            fired = self.session_done(spec, h, n) || fired;
        }
        if self.core.acc.is_none() {
            self.core.acc = Some(Acc { s: sess.end, sh: 0.0, sn: 0.0, partial: false });
        }
        let hv = hb.map_or(f64::NAN, |b| b[4]);
        let nv = nb.map_or(f64::NAN, |b| b[4]);
        if let Some(a) = &mut self.core.acc {
            a.sh += if hv.is_nan() { 0.0 } else { hv };
            a.sn += if nv.is_nan() { 0.0 } else { nv };
        }
        if spec.end(t, 0)? >= sess.end {
            fired = self.session_done(spec, h, n) || fired;
        }
        Ok(fired)
    }

    /// A completed session (Python's `_session_done`): compare next with held, count sessions in a row, fire
    /// after `confirm`.
    fn session_done(&mut self, spec: &ChainSpec, h: usize, n: usize) -> bool {
        let Some(a) = self.core.acc.take() else { return false };
        if a.partial {
            return false;
        }
        let up = if spec.kind == Kind::Volume { a.sn > a.sh } else { self.oi[n] > self.oi[h] };
        self.core.count = if up { self.core.count + 1 } else { 0 };
        self.core.count >= spec.confirm
    }

    // --- snapshots ------------------------------------------------------------------------------------------------
    /// The stage's state (Python's `ChainStage.save`): the core, then each contract's open interest.
    pub(crate) fn save(&self, w: &mut Writer) {
        let s = &self.core;
        w.f64(s.held as f64);
        w.f64(s.row as f64);
        w.f64(s.last_t);
        w.bool(s.wanted);
        w.bool(s.expire_next);
        w.bool(s.expired);
        w.f64(s.count as f64);
        match s.acc {
            Some(a) => {
                w.bool(true);
                w.f64(a.s);
                w.f64(a.sh);
                w.f64(a.sn);
                w.bool(a.partial);
            }
            None => w.bool(false),
        }
        for (k, v) in [s.forced, s.deferred, s.carried].into_iter().enumerate() {
            let _ = k;
            w.f64(v as f64);
        }
        for v in [s.first_forced, s.first_deferred, s.first_carried] {
            w.f64(v as f64);
        }
        save_roll(w, s.pending);
        save_roll(w, s.last_fill);
        for (&o, &k) in self.oi.iter().zip(&self.oi_known) {
            w.f64(o);
            w.f64(k);
        }
    }

    pub(crate) fn load(&mut self, spec: &ChainSpec, r: &mut Reader) -> Result<(), SnapshotError> {
        let n = spec.len() as f64;
        let held = r.f64()?;
        r.check(canonical(held, -1.0, n), "a chain's held contract out of range")?;
        let row = r.f64()?;
        r.check(canonical(row, -1.0, LIMIT), "a chain's row out of range")?;
        let last_t = r.f64()?;
        let (wanted, expire_next, expired) = (r.bool()?, r.bool()?, r.bool()?);
        let count = r.f64()?;
        r.check(canonical(count, 0.0, LIMIT), "a chain's count out of range")?;
        let acc = if r.bool()? {
            let (s, sh, sn, partial) = (r.f64()?, r.f64()?, r.f64()?, r.bool()?);
            // a session's close (its identity), as Python finds the session from it
            let close = s.is_finite() && matches!(spec.session_after(s - 1.0), Ok(at) if at.end == s);
            r.check(close, "a chain's session isn't one of its calendar's")?;
            Some(Acc { s, sh, sn, partial })
        } else {
            None
        };
        let mut counts = [0u64; 3];
        for c in &mut counts {
            let v = r.f64()?;
            r.check(canonical(v, 0.0, LIMIT), "a chain's counter out of range")?;
            *c = v as u64;
        }
        let mut firsts = [0i64; 3];
        for c in &mut firsts {
            let v = r.f64()?;
            r.check(canonical(v, -1.0, LIMIT), "a chain's row out of range")?;
            *c = v as i64;
        }
        let pending = load_roll(r, spec)?;
        let last_fill = load_roll(r, spec)?;
        for k in 0..spec.len() {
            self.oi[k] = r.f64()?;
            self.oi_known[k] = r.f64()?;
        }
        self.core = Core { held: held as i64, pending, wanted, expire_next, expired, count: count as u64, acc,
                           row: row as i64, last_t, forced: counts[0], deferred: counts[1], carried: counts[2],
                           first_forced: firsts[0], first_deferred: firsts[1], first_carried: firsts[2], last_fill,
                           filled_now: false };
        Ok(())
    }
}

/// Below 2^53.
const LIMIT: f64 = 9_007_199_254_740_992.0;

/// A whole number in `[lo, hi)` as a snapshot writes one: a restored stage writes it back byte for byte, so `-0.0`
/// (which would come back as `0.0`) is refused with every other value it couldn't have written.
fn canonical(v: f64, lo: f64, hi: f64) -> bool {
    v == v.floor() && v >= lo && v < hi && !(v == 0.0 && v.is_sign_negative())
}

fn save_roll(w: &mut Writer, p: Option<Roll>) {
    match p {
        None => w.bool(false),
        Some(p) => {
            w.bool(true);
            w.f64(p.from as f64);
            w.f64(p.factor);
            w.f64(p.decided_row as f64);
            w.f64(p.decided);
            w.f64(p.known_at);
            w.bool(p.forced);
            w.u8(p.reason.code());
            w.f64(p.carried as f64);
            w.f64(p.filled_row as f64);
            w.f64(p.filled);
        }
    }
}

fn load_roll(r: &mut Reader, spec: &ChainSpec) -> Result<Option<Roll>, SnapshotError> {
    if !r.bool()? {
        return Ok(None);
    }
    let from = r.f64()?;
    r.check(canonical(from, 0.0, spec.len() as f64 - 1.0), "a chain's roll out of range")?;
    let factor = r.f64()?;
    let decided_row = r.f64()?;
    let (decided, known_at, forced) = (r.f64()?, r.f64()?, r.bool()?);
    let reason = RollReason::of(r.u8()?);
    r.check(reason.is_some(), "a chain's roll reason out of range")?;
    let carried = r.f64()?;
    let filled_row = r.f64()?;
    let filled = r.f64()?;
    for v in [decided_row, carried, filled_row] {
        r.check(canonical(v, 0.0, LIMIT), "a chain's roll out of range")?;
    }
    let from = from as usize;
    Ok(Some(Roll { from, to: from + 1, factor, decided_row: decided_row as u64, decided, known_at, forced,
                   reason: reason.unwrap_or(RollReason::Rule), carried: carried as u64, filled_row: filled_row as u64,
                   filled }))
}
