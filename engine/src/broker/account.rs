//! Design 0037: account rules for prop-firm evaluations (bit 11 of the broker flag word, IR 25).
//!
//! A line-for-line mirror of the account methods of `Broker` in `python/weir/engine_py.py` (`_init_account` to
//! `_load_account`), which are the specification: the same arithmetic in the same order, Python's `min` and
//! `max` (`py_min`, `py_max`) where a NaN can meet them, and the bar's path walked point by point with the
//! account level among the exits (§3.3, §3.4, D7).
//!
//! The day is a session of a 0018 calendar table, found with the table's forward cursor; a row outside the table
//! is refused before anything runs (the program checks the clock's range, as for a timeframe). The flat-by
//! instants of `flat_by="HH:MM"` come from a `flatby` table (`calendar::FlatBy`), `before_close` from the
//! session's end: no time-zone arithmetic here. Everything is scalars written when the program is built and
//! tables shared through `Arc`s, so a step allocates nothing.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable)]
// `!(a > b)` is Python's `not (a > b)`, true for a NaN: the comparisons are written as the reference writes them
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use super::{Broker, ACCOUNT_EXIT, FLAT_TIME, LIQUIDATION, STOP, TARGET, O_ACCOUNT, path_exit_at, worst_exit_at,
            path_favourable, path_segment, tv_exit_fill};
use crate::calendar::{Cursor, FlatBy, Table};
use crate::cs::{planted, Bug};
use crate::kernels::{Overflow, MAX_TICKS, NAN};
use crate::snapshot::{Reader, SnapshotError, Writer};

/// The account block's params (`engine_py.ACCOUNT_PARAMS`).
pub(crate) const ACCOUNT_PARAMS: usize = 18;
/// Its outputs (`engine_py.ACCOUNT_OUTPUT_NAMES`).
pub(crate) const ACCOUNT_OUTPUTS: usize = 16;

/// The evaluation's states (`engine_py.ACCOUNT_STATES`).
const S_WAIT: f64 = 0.0;
const S_ACTIVE: f64 = 1.0;
const S_PAUSED: f64 = 2.0;
const S_FAILED: f64 = 3.0;
const S_PASSED: f64 = 4.0;
/// A bar's decisive event (`engine_py.ACCOUNT_EVENTS`).
const EV_DAILY: f64 = 1.0;
const EV_DRAWDOWN: f64 = 2.0;
const EV_PASS: f64 = 3.0;
const DAY_US: f64 = 86_400_000_000.0;

/// Python's `min(a, b)`: `a` unless `b < a` (so a NaN `b` keeps `a`, a NaN `a` stays).
#[inline]
fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// Python's `max(a, b)`: `a` unless `b > a`.
#[inline]
fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// A broker's account rules (§5.1, as built in phase 1, §13): the 18 params, checked as `Broker._init_account`
/// checks them, with the calendar table they name and, for `flat_by="HH:MM"`, its flat-by table.
#[derive(Clone, Debug)]
pub(crate) struct AccountRules {
    start: f64,
    table: Table,
    flat_kind: f64,
    flat_value: f64,
    flat: Option<FlatBy>,
    daily: f64,
    pub(super) realized: bool,
    daily_fails: bool,
    dd: f64,
    trail: f64,
    lock: f64,
    worst: bool,
    target: f64,
    min_days: f64,
    max_share: f64,
    max_trades: f64,
    pub(super) max_contracts: f64,
    cont: bool,
    bar: f64,
}

impl AccountRules {
    /// The block's params as written, checked, with the program's calendar tables and flat-by tables (the
    /// `table` param names one of `tables`; `flat_by="HH:MM"` needs the flat-by table of that calendar and time of
    /// day). `capital` is the broker's (param 4): `lock` is at least `capital - dd`.
    pub(crate) fn new(p: &[f64], capital: f64, tables: &[Table], flats: &[FlatBy]) -> Result<AccountRules, String> {
        if p.len() != ACCOUNT_PARAMS {
            return Err(format!("`broker`: the account rules block has {ACCOUNT_PARAMS} params"));
        }
        let [start, tid, flat_kind, flat_value, daily, basis, dfails, dd, trail, lock, path, target, min_days,
             max_share, max_trades, max_contracts, on_pass, bar] = [p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7],
                                                                    p[8], p[9], p[10], p[11], p[12], p[13], p[14],
                                                                    p[15], p[16], p[17]];
        let amount = |x: f64| x.is_nan() || (x > 0.0 && x < f64::INFINITY);
        let whole = |x: f64, lo: f64| lo <= x && x < MAX_TICKS as f64 && x == x.floor();
        let ok = (start == f64::NEG_INFINITY || start.abs() < f64::INFINITY) && whole(tid, 0.0)
            && [0.0, 1.0, 2.0].contains(&flat_kind) && (0.0..f64::INFINITY).contains(&flat_value)
            && (flat_kind != 1.0 || flat_value < DAY_US) && amount(daily) && [0.0, 1.0].contains(&basis)
            && [0.0, 1.0].contains(&dfails) && amount(dd) && [0.0, 1.0, 2.0].contains(&trail)
            && [0.0, 1.0].contains(&path) && amount(target) && whole(min_days, 0.0)
            && (max_share.is_nan() || (max_share > 0.0 && max_share <= 1.0)) && whole(max_trades, 0.0)
            && max_contracts > 0.0 && [0.0, 1.0].contains(&on_pass) && whole(bar, 1.0)
            && (lock == f64::INFINITY || (lock.abs() < f64::INFINITY && (dd.is_nan() || lock >= capital - dd)));
        if !ok {
            return Err("`broker`: invalid account rules block".into());
        }
        let table = tables.get(tid as usize).ok_or_else(|| format!("`broker`: calendar {tid} is not defined"))?.clone();
        let flat = if flat_kind == 1.0 {
            let f = flats.iter().find(|f| f.calendar == tid as usize && f.tod == flat_value)
                .ok_or_else(|| format!("`broker`: no flat-by table for calendar {tid} at {flat_value}"))?;
            Some(f.clone())
        } else {
            None
        };
        Ok(AccountRules { start, table, flat_kind, flat_value, flat, daily, realized: basis == 1.0,
                          daily_fails: dfails == 1.0, dd, trail, lock, worst: path == 1.0, target, min_days,
                          max_share, max_trades, max_contracts, cont: on_pass == 1.0, bar })
    }

    /// The calendar table's range `[lo, hi)` and the evaluation's start: the program checks every row at or after
    /// the start against the range before anything runs (before it, the rules look up no day).
    pub(crate) fn range(&self) -> (f64, f64, f64) {
        (self.table.lo, self.table.hi, self.start)
    }
}

/// The evaluation's state (saved: the 14 floats and 4 flags of `Broker._ACCOUNT_STATE` and `_ACCOUNT_FLAGS`), the
/// table's cursor, the last close's decision on entries, and this bar's counts and marks (outputs, reset at each
/// step).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Evaluation {
    state: f64,
    day: f64,
    day_end: f64,
    day_start: f64,
    day_cash: f64,
    s: f64,
    peak: f64,
    trades: f64,
    tdays: f64,
    best_day: f64,
    last_eq: f64,
    flat_at: f64,
    cursor_t: f64,
    last_t: f64,
    day_closed: bool,
    filled_today: bool,
    force_pend: bool,
    passed_once: bool,
    cursor: Option<Cursor>,
    blocked: bool,
    refused: f64,
    cut: f64,
    amb: f64,
    gap: f64,
    event: f64,
    low: f64,
    fill: f64,
}

impl Default for Evaluation {
    fn default() -> Self {
        Evaluation { state: S_WAIT, day: 0.0, day_end: NAN, day_start: NAN, day_cash: NAN, s: NAN, peak: NAN,
                     trades: 0.0, tdays: 0.0, best_day: f64::NEG_INFINITY, last_eq: NAN, flat_at: NAN,
                     cursor_t: NAN, last_t: NAN, day_closed: false, filled_today: false, force_pend: false,
                     passed_once: false, cursor: None, blocked: false, refused: 0.0, cut: 0.0, amb: 0.0,
                     gap: 0.0, event: 0.0, low: f64::INFINITY, fill: NAN }
    }
}

/// One bar as the walk reads it: its open, high and low, and the two reference volumes.
#[derive(Clone, Copy)]
pub(super) struct AcctBar {
    pub o: f64,
    pub h: f64,
    pub l: f64,
    pub w_open: f64,
    pub w_bar: f64,
}

/// The bar's path, and the position's start on it (the open on segment 0, or an intrabar fill's price on the
/// segment where it filled).
#[derive(Clone, Copy)]
pub(super) struct Walk {
    pub path: [f64; 4],
    pub seg: usize,
    pub start: f64,
}

/// The equities at the favourable points a walk passed before the account level (an intraday trail's peak): at
/// most three, kept in place.
#[derive(Clone, Copy, Default)]
pub(super) struct Updates {
    k: [usize; 3],
    e: [f64; 3],
    n: usize,
}

impl Updates {
    fn push(&mut self, k: usize, e: f64) {
        if self.n < 3 {
            self.k[self.n] = k;
            self.e[self.n] = e;
            self.n += 1;
        }
    }
}

/// The account level's first reach on a walk: the fill, the point (0 at the start), the rule and the level.
#[derive(Clone, Copy)]
pub(super) struct Reach {
    pub fill: f64,
    pub k: usize,
    pub rule: f64,
    pub level: f64,
}

/// One walk's decision (`Broker._account_decide`).
#[derive(Clone, Copy)]
struct Decision {
    account: bool,
    fill: Option<f64>,
    why: f64,
    k: Option<usize>,
    reached: bool,
    updates: Updates,
}

impl Broker {
    #[inline]
    fn rules(&self) -> Option<&AccountRules> {
        self.acct.as_ref()
    }

    /// This bar's counts and marks, reset at each step.
    pub(super) fn acct_scratch(&mut self) {
        let ev = &mut self.ev;
        ev.refused = 0.0;
        ev.cut = 0.0;
        ev.amb = 0.0;
        ev.gap = 0.0;
        ev.event = 0.0;
        ev.low = f64::INFINITY;
        ev.fill = NAN;
    }

    /// A row without prices: the next bar's entries are decided from its own time.
    pub(super) fn acct_unpriced(&mut self, t: f64) {
        if !t.is_nan() {
            self.ev.last_t = t;
        }
    }

    #[inline]
    fn started(&self) -> bool {
        self.ev.state != S_WAIT
    }

    /// Whether entries may be placed and filled: active (after a pass with `on_pass="continue"` too).
    #[inline]
    fn trading(&self) -> bool {
        self.ev.state == S_ACTIVE
    }

    /// Whether the rules watch the account: from the start until a failure or a pass that stops it.
    #[inline]
    pub(super) fn armed(&self) -> bool {
        self.ev.state == S_ACTIVE || self.ev.state == S_PAUSED
    }

    #[inline]
    pub(super) fn equity_at(&self, px: f64) -> f64 {
        self.cash + if self.qty != 0.0 { self.money_move(self.qty, px) } else { 0.0 }
    }

    /// The drawdown threshold (D4): `S - D` for `trail="none"`, else `min(peak - D, lock)`.
    fn threshold(&self, peak: f64) -> f64 {
        let Some(r) = self.rules() else { return NAN };
        if r.dd.is_nan() {
            return NAN;
        }
        if r.trail == 0.0 {
            return self.ev.s - r.dd;
        }
        if planted(Bug::AccountLockIgnored) {
            return peak - r.dd;
        }
        py_min(peak - r.dd, r.lock)
    }

    /// The realized balance: the cash less what futures rolls moved into it of the open trade's profit (design 0038,
    /// §4.1) and the dividends it was paid (0020, phase 4), which count once the trade closes. The commissions and
    /// the rolls' costs paid are in it.
    fn settled(&self) -> f64 {
        self.cash - self.roll_cash - self.div
    }

    /// The daily floor (D3): the day's starting equity less the limit, NaN without a daily rule; with
    /// `basis="realized"` on the cash (the realized balance at the day's start, and what rolls and dividends
    /// moved into the cash for the open trade), and no level on the path (NaN unless `shown`).
    fn floor_f(&self, shown: bool) -> f64 {
        let Some(r) = self.rules() else { return NAN };
        if r.daily.is_nan() || (r.realized && !shown) {
            return NAN;
        }
        (if r.realized { self.ev.day_cash + self.roll_cash + self.div } else { self.ev.day_start }) - r.daily
    }

    /// §3.3: the price at which equity meets `h` with the position, average and cash now; on a tick grid rounded
    /// against the trader, a level beyond the grid always reached on the side the position fears and never on the
    /// other; NaN: no level.
    fn a_level(&self, h: f64) -> f64 {
        if self.qty == 0.0 || h.is_nan() {
            return NAN;
        }
        let level = self.avg_price() + (h - self.cash) / (self.qty * self.pv);
        if !(level > f64::NEG_INFINITY && level < f64::INFINITY) {
            return NAN;
        }
        let Some(tick) = &self.tick else { return level };
        let up = self.qty > 0.0;
        if planted(Bug::AccountLevelRoundedWithTrader) {
            return tick.level_ticks_raw(level, !up);
        }
        let n = tick.level_ticks_raw(level, up);
        let max = MAX_TICKS as f64;
        if n.is_nan() {
            NAN
        } else if n > max {
            if up { max } else { NAN }
        } else if n < -max {
            if up { NAN } else { -max }
        } else {
            n
        }
    }

    /// (the account level, its rule): the nearer of `A(F)` and `A(T)`, the drawdown at a tie (§3.3).
    fn a_nearer(&self, t: f64) -> (f64, f64) {
        self.nearer_of(self.floor_f(false), t)
    }

    /// `a_nearer` with the daily floor `f`.
    fn nearer_of(&self, f: f64, t: f64) -> (f64, f64) {
        let (a_f, a_t) = (self.a_level(f), self.a_level(t));
        if a_f.is_nan() {
            return (a_t, EV_DRAWDOWN);
        }
        if a_t.is_nan() {
            return (a_f, EV_DAILY);
        }
        if if self.qty > 0.0 { a_f > a_t } else { a_f < a_t } {
            (a_f, EV_DAILY)
        } else {
            (a_t, EV_DRAWDOWN)
        }
    }

    /// The rule `equity` reaches (the drawdown first), 0 for none; with `basis="realized"` the daily rule is
    /// checked on the realized balance at exit fills and rolls only, and never again on a day it has paused.
    fn reached(&self, equity: f64, exit_fill: bool) -> f64 {
        let Some(r) = self.rules() else { return 0.0 };
        if !r.dd.is_nan() && equity <= self.threshold(self.ev.peak) {
            return EV_DRAWDOWN;
        }
        let paused = self.ev.state == S_PAUSED && !planted(Bug::AccountPausedLimitFiresAgain);
        if !r.daily.is_nan() && !paused {
            if r.realized {
                if exit_fill && self.settled() - self.ev.day_cash <= -r.daily {
                    return EV_DAILY;
                }
            } else if equity <= self.floor_f(false) {
                return EV_DAILY;
            }
        }
        0.0
    }

    /// Records the bar's decisive event: a failure over a pass over a daily pause.
    fn event(&mut self, code: f64) {
        let fails = self.rules().map_or(false, |r| r.daily_fails);
        let rank = |c: f64| {
            if c == EV_DRAWDOWN || (c == EV_DAILY && fails) {
                3
            } else if c == EV_PASS {
                2
            } else if c == EV_DAILY {
                1
            } else {
                0
            }
        };
        if rank(code) > rank(self.ev.event) {
            self.ev.event = code;
        }
    }

    /// D5: a drawdown (or a daily loss with `fails=True`) fails the evaluation for good, a daily loss pauses it for
    /// the rest of the day; resting and pending entries are cancelled, and a pending exit dropped (the caller
    /// flattens).
    pub(super) fn breach(&mut self, rule: f64) {
        self.event(rule);
        let fails = self.rules().map_or(false, |r| r.daily_fails);
        if rule == EV_DRAWDOWN || fails {
            self.ev.state = S_FAILED;
        } else if self.ev.state != S_FAILED {
            self.ev.state = S_PAUSED;
        }
        let rest = (self.pend, self.pend_limit, self.pend_trigger);
        let resting = self.rests();
        self.drop_rest();
        if planted(Bug::AccountRestKeptAfterPause) && resting {
            (self.pend, self.pend_limit, self.pend_trigger) = rest;
        }
        self.pend_exit = false;
    }

    /// Design 0038 (§9.2, D10): after a roll's two legs, equity at the new open against the thresholds; a breach
    /// flattens the new leg at the same open (`engine_py.Broker._roll_check`).
    pub(super) fn roll_check(&mut self, o: f64, overflow: &mut Overflow, row: usize) {
        if !self.armed() {
            return;
        }
        let equity = self.equity_at(o);
        self.ev.low = py_min(self.ev.low, equity);
        if self.rules().map_or(false, |r| r.trail == 2.0) {
            self.ev.peak = py_max(self.ev.peak, equity);
        }
        let rule = self.reached(equity, true);
        if rule != 0.0 {
            self.breach(rule);
            if self.close(o, ACCOUNT_EXIT, NAN, false, overflow, row) {
                self.ev.fill = o;
                self.post_fill(o);
            }
        }
    }

    /// §3.2 step 2: after an exit fill, the equity (marked at the fill's price before costs) is checked against the
    /// thresholds; a breach is recorded (the account is flat after an exit, but a part's or a leg's: `post_part`).
    /// Returns the rule reached, 0 for none.
    pub(super) fn post_fill(&mut self, raw: f64) -> f64 {
        if planted(Bug::AccountReversalLegAfterBreach) && self.pend != 0.0 && !self.rests() {
            return 0.0;
        }
        if planted(Bug::AccountStopAtLevelNotRecorded) && self.exits != 0 && self.qty == 0.0 {
            return 0.0;
        }
        if !self.armed() {
            return 0.0;
        }
        let equity = self.equity_at(raw);
        self.ev.low = py_min(self.ev.low, equity);
        if self.rules().map_or(false, |r| r.trail == 2.0) {
            self.ev.peak = py_max(self.ev.peak, equity);
        }
        let rule = self.reached(equity, true);
        if rule != 0.0 {
            self.breach(rule);
        }
        rule
    }

    /// An account rule's flatten filled at `raw` (before costs).
    pub(super) fn account_filled_at(&mut self, raw: f64) {
        self.ev.fill = raw;
    }

    /// A flatten whose ticked price overflows is tried again at the next open.
    pub(super) fn flatten_later(&mut self) {
        self.ev.force_pend = true;
    }

    pub(super) fn set_ambiguous(&mut self, amb: f64) {
        self.ev.amb = amb;
    }

    /// The marks of a walk up to its point `k` (all of it for `None`): the lowest equity, an intraday trail's peak.
    pub(super) fn mark_walk(&mut self, walk: &Walk, k: Option<usize>, updates: &Updates) {
        self.ev.low = py_min(self.ev.low, self.equity_at(walk.start));
        for &x in walk.path.iter().take(k.unwrap_or(4)).skip(walk.seg + 1) {
            self.ev.low = py_min(self.ev.low, self.equity_at(x));
        }
        if self.rules().map_or(false, |r| r.trail == 2.0) {
            for j in 0..updates.n.min(3) {
                if k.map_or(true, |k| updates.k[j] < k) {
                    self.ev.peak = py_max(self.ev.peak, updates.e[j]);
                }
            }
        }
    }

    /// Whether the next row starts a new day: this day was closed by its own row, or the last row, one without
    /// prices, reaches its end.
    fn day_over(&self) -> bool {
        let Some(r) = self.rules() else { return false };
        self.ev.day_closed || self.ev.last_t + r.bar >= self.ev.day_end
    }

    /// §3.2 step 5 (D6): whether no entry can fill on the next bar, decided at the last row from what it knows.
    fn entry_blocked(&self) -> bool {
        let Some(r) = self.rules() else { return false };
        if !self.armed() {
            return true;
        }
        if planted(Bug::AccountEntriesRefusedOnlyAtFill) {
            return self.ev.state == S_PAUSED && !self.ev.day_closed;
        }
        let ev = &self.ev;
        if self.day_over() {
            return false;
        }
        ev.state == S_PAUSED || (r.max_trades != 0.0 && ev.trades >= r.max_trades)
            || ev.last_t + 2.0 * r.bar > ev.flat_at
    }

    /// §3.2 step 5: whether this close's entry request is placed (always without account rules); a refusal is
    /// counted (W0959).
    pub(super) fn placing(&mut self, resting: bool) -> bool {
        if self.acct.is_none() {
            return true;
        }
        if !self.armed() {
            return false;
        }
        let refused = if resting { self.ev.state == S_PAUSED && !self.ev.day_closed } else { self.entry_blocked() };
        if refused {
            self.ev.refused = 1.0;
        }
        !refused
    }

    /// The price at which the account would hit the nearer of its limits on the next bar (`rule_level`); NaN: none.
    /// Once the day is over (`day_over`) those are the next day's: its daily floor starts from the equity at the last
    /// close with prices, and an end-of-day trail has moved with it, as `account_roll` does on the next row.
    pub(super) fn rule_level(&self) -> f64 {
        let Some(r) = self.rules() else { return NAN };
        if !self.armed() || self.qty == 0.0 {
            return NAN;
        }
        if !self.day_over() {
            return self.a_nearer(self.threshold(self.ev.peak)).0;
        }
        let peak = if r.trail == 1.0 { py_max(self.ev.peak, self.ev.last_eq) } else { self.ev.peak };
        let floor = if r.realized { NAN } else { self.ev.last_eq - r.daily };
        self.nearer_of(floor, self.threshold(peak)).0
    }

    /// The account block's outputs at their fixed positions, with the state now and the bar's `equity` at the
    /// close (NaN on a bar without prices).
    pub(super) fn account_outputs(&mut self, equity: f64) {
        let Some(r) = self.rules() else { return };
        let (flat_kind, max_trades) = (r.flat_kind, r.max_trades);
        let started = self.started();
        let level = self.rule_level();
        let ev = &self.ev;
        let pnl = if started { equity - ev.day_start } else { NAN };
        let low = if started && !equity.is_nan() { py_min(ev.low, equity) } else { NAN };
        let flat_at = if started && flat_kind != 0.0 { ev.flat_at } else { NAN };
        let left = if started && max_trades != 0.0 { py_max(max_trades - ev.trades, 0.0) } else { NAN };
        let floor = if started { self.floor_f(true) } else { NAN };
        let threshold = if started { self.threshold(self.ev.peak) } else { NAN };
        let blocked = if self.entry_blocked() { 1.0 } else { 0.0 };
        let ev = &self.ev;
        let out = [ev.state, ev.day, pnl, floor, threshold, level, ev.refused, ev.cut, ev.amb, ev.gap, ev.event, low,
                   ev.fill, blocked, flat_at, left];
        self.out[O_ACCOUNT..O_ACCOUNT + ACCOUNT_OUTPUTS].copy_from_slice(&out);
    }

    /// D6: an entry larger than `max_contracts` is cut to it, toward zero, and counted (W0960).
    pub(super) fn contract_cut(&mut self, q: f64) -> f64 {
        let Some(r) = self.rules() else { return q };
        let mut max = r.max_contracts;
        if self.adding(q) {
            max = py_max(max - self.qty.abs(), 0.0); // an add: the position after it is at most the limit
        }
        if q.abs() > max {
            self.ev.cut = 1.0;
            return max.copysign(q);
        }
        q
    }

    /// An entry fill counts toward the day's trades (D6); `reversal`: a planted bug counts a reversal's new leg
    /// twice.
    pub(super) fn acct_entry_filled(&mut self, reversal: bool) {
        self.ev.trades += 1.0;
        if planted(Bug::AccountNewLegCountedTwice) && reversal {
            self.ev.trades += 1.0;
        }
        self.acct_filled();
    }

    /// A fill makes today a trading day (`min_days`).
    pub(super) fn acct_filled(&mut self) {
        if self.started() && !self.ev.filled_today {
            self.ev.filled_today = true;
            self.ev.tdays += 1.0;
        }
    }

    /// The trading days so far, and whether today is one (`min_days`).
    pub(super) fn trading_days(&self) -> (f64, bool) {
        (self.ev.tdays, self.ev.filled_today)
    }

    /// Puts `trading_days` back.
    pub(super) fn set_trading_days(&mut self, days: (f64, bool)) {
        (self.ev.tdays, self.ev.filled_today) = days;
    }

    /// Whether the account rules let an entry fill on the bar at `t` (`refuse_entry`).
    fn entry_allowed(&self, t: f64) -> bool {
        let Some(r) = self.rules() else { return true };
        let ev = &self.ev;
        !ev.blocked && self.trading() && !(t + r.bar > ev.flat_at)
            && !(r.max_trades != 0.0 && ev.trades >= r.max_trades)
    }

    /// §3.2 step 1: an entry fill on the bar at `t` is refused (and counted, W0959) when the last close blocked
    /// entries, and, as the backstop of that decision, when what the close couldn't know refuses it, or when this open
    /// closed a position held too long from an earlier day (a resting entry fills from the bar after).
    pub(super) fn refuse_entry(&mut self, t: f64) -> bool {
        if self.rules().is_none() {
            return false;
        }
        if self.entry_allowed(t) {
            return false;
        }
        if self.armed() {
            self.ev.refused = 1.0;
        }
        true
    }

    /// The row's day: the session of the calendar table holding `t`, or the next one for a row between sessions;
    /// `(start, end)`. None past the table (the program refuses such a row before anything runs).
    fn day_of(&mut self, t: f64) -> Option<(f64, f64)> {
        let table = &self.rules()?.table;
        if !table.contains(t) {
            return None;
        }
        let mut c = match self.ev.cursor {
            Some(c) => c,
            None => table.locate(t),
        };
        if !table.seek(&mut c, t) {
            return None;
        }
        let at = table.at(&c);
        self.ev.cursor = Some(c);
        self.ev.cursor_t = t;
        if planted(Bug::AccountDailyFloorAtMidnight) {
            let start = (t / DAY_US).floor() * DAY_US;
            return Some((start, start + DAY_US));
        }
        Some((at.start, at.end))
    }

    /// The day's flat-by instant (D6): `before_close(d)`, the session's end less `d`; `"HH:MM"`, the flat-by
    /// table's instant; +inf without `flat_by`.
    fn flat_instant(&self, start: f64, end: f64) -> f64 {
        let Some(r) = self.rules() else { return f64::INFINITY };
        if r.flat_kind == 0.0 {
            f64::INFINITY
        } else if r.flat_kind == 2.0 {
            end - r.flat_value
        } else {
            r.flat.as_ref().map_or(end, |f| f.instant(start, end))
        }
    }

    /// §3.2 step 0: a new day starts from `equity`, the equity at the last stepped close.
    fn new_day(&mut self, start: f64, end: f64, equity: f64) {
        self.ev.day_end = end;
        self.ev.day_start = equity;
        self.ev.day_cash = self.settled();
        self.ev.trades = 0.0;
        if self.ev.state == S_PAUSED && !planted(Bug::AccountPausedDayCarried) {
            self.ev.state = S_ACTIVE;
        }
        self.ev.day += 1.0;
        self.ev.filled_today = false;
        self.ev.day_closed = false;
        self.ev.flat_at = self.flat_instant(start, end);
        if planted(Bug::AccountForcedFlattenCancelledByRoll) {
            self.ev.force_pend = false;
        }
    }

    /// §3.2 step 4 on the day's closing equity: the end-of-day peak, the best day, and the pass conditions.
    fn close_day(&mut self, equity: f64) {
        let Some(r) = self.rules() else { return };
        let (trail, target, min_days, max_share, cont) = (r.trail, r.target, r.min_days, r.max_share, r.cont);
        let pnl = equity - self.ev.day_start;
        self.ev.best_day = py_max(self.ev.best_day, pnl);
        if trail == 1.0 {
            self.ev.peak = py_max(self.ev.peak, equity);
        }
        self.ev.day_closed = true;
        if planted(Bug::AccountThresholdFalls) && trail == 1.0 {
            self.ev.peak = equity;
        }
        let (qty, cash) = if planted(Bug::AccountTargetWithPositionOpen) { (0.0, equity) } else { (self.qty, self.cash) };
        if target.is_nan() || !self.armed() || qty != 0.0 {
            return;
        }
        let profit = cash - self.ev.s;
        if !(profit >= target && self.ev.tdays >= min_days) {
            return;
        }
        if !max_share.is_nan() && !(self.ev.best_day <= max_share * profit) {
            return;
        }
        if !self.ev.passed_once {
            self.ev.passed_once = true;
            self.event(EV_PASS);
        }
        if !cont {
            self.ev.state = S_PASSED;
            self.drop_rest();
            self.pend_exit = false;
        }
    }

    /// §3.2 step 0 on a stepped row: the evaluation's start, or a new day (closing a day its own row didn't).
    /// First, the last close's decision on entries for this bar, from the state it left. Returns whether the
    /// position is late: still held from an earlier day, past that day's flat-by instant.
    pub(super) fn account_roll(&mut self, t: f64) -> bool {
        let Some(r) = self.rules() else { return false };
        let a_start = r.start;
        if t.is_nan() {
            return false;
        }
        self.ev.blocked = self.entry_blocked();
        self.ev.last_t = t;
        if self.ev.state == S_WAIT {
            if !(t >= a_start) {
                return false;
            }
            let Some((start, end)) = self.day_of(t) else { return false };
            self.ev.s = self.cash;
            self.ev.state = S_ACTIVE;
            self.ev.peak = self.ev.s;
            self.new_day(start, end, self.ev.s);
            return false;
        }
        let Some((start, end)) = self.day_of(t) else { return false };
        if end == self.ev.day_end {
            return false;
        }
        if !self.ev.day_closed {
            if planted(Bug::AccountLateDayClosedOnNextClose) {
                self.ev.day_closed = true;
            } else {
                self.close_day(self.ev.last_eq);
            }
        }
        let flat_at = self.ev.flat_at;
        self.new_day(start, end, self.ev.last_eq);
        // no two days share an instant; without `flat_by` both are +inf
        self.qty != 0.0 && self.ev.flat_at != flat_at
    }

    /// A reversal on a row without prices, where a roll fills. The day only changes on the next row with prices, so
    /// where this row starts a new one, the position it closed was late (`flat_gap`), and the new position isn't: the
    /// flat-by instant is this row's day's from here on.
    pub(super) fn opened_today(&mut self) {
        let Some(r) = self.rules() else { return };
        let t = self.ev.last_t;
        if !r.table.contains(t) {
            return;
        }
        let mut c = r.table.locate(t);
        if !r.table.seek(&mut c, t) {
            return;
        }
        let at = r.table.at(&c);
        let flat_at = self.flat_instant(at.start, at.end);
        if at.end != self.ev.day_end && flat_at != self.ev.flat_at {
            self.ev.flat_at = flat_at;
            self.ev.gap = 1.0;
        }
    }

    /// §3.2 step 0 / D6: a forced flatten at the open, before any entry: a breach pending (`account`), else a
    /// position held from an earlier day past that day's flat-by instant (`late`: its last rows are missing), or on a bar that
    /// ends after today's (`flat_time`, W0962). A reversal waiting for this open, which the rules allow, closes a
    /// position from an earlier day itself: only `flat_gap` says it was late. Returns whether one filled.
    pub(super) fn forced_open(&mut self, o: f64, t: f64, late: bool, overflow: &mut Overflow, row: usize) -> bool {
        let Some(r) = self.rules() else { return false };
        let bar = r.bar;
        if self.qty == 0.0 || t.is_nan() {
            self.ev.force_pend = false;
            return false;
        }
        if late {
            if !self.ev.force_pend && self.pend != 0.0 && !self.rests() && !self.adds() && self.entry_allowed(t) {
                self.ev.gap = 1.0;
                return false;
            }
            self.ev.blocked = true; // no entry on the bar that opens with this flatten
        }
        let reason = if self.ev.force_pend {
            ACCOUNT_EXIT
        } else if late || t + bar > self.ev.flat_at {
            self.ev.gap = 1.0;
            FLAT_TIME
        } else {
            return false;
        };
        self.ev.force_pend = false;
        if !self.close(o, reason, NAN, false, overflow, row) {
            self.ev.force_pend = reason == ACCOUNT_EXIT;
            return false;
        }
        self.ev.fill = o;
        self.pend_exit = false;
        self.post_fill(o);
        true
    }

    /// §3.2 step 3: the position is flattened at this close if the next bar would end after the flat-by instant
    /// (`flat_time`, forced).
    pub(super) fn flat_close(&mut self, c: f64, t: f64, overflow: &mut Overflow, row: usize) {
        let Some(r) = self.rules() else { return };
        let bar = r.bar;
        let late = if planted(Bug::AccountFlatOnBarContainingInstant) { t + bar } else { t + 2.0 * bar };
        if self.qty == 0.0 || t.is_nan() || !(late > self.ev.flat_at) {
            return;
        }
        if self.close(c, FLAT_TIME, NAN, false, overflow, row) {
            self.ev.fill = c;
            if !planted(Bug::AccountFlatOnBarContainingInstant) {
                self.pend_exit = false;
            }
            self.post_fill(c);
        }
    }

    /// §3.2 step 3: equity at the close (after financing) against the thresholds; a breach with a position open is
    /// flattened at the next open (forced).
    fn close_check(&mut self, equity: f64) {
        let Some(r) = self.rules() else { return };
        let trail = r.trail;
        if planted(Bug::AccountEodPeakIntraday) && self.armed() && trail == 1.0 {
            self.ev.peak = py_max(self.ev.peak, equity);
        }
        if !self.armed() {
            return;
        }
        if trail == 2.0 {
            self.ev.peak = py_max(self.ev.peak, equity);
        }
        let rule = self.reached(equity, false);
        if rule != 0.0 {
            self.breach(rule);
            self.ev.force_pend = self.qty != 0.0;
        }
    }

    /// §3.2 steps 3 and 4 at the close: equity after financing against the thresholds, then the day's close when
    /// this row's bar reaches the day's end.
    pub(super) fn account_close(&mut self, c: f64, t: f64) {
        let Some(r) = self.rules() else { return };
        let bar = r.bar;
        let equity = self.equity_at(c);
        self.close_check(equity);
        if self.started() && !self.ev.day_closed && !t.is_nan() && t + bar >= self.ev.day_end {
            self.close_day(equity);
        }
        self.ev.last_eq = equity;
    }

    // the intrabar walk: the bar's path with the account level among the exits (§3.3, §3.4, D7)

    /// Whether price `x` is at or beyond the adverse `level` (false for no level).
    #[inline]
    fn passed(side: f64, x: f64, level: f64) -> bool {
        if side > 0.0 { x <= level } else { x >= level }
    }

    /// The account level's first reach on the walk, and the equities at the favourable points passed before it
    /// (an intraday trail's peak). On each segment the level is the threshold in force before the segment's
    /// favourable end (§3.4); a level an intraday trail raised at or beyond a segment's start fills there.
    pub(super) fn account_event(&self, side: f64, walk: &Walk, hi: usize) -> (Option<Reach>, Updates) {
        let mut updates = Updates::default();
        if planted(Bug::AccountCheckAtClose) {
            return (None, updates);
        }
        let trail = self.rules().map_or(0.0, |r| r.trail);
        let Walk { path, seg, start } = *walk;
        let mut peak = self.ev.peak;
        if planted(Bug::AccountPeakBeforeAdverseSegment) && trail == 2.0 && self.qty != 0.0 {
            let mut best = path[(seg + 1).min(3)];
            for &x in &path[(seg + 1).min(4)..] {
                if if side > 0.0 { x > best } else { x < best } {
                    best = x;
                }
            }
            peak = py_max(peak, self.equity_at(best));
        }
        let (mut level, mut rule) = self.a_nearer(self.threshold(peak));
        if Self::passed(side, start, level) {
            return (Some(Reach { fill: start, k: 0, rule, level }), updates);
        }
        for k in seg + 1..4 {
            let x = path[k];
            if path_favourable(k, hi, side) {
                if trail == 2.0 {
                    let e = self.equity_at(x);
                    updates.push(k, e);
                    if e > peak {
                        peak = e;
                        (level, rule) = self.a_nearer(self.threshold(peak));
                    }
                }
                continue;
            }
            let a = if k == seg + 1 { start } else { path[k - 1] };
            let found = if Self::passed(side, a, level) {
                Some(Reach { fill: a, k, rule, level })
            } else if Self::passed(side, x, level) {
                Some(Reach { fill: level, k, rule, level })
            } else {
                None
            };
            if let Some(reach) = found {
                if planted(Bug::AccountLevelAboveOpenDiscarded)
                    && if side > 0.0 { reach.level > path[0] } else { reach.level < path[0] } {
                    return (None, updates);
                }
                return (Some(reach), updates);
            }
        }
        (None, updates)
    }

    /// The bar's exit by the broker's own rules, without the account level: `(fill, reason, level, k)`, `k` the
    /// point of the walk's path where it happens (0 at the start). Mirrors `Broker._base_exit`.
    fn base_exit(&self, side: f64, bar: &AcctBar, walk: &Walk, hi: usize, brackets: bool, fill_bar: bool)
                 -> (Option<f64>, f64, f64, Option<usize>) {
        let Walk { path, seg, start } = *walk;
        let ticked = self.tick.is_some();
        if brackets {
            let (stop, is_liq) = if self.margin.is_some() { self.with_level(side, self.stop) } else { (self.stop, false) };
            let walked = if self.worst_fill { worst_exit_at } else { path_exit_at };
            return match walked(side, &[bar.o, path[1], path[2], bar.o], 0, bar.o, stop, self.target, hi) {
                Some((fill, why, k)) => {
                    let why = if why == STOP && is_liq { LIQUIDATION } else { why };
                    (Some(fill), why, if why == TARGET { self.target } else { stop }, Some(k))
                }
                None => (None, 0.0, stop, None),
            };
        }
        let (fill, why, level) = if fill_bar {
            let (fill, why) = match self.fill_bar_decide(&path, seg, start, bar.h, bar.l) {
                Some((f, w, _)) => (Some(f), w),
                None => (None, 0.0),
            };
            let level = if why == TARGET {
                self.target
            } else if why == LIQUIDATION {
                self.liq_check()
            } else if self.margin.is_some() {
                self.with_level(side, self.stop).0
            } else {
                self.stop
            };
            (fill, why, level)
        } else if self.margin.is_some() {
            let (level, _) = self.with_level(side, NAN);
            let fill = tv_exit_fill(side, start, bar.h, bar.l, level, NAN, ticked).map(|(f, _)| f);
            (fill, if fill.is_some() { LIQUIDATION } else { 0.0 }, level)
        } else {
            return (None, 0.0, NAN, None);
        };
        let Some(fill) = fill else { return (None, 0.0, NAN, None) };
        if fill == start {
            return (Some(fill), why, level, Some(0));
        }
        let (s, t) = if why == TARGET { (NAN, level) } else { (level, NAN) };
        let k = path_exit_at(side, &path, seg, start, s, t, hi).map_or(0, |(_, _, k)| k);
        (Some(fill), why, level, Some(k))
    }

    /// One walk's decision: the first of the broker's exit and the account level along the path fills; at one
    /// point a stop wins a tie, the account level beats the liquidation level (D7). `reached`: the account level is
    /// reached no later than the exit (§3.4).
    fn account_decide(&self, side: f64, bar: &AcctBar, walk: &Walk, brackets: bool, fill_bar: bool) -> Decision {
        let hi = if walk.path[1] == bar.h { 1 } else { 2 };
        let (fill, why, b_level, bk) = self.base_exit(side, bar, walk, hi, brackets, fill_bar);
        let (reach, updates) = if self.armed() { self.account_event(side, walk, hi) } else { (None, Updates::default()) };
        let Some(reach) = reach else {
            return Decision { account: false, fill, why, k: bk, reached: false, updates };
        };
        let (ak, level) = (reach.k, reach.level);
        let account = match bk {
            None => true,
            Some(bk) if ak < bk => true,
            Some(bk) if bk < ak => false,
            Some(_) if why == LIQUIDATION => if side > 0.0 { level >= b_level } else { level <= b_level },
            Some(_) if why == STOP => if side > 0.0 { level > b_level } else { level < b_level },
            Some(_) => false,
        };
        let reached = account || (bk == Some(ak) && (ak == 0 || level == b_level));
        if account {
            return Decision { account: true, fill: Some(reach.fill), why: reach.rule, k: Some(ak), reached: true,
                              updates };
        }
        Decision { account: false, fill, why, k: bk, reached, updates }
    }

    /// The walk on the other order of the bar's high and low (§3.4), from the same start; None on a bar whose high
    /// is its low.
    pub(super) fn other_walk(bar: &AcctBar, walk: &Walk) -> Option<Walk> {
        let Walk { path, seg, start } = *walk;
        if path[1] == path[2] {
            return None;
        }
        if planted(Bug::AccountAmbiguitySkippedAfterIntrabarFill) && start != bar.o {
            return None;
        }
        let alt = [path[0], path[2], path[1], path[3]];
        Some(Walk { path: alt, seg: if start == bar.o { seg } else { path_segment(&alt, start) }, start })
    }

    /// §3.4: (the bar's `rule_ambiguous`, whether to take the other order).
    pub(super) fn ambiguity(&self, reached: bool, reached_other: bool) -> (f64, bool) {
        let worst = self.rules().map_or(false, |r| r.worst);
        let (amb, other) = if reached && !reached_other {
            (1.0, false)
        } else if reached_other && !reached {
            (2.0, worst)
        } else {
            (0.0, false)
        };
        if planted(Bug::AccountWorstAvoidsRule) {
            return (amb, worst && amb == 1.0);
        }
        if planted(Bug::AccountMissedReportedAsReached) && amb == 2.0 {
            return (1.0, other);
        }
        (amb, other)
    }

    /// The rest of the bar for the position held on it (from the walk's start), with the account level on the
    /// path (§3.2 step 2): ambiguity and `path="worst"`, the marks, the first exit and the check after it. Returns
    /// the position held across the bar and the walk taken. Mirrors `Broker._account_bar`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn account_bar(&mut self, bar: &AcctBar, walk: Walk, u_open: f64, brackets: bool, fill_bar: bool,
                              overflow: &mut Overflow, row: usize) -> (f64, Walk) {
        if planted(Bug::AccountLevelInactiveOnFillBar) && !brackets {
            let state = self.ev.state;
            self.ev.state = S_WAIT;
            let got = self.account_bar_inner(bar, walk, u_open, brackets, fill_bar, overflow, row);
            self.ev.state = state;
            return got;
        }
        self.account_bar_inner(bar, walk, u_open, brackets, fill_bar, overflow, row)
    }

    #[allow(clippy::too_many_arguments)]
    fn account_bar_inner(&mut self, bar: &AcctBar, walk: Walk, u_open: f64, brackets: bool, fill_bar: bool,
                         overflow: &mut Overflow, row: usize) -> (f64, Walk) {
        let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
        let mut walk = walk;
        let mut decision = self.account_decide(side, bar, &walk, brackets, fill_bar);
        if self.armed() {
            if let Some(alt) = Self::other_walk(bar, &walk) {
                let other = self.account_decide(side, bar, &alt, brackets, fill_bar);
                let (amb, use_other) = self.ambiguity(decision.reached, other.reached);
                self.ev.amb = amb;
                if use_other {
                    decision = other;
                    walk = alt;
                }
            }
        }
        let start = walk.start;
        let Decision { account, fill, why, k, updates, .. } = decision;
        if self.armed() {
            self.mark_walk(&walk, k, &updates);
        }
        let Some(fill) = fill else { return (u_open, walk) };
        let at_open = start == bar.o && fill == bar.o;
        let w = if at_open { bar.w_open } else { bar.w_bar };
        if account {
            let filled = self.close(fill, ACCOUNT_EXIT, w, true, overflow, row);
            if filled {
                self.ev.fill = fill;
                self.post_fill(fill);
            }
            self.breach(why);
            if !filled {
                // its ticked price overflows: the breach stands, and the flatten is tried at the next open
                self.ev.force_pend = true;
                return (u_open, walk);
            }
        } else {
            // design 0026: the worst fill moves a stop's fill, and the check follows it (§9)
            let px = self.worst_bracket(side, fill, why, bar.h, bar.l);
            if why == LIQUIDATION {
                self.liquidate(px, w, overflow, row);
            } else {
                self.close(px, why, w, false, overflow, row);
            }
            self.post_fill(px);
        }
        (if at_open { 0.0 } else { u_open }, walk)
    }

    /// The evaluation's state after design 0039's latches: 14 floats and 4 flags.
    pub(super) fn save_account(&self, w: &mut Writer) {
        let ev = &self.ev;
        for v in [ev.state, ev.day, ev.day_end, ev.day_start, ev.day_cash, ev.s, ev.peak, ev.trades, ev.tdays,
                  ev.best_day, ev.last_eq, ev.flat_at, ev.cursor_t, ev.last_t] {
            w.f64(v);
        }
        for v in [ev.day_closed, ev.filled_today, ev.force_pend, ev.passed_once] {
            w.bool(v);
        }
    }

    pub(super) fn load_account(&mut self, r: &mut Reader) -> Result<(), SnapshotError> {
        let ev = &mut self.ev;
        for v in [&mut ev.state, &mut ev.day, &mut ev.day_end, &mut ev.day_start, &mut ev.day_cash, &mut ev.s,
                  &mut ev.peak, &mut ev.trades, &mut ev.tdays, &mut ev.best_day, &mut ev.last_eq, &mut ev.flat_at,
                  &mut ev.cursor_t, &mut ev.last_t] {
            *v = r.f64()?;
        }
        for v in [&mut ev.day_closed, &mut ev.filled_today, &mut ev.force_pend, &mut ev.passed_once] {
            *v = r.bool()?;
        }
        r.check([S_WAIT, S_ACTIVE, S_PAUSED, S_FAILED, S_PASSED].contains(&ev.state),
                "an account rules state out of range")?;
        r.check(ev.day >= 0.0 && ev.day == ev.day.floor(), "an account rules day out of range")?;
        let cursor_t = ev.cursor_t;
        ev.cursor = None;
        if !cursor_t.is_nan() {
            let Some(table) = self.acct.as_ref().map(|a| &a.table) else { return Ok(()) };
            r.check(table.contains(cursor_t), "an account rules cursor outside its calendar table")?;
            let mut c = table.locate(cursor_t);
            r.check(table.seek(&mut c, cursor_t), "an account rules cursor outside its calendar table")?;
            self.ev.cursor = Some(c);
        }
        Ok(())
    }
}
