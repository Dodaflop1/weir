//! Several entries in one position, and exits in parts (design 0036, phase 5: D13 to D15, §3.7, §3.8), a child module
//! of the broker: flag bit 16, IR 31. Mirrors `engine_py.Broker`'s methods of the same names, operation for operation.
//!
//! A broker with the block takes up to `pyramiding` entries in one position, whose average is then a float price even
//! on a tick grid; closes a fraction of it at the next open (`part()`); and has up to three targets, each closing a part
//! of it. A bar has up to one exit slot more than the broker has legs. It adds five params, four args, the outputs of
//! `engine_py.scaling_output_names`, and the state `ScaleState`.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable)]

use super::account::{AcctBar, Evaluation, Walk};
use super::{path_exit_at, path_segment, stop_up, target_up, Broker, ACCOUNT_EXIT, A_SCALING, EXIT, NAN, O_ADVERSE,
            O_COST_COUNTS, O_SCALING, TARGET, N_ARGS_MAX, N_OUT};
use crate::cs::{planted, Bug};
use crate::kernels::Overflow;
use crate::snapshot::{Reader, SnapshotError, Writer};

/// The scaling block's params.
pub(crate) const SCALING_PARAMS: usize = 5;
/// Its args: the first and second leg's fractions, the second and third leg's levels.
pub(super) const SCALING_ARGS: usize = 4;
/// Its outputs at their fixed positions: the third and fourth exit slots (price, reason, P&L, units, adverse move
/// each), then `entries`, `entry_after`, `exit_size`, `leg_merged`, the three legs' units, the second and third
/// leg's levels, the leg that filled each of the four slots, and the units a futures roll moved. The first two slots'
/// units are capacity's columns, which such a broker never has.
pub(super) const SCALING_OUTPUTS: usize = 24;
const SLOT: usize = 5;
const O_ENTRIES: usize = O_SCALING + 2 * SLOT;
const O_ENTRY_AFTER: usize = O_ENTRIES + 1;
const O_EXIT_SIZE: usize = O_ENTRIES + 2;
const O_MERGED: usize = O_ENTRIES + 3;
const O_LEG_QTY: usize = O_ENTRIES + 4;
const O_LEG_LEVEL: usize = O_ENTRIES + 7;
const O_SLOT_LEG: usize = O_ENTRIES + 9;
pub(super) const O_ROLL_QTY: usize = O_ENTRIES + 13;
const MAX_PYRAMIDING: f64 = 16.0;
/// A part or a leg that would leave at most this fraction of what is held closes all of it (`engine_py.CRUMB`).
const CRUMB: f64 = 1e-12;

/// The block's params as written: the most entries a position takes, whether the exit arg is `part()`'s fraction, the
/// number of target legs (1: the plain target), and the second and third leg's level modes (0: none).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Scaling {
    pub pyramiding: f64,
    pub part: bool,
    pub legs: usize,
    pub modes: [f64; 2],
}

impl Scaling {
    /// The five params, checked as `engine_py.Broker` checks them (but for the grid and the target, which the broker's
    /// constructor knows).
    pub(crate) fn new(p: &[f64]) -> Result<Scaling, String> {
        let bad = || format!("`broker`: invalid scaling block {p:?}");
        let &[pyramiding, part, legs, m2, m3] = p else { return Err(bad()) };
        let mode = |m: f64, on: bool| if on { m == 1.0 || m == 2.0 || m == 3.0 } else { m == 0.0 };
        let ok = (1.0..=MAX_PYRAMIDING).contains(&pyramiding) && pyramiding.fract() == 0.0
            && (part == 0.0 || part == 1.0) && (legs == 1.0 || legs == 2.0 || legs == 3.0)
            && !(pyramiding == 1.0 && part == 0.0 && legs == 1.0) && mode(m2, legs > 1.0) && mode(m3, legs > 2.0);
        if !ok {
            return Err(bad());
        }
        Ok(Scaling { pyramiding, part: part == 1.0, legs: legs as usize, modes: [m2, m3] })
    }
}

/// The position's entry fills, its legs, and what the pending entry and the pending part decided (saved, but for
/// `added`, which is the bar's).
#[derive(Clone, Copy, Debug)]
pub(super) struct ScaleState {
    entries: f64,
    added: bool,
    leg_qty: [f64; 3],
    leg_done: [bool; 3],
    leg_levels: [f64; 2],
    pend_x: [f64; 2],
    pend_levels: [f64; 2],
    first: [f64; 4],
    leg_lot: f64,
    part_qty: f64,
    part_lot: f64,
}

impl Default for ScaleState {
    fn default() -> Self {
        ScaleState { entries: 0.0, added: false, leg_qty: [0.0; 3], leg_done: [false; 3], leg_levels: [NAN; 2],
                     pend_x: [NAN; 2], pend_levels: [NAN; 2], first: [NAN; 4], leg_lot: NAN, part_qty: NAN,
                     part_lot: NAN }
    }
}

/// Everything a walk changes, to take it back when the bar's other order is only looked at.
struct Before {
    floats: [f64; 24],
    flags: [bool; 3],
    exits: u8,
    closed_slot: Option<usize>,
    ev: Evaluation,
    sc: ScaleState,
    out: [f64; N_OUT],
    overflow: Overflow,
}

impl Broker {
    /// Whether an entry on `side` placed now adds to the position held (D13).
    #[inline]
    pub(super) fn adding(&self, side: f64) -> bool {
        self.scaling && self.qty * side > 0.0 && self.sc.entries < self.scale.pyramiding
    }

    /// Whether the pending entry adds to the position held.
    #[inline]
    pub(super) fn adds(&self) -> bool {
        self.pend != 0.0 && self.adding(self.pend)
    }

    /// Whether the pending exit closes a part.
    #[inline]
    pub(super) fn part_pending(&self) -> bool {
        self.scaling && self.pend_exit && !self.sc.part_qty.is_nan()
    }

    /// The average price as a price: a scaling broker's is one already (§3.7).
    #[inline]
    pub(super) fn avg_price(&self) -> f64 {
        if self.scaling { self.avg } else { self.price(self.avg) }
    }

    #[inline]
    pub(super) fn entries_held(&self) -> f64 {
        self.sc.entries
    }

    #[inline]
    pub(super) fn start_bar(&mut self) {
        self.out[O_SCALING..].fill(NAN);
        self.sc.added = false;
    }

    #[inline]
    pub(super) fn added_now(&self) -> bool {
        self.sc.added
    }

    #[inline]
    pub(super) fn first_leg_done(&self) -> bool {
        self.sc.leg_done[0]
    }

    /// The first entry of a position filled at `fill`: its legs, their levels when they are fixed at the fill, and the
    /// values an add's close prices again.
    pub(super) fn first_entry(&mut self, side: f64, fill: f64, overflow: &mut Overflow, row: usize) {
        self.sc.entries = 1.0;
        self.sc.leg_done = [false; 3];
        self.sc.first = [self.pend_stop, self.pend_target, self.sc.pend_levels[0], self.sc.pend_levels[1]];
        self.size_legs();
        for i in 0..self.scale.legs - 1 {
            self.sc.leg_levels[i] = if self.frozen != 0.0 || self.mgmt.fill_bar {
                self.level(self.scale.modes[i], self.sc.pend_levels[i], side, fill, target_up(side), overflow, row)
            } else {
                NAN
            };
        }
    }

    /// Whether an add has no room under the account's `max_contracts`: refused, and counted as cut (W0960).
    pub(super) fn at_limit(&self, side: f64) -> bool {
        self.acct.as_ref().map_or(false, |r| self.adding(side) && self.qty.abs() >= r.max_contracts)
    }

    /// The bar's entry comes after the exits it has had so far.
    #[inline]
    pub(super) fn entry_place(&mut self) {
        self.out[O_ENTRY_AFTER] = f64::from(self.exits);
    }

    /// An add's fill (§3.7): the average price of what is held, in this order of operations.
    pub(super) fn add_fill(&mut self, dq: f64, fill: f64, comm: f64, adverse: f64) {
        let q = self.qty + dq;
        if planted(Bug::AddAverageReordered) {
            self.avg += (dq / q) * (self.price(fill) - self.avg);
        } else {
            let basis = (self.qty * self.pv) * self.avg + (dq * self.pv) * self.price(fill);
            self.avg = basis / (q * self.pv);
        }
        self.qty = q;
        self.entry_comm += comm;
        self.sc.entries += 1.0;
        self.sc.added = true;
        if self.acct.is_some() {
            self.acct_entry_filled(false); // design 0037, §9: an add is an entry fill
        }
        if !planted(Bug::LegsNotResizedByAdd) {
            self.size_legs();
        }
        self.out[4] = fill;
        self.out[12] = dq;
        if self.costbits {
            self.out[O_ADVERSE] = adverse;
        }
    }

    fn lots_after(&self, q: f64, lot: f64) -> f64 {
        let q = self.whole_lots(q, lot);
        if q > 0.0 { q } else { 0.0 }
    }

    /// The units each leg closes, fixed when the position opens or adds (D14, W0956).
    fn size_legs(&mut self) {
        let mut carry = 0.0;
        self.sc.leg_lot = self.pend_lot;
        for i in 0..self.scale.legs - 1 {
            if self.sc.leg_done[i] {
                continue;
            }
            let x = self.sc.pend_x[i];
            let sum = carry + if x > 0.0 { x } else { 0.0 };
            carry = if sum > 1.0 { 1.0 } else { sum };
            self.sc.leg_qty[i] = self.lots_after(carry * self.qty.abs(), self.sc.leg_lot);
            if self.sc.leg_qty[i] > 0.0 {
                carry = 0.0;
            } else {
                self.out[O_MERGED] = 1.0;
            }
        }
    }

    #[inline]
    fn leg_level(&self, i: usize) -> f64 {
        if i == 0 { self.target } else { self.sc.leg_levels[i - 1] }
    }

    #[inline]
    fn set_leg_level(&mut self, i: usize, level: f64) {
        if i == 0 {
            self.target = level;
        } else {
            self.sc.leg_levels[i - 1] = level;
        }
    }

    fn leg_works(&self, i: usize) -> bool {
        self.qty != 0.0 && (i + 1 == self.scale.legs || (!self.sc.leg_done[i] && self.sc.leg_qty[i] > 0.0))
    }

    /// The nearest working leg's level, and the leg; the earlier leg at a tie.
    fn next_leg(&self, side: f64) -> (f64, usize) {
        let (mut level, mut leg) = (NAN, 0);
        for i in 0..self.scale.legs {
            let x = self.leg_level(i);
            if !self.leg_works(i) || !x.is_finite() {
                continue;
            }
            if level.is_nan() || if side > 0.0 { x < level } else { x > level } {
                (level, leg) = (x, i);
            }
        }
        (level, leg)
    }

    /// `trade.target`: the level of the first leg still working (the target itself without legs).
    pub(super) fn shown_target(&self) -> f64 {
        if !self.scaling {
            return self.target;
        }
        let last = self.scale.legs - 1;
        self.leg_level((0..last).find(|&i| self.leg_works(i)).unwrap_or(last))
    }

    /// Nothing is left of the position on `side`: a resting add is cancelled (§3.7).
    fn flattened(&mut self, side: f64) {
        if self.rests() && self.sc.entries < self.scale.pyramiding && self.pend == side
            && !planted(Bug::AddKeptAfterExit) {
            self.drop_rest();
        }
        self.sc = ScaleState { pend_x: self.sc.pend_x, pend_levels: self.sc.pend_levels, part_qty: self.sc.part_qty,
                               part_lot: self.sc.part_lot, ..ScaleState::default() };
    }

    /// Close `units` of the position at `px` (before costs), all of it when no more than rounding would be left. The
    /// levels keep acting on a rest.
    pub(super) fn close_units(&mut self, px: f64, reason: f64, units: f64, overflow: &mut Overflow, row: usize) -> bool {
        let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
        let q = if self.qty.abs() - units <= CRUMB * self.qty.abs() { -self.qty } else { -side * units };
        let adverse = self.adverse(px, 0.0, overflow, row);
        let px = self.fill_price(px, -side * adverse, overflow, row);
        if self.tick.is_some() && px.is_nan() {
            return false;
        }
        let left = if q == -self.qty { 0.0 } else { self.qty + q };
        let gross = self.money_move(-q, px);
        let pnl = gross - self.comm(q, px);
        self.cash += pnl;
        let slot = match usize::from(self.exits) {
            0 => Some(5),
            1 => Some(15),
            n if n <= self.scale.legs => Some(O_SCALING + (n - 2) * SLOT),
            _ => None,
        };
        let mut value = pnl;
        if planted(Bug::EntryCommissionOnFirstPart) {
            value -= self.entry_comm;
            self.entry_comm = 0.0;
        }
        if left == 0.0 {
            value -= self.entry_comm;
            if self.financing.is_some() {
                value -= self.fin;
                self.fin = 0.0;
            }
            if self.roll.is_some() {
                value += self.roll_cash;
                self.roll_cash = 0.0;
            }
            if self.dividend {
                value += self.div; // design 0020, phase 4
                self.div = 0.0;
            }
            self.closed_slot = slot;
        } else {
            let part = q.abs() / self.qty.abs();
            if self.roll.is_some() {
                // the part's share of what the rolls so far made
                let share = self.roll_cash * part;
                value += share;
                self.roll_cash -= share;
            }
            if self.dividend {
                let share = self.div * part; // and of the dividends paid so far (design 0020, phase 4)
                value += share;
                self.div -= share;
            }
        }
        if let Some(slot) = slot {
            self.out[slot] = px;
            self.out[slot + 1] = reason;
            self.out[slot + 2] = value;
            let k = if slot == 5 { 0 } else { 1 };
            self.out[if slot > 15 { slot + 3 } else { 19 + k }] = q;
            if self.costbits {
                self.out[if slot > 15 { slot + 4 } else { O_ADVERSE + 1 + k }] = adverse;
            }
        }
        if self.acct.is_some() {
            self.acct_filled();
        }
        self.exits += 1;
        self.t_reason = reason;
        if left != 0.0 {
            self.qty = left;
            return true;
        }
        self.qty = 0.0;
        self.avg = NAN;
        self.entry_comm = 0.0;
        self.flattened(side);
        self.stop = NAN;
        self.target = NAN;
        self.pinned = false;
        self.trail_on = false;
        self.floor = NAN;
        self.best = NAN;
        if self.trade {
            for v in [&mut self.t_bars, &mut self.t_worst, &mut self.r_unit, &mut self.t_stop, &mut self.t_target] {
                *v = NAN;
            }
        }
        true
    }

    /// The legs' fractions and levels, read with the entry or add placed at this close.
    pub(super) fn decide_legs(&mut self, a: &[f64; N_ARGS_MAX]) {
        for i in 0..self.scale.legs - 1 {
            self.sc.pend_x[i] = a[A_SCALING + i];
            self.sc.pend_levels[i] = a[A_SCALING + 2 + i];
        }
    }

    /// Whether a leg after the first that hasn't filled has no level at this close.
    pub(super) fn legs_nan(&self, a: &[f64; N_ARGS_MAX]) -> bool {
        self.scaling && (0..self.scale.legs - 1).any(|i| !self.sc.leg_done[i + 1] && a[A_SCALING + 2 + i].is_nan())
    }

    /// The second and third leg's levels from this close's args, and whether one that hasn't filled is NaN.
    pub(super) fn leg_targets(&self, a: &[f64; N_ARGS_MAX], side: f64, overflow: &mut Overflow, row: usize)
                              -> ([f64; 2], bool) {
        let (mut levels, mut bad) = ([NAN; 2], false);
        if self.scaling {
            for i in 0..self.scale.legs - 1 {
                if !self.sc.leg_done[i + 1] {
                    levels[i] = self.level_avg(self.scale.modes[i], a[A_SCALING + 2 + i], side, target_up(side), overflow,
                                               row);
                    bad = bad || levels[i].is_nan();
                }
            }
        }
        (levels, bad)
    }

    pub(super) fn set_leg_targets(&mut self, levels: [f64; 2]) {
        if self.scaling {
            let n = self.scale.legs - 1;
            self.sc.leg_levels[..n].copy_from_slice(&levels[..n]);
        }
    }

    /// §3.7: at the close after an add, the `from_entry` levels fixed with the first entry are priced again from the
    /// new average.
    pub(super) fn replace_levels(&mut self, overflow: &mut Overflow, row: usize) {
        if planted(Bug::LevelsKeptAfterAdd) {
            return;
        }
        let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
        if self.stop_mode == 2.0 && !self.mgmt.trail {
            let stop = self.level_avg(2.0, self.sc.first[0], side, stop_up(side), overflow, row);
            if !stop.is_nan() {
                self.stop = stop;
            }
        }
        for i in 0..self.scale.legs {
            let mode = if i == 0 { self.target_mode } else { self.scale.modes[i - 1] };
            if mode != 2.0 || self.sc.leg_done[i] || (i == 0 && self.pinned) {
                continue;
            }
            let x = self.level_avg(2.0, self.sc.first[i + 1], side, target_up(side), overflow, row);
            if !x.is_nan() {
                self.set_leg_level(i, x);
            }
        }
    }

    /// The units `part(x)` closes at the next open and their lot: NaN for all of it, 0 for nothing.
    pub(super) fn part_units(&self, x: f64, lot: f64) -> (f64, f64) {
        let lot = if self.sizing { lot } else { NAN };
        if x.is_nan() || x <= 0.0 || self.qty == 0.0 {
            return (0.0, lot);
        }
        if x >= 1.0 {
            return (NAN, lot);
        }
        (self.lots_after(x * self.qty.abs(), lot), lot)
    }

    pub(super) fn takes_parts(&self) -> bool {
        self.scaling && self.scale.part
    }

    pub(super) fn set_part(&mut self, (units, lot): (f64, f64)) {
        self.sc.part_qty = units;
        self.sc.part_lot = lot;
    }

    /// The pending `part()` exit at the open, and the account's check after it.
    pub(super) fn exit_part(&mut self, px: f64, overflow: &mut Overflow, row: usize) {
        let units = self.sc.part_qty;
        if units > 0.0 && self.close_units(px, EXIT, units, overflow, row) && self.acct.is_some() {
            self.post_part(px, overflow, row);
        }
    }

    /// Design 0037, §3.2, after an exit that may leave part of the position: a breach flattens the rest at the same
    /// price.
    fn post_part(&mut self, raw: f64, overflow: &mut Overflow, row: usize) {
        if self.post_fill(raw) != 0.0 && self.qty != 0.0 && !planted(Bug::RestKeptAfterBreach) {
            if self.close_units(raw, ACCOUNT_EXIT, f64::INFINITY, overflow, row) {
                self.account_filled_at(raw);
                self.post_fill(raw);
            } else {
                self.flatten_later();
            }
        }
    }

    /// Design 0038, §4.1 step 0: the old contract's open against the stop and the legs. Returns whether the position was
    /// closed; legs that leave a rest let it roll.
    pub(super) fn scaled_gap(&mut self, old_open: f64, overflow: &mut Overflow, row: usize) -> bool {
        let bar = AcctBar { o: old_open, h: old_open, l: old_open, w_open: NAN, w_bar: NAN };
        let walk = Walk { path: [old_open; 4], seg: 0, start: old_open };
        self.scaled_bar(&bar, walk, true, NAN, NAN, false, overflow, row);
        self.qty == 0.0
    }

    /// The rest of the bar for the position held on it: the brackets, the legs and the resting add that fills at `add`
    /// (NaN: none), in the order the path reaches them, with the account level (`level`) and design 0037's check of the
    /// bar's other order (§3.4). Returns the position held across the bar and the walk taken.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn scaled_bar(&mut self, bar: &AcctBar, walk: Walk, brackets: bool, add: f64, t: f64, level: bool,
                             overflow: &mut Overflow, row: usize) -> (f64, Walk) {
        let alt = if level && self.armed() && self.acct.is_some() { Self::other_walk(bar, &walk) } else { None };
        let Some(alt) = alt else {
            return (self.scaled_walk(bar, &walk, brackets, add, t, level, overflow, row).0, walk);
        };
        let before = self.scaling_state(overflow);
        let (u_open, reached) = self.scaled_walk(bar, &walk, brackets, add, t, level, overflow, row);
        let after = self.scaling_state(overflow);
        self.restore_scaling(&before, overflow);
        let (u_other, other) = self.scaled_walk(bar, &alt, brackets, add, t, level, overflow, row);
        let (amb, use_other) = self.ambiguity(reached, other);
        let taken = if use_other {
            (u_other, alt)
        } else {
            self.restore_scaling(&after, overflow);
            (u_open, walk)
        };
        self.set_ambiguous(amb);
        taken
    }

    /// One order of the bar, event by event: at each point the first of the stop, the nearest leg, the account level and
    /// the add, any exit before the add at one price. Returns (the position held after the open, whether an account rule
    /// was reached). Mirrors `Broker._scaled_walk`.
    #[allow(clippy::too_many_arguments)]
    fn scaled_walk(&mut self, bar: &AcctBar, walk: &Walk, brackets: bool, add: f64, t: f64, level: bool,
                   overflow: &mut Overflow, row: usize) -> (f64, bool) {
        let Walk { path, mut seg, mut start } = *walk;
        let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
        let hi = if path[1] == bar.h { 1 } else { 2 };
        // a position held from the open is never closed by the bar's close alone (`tv_exit_fill`). That holds until an
        // add inside the bar: it can give units to a leg that had none, which the path has passed already
        let mut held = if seg == 0 && start == path[0] { [path[0], path[1], path[2], path[0]] } else { path };
        let mut add_seg = if add.is_nan() { None } else if add == bar.o { Some(0) } else { Some(path_segment(&path, add)) };
        let mut u_open = if start == bar.o && seg == 0 { self.qty } else { 0.0 };
        let mut reached = false;
        while self.qty != 0.0 {
            let (mut fill, mut why, mut k, mut leg, mut lv) = (NAN, 0.0, None, 0, NAN);
            if brackets {
                let (target, next) = self.next_leg(side);
                leg = next;
                if let Some((f, w, at)) = path_exit_at(side, &held, seg, start, self.stop, target, hi) {
                    (fill, why, k) = (f, w, Some(at));
                    lv = if w == TARGET { target } else { self.stop };
                }
            }
            let (mut account, mut rule) = (false, 0.0);
            let armed = level && self.acct.is_some() && self.armed();
            let mut marks = None;
            if armed {
                let (reach, updates) = self.account_event(side, &Walk { path, seg, start }, hi);
                marks = Some(updates);
                if let Some(a) = reach {
                    if k.map_or(true, |k| a.k < k) {
                        account = true;
                    } else if k == Some(a.k) && why == super::STOP {
                        account = if side > 0.0 { a.level > lv } else { a.level < lv };
                    }
                    reached = reached || account || (k == Some(a.k) && (a.k == 0 || a.level == lv));
                    if account {
                        (fill, why, k, rule) = (a.fill, ACCOUNT_EXIT, Some(a.k), a.rule);
                    }
                }
            }
            let mut adds = None;
            if let Some(s) = add_seg {
                if add_first(&path, seg, start, s, add, k, fill) {
                    adds = Some(s);
                    k = Some(if s <= seg && add == start { 0 } else { s + 1 });
                }
            }
            if let Some(updates) = marks {
                self.mark_walk(&Walk { path, seg, start }, k, &updates);
            }
            let Some(at) = k else { break };
            let at_open = seg == 0 && start == bar.o
                && (at == 0 || (if adds.is_some() { add } else { fill }) == bar.o);
            if adds.is_some() {
                add_seg = None;
                if !self.expired && !(self.acct.is_some() && level && self.refuse_entry(t)) {
                    let (s, e) = (self.pend, self.cash);
                    self.open(s, add, NAN, e, overflow, row);
                }
                fill = add;
                if at > 0 && !planted(Bug::HeldFromOpenAfterAdd) {
                    held = path;
                }
            } else if account {
                let done = self.close_units(fill, ACCOUNT_EXIT, f64::INFINITY, overflow, row);
                if done {
                    self.account_filled_at(fill);
                    self.post_fill(fill);
                }
                self.breach(rule);
                if !done {
                    // its ticked price overflows: the breach stands, and the flatten is tried at the next open
                    self.flatten_later();
                    break;
                }
            } else {
                let units = if why == TARGET && leg + 1 < self.scale.legs { self.sc.leg_qty[leg] } else { f64::INFINITY };
                let slot = usize::from(self.exits);
                let done = self.close_units(fill, why, units, overflow, row);
                if done && why == TARGET && slot <= self.scale.legs {
                    self.out[O_SLOT_LEG + slot] = (leg + 1) as f64;
                }
                if done && why == TARGET && self.qty != 0.0 {
                    if planted(Bug::LegFillsTwice) && self.exits == 1 {
                        self.set_leg_level(leg, fill);
                    } else {
                        self.sc.leg_done[leg] = true;
                        self.sc.leg_qty[leg] = 0.0;
                        self.set_leg_level(leg, NAN);
                    }
                }
                if done && self.acct.is_some() {
                    self.post_part(fill, overflow, row);
                }
                if !done {
                    break;
                }
            }
            if at_open {
                u_open = self.qty;
            }
            if at > 0 {
                (seg, start) = (at - 1, fill);
            }
        }
        (u_open, reached)
    }

    /// Design 0039, D4: a resting add waits, as a resting entry does, while a cost is older than `max_age`.
    pub(super) fn stale_add(&mut self) -> bool {
        if self.series.is_none() || !self.stale() {
            return false;
        }
        self.out[O_COST_COUNTS + 2] = 1.0;
        true
    }

    fn scaling_state(&self, overflow: &Overflow) -> Before {
        Before {
            floats: [self.cash, self.qty, self.avg, self.entry_comm, self.fin, self.roll_cash, self.rolls, self.pend,
                     self.pend_limit, self.pend_trigger, self.stop, self.target, self.best, self.trail_d, self.floor,
                     self.t_bars, self.t_worst, self.r_unit, self.t_stop, self.t_target, self.t_reason, self.div, 0.0, 0.0],
            flags: [self.pend_exit, self.pinned, self.trail_on],
            exits: self.exits,
            closed_slot: self.closed_slot,
            ev: self.ev,
            sc: self.sc,
            out: self.out,
            overflow: *overflow,
        }
    }

    fn restore_scaling(&mut self, b: &Before, overflow: &mut Overflow) {
        [self.cash, self.qty, self.avg, self.entry_comm, self.fin, self.roll_cash, self.rolls, self.pend,
         self.pend_limit, self.pend_trigger, self.stop, self.target, self.best, self.trail_d, self.floor, self.t_bars,
         self.t_worst, self.r_unit, self.t_stop, self.t_target, self.t_reason, self.div, _, _] = b.floats;
        [self.pend_exit, self.pinned, self.trail_on] = b.flags;
        self.exits = b.exits;
        self.closed_slot = b.closed_slot;
        self.ev = b.ev;
        self.sc = b.sc;
        self.out = b.out;
        *overflow = b.overflow;
    }

    /// Design 0020: the legs and a pending part in the shares after a split of `q`, back to whole lots.
    pub(super) fn split_scaling(&mut self, q: f64, side: f64, ps: f64, overflow: &mut Overflow, row: usize) {
        for i in 0..self.scale.legs - 1 {
            self.sc.leg_qty[i] = self.lots_after(self.sc.leg_qty[i] * q, self.sc.leg_lot);
            self.sc.leg_levels[i] = self.split_level(self.sc.leg_levels[i], q, target_up(side), overflow, row);
            self.sc.pend_levels[i] = self.split_arg(self.sc.pend_levels[i], self.scale.modes[i], q, target_up(ps),
                                                    overflow, row);
        }
        if !self.sc.part_qty.is_nan() {
            self.sc.part_qty = self.lots_after(self.sc.part_qty * q, self.sc.part_lot);
        }
    }

    /// Design 0038: the second and third leg's levels, held and decided, in the new contract.
    pub(super) fn roll_scaling(&mut self, r: f64, held: bool, side: f64, ps: f64, overflow: &mut Overflow, row: usize) {
        for i in 0..self.scale.legs - 1 {
            if held {
                self.sc.leg_levels[i] = self.roll_level(self.sc.leg_levels[i], r, target_up(side), overflow, row);
            }
            self.sc.pend_levels[i] = self.roll_arg(self.sc.pend_levels[i], self.scale.modes[i], r, target_up(ps),
                                                   overflow, row);
        }
    }

    /// The scaling columns of a bar before its fills (`Broker._scaling_outputs`).
    pub(super) fn scaling_outputs(&mut self) {
        let mut out = [NAN; SCALING_OUTPUTS];
        out[1] = 0.0; // the third and fourth slots' reasons
        out[SLOT + 1] = 0.0;
        self.out[O_SCALING..O_SCALING + SCALING_OUTPUTS].copy_from_slice(&out);
        self.out[O_ENTRIES] = self.sc.entries;
        self.out[O_SLOT_LEG..O_SLOT_LEG + 4].copy_from_slice(&[0.0; 4]);
        self.out[O_MERGED] = 0.0;
    }

    /// The working leg that the price reaches first of those not in `taken`, as `next_leg` takes them (one without a
    /// level last).
    fn next_by_reach(&self, side: f64, taken: &[bool; 3]) -> Option<usize> {
        let mut best: Option<(f64, usize)> = None;
        for i in (0..self.scale.legs).filter(|&i| !taken[i] && self.leg_works(i)) {
            let level = self.leg_level(i);
            let far = if level.is_finite() { side * level } else { f64::INFINITY };
            if best.map_or(true, |(b, _)| far < b) {
                best = Some((far, i));
            }
        }
        best.map(|(_, i)| i)
    }

    /// The scaling state after the bar: the entries, the pending part and the legs still working. Each leg's units are
    /// what it would sell when reached: the legs nearer to the price sell first, and none more than is left.
    pub(super) fn show_scaling(&mut self) {
        self.out[O_ENTRIES] = self.sc.entries;
        self.out[O_EXIT_SIZE] = if self.pend_exit { self.sc.part_qty } else { NAN };
        let n = self.scale.legs;
        if n == 1 {
            return;
        }
        let (mut left, side) = (self.qty.abs(), if self.qty > 0.0 { 1.0 } else { -1.0 });
        let mut taken = [false; 3];
        while let Some(i) = self.next_by_reach(side, &taken) {
            let qty = self.sc.leg_qty[i];
            let units = if i + 1 == n || left < qty { left } else { qty };
            self.out[O_LEG_QTY + i] = units;
            left -= units;
            taken[i] = true;
        }
        for (i, &works) in taken.iter().enumerate().take(n) {
            if !works {
                self.out[O_LEG_QTY + i] = NAN;
            }
            let level = if works { self.leg_level(i) } else { NAN };
            self.out[if i == 0 { 11 } else { O_LEG_LEVEL + i - 1 }] = level;
        }
    }

    /// Snapshots, as `Broker._save_scaling` writes them.
    pub(super) fn save_scaling(&self, w: &mut Writer) {
        let s = &self.sc;
        for v in [s.entries, s.part_qty, s.part_lot, s.leg_lot].into_iter().chain(s.first) {
            w.f64(v);
        }
        for i in 0..self.scale.legs - 1 {
            w.bool(s.leg_done[i]);
            for v in [s.leg_qty[i], s.leg_levels[i], s.pend_x[i], s.pend_levels[i]] {
                w.f64(v);
            }
        }
    }

    pub(super) fn load_scaling(&mut self, r: &mut Reader) -> Result<(), SnapshotError> {
        let legs = self.scale.legs;
        let s = &mut self.sc;
        for v in [&mut s.entries, &mut s.part_qty, &mut s.part_lot, &mut s.leg_lot] {
            *v = r.f64()?;
        }
        for v in &mut s.first {
            *v = r.f64()?;
        }
        for i in 0..legs - 1 {
            s.leg_done[i] = r.bool()?;
            for v in [&mut s.leg_qty[i], &mut s.leg_levels[i], &mut s.pend_x[i], &mut s.pend_levels[i]] {
                *v = r.f64()?;
            }
        }
        let n = s.entries;
        let ok = if self.qty == 0.0 { n == 0.0 } else { (1.0..=self.scale.pyramiding).contains(&n) && n.fract() == 0.0 };
        r.check(ok, "a broker's entries out of range")?;
        r.check(s.leg_qty.iter().all(|q| (0.0..f64::INFINITY).contains(q)), "a broker's leg out of range")?;
        r.check(s.part_qty.is_nan() || (0.0..f64::INFINITY).contains(&s.part_qty), "a broker's part out of range")
    }
}

/// The fixed positions of the block's outputs, in the file's order (`engine_py.scaling_output_names`).
pub(super) fn scaling_positions(legs: usize, costbits: bool, rolls: bool, mut push: impl FnMut(usize)) {
    push(19);
    push(20);
    for i in 0..legs - 1 {
        for k in 0..if costbits { SLOT } else { SLOT - 1 } {
            push(O_SCALING + i * SLOT + k);
        }
    }
    for k in 0..4 {
        push(O_ENTRIES + k);
    }
    if legs > 1 {
        for i in 0..legs {
            push(O_LEG_QTY + i);
        }
        for i in 0..legs - 1 {
            push(O_LEG_LEVEL + i);
        }
        for i in 0..=legs {
            push(O_SLOT_LEG + i);
        }
    }
    if rolls {
        push(O_ROLL_QTY);
    }
}

/// Whether the path reaches the add at `add` on segment `add_seg` before the exit at `fill`, point `k` (`None`: no
/// exit). An exit at the same place comes first.
fn add_first(path: &[f64; 4], seg: usize, start: f64, add_seg: usize, add: f64, k: Option<usize>, fill: f64) -> bool {
    let Some(k) = k else { return true };
    if k == 0 {
        return false;
    }
    if add_seg != k - 1 {
        return add_seg < k - 1;
    }
    if planted(Bug::AddBeforeTheStop) {
        return true;
    }
    let a = if add_seg == seg { start } else { path[add_seg] };
    if path[k] > a { add < fill } else { add > fill }
}
