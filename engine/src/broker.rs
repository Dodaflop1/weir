//! The order layer's broker (#14): one position, TradingView fill rules.
//!
//! A line-for-line mirror of `Broker` in `python/weir/engine_py.py`, which is
//! the specification. Every arithmetic expression keeps the Python order of
//! operations so the two engines agree bit for bit.
//!
//! On the tick path (design 0006, §4.2): no `unwrap`, `expect`, `panic!` or
//! `unreachable!` (denied below); indexing is in range by construction (the
//! parser's checks, noted where it matters).
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable)]

use crate::cs::{planted, Bug};
use crate::kernels::{Overflow, TickScale, NAN, MAX_TICKS};
use crate::snapshot::{Reader, SnapshotError, Writer};

/// The width of `Broker::out`: a broker with two exit slots (design 0016)
/// writes all 18, every other broker the first 15 (`Broker::n_out`).
pub const N_OUT: usize = 18;
/// The outputs of a broker that can't exit twice in a bar.
pub const N_OUT_ONE_EXIT: usize = 15;
pub const N_ARGS: usize = 11;
pub const N_PARAMS: usize = 15;

// exit_reason codes
const STOP: f64 = 1.0;
const TARGET: f64 = 2.0;
const EXIT: f64 = 3.0;
const REVERSE: f64 = 4.0;
const CLOSE: f64 = 5.0;

/// The first IR version whose brokers may have two exit slots: the "reverse"
/// policy with a market-on-close argument (design 0016, D7).
pub(crate) const TWO_EXITS_VERSION: u32 = 10;

#[derive(Clone, Debug)]
pub struct Broker {
    /// Node indices of: open, high, low, close, entry, exit, stop, target,
    /// limit price, exit on close, break-even trigger.
    pub args: [usize; N_ARGS],
    pub out: [f64; N_OUT],
    /// The "reverse" policy with a market-on-close argument: 18 outputs, a
    /// second exit slot in `out[15..18]` (design 0016, D3).
    two_exits: bool,
    /// Exits filled in the current step (0, 1 or 2): picks the slot (§3.1).
    exits: u8,
    // params (see engine_py.py)
    policy: f64,
    size_mode: f64,
    size_value: f64,
    pv: f64,
    adv: f64,
    comm: Commission,
    stop_mode: f64,
    target_mode: f64,
    frozen: f64,
    entry_type: f64,
    be_mode: f64,
    tick: Option<TickScale>,
    // state
    cash: f64,
    qty: f64,
    avg: f64,
    entry_comm: f64,
    pend: f64,
    pend_limit: f64,
    pend_exit: bool,
    pend_stop: f64,
    pend_target: f64,
    stop: f64,
    target: f64,
    pinned: bool,
}

/// A tick count as an integer, as Python's `int(x)` for the values the
/// engine is given (whole numbers within ±2^53), and saturating beyond `i64`
/// (NaN is 0). Held in an `i128`, so differences of two never overflow, for
/// any input bits.
#[inline]
fn ticks(x: f64) -> i128 {
    i128::from(x as i64)
}

/// A fill's price: `raw` moved by `offset` against the trader. On a tick grid
/// both are tick counts and the sum is checked against ±2^53 (NaN and one
/// overflow counted beyond it); otherwise a float sum. Shared by the broker
/// and the portfolio (design 0015, §5.2).
#[inline]
pub(crate) fn fill_price(raw: f64, offset: f64, ticked: bool, overflow: &mut Overflow, row: usize) -> f64 {
    if ticked {
        overflow.checked(raw as i64 as i128 + offset as i64 as i128, row)
    } else {
        raw + offset
    }
}

/// 0014's commission rates: a fraction of the notional, an amount per unit
/// and one per order.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Commission {
    pub rate: f64,
    pub unit: f64,
    pub order: f64,
}

impl Commission {
    /// The commission on `q` units (either sign) of point value `pv` filled at
    /// `price` (a price, not ticks): `((|q| * pv) * price) * rate + |q| * unit
    /// + order`, in that order of operations (the Python engine's).
    #[inline]
    pub(crate) fn on(&self, q: f64, pv: f64, price: f64) -> f64 {
        let a = q.abs();
        ((a * pv) * price) * self.rate + a * self.unit + self.order
    }
}

/// The NaN-bar rule of the #14 broker: a bar with a NaN price is skipped (no
/// fills, no decisions). The portfolio applies it to the open and the close.
#[inline]
pub(crate) fn any_nan(prices: &[f64]) -> bool {
    prices.iter().any(|p| p.is_nan())
}

/// TradingView's broker emulator for one bar with an active stop and/or
/// target. Mirrors `tv_exit_fill` in engine_py.py; returns (price, reason).
fn tv_exit_fill(side: f64, o: f64, h: f64, l: f64, stop: f64, target: f64, ticked: bool) -> Option<(f64, f64)> {
    let has_s = stop.is_finite();
    let has_t = target.is_finite();
    let (hit_s, hit_t);
    if side > 0.0 {
        if has_s && o <= stop {
            return Some((o, STOP));
        }
        if has_t && o >= target {
            return Some((o, TARGET));
        }
        hit_s = has_s && l <= stop;
        hit_t = has_t && h >= target;
    } else {
        if has_s && o >= stop {
            return Some((o, STOP));
        }
        if has_t && o <= target {
            return Some((o, TARGET));
        }
        hit_s = has_s && h >= stop;
        hit_t = has_t && l <= target;
    }
    if hit_s && hit_t {
        let high_first = if ticked {
            ticks(h) - ticks(o) < ticks(o) - ticks(l)
        } else {
            (h - o) < (o - l)
        };
        return Some(if (side > 0.0) == high_first { (target, TARGET) } else { (stop, STOP) });
    }
    if hit_s {
        return Some((stop, STOP));
    }
    if hit_t {
        return Some((target, TARGET));
    }
    None
}

impl Broker {
    pub fn new(args: &[usize], p: &[f64]) -> Result<Broker, String> {
        Self::with_ticks(args, p, None)
    }

    pub(crate) fn with_ticks(args: &[usize], p: &[f64], tick: Option<TickScale>) -> Result<Broker, String> {
        if args.len() != N_ARGS || p.len() != N_PARAMS {
            return Err(format!("`broker` takes {N_ARGS} args and {N_PARAMS} params"));
        }
        let mode = |v: f64, hi: f64, what: &str| -> Result<f64, String> {
            if v >= 0.0 && v <= hi && v.fract() == 0.0 {
                Ok(v)
            } else {
                Err(format!("`broker`: invalid {what} {v}"))
            }
        };
        let policy = mode(p[0], 1.0, "policy")?;
        let level_mode = if tick.is_some() { 3.0 } else { 2.0 };
        let entry_type = mode(p[12], level_mode - 1.0, "entry type")?;
        let moc = mode(p[14], 1.0, "market-on-close flag")?;
        if policy != 0.0 && entry_type != 0.0 {
            // design 0016, §3.4: refused in every IR version
            return Err("`broker`: a reversing limit entry is not supported: use the 'ignore' policy, \
                        or a market entry".into());
        }
        if tick.is_some() && !(p[5].abs() <= MAX_TICKS as f64 && p[5].fract() == 0.0) {
            return Err("`broker`: costs must be whole ticks within ±2^53".into());
        }
        let Ok(args) = <[usize; N_ARGS]>::try_from(args) else {
            return Err(format!("`broker` takes {N_ARGS} args"));
        };
        Ok(Broker {
            args,
            out: [NAN; N_OUT],
            two_exits: policy == 1.0 && moc == 1.0,
            exits: 0,
            policy,
            size_mode: mode(p[1], 3.0, "size mode")?,
            size_value: p[2],
            pv: p[3],
            adv: p[5],
            comm: Commission { rate: p[6], unit: p[7], order: p[8] },
            stop_mode: mode(p[9], level_mode, "stop mode")?,
            target_mode: mode(p[10], level_mode, "target mode")?,
            frozen: p[11],
            entry_type,
            be_mode: mode(p[13], level_mode, "break-even mode")?,
            tick,
            cash: p[4],
            qty: 0.0,
            avg: NAN,
            entry_comm: 0.0,
            pend: 0.0,
            pend_limit: NAN,
            pend_exit: false,
            pend_stop: NAN,
            pend_target: NAN,
            stop: NAN,
            target: NAN,
            pinned: false,
        })
    }

    /// Its output count: 18 with two exit slots, else 15 (design 0016, D3).
    #[inline]
    pub(crate) fn n_out(&self) -> usize {
        if self.two_exits { N_OUT } else { N_OUT_ONE_EXIT }
    }

    /// Refuse a two-exit broker in a file older than IR 10: no engine before
    /// design 0016 loaded one, so such a file can't have been written by Weir.
    pub(crate) fn check_version(&self, version: u32) -> Result<(), String> {
        if self.two_exits && version < TWO_EXITS_VERSION {
            return Err(format!("`broker`: a reversing broker with a market-on-close argument (two exits per \
                                bar) needs IR {TWO_EXITS_VERSION} or later (this file is IR {version})"));
        }
        Ok(())
    }

    #[inline]
    fn price(&self, px: f64) -> f64 {
        match &self.tick {
            Some(tick) if !px.is_nan() => tick.ticks_to_price(ticks(px)),
            _ => px,
        }
    }

    /// A float level to ticks: `up` for a level reached by a rise (a buy
    /// stop, a sell limit), else down (`TickScale::level_to_ticks`).
    #[inline]
    fn round_level(&self, px: f64, up: bool, overflow: &mut Overflow, row: usize) -> f64 {
        self.tick.as_ref().map_or(px, |tick| tick.level_to_ticks(px, up, overflow, row))
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn level(&self, mode: f64, v: f64, side: f64, px: f64, up: bool, overflow: &mut Overflow, row: usize) -> f64 {
        if mode == 3.0 {
            v
        } else if mode == 1.0 {
            self.round_level(v, up, overflow, row)
        } else if mode == 2.0 {
            self.round_level(self.price(px) * (1.0 + side * v), up, overflow, row)
        } else {
            NAN
        }
    }

    #[inline]
    fn fill_price(&self, raw: f64, offset: f64, overflow: &mut Overflow, row: usize) -> f64 {
        fill_price(raw, offset, self.tick.is_some(), overflow, row)
    }

    #[inline]
    fn money_move(&self, q: f64, px: f64) -> f64 {
        let weight = q * self.pv;
        match &self.tick {
            Some(tick) => tick.money_move(weight, ticks(px) - ticks(self.avg)),
            None => weight * (px - self.avg),
        }
    }

    #[inline]
    fn comm(&self, q: f64, px: f64) -> f64 {
        self.comm.on(q, self.pv, self.price(px))
    }

    #[inline]
    fn size(&self, side: f64, px: f64, stop: f64) -> f64 {
        let m = self.size_mode;
        if m == 0.0 {
            side * self.size_value
        } else if m == 1.0 || m == 2.0 {
            let value = if m == 1.0 { self.size_value } else { self.size_value * self.cash };
            let denom = self.price(px) * self.pv;
            if self.tick.is_some() && denom == 0.0 { NAN } else { side * (value / denom) }
        } else {
            let distance = match &self.tick {
                Some(tick) if !stop.is_nan() => tick.ticks_to_price((ticks(px) - ticks(stop)).abs()),
                _ => (px - stop).abs(),
            };
            let dist = distance * self.pv;
            if dist > 0.0 {
                side * (self.size_value / dist)
            } else {
                NAN
            }
        }
    }

    /// Fill the pending entry at `raw` (before costs).
    fn open(&mut self, side: f64, raw: f64, overflow: &mut Overflow, row: usize) {
        let px = self.fill_price(raw, side * self.adv, overflow, row);
        let valid = self.tick.is_none() || !px.is_nan();
        let stop = if valid && self.size_mode == 3.0 {
            self.level(self.stop_mode, self.pend_stop, side, px, stop_up(side), overflow, row)
        } else {
            NAN
        };
        let q = if valid { self.size(side, px, stop) } else { NAN };
        if !q.is_nan() && q != 0.0 {
            let comm = self.comm(q, px);
            self.cash -= comm;
            self.qty = q;
            self.avg = px;
            self.entry_comm = comm;
            self.pinned = false;
            if self.frozen != 0.0 {
                self.stop = if self.size_mode == 3.0 { stop } else {
                    self.level(self.stop_mode, self.pend_stop, side, px, stop_up(side), overflow, row)
                };
                self.target = self.level(self.target_mode, self.pend_target, side, px, target_up(side), overflow, row);
            }
            self.out[4] = px;
            self.out[12] = q;
        }
        self.pend = 0.0;
        self.pend_limit = NAN;
    }

    fn close(&mut self, px: f64, reason: f64, overflow: &mut Overflow, row: usize) -> bool {
        let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
        let raw = px;
        let px = self.fill_price(raw, -side * self.adv, overflow, row);
        if self.tick.is_some() && px.is_nan() {
            return false;
        }
        let gross = self.money_move(self.qty, px);
        let pnl = if planted(Bug::ReversalChargedNewEntry) && reason == REVERSE {
            // the new entry's commission, as if it filled first
            let new_px = self.fill_price(raw, self.pend * self.adv, overflow, row);
            gross - self.comm(self.size(self.pend, new_px, NAN), new_px)
        } else {
            gross - self.comm(self.qty, px)
        };
        self.cash += pnl;
        // the first empty slot (design 0016, §3.1); `exits` is 1 at most here
        // on a 15-output broker (§1.1), so its slot 2 is never written
        let slot = if self.exits == 0 || planted(Bug::SecondExitOverSlot1) { 5 } else { 15 };
        self.out[slot] = px;
        self.out[slot + 1] = reason;
        self.out[slot + 2] = pnl - self.entry_comm;
        self.exits += 1;
        self.qty = 0.0;
        self.avg = NAN;
        self.entry_comm = 0.0;
        self.stop = NAN;
        self.target = NAN;
        self.pinned = false;
        true
    }

    /// Its position, cash, pending orders and brackets: everything a bar
    /// changes but `out`, which each bar rewrites before reading it.
    pub(crate) fn save(&self, w: &mut Writer) {
        for v in [self.cash, self.qty, self.avg, self.entry_comm, self.pend, self.pend_limit, self.pend_stop,
                  self.pend_target, self.stop, self.target] {
            w.f64(v);
        }
        w.bool(self.pend_exit);
        w.bool(self.pinned);
    }

    pub(crate) fn load(&mut self, r: &mut Reader) -> Result<(), SnapshotError> {
        for v in [&mut self.cash, &mut self.qty, &mut self.avg, &mut self.entry_comm, &mut self.pend,
                  &mut self.pend_limit, &mut self.pend_stop, &mut self.pend_target, &mut self.stop, &mut self.target] {
            *v = r.f64()?;
        }
        self.pend_exit = r.bool()?;
        self.pinned = r.bool()?;
        Ok(())
    }

    /// One bar without fixed-point overflow tracking (tests only).
    #[cfg(test)]
    pub fn step(&mut self, a: &[f64; N_ARGS]) {
        self.step_with_overflow(a, &mut Overflow::default(), 0);
    }

    pub(crate) fn step_with_overflow(&mut self, a: &[f64; N_ARGS], overflow: &mut Overflow, row: usize) {
        let [o, h, l, c, entry, exit, stop_in, target_in, limit_in, on_close, be_in] = *a;
        #[rustfmt::skip]
        let out = [self.qty, self.avg, self.cash, NAN, NAN, NAN, 0.0, NAN, self.pend, 0.0, self.stop, self.target,
                   NAN, self.pend_limit, 0.0, NAN, 0.0, NAN];
        self.out = out;
        self.exits = 0;
        if any_nan(&[o, h, l, c]) {
            self.out[9] = if self.pend_exit { 1.0 } else { 0.0 };
            return;
        }

        // 1. the open, then intrabar
        if self.pend != 0.0 && self.pend_limit.is_nan() {
            let side = self.pend;
            if self.qty == 0.0 || self.close(o, REVERSE, overflow, row) {
                self.open(side, o, overflow, row);
            } else {
                self.pend = 0.0;
            }
        } else if self.pend != 0.0 && self.qty == 0.0 {
            // a resting limit entry
            let (side, lim) = (self.pend, self.pend_limit);
            let raw = if side > 0.0 {
                if o <= lim { o } else if l <= lim { lim } else { NAN }
            } else if o >= lim {
                o
            } else if h >= lim {
                lim
            } else {
                NAN
            };
            if !raw.is_nan() {
                self.open(side, raw, overflow, row);
            }
        } else if self.pend_exit && self.qty != 0.0 {
            self.close(o, EXIT, overflow, row);
        } else if self.qty != 0.0 {
            let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
            if let Some((fill, why)) = tv_exit_fill(side, o, h, l, self.stop, self.target, self.tick.is_some()) {
                self.close(fill, why, overflow, row);
            }
        }
        self.pend_exit = false;

        // 2. the close
        let moc = !on_close.is_nan() && on_close != 0.0;
        if moc && self.qty != 0.0 && !(planted(Bug::CloseSkippedAfterReversal) && self.exits == 1) {
            self.close(c, CLOSE, overflow, row);
        }
        if self.qty != 0.0 && self.frozen == 0.0 {
            let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
            let s_on = self.stop_mode != 0.0;
            let t_on = self.target_mode != 0.0;
            let any_nan = (s_on && stop_in.is_nan()) || (t_on && target_in.is_nan());
            if (s_on || t_on) && !any_nan {
                let stop = self.level(self.stop_mode, stop_in, side, self.avg, stop_up(side), overflow, row);
                let target = if !self.pinned {
                    self.level(self.target_mode, target_in, side, self.avg, target_up(side), overflow, row)
                } else {
                    self.target
                };
                let invalid = (s_on && stop.is_nan()) || (t_on && !self.pinned && target.is_nan());
                if self.tick.is_none() || !invalid {
                    if s_on {
                        self.stop = stop;
                    }
                    if t_on && !self.pinned {
                        self.target = target;
                    }
                }
            }
        }
        if self.qty != 0.0 && self.be_mode != 0.0 && !self.pinned {
            let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
            // reached by a fall for a long
            let trigger = self.level(self.be_mode, be_in, side, self.avg, stop_up(side), overflow, row);
            if if side > 0.0 { l < trigger } else { h > trigger } {
                // false for a NaN trigger
                self.target = self.avg;
                self.pinned = true;
            }
        }
        if !entry.is_nan() && entry != 0.0 {
            let side = if entry > 0.0 { 1.0 } else { -1.0 };
            let held = if self.qty == 0.0 { 0.0 } else if self.qty > 0.0 { 1.0 } else { -1.0 };
            if self.entry_type != 0.0 {
                // a limit rests even while in a position, and fills once flat
                // a buy limit is reached by a fall, a sell limit by a rise
                let lim = if self.entry_type == 2.0 {
                    limit_in
                } else {
                    self.round_level(limit_in, stop_up(side), overflow, row)
                };
                if !lim.is_nan() {
                    self.pend = side;
                    self.pend_limit = lim;
                    self.pend_stop = stop_in;
                    self.pend_target = target_in;
                }
            } else if held == 0.0 || (self.policy == 1.0 && held != side) {
                self.pend = side;
                self.pend_stop = stop_in;
                self.pend_target = target_in;
            }
        }
        let market_entry = self.pend != 0.0 && self.pend_limit.is_nan();
        if !market_entry && self.qty != 0.0 && !exit.is_nan() && exit != 0.0 {
            self.pend_exit = true;
        }

        let equity = self.cash + if self.qty != 0.0 { self.money_move(self.qty, c) } else { 0.0 };
        self.out[0] = self.qty;
        self.out[1] = self.avg;
        self.out[2] = self.cash;
        self.out[3] = equity;
        self.out[8] = self.pend;
        self.out[9] = if self.pend_exit { 1.0 } else { 0.0 };
        self.out[10] = self.stop;
        self.out[11] = self.target;
        self.out[13] = self.pend_limit;
        self.out[14] = if moc { 1.0 } else { 0.0 };
    }
}

// Which way each level rounds, for a position or entry on `side`: the way price
// must move to reach it. A long's stop (a sell stop), break-even trigger and
// entry limit (a buy limit) are reached by a fall; its target (a sell limit) by
// a rise. A short's are the mirror image.
#[inline]
fn stop_up(side: f64) -> bool {
    side < 0.0
}

#[inline]
fn target_up(side: f64) -> bool {
    side > 0.0
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable)]
mod tests {
    use super::*;

    /// units(1), no costs, a limit entry (`entry_type` 1), a relative target
    /// and break-even trigger (mode 2), and the market-on-close flag.
    fn limit_broker() -> Broker {
        let p = [0.0, 0.0, 1.0, 1.0, 10_000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 1.0, 2.0, 1.0];
        Broker::new(&[0; N_ARGS], &p).unwrap()
    }

    fn bar(b: &mut Broker, ohlc: [f64; 4], entry: f64, limit: f64, moc: f64) -> [f64; N_OUT] {
        let [o, h, l, c] = ohlc;
        b.step(&[o, h, l, c, entry, 0.0, NAN, 0.01, limit, moc, -0.005]);
        b.out
    }

    #[test]
    fn limit_entry_rests_then_fills_at_the_limit_or_the_open() {
        let mut b = limit_broker();
        assert_eq!(bar(&mut b, [100.0, 101.0, 98.0, 100.0], 1.0, 99.0, 0.0)[13], 99.0); // not on its own bar
        assert!(bar(&mut b, [100.0, 100.5, 99.5, 100.0], 0.0, NAN, 0.0)[4].is_nan());
        assert_eq!(bar(&mut b, [99.5, 100.0, 98.5, 99.0], 0.0, NAN, 0.0)[4], 99.0); // touched
        let mut g = limit_broker();
        bar(&mut g, [100.0, 101.0, 99.5, 100.0], 1.0, 99.0, 0.0);
        assert_eq!(bar(&mut g, [97.0, 98.0, 96.0, 97.5], 0.0, NAN, 0.0)[4], 97.0); // gap: the open
    }

    #[test]
    fn market_on_close_and_break_even() {
        let mut b = limit_broker();
        bar(&mut b, [100.0, 101.0, 99.5, 100.0], 1.0, 99.0, 0.0);
        let out = bar(&mut b, [99.5, 100.0, 98.0, 99.5], 0.0, NAN, 1.0); // fills at 99, out at the close
        assert_eq!((out[4], out[5], out[6], out[7], out[0]), (99.0, 99.5, CLOSE, 0.5, 0.0));
        let mut e = limit_broker();
        bar(&mut e, [100.0, 101.0, 99.5, 100.0], 1.0, 99.0, 0.0);
        let out = bar(&mut e, [99.5, 99.6, 98.4, 98.6], 0.0, NAN, 0.0); // 98.4 < 99 * 0.995: break-even
        assert_eq!(out[11], 99.0);
        let out = bar(&mut e, [98.6, 99.2, 98.5, 99.0], 0.0, NAN, 0.0);
        assert_eq!((out[5], out[6]), (99.0, TARGET));
    }

    #[test]
    fn levels_round_the_way_price_must_move_to_reach_them() {
        // TradingView's broker at tick 0.01 (design 0002, D7): (asked, up, ticks)
        let cent = TickScale::new(1, 100).unwrap();
        let mut overflow = Overflow::default();
        for (asked, up, ticks) in [
            (718.755, true, 71876.0),       // buy stop, a tie
            (718.845, true, 71885.0),       // buy stop, a tie
            (26247.763, true, 2624777.0),   // buy stop
            (718.645, false, 71864.0),      // buy limit, a tie
            (718.843, true, 71885.0),       // sell limit
            (718.647, false, 71864.0),      // sell stop
            (100.22999999999999, false, 10023.0), // float noise below the grid: snapped, not floored
            (106.47000000000001, true, 10647.0),  // float noise above the grid: snapped, not ceiled
            (-718.645, true, -71864.0),
            (-718.645, false, -71865.0),
        ] {
            assert_eq!(cent.level_to_ticks(asked, up, &mut overflow, 0), ticks, "{asked} up={up}");
        }
        assert!(cent.level_to_ticks(NAN, true, &mut overflow, 0).is_nan());
        assert_eq!(overflow.count, 0);
        assert!(cent.level_to_ticks(1e300, true, &mut overflow, 0).is_nan());
        assert_eq!(overflow.count, 1);
    }

    #[test]
    fn extreme_tick_counts_do_not_overflow() {
        // on a tick grid, a raw stop level (mode 3) and the close are tick
        // counts fed as given: any bits must not overflow the integer maths
        // (design 0006, D6; in a debug build an overflow is a panic)
        let p = [0.0, 3.0, 1.0, 1.0, 10_000.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        for extreme in [-1e300, 1e300, f64::MIN, f64::MAX, -9.3e18, 9.3e18] {
            let mut b = Broker::with_ticks(&[0; N_ARGS], &p, TickScale::new(1, 100)).unwrap();
            let bar = |b: &mut Broker, px: f64, entry: f64, stop: f64| {
                b.step(&[px, px, px, px, entry, 0.0, stop, NAN, NAN, 0.0, NAN]);
                b.out
            };
            bar(&mut b, -100.0, 1.0, extreme); // enter long, risk sized against the stop
            bar(&mut b, -100.0, 0.0, extreme);
            let out = bar(&mut b, extreme, 0.0, extreme); // marked to an extreme close
            assert!(!out[3].is_nan() || out[0] == 0.0, "{extreme}: {out:?}");
        }
    }

    #[test]
    fn a_reversing_limit_entry_is_refused_and_reverse_with_market_on_close_has_two_slots() {
        // design 0016: a reversing limit entry is refused in every IR version (§3.4) ...
        let mut p = [0.0, 0.0, 1.0, 1.0, 10_000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        p[0] = 1.0;
        let e = Broker::new(&[0; N_ARGS], &p).unwrap_err();
        assert!(e.contains("reversing limit entry"), "{e}");
        // ... and "reverse" with a market-on-close argument has a second exit slot, from IR 10 (D3, D7)
        p[12] = 0.0;
        p[14] = 1.0;
        let b = Broker::new(&[0; N_ARGS], &p).unwrap();
        assert_eq!(b.n_out(), 18);
        assert!(b.check_version(TWO_EXITS_VERSION).is_ok());
        let e = b.check_version(TWO_EXITS_VERSION - 1).unwrap_err();
        assert!(e.contains("needs IR 10 or later (this file is IR 9)"), "{e}");
        for (policy, moc) in [(1.0, 0.0), (0.0, 1.0), (0.0, 0.0)] {
            p[0] = policy;
            p[14] = moc;
            let b = Broker::new(&[0; N_ARGS], &p).unwrap();
            assert_eq!(b.n_out(), N_OUT_ONE_EXIT);
            assert!(b.check_version(1).is_ok());
        }
    }

    /// `tests/test_two_exits.py`'s hand case: units(3), commission 0.07% +
    /// 0.013 per unit + 0.7 per order, slippage 0.03, the "reverse" policy and
    /// a market-on-close argument.
    fn flip_on_close() -> Broker {
        let p = [1.0, 0.0, 3.0, 1.0, 10_000.0, 0.03, 0.07 / 100.0, 0.013, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        Broker::new(&[0; N_ARGS], &p).unwrap()
    }

    #[test]
    fn a_reversal_then_a_market_on_close_fills_both_slots() {
        // (open, high, low, close, entry, on_close): long at bar 1's open, reversed at bar 2's open and the
        // short closed at bar 2's close
        let rows = [[100.1, 100.9, 99.7, 100.3, 1.0, 0.0], [100.37, 101.9, 100.2, 101.71, -1.0, 0.0],
                    [101.21, 101.5, 98.6, 98.83, 0.0, 1.0], [99.0, 99.5, 98.5, 99.2, 0.0, 0.0]];
        let mut b = flip_on_close();
        let mut outs = Vec::new();
        for [o, h, l, c, entry, moc] in rows {
            b.step(&[o, h, l, c, entry, 0.0, NAN, NAN, NAN, moc, NAN]);
            outs.push(b.out);
        }
        // design 0016, §3.1's arithmetic, written out
        let (a, q, cap) = (0.03, 3.0, 10_000.0);
        let comm = |px: f64| ((q * 1.0) * px) * (0.07 / 100.0) + q * 0.013 + 0.7;
        let e1 = rows[1][0] + a;
        let cash1 = cap - comm(e1);
        let x1 = rows[2][0] - a;
        let pnl1 = (q * 1.0) * (x1 - e1) - comm(x1);
        let e2 = rows[2][0] - a;
        let x2 = rows[2][3] + a;
        let pnl2 = (-q * 1.0) * (x2 - e2) - comm(x2);
        let cash2 = ((cash1 + pnl1) - comm(e2)) + pnl2;
        assert_eq!(outs[1][2], cash1);
        let o = outs[2];
        assert_eq!((o[5], o[6], o[7]), (x1, REVERSE, pnl1 - comm(e1)));
        assert_eq!((o[4], o[12]), (e2, -3.0));
        assert_eq!((o[15], o[16], o[17]), (x2, CLOSE, pnl2 - comm(e2)));
        assert_eq!((o[0], o[2], o[3]), (0.0, cash2, cash2));
        for (t, o) in outs.iter().enumerate().filter(|(t, _)| *t != 2) {
            assert!(o[15].is_nan() && o[16] == 0.0 && o[17].is_nan(), "bar {t}: {o:?}");
        }
    }

    // ---------------------------------------------------------- planted bugs (design 0016, §6)

    /// `tests/golden/v10_reverse_on_close`: Python's bits through both schedules.
    fn single_golden_mismatch() -> Option<String> {
        let dir = crate::panel_tests::golden_dir();
        let program = crate::Program::load(dir.join("v10_reverse_on_close.weir-ir")).unwrap();
        let text = std::fs::read_to_string(dir.join("v10_reverse_on_close.golden")).unwrap();
        let hex = |s: &str| f64::from_bits(u64::from_str_radix(s, 16).unwrap());
        let (mut cols, mut want): (Vec<Vec<f64>>, Vec<Vec<f64>>) = (vec![Vec::new(); 6], Vec::new());
        for line in text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
            let (ins, outs) = line.split_once("->").unwrap();
            for (c, v) in cols.iter_mut().zip(ins.split_whitespace()) {
                c.push(hex(v));
            }
            want.push(outs.split_whitespace().map(hex).collect());
        }
        let (t, k) = (want.len(), program.outputs().len());
        let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        let mut batch = vec![0.0; t * k];
        program.backtest(&refs, &mut batch).unwrap();
        let mut stream = program.stream();
        let mut live = vec![0.0; k];
        for (r, row) in want.iter().enumerate() {
            let ins: Vec<f64> = cols.iter().map(|c| c[r]).collect();
            stream.update_into(&ins, &mut live).unwrap();
            for (j, &w) in row.iter().enumerate() {
                let got = [batch[j * t + r], live[j]];
                if !got.iter().all(|&g| crate::panel_tests::same(g, w)) {
                    return Some(format!("v10_reverse_on_close: output {j} at row {r}: {got:?} != {w}"));
                }
            }
        }
        None
    }

    /// Both two-exit goldens: one instrument, and the panel among the panel goldens.
    fn two_exit_goldens_mismatch() -> Option<String> {
        single_golden_mismatch().or_else(crate::panel_tests::check_goldens)
    }

    #[test]
    fn planted_second_exit_over_slot_1_is_caught() {
        crate::panel_tests::assert_caught(Bug::SecondExitOverSlot1, two_exit_goldens_mismatch);
        crate::panel_tests::assert_caught(Bug::SecondExitOverSlot1, single_golden_mismatch);
    }

    #[test]
    fn planted_close_skipped_after_a_reversal_is_caught() {
        crate::panel_tests::assert_caught(Bug::CloseSkippedAfterReversal, single_golden_mismatch);
        crate::panel_tests::assert_caught(Bug::CloseSkippedAfterReversal, crate::panel_tests::check_goldens);
    }

    #[test]
    fn planted_reversal_charged_the_new_entrys_commission_is_caught() {
        crate::panel_tests::assert_caught(Bug::ReversalChargedNewEntry, single_golden_mismatch);
        crate::panel_tests::assert_caught(Bug::ReversalChargedNewEntry, crate::panel_tests::check_goldens);
    }
}
