//! The order layer's broker (#14): one position, TradingView fill rules.
//!
//! A line-for-line mirror of `Broker` in `python/weir/engine_py.py`, which is
//! the specification. Every arithmetic expression keeps the Python order of
//! operations so the two engines agree bit for bit.

use crate::kernels::NAN;

pub const N_OUT: usize = 15;
pub const N_ARGS: usize = 11;
pub const N_PARAMS: usize = 15;

// exit_reason codes
const STOP: f64 = 1.0;
const TARGET: f64 = 2.0;
const EXIT: f64 = 3.0;
const REVERSE: f64 = 4.0;
const CLOSE: f64 = 5.0;

#[derive(Clone, Debug)]
pub struct Broker {
    /// Node indices of: open, high, low, close, entry, exit, stop, target,
    /// limit price, exit on close, break-even trigger.
    pub args: [usize; N_ARGS],
    pub out: [f64; N_OUT],
    // params (see engine_py.py)
    policy: f64,
    size_mode: f64,
    size_value: f64,
    pv: f64,
    adv: f64,
    c_rate: f64,
    c_unit: f64,
    c_order: f64,
    stop_mode: f64,
    target_mode: f64,
    frozen: f64,
    entry_type: f64,
    be_mode: f64,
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

/// TradingView's broker emulator for one bar with an active stop and/or
/// target. Mirrors `tv_exit_fill` in engine_py.py; returns (price, reason).
fn tv_exit_fill(side: f64, o: f64, h: f64, l: f64, stop: f64, target: f64) -> Option<(f64, f64)> {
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
        let high_first = (h - o) < (o - l); // open nearer the high: O -> H -> L -> C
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
        let entry_type = mode(p[12], 1.0, "entry type")?;
        let moc = mode(p[14], 1.0, "market-on-close flag")?;
        if policy != 0.0 && (entry_type != 0.0 || moc != 0.0) {
            return Err("`broker`: limit entries and market-on-close need the 'ignore' policy".into());
        }
        Ok(Broker {
            args: args.try_into().unwrap(),
            out: [NAN; N_OUT],
            policy,
            size_mode: mode(p[1], 3.0, "size mode")?,
            size_value: p[2],
            pv: p[3],
            adv: p[5],
            c_rate: p[6],
            c_unit: p[7],
            c_order: p[8],
            stop_mode: mode(p[9], 2.0, "stop mode")?,
            target_mode: mode(p[10], 2.0, "target mode")?,
            frozen: p[11],
            entry_type,
            be_mode: mode(p[13], 2.0, "break-even mode")?,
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

    #[inline]
    fn level(&self, mode: f64, v: f64, side: f64) -> f64 {
        if mode == 1.0 {
            v
        } else if mode == 2.0 {
            self.avg * (1.0 + side * v)
        } else {
            NAN
        }
    }

    #[inline]
    fn level_at_fill(mode: f64, v: f64, side: f64, px: f64) -> f64 {
        if mode == 1.0 {
            v
        } else if mode == 2.0 {
            px * (1.0 + side * v)
        } else {
            NAN
        }
    }

    #[inline]
    fn comm(&self, q: f64, px: f64) -> f64 {
        let a = q.abs();
        ((a * self.pv) * px) * self.c_rate + a * self.c_unit + self.c_order
    }

    #[inline]
    fn size(&self, side: f64, px: f64) -> f64 {
        let m = self.size_mode;
        if m == 0.0 {
            side * self.size_value
        } else if m == 1.0 {
            side * (self.size_value / (px * self.pv))
        } else if m == 2.0 {
            side * ((self.size_value * self.cash) / (px * self.pv))
        } else {
            let level = Self::level_at_fill(self.stop_mode, self.pend_stop, side, px);
            let dist = (px - level).abs() * self.pv;
            if dist > 0.0 {
                side * (self.size_value / dist)
            } else {
                NAN
            }
        }
    }

    /// Fill the pending entry at `raw` (before costs).
    fn open(&mut self, side: f64, raw: f64) {
        let px = raw + side * self.adv;
        let q = self.size(side, px);
        if !q.is_nan() && q != 0.0 {
            let comm = self.comm(q, px);
            self.cash -= comm;
            self.qty = q;
            self.avg = px;
            self.entry_comm = comm;
            self.pinned = false;
            if self.frozen != 0.0 {
                self.stop = self.level(self.stop_mode, self.pend_stop, side);
                self.target = self.level(self.target_mode, self.pend_target, side);
            }
            self.out[4] = px;
            self.out[12] = q;
        }
        self.pend = 0.0;
        self.pend_limit = NAN;
    }

    fn close(&mut self, px: f64, reason: f64) {
        let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
        let px = px - side * self.adv;
        let gross = (self.qty * self.pv) * (px - self.avg);
        let pnl = gross - self.comm(self.qty, px);
        self.cash += pnl;
        self.out[5] = px;
        self.out[6] = reason;
        self.out[7] = pnl - self.entry_comm;
        self.qty = 0.0;
        self.avg = NAN;
        self.entry_comm = 0.0;
        self.stop = NAN;
        self.target = NAN;
        self.pinned = false;
    }

    /// One bar. `a` holds the args in order; the outputs land in `self.out`.
    pub fn step(&mut self, a: &[f64; N_ARGS]) {
        let [o, h, l, c, entry, exit, stop_in, target_in, limit_in, on_close, be_in] = *a;
        #[rustfmt::skip]
        let out = [self.qty, self.avg, self.cash, NAN, NAN, NAN, 0.0, NAN, self.pend, 0.0, self.stop, self.target,
                   NAN, self.pend_limit, 0.0];
        self.out = out;
        if o.is_nan() || h.is_nan() || l.is_nan() || c.is_nan() {
            self.out[9] = if self.pend_exit { 1.0 } else { 0.0 };
            return;
        }

        // 1. the open, then intrabar
        if self.pend != 0.0 && self.pend_limit.is_nan() {
            let side = self.pend;
            if self.qty != 0.0 {
                self.close(o, REVERSE);
            }
            self.open(side, o);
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
                self.open(side, raw);
            }
        } else if self.pend_exit && self.qty != 0.0 {
            self.close(o, EXIT);
        } else if self.qty != 0.0 {
            let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
            if let Some((fill, why)) = tv_exit_fill(side, o, h, l, self.stop, self.target) {
                self.close(fill, why);
            }
        }
        self.pend_exit = false;

        // 2. the close
        let moc = !on_close.is_nan() && on_close != 0.0;
        if moc && self.qty != 0.0 {
            self.close(c, CLOSE);
        }
        if self.qty != 0.0 && self.frozen == 0.0 {
            let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
            let s_on = self.stop_mode != 0.0;
            let t_on = self.target_mode != 0.0;
            let any_nan = (s_on && stop_in.is_nan()) || (t_on && target_in.is_nan());
            if (s_on || t_on) && !any_nan {
                if s_on {
                    self.stop = self.level(self.stop_mode, stop_in, side);
                }
                if t_on && !self.pinned {
                    self.target = self.level(self.target_mode, target_in, side);
                }
            }
        }
        if self.qty != 0.0 && self.be_mode != 0.0 && !self.pinned {
            let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
            let trigger = self.level(self.be_mode, be_in, side);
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
                if !limit_in.is_nan() {
                    self.pend = side;
                    self.pend_limit = limit_in;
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

        let equity = self.cash + if self.qty != 0.0 { (self.qty * self.pv) * (c - self.avg) } else { 0.0 };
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

#[cfg(test)]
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
    fn limit_and_market_on_close_need_the_ignore_policy() {
        let mut p = [0.0, 0.0, 1.0, 1.0, 10_000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        p[0] = 1.0;
        assert!(Broker::new(&[0; N_ARGS], &p).is_err());
        p[12] = 0.0;
        p[14] = 1.0;
        assert!(Broker::new(&[0; N_ARGS], &p).is_err());
        p[14] = 0.0;
        assert!(Broker::new(&[0; N_ARGS], &p).is_ok());
    }
}
