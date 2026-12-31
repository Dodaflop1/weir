//! The portfolio broker (design 0015): target weights per instrument, one
//! shared cash account, as one cross-lane node, `portfolio`.
//!
//! A line-for-line mirror of `Portfolio` in `python/weir/engine_py.py`, which
//! is the specification. Every arithmetic expression keeps the Python order
//! of operations, and every cross-lane sum runs in lane order with Neumaier
//! compensation, so the two engines agree bit for bit (D11).
//!
//! [`portfolio_row`] is the one row function both schedules run (§5.1): the
//! batch schedule (`panel::run`, and `batch.rs` for one instrument) calls it
//! row by row over the grid, and the row schedule (`panel::Rows`, and
//! `stream.rs` for one instrument) calls it once per cross-section. That one
//! function is the argument for backtest == live; the tests check the bits.
//!
//! Each row, as the Python kernel documents it:
//!
//! 1. At the open (`fills="tradingview"`): a liquidation flagged at the
//!    previous close closes every position; otherwise the pending orders
//!    fill, every sell (lane order), then every buy (lane order), at
//!    `open ± adv`. A lane with an order that isn't tradable loses it
//!    (`missed`). In a cash account the buys are scaled by one factor when
//!    the cash after the sells can't pay for them (W0906).
//! 2. A delisting lane holding units closes at the close (`delist_*`).
//! 3. Each present lane with a non-NaN close marks to it; the equity is the
//!    cash plus the lanes' `units * mark`.
//! 4. Borrow interest on short notional and negative cash, if any.
//! 5. With `fills="close"` a pending liquidation closes everything here;
//!    else, if `rebalance` is true in any present lane, the decision: weights
//!    clipped, capped and buffered, absent lanes held aside, the equity after
//!    costs solved for ([`solve_equity`]), and the orders, which wait for the
//!    next open or fill at this close.
//! 6. Equity at or below zero flags a liquidation and stops the portfolio.
//!
//! **State.** Per lane `units`, `mark`, `pending`, `pend_comm` and `missed`,
//! and scratch for the decision and the fills; they grow only in
//! [`Portfolio::add_lanes`] (a listing). Nothing allocates per row. A lane
//! holding nothing is skipped in every sum, so lanes that haven't listed yet
//! change no bits.
//!
//! On the tick path (design 0006, §4.2): no `unwrap`, `expect`, `panic!` or
//! `unreachable!` (denied below); every index is below the lane count, which
//! the callers size the argument and output slices with.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable)]

use crate::broker::{any_nan, dividend_cash, fill_price, split_ratio, Commission, DIVIDEND_VERSION};
use crate::cs::{planted, Bug};
use crate::kernels::{fractional, gcd, Neumaier, Overflow, TickScale, MAX_TICKS, NAN};
use crate::panel::AbsentFill;
use crate::snapshot::{Reader, SnapshotError, Writer};

/// Per-lane outputs: `units`, `mark`, `weight`, `target`, `order`,
/// `fill_qty`, `fill_price`, `fill_cost`, `fill_reason`, `delist_qty`,
/// `delist_price`, `delist_cost`, `missed`.
pub const N_LANE_OUT: usize = 13;
/// Account outputs, the same in every present lane: `equity`, `cash`,
/// `gross`, `net`, `turnover`, `costs`, `borrow`, `rebalanced`, `scaled`,
/// `clipped`, `shortfalls`, `stopped`.
pub const N_ACCOUNT_OUT: usize = 12;
/// Every output of the node, per lane: the lane's, then the account's.
pub const N_OUT: usize = N_LANE_OUT + N_ACCOUNT_OUT;
/// Args per lane: `open`, `close`, `weight`, `rebalance`, `delist`, `lot`, `t`.
pub const N_ARGS: usize = 7;
/// With flag bit 1 (design 0020, phase 3), one more: the bar's `_split`; with bit 4 (phase 4), then its `_cash`.
pub const N_ARGS_MAX: usize = N_ARGS + 2;
/// Params: capital, fill model, adverse move, the commission's rate, per
/// unit and per order, long only, max gross, cash buffer, borrow rate,
/// minimum notional, cost basis, absent lanes. On a tick grid (IR 11), the
/// IR line has two more, the tick's numerator and denominator (`with_ticks`).
pub const N_PARAMS: usize = 13;

// the args, in order
const OPEN: usize = 0;
const CLOSE: usize = 1;
const WEIGHT: usize = 2;
const REBALANCE: usize = 3;
const DELIST: usize = 4;
const LOT: usize = 5;
const TIME: usize = 6;

// output slots of a fill: the rebalance / liquidation fill, and the delisting close
const FILL: usize = 5;
const DELIST_FILL: usize = 9;
const REASON: usize = 8;

/// `fill_reason` codes (a delisting is in `delist_*`).
const FILL_REBALANCE: f64 = 1.0;
const FILL_LIQUIDATION: f64 = 2.0;
const FILL_DELIST: f64 = 3.0;

/// The cost solve's step cap (§5.3).
pub(crate) const SOLVE_MAX_STEPS: usize = 32;
/// Borrow accrues per year of 365.25 days, in microseconds.
const YEAR_US: f64 = 365.25 * 86_400_000_000.0;
/// A cash shortfall smaller than this fraction of the buys is rounding, not a shortfall.
const SHORTFALL_TOL: f64 = 1e-12;
/// A lot has at most this many decimal places (`engine_py.LOT_DECIMALS`).
const LOT_DECIMALS: usize = 15;
const POW10: [f64; LOT_DECIMALS + 1] = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13,
                                        1e14, 1e15];

/// A lot read as an exact decimal fraction `p / q` (design 0015, D8), as
/// `engine_py.lot_scale`: the fewest decimal places `k` such that `n / 10^k
/// == lot` for the nearest integer `n <= 2^53` to `lot * 10^k`, in lowest
/// terms. `None` for a lot that isn't such a positive decimal.
pub(crate) fn lot_scale(lot: f64) -> Option<TickScale> {
    if !(lot > 0.0 && lot < f64::INFINITY) {
        return None;
    }
    let mut ten_k: i64 = 1;
    for &ten in &POW10 {
        let s = lot * ten;
        if s > MAX_TICKS as f64 {
            return None;
        }
        let whole = s.floor();
        let n = whole + if s - whole >= 0.5 { 1.0 } else { 0.0 };
        if n >= 1.0 && n / ten == lot {
            let p = n as i64; // 1 <= n <= 2^53: exact
            let g = gcd(p as u128, ten_k as u128) as i64;
            return TickScale::new(p / g, ten_k / g);
        }
        ten_k = ten_k.saturating_mul(10);
    }
    None
}

/// `u` units rounded toward zero to a whole number of lots (D8), with 0002
/// §4.4's float-noise snap (`TickScale::level_to_ticks` with the lot as the
/// tick, up for a negative `u`), then `(n * p) / q` rounded once; as
/// `engine_py.lot_units`. A NaN or zero lot is fractional (`u` as it is); a
/// lot `lot_scale` can't read, or more than 2^53 lots, is NaN (no order).
pub(crate) fn lot_units(u: f64, lot: f64) -> f64 {
    if lot.is_nan() || lot == 0.0 || u == 0.0 {
        return u;
    }
    let scale = match lot_scale(lot) {
        Some(s) => s,
        None => return NAN,
    };
    let mut ov = Overflow::default(); // more than 2^53 lots is NaN, not an overflow of the program
    let n = if planted(Bug::LotsNearest) {
        scale.price_to_ticks(u, &mut ov, 0) // nearest, ties up
    } else {
        scale.level_to_ticks(u, u < 0.0, &mut ov, 0)
    };
    if n.is_nan() {
        return NAN;
    }
    scale.ticks_to_price(n as i128)
}

/// Of a lot: a difference this small is the rounding of `units + order`, never an order (`engine_py.LOT_NOISE`).
const LOT_NOISE: f64 = 1.0 / (1u64 << 20) as f64;

/// Of an instrument's share of the account's size, or of that size in an instrument already held: money this small is
/// the rounding of the account's sums, never an order (`engine_py.ORDER_NOISE`).
const ORDER_NOISE: f64 = 1.0 / (1u64 << 40) as f64;

/// Whether the order `d`, a `target` in whole lots less the units held, is only float noise: the units already are
/// that many lots. A target of 0 always trades, so a close is exact. Mirrors `engine_py.lot_noise`.
#[inline]
fn lot_noise(d: f64, target: f64, lot: f64) -> bool {
    target != 0.0 && d != 0.0 && lot > 0.0 && d.abs() <= lot * LOT_NOISE // false for a NaN lot
}

/// The portfolio node: its parameters, per-lane state and the account.
#[derive(Clone, Debug)]
pub(crate) struct Portfolio {
    /// Node indices of the args, in order (`N_ARGS`, then `_split` with flag bit 1, then `_cash` with bit 4);
    /// `args()` gives them.
    args: [usize; N_ARGS_MAX],
    n_args: usize,
    /// Design 0020, phase 3: each lane's split (`_split`) rescales it first (§6.3).
    split: bool,
    /// Design 0020, phase 4: each lane's units are paid the bar's cash dividend (`_cash`) after its split.
    dividend: bool,
    // params
    at_close: bool,
    adv: f64,
    comm: Commission,
    long_only: bool,
    max_gross: f64,
    buffer: f64,
    borrow_rate: f64,
    pre_trade: bool,
    last_close: bool,
    /// `absent="hold"` sizes on the whole account (LUC-176; IR 27).
    whole: bool,
    cash_account: bool,
    min_notional: f64,
    /// Open and close on a tick grid (phase 3): tick counts in, `adv` in ticks.
    tick: Option<TickScale>,
    // per-lane state
    n: usize,
    units: Vec<f64>,
    /// The last non-NaN close; NaN before the first.
    mark: Vec<f64>,
    /// The order waiting for the next open (units, signed).
    pending: Vec<f64>,
    /// Its commission, with `cost_basis="pre_trade"`.
    pend_comm: Vec<f64>,
    /// With `absent="last_close"`, the lot it was sized with (0: none).
    pend_lot: Vec<f64>,
    missed: Vec<f64>,
    // per-lane scratch
    w: Vec<f64>,
    c: Vec<f64>,
    px: Vec<f64>,
    q: Vec<f64>,
    q_comm: Vec<f64>,
    idx: Vec<usize>,
    /// Each lane's lot on this row (an absent lane's: its order's).
    lot: Vec<f64>,
    /// `ORDER_NOISE` of the account's size on this decision (times a weight: `noise`); scratch, not state.
    dust: f64,
    /// The lane of the row's first overflow (a tick or a lot), for the batch
    /// schedule's `(row, lane)` label; scratch, not state.
    ov_lane: Option<usize>,
    // the account
    cash: f64,
    last_t: f64,
    stopped: bool,
    liquidating: bool,
    costs: f64,
    borrowed: f64,
    scaled: u64,
    clipped: u64,
    shortfalls: u64,
}

/// `absent="hold"` since IR 27 (LUC-176): sized on the whole account. 0 is the rule of a program saved before: sized on
/// the equity less what is held aside.
const HOLD_WHOLE: f64 = 2.0;
/// The first IR version with it.
pub(crate) const HOLD_WHOLE_VERSION: u32 = 27;

/// The parameters' checks: `Ok(v)` for a flag of 0 or 1 (as `bool`).
fn flag(v: f64, what: &str) -> Result<bool, String> {
    if v == 0.0 || v == 1.0 {
        Ok(v == 1.0)
    } else {
        Err(format!("`portfolio`: invalid {what} {v} (0 or 1)"))
    }
}

impl Portfolio {
    /// A portfolio with no lanes yet, from the node's args and params (the
    /// IR's order, `engine_py.Portfolio`'s too).
    pub(crate) fn new(args: &[usize], p: &[f64]) -> Result<Portfolio, String> {
        Portfolio::with_ticks(args, p, None)
    }

    /// After a row: the fills it made in absent lanes, in lane order, pushed to `fills`. Every lane's fill slot is
    /// then cleared, so that none is read again on a later row.
    pub(crate) fn take_absent_fills(&self, present: &[bool], out: &mut [f64], row: usize, fills: &mut Vec<AbsentFill>) {
        for (lane, (o, &here)) in out.chunks_exact_mut(N_OUT).zip(present).enumerate() {
            if !here && !o[FILL].is_nan() {
                fills.push(AbsentFill { row, lane, qty: o[FILL], price: self.price_of(o[FILL + 1]), cost: o[FILL + 2],
                                        reason: o[REASON] });
            }
            o[FILL] = NAN;
        }
    }

    /// `new` with open and close on the tick grid `tick` (IR 11), or none.
    pub(crate) fn with_ticks(args: &[usize], p: &[f64], tick: Option<TickScale>) -> Result<Portfolio, String> {
        Portfolio::with_flags(args, p, tick, false, false)
    }

    /// `with_ticks`, with flag bit 1 (`split`, design 0020 phase 3): one more arg, the bar's `_split`; and bit 4
    /// (`dividend`, phase 4): one more after it, the bar's `_cash`.
    pub(crate) fn with_flags(args: &[usize], p: &[f64], tick: Option<TickScale>, split: bool, dividend: bool)
                             -> Result<Portfolio, String> {
        let n_args = N_ARGS + usize::from(split) + usize::from(dividend);
        let ([capital, fills, adv, rate, unit, order, long_only, max_gross, buffer, borrow, min_notional,
              cost_basis, absent], true) = (p, args.len() == n_args) else {
            return Err(format!("`portfolio` takes {n_args} args and {N_PARAMS} params"));
        };
        let mut all = [0usize; N_ARGS_MAX];
        all[..n_args].copy_from_slice(args);
        if let Some(bad) = p.iter().find(|v| !v.is_finite()) {
            return Err(format!("`portfolio`: every parameter must be finite, not {bad}"));
        }
        // all finite (above), so the comparisons are total
        if *capital <= 0.0 || *max_gross <= 0.0 || *buffer < 0.0 || *buffer >= 1.0 || *borrow < 0.0
            || *min_notional < 0.0 {
            return Err("`portfolio`: needs capital > 0, max_gross > 0, 0 <= cash_buffer < 1, borrow >= 0 and \
                        min_notional >= 0".into());
        }
        if tick.is_some() && (adv.fract() != 0.0 || adv.abs() > MAX_TICKS as f64) {
            return Err(format!("`portfolio`: on a tick grid the adverse move is a whole number of ticks, not {adv}"));
        }
        let long_only = flag(*long_only, "long-only flag")?;
        Ok(Portfolio {
            args: all,
            n_args,
            split,
            dividend,
            at_close: flag(*fills, "fill model")?,
            adv: *adv,
            comm: Commission { rate: *rate, unit: *unit, order: *order },
            long_only,
            max_gross: *max_gross,
            buffer: *buffer,
            borrow_rate: *borrow,
            pre_trade: flag(*cost_basis, "cost basis")?,
            last_close: *absent == 1.0,
            whole: match *absent {
                a if a == HOLD_WHOLE => true,
                a if a == 0.0 || a == 1.0 => false,
                a => return Err(format!("`portfolio`: invalid absent rule {a} (0, 1 or 2)")),
            },
            cash_account: long_only && *max_gross <= 1.0,
            min_notional: *min_notional,
            tick,
            n: 0,
            units: Vec::new(),
            mark: Vec::new(),
            pending: Vec::new(),
            pend_comm: Vec::new(),
            pend_lot: Vec::new(),
            missed: Vec::new(),
            w: Vec::new(),
            c: Vec::new(),
            px: Vec::new(),
            q: Vec::new(),
            q_comm: Vec::new(),
            idx: Vec::new(),
            lot: Vec::new(),
            dust: 0.0,
            ov_lane: None,
            cash: *capital,
            last_t: NAN,
            stopped: false,
            liquidating: false,
            costs: 0.0,
            borrowed: 0.0,
            scaled: 0,
            clipped: 0,
            shortfalls: 0,
        })
    }

    /// Refuses a file whose version is older than what the node uses.
    pub(crate) fn check_version(&self, version: u32) -> Result<(), String> {
        if self.whole && version < HOLD_WHOLE_VERSION {
            return Err(format!("`portfolio`: absent rule 2 (LUC-176) needs IR {HOLD_WHOLE_VERSION} or later (this \
                                file is IR {version})"));
        }
        if self.dividend && version < DIVIDEND_VERSION {
            return Err(format!("`portfolio`: cash dividends (design 0020) need IR {DIVIDEND_VERSION} or later (this \
                                file is IR {version})"));
        }
        Ok(())
    }

    /// What the weights apply to when holdings of size `aside` are held aside (LUC-176): the equity `x`, but no more
    /// than leaves the exposure within `max_gross`, `gross * base + aside <= max_gross * x`, and at least 0. `gross`
    /// is the weights' size after `max_gross`; `aside` 0 is a row with nothing held aside. Mirrors `Portfolio._base`.
    #[inline]
    fn base(&self, x: f64, gross: f64, aside: f64) -> f64 {
        if aside.is_nan() || aside <= 0.0 || gross == 0.0 {
            return x;
        }
        let b = (self.max_gross * x - aside) / gross;
        if b >= x {
            x
        } else if b > 0.0 {
            b
        } else {
            0.0
        }
    }

    /// Whether open and close are on a tick grid (IR 11).
    #[inline]
    pub(crate) fn ticked(&self) -> bool {
        self.tick.is_some()
    }

    /// Whether it rescales across splits (flag bit 1, IR 18).
    #[inline]
    pub(crate) fn splits(&self) -> bool {
        self.split
    }

    /// Whether its lanes are paid cash dividends (flag bit 4, IR 28).
    #[inline]
    pub(crate) fn dividends(&self) -> bool {
        self.dividend
    }

    /// The node indices it reads, in order: `N_ARGS`, then `_split` with flag bit 1 and `_cash` with bit 4.
    #[inline]
    pub(crate) fn args(&self) -> &[usize] {
        &self.args[..self.n_args.min(N_ARGS_MAX)]
    }

    /// Lane `j`'s split of `q` new shares per old, before anything else on the row (design 0020, §6.3; mirrors
    /// `engine_py.Portfolio._split`): its units and pending order times `q`, its mark divided by `q`; with a lot
    /// both rounded toward zero to whole lots, the units' remainder paid in cash at the raw open `o` (at the mark
    /// without one), without costs.
    fn split_lane(&mut self, j: usize, q: f64, o: f64, lot: f64) {
        let u = self.units[j] * q;
        self.mark[j] /= q;
        let lots = !(lot.is_nan() || lot == 0.0);
        let mut held = u;
        if lots {
            let r = lot_units(u, lot);
            if !r.is_nan() {
                held = r;
            }
        }
        if held != u {
            let px = if o.is_nan() { self.mark[j] } else { o };
            self.cash += self.money(u - held, px);
        }
        self.units[j] = held;
        if self.pending[j] != 0.0 {
            let mut d = self.pending[j] * q;
            if lots {
                let r = lot_units(d, lot);
                if !r.is_nan() {
                    d = r;
                }
            }
            self.pending[j] = d;
        }
    }

    /// The lane of the first overflow since the last call, if any (and clears it).
    #[inline]
    pub(crate) fn take_overflow_lane(&mut self) -> Option<usize> {
        self.ov_lane.take()
    }

    /// D8: lane `j`'s lot can't be applied (not a readable decimal, or more
    /// than 2^53 lots), so it gets no order; counted with the overflows.
    #[inline]
    fn lot_failed(&mut self, j: usize, overflow: &mut Overflow, row: usize) {
        overflow.record(row);
        self.ov_lane.get_or_insert(j);
    }

    /// The number of lanes.
    #[inline]
    pub(crate) fn lanes(&self) -> usize {
        self.n
    }

    /// Grow to `n` lanes; each new lane holds nothing and has no mark (a
    /// listing). Allocates only when the arrays grow past what is reserved.
    pub(crate) fn add_lanes(&mut self, n: usize) {
        while self.n < n {
            let stale = planted(Bug::StaleNewLane) && self.n > 0;
            let lane0 = |v: &Vec<f64>, fresh: f64| if stale { v[0] } else { fresh };
            let (u, m, p, pc, mi) = (lane0(&self.units, 0.0), lane0(&self.mark, NAN), lane0(&self.pending, 0.0),
                                     lane0(&self.pend_comm, 0.0), lane0(&self.missed, 0.0));
            self.units.push(u);
            self.mark.push(m);
            self.pending.push(p);
            self.pend_comm.push(pc);
            self.pend_lot.push(0.0);
            self.missed.push(mi);
            self.w.push(0.0);
            self.c.push(0.0);
            self.px.push(NAN);
            self.q.push(0.0);
            self.q_comm.push(0.0);
            self.idx.push(0);
            self.lot.push(NAN);
            self.n += 1;
        }
    }

    /// Lane `j`'s order for the next open (design 0015, D13 and §13): the
    /// pending rebalance order, or, while a bust account liquidates (D6),
    /// `-units` for every lane still holding units, absent lanes included. 0
    /// for none. With `fills="close"` nothing waits for an open: 0.
    #[inline]
    pub(crate) fn next_order(&self, j: usize) -> f64 {
        if self.liquidating && !self.at_close {
            -self.units[j] + 0.0 // a lane holding nothing gives 0.0, not -0.0
        } else {
            self.pending[j]
        }
    }

    /// Room for `n` lanes in total, so that adding them doesn't allocate.
    pub(crate) fn reserve(&mut self, n: usize) {
        let more = n.saturating_sub(self.n);
        for v in [&mut self.units, &mut self.mark, &mut self.pending, &mut self.pend_comm, &mut self.pend_lot,
                  &mut self.missed, &mut self.w, &mut self.c, &mut self.px, &mut self.q, &mut self.q_comm,
                  &mut self.lot] {
            v.reserve(more);
        }
        self.idx.reserve(more);
    }

    /// Set the cash, and lane j's units to `units[j]` at a mark of 1 (tests only).
    #[cfg(test)]
    pub(crate) fn set_holdings_for_tests(&mut self, cash: f64, units: &[f64]) {
        self.cash = cash;
        for (j, &u) in units.iter().enumerate() {
            self.units[j] = u;
            self.mark[j] = 1.0;
        }
    }

    /// Its state for a snapshot (design 0015, §5.5): the lane count, then
    /// each lane's `units`, `mark`, `pending`, `pend_comm` and `missed`, then
    /// the account. The scratch arrays are not state: every row writes them
    /// before reading them. With `absent="last_close"` and an order waiting
    /// that was sized in lots, 2 is added to the stopped flag and each lane's
    /// lot follows the counters.
    pub(crate) fn save(&self, w: &mut Writer) {
        w.usize(self.n);
        for j in 0..self.n {
            for v in [self.units[j], self.mark[j], self.pending[j], self.pend_comm[j], self.missed[j]] {
                w.f64(v);
            }
        }
        for v in [self.cash, self.last_t, self.costs, self.borrowed] {
            w.f64(v);
        }
        let lot = |j: usize| if self.pending[j] != 0.0 { self.pend_lot[j] } else { 0.0 };
        let kept = (0..self.n).any(|j| lot(j) != 0.0);
        w.u8(u8::from(self.stopped) + 2 * u8::from(kept));
        w.bool(self.liquidating);
        for v in [self.scaled, self.clipped, self.shortfalls] {
            w.u64(v);
        }
        if kept {
            for j in 0..self.n {
                w.f64(lot(j));
            }
        }
    }

    /// Load what `save` wrote into a portfolio with the same lanes (restoring
    /// adds the lanes first): another lane count is `Corrupt`.
    pub(crate) fn load(&mut self, r: &mut Reader) -> Result<(), SnapshotError> {
        let n = r.usize()?;
        r.check(n == self.n, "a portfolio's lane count differs from the stream's")?;
        for j in 0..n {
            for v in [&mut self.units[j], &mut self.mark[j], &mut self.pending[j], &mut self.pend_comm[j],
                      &mut self.missed[j]] {
                *v = r.f64()?;
            }
        }
        for v in [&mut self.cash, &mut self.last_t, &mut self.costs, &mut self.borrowed] {
            *v = r.f64()?;
        }
        let flags = r.u8()?;
        r.check(flags <= if self.last_close { 3 } else { 1 }, "a flag that is neither 0 nor 1")?;
        self.stopped = flags & 1 == 1;
        self.liquidating = r.bool()?;
        for v in [&mut self.scaled, &mut self.clipped, &mut self.shortfalls] {
            *v = r.u64()?;
        }
        if flags & 2 == 2 {
            for v in &mut self.pend_lot[..n] {
                *v = r.f64()?;
            }
        }
        Ok(())
    }

    // --- pieces ------------------------------------------------------------------

    /// A raw price (a tick count on a tick grid) as a price.
    #[inline]
    fn price_of(&self, x: f64) -> f64 {
        match &self.tick {
            Some(t) if fractional(x) => t.count_to_price(x), // design 0020: a mark after a split
            Some(t) if !x.is_nan() => t.ticks_to_price(i128::from(x as i64)),
            Some(_) => NAN,
            None => x,
        }
    }

    /// The notional of `u` units at raw price `x`: `u * x`, or on a tick
    /// grid 0002 §4.4's `(u * (n * p)) / q` (`TickScale::money_move`).
    #[inline]
    fn money(&self, u: f64, x: f64) -> f64 {
        match &self.tick {
            Some(t) if fractional(x) => t.money_move_frac(u, x), // design 0020: a mark after a split
            Some(t) if !x.is_nan() => t.money_move(u, i128::from(x as i64)),
            Some(_) => NAN,
            None => u * x,
        }
    }

    /// 0014's commission on `q` units filled at `px` (point value 1).
    #[inline]
    fn comm_at(&self, q: f64, px: f64) -> f64 {
        self.comm.on(q, 1.0, px)
    }

    /// The cost of trading notional `d` (signed) in lane `i` at `px[i]`:
    /// commission at the fill price plus the adverse move on every unit.
    #[inline]
    fn cost(&self, i: usize, d: f64) -> f64 {
        let px = self.px[i];
        let Some((q, side)) = self.trade(i, d) else { return 0.0 };
        self.comm_at(q, self.price_of(px + side * self.adv)) + self.money(q, self.adv)
    }

    /// What the order for a change of `d` of money in lane `i` is charged on the pre-trade basis: the commission
    /// estimated before the costs, in `q_comm`, or its own if there was none, plus the adverse move on its units.
    /// Mirrors `engine_py`'s `_pre_cost`.
    fn pre_cost(&self, i: usize, d: f64) -> f64 {
        let Some((q, side)) = self.trade(i, d) else { return 0.0 };
        let mut comm = self.q_comm[i];
        if comm == 0.0 {
            comm = self.comm_at(q, self.price_of(self.px[i] + side * self.adv));
        }
        comm + self.money(q, self.adv)
    }

    /// The commission part of `cost` (the pre-trade basis books it on each fill).
    #[inline]
    fn commission(&self, i: usize, d: f64) -> f64 {
        let px = self.px[i];
        let Some((q, side)) = self.trade(i, d) else { return 0.0 };
        self.comm_at(q, self.price_of(px + side * self.adv))
    }

    /// The units and the side that a change of `d` of money in lane `i` pays for, or `None` for no trade: without a
    /// commission per order, `d` as it is; with one, the order that `d` makes (§14). At a price at or below 0 a notional gives no number of units, and the only order is the one that closes the lane
    /// (LUC-173).
    #[inline]
    fn trade(&self, i: usize, d: f64) -> Option<(f64, f64)> {
        let p = self.price_of(self.px[i]);
        if p.is_nan() || p <= 0.0 {
            let u = self.units[i];
            return Some((u.abs(), if u < 0.0 { 1.0 } else { -1.0 }));
        }
        let q = if d == 0.0 {
            0.0
        } else if self.comm.order != 0.0 {
            self.order(i, d, p)
        } else if self.noise(i, d) {
            0.0
        } else {
            d / p
        };
        (q != 0.0).then(|| (q.abs(), if q > 0.0 { 1.0 } else { -1.0 }))
    }

    /// The order, in units, for a change of `d` of money in lane `i` at the price `p`: with a lot, the target rounded
    /// to it less the units held. 0 for noise, and for an order that the minimum notional drops. Mirrors
    /// `engine_py`'s `_order`.
    fn order(&self, i: usize, d: f64, p: f64) -> f64 {
        let (u, lot) = (self.units[i], self.lot[i]);
        let mut q = d / p;
        if !(lot.is_nan() || lot == 0.0) {
            let target = if self.w[i] == 0.0 { 0.0 } else { lot_units(u + q, lot) };
            q = target - u;
            if q.is_nan() || lot_noise(q, target, lot) {
                return 0.0; // NaN: a lot that can't be applied makes no order
            }
        } else if self.noise(i, d) {
            return 0.0;
        }
        if self.min_notional > 0.0 && self.money(q, self.px[i]).abs() < self.min_notional { 0.0 } else { q }
    }

    /// Whether an order for `d` of money in lane `i` is only float noise: the lane is at its target already, and the
    /// target, its weight's share of the account's sum, is rounded as that sum is. No order is sent for it and it
    /// costs nothing. In a lane that holds units, so is what is worth no more than the rounding of the whole account. A
    /// target of 0 always trades, so a close is exact, and so does an opening from 0 units. With a lot, an order is
    /// whole lots, however little they are worth: `d` is noise if it makes none. Mirrors `engine_py`'s `_noise`.
    #[inline]
    fn noise(&self, i: usize, d: f64) -> bool {
        let (w, u, lot) = (self.w[i].abs(), self.units[i], self.lot[i]);
        if !(w != 0.0 && d.abs() <= self.dust * if u != 0.0 && w < 1.0 { 1.0 } else { w }) {
            return false;
        }
        if lot.is_nan() || lot == 0.0 {
            return true;
        }
        let target = lot_units(u + d / self.price_of(self.px[i]), lot);
        target == u || lot_noise(target - u, target, lot)
    }

    /// Whether weight `x` (not 0) can be turned into units of lane `i` at `px[i]` (LUC-173): the price is above 0,
    /// and not so small that the units or their cost overflow, for at most `max_gross` of `most`, which the equity to
    /// size with never exceeds.
    #[inline]
    fn sizable(&self, i: usize, x: f64, most: f64) -> bool {
        let p = self.price_of(self.px[i]);
        if p.is_nan() || p <= 0.0 {
            return false;
        }
        let d = x.abs().min(self.max_gross) * most;
        !d.is_finite() || ((d / p).is_finite() && self.cost(i, d).is_finite())
    }

    /// cash + Σ units * mark over lanes holding units, in lane order (Neumaier).
    fn account(&self) -> f64 {
        if planted(Bug::PortfolioValueOrder) {
            let mut v: Vec<f64> = (0..self.n).filter(|&j| self.units[j] != 0.0).map(|j| self.money(self.units[j], self.mark[j]))
                .collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mut acc = Neumaier::default();
            acc.add(self.cash);
            for x in v {
                acc.add(x);
            }
            return acc.value();
        }
        let mut acc = Neumaier::default();
        acc.add(self.cash);
        for j in 0..self.n {
            if self.units[j] != 0.0 {
                acc.add(self.money(self.units[j], self.mark[j]));
            }
        }
        acc.value()
    }

    /// Fill `q` units of lane `j` at `raw` moved by `adv` against the trader;
    /// `comm` NaN means 0014's commission on this fill. Writes the fill to
    /// the lane's outputs at `slot` (`FILL` or `DELIST_FILL`).
    #[allow(clippy::too_many_arguments)]
    fn fill(&mut self, j: usize, q: f64, raw: f64, comm: f64, reason: f64, out: &mut [f64], slot: usize,
            overflow: &mut Overflow, row: usize) {
        let side = if q > 0.0 { 1.0 } else { -1.0 };
        let px = fill_price(raw, side * self.adv, self.tick.is_some(), overflow, row);
        if px.is_nan() {
            self.ov_lane.get_or_insert(j); // a tick overflow (raw is never NaN here)
        }
        let comm = if comm.is_nan() { self.comm_at(q, self.price_of(px)) } else { comm };
        self.cash = (self.cash - self.money(q, px)) - comm;
        self.units[j] += q;
        self.costs += comm;
        let o = &mut out[j * N_OUT..(j + 1) * N_OUT];
        o[slot] = q;
        o[slot + 1] = px;
        o[slot + 2] = comm;
        if slot == FILL {
            o[REASON] = reason;
        }
    }

    /// Fill `q[j]` units of each lane at `px[j]` (`q_comm[j]` NaN: 0014's
    /// commission): every sell, then every buy, each in lane order (§5.4).
    fn fill_orders(&mut self, reason: f64, out: &mut [f64], overflow: &mut Overflow, row: usize) {
        if planted(Bug::BuysBeforeSells) {
            self.fill_buys(reason, out, overflow, row);
            self.fill_sells(reason, out, overflow, row);
            return;
        }
        self.fill_sells(reason, out, overflow, row);
        self.fill_buys(reason, out, overflow, row);
    }

    fn fill_sells(&mut self, reason: f64, out: &mut [f64], overflow: &mut Overflow, row: usize) {
        for j in 0..self.n {
            let q = self.q[j];
            if q < 0.0 {
                self.fill(j, q, self.px[j], self.q_comm[j], reason, out, FILL, overflow, row);
            }
        }
    }

    /// The buys; in a cash account, those the cash after the sells can't pay
    /// for are scaled by one common factor `k = (cash - F) / (needed - F)`,
    /// with `F` the buys' per-order commissions.
    fn fill_buys(&mut self, reason: f64, out: &mut [f64], overflow: &mut Overflow, row: usize) {
        let n = self.n;
        let mut k = 1.0;
        if self.cash_account && reason == FILL_REBALANCE {
            let mut needed = Neumaier::default();
            let mut fixed = Neumaier::default(); // per-order commissions: they don't shrink with the quantity
            let mut any_buy = false;
            for j in 0..n {
                let q = self.q[j];
                if q > 0.0 {
                    any_buy = true;
                    let px = self.px[j] + self.adv;
                    let c = if self.q_comm[j].is_nan() {
                        fixed.add(self.comm.order);
                        self.comm_at(q, self.price_of(px))
                    } else {
                        self.q_comm[j] // a pre-trade commission scales with the fill
                    };
                    needed.add(self.money(q, px) + c);
                }
            }
            let need = needed.value();
            if any_buy && need - self.cash > SHORTFALL_TOL * need {
                let f = fixed.value();
                // the account's size, which the cash was rounded on (not what the buys need)
                let mut size = Neumaier::default();
                size.add(self.cash.abs());
                for j in 0..n {
                    if self.units[j] != 0.0 {
                        size.add(self.money(self.units[j], self.mark[j]).abs());
                    }
                }
                let spare = self.cash - f;
                k = if spare > ORDER_NOISE * size.value() { spare / (need - f) } else { 0.0 }; // noise: no cash is left
                self.shortfalls += 1;
            }
        }
        for j in 0..n {
            let (mut q, mut c) = (self.q[j], self.q_comm[j]);
            if q > 0.0 {
                if k != 1.0 {
                    q *= k;
                    c *= k; // NaN stays NaN: 0014's commission on the scaled fill
                    // D8: the position after a scaled buy is rounded toward zero to the lane's lot, and the
                    // buy is dropped below the minimum notional at the close it was sized at (the lane's
                    // mark, before this row marks)
                    let lot = self.lot[j];
                    if !(lot.is_nan() || lot == 0.0) {
                        // the position after the buy, rounded toward zero to the lot; the order is the difference
                        q = if planted(Bug::ScaledOrderRounded) {
                            lot_units(q, lot)
                        } else {
                            let target = lot_units(self.units[j] + q, lot);
                            let d = target - self.units[j];
                            if lot_noise(d, target, lot) { 0.0 } else { d }
                        };
                        if q.is_nan() {
                            self.lot_failed(j, overflow, row);
                        }
                    }
                    if q > 0.0 && self.min_notional > 0.0 && self.money(q, self.mark[j]).abs() < self.min_notional
                        && !planted(Bug::ScaledBuyNotChecked) {
                        q = 0.0;
                    }
                }
                if q > 0.0 {
                    self.fill(j, q, self.px[j], c, reason, out, FILL, overflow, row);
                }
            }
        }
    }

    /// The raw price lane `j` trades at on this row, or NaN if it can't trade.
    #[inline]
    fn price(&self, j: usize, present: &[bool], o: f64, c: f64) -> f64 {
        if present[j] && !any_nan(&[o, c]) {
            return if self.at_close { c } else { o };
        }
        if (self.last_close || planted(Bug::AbsentTradesAtMark)) && !self.mark[j].is_nan() {
            if let Some(t) = &self.tick {
                if fractional(self.mark[j]) {
                    // design 0020: a mark after a split is no tick; a fill there is at its nearest
                    let mut ov = Overflow::default();
                    return t.price_to_ticks(self.price_of(self.mark[j]), &mut ov, 0);
                }
            }
            return self.mark[j];
        }
        NAN
    }

    fn liquidate(&mut self, present: &[bool], args: &[f64], out: &mut [f64], overflow: &mut Overflow, row: usize) {
        let n = self.n;
        for j in 0..n {
            self.q[j] = 0.0;
            self.q_comm[j] = NAN;
            if self.units[j] != 0.0 {
                let px = self.price(j, present, args[OPEN * n + j], args[CLOSE * n + j]);
                self.px[j] = px;
                if !px.is_nan() {
                    self.q[j] = -self.units[j];
                }
            }
        }
        self.fill_orders(FILL_LIQUIDATION, out, overflow, row);
        if self.units.iter().all(|&u| u == 0.0) {
            self.liquidating = false;
        }
    }

    /// D2: the row rebalances when `rebalance` is true in any present lane.
    fn rebalancing(&self, present: &[bool], reb: &[f64]) -> bool {
        if planted(Bug::RebalanceEveryBar) {
            return present[..self.n].iter().any(|&p| p);
        }
        if planted(Bug::RebalanceLaneZero) {
            return self.n > 0 && present[0] && !reb[0].is_nan() && reb[0] != 0.0;
        }
        (0..self.n).any(|j| present[j] && !reb[j].is_nan() && reb[j] != 0.0)
    }

    /// The orders of a row with nothing to size with, and a price at or below 0 (LUC-173) or a holding held aside
    /// (LUC-176): the lanes of `idx[..k]` whose target is 0 are closed, the others keep their units.
    /// Returns the turnover (NaN if no lane is closed).
    fn only_closes(&mut self, k: usize, equity: f64) -> f64 {
        let mut traded = Neumaier::default();
        let mut closes = false;
        for m in 0..k {
            let i = self.idx[m];
            if self.w[i] != 0.0 {
                continue;
            }
            let mut d = -self.units[i];
            closes = true;
            traded.add(self.c[i].abs());
            if self.min_notional > 0.0 && self.money(d, self.px[i]).abs() < self.min_notional {
                d = 0.0;
            }
            if self.pre_trade {
                self.q_comm[i] = self.commission(i, -self.c[i]);
            }
            if self.at_close {
                self.q[i] = d;
            } else {
                self.pending[i] = d;
                self.pend_comm[i] = if self.pre_trade { self.q_comm[i] } else { 0.0 };
            }
        }
        if closes { traded.value() / equity } else { NAN }
    }

    /// Step 5: set the orders (`q` and `q_comm`, or `pending`), write each
    /// lane's `target`, and return the turnover (NaN if no trade).
    fn decide(&mut self, present: &[bool], args: &[f64], equity: f64, out: &mut [f64], overflow: &mut Overflow,
              row: usize) -> f64 {
        let n = self.n;
        let (o, c, w, dl) = (&args[OPEN * n..(OPEN + 1) * n], &args[CLOSE * n..(CLOSE + 1) * n],
                             &args[WEIGHT * n..(WEIGHT + 1) * n], &args[DELIST * n..(DELIST + 1) * n]);
        let mut part = 0; // participating lanes, in lane order, go to idx[..part]
        let mut clipped = false;
        // LUC-173: the equity plus every holding's size, at least what the targets are sized on
        self.dust = 0.0;
        let mut most = Neumaier::default();
        most.add(equity);
        for j in 0..n {
            if self.units[j] != 0.0 {
                most.add(self.money(self.units[j], self.mark[j]).abs());
            }
        }
        let most = most.value();
        let mut unpriced = false; // a price at or below 0, or too small to size at, on this row
        let mut gross = Neumaier::default();
        for j in 0..n {
            self.q[j] = 0.0;
            self.q_comm[j] = NAN;
            self.w[j] = 0.0;
            let mut x;
            if present[j] && !any_nan(&[o[j], c[j]]) {
                x = w[j];
                if x.is_nan() || (!dl[j].is_nan() && dl[j] != 0.0) {
                    x = 0.0;
                }
                if self.long_only && x < 0.0 {
                    x = 0.0;
                    clipped = true;
                }
                self.px[j] = c[j];
                if x != 0.0 && !self.sizable(j, x, most) {
                    unpriced = true;
                    continue; // LUC-173: no size at this price, so no order: held aside, as an absent lane
                }
            } else if self.last_close && !self.mark[j].is_nan() {
                x = 0.0;
                self.px[j] = self.mark[j];
            } else {
                unpriced = unpriced || (self.units[j] != 0.0 && self.mark[j] <= 0.0);
                continue;
            }
            unpriced = unpriced || self.px[j] <= 0.0;
            self.w[j] = x;
            self.idx[part] = j;
            part += 1;
            if x != 0.0 {
                gross.add(x.abs());
            }
        }
        if clipped {
            self.clipped += 1;
        }
        let g = gross.value();
        let mut scale = 1.0;
        if g > self.max_gross {
            scale = self.max_gross / g;
            self.scaled += 1;
        }
        let keep = 1.0 - self.buffer;
        let mut held = Neumaier::default(); // the value of lanes that don't take part (absent), held aside
        let mut aside = Neumaier::default(); // and its size (LUC-176)
        let mut m = 0;
        let mut k = 0;
        for j in 0..n {
            if m < part && self.idx[m] == j {
                m += 1;
                if scale != 1.0 {
                    self.w[j] *= scale;
                }
                self.w[j] *= keep;
                self.c[j] = self.money(self.units[j], self.px[j]);
                out[j * N_OUT + 3] = self.w[j];
                if self.w[j] != 0.0 || self.units[j] != 0.0 {
                    self.idx[k] = j; // the solve's lanes: idx[..k] (k <= m, so participants not yet read stay intact)
                    k += 1;
                }
            } else if self.units[j] != 0.0 {
                let v = self.money(self.units[j], self.mark[j]);
                aside.add(v.abs());
                if !(unpriced && v < 0.0) {
                    held.add(v); // LUC-173: a holding worth less than 0 adds nothing to size with
                }
            }
        }
        if equity <= 0.0 {
            return NAN; // a bust account doesn't rebalance (step 6 liquidates it)
        }
        self.dust = ORDER_NOISE * most;
        let mut t_eq = equity - held.value();
        let (g, mut size) = (if g > self.max_gross { self.max_gross } else { g }, 0.0);
        let mut closes = unpriced; // with nothing to size with, the targets of 0 still close
        if self.whole && !unpriced {
            // LUC-176; a row with a price at or below 0 keeps LUC-173's rule
            t_eq = equity;
            size = aside.value();
            closes = size > 0.0;
        }
        if t_eq <= 0.0 {
            return if closes { self.only_closes(k, equity) } else { NAN };
        }
        let (mut x_cost, mut v_after);
        if self.pre_trade {
            x_cost = self.base(t_eq, g, size);
            if self.comm.order != 0.0 {
                // set aside what the orders are charged: the costs can make or undo one (§14)
                for m in 0..k {
                    let i = self.idx[m];
                    self.q_comm[i] = self.commission(i, self.w[i] * x_cost - self.c[i]);
                }
                let charged = |i: usize, x: f64| self.pre_cost(i, self.w[i] * self.base(x, g, size) - self.c[i]);
                v_after = solve_equity(t_eq, &self.idx[..k], charged);
            } else {
                let mut acc = Neumaier::default();
                for &i in &self.idx[..k] {
                    acc.add(self.cost(i, self.w[i] * x_cost - self.c[i]));
                }
                v_after = t_eq - acc.value();
            }
        } else {
            v_after = solve_equity(t_eq, &self.idx[..k], |i, x| self.cost(i, self.w[i] * self.base(x, g, size) - self.c[i]));
            x_cost = v_after;
        }
        if v_after.is_nan() || v_after <= 0.0 {
            return if closes { self.only_closes(k, equity) } else { NAN };
        }
        // what the weights apply to; each lane's `target` is its share of the account
        let left = v_after;
        v_after = self.base(left, g, size);
        if !self.pre_trade {
            x_cost = v_after;
        }
        if v_after != left {
            for &i in &self.idx[..k] {
                out[i * N_OUT + 3] = (self.w[i] * v_after) / left;
            }
        }
        let mut traded = Neumaier::default();
        for m in 0..k {
            let i = self.idx[m];
            traded.add((self.w[i] * x_cost - self.c[i]).abs());
            let mut held = self.units[i];
            if planted(Bug::OrdersFromPostFillPositions) {
                // this row's open fill counted again on top of the units that already hold it
                let f = out[i * N_OUT + 5]; // fill_qty
                if !f.is_nan() {
                    held += f;
                }
            }
            // D8: the target rounded toward zero to the lot; an order below the minimum notional at
            // this close is dropped (the lane keeps its units)
            let lot = self.lot[i];
            // (a lane at a price at or below 0 is here only to be closed: its target is 0 units)
            let p = self.price_of(self.px[i]);
            let target = if p > 0.0 { lot_units((self.w[i] * v_after) / p, lot) } else { 0.0 };
            let mut d = target - held;
            let whole = !(lot.is_nan() || lot == 0.0);
            let noise = if whole { lot_noise(d, target, lot) } else { self.noise(i, self.money(d, self.px[i])) };
            if noise {
                d = 0.0;
            }
            // a lot in use that can't be applied: no order, counted. Without a lot a NaN order stays NaN.
            let lot_nan = d.is_nan() && whole;
            if lot_nan {
                self.lot_failed(i, overflow, row);
            }
            if lot_nan || (d != 0.0 && self.min_notional > 0.0 && self.money(d, self.px[i]).abs() < self.min_notional) {
                d = 0.0;
            }
            if self.pre_trade {
                if self.comm.order == 0.0 {
                    self.q_comm[i] = self.commission(i, self.w[i] * x_cost - self.c[i]);
                } else if self.q_comm[i] == 0.0 && d != 0.0 {
                    // an order that only the costs make pays its own commission
                    let side = if d > 0.0 { self.adv } else { -self.adv };
                    self.q_comm[i] = self.comm_at(d, self.price_of(self.px[i] + side));
                }
            }
            if self.at_close {
                self.q[i] = d;
            } else {
                self.pending[i] = d;
                self.pend_comm[i] = if self.pre_trade { self.q_comm[i] } else { 0.0 };
                self.pend_lot[i] = if self.last_close && whole { lot } else { 0.0 };
            }
        }
        traded.value() / equity
    }
}

/// The equity left after a rebalance's costs (design 0015, §5.3): the fixed
/// point of `f(x) = t - Σ cost(i, x)` over the lanes `idx`, summed in lane
/// order with Neumaier compensation. Iterates `x0 = t, x_{n+1} = f(x_n)`
/// and stops when `x_{n+1} == x_n`; on a two-cycle of adjacent floats
/// (`x_{n+1} == x_{n-1}`) it takes `min(x_n, x_{n+1})`; after
/// `SOLVE_MAX_STEPS` steps the minimum of the last two. The result depends on
/// the inputs only, so every engine and schedule gets the same bits.
pub(crate) fn solve_equity(t: f64, idx: &[usize], cost: impl Fn(usize, f64) -> f64) -> f64 {
    let f = |x: f64| {
        let mut acc = Neumaier::default();
        for &i in idx {
            acc.add(cost(i, x));
        }
        t - acc.value()
    };
    if planted(Bug::SolvePreTrade) {
        return f(t);
    }
    let (mut prev, mut x) = (NAN, t);
    for _ in 0..SOLVE_MAX_STEPS {
        let nxt = f(x);
        if nxt == x {
            return nxt;
        }
        if nxt == prev {
            return two_cycle(x, nxt);
        }
        prev = x;
        x = nxt;
    }
    two_cycle(prev, x)
}

/// The solve's tie-break between its last two iterates: the smaller, the
/// more conservative equity (fewer units bought).
#[inline]
pub(crate) fn two_cycle(a: f64, b: f64) -> f64 {
    if planted(Bug::TwoCycleMax) {
        return if a >= b { a } else { b };
    }
    if a <= b {
        a
    } else {
        b
    }
}

/// One row of the portfolio over its lanes (§5.1): the function both
/// schedules run. With `n = state.lanes()`:
///
/// - `present[j]` (at least `n` entries) says whether lane j has this row;
/// - `args[a * n + j]` is arg `a` (`N_ARGS`, in order) of lane j: only
///   present lanes' values are read;
/// - `out[j * N_OUT + m]` gets output m of lane j, written for present lanes
///   (an absent lane's slots may hold a fill with `absent="last_close"`,
///   and are not outputs).
pub(crate) fn portfolio_row(state: &mut Portfolio, present: &[bool], args: &[f64], out: &mut [f64],
                            overflow: &mut Overflow, row: usize) {
    let s = state;
    let n = s.n;
    if s.split || s.dividend {
        // design 0020, §6.3: each present lane's split, then its cash dividend, before anything else on the row
        let cash_arg = N_ARGS + usize::from(s.split);
        for j in 0..n {
            if !present[j] {
                continue;
            }
            let q = if s.split { split_ratio(args[N_ARGS * n + j]) } else { 1.0 };
            if q != 1.0 {
                s.split_lane(j, q, args[OPEN * n + j], args[LOT * n + j]);
            }
            let d = if s.dividend { dividend_cash(args[cash_arg * n + j]) } else { 0.0 };
            if d != 0.0 && s.units[j] != 0.0 {
                // phase 4: `d` per share now trading on the units held into the bar; a short pays it
                s.cash += s.units[j] * d;
            }
        }
    }
    for j in 0..n {
        if present[j] {
            let oj = &mut out[j * N_OUT..j * N_OUT + N_LANE_OUT];
            oj.fill(NAN);
            oj[REASON] = 0.0;
        }
        // each lane's lot on this row. An absent lane's arg isn't read: with `absent="last_close"`, where it can still
        // trade, its lot is the one its order was sized with
        s.lot[j] = if present[j] { args[LOT * n + j] } else { s.pend_lot[j] };
    }

    // 1. the open
    if !s.at_close {
        if s.liquidating {
            s.liquidate(present, args, out, overflow, row);
        } else {
            for j in 0..n {
                s.q[j] = 0.0;
                s.q_comm[j] = NAN;
                if s.pending[j] != 0.0 {
                    let px = s.price(j, present, args[OPEN * n + j], args[CLOSE * n + j]);
                    s.px[j] = px;
                    if px.is_nan() {
                        s.missed[j] += 1.0;
                    } else {
                        s.q[j] = s.pending[j];
                        if s.pre_trade {
                            s.q_comm[j] = s.pend_comm[j];
                        }
                    }
                    s.pending[j] = 0.0;
                    s.pend_comm[j] = 0.0;
                }
            }
            s.fill_orders(FILL_REBALANCE, out, overflow, row);
        }
    }

    // 2. delistings: close at the close
    if !planted(Bug::DelistingLeftOpen) {
        for j in 0..n {
            let dl = args[DELIST * n + j];
            if present[j] && !dl.is_nan() && dl != 0.0 && s.units[j] != 0.0 {
                let (o, c) = (args[OPEN * n + j], args[CLOSE * n + j]);
                if !any_nan(&[o, c]) {
                    let q = -s.units[j];
                    s.fill(j, q, c, NAN, FILL_DELIST, out, DELIST_FILL, overflow, row);
                }
            }
        }
    }

    // 3. mark to market
    for j in 0..n {
        let c = args[CLOSE * n + j];
        if present[j] && !c.is_nan() {
            s.mark[j] = c;
        }
    }
    // 4. borrow
    if s.borrow_rate > 0.0 {
        let tt = (0..n).find(|&j| present[j]).map_or(NAN, |j| args[TIME * n + j]);
        if !tt.is_nan() && !s.last_t.is_nan() {
            let mut short = Neumaier::default();
            for j in 0..n {
                let v = if s.units[j] != 0.0 { s.money(s.units[j], s.mark[j]) } else { 0.0 };
                if s.units[j] < 0.0 {
                    // LUC-175: shorts only, on the size of their value
                    short.add(v.abs());
                }
            }
            if s.cash < 0.0 {
                short.add(-s.cash);
            }
            let interest = s.borrow_rate * ((tt - s.last_t) / YEAR_US) * short.value();
            s.cash -= interest;
            s.borrowed += interest;
        }
        if !tt.is_nan() {
            s.last_t = tt;
        }
    }
    let equity = s.account();

    // 5. a liquidation at the close, or the rebalance decision
    let (mut turnover, mut rebalanced) = (NAN, 0.0);
    if s.at_close && s.liquidating {
        s.liquidate(present, args, out, overflow, row);
    } else if !s.stopped && s.rebalancing(present, &args[REBALANCE * n..(REBALANCE + 1) * n]) {
        rebalanced = 1.0;
        turnover = s.decide(present, args, equity, out, overflow, row);
        if s.at_close {
            s.fill_orders(FILL_REBALANCE, out, overflow, row);
        }
    }

    // 6. the account, and the bust check
    let equity = s.account();
    if equity <= 0.0 && !s.stopped {
        s.stopped = true;
        s.pending[..n].fill(0.0);
        s.pend_comm[..n].fill(0.0);
        s.liquidating = s.units.iter().any(|&u| u != 0.0);
    }
    let (mut gross, mut net) = (Neumaier::default(), Neumaier::default());
    for j in 0..n {
        if s.units[j] != 0.0 {
            let v = s.money(s.units[j], s.mark[j]);
            gross.add(v.abs());
            net.add(v);
        }
    }
    let flag = |b: bool| if b { 1.0 } else { 0.0 };
    let acct = [equity, s.cash, gross.value(), net.value(), turnover, s.costs, s.borrowed, rebalanced,
                s.scaled as f64, s.clipped as f64, s.shortfalls as f64, flag(s.stopped)];
    for j in 0..n {
        if !present[j] {
            continue;
        }
        let oj = &mut out[j * N_OUT..(j + 1) * N_OUT];
        let u = s.units[j];
        oj[0] = u;
        oj[1] = s.mark[j];
        oj[2] = if u == 0.0 { 0.0 } else { s.money(u, s.mark[j]) / equity };
        oj[4] = s.pending[j];
        oj[12] = s.missed[j];
        oj[N_LANE_OUT..].copy_from_slice(&acct);
    }
}
