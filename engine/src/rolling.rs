//! Design 0019's kernels: rolling order statistics (`rord`, `trord`),
//! co-moments and regression (`rco`, `trco`), the mean absolute deviation
//! (`rmdev`) and fixed-weight sums (`rwsum`); and design 0040's skew and
//! kurtosis (`rmom`, `RollMoment`), which shares the mean deviation's ring.
//!
//! These mirror `RollOrder`, `TimeOrder`, `_CoMoments`, `RollCo`, `TimeCo`,
//! `RollMeanDev` and `RollWeighted` in `python/weir/engine_py.py` operation
//! for operation, in the same order, so the two engines agree bit for bit.
//! Nothing here fuses a multiply and an add (no `mul_add`): pandas may, on some
//! platforms, and design 0019 §11 says Weir doesn't.
//!
//! Snapshots keep phase 1's tags (12 `rord`, 13 `rco`, 14 `rmdev`, 15
//! `rwsum`, 34 `trord`, 35 `trco`) and its state layouts byte for byte, so a
//! snapshot the Python engine wrote in phase 1 restores in both engines
//! (design 0019, §11 amendment 3). A sorted window is never written: `load`
//! rebuilds it from the ring.
//!
//! On the tick path (design 0006, §4.2): no `unwrap`, `expect`, `panic!` or
//! `unreachable!`; indexing is in range by construction. A count window's
//! sorted array is reserved at load (`n` values), so inserting into it never
//! allocates; a time window's deque and sorted array grow like `TimeSum`'s,
//! the documented exception that `reserve` covers.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable)]

use std::cmp::Ordering;
use std::collections::VecDeque;

use crate::cs::{planted, Bug};
use crate::kernels::{check_ring, clone_deque, clone_vec, Slots, load_time_pairs, save_pairs, Loaded, Neumaier, MAX_COUNTER,
                     NAN};
use crate::snapshot::{Reader, Writer};

/// The snapshot tags of phase 1 (design 0019, §11 amendment 3).
pub(crate) const TAG_RORD: u8 = 12;
pub(crate) const TAG_RCO: u8 = 13;
pub(crate) const TAG_RMDEV: u8 = 14;
pub(crate) const TAG_RWSUM: u8 = 15;
pub(crate) const TAG_TRORD: u8 = 34;
pub(crate) const TAG_TRCO: u8 = 35;
/// Design 0040's skew and kurtosis (`rmom`), which shares the mean deviation's ring.
pub(crate) const TAG_RMOM: u8 = 17;

/// `rord` kinds: 0 is the median.
pub(crate) const ORDER_QUANTILE: u8 = 1;
pub(crate) const ORDER_RANK: u8 = 2;

/// `rord` interpolations (D3): pandas' five, then the nearest rank.
pub(crate) const INTERP_LINEAR: u8 = 0;
pub(crate) const INTERP_LOWER: u8 = 1;
pub(crate) const INTERP_HIGHER: u8 = 2;
pub(crate) const INTERP_NEAREST: u8 = 3;
pub(crate) const INTERP_NEAREST_RANK: u8 = 5;

/// `rco` kinds (§3.2).
pub(crate) const CO_COV: u8 = 0;
pub(crate) const CO_CORR: u8 = 1;
pub(crate) const CO_SLOPE: u8 = 2;
pub(crate) const CO_INTERCEPT: u8 = 3;
pub(crate) const CO_RESIDUAL: u8 = 5;
pub(crate) const CO_R2: u8 = 6;

/// The snap of `nearest_rank`: 8 · 2^-52 (D3).
pub(crate) const NEAREST_RANK_TOL: f64 = 1.0 / (1u64 << 49) as f64;

// ------------------------------------------------------------ the sorted window

/// The first index of `s` (in IEEE total order, without NaN) not before `x`.
#[inline(always)]
fn first_not_before(s: &[f64], x: f64) -> usize {
    s.partition_point(|v| v.total_cmp(&x) == Ordering::Less)
}

/// Insert `x` (not NaN) into `s`, the window's values in total order (D2).
/// Equal keys are equal bits, so where among them doesn't matter.
#[inline(always)]
fn sorted_insert(s: &mut Vec<f64>, x: f64) {
    let i = first_not_before(s, x);
    s.insert(i, x);
}

/// Remove one value with `x`'s bits from `s`: the first in total order, so
/// -0.0 and +0.0 stay apart.
#[inline(always)]
fn sorted_remove(s: &mut Vec<f64>, x: f64) {
    if planted(Bug::LeavingKeptBesideDuplicate) && s.iter().filter(|&&v| v == x).count() > 1 {
        return;
    }
    let i = if planted(Bug::RemovedByNumericOrder) { s.partition_point(|&v| v < x) } else { first_not_before(s, x) };
    if i < s.len() {
        s.remove(i);
    }
}

/// `s` set to the non-NaN `values` in total order (a snapshot's window), without growing past its room.
fn rebuild_sorted(s: &mut Vec<f64>, values: impl Iterator<Item = f64>) {
    s.clear();
    s.extend(values.filter(|v| !v.is_nan()));
    s.sort_unstable_by(f64::total_cmp);
}

/// The `q` quantile of the sorted values `s` (at least one): pandas'
/// `roll_quantile` expressions, then the nearest rank with its snap (D3).
pub(crate) fn quantile_of(s: &[f64], q: f64, interp: u8) -> f64 {
    let k = s.len();
    if k == 1 {
        return s[0];
    }
    if interp == INTERP_NEAREST_RANK {
        let p = q * k as f64;
        let r = (p + 0.5).floor();
        let rank = if (p - r).abs() <= NEAREST_RANK_TOL * p.max(1.0) { r } else { p.ceil() };
        let i = (rank.max(1.0) - 1.0) as usize;
        return s[i.min(k - 1)];
    }
    let f = q * (k - 1) as f64;
    let i = f as usize; // q in [0, 1]: 0 <= f <= k - 1
    if i as f64 == f || i + 1 >= k {
        return s[i.min(k - 1)];
    }
    let (lo, hi) = (s[i], s[i + 1]);
    let frac = f - i as f64;
    match interp {
        INTERP_LINEAR if planted(Bug::LinearWrittenOtherwise) => (1.0 - frac) * lo + frac * hi,
        INTERP_LINEAR => lo + (hi - lo) * frac,
        INTERP_LOWER => lo,
        INTERP_HIGHER => hi,
        INTERP_NEAREST => {
            // round half to even on the index, as pandas
            if frac == 0.5 {
                if i % 2 == 0 {
                    lo
                } else {
                    hi
                }
            } else if frac < 0.5 {
                lo
            } else {
                hi
            }
        }
        _ => (lo + hi) / 2.0, // midpoint
    }
}

/// pandas' `rolling().rank()` of `x` among the sorted values `s` (`x` among
/// them): numeric comparison, so -0.0 and +0.0 tie. `pct` divides by `div`.
fn rank_of(s: &[f64], x: f64, method: u8, ascending: bool, pct: bool, div: f64) -> f64 {
    let k = s.len();
    let below = s.partition_point(|&v| v < x);
    let upto = s.partition_point(|&v| v <= x);
    let (lo, hi) = if ascending { (below + 1, upto) } else { (k - upto + 1, k - below) };
    let r = match method {
        0 => (lo + hi) as f64 / 2.0,
        1 => lo as f64,
        _ => hi as f64,
    };
    if pct {
        r / div
    } else {
        r
    }
}

/// What an order statistic reads from its sorted window (`_Order`).
#[derive(Debug)]
pub(crate) struct Order {
    kind: u8,
    q: f64,
    interp: u8,
    method: u8,
    ascending: bool,
    pct: bool,
    sorted: Vec<f64>,
}

impl Clone for Order {
    fn clone(&self) -> Self {
        Order { sorted: clone_vec(&self.sorted), ..*self }
    }
}

impl Order {
    /// `rord`'s params after the window: kind, q, interpolation, rank method, ascending, pct (checked by the parser).
    pub(crate) fn new(kind: u8, q: f64, interp: u8, method: u8, ascending: bool, pct: bool, room: usize) -> Self {
        Order { kind, q, interp, method, ascending, pct, sorted: Vec::with_capacity(room) }
    }

    /// The output for the current value `x`; `extra` is 0 except under the planted bug that counts NaN ticks.
    #[inline(always)]
    fn value(&self, x: f64, extra: usize) -> f64 {
        let s = &self.sorted[..];
        let k = s.len();
        if self.kind == ORDER_RANK {
            if x.is_nan() {
                return NAN;
            }
            return rank_of(s, x, self.method, self.ascending, self.pct, (k + extra) as f64);
        }
        if k == 0 {
            return NAN;
        }
        if self.kind == ORDER_QUANTILE {
            return quantile_of(s, self.q, self.interp);
        }
        let m = k / 2; // the median: pandas' `roll_median_c`
        if k % 2 == 1 {
            return s[m];
        }
        (s[m] + s[m - 1]) / 2.0
    }

    #[inline(always)]
    fn insert(&mut self, x: f64) {
        sorted_insert(&mut self.sorted, x);
    }
}

/// Median, quantile or rank of the last `n` values (§3.1): a ring of the
/// window and its non-NaN values sorted. NaN until `n` values are seen and
/// while a NaN is in the window.
#[derive(Clone, Debug)]
pub struct RollOrder {
    n: usize,
    buf: Slots<f64>,
    head: usize,
    count: usize,
    nans: usize,
    o: Order,
}

impl RollOrder {
    pub(crate) fn new(n: usize, o: Order) -> Self {
        let mut k = RollOrder { n, buf: Slots::new(n, 0.0), head: 0, count: 0, nans: 0, o };
        k.sorted_room();
        k
    }

    /// The sorted window holds at most as many values as the ring has slots
    /// written: room for as many as the ring has, so it grows only with it.
    #[cold]
    #[inline(never)]
    fn sorted_room(&mut self) {
        let s = &mut self.o.sorted;
        s.reserve_exact(self.buf.room().saturating_sub(s.len()));
    }

    #[inline(always)]
    pub fn step(&mut self, x: f64) -> f64 {
        let n = self.n;
        if self.count == n {
            let old = self.buf.get(self.head);
            if old.is_nan() {
                self.nans -= 1;
            } else {
                sorted_remove(&mut self.o.sorted, old);
            }
        } else {
            self.count += 1;
        }
        self.buf.set(self.head, x);
        if self.o.sorted.capacity() < self.buf.room() {
            self.sorted_room(); // the ring grew (warming up)
        }
        if x.is_nan() {
            self.nans += 1;
            if planted(Bug::NanInserted) {
                self.o.sorted.push(x); // never removed: only non-NaN values are
            }
        } else {
            self.o.insert(x);
        }
        self.head += 1;
        if self.head == n {
            self.head = 0;
        }
        if self.count < n || self.nans > 0 {
            return NAN;
        }
        self.o.value(x, 0)
    }

    // Snapshots: the ring, its head, the values seen and the NaNs. The sorted
    // window is rebuilt from the ring, so an inconsistent one can't be loaded.
    pub(crate) fn save(&self, w: &mut Writer) {
        self.buf.save(w);
        w.usize(self.head);
        w.usize(self.count);
        w.usize(self.nans);
        if planted(Bug::SortedWindowSaved) {
            w.f64s(&self.o.sorted);
        }
    }

    pub(crate) fn load(&mut self, r: &mut Reader) -> Loaded {
        self.buf.load(r)?;
        self.head = r.usize()?;
        self.count = r.usize()?;
        self.nans = r.usize()?;
        let window = check_ring(r, self.buf.written(), self.head, self.count, self.nans)?;
        rebuild_sorted(&mut self.o.sorted, window.iter().copied());
        self.sorted_room();
        if planted(Bug::SortedWindowSaved) {
            let k = r.len(8)?;
            self.o.sorted.clear();
            for _ in 0..k {
                self.o.sorted.push(r.f64()?);
            }
        }
        Ok(())
    }
}

/// Median, quantile or rank over a time window `(t - w, t]`, NaN values
/// skipped: a deque of `(t, x)` and the sorted values. NaN when the window is
/// empty; a rank is NaN when the current value is.
#[derive(Debug)]
pub struct TimeOrder {
    w: f64,
    dq: VecDeque<(f64, f64)>,
    o: Order,
    /// The planted bug "pct counts NaN ticks": the times of the NaN ticks in the window.
    #[cfg(test)]
    nan_times: VecDeque<f64>,
}

impl Clone for TimeOrder {
    fn clone(&self) -> Self {
        TimeOrder {
            w: self.w,
            dq: clone_deque(&self.dq, self.dq.capacity()),
            o: self.o.clone(),
            #[cfg(test)]
            nan_times: self.nan_times.clone(),
        }
    }
}

impl TimeOrder {
    pub(crate) fn new(w: f64, o: Order) -> Self {
        TimeOrder {
            w,
            dq: VecDeque::new(),
            o,
            #[cfg(test)]
            nan_times: VecDeque::new(),
        }
    }

    /// Room for `n` points without allocating (`Stream::reserve_time_windows`).
    pub fn reserve(&mut self, n: usize) {
        self.dq.reserve(n.saturating_sub(self.dq.len()));
        self.o.sorted.reserve(n.saturating_sub(self.o.sorted.len()));
    }

    #[inline(always)]
    pub fn step(&mut self, x: f64, t: f64) -> f64 {
        if t.is_nan() {
            return NAN;
        }
        let edge = t - self.w;
        while let Some(&(t0, v)) = self.dq.front() {
            if t0 > edge {
                break;
            }
            self.dq.pop_front();
            sorted_remove(&mut self.o.sorted, v);
        }
        if !x.is_nan() {
            self.dq.push_back((t, x));
            self.o.insert(x);
        }
        let extra = self.nan_ticks(x, t, edge);
        self.o.value(x, extra)
    }

    #[cfg(test)]
    fn nan_ticks(&mut self, x: f64, t: f64, edge: f64) -> usize {
        if !planted(Bug::PctCountsNanTicks) {
            return 0;
        }
        while matches!(self.nan_times.front(), Some(&s) if s <= edge) {
            self.nan_times.pop_front();
        }
        if x.is_nan() {
            self.nan_times.push_back(t);
        }
        self.nan_times.len()
    }

    #[cfg(not(test))]
    #[inline(always)]
    fn nan_ticks(&mut self, _: f64, _: f64, _: f64) -> usize {
        0
    }

    pub(crate) fn save(&self, w: &mut Writer) {
        save_pairs(&self.dq, w);
    }

    pub(crate) fn load(&mut self, r: &mut Reader) -> Loaded {
        load_time_pairs(&mut self.dq, r)?;
        rebuild_sorted(&mut self.o.sorted, self.dq.iter().map(|&(_, x)| x));
        Ok(())
    }
}

// ------------------------------------------------------------ co-moments

/// Bivariate Welford add / remove on values shifted by a pivot per input,
/// and the exact two-pass recompute that re-centres both (D5). A window that
/// becomes constant by sliding keeps a rounding residue in Cxx (or Cyy) until
/// the next recompute, so as pandas' `roll_var` does with
/// `num_consecutive_same_value`, the run of equal x (and of equal y) among the
/// latest pairs added says when the window is constant: a run of at least k
/// pairs makes Cxx (Cyy) exactly 0, and Cxy with it (§11 amendment 2).
#[derive(Clone, Copy, Debug)]
struct CoMoments {
    k: usize,
    px: f64,
    py: f64,
    mx: f64,
    my: f64,
    cxx: f64,
    cyy: f64,
    cxy: f64,
    /// The latest pair added.
    lx: f64,
    ly: f64,
    /// How many pairs in a row, ending with it, have its x (its y); at most `MAX_COUNTER`.
    rx: u64,
    ry: u64,
}

const MAX_RUN: u64 = MAX_COUNTER as u64;

/// `sqrt(a * b)` for positive `a` and `b`, by their own roots where the product is too small for a float.
#[inline(always)]
fn geometric(a: f64, b: f64) -> f64 {
    let p = a * b;
    if p >= f64::MIN_POSITIVE {
        p.sqrt()
    } else {
        a.sqrt() * b.sqrt()
    }
}

impl CoMoments {
    fn new() -> Self {
        CoMoments { k: 0, px: NAN, py: NAN, mx: 0.0, my: 0.0, cxx: 0.0, cyy: 0.0, cxy: 0.0, lx: NAN, ly: NAN, rx: 0, ry: 0 }
    }

    #[inline(always)]
    fn runs(&mut self, x: f64, y: f64) {
        if planted(Bug::NoRunCounter) {
            return;
        }
        self.rx = if x == self.lx { (self.rx + 1).min(MAX_RUN) } else { 1 };
        self.ry = if y == self.ly { (self.ry + 1).min(MAX_RUN) } else { 1 };
        self.lx = x;
        self.ly = y;
    }

    #[inline(always)]
    fn add(&mut self, x: f64, y: f64) {
        self.runs(x, y);
        let first = self.k == 0;
        if first {
            self.px = x;
            self.py = y;
        }
        let (dx, dy) = (x - self.px, y - self.py);
        self.k += 1;
        let k = self.k as f64;
        let (ex, ey) = (dx - self.mx, dy - self.my);
        self.mx += ex / k;
        self.my += ey / k;
        self.cxx += ex * (dx - self.mx);
        self.cyy += ey * (dy - self.my);
        self.cxy += ex * (dy - self.my);
        if first && planted(Bug::XNotShifted) {
            self.px = 0.0;
            self.mx = x;
        }
    }

    #[inline(always)]
    fn remove(&mut self, x: f64, y: f64) {
        self.k -= 1;
        if self.k == 0 {
            self.mx = 0.0;
            self.my = 0.0;
            self.cxx = 0.0;
            self.cyy = 0.0;
            self.cxy = 0.0;
            return;
        }
        let k = self.k as f64;
        let (dx, dy) = (x - self.px, y - self.py);
        let (ex, ey) = (dx - self.mx, dy - self.my);
        self.mx -= ex / k;
        self.my -= ey / k;
        self.cxx -= ex * (dx - self.mx);
        self.cyy -= ey * (dy - self.my);
        self.cxy -= ex * (dy - self.my);
    }

    /// `pairs`: the window's finite complete pairs, oldest first. The pivots move to the oldest.
    fn recompute<I: Iterator<Item = (f64, f64)> + Clone>(&mut self, pairs: I) {
        if planted(Bug::NoRecompute) {
            return;
        }
        let old = (self.px, self.py);
        match pairs.clone().next() {
            Some((x, y)) => {
                self.px = x;
                self.py = y;
            }
            None => {
                self.px = NAN;
                self.py = NAN;
            }
        }
        let (px, py) = (self.px, self.py);
        let k = pairs.clone().count();
        self.k = k;
        if k == 0 {
            self.mx = 0.0;
            self.my = 0.0;
            self.cxx = 0.0;
            self.cyy = 0.0;
            self.cxy = 0.0;
            return;
        }
        let kf = k as f64;
        let (mut sx, mut sy) = (Neumaier::default(), Neumaier::default());
        for (x, y) in pairs.clone() {
            sx.add(x - px);
            sy.add(y - py);
        }
        let (mx, my) = (sx.value() / kf, sy.value() / kf);
        let (mut cxx, mut cyy, mut cxy) = (Neumaier::default(), Neumaier::default(), Neumaier::default());
        for (x, y) in pairs.clone() {
            let (ex, ey) = ((x - px) - mx, (y - py) - my);
            cxx.add(ex * ex);
            cyy.add(ey * ey);
            cxy.add(ex * ey);
        }
        self.mx = mx;
        self.my = my;
        self.cxx = cxx.value();
        self.cyy = cyy.value();
        self.cxy = cxy.value();
        if planted(Bug::PivotNotMoved) && !old.0.is_nan() {
            // the same two passes, around the old pivots
            let (px, py) = old;
            (self.px, self.py) = (px, py);
            let (mut sx, mut sy) = (0.0, 0.0);
            for (x, y) in pairs.clone() {
                sx += x - px;
                sy += y - py;
            }
            (self.mx, self.my) = (sx / kf, sy / kf);
            let (mut cxx, mut cyy, mut cxy) = (0.0, 0.0, 0.0);
            for (x, y) in pairs {
                let (ex, ey) = ((x - px) - self.mx, (y - py) - self.my);
                cxx += ex * ex;
                cyy += ey * ey;
                cxy += ex * ey;
            }
            (self.cxx, self.cyy, self.cxy) = (cxx, cyy, cxy);
        } else if planted(Bug::XNotShifted) {
            self.mx += self.px;
            self.px = 0.0;
        }
    }

    /// Output `kind` at the current `(x, y)`, in the order of §3.2. NaN with fewer than two pairs.
    #[inline(always)]
    fn value(&self, kind: u8, has_x: bool, x: f64, y: f64) -> f64 {
        let k = self.k;
        if k < 2 {
            return NAN;
        }
        let (mut cxx, mut cyy, mut cxy) = (self.cxx, self.cyy, self.cxy);
        let kk = k as u64;
        if self.rx >= kk {
            // x constant in the window: exactly 0
            cxx = 0.0;
            cxy = 0.0;
        }
        if self.ry >= kk {
            cyy = 0.0;
            cxy = 0.0;
        }
        if kind == CO_COV {
            if planted(Bug::CovDdof0) {
                return self.cxy / k as f64;
            }
            return cxy / (k - 1) as f64;
        }
        if kind == CO_CORR || kind == CO_R2 {
            if cxx <= 0.0 || cyy <= 0.0 {
                return NAN;
            }
            if kind == CO_CORR {
                let c = cxy / geometric(cxx, cyy);
                if planted(Bug::CorrNotClamped) {
                    return c;
                }
                return c.clamp(-1.0, 1.0); // NaN stays NaN, as Python's comparisons leave it
            }
            let p = cxx * cyy;
            let r2 = if p >= f64::MIN_POSITIVE {
                cxy * cxy / p
            } else {
                // the product is too small for a float, though r2 isn't
                let c = cxy / geometric(cxx, cyy);
                c * c
            };
            if planted(Bug::R2NotClamped) {
                return r2;
            }
            return if r2 > 1.0 { 1.0 } else { r2 };
        }
        if cxx <= 0.0 {
            return NAN;
        }
        let slope = cxy / cxx;
        if kind == CO_SLOPE {
            return slope;
        }
        // y constant in the window: exactly its value
        let ybar = if self.ry >= kk { self.ly + 0.0 } else { self.my + self.py };
        if kind == CO_INTERCEPT && has_x {
            return ybar - slope * (self.mx + self.px);
        }
        let fitted = ybar + slope * ((x - self.px) - self.mx);
        if kind == CO_RESIDUAL {
            y - fitted
        } else {
            fitted
        }
    }

    /// Everything but `k`, which the kernel writes before it.
    fn save(&self, w: &mut Writer) {
        for v in [self.px, self.py, self.mx, self.my, self.cxx, self.cyy, self.cxy, self.lx, self.ly] {
            w.f64(v);
        }
        w.u64(self.rx);
        w.u64(self.ry);
    }

    fn load(&mut self, r: &mut Reader) -> Loaded {
        self.px = r.f64()?;
        self.py = r.f64()?;
        self.mx = r.f64()?;
        self.my = r.f64()?;
        self.cxx = r.f64()?;
        self.cyy = r.f64()?;
        self.cxy = r.f64()?;
        self.lx = r.f64()?;
        self.ly = r.f64()?;
        self.rx = r.u64()?;
        self.ry = r.u64()?;
        Ok(())
    }

    /// Loaded runs that agree with the window's finite complete `pairs`, oldest first: the latest is
    /// (lx, ly), and each run is the number of trailing pairs with its value, or more once it covers them all.
    fn check_runs<I: DoubleEndedIterator<Item = (f64, f64)> + Clone>(&self, r: &Reader, pairs: I) -> Loaded {
        r.check(self.rx <= MAX_RUN && self.ry <= MAX_RUN, "a run of equal values out of range")?;
        let len = pairs.clone().count() as u64;
        let last = match pairs.clone().next_back() {
            Some(p) => p,
            None => return Ok(()),
        };
        r.check(last.0 == self.lx && last.1 == self.ly, "the latest pair differs from the window's")?;
        let tx = pairs.clone().rev().take_while(|p| p.0 == self.lx).count() as u64;
        let ty = pairs.rev().take_while(|p| p.1 == self.ly).count() as u64;
        r.check(self.rx.min(len) == tx && self.ry.min(len) == ty, "a run of equal values that doesn't match the window")
    }
}

/// 0: a finite complete pair (in the moments); 1: an incomplete one (a NaN); 2: one with an infinity.
#[inline(always)]
fn pair_kind(x: f64, y: f64) -> u8 {
    if planted(Bug::OnlyXNanComplete) {
        // an incomplete pair is one whose y is NaN
        return if y.is_nan() {
            1
        } else if y.is_finite() && !x.is_infinite() {
            0
        } else {
            2
        };
    }
    if x.is_nan() || y.is_nan() {
        1
    } else if x.is_finite() && y.is_finite() {
        0
    } else {
        2
    }
}

/// Covariance, correlation or one output of the regression of y on x over
/// the last `n` ticks (§3.2). Without `x=` (`has_x` false) x is the row
/// counter. A tick where either is NaN is an incomplete pair: NaN until `n`
/// ticks are seen and while an incomplete pair or an infinity is in the
/// window. Exact recompute (and re-centring) every `n` ticks, as `RollVar`.
#[derive(Clone, Debug)]
pub struct RollCo {
    kind: u8,
    n: usize,
    has_x: bool,
    bx: Slots<f64>,
    by: Slots<f64>,
    head: usize,
    count: usize,
    /// Incomplete pairs in the window.
    nans: usize,
    /// Complete pairs with an infinity.
    infs: usize,
    /// Ticks seen: x without `x=`.
    row: u64,
    m: CoMoments,
}

impl RollCo {
    pub(crate) fn new(kind: u8, n: usize, has_x: bool) -> Self {
        RollCo { kind, n, has_x, bx: Slots::new(n, 0.0), by: Slots::new(n, 0.0), head: 0, count: 0, nans: 0, infs: 0, row: 0,
                 m: CoMoments::new() }
    }

    #[inline(always)]
    pub fn step(&mut self, y: f64, x: f64) -> f64 {
        let x = if self.has_x {
            x
        } else {
            let v = self.row as f64;
            self.row += 1;
            v
        };
        let n = self.n;
        if self.count == n {
            let (ox, oy) = (self.bx.get(self.head), self.by.get(self.head));
            match pair_kind(ox, oy) {
                1 => self.nans -= 1,
                2 => self.infs -= 1,
                _ => self.m.remove(ox, oy),
            }
        } else {
            self.count += 1;
        }
        self.bx.set(self.head, x);
        self.by.set(self.head, y);
        match pair_kind(x, y) {
            1 => self.nans += 1,
            2 => self.infs += 1,
            _ => self.m.add(x, y),
        }
        self.head += 1;
        if self.head == n {
            self.head = 0;
            if self.count == n {
                // periodic exact recompute, oldest first (head 0 is the oldest)
                let RollCo { bx, by, m, .. } = self;
                m.recompute(bx.written().iter().zip(by.written()).map(|(&a, &b)| (a, b)).filter(|&(a, b)| pair_kind(a, b) == 0));
            }
        }
        if self.count < n || self.nans > 0 || self.infs > 0 {
            return NAN;
        }
        self.m.value(self.kind, self.has_x, x, y)
    }

    /// The column schedule: `step` over each pair, with the steady state (full
    /// window, every pair in it complete and finite, no recompute due, a finite
    /// pair arriving) in a tighter loop. That loop does exactly what `step`
    /// does there, in the same order: `remove` with k = n - 1 (so never the
    /// k = 0 reset), `add` with k = n (so never a new pivot), then the same
    /// output, as `RollVar::run`.
    pub fn run(&mut self, ys: &[f64], xs: &[f64], out: &mut [f64]) {
        let n = self.n;
        let mut i = 0;
        while i < ys.len() {
            if self.count == n && self.nans == 0 && self.infs == 0 {
                // stop before the tick that wraps the head (it recomputes) and at a pair that isn't finite
                let (mut m, mut head, mut row) = (self.m, self.head, self.row);
                let (kind, has_x) = (self.kind, self.has_x);
                // the window is full, so every slot is written
                let (bx, by) = (&mut self.bx.written_mut()[..n], &mut self.by.written_mut()[..n]);
                while i < ys.len() && head + 1 < n {
                    let y = ys[i];
                    let x = if has_x { xs[i] } else { row as f64 };
                    if !(x.is_finite() && y.is_finite()) {
                        break;
                    }
                    if !has_x {
                        row += 1;
                    }
                    m.remove(bx[head], by[head]);
                    bx[head] = x;
                    by[head] = y;
                    m.add(x, y);
                    head += 1;
                    out[i] = m.value(kind, has_x, x, y);
                    i += 1;
                }
                (self.m, self.head, self.row) = (m, head, row);
                if i == ys.len() {
                    break;
                }
            }
            out[i] = self.step(ys[i], xs[i]);
            i += 1;
        }
    }

    pub(crate) fn save(&self, w: &mut Writer) {
        for i in 0..self.n {
            w.f64(self.bx.get(i));
            w.f64(self.by.get(i));
        }
        w.usize(self.head);
        w.usize(self.count);
        w.usize(self.nans);
        w.usize(self.infs);
        w.usize(self.m.k);
        w.u64(if planted(Bug::RegressionCounterNotSaved) { 0 } else { self.row });
        self.m.save(w);
    }

    pub(crate) fn load(&mut self, r: &mut Reader) -> Loaded {
        let n = self.n;
        // all n pairs are kept, the room following the bytes read (`Slots::load`)
        self.bx.clear();
        self.by.clear();
        for _ in 0..n {
            let (x, y) = (r.f64()?, r.f64()?);
            self.bx.load_next(x);
            self.by.load_next(y);
        }
        self.head = r.usize()?;
        self.count = r.usize()?;
        self.nans = r.usize()?;
        self.infs = r.usize()?;
        let k = r.usize()?;
        self.row = r.u64()?;
        self.m.load(r)?;
        self.m.k = k;
        let (head, count) = (self.head, self.count);
        r.check(head < n && count <= n && (count == n || head == count), "a ring position outside its buffer")?;
        r.check(self.row <= MAX_RUN, "a row counter out of range")?;
        let (bx, by) = (self.bx.written(), self.by.written());
        let kinds = |want: u8| (0..count).filter(|&i| pair_kind(bx[i], by[i]) == want).count();
        r.check(self.nans == kinds(1) && self.infs == kinds(2) && k == kinds(0), "pair counts that don't match the window")?;
        // the window's slots, oldest first
        let order = (0..count).map(|j| if count == n { (head + j) % n } else { j });
        self.m.check_runs(r, order.clone().map(|i| (bx[i], by[i])).filter(|&(a, b)| pair_kind(a, b) == 0))?;
        if !self.has_x {
            // the counter's last values, oldest first
            let first = self.row.checked_sub(count as u64);
            let ok = first.map_or(false, |f| order.enumerate().all(|(j, i)| bx[i] == (f + j as u64) as f64));
            r.check(ok, "a row counter that doesn't match the window")?;
        }
        Ok(())
    }
}

/// `RollCo` over a time window `(t - w, t]`: incomplete pairs are skipped,
/// NaN with fewer than two pairs or while an infinity is in the window.
/// Without `x=`, x is the time (µs). Exact recompute whenever as many steps
/// have passed as the window holds pairs (as `TimeVar`).
#[derive(Debug)]
pub struct TimeCo {
    kind: u8,
    w: f64,
    has_x: bool,
    /// `(t, x, y)`: complete pairs.
    dq: VecDeque<(f64, f64, f64)>,
    infs: usize,
    since: usize,
    m: CoMoments,
}

impl Clone for TimeCo {
    fn clone(&self) -> Self {
        TimeCo { dq: clone_deque(&self.dq, self.dq.capacity()), ..*self }
    }
}

impl TimeCo {
    pub(crate) fn new(kind: u8, w: f64, has_x: bool) -> Self {
        TimeCo { kind, w, has_x, dq: VecDeque::new(), infs: 0, since: 0, m: CoMoments::new() }
    }

    /// Room for `n` points without allocating (`Stream::reserve_time_windows`).
    pub fn reserve(&mut self, n: usize) {
        self.dq.reserve(n.saturating_sub(self.dq.len()));
    }

    #[inline(always)]
    pub fn step(&mut self, y: f64, x: f64, t: f64) -> f64 {
        if t.is_nan() {
            return NAN;
        }
        let x = if self.has_x { x } else { t };
        let edge = t - self.w;
        while let Some(&(t0, ox, oy)) = self.dq.front() {
            if t0 > edge {
                break;
            }
            self.dq.pop_front();
            if pair_kind(ox, oy) == 0 {
                self.m.remove(ox, oy);
            } else {
                self.infs -= 1;
            }
        }
        let kind = pair_kind(x, y);
        if kind != 1 {
            self.dq.push_back((t, x, y));
            if kind == 0 {
                self.m.add(x, y);
            } else {
                self.infs += 1;
            }
        }
        self.since += 1;
        if self.since >= self.dq.len() {
            self.since = 0;
            let TimeCo { dq, m, .. } = self;
            m.recompute(dq.iter().map(|&(_, a, b)| (a, b)).filter(|&(a, b)| pair_kind(a, b) == 0));
        }
        if self.infs > 0 || self.m.k < 2 {
            return NAN;
        }
        self.m.value(self.kind, self.has_x, x, y)
    }

    pub(crate) fn save(&self, w: &mut Writer) {
        w.usize(self.dq.len());
        for &(t, x, y) in &self.dq {
            w.f64(t);
            w.f64(x);
            w.f64(y);
        }
        w.usize(self.infs);
        w.usize(self.since);
        w.usize(self.m.k);
        self.m.save(w);
    }

    pub(crate) fn load(&mut self, r: &mut Reader) -> Loaded {
        let points = r.len(24)?;
        self.dq.clear();
        for _ in 0..points {
            let (t, x, y) = (r.f64()?, r.f64()?, r.f64()?);
            r.check(!t.is_nan() && pair_kind(x, y) != 1 && (self.has_x || x == t), "a window point that can't be there")?;
            self.dq.push_back((t, x, y));
        }
        self.infs = r.usize()?;
        self.since = r.usize()?;
        let k = r.usize()?;
        self.m.load(r)?;
        self.m.k = k;
        let finite = self.dq.iter().filter(|p| pair_kind(p.1, p.2) == 0).count();
        r.check(k == finite && self.infs == self.dq.len() - finite, "pair counts that don't match the window")?;
        self.m.check_runs(r, self.dq.iter().map(|&(_, a, b)| (a, b)).filter(|&(a, b)| pair_kind(a, b) == 0))?;
        r.check(self.since < self.dq.len().max(1), "a recompute counter out of range")
    }
}

/// The two co-moment kernels: args `(y, x)`, and the timestamp for a time window.
#[derive(Clone, Debug)]
pub enum Co {
    Roll(RollCo),
    Time(TimeCo),
}

impl Co {
    #[inline(always)]
    pub fn step(&mut self, y: f64, x: f64, t: f64) -> f64 {
        match self {
            Co::Roll(k) => k.step(y, x),
            Co::Time(k) => k.step(y, x, t),
        }
    }

    pub fn tag(&self) -> u8 {
        match self {
            Co::Roll(_) => TAG_RCO,
            Co::Time(_) => TAG_TRCO,
        }
    }

    pub fn reserve(&mut self, n: usize) {
        if let Co::Time(k) = self {
            k.reserve(n);
        }
    }

    pub(crate) fn save(&self, w: &mut Writer) {
        match self {
            Co::Roll(k) => k.save(w),
            Co::Time(k) => k.save(w),
        }
    }

    pub(crate) fn load(&mut self, r: &mut Reader) -> Loaded {
        match self {
            Co::Roll(k) => k.load(r),
            Co::Time(k) => k.load(r),
        }
    }

    /// Column schedule: the same `step` over the whole history (`ts` is empty for a count window).
    pub fn run(&mut self, ys: &[f64], xs: &[f64], ts: &[f64], out: &mut [f64]) {
        match self {
            Co::Roll(k) => k.run(ys, xs, out),
            Co::Time(k) => {
                for (((o, &y), &x), &t) in out.iter_mut().zip(ys).zip(xs).zip(ts) {
                    *o = k.step(y, x, t);
                }
            }
        }
    }
}

// ------------------------------------------------------------ rings: mean deviation and weighted sums

/// A ring of the last `n` values with the NaN count: NaN until `n` are seen and while a NaN is inside.
#[derive(Clone, Debug)]
struct Ring {
    n: usize,
    buf: Slots<f64>,
    head: usize,
    count: usize,
    nans: usize,
}

impl Ring {
    fn new(n: usize) -> Self {
        Ring { n, buf: Slots::new(n, 0.0), head: 0, count: 0, nans: 0 }
    }

    /// Add `x`; true when the window is full and NaN-free. `head` is then the oldest value.
    #[inline(always)]
    fn push(&mut self, x: f64) -> bool {
        let n = self.n;
        if self.count == n {
            if self.buf.get(self.head).is_nan() {
                self.nans -= 1;
            }
        } else {
            self.count += 1;
        }
        self.buf.set(self.head, x);
        if x.is_nan() {
            self.nans += 1;
        }
        self.head += 1;
        if self.head == n {
            self.head = 0;
        }
        self.count == n && self.nans == 0
    }

    fn save(&self, w: &mut Writer) {
        self.buf.save(w);
        w.usize(self.head);
        w.usize(self.count);
        w.usize(self.nans);
    }

    fn load(&mut self, r: &mut Reader) -> Loaded {
        self.buf.load(r)?;
        self.head = r.usize()?;
        self.count = r.usize()?;
        self.nans = r.usize()?;
        check_ring(r, self.buf.written(), self.head, self.count, self.nans).map(|_| ())
    }
}

/// Mean absolute deviation around the window's mean (Pine's `ta.dev`, §3.3):
/// two compensated passes over the ring, oldest first. O(n). Exactly 0 on a flat
/// window (§13).
#[derive(Clone, Debug)]
pub struct RollMeanDev {
    r: Ring,
}

impl RollMeanDev {
    pub(crate) fn new(n: usize) -> Self {
        RollMeanDev { r: Ring::new(n) }
    }

    #[inline(always)]
    pub fn step(&mut self, x: f64) -> f64 {
        if !self.r.push(x) {
            return NAN;
        }
        let Ring { n, buf, head, .. } = &self.r;
        let (n, head, buf) = (*n, *head, buf.written()); // full: every slot written
        let oldest_first = buf[head..].iter().chain(&buf[..head]);
        if x.is_finite() && buf.iter().all(|&v| v == x) {
            return 0.0;
        }
        let mut s = Neumaier::default();
        for &v in oldest_first.clone() {
            s.add(v);
        }
        let m = s.value() / n as f64;
        let mut d = Neumaier::default();
        for &v in oldest_first {
            d.add((v - m).abs());
        }
        d.value() / n as f64
    }

    pub(crate) fn save(&self, w: &mut Writer) {
        self.r.save(w);
    }

    pub(crate) fn load(&mut self, r: &mut Reader) -> Loaded {
        self.r.load(r)
    }
}

/// Sample skewness or excess kurtosis, pandas' bias-corrected formulas from
/// central moments (design 0040, §3.9): compensated passes over the ring,
/// oldest first, as `RollMeanDev`: the mean, the largest deviation (which
/// scales them all), the mean's rounding (subtracted from every deviation),
/// then the moments, clamped to the statistic's exact bounds. O(n). NaN on a
/// window of identical values.
#[derive(Clone, Debug)]
pub struct RollMoment {
    r: Ring,
    kurt: bool,
}

impl RollMoment {
    pub(crate) fn new(n: usize, kurt: bool) -> Self {
        RollMoment { r: Ring::new(n), kurt }
    }

    #[inline(always)]
    pub fn step(&mut self, x: f64) -> f64 {
        if !self.r.push(x) {
            return NAN;
        }
        let Ring { n, buf, head, .. } = &self.r;
        let (n, head, buf) = (*n, *head, buf.written()); // full: every slot written
        let first = buf[head];
        if buf.iter().all(|&v| v == first) {
            return NAN;
        }
        let oldest_first = buf[head..].iter().chain(&buf[..head]);
        let mut s = Neumaier::default();
        for &v in oldest_first.clone() {
            s.add(v);
        }
        let m = s.value() / n as f64;
        // the largest |x - m|: deviations are scaled by it, so d⁴ can't overflow nor d² underflow
        let mut top = 0.0;
        for &v in oldest_first.clone() {
            let a = (v - m).abs();
            if a > top {
                top = a;
            }
        }
        if top == 0.0 {
            return NAN;
        }
        // the mean's own rounding: Σ(x - m) isn't 0, and on a near-flat window it is the spread
        let mut r = Neumaier::default();
        for &v in oldest_first.clone() {
            r.add((v - m) / top);
        }
        let e = r.value() / n as f64;
        let (mut s2, mut s3, mut s4) = (Neumaier::default(), Neumaier::default(), Neumaier::default());
        for &v in oldest_first {
            let d = (v - m) / top - e;
            let d2 = d * d;
            s2.add(d2);
            s3.add(d2 * d);
            s4.add(d2 * d2);
        }
        let k = n as f64; // s2 > 0: one |d| is about 1, the largest scaled deviation
        let m2 = s2.value() / k;
        let (g, lo, hi) = if self.kurt {
            let m4 = s4.value() / k;
            let g = ((k * k - 1.0) * m4 / (m2 * m2) - 3.0 * (k - 1.0) * (k - 1.0)) / ((k - 2.0) * (k - 3.0));
            (g, -2.0 * (k - 1.0) / (k - 3.0), k)
        } else {
            let g = (k * (k - 1.0)).sqrt() / (k - 2.0) * (s3.value() / k) / (m2 * m2.sqrt());
            (g, -k.sqrt(), k.sqrt())
        };
        // the bounds, both reached (a two-point window), can be passed by rounding: clamp to them
        if g > hi {
            hi
        } else if g < lo {
            lo
        } else {
            g
        }
    }

    pub(crate) fn save(&self, w: &mut Writer) {
        self.r.save(w);
    }

    pub(crate) fn load(&mut self, r: &mut Reader) -> Loaded {
        self.r.load(r)
    }
}

/// `Σ wᵢ · x[t - n + 1 + i]`, the weights oldest first (§3.4): one pass
/// newest first, multiply then add (never fused), from 0.0. O(n).
#[derive(Clone, Debug)]
pub struct RollWeighted {
    r: Ring,
    w: Vec<f64>,
}

impl RollWeighted {
    /// `w`: the `n` weights, oldest first.
    pub(crate) fn new(w: Vec<f64>) -> Self {
        RollWeighted { r: Ring::new(w.len()), w }
    }

    #[inline(always)]
    pub fn step(&mut self, x: f64) -> f64 {
        if !self.r.push(x) {
            return NAN;
        }
        let head = self.r.head; // one past the newest
        let (before, after) = self.r.buf.written().split_at(head); // full: every slot written
        let mut acc = 0.0;
        // newest first: the slots before `head` backwards, then the ones from the end back to `head`
        for (&wi, &v) in self.w.iter().rev().zip(before.iter().rev().chain(after.iter().rev())) {
            acc += wi * v;
        }
        acc
    }

    pub(crate) fn save(&self, w: &mut Writer) {
        self.r.save(w);
    }

    pub(crate) fn load(&mut self, r: &mut Reader) -> Loaded {
        self.r.load(r)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::panic)]
    use super::*;

    #[test]
    fn nearest_rank_snaps_to_the_decimal_written() {
        let s: Vec<f64> = (0..100).map(f64::from).collect();
        assert_eq!(quantile_of(&s, 0.07, INTERP_NEAREST_RANK), 6.0);
        let s: Vec<f64> = (0..10).map(f64::from).collect();
        assert_eq!(quantile_of(&s, 0.19, INTERP_NEAREST_RANK), 1.0);
        assert_eq!(quantile_of(&s, 0.5, INTERP_NEAREST_RANK), 4.0);
        assert_eq!(quantile_of(&s, 0.0, INTERP_NEAREST_RANK), 0.0);
        assert_eq!(quantile_of(&s, 1.0, INTERP_NEAREST_RANK), 9.0);
    }

    #[test]
    fn weighted_is_newest_first() {
        let mut k = RollWeighted::new(vec![1.0, 10.0, 100.0]);
        let out: Vec<f64> = [1.0, 2.0, 3.0, 4.0, 5.0].iter().map(|&x| k.step(x)).collect();
        assert!(out[0].is_nan() && out[1].is_nan());
        assert_eq!(&out[2..], &[321.0, 432.0, 543.0]);
    }

    #[test]
    fn zeros_stay_apart_in_the_sorted_window() {
        let mut s = Vec::with_capacity(4);
        for x in [0.0, -0.0, 0.0, -0.0] {
            sorted_insert(&mut s, x);
        }
        sorted_remove(&mut s, 0.0);
        assert_eq!(s.iter().filter(|v| v.is_sign_negative()).count(), 2);
    }
}
