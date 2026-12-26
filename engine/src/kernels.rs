//! Operator kernels.
//!
//! Every stateful operator is a struct with a single `step(x) -> y` method.
//! Backtests call it over a whole column; live trading calls it once per tick.
//! Because it is the *same function* receiving the *same inputs in the same
//! order*, the two modes agree bit for bit.
//!
//! These mirror `python/weir/engine_py.py` operation for operation.
//!
//! On the tick path (design 0006, §4.2): no `unwrap`, `expect`, `panic!` or
//! `unreachable!` (denied below); indexing is in range by construction (the
//! parser's checks, noted where it matters).
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable)]

use std::collections::VecDeque;

use crate::calendar::{Cursor, Table};
use crate::cs::{planted, Bug};
use crate::rolling::{RollMeanDev, RollMoment, RollOrder, RollWeighted, TimeOrder, TAG_RMDEV, TAG_RMOM, TAG_RORD,
                     TAG_RWSUM, TAG_TRORD};
use crate::snapshot::{Reader, SnapshotError, Writer};

pub(crate) type Loaded = Result<(), SnapshotError>;

/// The largest tick counter a snapshot may hold (`RollExt`, `BarsSince`,
/// `ExpStats`): far beyond any history, and far enough from the integer
/// limits that stepping on never overflows.
pub(crate) const MAX_COUNTER: i64 = 1 << 62;

/// How many of `v` are NaN.
pub(crate) fn nans_in(v: &[f64]) -> usize {
    v.iter().filter(|x| x.is_nan()).count()
}

/// Load a deque of pairs written as a length and then `2 * len` floats
/// (`save_pairs`); each pair must pass `ok`, and there may be at most `max`.
pub(crate) fn load_pairs<T: Copy>(dq: &mut VecDeque<T>, r: &mut Reader, max: usize, item: impl Fn(&mut Reader) -> Result<T, SnapshotError>,
                       ok: impl Fn(&T) -> bool) -> Loaded {
    let n = r.len(16)?;
    r.check(n <= max, "a window holds more points than it can")?;
    dq.clear();
    for _ in 0..n {
        let p = item(r)?;
        r.check(ok(&p), "a window point that can't be there")?;
        dq.push_back(p);
    }
    Ok(())
}

pub(crate) fn save_pairs(dq: &VecDeque<(f64, f64)>, w: &mut Writer) {
    w.usize(dq.len());
    for &(t, x) in dq {
        w.f64(t);
        w.f64(x);
    }
}

pub(crate) fn load_time_pairs(dq: &mut VecDeque<(f64, f64)>, r: &mut Reader) -> Loaded {
    // a time window holds non-NaN values at non-NaN timestamps
    load_pairs(dq, r, usize::MAX, |r| Ok((r.f64()?, r.f64()?)), |&(t, x)| !t.is_nan() && !x.is_nan())
}

pub const NAN: f64 = f64::NAN;

/// The bits of the one NaN every output is written as: the positive quiet
/// NaN, numpy's `np.nan`'s bits. (Re-exported, hidden, for the tests.)
pub const OUTPUT_NAN: u64 = 0x7ff8_0000_0000_0000;

/// `x` as an output is written (LUC-137): every NaN as [`OUTPUT_NAN`], every
/// other value as its own bits. Which NaN an operation returns isn't
/// specified: IEEE 754 leaves the choice between two NaN operands to the
/// hardware, an invalid operation's NaN is the platform's (`inf - inf` has
/// its sign bit set on x86, clear on arm64), and LLVM treats every NaN as
/// interchangeable, so it may fold a kernel's `NAN` into the propagated
/// operand, and swap the operands of `+`, differently in the column
/// schedule's vectorised loops than in the row schedule. Writing every NaN
/// as one NaN at the outputs makes them the same bits in both schedules, in
/// both engines and on every platform. Kernel state keeps its NaNs as they
/// are (snapshots store them bit for bit): no kernel reads a NaN's sign or
/// payload, so an output's numbers never depend on them.
///
/// The choice is made on the bits: a select between two integers, which
/// LLVM must keep as written (it may fold a float `if x.is_nan() { NAN }
/// else { f(x) }` into `f(x)`, since `f`'s NaN may be any NaN, but never a
/// select that returns `x`'s own bits). Branch-free: one float compare and a
/// blend per value. (A 64-bit integer test would compile to a branch, the
/// baseline x86-64 target having no 64-bit vector compare.)
#[inline(always)]
pub(crate) fn output(x: f64) -> f64 {
    f64::from_bits(if x.is_nan() { OUTPUT_NAN } else { x.to_bits() })
}

// ---------------------------------------------------------------- stateless

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UnOp {
    Neg,
    Abs,
    Sign,
    Log,
    Exp,
    Sqrt,
    Not,
    IsNan,
    Pow(f64),
    // design 0040 (IR 20)
    Floor,
    Ceil,
    /// numpy's `around` (§3.7): `(scale, true)` is `rint(x · scale) / scale`
    /// (decimals ≥ 0), `(scale, false)` is `rint(x / scale) · scale`.
    Round(f64, bool),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Min2,
    Max2,
    Gt,
    Ge,
    Lt,
    Le,
    Eq,
    Ne,
    And,
    Or,
    /// Python's float remainder, with the divisor's sign (design 0040, §3.6).
    Mod,
}

#[inline(always)]
fn b(v: bool) -> f64 {
    if v {
        1.0
    } else {
        0.0
    }
}

/// Round half to even, as C's `rint` (`f64::round_ties_even` is newer than
/// this crate's MSRV). `round` takes a tie away from zero; when that lands on
/// an odd number, `2x - r` is the even neighbour, exactly (`r - x` is exactly
/// ±0.5, and both are whole or half numbers below 2^53). The sign of a zero
/// result is `x`'s, as `rint` gives it.
#[inline(always)]
pub(crate) fn rint(x: f64) -> f64 {
    let r = x.round();
    let y = if (r - x).abs() == 0.5 && r % 2.0 != 0.0 { 2.0 * x - r } else { r };
    y.copysign(x)
}

#[inline(always)]
pub fn unary(op: UnOp, x: f64) -> f64 {
    match op {
        UnOp::Neg => -x,
        UnOp::Abs => x.abs(),
        UnOp::Sign => {
            if x.is_nan() {
                NAN
            } else if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        UnOp::Log => {
            if x.is_nan() || x < 0.0 {
                NAN
            } else if x == 0.0 {
                f64::NEG_INFINITY
            } else {
                x.ln()
            }
        }
        UnOp::Exp => x.exp(),
        UnOp::Sqrt => {
            if x.is_nan() || x < 0.0 {
                NAN
            } else {
                x.sqrt()
            }
        }
        UnOp::Not => {
            if x.is_nan() {
                NAN
            } else {
                b(x == 0.0)
            }
        }
        UnOp::IsNan => b(x.is_nan()),
        UnOp::Pow(k) => x.powf(k),
        UnOp::Floor => x.floor(),
        UnOp::Ceil => x.ceil(),
        UnOp::Round(scale, true) => rint(x * scale) / scale,
        UnOp::Round(scale, false) => rint(x / scale) * scale,
    }
}

#[inline(always)]
pub fn binary(op: BinOp, x: f64, y: f64) -> f64 {
    let any_nan = x.is_nan() || y.is_nan();
    match op {
        BinOp::Add => x + y,
        BinOp::Sub => x - y,
        BinOp::Mul => x * y,
        BinOp::Div => {
            if y != 0.0 {
                x / y
            } else if any_nan || x == 0.0 {
                NAN
            } else {
                f64::INFINITY.copysign(x) * 1.0f64.copysign(y)
            }
        }
        BinOp::Min2 => {
            if any_nan {
                NAN
            } else if x <= y {
                x
            } else {
                y
            }
        }
        BinOp::Max2 => {
            if any_nan {
                NAN
            } else if x >= y {
                x
            } else {
                y
            }
        }
        BinOp::Gt => if any_nan { NAN } else { b(x > y) },
        BinOp::Ge => if any_nan { NAN } else { b(x >= y) },
        BinOp::Lt => if any_nan { NAN } else { b(x < y) },
        BinOp::Le => if any_nan { NAN } else { b(x <= y) },
        BinOp::Eq => if any_nan { NAN } else { b(x == y) },
        BinOp::Ne => if any_nan { NAN } else { b(x != y) },
        BinOp::And => if any_nan { NAN } else { b(x != 0.0 && y != 0.0) },
        BinOp::Or => if any_nan { NAN } else { b(x != 0.0 || y != 0.0) },
        BinOp::Mod => {
            if any_nan || y == 0.0 || x.is_infinite() {
                return NAN;
            }
            let r = x % y; // C's `fmod`: exact
            if r == 0.0 {
                0.0f64.copysign(y)
            } else if (y < 0.0) != (r < 0.0) {
                r + y
            } else {
                r
            }
        }
    }
}

#[inline(always)]
pub fn select(c: f64, x: f64, y: f64) -> f64 {
    if c.is_nan() {
        NAN
    } else if c != 0.0 {
        x
    } else {
        y
    }
}

/// A copy of `d` with room for `cap` points (at least its own length).
/// `VecDeque::clone` keeps only `len` slots, and every stream starts as a
/// clone of the parsed program, so the kernels with a deque clone through
/// this to keep the room they reserved: the tick path then never grows it
/// (design 0006, D6).
pub(crate) fn clone_deque<T: Copy>(d: &VecDeque<T>, cap: usize) -> VecDeque<T> {
    let mut c = VecDeque::with_capacity(cap.max(d.len()));
    c.extend(d.iter().copied());
    c
}

/// A copy of `v` with the room it reserved, as `clone_deque`.
pub(crate) fn clone_vec<T: Copy>(v: &Vec<T>) -> Vec<T> {
    let mut c = Vec::with_capacity(v.capacity());
    c.extend_from_slice(v);
    c
}

// ---------------------------------------------------------------- fixed point

pub(crate) const MAX_TICKS: i64 = 1 << 53;

/// Out-of-range results from one execution, kept outside the signal columns.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Overflow {
    pub count: u64,
    /// Zero-based and meaningful when count is nonzero.
    pub first_row: usize,
}

impl Overflow {
    #[inline]
    pub(crate) fn record(&mut self, row: usize) -> f64 {
        self.first_row = if self.count == 0 { row } else { self.first_row.min(row) };
        self.count += 1;
        NAN
    }

    #[inline]
    pub(crate) fn checked(&mut self, ticks: i128, row: usize) -> f64 {
        if (-i128::from(MAX_TICKS)..=i128::from(MAX_TICKS)).contains(&ticks) {
            ticks as f64
        } else {
            self.record(row)
        }
    }
}

/// A broker level this close to a grid point, relative to its tick count, is
/// on the grid (`ticks.LEVEL_SNAP`); the window never exceeds `LEVEL_SNAP_MAX`
/// ticks.
pub(crate) const LEVEL_SNAP: f64 = 1.0 / (1u64 << 36) as f64;
const LEVEL_SNAP_MAX: f64 = 1.0 / 16.0;

/// A positive tick size `p / q` with `p, q <= 2^53`. The IR parser rejects
/// larger components, as the Python compiler does (W0210), so every
/// conversion runs in fixed-size integers and never allocates.
#[derive(Clone, Copy, Debug)]
pub struct TickScale {
    p: i64,
    q: i64,
}

/// A finite value that isn't a whole number: on a tick grid, a count that is no tick (design 0020, phase 3).
#[inline]
pub(crate) fn fractional(x: f64) -> bool {
    x.is_finite() && x.fract() != 0.0
}

impl TickScale {
    /// `None` unless `0 < p, q <= 2^53`.
    pub(crate) fn new(p: i64, q: i64) -> Option<Self> {
        let ok = |n: i64| (1..=MAX_TICKS).contains(&n);
        (ok(p) && ok(q)).then_some(Self { p, q })
    }

    /// `ticks * p / q`, rounded once. `ticks` is at most 2^64 in magnitude
    /// (a difference of two `i64` tick counts), so the product fits in 117 bits.
    /// A tick count that may be fractional as a price, `(v * p) / q` in floats (design 0039, §3.2's `price(v)` of
    /// a ticked cost series; `engine_py.series_price`).
    #[inline]
    pub(crate) fn count_to_price(&self, v: f64) -> f64 {
        (v * self.p as f64) / self.q as f64
    }

    pub(crate) fn ticks_to_price(&self, ticks: i128) -> f64 {
        let numerator = ticks * i128::from(self.p);
        if (-i128::from(MAX_TICKS)..=i128::from(MAX_TICKS)).contains(&numerator) {
            return numerator as f64 / self.q as f64;
        }
        // Round once, even when the integer product cannot fit in an f64.
        let magnitude = ratio_to_f64(numerator.unsigned_abs(), self.q as u128);
        if numerator < 0 { -magnitude } else { magnitude }
    }

    pub(crate) fn price_to_ticks(&self, price: f64, overflow: &mut Overflow, row: usize) -> f64 {
        if price.is_nan() {
            return NAN;
        }
        if !price.is_finite() {
            return overflow.record(row);
        }
        // Keep the two roundings, in this order, as in ticks._scale_scalar.
        let scaled = (price * self.q as f64) / self.p as f64;
        if scaled.abs() > MAX_TICKS as f64 {
            return overflow.record(row);
        }
        let whole = scaled.floor();
        let ticks = whole as i128 + i128::from(scaled - whole >= 0.5);
        overflow.checked(ticks, row)
    }

    /// A float order level to ticks, against the trader (design 0002, D7), as
    /// `ticks.level_to_ticks`: up for a level reached by a rise (a buy stop, a
    /// sell limit), else down, after snapping a level within `LEVEL_SNAP` of a
    /// grid point (relative to its tick count, at most `LEVEL_SNAP_MAX` ticks)
    /// to that point.
    pub(crate) fn level_to_ticks(&self, price: f64, up: bool, overflow: &mut Overflow, row: usize) -> f64 {
        if price.is_nan() {
            return NAN;
        }
        if !price.is_finite() {
            return overflow.record(row);
        }
        // Keep the two roundings, in this order, as in ticks._scale_scalar.
        let scaled = (price * self.q as f64) / self.p as f64;
        if scaled.abs() > MAX_TICKS as f64 {
            return overflow.record(row);
        }
        let whole = scaled.floor();
        let nearest = whole + if scaled - whole >= 0.5 { 1.0 } else { 0.0 };
        let ticks = if (scaled - nearest).abs() <= (nearest.abs() * LEVEL_SNAP).min(LEVEL_SNAP_MAX) {
            nearest
        } else if up {
            whole + 1.0
        } else {
            whole
        };
        overflow.checked(ticks as i128, row)
    }

    /// `level_to_ticks` without its ±2^53 check, as Python's `ticks.level_to_ticks`: the tick count as a float,
    /// infinite or beyond ±2^53 off the grid, NaN for NaN. Design 0022's liquidation level reads it: a level
    /// beyond the grid is "always reached" or "none", never a tick overflow (§12).
    pub(crate) fn level_ticks_raw(&self, price: f64, up: bool) -> f64 {
        if !price.is_finite() {
            return price;
        }
        let scaled = (price * self.q as f64) / self.p as f64;
        if !scaled.is_finite() {
            return scaled;
        }
        let whole = scaled.floor();
        let nearest = whole + if scaled - whole >= 0.5 { 1.0 } else { 0.0 };
        if (scaled - nearest).abs() <= (nearest.abs() * LEVEL_SNAP).min(LEVEL_SNAP_MAX) {
            nearest
        } else if up {
            whole + 1.0
        } else {
            whole
        }
    }

    /// `weight * (delta ticks as a price)`, rounding the integer product
    /// `delta * p` once to f64, as the Python broker's `_money_move`.
    /// `delta` is a difference of two `i64` tick counts, so it is held in an
    /// `i128` (no overflow for any input bits) and the product fits in 117 bits.
    pub(crate) fn money_move(&self, weight: f64, delta: i128) -> f64 {
        (weight * (delta * i128::from(self.p)) as f64) / self.q as f64
    }

    /// `money_move` from a fractional tick difference (design 0020: an average price after a split is a fraction
    /// of a tick), in floats: `(weight * (delta * p)) / q` (`engine_py.Broker._money_move`).
    #[inline]
    pub(crate) fn money_move_frac(&self, weight: f64, delta: f64) -> f64 {
        (weight * (delta * self.p as f64)) / self.q as f64
    }
}

/// The scale of a `retick` from one tick size to another: `source / target`,
/// in lowest terms. Both ticks have components of at most 2^53, so the scale's
/// components fit in 106 bits.
#[derive(Clone, Copy, Debug)]
pub struct Retick {
    num: u128,
    den: u128,
}

impl Retick {
    pub(crate) fn new(source: TickScale, target: TickScale) -> Self {
        let num = source.p as u128 * target.q as u128;
        let den = source.q as u128 * target.p as u128;
        let g = gcd(num, den);
        Self { num: num / g, den: den / g }
    }

    /// Nearest tick of the target size, ties up, as `ticks.price_to_ticks`.
    fn apply(&self, ticks: i64, overflow: &mut Overflow, row: usize) -> f64 {
        let (num, den) = (self.num, self.den);
        let (q, r) = if num <= MAX_TICKS as u128 && den <= MAX_TICKS as u128 {
            // ordinary tick sizes: the product fits in 117 bits
            let x = u128::from(ticks.unsigned_abs()) * num;
            (Some(x / den), x % den)
        } else {
            let (hi, lo) = mul_wide(u128::from(ticks.unsigned_abs()), num);
            div_wide(hi, lo, den)
        };
        // floor division of a signed numerator, then round half up
        let Some(q) = q.and_then(|q| i128::try_from(q).ok()) else {
            return overflow.record(row);
        };
        let (whole, rem) = if ticks >= 0 || r == 0 { (if ticks >= 0 { q } else { -q }, r) } else { (-q - 1, den - r) };
        overflow.checked(whole + i128::from(rem * 2 >= den), row)
    }
}

pub(crate) fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The full 256-bit product `a * b`, as `(high, low)` halves.
fn mul_wide(a: u128, b: u128) -> (u128, u128) {
    const LO: u128 = u64::MAX as u128;
    let (a1, a0, b1, b0) = (a >> 64, a & LO, b >> 64, b & LO);
    let (p00, p01, p10, p11) = (a0 * b0, a0 * b1, a1 * b0, a1 * b1);
    let mid = (p00 >> 64) + (p01 & LO) + (p10 & LO);
    let lo = (p00 & LO) | (mid << 64);
    let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
    (hi, lo)
}

/// `(high * 2^128 + low) / d` and its remainder, for `0 < d < 2^127`. The
/// quotient is `None` when it does not fit in a `u128`. Long division one bit
/// at a time: only exotic tick pairs take this path.
fn div_wide(hi: u128, lo: u128, d: u128) -> (Option<u128>, u128) {
    let (mut q_hi, mut q_lo, mut r) = (0u128, 0u128, 0u128);
    for i in (0..256).rev() {
        let bit = if i >= 128 { (hi >> (i - 128)) & 1 } else { (lo >> i) & 1 };
        r = (r << 1) | bit; // r < d < 2^127, so this cannot overflow
        if r >= d {
            r -= d;
            if i >= 128 { q_hi |= 1 << (i - 128) } else { q_lo |= 1 << i }
        }
    }
    ((q_hi == 0).then_some(q_lo), r)
}

/// `n / d` rounded once to the nearest `f64` (ties to even), as Python's
/// `int / int`. Needs `0 < n < 2^120` and `0 < d < 2^64`.
fn ratio_to_f64(n: u128, d: u128) -> f64 {
    let (bn, bd) = (128 - n.leading_zeros() as i32, 128 - d.leading_zeros() as i32);
    // scale so the quotient has 55 or 56 bits: 53 for the mantissa, then a guard bit
    let s = 55 + bd - bn;
    let (num, den) = if s >= 0 { (n << s, d) } else { (n, d << -s) };
    let (mut q, rem) = (num / den, num % den);
    let mut sticky = rem != 0;
    let mut e = -s;
    if q >= 1 << 55 {
        sticky |= q & 1 != 0;
        q >>= 1;
        e += 1;
    }
    let guard = (q >> 1) & 1 != 0;
    sticky |= q & 1 != 0;
    let mut m = q >> 2;
    e += 2;
    if guard && (sticky || m & 1 != 0) {
        m += 1;
        if m == 1 << 53 {
            m >>= 1;
            e += 1;
        }
    }
    m as f64 * f64::from_bits(((1023 + e) as u64) << 52)
}

#[derive(Debug)]
pub struct IntRollSum {
    window: VecDeque<f64>,
    size: usize,
    missing: usize,
    total: i128,
}

impl Clone for IntRollSum {
    fn clone(&self) -> Self {
        let window = clone_deque(&self.window, self.window.capacity());
        Self { window, size: self.size, missing: self.missing, total: self.total }
    }
}

impl IntRollSum {
    pub(crate) fn new(size: usize) -> Self {
        Self { window: VecDeque::with_capacity(size.min(EAGER_POINTS)), size, missing: 0, total: 0 }
    }

    fn step(&mut self, x: f64, overflow: &mut Overflow, row: usize) -> f64 {
        if self.window.len() == self.size {
            if let Some(old) = self.window.pop_front() {
                self.missing -= usize::from(old.is_nan());
                self.total -= old as i64 as i128; // NaN casts to zero
            }
        }
        let need = self.window.len() + 1;
        grow_deque(&mut self.window, need, self.size);
        self.window.push_back(x);
        self.missing += usize::from(x.is_nan());
        self.total += x as i64 as i128;
        if self.window.len() < self.size || self.missing != 0 {
            NAN
        } else {
            overflow.checked(self.total, row)
        }
    }

    fn save(&self, w: &mut Writer) {
        w.usize(self.window.len());
        for &x in &self.window {
            w.f64(x);
        }
        w.usize(self.missing);
        w.i128(self.total);
    }

    fn load(&mut self, r: &mut Reader) -> Loaded {
        let n = r.len(8)?;
        r.check(n <= self.size, "a window holds more points than it can")?;
        self.window.clear();
        for _ in 0..n {
            let x = r.f64()?;
            let need = self.window.len() + 1;
            grow_deque(&mut self.window, need, self.size);
            self.window.push_back(x);
        }
        self.missing = r.usize()?;
        self.total = r.i128()?;
        let (missing, total) =
            self.window.iter().fold((0, 0i128), |(m, t), &x| (m + usize::from(x.is_nan()), t + x as i64 as i128));
        r.check(self.missing == missing && self.total == total, "a rolling sum that doesn't match its window")
    }
}

#[derive(Clone, Debug)]
pub enum Fixed {
    Add,
    Sub,
    Mul(i64),
    CumSum(i128),
    RollSum(IntRollSum),
    TickToPrice(TickScale),
    PriceToTick(TickScale),
    Retick(Retick),
}

impl Fixed {
    /// Multiply by an integer factor. `None` stands for a factor outside `i64`,
    /// with its sign: beyond `±(2^53 + 1)` every result but zero overflows.
    pub(crate) fn multiplier(factor: Result<i64, bool>) -> Self {
        let bound = MAX_TICKS + 1;
        Self::Mul(factor.unwrap_or_else(|negative| if negative { -bound } else { bound }))
    }

    #[inline]
    pub(crate) fn step(&mut self, x: f64, y: f64, overflow: &mut Overflow, row: usize) -> f64 {
        // Valid tick inputs fit through i64 exactly. i128 also holds the sum of
        // a full usize-length history of such values, even across overflowing rows.
        let ticks = || x as i64 as i128;
        match self {
            Self::RollSum(sum) => sum.step(x, overflow, row),
            _ if x.is_nan() => NAN,
            Self::Add if !y.is_nan() => overflow.checked(ticks() + y as i64 as i128, row),
            Self::Sub if !y.is_nan() => overflow.checked(ticks() - y as i64 as i128, row),
            Self::Add | Self::Sub => NAN,
            Self::Mul(factor) => overflow.checked(ticks() * i128::from(*factor), row),
            Self::CumSum(total) => {
                *total += ticks();
                overflow.checked(*total, row)
            }
            // design 0020: a fractional count (a broker's average price after a split) is no tick: in floats
            Self::TickToPrice(scale) if fractional(x) => scale.count_to_price(x),
            Self::TickToPrice(scale) => scale.ticks_to_price(i128::from(x as i64)),
            Self::PriceToTick(scale) if x.is_finite() => scale.price_to_ticks(x, overflow, row),
            Self::PriceToTick(_) => overflow.record(row),
            Self::Retick(scale) => scale.apply(x as i64, overflow, row),
        }
    }

    /// The snapshot tag of a fixed-point kernel: only the cumulative and
    /// rolling sums keep state.
    pub(crate) fn tag(&self) -> u8 {
        match self {
            Self::CumSum(_) => 20,
            Self::RollSum(_) => 21,
            _ => 0,
        }
    }

    pub(crate) fn save(&self, w: &mut Writer) {
        match self {
            Self::CumSum(total) => w.i128(*total),
            Self::RollSum(sum) => sum.save(w),
            _ => {}
        }
    }

    pub(crate) fn load(&mut self, r: &mut Reader) -> Loaded {
        match self {
            Self::CumSum(total) => {
                *total = r.i128()?;
                // a history of i64 tick counts sums to well within 2^126; stepping on can't overflow
                r.check(total.unsigned_abs() <= 1 << 126, "a cumulative sum out of range")
            }
            Self::RollSum(sum) => sum.load(r),
            _ => Ok(()),
        }
    }
}

// ------------------------------------------------- compensated summation

#[derive(Clone, Copy, Debug, Default)]
pub struct Neumaier {
    s: f64,
    c: f64,
}

impl Neumaier {
    #[inline(always)]
    pub fn add(&mut self, v: f64) {
        let t = self.s + v;
        if self.s.abs() >= v.abs() {
            self.c += (self.s - t) + v;
        } else {
            self.c += (v - t) + self.s;
        }
        self.s = t;
    }
    #[inline(always)]
    pub fn value(&self) -> f64 {
        self.s + self.c
    }

    /// The sum and its compensation term, both.
    pub(crate) fn save(&self, w: &mut Writer) {
        w.f64(self.s);
        w.f64(self.c);
    }

    pub(crate) fn load(&mut self, r: &mut Reader) -> Loaded {
        self.s = r.f64()?;
        self.c = r.f64()?;
        Ok(())
    }
}

// -------------------------------------------------------------- stateful

#[derive(Clone, Debug)]
pub struct Lag {
    buf: Slots<f64>,
    i: usize,
}

impl Lag {
    pub fn new(k: usize) -> Self {
        // NaN until k values are seen: a slot never written reads as NaN
        Lag { buf: Slots::new(k, NAN), i: 0 }
    }
    #[inline(always)]
    pub fn step(&mut self, x: f64) -> f64 {
        let y = self.buf.get(self.i);
        self.buf.set(self.i, x);
        self.i += 1;
        if self.i == self.buf.n() {
            self.i = 0;
        }
        y
    }

    fn save(&self, w: &mut Writer) {
        self.buf.save(w);
        w.usize(self.i);
    }

    fn load(&mut self, r: &mut Reader) -> Loaded {
        self.buf.load(r)?;
        self.i = r.usize()?;
        r.check(self.i < self.buf.n(), "a ring position outside its buffer")
    }
}

/// Check a ring buffer of `n` slots read from a snapshot: `head` inside it,
/// `count <= n` values seen, written from slot 0 until it is full, and
/// `nans` NaN among them. Returns the window's values.
pub(crate) fn check_ring<'a>(r: &Reader, buf: &'a [f64], head: usize, count: usize, nans: usize) -> Result<&'a [f64], SnapshotError> {
    let n = buf.len();
    r.check(head < n && count <= n && (count == n || head == count), "a ring position outside its buffer")?;
    let window = &buf[..count];
    r.check(nans == nans_in(window), "a NaN count that doesn't match the window")?;
    Ok(window)
}

// ------------------------------------------------ count windows' storage

/// A count window of up to this many ticks reserves every point it can hold
/// (`n`, or `n + 1` in `rmin`/`rmax`'s deque) when the program loads, so it
/// never allocates on a tick. A longer one reserves this
/// many and grows while it warms up (its first `n` steps), doubling each time
/// and stopping at exactly the points it holds: from then on it never
/// allocates either. A file can declare a window of up to 1e9 points; this
/// keeps loading it from reserving gigabytes up front (LUC-107).
pub(crate) const EAGER_POINTS: usize = 1 << 12;

/// Room for `need` points in `dq`, a window's deque that never holds more
/// than `max`: doubling (from `EAGER_POINTS`), capped at `max`. Nothing to do
/// once it has the room, which every full window has.
#[inline(always)]
pub(crate) fn grow_deque<T>(dq: &mut VecDeque<T>, need: usize, max: usize) {
    if dq.capacity() < need {
        grow_deque_to(dq, need, max);
    }
}

#[cold]
#[inline(never)]
fn grow_deque_to<T>(dq: &mut VecDeque<T>, need: usize, max: usize) {
    let room = max.min(need.max(dq.capacity().saturating_mul(2)).max(EAGER_POINTS));
    dq.reserve_exact(room.saturating_sub(dq.len()));
}

/// The slots of a count window of `n` points, as a ring that every kernel
/// fills from slot 0 and then overwrites in turn. Only the slots written so
/// far are stored: the others read as `fill`, the value a fresh slot held
/// when the ring was reserved whole (`vec![fill; n]`), so snapshots keep
/// their bytes. Writing the next unwritten slot grows the storage (see
/// `EAGER_POINTS`); a window is full after `n` writes and never grows again.
#[derive(Debug)]
pub(crate) struct Slots<T> {
    v: Vec<T>,
    n: usize,
    fill: T,
}

/// A copy with the same room: `Vec::clone` keeps only the slots written, and
/// every stream starts as a clone of the parsed program (as `clone_deque`).
impl<T: Copy> Clone for Slots<T> {
    fn clone(&self) -> Self {
        let mut v = Vec::with_capacity(self.v.capacity());
        v.extend_from_slice(&self.v);
        Slots { v, n: self.n, fill: self.fill }
    }
}

impl<T: Copy> Slots<T> {
    pub(crate) fn new(n: usize, fill: T) -> Self {
        Slots { v: Vec::with_capacity(n.min(EAGER_POINTS)), n, fill }
    }

    /// The window's length `n`, written or not.
    #[inline(always)]
    pub(crate) fn n(&self) -> usize {
        self.n
    }

    /// The room reserved, in points (at most `n` once grown past `EAGER_POINTS`).
    pub(crate) fn room(&self) -> usize {
        self.v.capacity()
    }

    /// Slot `i < n`: `fill` if it was never written.
    #[inline(always)]
    pub(crate) fn get(&self, i: usize) -> T {
        match self.v.get(i) {
            Some(&x) => x,
            None => self.fill,
        }
    }

    /// Write slot `i < n`. Kernels write the slots in order, so an unwritten
    /// `i` is always the next one.
    #[inline(always)]
    pub(crate) fn set(&mut self, i: usize, x: T) {
        match self.v.get_mut(i) {
            Some(s) => *s = x,
            None => self.push(x),
        }
    }

    #[cold]
    #[inline(never)]
    fn push(&mut self, x: T) {
        let len = self.v.len();
        debug_assert!(len < self.n);
        if len == self.v.capacity() {
            let room = self.n.min(len.saturating_mul(2).max(EAGER_POINTS));
            self.v.reserve_exact(room.saturating_sub(len));
        }
        self.v.push(x);
    }

    /// The slots written, from slot 0: all `n` once the window has been full.
    #[inline(always)]
    pub(crate) fn written(&self) -> &[T] {
        &self.v
    }

    /// The slots written, to change in place.
    #[inline(always)]
    pub(crate) fn written_mut(&mut self) -> &mut [T] {
        &mut self.v
    }

    /// Forget every slot, keeping the room (before a snapshot's are read).
    pub(crate) fn clear(&mut self) {
        self.v.clear();
    }

    /// Append slot `len` from a snapshot: room grows with the bytes read, as
    /// on a tick, never ahead of them.
    pub(crate) fn load_next(&mut self, x: T) {
        if self.v.len() < self.n {
            self.push(x);
        }
    }
}

impl Slots<f64> {
    /// As `Writer::f64s` over all `n` slots: the length, then each slot.
    pub(crate) fn save(&self, w: &mut Writer) {
        w.usize(self.n);
        for &x in &self.v {
            w.f64(x);
        }
        for _ in self.v.len()..self.n {
            w.f64(self.fill);
        }
    }

    /// As `Reader::f64s_into` into `n` slots. All `n` are kept, so a restored
    /// window never grows; the room follows the bytes read.
    pub(crate) fn load(&mut self, r: &mut Reader) -> Loaded {
        let n = r.usize()?;
        r.check(n == self.n, "a buffer's length differs from the program's window")?;
        self.v.clear();
        for _ in 0..n {
            let x = r.f64()?;
            self.load_next(x);
        }
        Ok(())
    }
}

/// How many of the latest values are equal (NaN left out; `-0.0` equals `0.0`).
/// A window is flat when the run covers it: its mean is then the value itself
/// and its spread exactly 0, where the running sums can be an ulp off (design
/// 0019, §13). Not in a snapshot: `load` counts it again from the window.
#[derive(Clone, Copy, Debug)]
struct Run {
    last: f64,
    len: usize,
}

impl Run {
    fn new() -> Self {
        Run { last: NAN, len: 0 }
    }
    #[inline(always)]
    fn push(&mut self, x: f64) {
        self.len = if x == self.last { self.len + 1 } else { 1 };
        self.last = x;
    }
    /// Whether the latest `k` values are one finite value.
    #[inline(always)]
    fn covers(&self, k: usize) -> bool {
        self.len >= k && self.last.is_finite()
    }
    fn count(newest_first: impl Iterator<Item = f64>) -> Self {
        let mut run = Run::new();
        for v in newest_first.filter(|v| !v.is_nan()) {
            if run.len > 0 && v != run.last {
                break;
            }
            if run.len == 0 {
                run.last = v;
            }
            run.len += 1;
        }
        run
    }
    /// The run of a ring whose next slot to write is `head`, from its written slots.
    fn of_ring(written: &[f64], head: usize) -> Self {
        let head = head.min(written.len());
        Run::count(written[..head].iter().rev().chain(written[head..].iter().rev()).copied())
    }
}

/// Rolling sum / mean. NaN until `n` values have been seen or while a NaN is
/// inside the window. Compensated add/remove plus an exact recompute every `n`
/// ticks, so floating-point drift stays bounded (amortised O(1)). The mean of a
/// flat window is its value (`Run`).
#[derive(Clone, Debug)]
pub struct RollSum {
    n: usize,
    mean: bool,
    buf: Slots<f64>,
    head: usize,
    count: usize,
    nans: usize,
    acc: Neumaier,
    run: Run,
}

impl RollSum {
    pub fn new(n: usize, mean: bool) -> Self {
        RollSum { n, mean, buf: Slots::new(n, 0.0), head: 0, count: 0, nans: 0, acc: Neumaier::default(), run: Run::new() }
    }
    #[inline(always)]
    pub fn step(&mut self, x: f64) -> f64 {
        let n = self.n;
        if self.count == n {
            let old = self.buf.get(self.head);
            if old.is_nan() {
                self.nans -= 1;
            } else {
                self.acc.add(-old);
            }
        } else {
            self.count += 1;
        }
        self.buf.set(self.head, x);
        if x.is_nan() {
            self.nans += 1;
        } else {
            self.acc.add(x);
            self.run.push(x);
        }
        self.head += 1;
        if self.head == n {
            self.head = 0;
            if self.count == n {
                let mut acc = Neumaier::default();
                for &v in self.buf.written() {
                    if !v.is_nan() {
                        acc.add(v);
                    }
                }
                self.acc = acc;
            }
        }
        if self.count < n || self.nans > 0 {
            return NAN;
        }
        if self.mean && self.run.covers(n) {
            return self.run.last + 0.0; // -0.0 becomes 0.0, as in a sum
        }
        let s = self.acc.value();
        if self.mean {
            s / n as f64
        } else {
            s
        }
    }

    fn save(&self, w: &mut Writer) {
        self.buf.save(w);
        w.usize(self.head);
        w.usize(self.count);
        w.usize(self.nans);
        self.acc.save(w);
    }

    fn load(&mut self, r: &mut Reader) -> Loaded {
        self.buf.load(r)?;
        self.head = r.usize()?;
        self.count = r.usize()?;
        self.nans = r.usize()?;
        check_ring(r, self.buf.written(), self.head, self.count, self.nans)?;
        self.run = Run::of_ring(self.buf.written(), self.head);
        self.acc.load(r)
    }
}

/// Rolling sample variance / std (ddof = 1): Welford add/remove on values
/// shifted by a pivot (so the running mean stays small and keeps its digits,
/// even for prices like 1e6 moving by 1e-3), with an exact two-pass recompute
/// every `n` ticks that also re-centres the pivot. Exactly 0 on a flat window
/// (`Run`).
#[derive(Clone, Debug)]
pub struct RollVar {
    n: usize,
    std: bool,
    buf: Slots<f64>,
    head: usize,
    count: usize,
    nans: usize,
    k: usize,
    pivot: f64,
    mean: f64,
    m2: f64,
    run: Run,
}

impl RollVar {
    pub fn new(n: usize, std: bool) -> Self {
        RollVar { n, std, buf: Slots::new(n, 0.0), head: 0, count: 0, nans: 0, k: 0, pivot: NAN, mean: 0.0, m2: 0.0,
                  run: Run::new() }
    }
    #[inline(always)]
    fn add(&mut self, x: f64) {
        if self.k == 0 {
            self.pivot = x;
        }
        let x = x - self.pivot;
        self.k += 1;
        let d = x - self.mean;
        self.mean += d / self.k as f64;
        self.m2 += d * (x - self.mean);
    }
    #[inline(always)]
    fn remove(&mut self, x: f64) {
        self.k -= 1;
        if self.k == 0 {
            self.mean = 0.0;
            self.m2 = 0.0;
            return;
        }
        let x = x - self.pivot;
        let d = x - self.mean;
        self.mean -= d / self.k as f64;
        self.m2 -= d * (x - self.mean);
    }
    fn recompute(&mut self) {
        // only when the window is full: every slot written
        let buf = self.buf.written();
        self.pivot = buf.iter().copied().find(|v| !v.is_nan()).unwrap_or(NAN);
        let mut k = 0usize;
        let mut s = Neumaier::default();
        for &v in buf {
            if !v.is_nan() {
                k += 1;
                s.add(v - self.pivot);
            }
        }
        self.k = k;
        if k == 0 {
            self.mean = 0.0;
            self.m2 = 0.0;
            return;
        }
        let mean = s.value() / k as f64;
        let mut m2 = Neumaier::default();
        for &v in buf {
            if !v.is_nan() {
                let d = (v - self.pivot) - mean;
                m2.add(d * d);
            }
        }
        self.mean = mean;
        self.m2 = m2.value();
    }
    #[inline(always)]
    pub fn step(&mut self, x: f64) -> f64 {
        let n = self.n;
        if self.count == n {
            let old = self.buf.get(self.head);
            if old.is_nan() {
                self.nans -= 1;
            } else {
                self.remove(old);
            }
        } else {
            self.count += 1;
        }
        self.buf.set(self.head, x);
        if x.is_nan() {
            self.nans += 1;
        } else {
            self.add(x);
            self.run.push(x);
        }
        self.head += 1;
        if self.head == n {
            self.head = 0;
            if self.count == n {
                self.recompute();
            }
        }
        if self.count < n || self.nans > 0 {
            return NAN;
        }
        if self.run.covers(n) {
            return 0.0;
        }
        let mut v = self.m2 / (n - 1) as f64;
        if v < 0.0 {
            v = 0.0;
        }
        if self.std {
            v.sqrt()
        } else {
            v
        }
    }

    fn save(&self, w: &mut Writer) {
        self.buf.save(w);
        w.usize(self.head);
        w.usize(self.count);
        w.usize(self.nans);
        w.usize(self.k);
        w.f64(self.pivot);
        w.f64(self.mean);
        w.f64(self.m2);
    }

    fn load(&mut self, r: &mut Reader) -> Loaded {
        self.buf.load(r)?;
        self.head = r.usize()?;
        self.count = r.usize()?;
        self.nans = r.usize()?;
        self.k = r.usize()?;
        self.pivot = r.f64()?;
        self.mean = r.f64()?;
        self.m2 = r.f64()?;
        let window = check_ring(r, self.buf.written(), self.head, self.count, self.nans)?;
        self.run = Run::of_ring(self.buf.written(), self.head);
        r.check(self.k == window.len() - self.nans, "a value count that doesn't match the window")
    }

    /// The column schedule: `step` over each value, with the steady state
    /// (full window, no NaN in it, no recompute due) in a tighter loop.
    /// That loop does exactly what `step` does there, in the same order:
    /// `remove` with k = n - 1 (so never the k = 0 reset), `add` with k = n
    /// (so never a new pivot), then the same output.
    pub fn run(&mut self, xs: &[f64], out: &mut [f64]) {
        let n = self.n;
        let (kr, ka, dn) = ((n - 1) as f64, n as f64, (n - 1) as f64);
        let mut i = 0;
        while i < xs.len() {
            if n >= 2 && self.count == n && self.nans == 0 {
                debug_assert_eq!(self.k, n);
                let (pivot, mut mean, mut m2, mut head, mut run) = (self.pivot, self.mean, self.m2, self.head, self.run);
                // the window is full, so every slot is written
                let buf = self.buf.written_mut();
                // stop before the tick that wraps the head (it recomputes) and at a NaN
                while i < xs.len() && head + 1 < n {
                    let x = xs[i];
                    if x.is_nan() {
                        break;
                    }
                    let old = buf[head] - pivot;
                    let d = old - mean;
                    mean -= d / kr;
                    m2 -= d * (old - mean);
                    buf[head] = x;
                    run.push(x);
                    let x = x - pivot;
                    let d = x - mean;
                    mean += d / ka;
                    m2 += d * (x - mean);
                    head += 1;
                    let mut v = m2 / dn;
                    if v < 0.0 || run.covers(n) {
                        v = 0.0;
                    }
                    out[i] = if self.std { v.sqrt() } else { v };
                    i += 1;
                }
                (self.mean, self.m2, self.head, self.run) = (mean, m2, head, run);
                if i == xs.len() {
                    break;
                }
            }
            out[i] = self.step(xs[i]);
            i += 1;
        }
    }
}

/// Rolling min / max with a monotonic deque: amortised O(1) per tick. The
/// deque holds at most `n + 1` points (at most `t + 1` on tick `t`): room for
/// them grows with the ticks seen, so it is all there once the window is full
/// (`grow_deque`), whatever the values.
#[derive(Debug)]
pub struct RollExt {
    n: usize,
    is_max: bool,
    dq: VecDeque<(i64, f64)>,
    t: i64,
    last_nan: i64,
}

impl Clone for RollExt {
    fn clone(&self) -> Self {
        let dq = clone_deque(&self.dq, self.dq.capacity());
        RollExt { n: self.n, is_max: self.is_max, dq, t: self.t, last_nan: self.last_nan }
    }
}

impl RollExt {
    pub fn new(n: usize, is_max: bool) -> Self {
        // up to `n + 1` points: all of them for a window of up to `EAGER_POINTS` ticks
        let room = if n <= EAGER_POINTS { n + 1 } else { EAGER_POINTS };
        RollExt { n, is_max, dq: VecDeque::with_capacity(room), t: 0, last_nan: -1 }
    }
    #[inline(always)]
    pub fn step(&mut self, x: f64) -> f64 {
        let t = self.t;
        self.t += 1;
        // room for the points this tick and the next can hold (`t` is at most `MAX_COUNTER`)
        let max = self.n + 1;
        grow_deque(&mut self.dq, usize::try_from(t).unwrap_or(usize::MAX).saturating_add(2).min(max), max);
        let n = self.n as i64;
        if x.is_nan() {
            self.last_nan = t;
        } else {
            if self.is_max {
                while matches!(self.dq.back(), Some(&(_, v)) if v <= x) {
                    self.dq.pop_back();
                }
            } else {
                while matches!(self.dq.back(), Some(&(_, v)) if v >= x) {
                    self.dq.pop_back();
                }
            }
            self.dq.push_back((t, x));
        }
        while matches!(self.dq.front(), Some(&(i, _)) if i <= t - n) {
            self.dq.pop_front();
        }
        if t + 1 < n || self.last_nan > t - n {
            return NAN;
        }
        self.dq.front().map(|&(_, v)| v).unwrap_or(NAN)
    }

    fn save(&self, w: &mut Writer) {
        w.usize(self.dq.len());
        for &(i, x) in &self.dq {
            w.i64(i);
            w.f64(x);
        }
        w.i64(self.t);
        w.i64(self.last_nan);
    }

    fn load(&mut self, r: &mut Reader) -> Loaded {
        let n = self.n;
        load_pairs(&mut self.dq, r, n, |r| Ok((r.i64()?, r.f64()?)), |&(_, x)| !x.is_nan())?;
        self.t = r.i64()?;
        self.last_nan = r.i64()?;
        let (t, n) = (self.t, n as i64);
        r.check((0..=MAX_COUNTER).contains(&t) && (-1..t).contains(&self.last_nan),
                "a rolling extreme's tick counter out of range")?;
        // the points still in the window, oldest first, in strictly monotonic order
        let mut prev: Option<(i64, f64)> = None;
        for &(i, x) in &self.dq {
            let ordered = prev.map_or(true, |(pi, px)| pi < i && if self.is_max { px > x } else { px < x });
            r.check(ordered && i < t && i > t - 1 - n, "a rolling extreme's deque out of order")?;
            prev = Some((i, x));
        }
        // the room `step` would have grown by tick `t`, so a restored window that is full never grows on a tick
        let max = self.n + 1;
        grow_deque(&mut self.dq, usize::try_from(t).unwrap_or(usize::MAX).saturating_add(1).min(max), max);
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Ema {
    alpha: f64,
    m: f64,
    has: bool,
}

impl Ema {
    pub fn new(span: f64) -> Self {
        Ema { alpha: 2.0 / (span + 1.0), m: NAN, has: false }
    }
    #[inline(always)]
    pub fn step(&mut self, x: f64) -> f64 {
        if x.is_nan() {
            return NAN;
        }
        if !self.has {
            self.m = x;
            self.has = true;
        } else {
            self.m = (1.0 - self.alpha) * self.m + self.alpha * x;
        }
        self.m
    }

    fn save(&self, w: &mut Writer) {
        w.f64(self.m);
        w.bool(self.has);
    }

    fn load(&mut self, r: &mut Reader) -> Loaded {
        self.m = r.f64()?;
        self.has = r.bool()?;
        Ok(())
    }
}

#[derive(Clone, Debug, Default)]
pub struct CumSum {
    acc: Neumaier,
}

impl CumSum {
    #[inline(always)]
    pub fn step(&mut self, x: f64) -> f64 {
        if x.is_nan() {
            return NAN;
        }
        self.acc.add(x);
        self.acc.value()
    }

    fn save(&self, w: &mut Writer) {
        self.acc.save(w);
    }

    fn load(&mut self, r: &mut Reader) -> Loaded {
        self.acc.load(r)
    }
}

#[derive(Clone, Debug)]
pub struct CumExt {
    is_max: bool,
    v: f64,
}

impl CumExt {
    pub fn new(is_max: bool) -> Self {
        CumExt { is_max, v: NAN }
    }
    #[inline(always)]
    pub fn step(&mut self, x: f64) -> f64 {
        if x.is_nan() {
            return NAN;
        }
        if self.v.is_nan() || (if self.is_max { x > self.v } else { x < self.v }) {
            self.v = x;
        }
        self.v
    }

    fn save(&self, w: &mut Writer) {
        w.f64(self.v);
    }

    fn load(&mut self, r: &mut Reader) -> Loaded {
        self.v = r.f64()?;
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct ExpStats {
    std: bool,
    k: usize,
    pivot: f64,
    mean: f64,
    m2: f64,
}

impl ExpStats {
    pub fn new(std: bool) -> Self {
        ExpStats { std, k: 0, pivot: 0.0, mean: 0.0, m2: 0.0 }
    }
    /// Welford on values shifted by the first observation (see `RollVar`).
    #[inline(always)]
    pub fn step(&mut self, x: f64) -> f64 {
        if x.is_nan() {
            return NAN;
        }
        if self.k == 0 {
            self.pivot = x;
        }
        let y = x - self.pivot;
        self.k += 1;
        let d = y - self.mean;
        self.mean += d / self.k as f64;
        self.m2 += d * (y - self.mean);
        if !self.std {
            return self.pivot + self.mean;
        }
        if self.k < 2 {
            return NAN;
        }
        let mut v = self.m2 / (self.k - 1) as f64;
        if v < 0.0 {
            v = 0.0;
        }
        v.sqrt()
    }

    fn save(&self, w: &mut Writer) {
        w.usize(self.k);
        w.f64(self.pivot);
        w.f64(self.mean);
        w.f64(self.m2);
    }

    fn load(&mut self, r: &mut Reader) -> Loaded {
        self.k = r.usize()?;
        self.pivot = r.f64()?;
        self.mean = r.f64()?;
        self.m2 = r.f64()?;
        r.check(self.k as u64 <= MAX_COUNTER as u64, "an expanding count out of range")
    }
}

#[derive(Clone, Debug)]
pub struct FFill {
    v: f64,
}

impl Default for FFill {
    fn default() -> Self {
        Self::new()
    }
}

impl FFill {
    pub fn new() -> Self {
        FFill { v: NAN }
    }
    #[inline(always)]
    pub fn step(&mut self, x: f64) -> f64 {
        if !x.is_nan() {
            self.v = x;
        }
        self.v
    }

    fn save(&self, w: &mut Writer) {
        w.f64(self.v);
    }

    fn load(&mut self, r: &mut Reader) -> Loaded {
        self.v = r.f64()?;
        Ok(())
    }
}

// ------------------------------------------------------------ time windows
//
// Time windows (#3) follow pandas' `rolling("5min")`: the window at tick `t`
// holds the ticks with timestamps in `(t - w, t]` (closed on the right), and
// NaN values are skipped (`min_periods=1`): the output is NaN only when the
// window holds no value. Each kernel keeps a deque of `(t, x)` pairs, so live
// state is bounded by the ticks inside the window. Each step first evicts
// the pairs with `t' <= t - w`, then pushes `(t, x)`. Timestamps are integer
// microseconds in an f64 (exact), so the boundary test is exact.
//
// A NaN timestamp never reaches these kernels (the Python layer validates
// timestamps); if one did, the output is NaN and the state is left as it was.

/// `0.5^y` for `y >= 0`, computed with `+ - * /` only (a Taylor series of
/// `2^-f` on the fractional part, then an exact power of two), so both engines
/// agree bit for bit on every platform; libm's `pow` may differ by an ulp
/// between platforms. Within ~2 ulp of the true value.
pub fn half_pow(y: f64) -> f64 {
    if y.is_nan() || y <= 0.0 {
        return 1.0;
    }
    if y >= 1000.0 {
        return 0.0;
    }
    let n = y.floor();
    let z = -(y - n) * std::f64::consts::LN_2;
    let mut p = 1.0;
    let mut k = 20.0;
    while k >= 1.0 {
        p = 1.0 + z * p / k;
        k -= 1.0;
    }
    p * f64::from_bits(((1023 - n as u64) & 0x7ff) << 52)
}

/// Sum or mean over a time window. Finite values go through Neumaier
/// add/remove; infinities are counted instead (so one leaving the window
/// cannot leave a NaN behind). The sum is recomputed exactly whenever as many
/// steps have passed as the window holds values (amortised O(1)), so drift
/// stays bounded.
#[derive(Debug)]
pub struct TimeSum {
    w: f64,
    mean: bool,
    dq: VecDeque<(f64, f64)>,
    acc: Neumaier,
    pinf: usize,
    ninf: usize,
    since: usize,
    run: Run,
}

/// The time windows clone with the room they had (`reserve`), so a cloned
/// stream or a new panel lane keeps its reservation.
impl Clone for TimeSum {
    fn clone(&self) -> Self {
        TimeSum { dq: clone_deque(&self.dq, self.dq.capacity()), ..*self }
    }
}

impl TimeSum {
    /// Room for `n` points without allocating (`Stream::reserve_time_windows`).
    pub fn reserve(&mut self, n: usize) {
        self.dq.reserve(n.saturating_sub(self.dq.len()));
    }
    pub fn new(w: f64, mean: bool) -> Self {
        TimeSum { w, mean, dq: VecDeque::new(), acc: Neumaier::default(), pinf: 0, ninf: 0, since: 0, run: Run::new() }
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
            if v == f64::INFINITY {
                self.pinf -= 1;
            } else if v == f64::NEG_INFINITY {
                self.ninf -= 1;
            } else {
                self.acc.add(-v);
            }
        }
        if !x.is_nan() {
            self.dq.push_back((t, x));
            if self.mean {
                self.run.push(x);
            }
            if x == f64::INFINITY {
                self.pinf += 1;
            } else if x == f64::NEG_INFINITY {
                self.ninf += 1;
            } else {
                self.acc.add(x);
            }
        }
        self.since += 1;
        if self.since >= self.dq.len() {
            self.since = 0;
            let mut acc = Neumaier::default();
            for &(_, v) in &self.dq {
                if v.is_finite() {
                    acc.add(v);
                }
            }
            self.acc = acc;
        }
        let n = self.dq.len();
        if n == 0 || (self.pinf > 0 && self.ninf > 0) {
            return NAN;
        }
        if self.mean && self.run.covers(n) {
            return self.run.last + 0.0;
        }
        let s = if self.pinf > 0 {
            f64::INFINITY
        } else if self.ninf > 0 {
            f64::NEG_INFINITY
        } else {
            self.acc.value()
        };
        if self.mean {
            s / n as f64
        } else {
            s
        }
    }

    fn save(&self, w: &mut Writer) {
        save_pairs(&self.dq, w);
        self.acc.save(w);
        w.usize(self.pinf);
        w.usize(self.ninf);
        w.usize(self.since);
    }

    fn load(&mut self, r: &mut Reader) -> Loaded {
        load_time_pairs(&mut self.dq, r)?;
        self.acc.load(r)?;
        self.pinf = r.usize()?;
        self.ninf = r.usize()?;
        self.since = r.usize()?;
        self.run = Run::count(self.dq.iter().rev().map(|p| p.1));
        let count = |v: f64| self.dq.iter().filter(|p| p.1 == v).count();
        r.check(self.pinf == count(f64::INFINITY) && self.ninf == count(f64::NEG_INFINITY),
                "infinity counts that don't match the window")?;
        r.check(self.since < self.dq.len().max(1), "a recompute counter out of range")
    }
}

/// Sample variance / std (ddof = 1) over a time window: Welford add/remove on
/// values shifted by a pivot, recomputed exactly (two-pass, re-centred) on the
/// same schedule as `TimeSum`. NaN with fewer than two values, or while an
/// infinity is in the window; exactly 0 on a flat window (`Run`).
#[derive(Debug)]
pub struct TimeVar {
    w: f64,
    std: bool,
    dq: VecDeque<(f64, f64)>,
    inf: usize,
    since: usize,
    k: usize,
    pivot: f64,
    mean: f64,
    m2: f64,
    run: Run,
}

impl Clone for TimeVar {
    fn clone(&self) -> Self {
        TimeVar { dq: clone_deque(&self.dq, self.dq.capacity()), ..*self }
    }
}

impl TimeVar {
    /// Room for `n` points without allocating (`Stream::reserve_time_windows`).
    pub fn reserve(&mut self, n: usize) {
        self.dq.reserve(n.saturating_sub(self.dq.len()));
    }
    pub fn new(w: f64, std: bool) -> Self {
        TimeVar { w, std, dq: VecDeque::new(), inf: 0, since: 0, k: 0, pivot: NAN, mean: 0.0, m2: 0.0, run: Run::new() }
    }
    #[inline(always)]
    fn add(&mut self, x: f64) {
        if self.k == 0 {
            self.pivot = x;
        }
        let x = x - self.pivot;
        self.k += 1;
        let d = x - self.mean;
        self.mean += d / self.k as f64;
        self.m2 += d * (x - self.mean);
    }
    #[inline(always)]
    fn remove(&mut self, x: f64) {
        self.k -= 1;
        if self.k == 0 {
            self.mean = 0.0;
            self.m2 = 0.0;
            return;
        }
        let x = x - self.pivot;
        let d = x - self.mean;
        self.mean -= d / self.k as f64;
        self.m2 -= d * (x - self.mean);
    }
    fn recompute(&mut self) {
        self.pivot = self.dq.iter().map(|&(_, v)| v).find(|v| v.is_finite()).unwrap_or(NAN);
        let mut k = 0usize;
        let mut s = Neumaier::default();
        for &(_, v) in &self.dq {
            if v.is_finite() {
                k += 1;
                s.add(v - self.pivot);
            }
        }
        self.k = k;
        if k == 0 {
            self.mean = 0.0;
            self.m2 = 0.0;
            return;
        }
        let mean = s.value() / k as f64;
        let mut m2 = Neumaier::default();
        for &(_, v) in &self.dq {
            if v.is_finite() {
                let d = (v - self.pivot) - mean;
                m2.add(d * d);
            }
        }
        self.mean = mean;
        self.m2 = m2.value();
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
            if v.is_finite() {
                self.remove(v);
            } else {
                self.inf -= 1;
            }
        }
        if !x.is_nan() {
            self.dq.push_back((t, x));
            self.run.push(x);
            if x.is_finite() {
                self.add(x);
            } else {
                self.inf += 1;
            }
        }
        self.since += 1;
        if self.since >= self.dq.len() {
            self.since = 0;
            self.recompute();
        }
        if self.inf > 0 || self.k < 2 {
            return NAN;
        }
        if self.run.covers(self.k) {
            return 0.0;
        }
        let mut v = self.m2 / (self.k - 1) as f64;
        if v < 0.0 {
            v = 0.0;
        }
        if self.std {
            v.sqrt()
        } else {
            v
        }
    }

    fn save(&self, w: &mut Writer) {
        save_pairs(&self.dq, w);
        w.usize(self.inf);
        w.usize(self.since);
        w.usize(self.k);
        w.f64(self.pivot);
        w.f64(self.mean);
        w.f64(self.m2);
    }

    fn load(&mut self, r: &mut Reader) -> Loaded {
        load_time_pairs(&mut self.dq, r)?;
        self.inf = r.usize()?;
        self.since = r.usize()?;
        self.k = r.usize()?;
        self.pivot = r.f64()?;
        self.mean = r.f64()?;
        self.m2 = r.f64()?;
        self.run = Run::count(self.dq.iter().rev().map(|p| p.1));
        let finite = self.dq.iter().filter(|p| p.1.is_finite()).count();
        r.check(self.k == finite && self.inf == self.dq.len() - finite, "value counts that don't match the window")?;
        r.check(self.since < self.dq.len().max(1), "a recompute counter out of range")
    }
}

/// Min / max over a time window: a monotonic deque of `(t, x)`, amortised O(1).
#[derive(Debug)]
pub struct TimeExt {
    w: f64,
    is_max: bool,
    dq: VecDeque<(f64, f64)>,
}

impl Clone for TimeExt {
    fn clone(&self) -> Self {
        TimeExt { dq: clone_deque(&self.dq, self.dq.capacity()), ..*self }
    }
}

impl TimeExt {
    /// Room for `n` points without allocating (`Stream::reserve_time_windows`).
    pub fn reserve(&mut self, n: usize) {
        self.dq.reserve(n.saturating_sub(self.dq.len()));
    }
    pub fn new(w: f64, is_max: bool) -> Self {
        TimeExt { w, is_max, dq: VecDeque::new() }
    }
    #[inline(always)]
    pub fn step(&mut self, x: f64, t: f64) -> f64 {
        if t.is_nan() {
            return NAN;
        }
        let edge = t - self.w;
        while matches!(self.dq.front(), Some(&(t0, _)) if t0 <= edge) {
            self.dq.pop_front();
        }
        if !x.is_nan() {
            if self.is_max {
                while matches!(self.dq.back(), Some(&(_, v)) if v <= x) {
                    self.dq.pop_back();
                }
            } else {
                while matches!(self.dq.back(), Some(&(_, v)) if v >= x) {
                    self.dq.pop_back();
                }
            }
            self.dq.push_back((t, x));
        }
        self.dq.front().map(|&(_, v)| v).unwrap_or(NAN)
    }

    fn save(&self, w: &mut Writer) {
        save_pairs(&self.dq, w);
    }

    fn load(&mut self, r: &mut Reader) -> Loaded {
        load_time_pairs(&mut self.dq, r)
    }
}

/// EMA with a time half-life: pandas' `ewm(halflife=h, times=t).mean()`
/// (adjust=True, ignore_na=False), step for step. The weight of past values
/// decays by `0.5^(dt / h)` per tick, NaN ticks included; a NaN value
/// leaves the average as it was and outputs it (as pandas does).
#[derive(Clone, Debug)]
pub struct TimeEma {
    h: f64,
    m: f64,
    old: f64,
    last: f64,
    started: bool,
}

impl TimeEma {
    pub fn new(h: f64) -> Self {
        TimeEma { h, m: NAN, old: 1.0, last: NAN, started: false }
    }
    #[inline(always)]
    pub fn step(&mut self, x: f64, t: f64) -> f64 {
        if t.is_nan() {
            return NAN;
        }
        if !self.started {
            self.started = true;
            self.m = x;
        } else if !self.m.is_nan() {
            self.old *= half_pow((t - self.last) / self.h);
            if !x.is_nan() {
                if self.m != x {
                    self.m = self.old * self.m + x;
                    self.m /= self.old + 1.0;
                }
                self.old += 1.0;
            }
        } else if !x.is_nan() {
            self.m = x;
        }
        self.last = t;
        self.m
    }

    fn save(&self, w: &mut Writer) {
        w.f64(self.m);
        w.f64(self.old);
        w.f64(self.last);
        w.bool(self.started);
    }

    fn load(&mut self, r: &mut Reader) -> Loaded {
        self.m = r.f64()?;
        self.old = r.f64()?;
        self.last = r.f64()?;
        self.started = r.bool()?;
        Ok(())
    }
}

/// The time-window kernels: two inputs per tick, the value and its timestamp.
#[derive(Clone, Debug)]
pub enum Timed {
    Sum(TimeSum),
    Var(TimeVar),
    Ext(TimeExt),
    Ema(TimeEma),
    /// An order statistic (design 0019).
    Order(TimeOrder),
}

impl Timed {
    /// Room for `n` points in the window's deque, if it has one (an EMA keeps no points).
    pub fn reserve(&mut self, n: usize) {
        match self {
            Timed::Sum(k) => k.reserve(n),
            Timed::Var(k) => k.reserve(n),
            Timed::Ext(k) => k.reserve(n),
            Timed::Order(k) => k.reserve(n),
            Timed::Ema(_) => {}
        }
    }

    #[inline(always)]
    pub fn step(&mut self, x: f64, t: f64) -> f64 {
        match self {
            Timed::Sum(k) => k.step(x, t),
            Timed::Var(k) => k.step(x, t),
            Timed::Ext(k) => k.step(x, t),
            Timed::Ema(k) => k.step(x, t),
            Timed::Order(k) => k.step(x, t),
        }
    }

    /// The snapshot tag of each time window.
    pub fn tag(&self) -> u8 {
        match self {
            Timed::Sum(_) => 30,
            Timed::Var(_) => 31,
            Timed::Ext(_) => 32,
            Timed::Ema(_) => 33,
            Timed::Order(_) => TAG_TRORD,
        }
    }

    pub(crate) fn save(&self, w: &mut Writer) {
        match self {
            Timed::Sum(k) => k.save(w),
            Timed::Var(k) => k.save(w),
            Timed::Ext(k) => k.save(w),
            Timed::Ema(k) => k.save(w),
            Timed::Order(k) => k.save(w),
        }
    }

    pub(crate) fn load(&mut self, r: &mut Reader) -> Loaded {
        match self {
            Timed::Sum(k) => k.load(r),
            Timed::Var(k) => k.load(r),
            Timed::Ext(k) => k.load(r),
            Timed::Ema(k) => k.load(r),
            Timed::Order(k) => k.load(r),
        }
    }

    /// Column schedule: the same `step`, over the whole history.
    pub fn run(&mut self, xs: &[f64], ts: &[f64], out: &mut [f64]) {
        macro_rules! go {
            ($k:expr) => {
                for ((o, &x), &t) in out.iter_mut().zip(xs).zip(ts) {
                    *o = $k.step(x, t);
                }
            };
        }
        match self {
            Timed::Sum(k) => go!(k),
            Timed::Var(k) => go!(k),
            Timed::Ext(k) => go!(k),
            Timed::Ema(k) => go!(k),
            Timed::Order(k) => go!(k),
        }
    }
}

/// Ticks since the condition was last true (nonzero). NaN until it has been
/// true once, and on a NaN tick; a NaN tick still counts as a tick that passed.
#[derive(Clone, Debug)]
pub struct BarsSince {
    t: i64,
    last: i64,
}

impl Default for BarsSince {
    fn default() -> Self {
        Self::new()
    }
}

impl BarsSince {
    pub fn new() -> Self {
        BarsSince { t: 0, last: -1 }
    }
    #[inline(always)]
    pub fn step(&mut self, c: f64) -> f64 {
        let t = self.t;
        self.t += 1;
        if c.is_nan() {
            return NAN;
        }
        if c != 0.0 {
            self.last = t;
        }
        if self.last < 0 {
            return NAN;
        }
        (t - self.last) as f64
    }

    fn save(&self, w: &mut Writer) {
        w.i64(self.t);
        w.i64(self.last);
    }

    fn load(&mut self, r: &mut Reader) -> Loaded {
        self.t = r.i64()?;
        self.last = r.i64()?;
        r.check((0..=MAX_COUNTER).contains(&self.t) && (-1..self.t).contains(&self.last), "a bar counter out of range")
    }
}

/// How many of the last n conditions were true (nonzero). Same window rules as
/// `RollSum`: NaN until n ticks are seen and while a NaN is in the window.
#[derive(Clone, Debug)]
pub struct RollCount {
    n: usize,
    buf: Slots<f64>,
    head: usize,
    count: usize,
    trues: usize,
    nans: usize,
}

impl RollCount {
    pub fn new(n: usize) -> Self {
        RollCount { n, buf: Slots::new(n, 0.0), head: 0, count: 0, trues: 0, nans: 0 }
    }
    #[inline(always)]
    pub fn step(&mut self, c: f64) -> f64 {
        let n = self.n;
        if self.count == n {
            let old = self.buf.get(self.head);
            if old.is_nan() {
                self.nans -= 1;
            } else if old != 0.0 {
                self.trues -= 1;
            }
        } else {
            self.count += 1;
        }
        self.buf.set(self.head, c);
        if c.is_nan() {
            self.nans += 1;
        } else if c != 0.0 {
            self.trues += 1;
        }
        self.head += 1;
        if self.head == n {
            self.head = 0;
        }
        if self.count < n || self.nans > 0 {
            return NAN;
        }
        self.trues as f64
    }

    fn save(&self, w: &mut Writer) {
        self.buf.save(w);
        w.usize(self.head);
        w.usize(self.count);
        w.usize(self.trues);
        w.usize(self.nans);
    }

    fn load(&mut self, r: &mut Reader) -> Loaded {
        self.buf.load(r)?;
        self.head = r.usize()?;
        self.count = r.usize()?;
        self.trues = r.usize()?;
        self.nans = r.usize()?;
        let window = check_ring(r, self.buf.written(), self.head, self.count, self.nans)?;
        let trues = window.iter().filter(|&&c| !c.is_nan() && c != 0.0).count();
        r.check(self.trues == trues, "a true count that doesn't match the window")
    }
}

/// Design 0040's snapshot tags (`rmom`'s, 17, is `rolling::TAG_RMOM`).
pub(crate) const TAG_CUMPROD: u8 = 16;
pub(crate) const TAG_RARGEXT: u8 = 18;
pub(crate) const TAG_VALUEWHEN: u8 = 19;

/// The running product (design 0040, §3.8): a NaN gives NaN and leaves the
/// product alone; the first value starts it.
#[derive(Clone, Debug)]
pub struct CumProd {
    p: f64,
    has: bool,
}

impl Default for CumProd {
    fn default() -> Self {
        CumProd { p: NAN, has: false }
    }
}

impl CumProd {
    #[inline(always)]
    pub fn step(&mut self, x: f64) -> f64 {
        if x.is_nan() {
            return NAN;
        }
        self.p = if self.has { self.p * x } else { x };
        self.has = true;
        self.p
    }

    fn save(&self, w: &mut Writer) {
        w.f64(self.p);
        w.bool(self.has);
    }

    fn load(&mut self, r: &mut Reader) -> Loaded {
        self.p = r.f64()?;
        self.has = r.bool()?;
        Ok(())
    }
}

/// Ticks since the window's maximum (or minimum), design 0040 §3.4:
/// `RollExt`'s deque holds it at its front, at its most recent tick. The same
/// state, snapshot layout and window rule as `RollExt`.
#[derive(Clone, Debug)]
pub struct RollArgExt {
    ext: RollExt,
}

impl RollArgExt {
    pub fn new(n: usize, is_max: bool) -> Self {
        RollArgExt { ext: RollExt::new(n, is_max) }
    }
    #[inline(always)]
    pub fn step(&mut self, x: f64) -> f64 {
        if self.ext.step(x).is_nan() {
            return NAN;
        }
        // `step` counted this tick: it is tick `t - 1`
        self.ext.dq.front().map_or(NAN, |&(i, _)| (self.ext.t - 1 - i) as f64)
    }

    fn save(&self, w: &mut Writer) {
        self.ext.save(w);
    }

    fn load(&mut self, r: &mut Reader) -> Loaded {
        self.ext.load(r)
    }
}

/// `valuewhen` (design 0040, §3.5): `x` on the tick `cond` was true for the
/// `k`-th most recent time (0: the latest), from a ring of the last `k + 1`
/// captures. A NaN `cond` gives NaN and captures nothing. A ring that isn't
/// full reads as NaN. The ring fills on captures, which may come at any tick,
/// so it is reserved whole when the program loads (at most `MAX_OCCURRENCE + 1`
/// values, 512 KiB) and never allocates on a tick.
#[derive(Clone, Debug)]
pub struct ValueWhen {
    buf: Vec<f64>,
    head: usize,
    count: usize,
}

/// The largest `valuewhen` occurrence a program may ask for (design 0040, §3.5).
pub const MAX_OCCURRENCE: usize = 65_535;

impl ValueWhen {
    /// A ring of `size = k + 1` captures, every slot NaN.
    pub fn new(size: usize) -> Self {
        ValueWhen { buf: vec![NAN; size], head: 0, count: 0 }
    }
    #[inline(always)]
    pub fn step(&mut self, c: f64, x: f64) -> f64 {
        if c.is_nan() {
            return NAN;
        }
        let size = self.buf.len();
        if c != 0.0 {
            self.buf[self.head] = x;
            self.head = if self.head + 1 < size { self.head + 1 } else { 0 };
            if self.count < size {
                self.count += 1;
            }
        }
        // full: `head` is the oldest capture, the `k`-th most recent
        if self.count == size {
            self.buf[self.head]
        } else {
            NAN
        }
    }

    pub(crate) fn save(&self, w: &mut Writer) {
        w.f64s(&self.buf);
        w.usize(self.head);
        w.usize(self.count);
    }

    pub(crate) fn load(&mut self, r: &mut Reader) -> Loaded {
        r.f64s_into(&mut self.buf)?;
        self.head = r.usize()?;
        self.count = r.usize()?;
        let size = self.buf.len();
        r.check(self.head < size && (self.count == size || self.head == self.count),
                "a valuewhen ring's counters out of range")
    }
}

/// All stateful kernels behind one enum (static dispatch, no allocation per tick).
#[derive(Clone, Debug)]
pub enum Stateful {
    Lag(Lag),
    RollSum(RollSum),
    RollVar(RollVar),
    RollExt(RollExt),
    Ema(Ema),
    CumSum(CumSum),
    CumExt(CumExt),
    ExpStats(ExpStats),
    FFill(FFill),
    BarsSince(BarsSince),
    RollCount(RollCount),
    // design 0019
    RollOrder(RollOrder),
    RollMeanDev(RollMeanDev),
    RollWeighted(RollWeighted),
    // design 0040
    CumProd(CumProd),
    RollMoment(RollMoment),
    RollArgExt(RollArgExt),
}

macro_rules! dispatch {
    ($self:expr, $k:ident => $body:expr) => {
        match $self {
            Stateful::Lag($k) => $body,
            Stateful::RollSum($k) => $body,
            Stateful::RollVar($k) => $body,
            Stateful::RollExt($k) => $body,
            Stateful::Ema($k) => $body,
            Stateful::CumSum($k) => $body,
            Stateful::CumExt($k) => $body,
            Stateful::ExpStats($k) => $body,
            Stateful::FFill($k) => $body,
            Stateful::BarsSince($k) => $body,
            Stateful::RollCount($k) => $body,
            Stateful::RollOrder($k) => $body,
            Stateful::RollMeanDev($k) => $body,
            Stateful::RollWeighted($k) => $body,
            Stateful::CumProd($k) => $body,
            Stateful::RollMoment($k) => $body,
            Stateful::RollArgExt($k) => $body,
        }
    };
}

impl Stateful {
    /// Row schedule: one tick.
    #[inline(always)]
    pub fn step(&mut self, x: f64) -> f64 {
        dispatch!(self, k => k.step(x))
    }

    /// The snapshot tag of each kernel.
    pub fn tag(&self) -> u8 {
        match self {
            Stateful::Lag(_) => 1,
            Stateful::RollSum(_) => 2,
            Stateful::RollVar(_) => 3,
            Stateful::RollExt(_) => 4,
            Stateful::Ema(_) => 5,
            Stateful::CumSum(_) => 6,
            Stateful::CumExt(_) => 7,
            Stateful::ExpStats(_) => 8,
            Stateful::FFill(_) => 9,
            Stateful::BarsSince(_) => 10,
            Stateful::RollCount(_) => 11,
            Stateful::RollOrder(_) => TAG_RORD,
            Stateful::RollMeanDev(_) => TAG_RMDEV,
            Stateful::RollWeighted(_) => TAG_RWSUM,
            Stateful::CumProd(_) => TAG_CUMPROD,
            Stateful::RollMoment(_) => TAG_RMOM,
            Stateful::RollArgExt(_) => TAG_RARGEXT,
        }
    }

    pub(crate) fn save(&self, w: &mut Writer) {
        dispatch!(self, k => k.save(w))
    }

    pub(crate) fn load(&mut self, r: &mut Reader) -> Loaded {
        dispatch!(self, k => k.load(r))
    }

    /// Column schedule: the whole history. The match is hoisted out of the
    /// loop, but each element still goes through the very same `step`, except
    /// for `RollVar`, whose `run` repeats `step`'s arithmetic in its steady state.
    pub fn run(&mut self, xs: &[f64], out: &mut [f64]) {
        if let Stateful::RollVar(k) = self {
            return k.run(xs, out);
        }
        dispatch!(self, k => {
            for (o, &x) in out.iter_mut().zip(xs) {
                *o = k.step(x);
            }
        })
    }
}

// ------------------------------------------------- higher timeframes (design 0018)

/// The `kind` parameter of a `tf` node (§5.2).
pub(crate) const TF_SUM: u8 = 4;
pub(crate) const TF_COUNT: u8 = 5;
pub(crate) const TF_CLOSED: u8 = 6;
pub(crate) const TF_FRESH: u8 = 7;
pub(crate) const TF_START: u8 = 8;
pub(crate) const TF_END: u8 = 9;
pub(crate) const TF_DATE: u8 = 10;
const TF_FIRST: u8 = 0;
const TF_LAST: u8 = 1;
const TF_MAX: u8 = 2;
const TF_MIN: u8 = 3;
const DAY_US: f64 = 86_400_000_000.0;

/// The fixed-period bucket `[start, end)` containing `t`: `fmod` is exact in
/// IEEE 754, and so are the subtraction and the addition (whole µs below
/// 2^53); a division could round across a boundary (design 0018, §3.2).
#[inline]
fn tf_bucket(t: f64, period: f64, origin: f64) -> (f64, f64) {
    let mut r = (t - origin) % period;
    if r < 0.0 {
        r += period; // times before the origin
    }
    let start = t - r;
    (start, start + period)
}

/// Days since 1970-01-01 (UTC) of the instant `start`, exactly.
#[inline]
fn tf_date(start: f64) -> f64 {
    let mut r = start % DAY_US;
    if r < 0.0 {
        r += DAY_US;
    }
    (start - r) / DAY_US
}

/// Whether a gated node steps on this row: its gate is true (non-zero, not NaN).
#[inline(always)]
pub(crate) fn gate_open(g: f64) -> bool {
    !g.is_nan() && g != 0.0
}

/// One accessor of a higher timeframe, stepped once per base row (design
/// 0018, §3.3), line by line as `Tf` in `python/weir/engine_py.py`.
///
/// Each row `t`: (1) find its bucket (`fmod`, or the table's cursor); on the
/// stream's first row the bucket counts only if the row is at or before its
/// start (D5); (2) finish an open bucket whose end `t` has reached (its last
/// bar never came), before this row counts; (3) open the row's bucket if none
/// is open; (4) accumulate the value, skipping NaN; (5) the clock rule: finish
/// the bucket if `t + bar >= end`; (6) output. Fixed-size state, no
/// allocation, O(1) amortised work per row.
#[derive(Clone, Debug)]
pub struct Tf {
    kind: u8,
    so_far: bool,
    period: f64,
    origin: f64,
    bar: f64,
    table: Option<Table>,
    /// The table cursor: the first part that ends after `cursor_t`, the last
    /// row looked up (NaN before the first). It is a function of `cursor_t`,
    /// which is what a snapshot holds.
    cursor: Cursor,
    cursor_t: f64,
    /// The open bucket: its trading date (a table's), bounds, accumulators.
    date: f64,
    started: bool,
    counting: bool,
    open: bool,
    start: f64,
    end: f64,
    n: u64,
    first: f64,
    last: f64,
    hi: f64,
    lo: f64,
    acc: Neumaier,
    /// The last completed bucket: its value, bounds and date.
    done: f64,
    done_start: f64,
    done_end: f64,
    done_date: f64,
    closed: bool,
    /// `fresh` (D8): the end of the calendar's bucket after the completed
    /// one, and the table cursor at `done_end` that found it (`next_t`, NaN
    /// until the first). Both are functions of `done_end`, so a snapshot
    /// doesn't hold them; `row_end` is this row's end, `t + bar`.
    next: Cursor,
    next_t: f64,
    next_end: f64,
    row_end: f64,
}

// A planted bug (design 0018, phase 4): `fresh` against the newest bucket
// any kernel on this thread (any lane) has completed.
#[cfg(test)]
thread_local! {
    pub(crate) static FRESH_NEWEST: std::cell::Cell<f64> = const { std::cell::Cell::new(f64::NAN) };
}

#[cfg(test)]
fn fresh_across_lanes(done_end: f64) -> bool {
    FRESH_NEWEST.with(|c| {
        let m = c.get();
        if m.is_nan() || done_end > m {
            c.set(done_end);
        }
        done_end == c.get()
    })
}

#[cfg(not(test))]
fn fresh_across_lanes(_: f64) -> bool {
    false
}

impl Tf {
    /// A `tf` node's kernel; the parser has checked the parameters.
    pub(crate) fn new(kind: u8, so_far: bool, period: f64, origin: f64, bar: f64, table: Option<Table>) -> Self {
        Tf { kind, so_far, period, origin, bar, table, cursor: Cursor::default(), cursor_t: NAN, date: NAN,
             started: false, counting: true, open: false, start: NAN, end: NAN, n: 0, first: NAN, last: NAN,
             hi: NAN, lo: NAN, acc: Neumaier::default(), done: NAN, done_start: NAN, done_end: NAN, done_date: NAN,
             closed: false, next: Cursor::default(), next_t: NAN, next_end: NAN, row_end: NAN }
    }

    /// Whether this is a completed `fresh` accessor (D8).
    #[inline]
    fn is_fresh(&self) -> bool {
        self.kind == TF_FRESH && !self.so_far
    }

    /// Whether this is a completed `closed` accessor: what a gate reads.
    pub(crate) fn is_closed_flag(&self) -> bool {
        self.kind == TF_CLOSED && !self.so_far
    }

    /// The base bar length, in µs.
    pub(crate) fn bar(&self) -> f64 {
        self.bar
    }

    /// The calendar table, if the buckets come from one.
    pub(crate) fn table(&self) -> Option<&Table> {
        self.table.as_ref()
    }

    fn reset(&mut self) {
        self.n = 0;
        self.first = NAN;
        self.last = NAN;
        self.hi = NAN;
        self.lo = NAN;
        self.acc = Neumaier::default();
    }

    fn add(&mut self, x: f64) {
        if self.n == 0 {
            self.first = x;
            self.hi = x;
            self.lo = x;
        } else {
            if x > self.hi {
                self.hi = x;
            }
            if x < self.lo {
                self.lo = x;
            }
        }
        self.last = x;
        self.acc.add(x);
        self.n += 1;
    }

    fn value(&self) -> f64 {
        match self.kind {
            TF_FIRST => self.first,
            TF_LAST => self.last,
            TF_MAX => self.hi,
            TF_MIN => self.lo,
            TF_SUM => {
                if self.n > 0 {
                    self.acc.value()
                } else {
                    NAN
                }
            }
            TF_COUNT => self.n as f64,
            _ => NAN,
        }
    }

    fn finish(&mut self) {
        if self.counting {
            self.done = self.value();
            self.done_start = self.start;
            self.done_end = self.end;
            self.done_date = if self.table.is_none() { tf_date(self.start) } else { self.date };
            self.closed = true;
            if self.is_fresh() {
                self.find_next();
            }
        }
        self.counting = true;
        self.open = false;
    }

    /// `next_end`: the end of the calendar's bucket after the completed one
    /// (infinite past the table). On a table, a second cursor that only moves
    /// forward, as `done_end` does: the first part ending after `done_end`
    /// is the next bucket's first part.
    fn find_next(&mut self) {
        let tab = match &self.table {
            Some(tab) => tab,
            None => {
                self.next_end = self.done_end + self.period;
                if planted(Bug::FreshByBucketLength) {
                    self.next_end = self.done_end + (self.done_end - self.done_start);
                }
                return;
            }
        };
        if self.next_t.is_nan() {
            self.next = tab.locate(self.done_end);
        }
        self.next_t = self.done_end;
        self.next_end = if tab.seek(&mut self.next, self.done_end) { tab.at(&self.next).end } else { f64::INFINITY };
        if planted(Bug::FreshByBucketLength) {
            self.next_end = self.done_end + (self.done_end - self.done_start);
        }
    }

    /// The table bucket containing `t`: `(start, end, date, inside)`. The
    /// cursor moves forward past the parts that end at or before `t` (from a
    /// binary search on the first row). A row past the table (which the
    /// streams and backtests reject before any kernel steps) is in no bucket.
    fn lookup(&mut self, t: f64) -> (f64, f64, f64, bool) {
        let tab = match &self.table {
            Some(tab) => tab,
            None => return (NAN, NAN, NAN, false),
        };
        if self.cursor_t.is_nan() {
            self.cursor = tab.locate(t);
        }
        self.cursor_t = t;
        if !tab.seek(&mut self.cursor, t) {
            return (NAN, NAN, NAN, false);
        }
        let at = tab.at(&self.cursor);
        (at.start, at.end, at.date, at.part_start <= t)
    }

    /// One base row: the value `x` at the timestamp `t`.
    pub fn step(&mut self, x: f64, t: f64) -> f64 {
        if t.is_nan() {
            return NAN;
        }
        self.closed = false;
        self.row_end = t + self.bar;
        let before = self.cursor_t;
        let (start, end, date, inside) = if self.table.is_none() {
            let (s, e) = tf_bucket(t, self.period, self.origin);
            (s, e, NAN, true)
        } else {
            self.lookup(t)
        };
        if !self.started {
            // 1. the first row: a partial first bucket doesn't count
            self.started = true;
            self.counting = t <= start;
        } else if !self.counting && !self.open && before < start {
            // the partial bucket ended without a row: this is one after it, seen from before its start
            self.counting = true;
        }
        if self.open && t >= self.end {
            // 2. a bucket whose last bar never came
            self.finish();
            if planted(Bug::FreshOnlyOnClosingRow) {
                // a planted bug (design 0018, phase 4): only the lane that had the closing row is fresh
                self.next_end = NAN;
            }
        }
        let mut opened = false;
        if !self.open && inside {
            // 3. open the row's bucket
            self.open = true;
            self.start = start;
            self.end = end;
            if self.table.is_some() {
                self.date = date;
            }
            opened = true;
            if !planted(Bug::SoFarResetWrongRow) {
                self.reset();
            }
        }
        if !self.open {
            // a row in no bucket (a break, a weekend, out of hours)
            return self.output(NAN);
        }
        if inside && !x.is_nan() {
            // 4. accumulate (a row between a bucket's sessions doesn't)
            self.add(x);
        }
        if opened && planted(Bug::SoFarResetWrongRow) {
            // a planted bug (design 0018, §6): the bucket reset after its opening row instead of before
            self.reset();
        }
        let developing = if self.counting && inside { self.value() } else { NAN };
        if t + self.bar >= self.end {
            // 5. the clock rule
            self.finish();
        }
        self.output(developing)
    }

    fn output(&self, developing: f64) -> f64 {
        if self.so_far {
            return developing;
        }
        match self.kind {
            TF_CLOSED => {
                if self.closed {
                    1.0
                } else {
                    0.0
                }
            }
            TF_FRESH => {
                let fresh = if planted(Bug::FreshAcrossLanes) {
                    // a planted bug (design 0018, phase 4): another lane's rows decide
                    fresh_across_lanes(self.done_end)
                } else {
                    // no bucket of the calendar ends in (done_end, t + bar]
                    self.row_end < self.next_end
                };
                if fresh {
                    1.0
                } else {
                    0.0
                }
            }
            TF_START => self.done_start,
            TF_END => self.done_end,
            TF_DATE => self.done_date,
            _ => self.done,
        }
    }

    /// The snapshot tag.
    pub(crate) const TAG: u8 = 44;

    /// The kernel's state, as `Tf.save` in Python: the cursor as the last row
    /// looked up, the flags, the open bucket and its accumulators, and the
    /// last completed bucket.
    pub(crate) fn save(&self, w: &mut Writer) {
        w.f64(self.cursor_t);
        for b in [self.started, self.counting, self.open, self.closed] {
            w.bool(b);
        }
        for v in [self.start, self.end, self.date] {
            w.f64(v);
        }
        w.u64(self.n);
        for v in [self.first, self.last, self.hi, self.lo] {
            w.f64(v);
        }
        self.acc.save(w);
        for v in [self.done, self.done_start, self.done_end, self.done_date] {
            w.f64(v);
        }
    }

    pub(crate) fn load(&mut self, r: &mut Reader) -> Loaded {
        let cursor_t = r.f64()?;
        match &self.table {
            Some(tab) if !cursor_t.is_nan() => {
                r.check(tab.contains(cursor_t), "a timeframe's cursor outside its calendar table")?;
                let mut c = tab.locate(cursor_t);
                r.check(tab.seek(&mut c, cursor_t), "a timeframe's cursor outside its calendar table")?;
                self.cursor = c;
            }
            Some(_) => self.cursor = Cursor::default(),
            None => r.check(cursor_t.is_nan(), "a cursor on a timeframe without a table")?,
        }
        self.cursor_t = cursor_t;
        self.started = r.bool()?;
        self.counting = r.bool()?;
        self.open = r.bool()?;
        self.closed = r.bool()?;
        self.start = r.f64()?;
        self.end = r.f64()?;
        self.date = r.f64()?;
        let n = r.u64()?;
        r.check(n <= MAX_COUNTER as u64, "a count beyond any history")?;
        self.n = n;
        self.first = r.f64()?;
        self.last = r.f64()?;
        self.hi = r.f64()?;
        self.lo = r.f64()?;
        self.acc.load(r)?;
        self.done = r.f64()?;
        self.done_start = r.f64()?;
        self.done_end = r.f64()?;
        self.done_date = r.f64()?;
        self.next = Cursor::default();
        self.next_t = NAN;
        self.next_end = NAN;
        if self.is_fresh() && !self.done_end.is_nan() && !planted(Bug::FreshNotRestored) {
            // a function of `done_end`: found again, not read
            if let Some(tab) = &self.table {
                r.check(tab.lo < self.done_end && self.done_end <= tab.hi, "a completed bucket outside its calendar table")?;
            }
            self.find_next();
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable)]
mod tests {
    use super::*;

    // Expected values from Python's exact integer and Fraction arithmetic
    // (`n / d` and `ticks.price_to_ticks`), the reference these must match.
    const RATIOS: &[(u128, u128, u64)] = &[
        (9007199254740993, 1, 0x4340000000000000),
        (9007199254740994, 1, 0x4340000000000001),
        (18014398509481986, 1, 0x4350000000000000),
        (18014398509481990, 1, 0x4350000000000002),
        (27021597764222979, 3, 0x4340000000000000),
        (81129638414606681695789005144063, 9007199254740992, 0x4340000000000000),
        (81129638414606681695789005144065, 9007199254740991, 0x4340000000000001),
        (106974083112389995042327638211319, 7790465965704963, 0x4348645286e51aac),
        (20683047192077732650677246310428, 8597441182986978, 0x432117fb446ec5fe),
        (101149279493664572274453689350805, 3091584043411221, 0x435d0f2045f40f4e),
        (39372731092732920851284980691021, 3637896759855376, 0x434339b3cf8b1adf),
        (138884731088847797457830988693323, 2597734614266908, 0x4367be2100e5b378),
        (78403988216229893067171967343220, 7001840183448355, 0x4343e4173e491b74),
        (94822458681431380255744962158375, 547320699676073, 0x43833c0452be5d41),
        (137008743271708182609303117497327, 8364642115515851, 0x434d1889fc28df4d),
        (50908937098934942240456665459443, 5749933921652753, 0x433f7482ec603071),
        (70071245072854762165349554343035, 1012470682690894, 0x436ebc0ee6dd5e9a),
        (32028027753526101499928826214886, 2810061888987078, 0x43443f0a05833c1b),
        (20367571232474391451018823281778, 846868958717903, 0x43555c6fddea1d15),
        (96687670157685386062026040727325, 5886929324155484, 0x434d2cd3effc44a7),
        (7351085246266385595699674472804, 7574608370016993, 0x430b953f5e5b2838),
        (12167983329608702734416396127861, 6346261030488086, 0x431b3f445d9c5e63),
        (128685524951462766555204514263251, 4980400952021732, 0x4356f2f80ae87796),
        (131036001404061989861323711806757, 7858852551345249, 0x434d9e4ff41abf50),
        (97883991858953149444406489603491, 2737053998077451, 0x435fc375901b0d04),
        (18105436837558653199783253889363, 599300308228460, 0x435ad52d3cd4f19c),
        (99179045609781165483019896549590, 877227440582528, 0x43791ab2be9caed9),
        (26575351534415676402232726502976, 5255584251318240, 0x4331f6f1d8dc4bcb),
        (10782830020416961767416318948206, 4984214801852159, 0x431ebe6377d93d50),
        (52206374179584257854246015711908, 521908943319905, 0x437636072228a01b),
        (33590031876411069907173197926416, 4285284033019099, 0x433bd909ed0421fc),
        (135967053288869531812201655858386, 6951103848861980, 0x43515f8ad67de8ff),
        (51324563216364942365552321416845, 1467855323866889, 0x435f0e46973f50fe),
        (10747565847415051304233821163801, 2781522750546503, 0x432b746b5c1f6655),
        (3806448055765136402813876139261, 7153328778809786, 0x42fe3f673c70f2c6),
        (32488877404603635630385698356596, 5833928300057609, 0x4333c8ef1b5c25a1),
        (106499951735886411506598175687119, 4314296793896094, 0x4355ecccd31e4497),
        (158211822012138495556662331027695, 1806234385478662, 0x437373087bfd17dc),
        (34322674639021718879945772921310, 1794178597176706, 0x4350fda9c9dcba76),
        (21845913872329733971391388763451, 2976337351991841, 0x433a1391744bf165),
        (85007033406212360618222067284038, 996591263033137, 0x4372f09e39d07681),
        (87110142102441215592679144633482, 7513049350353585, 0x43449892dd85e4a9),
        (55555253914269432718956574205197, 4155076636759191, 0x4347c02d817b1f10),
        (49281152562960134329341800480527, 7514591868037685, 0x43374c8595e3fece),
        (71029929717045561537102291404458, 8874144264706025, 0x433c6fba078ba250),
        (123536988993471228025555904575297, 5260556037235826, 0x4354db8f960ba602),
        (134654628219100228433887221747550, 7287100336710481, 0x43506985d1ee6a8f),
    ];
    /// ticks, source tick p/q, target tick p/q, then the result (`None`: overflow)
    type RetickCase = (i64, i64, i64, i64, i64, Option<i64>);
    const RETICKS: &[RetickCase] = &[
        (0, 3351372892321415, 5343023492321749, 7550126077384712, 5768015275260470, Some(0)),
        (-4744700391593748, 1793052275588137, 19635894771916, 1793052275588142, 19635894771921, Some(-4744700391594943)),
        (4288091348703113, 3424248008896120, 7521457427366190, 4705985347706199, 1812174496554455, Some(751755617760603)),
        (205, 4800249675776362, 5420257786382714, 6330071258616401, 2454805701453601, Some(70)),
        (1, 1935301385507129, 8690958437522010, 1935301385507125, 8690958437522009, Some(1)),
        (0, 8282494693411152, 2137458637617174, 8282494693411148, 2137458637617178, Some(0)),
        (0, 592760972185933, 5452675500140687, 6580897612723391, 291236002841107, Some(0)),
        (65, 6536605265823923, 6273911981348350, 6536605265823919, 6273911981348347, Some(65)),
        (9, 8888496970033659, 1899713577751320, 8888496970033658, 1899713577751321, Some(9)),
        (-1, 1018238838246924, 4934485571628281, 4425013045501655, 6683059955309893, Some(0)),
        (-1, 8727203421634556, 5203908113378544, 7603491563504065, 7462743255115331, Some(-2)),
        (1, 4938115184507428, 7005641108409048, 8789373423886006, 7186546974352100, Some(1)),
        (1, 3835056166124330, 1180524169463379, 8683741806410474, 4582822414510699, Some(2)),
        (0, 668098886799637, 3636520377476528, 668098886799637, 3636520377476529, Some(0)),
        (-4715971746510887, 5909508473167720, 6365678007024882, 5909508473167723, 6365678007024887, Some(-4715971746510888)),
        (0, 5487986206661074, 5429888545627339, 5430442124926588, 5506616901335640, Some(0)),
        (-6314029627132724, 6294887128054238, 1650478884173728, 6294887128054233, 1650478884173732, Some(-6314029627132744)),
        (1, 8845460377196913, 8527061826011709, 5169366092701358, 3083863147367125, Some(1)),
        (1723469562255867, 6081551989234898, 285011015481400, 3819887421003189, 3183870290155299, None),
        (0, 3603688972929525, 3586123826531567, 5147640965396847, 1278655501820575, Some(0)),
        (0, 6228537642724928, 4684921054281407, 6228537642724928, 4684921054281410, Some(0)),
        (0, 8472215211782680, 8123928203988371, 2330179982576554, 4739131241483540, Some(0)),
        (997, 2308287769751804, 1149614619420930, 2391837788157431, 5625305993732389, Some(4708)),
        (0, 7283031290709120, 3454115449385170, 7283031290709121, 3454115449385169, Some(0)),
        (1, 5114431513511261, 792543954838485, 5114431513511261, 792543954838480, Some(1)),
        (64, 3469750690292305, 6213398145359540, 367090722429423, 5006979995865735, Some(487)),
        (-1, 6943848727033913, 5497928454549739, 7341264518726638, 1669385009703230, Some(0)),
        (144, 8603054235190821, 4318021443106432, 8603054235190819, 4318021443106427, Some(144)),
        (1, 1052713418277799, 8706068001446784, 3883232315545232, 7952579848159358, Some(0)),
        (-160, 3304039841497677, 3548094215602605, 1778817526377142, 2326571412844323, Some(-195)),
        (7434183322136124, 7880873634149624, 6666799170974661, 2816665539444903, 1090812016062739, Some(3403336491423957)),
        (0, 2490848628324542, 3783219254577265, 7192385164827937, 5294706774537053, Some(0)),
        (-6469015380094104, 4116564946961413, 8102430844950719, 3707258727950788, 2483420132600242, Some(-2201684695801781)),
        (0, 8132695809520845, 8627759642118845, 8132695809520846, 8627759642118849, Some(0)),
        (-1, 6924079851696439, 5340625019073426, 6924079851696444, 5340625019073422, Some(-1)),
        (-1562340099720305, 5243257074544831, 4503882629983299, 5243257074544832, 4503882629983302, Some(-1562340099720306)),
        (-57, 8244702126922917, 4747147097181697, 8244702126922920, 4747147097181702, Some(-57)),
        (-1, 7107453370016575, 7885884883281409, 7107453370016576, 7885884883281406, Some(-1)),
        (0, 7302566344525784, 786137324397305, 7302566344525779, 786137324397307, Some(0)),
        (0, 598195121928250, 6992071581362973, 598195121928246, 6992071581362978, Some(0)),
        (0, 2941879733122343, 6706538610765865, 7524804705532855, 1024561234034188, Some(0)),
        (1, 6305597058611688, 599207796776031, 6305597058611692, 599207796776034, Some(1)),
        (1, 538416133219952, 5302476498693040, 7274458987036850, 1126337568081790, Some(0)),
        (535, 134579374232228, 5789955907218352, 134579374232225, 5789955907218351, Some(535)),
        (-4592158879695267, 5350522637874314, 2383329059821384, 5561270368778350, 8537387311671057, None),
        (-983, 8390036707797288, 8006375331289635, 8390036707797290, 8006375331289633, Some(-983)),
        (1, 2907911607745419, 1057215539954903, 375524355964967, 3819114136296023, Some(28)),
        (-662, 6727512105766613, 5145094083761797, 6727512105766615, 5145094083761793, Some(-662)),
        (5386477085297381, 3171516671662416, 8452228171341762, 3171516671662418, 8452228171341760, Some(5386477085297376)),
        (-74, 7791519502246138, 2544788731471175, 1538084752972795, 8982052049596815, Some(-1323)),
        (0, 6503836577742707, 3710074244755635, 6503836577742707, 3710074244755631, Some(0)),
        (910, 6875070654967971, 6524580696740421, 6929832111750426, 7521380067757183, Some(1041)),
        (27, 8950034480840447, 8599600551134405, 7405000074924895, 5101952027216097, Some(19)),
        (0, 4904587257399087, 5143521890305468, 4904587257399091, 5143521890305473, Some(0)),
        (-3900436040068620, 6463268507751201, 4796111768224869, 4038689567596882, 8281968220395049, None),
        (-1, 6207900030895684, 7821151027981906, 6207900030895683, 7821151027981905, Some(-1)),
        (-1, 4320391338266704, 3244479036211262, 4320391338266702, 3244479036211262, Some(-1)),
        (-1, 2041023559592697, 962024854203497, 5996444955483762, 8001468196358159, Some(-3)),
        (6624950719949158, 4717954816302844, 2113191689081829, 4717954816302845, 2113191689081824, Some(6624950719949141)),
        (0, 7335665569858858, 4882997437116408, 3922570234721530, 1558159562867741, Some(0)),
    ];

    #[test]
    fn ratio_to_f64_rounds_once_like_python() {
        for &(n, d, expected) in RATIOS {
            assert_eq!(ratio_to_f64(n, d).to_bits(), expected, "{n} / {d}");
        }
    }

    #[test]
    fn retick_matches_exact_rounding() {
        for &(ticks, sp, sq, p, q, expected) in RETICKS {
            let scale = Retick::new(TickScale::new(sp, sq).unwrap(), TickScale::new(p, q).unwrap());
            let mut overflow = Overflow::default();
            let got = scale.apply(ticks, &mut overflow, 0);
            match expected {
                Some(v) => assert_eq!((got, overflow.count), (v as f64, 0), "{ticks} * {sp}/{sq} / ({p}/{q})"),
                None => assert!(got.is_nan() && overflow.count == 1, "{ticks} * {sp}/{sq} / ({p}/{q})"),
            }
        }
    }

    #[test]
    fn half_pow_is_close_to_pow() {
        let mut y = 0.0;
        while y < 60.0 {
            let (a, b) = (half_pow(y), 0.5f64.powf(y));
            assert!((a - b).abs() <= 4.0 * f64::EPSILON * b, "y={y}: {a} vs {b}");
            y += 0.013_7;
        }
        assert_eq!(half_pow(0.0), 1.0);
        assert_eq!(half_pow(1.0), 0.5);
        assert_eq!(half_pow(3.0), 0.125);
        assert_eq!(half_pow(5000.0), 0.0);
    }

    fn same(ys: &[f64], want: &[f64]) -> bool {
        ys.len() == want.len() && ys.iter().zip(want).all(|(y, w)| y.to_bits() == w.to_bits() || (y.is_nan() && w.is_nan()))
    }

    #[test]
    fn bars_since_and_rolling_count() {
        let cs = [0.0, 1.0, 0.0, NAN, 0.0, 1.0, 1.0, 0.0];
        let mut b = BarsSince::new();
        let ys: Vec<f64> = cs.iter().map(|&c| b.step(c)).collect();
        assert!(same(&ys, &[NAN, 0.0, 1.0, NAN, 3.0, 0.0, 0.0, 1.0]), "{ys:?}");
        let mut r = RollCount::new(2);
        let ys: Vec<f64> = cs.iter().map(|&c| r.step(c)).collect();
        assert!(same(&ys, &[NAN, 1.0, 1.0, NAN, NAN, 1.0, 2.0, 1.0]), "{ys:?}");
    }

    #[test]
    fn time_window_is_closed_on_the_right() {
        // window (t - 10, t]: at t = 10 the value at t = 0 has just left
        let mut s = TimeSum::new(10.0, false);
        assert_eq!(s.step(1.0, 0.0), 1.0);
        assert_eq!(s.step(2.0, 5.0), 3.0);
        assert_eq!(s.step(4.0, 10.0), 6.0);
        assert_eq!(s.step(8.0, 10.0), 14.0); // same microsecond: both stay
        assert!(s.step(NAN, 30.0).is_nan()); // empty window
        assert_eq!(s.step(f64::INFINITY, 31.0), f64::INFINITY);
        assert_eq!(s.step(1.0, 45.0), 1.0); // the infinity has left
    }

    #[test]
    fn time_min_max_and_var() {
        let mut mx = TimeExt::new(3.0, true);
        let ys: Vec<f64> = [(5.0, 0.0), (1.0, 1.0), (2.0, 2.0), (NAN, 3.0), (0.0, 5.0)]
            .iter()
            .map(|&(x, t)| mx.step(x, t))
            .collect();
        assert_eq!(ys, vec![5.0, 5.0, 5.0, 2.0, 0.0]); // at t = 5 the window (2, 5] holds only 0
        let mut v = TimeVar::new(100.0, false);
        assert!(v.step(1.0, 0.0).is_nan());
        assert_eq!(v.step(3.0, 1.0), 2.0);
    }
}
