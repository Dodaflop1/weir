//! Operator kernels.
//!
//! Every stateful operator is a struct with a single `step(x) -> y` method.
//! Backtests call it over a whole column; live trading calls it once per tick.
//! Because it is the *same function* receiving the *same inputs in the same
//! order*, the two modes agree bit for bit.
//!
//! These mirror `python/weir/engine_py.py` operation for operation.

use std::collections::VecDeque;

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};

pub const NAN: f64 = f64::NAN;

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
}

#[inline(always)]
fn b(v: bool) -> f64 {
    if v {
        1.0
    } else {
        0.0
    }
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
    fn record(&mut self, row: usize) -> f64 {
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

/// Positive exact scale, with a fast path for ordinary tick sizes.
#[derive(Clone, Debug)]
pub enum TickScale {
    Small { p: i64, q: i64 },
    Exact(BigRational),
}

impl TickScale {
    pub(crate) fn new(ratio: BigRational) -> Self {
        let small = |n: &BigInt| n.to_i64().filter(|&n| n <= MAX_TICKS);
        match (small(ratio.numer()), small(ratio.denom())) {
            (Some(p), Some(q)) => Self::Small { p, q },
            _ => Self::Exact(ratio),
        }
    }

    pub(crate) fn ticks_to_price(&self, ticks: i64) -> f64 {
        match self {
            Self::Small { p, q } => {
                let numerator = i128::from(ticks) * i128::from(*p);
                if (-i128::from(MAX_TICKS)..=i128::from(MAX_TICKS)).contains(&numerator) {
                    return numerator as f64 / *q as f64;
                }
                // Round once, even when the integer product cannot fit in an f64.
                BigRational::new_raw(numerator.into(), (*q).into()).to_f64().unwrap()
            }
            Self::Exact(scale) => {
                BigRational::new_raw(scale.numer() * ticks, scale.denom().clone()).to_f64().unwrap()
            }
        }
    }

    pub(crate) fn price_to_ticks(&self, price: f64, overflow: &mut Overflow, row: usize) -> f64 {
        if price.is_nan() {
            return NAN;
        }
        if !price.is_finite() {
            return overflow.record(row);
        }
        let scaled = match self {
            // Keep the two roundings, in this order, as in ticks._scale_scalar.
            Self::Small { p, q } => (price * *q as f64) / *p as f64,
            Self::Exact(scale) => (BigRational::from_float(price).unwrap() / scale).to_f64().unwrap(),
        };
        if scaled.abs() > MAX_TICKS as f64 {
            return overflow.record(row);
        }
        let whole = scaled.floor();
        let ticks = whole as i128 + i128::from(scaled - whole >= 0.5);
        overflow.checked(ticks, row)
    }

    pub(crate) fn money_move(&self, weight: f64, delta: i64) -> f64 {
        match self {
            Self::Small { p, q } => (weight * (i128::from(delta) * i128::from(*p)) as f64) / *q as f64,
            Self::Exact(scale) => match BigRational::from_float(weight) {
                Some(weight) => (weight * BigInt::from(delta) * scale).to_f64().unwrap(),
                None => weight * self.ticks_to_price(delta),
            },
        }
    }

    fn retick(&self, ticks: i64, overflow: &mut Overflow, row: usize) -> f64 {
        match self {
            Self::Small { p, q } => {
                let numerator = i128::from(ticks) * i128::from(*p);
                let divisor = i128::from(*q);
                let whole = numerator.div_euclid(divisor);
                let remainder = numerator.rem_euclid(divisor);
                overflow.checked(whole + i128::from(remainder * 2 >= divisor), row)
            }
            Self::Exact(scale) => {
                let (whole, rem) = (scale.numer() * ticks).div_mod_floor(scale.denom());
                let rounded: BigInt = if (rem << 1) >= *scale.denom() { whole + 1 } else { whole };
                match rounded.to_i128() {
                    Some(value) => overflow.checked(value, row),
                    None => overflow.record(row),
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct IntRollSum {
    window: VecDeque<f64>,
    size: usize,
    missing: usize,
    total: i128,
}

impl IntRollSum {
    pub(crate) fn new(size: usize) -> Self {
        Self { window: VecDeque::with_capacity(size), size, missing: 0, total: 0 }
    }

    fn step(&mut self, x: f64, overflow: &mut Overflow, row: usize) -> f64 {
        if self.window.len() == self.size {
            let old = self.window.pop_front().unwrap();
            self.missing -= usize::from(old.is_nan());
            self.total -= old as i64 as i128; // NaN casts to zero
        }
        self.window.push_back(x);
        self.missing += usize::from(x.is_nan());
        self.total += x as i64 as i128;
        if self.window.len() < self.size || self.missing != 0 {
            NAN
        } else {
            overflow.checked(self.total, row)
        }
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
    Retick(TickScale),
}

impl Fixed {
    pub(crate) fn multiplier(factor: BigInt) -> Self {
        // Beyond this range the result always overflows, except for zero.
        let bound = MAX_TICKS + 1;
        Self::Mul(factor.to_i64().unwrap_or_else(|| if factor.is_negative() { -bound } else { bound }))
    }

    #[inline]
    pub(crate) fn step(&mut self, x: f64, y: f64, overflow: &mut Overflow, row: usize) -> f64 {
        if let Self::RollSum(sum) = self {
            return sum.step(x, overflow, row);
        }
        if x.is_nan() {
            return NAN;
        }
        // Valid tick inputs fit through i64 exactly. i128 also holds the sum of
        // a full usize-length history of such values, even across overflowing rows.
        let ticks = || x as i64 as i128;
        match self {
            Self::Add if !y.is_nan() => overflow.checked(ticks() + y as i64 as i128, row),
            Self::Sub if !y.is_nan() => overflow.checked(ticks() - y as i64 as i128, row),
            Self::Add | Self::Sub => NAN,
            Self::Mul(factor) => overflow.checked(ticks() * i128::from(*factor), row),
            Self::CumSum(total) => {
                *total += ticks();
                overflow.checked(*total, row)
            }
            Self::TickToPrice(scale) => scale.ticks_to_price(x as i64),
            Self::PriceToTick(scale) if x.is_finite() => scale.price_to_ticks(x, overflow, row),
            Self::PriceToTick(_) => overflow.record(row),
            Self::Retick(scale) => scale.retick(x as i64, overflow, row),
            Self::RollSum(_) => unreachable!(),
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
}

// -------------------------------------------------------------- stateful

#[derive(Clone, Debug)]
pub struct Lag {
    buf: Vec<f64>,
    i: usize,
}

impl Lag {
    pub fn new(k: usize) -> Self {
        Lag { buf: vec![NAN; k], i: 0 }
    }
    #[inline(always)]
    pub fn step(&mut self, x: f64) -> f64 {
        let y = self.buf[self.i];
        self.buf[self.i] = x;
        self.i += 1;
        if self.i == self.buf.len() {
            self.i = 0;
        }
        y
    }
}

/// Rolling sum / mean. NaN until `n` values have been seen or while a NaN is
/// inside the window. Compensated add/remove plus an exact recompute every `n`
/// ticks, so floating-point drift stays bounded (amortised O(1)).
#[derive(Clone, Debug)]
pub struct RollSum {
    n: usize,
    mean: bool,
    buf: Vec<f64>,
    head: usize,
    count: usize,
    nans: usize,
    acc: Neumaier,
}

impl RollSum {
    pub fn new(n: usize, mean: bool) -> Self {
        RollSum { n, mean, buf: vec![0.0; n], head: 0, count: 0, nans: 0, acc: Neumaier::default() }
    }
    #[inline(always)]
    pub fn step(&mut self, x: f64) -> f64 {
        let n = self.n;
        if self.count == n {
            let old = self.buf[self.head];
            if old.is_nan() {
                self.nans -= 1;
            } else {
                self.acc.add(-old);
            }
        } else {
            self.count += 1;
        }
        self.buf[self.head] = x;
        if x.is_nan() {
            self.nans += 1;
        } else {
            self.acc.add(x);
        }
        self.head += 1;
        if self.head == n {
            self.head = 0;
            if self.count == n {
                let mut acc = Neumaier::default();
                for &v in &self.buf {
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
        let s = self.acc.value();
        if self.mean {
            s / n as f64
        } else {
            s
        }
    }
}

/// Rolling sample variance / std (ddof = 1): Welford add/remove on values
/// shifted by a pivot (so the running mean stays small and keeps its digits,
/// even for prices like 1e6 moving by 1e-3), with an exact two-pass recompute
/// every `n` ticks that also re-centres the pivot.
#[derive(Clone, Debug)]
pub struct RollVar {
    n: usize,
    std: bool,
    buf: Vec<f64>,
    head: usize,
    count: usize,
    nans: usize,
    k: usize,
    pivot: f64,
    mean: f64,
    m2: f64,
}

impl RollVar {
    pub fn new(n: usize, std: bool) -> Self {
        RollVar { n, std, buf: vec![0.0; n], head: 0, count: 0, nans: 0, k: 0, pivot: NAN, mean: 0.0, m2: 0.0 }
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
        self.pivot = self.buf.iter().copied().find(|v| !v.is_nan()).unwrap_or(NAN);
        let mut k = 0usize;
        let mut s = Neumaier::default();
        for &v in &self.buf {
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
        for &v in &self.buf {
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
            let old = self.buf[self.head];
            if old.is_nan() {
                self.nans -= 1;
            } else {
                self.remove(old);
            }
        } else {
            self.count += 1;
        }
        self.buf[self.head] = x;
        if x.is_nan() {
            self.nans += 1;
        } else {
            self.add(x);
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
}

/// Rolling min / max with a monotonic deque: amortised O(1) per tick.
#[derive(Clone, Debug)]
pub struct RollExt {
    n: usize,
    is_max: bool,
    dq: VecDeque<(i64, f64)>,
    t: i64,
    last_nan: i64,
}

impl RollExt {
    pub fn new(n: usize, is_max: bool) -> Self {
        RollExt { n, is_max, dq: VecDeque::with_capacity(n + 1), t: 0, last_nan: -1 }
    }
    #[inline(always)]
    pub fn step(&mut self, x: f64) -> f64 {
        let t = self.t;
        self.t += 1;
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
#[derive(Clone, Debug)]
pub struct TimeSum {
    w: f64,
    mean: bool,
    dq: VecDeque<(f64, f64)>,
    acc: Neumaier,
    pinf: usize,
    ninf: usize,
    since: usize,
}

impl TimeSum {
    pub fn new(w: f64, mean: bool) -> Self {
        TimeSum { w, mean, dq: VecDeque::new(), acc: Neumaier::default(), pinf: 0, ninf: 0, since: 0 }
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
}

/// Sample variance / std (ddof = 1) over a time window: Welford add/remove on
/// values shifted by a pivot, recomputed exactly (two-pass, re-centred) on the
/// same schedule as `TimeSum`. NaN with fewer than two values, or while an
/// infinity is in the window.
#[derive(Clone, Debug)]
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
}

impl TimeVar {
    pub fn new(w: f64, std: bool) -> Self {
        TimeVar { w, std, dq: VecDeque::new(), inf: 0, since: 0, k: 0, pivot: NAN, mean: 0.0, m2: 0.0 }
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
}

/// Min / max over a time window: a monotonic deque of `(t, x)`, amortised O(1).
#[derive(Clone, Debug)]
pub struct TimeExt {
    w: f64,
    is_max: bool,
    dq: VecDeque<(f64, f64)>,
}

impl TimeExt {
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
}

/// The time-window kernels: two inputs per tick, the value and its timestamp.
#[derive(Clone, Debug)]
pub enum Timed {
    Sum(TimeSum),
    Var(TimeVar),
    Ext(TimeExt),
    Ema(TimeEma),
}

impl Timed {
    #[inline(always)]
    pub fn step(&mut self, x: f64, t: f64) -> f64 {
        match self {
            Timed::Sum(k) => k.step(x, t),
            Timed::Var(k) => k.step(x, t),
            Timed::Ext(k) => k.step(x, t),
            Timed::Ema(k) => k.step(x, t),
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
}

/// How many of the last n conditions were true (nonzero). Same window rules as
/// `RollSum`: NaN until n ticks are seen and while a NaN is in the window.
#[derive(Clone, Debug)]
pub struct RollCount {
    n: usize,
    buf: Vec<f64>,
    head: usize,
    count: usize,
    trues: usize,
    nans: usize,
}

impl RollCount {
    pub fn new(n: usize) -> Self {
        RollCount { n, buf: vec![0.0; n], head: 0, count: 0, trues: 0, nans: 0 }
    }
    #[inline(always)]
    pub fn step(&mut self, c: f64) -> f64 {
        let n = self.n;
        if self.count == n {
            let old = self.buf[self.head];
            if old.is_nan() {
                self.nans -= 1;
            } else if old != 0.0 {
                self.trues -= 1;
            }
        } else {
            self.count += 1;
        }
        self.buf[self.head] = c;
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
        }
    };
}

impl Stateful {
    /// Row schedule: one tick.
    #[inline(always)]
    pub fn step(&mut self, x: f64) -> f64 {
        dispatch!(self, k => k.step(x))
    }

    /// Column schedule: the whole history. The match is hoisted out of the
    /// loop, but each element still goes through the very same `step`.
    pub fn run(&mut self, xs: &[f64], out: &mut [f64]) {
        dispatch!(self, k => {
            for (o, &x) in out.iter_mut().zip(xs) {
                *o = k.step(x);
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
