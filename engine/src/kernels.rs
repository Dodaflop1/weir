//! Operator kernels.
//!
//! Every stateful operator is a struct with a single `step(x) -> y` method.
//! Backtests call it over a whole column; live trading calls it once per tick.
//! Because it is the *same function* receiving the *same inputs in the same
//! order*, the two modes agree bit for bit.
//!
//! These mirror `python/weir/engine_py.py` operation for operation.

use std::collections::VecDeque;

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
