//! Hand-fused Rust versions of three signals: what a JIT with LLVM-quality
//! code generation could reach while keeping Weir's semantics (NaN rules,
//! kernels, operation order). Each is one loop over ticks calling the same
//! inlined kernel functions as the interpreter, with every intermediate in a
//! local. Checked bit for bit against the interpreter in `main.rs`.

use weir_engine::kernels::{binary, select, unary, BinOp, Ema, Lag, RollSum, RollVar, UnOp};

pub fn ema_cross(close: &[f64], out: &mut [f64]) {
    let (mut f, mut s) = (Ema::new(12.0), Ema::new(26.0));
    let (mut lf, mut ls) = (Lag::new(1), Lag::new(1));
    for (o, &c) in out.iter_mut().zip(close) {
        let (e1, e2) = (f.step(c), s.step(c));
        let (p1, p2) = (lf.step(e1), ls.step(e2));
        let up = binary(BinOp::And, binary(BinOp::Gt, e1, e2), binary(BinOp::Le, p1, p2));
        let down = binary(BinOp::And, binary(BinOp::Lt, e1, e2), binary(BinOp::Ge, p1, p2));
        let x = select(up, 1.0, select(down, -1.0, 0.0));
        *o = select(unary(UnOp::IsNan, x), 0.0, x);
    }
}

pub fn ut_bot(high: &[f64], low: &[f64], close: &[f64], out: &mut [f64]) {
    let (mut lag_c, mut lag_stop) = (Lag::new(1), Lag::new(1));
    let mut atr = Ema::new(19.0);
    let mut stop = 0.0f64; // scan state
    for i in 0..out.len() {
        let (h, l, c) = (high[i], low[i], close[i]);
        let pc = lag_c.step(c);
        let tr = binary(
            BinOp::Max2,
            binary(BinOp::Max2, h - l, unary(UnOp::Abs, h - pc)),
            unary(UnOp::Abs, pc - l),
        );
        let n = 1.0 * atr.step(tr);
        let (lo, hi) = (c - n, c + n);
        // scan: NaN capture -> NaN out, state kept
        let st = if lo.is_nan() || hi.is_nan() || c.is_nan() || pc.is_nan() {
            NAN
        } else {
            let s = stop;
            let a = binary(BinOp::Gt, c, s);
            let both_up = binary(BinOp::And, a, binary(BinOp::Gt, pc, s));
            let both_dn = binary(BinOp::And, binary(BinOp::Lt, c, s), binary(BinOp::Lt, pc, s));
            stop = select(
                both_up,
                binary(BinOp::Max2, s, lo),
                select(both_dn, binary(BinOp::Min2, s, hi), select(a, lo, hi)),
            );
            stop
        };
        let ps = lag_stop.step(st);
        let buy = binary(BinOp::And, binary(BinOp::Gt, c, st), binary(BinOp::Le, pc, ps));
        let sell = binary(BinOp::And, binary(BinOp::Lt, c, st), binary(BinOp::Ge, pc, ps));
        let x = select(buy, 1.0, select(sell, -1.0, 0.0));
        out[i] = select(unary(UnOp::IsNan, x), 0.0, x);
    }
}

const NAN: f64 = f64::NAN;

pub fn zscore_100(close: &[f64], out: &mut [f64]) {
    let (mut m, mut v) = (RollSum::new(100, true), RollVar::new(100, true));
    for (o, &c) in out.iter_mut().zip(close) {
        let d = c - m.step(c);
        *o = binary(BinOp::Div, d, v.step(c));
    }
}
