//! The column schedule (backtests): each node runs over its whole input
//! column in a tight loop; columns are freed as soon as their last consumer
//! has run. Stateful kernels go through the very same `step` as the row
//! schedule in `stream.rs`, so the two agree bit for bit.

use crate::broker;
use crate::ir::{args_of, Ir, Op};
use crate::kernels::{binary, select, unary, BinOp, Overflow, UnOp, NAN};

/// Run `ir` over `t` rows. The caller has checked the shapes: one column of
/// length `t` per input, and `out` holds `outputs * t` values, output j at
/// `out[j * t .. (j + 1) * t]`.
pub(crate) fn run(ir: &Ir, inputs: &[&[f64]], t: usize, out: &mut [f64]) -> Overflow {
    let mut ops = ir.ops.clone(); // fresh kernel state for this run
    let mut overflow = Overflow::default();
    let mut cols: Vec<Vec<f64>> = vec![Vec::new(); ops.len()];
    // `i` indexes three parallel vectors and splits `cols` at itself, so a range loop is clearest
    #[allow(clippy::needless_range_loop)]
    for i in 0..ops.len() {
        let (done, rest) = cols.split_at_mut(i);
        let col = |j: usize| -> &[f64] {
            match &ir.ops[j] {
                Op::Input(c) => inputs[*c],
                _ => &done[j],
            }
        };
        match &mut ops[i] {
            Op::Input(_) => {
                rest[0] = Vec::new();
                continue;
            }
            Op::Slot(_) => continue, // filled in by its multi-output node
            Op::Broker(b) => {
                // stateful across bars: stepped row by row through the same `step` live uses
                let args: Vec<&[f64]> = b.args.iter().map(|&c| col(c)).collect();
                let mut outs: Vec<Vec<f64>> = (0..broker::N_OUT).map(|_| vec![0.0f64; t]).collect();
                let mut row = [0.0f64; broker::N_ARGS];
                for ti in 0..t {
                    for (r, c) in row.iter_mut().zip(&args) {
                        *r = c[ti];
                    }
                    b.step_with_overflow(&row, &mut overflow, ti);
                    for (o, &y) in outs.iter_mut().zip(&b.out) {
                        o[ti] = y;
                    }
                }
                for (j, o) in outs.into_iter().enumerate() {
                    rest[j] = o;
                }
            }
            Op::Scan(sc) => {
                // A recurrence cannot run column-wise: step it row by row,
                // through the very same `tick` that live trading uses.
                let k = sc.k;
                let caps: Vec<&[f64]> = sc.caps.iter().map(|&c| col(c)).collect();
                let mut outs: Vec<Vec<f64>> = (0..k).map(|_| vec![0.0f64; t]).collect();
                for ti in 0..t {
                    for (m, c) in caps.iter().enumerate() {
                        sc.buf[k + m] = c[ti];
                    }
                    sc.tick(&mut overflow, ti);
                    for (o, &y) in outs.iter_mut().zip(&sc.out) {
                        o[ti] = y;
                    }
                }
                for (j, o) in outs.into_iter().enumerate() {
                    rest[j] = o;
                }
            }
            op => {
                let mut v = vec![0.0f64; t];
                match op {
                    Op::Input(_) | Op::Slot(_) | Op::Scan(_) | Op::Broker(_) => unreachable!(),
                    Op::Const(c) => v.fill(*c),
                    Op::Un(u, a) => {
                        let (u, xs) = (*u, col(*a));
                        macro_rules! map1 {
                            ($($var:ident),*) => {
                                match u {
                                    $(UnOp::$var => for (o, &x) in v.iter_mut().zip(xs) { *o = unary(UnOp::$var, x) },)*
                                    UnOp::Pow(k) => for (o, &x) in v.iter_mut().zip(xs) { *o = unary(UnOp::Pow(k), x) },
                                }
                            };
                        }
                        map1!(Neg, Abs, Sign, Log, Exp, Sqrt, Not, IsNan);
                    }
                    Op::Bin(bo, a, b2) => {
                        let (bo, xs, ys) = (*bo, col(*a), col(*b2));
                        macro_rules! map2 {
                            ($($var:ident),*) => {
                                match bo {
                                    $(BinOp::$var => for ((o, &x), &y) in v.iter_mut().zip(xs).zip(ys) { *o = binary(BinOp::$var, x, y) },)*
                                }
                            };
                        }
                        map2!(Add, Sub, Mul, Div, Min2, Max2, Gt, Ge, Lt, Le, Eq, Ne, And, Or);
                    }
                    Op::Where(c, a, b2) => {
                        let (cs, xs, ys) = (col(*c), col(*a), col(*b2));
                        for (((o, &c), &x), &y) in v.iter_mut().zip(cs).zip(xs).zip(ys) {
                            *o = select(c, x, y);
                        }
                    }
                    Op::St(k, a) => {
                        let xs = col(*a);
                        k.run(xs, &mut v);
                    }
                    Op::Fixed(k, a, b) => {
                        let xs = col(*a);
                        let ys = b.map(col);
                        for (row, (o, &x)) in v.iter_mut().zip(xs).enumerate() {
                            *o = k.step(x, ys.map_or(NAN, |c| c[row]), &mut overflow, row);
                        }
                    }
                    Op::Tw(k, a, ts) => {
                        let (xs, ts) = (col(*a), col(*ts));
                        k.run(xs, ts, &mut v);
                    }
                }
                rest[0] = v;
            }
        }
        // free columns whose last consumer was this node
        for a in args_of(&ir.ops[i]) {
            if ir.last_use[a] == i {
                cols[a] = Vec::new();
            }
        }
    }
    for (dst, &o) in out.chunks_mut(t.max(1)).zip(&ir.outputs) {
        match &ir.ops[o] {
            Op::Input(c) => dst.copy_from_slice(inputs[*c]),
            _ => dst.copy_from_slice(&cols[o]),
        }
    }
    overflow
}
