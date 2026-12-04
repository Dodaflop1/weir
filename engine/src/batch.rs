//! The column schedule (backtests), run in blocks of ticks: every node runs
//! over one block of `BLOCK` ticks in a tight loop, then the schedule moves
//! to the next block. A block's intermediate columns are small enough to stay
//! in cache, and each column buffer is reused as soon as its last consumer
//! has run. Kernel state carries from one block to the next exactly as it
//! does from one tick to the next. Stateful kernels go through the very same
//! `step` as the row schedule in `stream.rs`, so the two agree bit for bit.

use crate::broker;
use crate::ir::{args_of, Ir, Op};
use crate::kernels::{binary, select, unary, BinOp, Overflow, UnOp, NAN};

/// Ticks per block, chosen by measurement (`bench/results.md`): blocks of
/// 256 to 16,384 ticks all run within noise of each other, and much smaller
/// blocks pay for the per-node dispatch on each block. Mirrored in
/// `tests/test_guarantees.py`, which tests lengths around it.
pub(crate) const BLOCK: usize = 1024;

const NONE: usize = usize::MAX;

/// Which block buffer holds each node's column (`NONE` for inputs, whose
/// columns are read in place), and how many buffers there are. A buffer is
/// handed back for reuse once the last consumer of its node has run.
fn plan(ir: &Ir) -> (Vec<usize>, usize) {
    let n = ir.ops.len();
    let mut slot = vec![NONE; n];
    let mut free: Vec<usize> = Vec::new();
    let mut count = 0usize;
    let mut alloc = |free: &mut Vec<usize>| {
        free.pop().unwrap_or_else(|| {
            count += 1;
            count - 1
        })
    };
    for (i, op) in ir.ops.iter().enumerate() {
        match op {
            Op::Input(_) | Op::Slot(_) => continue, // a slot's buffer comes with its multi-output node
            Op::Scan(s) => {
                for j in 0..s.k {
                    slot[i + j] = alloc(&mut free);
                }
            }
            Op::Broker(_) => {
                for j in 0..broker::N_OUT {
                    slot[i + j] = alloc(&mut free);
                }
            }
            _ => slot[i] = alloc(&mut free),
        }
        let mut args = args_of(op);
        args.sort_unstable();
        args.dedup(); // `add x x` reads x twice but frees it once
        for a in args {
            if ir.last_use[a] == i && slot[a] != NONE {
                free.push(slot[a]);
            }
        }
    }
    (slot, count)
}

/// Run `ir` over `t` rows. The caller has checked the shapes: one column of
/// length `t` per input, and `out` holds `outputs * t` values, output j at
/// `out[j * t .. (j + 1) * t]`.
pub(crate) fn run(ir: &Ir, inputs: &[&[f64]], t: usize, out: &mut [f64]) -> Overflow {
    run_blocked(ir, inputs, t, out, BLOCK)
}

/// `run` with a given block size (the tests vary it; results never depend on it).
pub(crate) fn run_blocked(ir: &Ir, inputs: &[&[f64]], t: usize, out: &mut [f64], block: usize) -> Overflow {
    let mut ops = ir.ops.clone(); // fresh kernel state for this run
    let mut overflow = Overflow::default();
    let block = block.clamp(1, t.max(1));
    let (slot, n_bufs) = plan(ir);
    let mut bufs: Vec<Vec<f64>> = vec![vec![0.0f64; block]; n_bufs];
    let mut start = 0;
    while start < t {
        let end = (start + block).min(t);
        let len = end - start;
        for i in 0..ops.len() {
            if matches!(ops[i], Op::Input(_) | Op::Slot(_)) {
                continue; // read in place / filled in by its multi-output node
            }
            let n_out = match &ops[i] {
                Op::Scan(s) => s.k,
                Op::Broker(_) => broker::N_OUT,
                _ => 1,
            };
            // Move this node's output buffers out of `bufs`, so the argument
            // columns can be borrowed from it (they are never the same buffer).
            let mut outs: [Vec<f64>; broker::N_OUT] = Default::default();
            let mut many: Vec<Vec<f64>> = Vec::new();
            let mine: &mut [Vec<f64>] = if n_out <= broker::N_OUT { &mut outs[..n_out] } else {
                many.resize_with(n_out, Vec::new);
                &mut many
            };
            for (j, o) in mine.iter_mut().enumerate() {
                *o = std::mem::take(&mut bufs[slot[i + j]]);
            }
            let col = |j: usize| -> &[f64] {
                match &ir.ops[j] {
                    Op::Input(c) => &inputs[*c][start..end],
                    _ => &bufs[slot[j]][..len],
                }
            };
            match &mut ops[i] {
                Op::Input(_) | Op::Slot(_) => unreachable!(),
                Op::Broker(b) => {
                    // stateful across bars: stepped row by row through the same `step` live uses
                    let args: Vec<&[f64]> = b.args.iter().map(|&c| col(c)).collect();
                    let mut row = [0.0f64; broker::N_ARGS];
                    for r in 0..len {
                        for (x, c) in row.iter_mut().zip(&args) {
                            *x = c[r];
                        }
                        b.step_with_overflow(&row, &mut overflow, start + r);
                        for (o, &y) in mine.iter_mut().zip(&b.out) {
                            o[r] = y;
                        }
                    }
                }
                Op::Scan(sc) => {
                    let caps: Vec<&[f64]> = sc.caps.iter().map(|&c| col(c)).collect();
                    sc.run(&caps, mine, len, &mut overflow, start);
                }
                op => {
                    let v = &mut mine[0][..len];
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
                        Op::St(k, a) => k.run(col(*a), v),
                        Op::Fixed(k, a, b) => {
                            let xs = col(*a);
                            let ys = b.map(col);
                            for (r, (o, &x)) in v.iter_mut().zip(xs).enumerate() {
                                *o = k.step(x, ys.map_or(NAN, |c| c[r]), &mut overflow, start + r);
                            }
                        }
                        Op::Tw(k, a, ts) => k.run(col(*a), col(*ts), v),
                    }
                }
            }
            for (j, o) in mine.iter_mut().enumerate() {
                bufs[slot[i + j]] = std::mem::take(o);
            }
        }
        for (j, &o) in ir.outputs.iter().enumerate() {
            let dst = &mut out[j * t + start..j * t + end];
            match &ir.ops[o] {
                Op::Input(c) => dst.copy_from_slice(&inputs[*c][start..end]),
                _ => dst.copy_from_slice(&bufs[slot[o]][..len]),
            }
        }
        start = end;
    }
    overflow
}
