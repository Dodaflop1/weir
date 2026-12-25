//! The column schedule (backtests), run in blocks of ticks: every node runs
//! over one block of `BLOCK` ticks in a tight loop, then the schedule moves
//! to the next block. A block's intermediate columns are small enough to stay
//! in cache, and each column buffer is reused as soon as its last consumer
//! has run. Kernel state carries from one block to the next exactly as it
//! does from one tick to the next. Stateful kernels go through the very same
//! `step` as the row schedule in `stream.rs`, so the two agree bit for bit.

use crate::broker;
use crate::cs::cs_one;
use crate::cs::{planted, Bug};
use crate::ir::{args_of, one_lane, Gated, Ir, Op};
use crate::portfolio::{self, portfolio_row};
use crate::kernels::{binary, gate_open, output, select, unary, BinOp, Overflow, UnOp, NAN};

/// Ticks per block, chosen by measurement (`bench/results.md`): blocks of
/// 256 to 16,384 ticks all run within noise of each other, and much smaller
/// blocks pay for the per-node dispatch on each block. Mirrored in
/// `tests/test_guarantees.py`, which tests lengths around it.
pub(crate) const BLOCK: usize = 1024;

pub(crate) const NONE: usize = usize::MAX;

/// Which block buffer holds each node's column (`NONE` for inputs, whose
/// columns are read in place), and how many buffers there are. A buffer is
/// handed back for reuse once the last consumer of its node has run.
pub(crate) fn plan(ir: &Ir) -> (Vec<usize>, usize) {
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
            _ => {
                for j in 0..op.n_outputs() {
                    slot[i + j] = alloc(&mut free);
                }
            }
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

/// The column schedule's state between two calls (design 0032, D3): the
/// kernels, and the block buffers, which are only scratch. A call starts
/// from the state the previous one left, so a history cut into chunks at any
/// rows runs exactly as in one call: a chunk's end is a block's end.
#[derive(Clone, Debug)]
pub(crate) struct Run {
    ops: Vec<Op>,
    slot: Vec<usize>,
    bufs: Vec<Vec<f64>>,
}

impl Run {
    pub(crate) fn new(ir: &Ir) -> Run {
        let mut ops = ir.ops.clone(); // fresh kernel state for this run
        one_lane(&mut ops); // one instrument: a portfolio of one lane, always present
        let (slot, n_bufs) = plan(ir);
        Run { ops, slot, bufs: vec![Vec::new(); n_bufs] }
    }

    /// The next `t` rows of `ir`, the program this run was made for. The
    /// caller has checked the shapes: one column of length `t` per input, and
    /// `out` holds `outputs * t` values, output j at `out[j * t .. (j + 1) *
    /// t]`. Overflows are reported at this call's rows.
    pub(crate) fn run(&mut self, ir: &Ir, inputs: &[&[f64]], t: usize, out: &mut [f64]) -> Overflow {
        self.run_blocked(ir, inputs, t, out, BLOCK)
    }

    /// `run` with a given block size (the tests vary it; results never depend on it).
    pub(crate) fn run_blocked(&mut self, ir: &Ir, inputs: &[&[f64]], t: usize, out: &mut [f64], block: usize)
                              -> Overflow {
        if planted(Bug::BatchRunStartsAfresh) {
            *self = Run::new(ir);
        }
        let mut overflow = Overflow::default();
        let block = block.clamp(1, t.max(1));
        let Run { ops, slot, bufs } = self;
        for b in bufs.iter_mut().filter(|b| b.len() < block) {
            b.resize(block, 0.0);
        }
        let mut start = 0;
        while start < t {
            let end = (start + block).min(t);
            let len = end - start;
            for i in 0..ops.len() {
                if matches!(ops[i], Op::Input(_) | Op::Slot(_)) {
                    continue; // read in place / filled in by its multi-output node
                }
                // Move this node's output buffers out of `bufs`, so the argument
                // columns can be borrowed from it (they are never the same buffer).
                let mut mine = take_outputs(&ops[i], i, slot, bufs);
                {
                    let col = |j: usize| -> &[f64] {
                        match &ir.ops[j] {
                            Op::Input(c) => &inputs[*c][start..end],
                            _ => &bufs[slot[j]][..len],
                        }
                    };
                    let mut outs: Vec<&mut [f64]> = mine.iter_mut().map(|o| &mut o[..len]).collect();
                    match &ops[i] {
                        // a calendar field (LUC-119) reads its timestamp input in place
                        Op::Cal(c) => c.fill(&inputs[c.src][start..end], &mut outs[0][..]),
                        _ => eval_node(&mut ops[i], &col, &mut outs, len, &mut overflow, start),
                    }
                }
                for (j, o) in mine.into_iter().enumerate() {
                    bufs[slot[i + j]] = o;
                }
            }
            for (j, &o) in ir.outputs.iter().enumerate() {
                let dst = &mut out[j * t + start..j * t + end];
                let src = match &ir.ops[o] {
                    Op::Input(c) => &inputs[*c][start..end],
                    _ => &bufs[slot[o]][..len],
                };
                for (d, &x) in dst.iter_mut().zip(src) {
                    *d = output(x); // every NaN as one NaN (LUC-137)
                }
            }
            start = end;
        }
        overflow
    }
}

/// `Run` over `t` rows in one call, with a given block size (the tests vary it).
#[cfg(test)]
pub(crate) fn run_blocked(ir: &Ir, inputs: &[&[f64]], t: usize, out: &mut [f64], block: usize) -> Overflow {
    Run::new(ir).run_blocked(ir, inputs, t, out, block)
}

/// How many columns node `op` writes: k for a scan, the broker or the portfolio, else 1.
pub(crate) fn n_out(op: &Op) -> usize {
    op.n_outputs()
}

/// Take node `i`'s output buffers out of `bufs` (put them back after).
pub(crate) fn take_outputs(op: &Op, i: usize, slot: &[usize], bufs: &mut [Vec<f64>]) -> Vec<Vec<f64>> {
    (0..n_out(op)).map(|j| std::mem::take(&mut bufs[slot[i + j]])).collect()
}

/// Run one node over `len` rows: `col(j)` is node j's column over the same
/// rows, and `mine` this node's output columns (one per output). `start` is
/// the first row's number, for overflow reports. Stateful kernels go through
/// the very same `step` as the row schedule. Every node but `Input` / `Slot`.
pub(crate) fn eval_node<'a>(op: &mut Op, col: &dyn Fn(usize) -> &'a [f64], mine: &mut [&mut [f64]], len: usize,
                            overflow: &mut Overflow, start: usize) {
    match op {
        Op::Input(_) | Op::Slot(_) => unreachable!(),
        Op::Gated(g) => eval_gated(g, col, mine, len, overflow, start),
        Op::Broker(b) => {
            // stateful across bars: stepped row by row through the same `step` live uses
            let args: Vec<&[f64]> = b.args().iter().map(|&c| col(c)).collect();
            let mut row = [NAN; broker::N_ARGS_MAX];
            for r in 0..len {
                for (x, c) in row.iter_mut().zip(&args) {
                    *x = c[r];
                }
                b.step_with_overflow(&row, overflow, start + r);
                for (o, &y) in mine.iter_mut().zip(b.outputs()) {
                    o[r] = y;
                }
            }
        }
        Op::Scan(sc) => {
            let caps: Vec<&[f64]> = sc.caps.iter().map(|&c| col(c)).collect();
            sc.run(&caps, mine, len, overflow, start);
        }
        Op::Portfolio(p) => {
            // one instrument: a lane of one, always present, row by row through `portfolio_row`
            let args: Vec<&[f64]> = p.args().iter().map(|&c| col(c)).collect();
            let mut row = [0.0f64; portfolio::N_ARGS_MAX];
            let mut out = [NAN; portfolio::N_OUT];
            for r in 0..len {
                for (x, c) in row.iter_mut().zip(&args) {
                    *x = c[r];
                }
                portfolio_row(p, &[true], &row, &mut out, overflow, start + r);
                for (o, &y) in mine.iter_mut().zip(&out) {
                    o[r] = y;
                }
            }
        }
        op => {
            let v = &mut mine[0][..len];
            match op {
                Op::Input(_) | Op::Slot(_) | Op::Scan(_) | Op::Broker(_) | Op::Portfolio(_) | Op::Gated(_)
                | Op::Cal(_) => {
                    unreachable!()
                }
                Op::Const(c) => v.fill(*c),
                Op::Un(u, a) => {
                    let (u, xs) = (*u, col(*a));
                    macro_rules! map1 {
                        ($($var:ident),*) => {
                            match u {
                                $(UnOp::$var => for (o, &x) in v.iter_mut().zip(xs) { *o = unary(UnOp::$var, x) },)*
                                UnOp::Pow(k) => for (o, &x) in v.iter_mut().zip(xs) { *o = unary(UnOp::Pow(k), x) },
                                UnOp::Round(f, up) => for (o, &x) in v.iter_mut().zip(xs) { *o = unary(UnOp::Round(f, up), x) },
                            }
                        };
                    }
                    map1!(Neg, Abs, Sign, Log, Exp, Sqrt, Not, IsNan, Floor, Ceil);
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
                    map2!(Add, Sub, Mul, Div, Min2, Max2, Gt, Ge, Lt, Le, Eq, Ne, And, Or, Mod);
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
                        *o = k.step(x, ys.map_or(NAN, |c| c[r]), overflow, start + r);
                    }
                }
                Op::Tw(k, a, ts) => k.run(col(*a), col(*ts), v),
                Op::Co(k, y, x, ts) => k.run(col(*y), col(*x), ts.map_or(&[][..], col), v),
                Op::When(k, c, x) => {
                    for ((o, &c), &x) in v.iter_mut().zip(col(*c)).zip(col(*x)) {
                        *o = k.step(c, x);
                    }
                }
                Op::Per(k, x, p) => {
                    for ((o, &x), &p) in v.iter_mut().zip(col(*x)).zip(col(*p)) {
                        *o = k.step(x, p);
                    }
                }
                Op::Tf(k, x, ts) => {
                    for ((o, &x), &t) in v.iter_mut().zip(col(*x)).zip(col(*ts)) {
                        *o = k.step(x, t);
                    }
                }
                Op::Cs(c) => {
                    // one instrument: a cross-section of one lane, always present
                    let xs = col(c.x);
                    let (by, among) = (c.by.map(col), c.among.map(col));
                    for (r, (o, &x)) in v.iter_mut().zip(xs).enumerate() {
                        *o = cs_one(c, x, by.map(|b| b[r]), among.map(|a| a[r]));
                    }
                }
            }
        }
    }
}

/// A gated node over `len` rows (design 0018, D7): the rows where its gate is
/// true are gathered into contiguous columns and run through the node's own
/// `eval_node`, the same kernel as every other schedule, and its outputs are
/// scattered back, held (NaN before its first step) on the rows in between.
/// The held outputs carry from one block to the next. The panel schedule runs
/// this per lane, on the lane's own rows.
fn eval_gated<'a>(g: &mut Gated, col: &dyn Fn(usize) -> &'a [f64], mine: &mut [&mut [f64]], len: usize,
                  overflow: &mut Overflow, start: usize) {
    let gate = col(g.gate);
    let step_all = planted(Bug::GateStepsOnFalse);
    let rows: Vec<usize> = (0..len).filter(|&r| step_all || gate_open(gate[r])).collect();
    let k = g.held.len();
    let mut outs: Vec<Vec<f64>> = vec![vec![NAN; rows.len()]; k];
    if !rows.is_empty() {
        let args = args_of(&g.op);
        let gathered: Vec<Vec<f64>> = args.iter().map(|&a| {
            let c = col(a);
            rows.iter().map(|&r| c[r]).collect()
        }).collect();
        let gcol = |j: usize| -> &[f64] {
            match args.iter().position(|&a| a == j) {
                Some(m) => &gathered[m],
                None => &[], // every argument is gathered
            }
        };
        let mut refs: Vec<&mut [f64]> = outs.iter_mut().map(|o| &mut o[..]).collect();
        let mut local = Overflow::default();
        eval_node(&mut g.op, &gcol, &mut refs, rows.len(), &mut local, 0);
        if local.count > 0 {
            let row = start + rows[local.first_row];
            overflow.first_row = if overflow.count == 0 { row } else { overflow.first_row.min(row) };
            overflow.count += local.count;
        }
    }
    let mut next = 0;
    for r in 0..len {
        if next < rows.len() && rows[next] == r {
            for (h, o) in g.held.iter_mut().zip(&outs) {
                *h = o[next];
            }
            next += 1;
        }
        for (m, &h) in mine.iter_mut().zip(&g.held) {
            m[r] = h;
        }
    }
}
