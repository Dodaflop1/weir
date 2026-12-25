//! The row schedule (live trading): one call per tick, O(1) work in the
//! length of the history.
//!
//! **The tick path.** Once a stream exists, nothing here allocates or panics
//! for any input values (NaN, ±inf, any bits), on any program that parsed.
//! Inputs are checked once per call in `lib.rs`, before `run_row`, and a
//! rejected tick changes nothing. The one documented exception to "no
//! allocation" is a time window growing past the most points it has held.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable)]

use crate::broker::{self, Broker};
use crate::cs::{cs_one, planted, Bug};
use crate::ir::{one_lane, Gated, Ir, Op, Scan};
use crate::portfolio::{self, portfolio_row};
use crate::kernels::{binary, gate_open, output, select, unary, Overflow, NAN};

/// One tick of the row schedule over `ops`, shared by `Stream` and scan bodies.
#[inline]
pub(crate) fn run_row(ops: &mut [Op], vals: &mut [f64], inputs: &[f64], overflow: &mut Overflow, row: usize) {
    run_range(ops, vals, inputs, overflow, row, 0, ops.len());
}

/// One tick of nodes `lo..hi` (the panel row schedule runs a lane's nodes
/// between two `cs` nodes this way). A `cs` node here sees a single lane,
/// always present: a panel program run on one instrument.
#[inline]
pub(crate) fn run_range(ops: &mut [Op], vals: &mut [f64], inputs: &[f64], overflow: &mut Overflow, row: usize,
                        lo: usize, hi: usize) {
    for i in lo..hi {
        run_node(ops, i, vals, inputs, overflow, row);
    }
}

/// One tick of node `i`. A `trade` node (design 0036, phase 4) steps the first half of its broker, a later node of the
/// same program; every other node steps on its own.
#[inline(always)]
pub(crate) fn run_node(ops: &mut [Op], i: usize, vals: &mut [f64], inputs: &[f64], overflow: &mut Overflow, row: usize) {
    if let Op::Trade(t) = &ops[i] {
        let mut args = [NAN; broker::N_TRADE_ARGS_MAX];
        for (r, &c) in args.iter_mut().zip(&t.args) {
            *r = vals[c];
        }
        if let Op::Broker(b) = &mut ops[t.broker] {
            vals[i..i + broker::N_TRADE].copy_from_slice(&b.fill(&args, overflow, row));
        }
        return;
    }
    let y = step_op(&mut ops[i], i, vals, inputs, overflow, row);
    vals[i] = y;
}

/// One tick of node `i`: its first output (a multi-output node also writes
/// its other outputs to `vals[i + 1..]`).
#[inline(always)]
fn step_op(op: &mut Op, i: usize, vals: &mut [f64], inputs: &[f64], overflow: &mut Overflow, row: usize) -> f64 {
    match op {
        Op::Input(c) => inputs[*c],
        Op::Cal(c) => c.value(inputs[c.src]),
        Op::Const(c) => *c,
        Op::Un(u, a) => unary(*u, vals[*a]),
        Op::Bin(b, x, y) => binary(*b, vals[*x], vals[*y]),
        Op::Where(c, x, y) => select(vals[*c], vals[*x], vals[*y]),
        Op::St(k, a) => k.step(vals[*a]),
        Op::Fixed(k, a, b) => k.step(vals[*a], b.map_or(NAN, |i| vals[i]), overflow, row),
        Op::Tw(k, a, t) => k.step(vals[*a], vals[*t]),
        Op::Tf(k, x, t) => k.step(vals[*x], vals[*t]),
        Op::When(k, c, x) => k.step(vals[*c], vals[*x]),
        Op::Per(k, x, p) => k.step(vals[*x], vals[*p]),
        Op::Co(k, y, x, t) => k.step(vals[*y], vals[*x], t.map_or(NAN, |t| vals[t])),
        Op::Gated(g) => {
            // a node on a higher timeframe (design 0018, D7): it steps where its gate is true and holds otherwise
            let g: &mut Gated = g;
            let k = g.held.len();
            if gate_open(vals[g.gate]) || planted(Bug::GateStepsOnFalse) {
                let y = step_op(&mut g.op, i, vals, inputs, overflow, row);
                g.held[0] = y;
                g.held[1..].copy_from_slice(&vals[i + 1..i + k]);
            } else {
                vals[i + 1..i + k].copy_from_slice(&g.held[1..]);
            }
            g.held[0]
        }
        Op::Scan(sc) => {
            let sc: &mut Scan = sc;
            for (m, &c) in sc.caps.iter().enumerate() {
                sc.buf[sc.k + m] = vals[c];
            }
            sc.tick(overflow, row);
            vals[i + 1..i + sc.k].copy_from_slice(&sc.out[1..]);
            sc.out[0]
        }
        Op::Broker(b) => {
            let b: &mut Broker = b;
            let mut args = [NAN; broker::N_ARGS_MAX];
            for (r, &c) in args.iter_mut().zip(b.args()) {
                *r = vals[c];
            }
            b.step_with_overflow(&args, overflow, row);
            let out = b.outputs();
            vals[i + 1..i + out.len()].copy_from_slice(&out[1..]);
            out[0]
        }
        Op::Portfolio(p) => {
            // one instrument: a lane of one, always present (`one_lane` gave it its lane)
            let mut args = [0.0f64; portfolio::N_ARGS_MAX];
            for (r, &c) in args.iter_mut().zip(p.args()) {
                *r = vals[c];
            }
            let mut out = [NAN; portfolio::N_OUT];
            portfolio_row(p, &[true], &args, &mut out, overflow, row);
            vals[i + 1..i + portfolio::N_OUT].copy_from_slice(&out[1..]);
            out[0]
        }
        Op::Slot(_) | Op::Trade(_) => vals[i], // a `trade` node steps in `run_node`
        Op::Cs(c) => {
            let (x, by, among) = (vals[c.x], c.by.map(|b| vals[b]), c.among.map(|a| vals[a]));
            cs_one(c, x, by, among)
        }
    }
}

/// The mutable state of one live stream.
#[derive(Clone, Debug)]
pub(crate) struct Rows {
    pub ops: Vec<Op>,
    pub vals: Vec<f64>,
    pub overflow: Overflow,
}

impl Rows {
    pub fn new(ir: &Ir) -> Self {
        let mut ops = ir.ops.clone();
        one_lane(&mut ops);
        Rows { ops, vals: vec![NAN; ir.ops.len()], overflow: Overflow::default() }
    }

    /// One tick. `inputs` holds one value per program input (checked by the caller).
    #[inline]
    pub fn tick(&mut self, inputs: &[f64]) {
        run_row(&mut self.ops, &mut self.vals, inputs, &mut self.overflow, 0);
    }

    /// Room for `n` points in every time window (scan bodies included).
    pub fn reserve_time_windows(&mut self, n: usize) {
        crate::ir::reserve_time_windows(&mut self.ops, n);
    }

    /// Node `node`'s value as an output: every NaN as one NaN (`kernels::output`, LUC-137).
    #[inline]
    pub fn output(&self, node: usize) -> f64 {
        output(self.vals[node])
    }
}
