//! Panels (design 0004, §4): many instruments in one program, one *lane* per
//! instrument. Every lane has its own kernel state and steps only on the rows
//! where it is present (D2); a `cs` node reads every present lane at a row.
//!
//! Two schedules, which agree bit for bit:
//!
//! - **Batch** (`run`): node by node, as the single-instrument column
//!   schedule. A per-lane node runs lane by lane over that lane's present
//!   rows, gathered into one contiguous slice per lane, through the same
//!   `batch::eval_node` as a single instrument; a `cs` node runs row by row
//!   over the grid, gathering the present lanes, calling `cs_row` and
//!   scattering one value back to each.
//! - **Row** (`Rows`, behind `PanelStream`): one call per grid row. A lane's
//!   nodes between two `cs` nodes run through `stream::run_range`, the same
//!   code a single-instrument tick runs; at a `cs` node every present lane's
//!   value goes through the same `cs_row`.
//!
//! Both call the same kernel `step`s on the same values in the same order,
//! which is the argument for backtest == live; the tests check the bits.
//!
//! On the tick path (design 0006, §4.2): no `unwrap`, `expect`, `panic!` or
//! `unreachable!` (denied below); indexing is in range by construction (the
//! parser's checks, noted where it matters).
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable)]

use crate::batch::{eval_node, plan, take_outputs};
use crate::cs::{account_sum, cs_row, planted, Bug, Cs, CsOp};
use crate::ir::{reserve_time_windows, Ir, Op};
use crate::kernels::{Overflow, NAN};
use crate::stream::run_range;

/// Fixed-point overflows of a panel run: how many, and the earliest
/// `(row, lane)` with one (lowest lane on a tie).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PanelOverflow {
    pub count: u64,
    pub first: Option<(usize, usize)>,
}

impl PanelOverflow {
    fn add(&mut self, count: u64, row: usize, lane: usize) {
        self.count += count;
        self.first = Some(self.first.map_or((row, lane), |f| f.min((row, lane))));
    }
}

/// Scratch space for one `cs` row over N lanes.
#[derive(Clone, Debug, Default)]
struct Scratch {
    x: Vec<f64>,
    by: Vec<f64>,
    among: Vec<f64>,
    present: Vec<bool>,
    out: Vec<f64>,
    members: Vec<usize>,
}

impl Scratch {
    fn resize(&mut self, n: usize) {
        self.x.resize(n, NAN);
        self.by.resize(n, NAN);
        self.among.resize(n, NAN);
        self.present.resize(n, false);
        self.out.resize(n, NAN);
        self.members.resize(n, 0);
    }

    /// `cs_account` over `held` (one value per lane): the total, written to every present lane.
    fn account(&mut self, held: &[f64], n_sleeves: usize, sleeve: f64) {
        let total = account_sum(held, n_sleeves, sleeve, &mut self.members);
        for (o, &here) in self.out.iter_mut().zip(&self.present) {
            *o = if here { total } else { NAN };
        }
    }

    /// `cs_row` over the values gathered so far (absent lanes keep stale values).
    fn row(&mut self, c: &Cs) {
        let by = c.by.map(|_| &self.by[..]);
        let among = c.among.map(|_| &self.among[..]);
        cs_row(c.op, &self.x, by, among, &self.present, &mut self.out, &mut self.members);
    }
}

/// The batch schedule over a panel. `inputs[c][l * rows + r]` is input c of
/// lane l at grid row r, `presence[l * rows + r]` whether lane l has that row,
/// and `out[(j * lanes + l) * rows + r]` gets output j (NaN where absent).
/// The caller has checked the shapes and the timestamps.
pub(crate) fn run(ir: &Ir, inputs: &[&[f64]], presence: &[bool], lanes: usize, rows: usize, out: &mut [f64])
                  -> PanelOverflow {
    let (n, t) = (lanes, rows);
    let step_all = planted(Bug::AbsentStepsNan);
    // the rows each lane steps on, lane after lane; lane l's are steps[off[l]..off[l + 1]]
    let mut steps: Vec<usize> = Vec::with_capacity(presence.iter().filter(|&&p| p).count());
    let mut off = vec![0usize; n + 1];
    for l in 0..n {
        steps.extend((0..t).filter(|&r| step_all || presence[l * t + r]));
        off[l + 1] = steps.len();
    }
    // input columns gathered the same way (NaN where a lane steps while absent)
    let compact: Vec<Vec<f64>> = inputs
        .iter()
        .map(|c| {
            let mut v = Vec::with_capacity(steps.len());
            for l in 0..n {
                v.extend(steps[off[l]..off[l + 1]].iter().map(|&r| {
                    let cell = l * t + r;
                    if presence[cell] { c[cell] } else { NAN }
                }));
            }
            v
        })
        .collect();
    let (slot, n_bufs) = plan(ir);
    let mut bufs: Vec<Vec<f64>> = (0..n_bufs).map(|_| vec![0.0f64; steps.len()]).collect();
    let mut lane_ops: Vec<Vec<Op>> = (0..n).map(|_| ir.ops.clone()).collect(); // fresh state per lane
    let mut overflow = PanelOverflow::default();
    let mut scratch = Scratch::default();
    scratch.resize(n);
    let mut block = CsBlock::new(n);
    for i in 0..ir.ops.len() {
        match &ir.ops[i] {
            Op::Input(_) | Op::Slot(_) => continue,
            Op::Cs(c) => {
                let mut mine = std::mem::take(&mut bufs[slot[i]]);
                {
                    let col = |j: usize| -> &[f64] {
                        match &ir.ops[j] {
                            Op::Input(k) => &compact[*k],
                            _ => &bufs[slot[j]],
                        }
                    };
                    let args = (col(c.x), c.by.map(col), c.among.map(col));
                    block.run(c, args, &mut mine, &steps, &off, presence, t, &mut scratch);
                }
                bufs[slot[i]] = mine;
            }
            op => {
                let mut mine = take_outputs(op, i, &slot, &mut bufs);
                for l in 0..n {
                    let (a, b) = (off[l], off[l + 1]);
                    if a == b {
                        continue;
                    }
                    let col = |j: usize| -> &[f64] {
                        match &ir.ops[j] {
                            Op::Input(k) => &compact[*k][a..b],
                            _ => &bufs[slot[j]][a..b],
                        }
                    };
                    let mut outs: Vec<&mut [f64]> = mine.iter_mut().map(|o| &mut o[a..b]).collect();
                    let mut local = Overflow::default();
                    eval_node(&mut lane_ops[l][i], &col, &mut outs, b - a, &mut local, 0);
                    if local.count > 0 {
                        overflow.add(local.count, steps[a + local.first_row], l);
                    }
                }
                for (j, o) in mine.into_iter().enumerate() {
                    bufs[slot[i + j]] = o;
                }
            }
        }
    }
    for (j, &o) in ir.outputs.iter().enumerate() {
        let src: &[f64] = match &ir.ops[o] {
            Op::Input(k) => &compact[*k],
            _ => &bufs[slot[o]],
        };
        for l in 0..n {
            let dst = &mut out[(j * n + l) * t..(j * n + l + 1) * t];
            dst.fill(NAN);
            for (&r, &v) in steps[off[l]..off[l + 1]].iter().zip(&src[off[l]..off[l + 1]]) {
                if presence[l * t + r] {
                    dst[r] = v;
                }
            }
        }
    }
    overflow
}

/// The batch schedule's `cs` node: rows go through `cs_row` one by one, but
/// the lanes' values are transposed into row order a block of rows at a
/// time, reading each lane's slice in order, so the gather and the scatter
/// stay in cache however many lanes there are.
struct CsBlock {
    n: usize,
    x: Vec<f64>,
    by: Vec<f64>,
    among: Vec<f64>,
    out: Vec<f64>,
    /// The cell's position in the gathered columns, or `ABSENT`.
    pos: Vec<usize>,
}

const BLOCK_ROWS: usize = 64;
const ABSENT: usize = usize::MAX;

impl CsBlock {
    fn new(n: usize) -> Self {
        let cells = n * BLOCK_ROWS;
        CsBlock { n, x: vec![NAN; cells], by: vec![NAN; cells], among: vec![NAN; cells], out: vec![NAN; cells],
                  pos: vec![ABSENT; cells] }
    }

    /// Node `c` over every grid row: `args` are its gathered argument columns
    /// (lane after lane, lane l's at `off[l]..off[l + 1]`, at rows `steps`),
    /// `mine` its output column in the same layout.
    #[allow(clippy::too_many_arguments)]
    fn run(&mut self, c: &Cs, args: (&[f64], Option<&[f64]>, Option<&[f64]>), mine: &mut [f64], steps: &[usize],
           off: &[usize], presence: &[bool], t: usize, scratch: &mut Scratch) {
        let (x, by, among) = args;
        let n = self.n;
        // `cs_account`: each lane's latest non-NaN value, from fresh (NaN) at the first row
        let account = match c.op {
            CsOp::Account { n, sleeve } => Some((n, f64::from_bits(sleeve))),
            _ => None,
        };
        let mut held = vec![NAN; if account.is_some() { n } else { 0 }];
        let mut cursor: Vec<usize> = off[..n].to_vec();
        let mut r0 = 0;
        while r0 < t {
            let r1 = (r0 + BLOCK_ROWS).min(t);
            self.pos.fill(ABSENT);
            // gather: lane by lane, reading each lane's next rows in order
            for l in 0..n {
                let base = l * BLOCK_ROWS;
                let mut k = cursor[l];
                while k < off[l + 1] && steps[k] < r1 {
                    let r = steps[k];
                    if presence[l * t + r] {
                        let b = base + r - r0;
                        self.x[b] = x[k];
                        if let Some(v) = by {
                            self.by[b] = v[k];
                        }
                        if let Some(v) = among {
                            self.among[b] = v[k];
                        }
                        self.pos[b] = k;
                    }
                    k += 1;
                }
                cursor[l] = k;
            }
            // each row of the block through `cs_row`; an absent lane keeps its last value (it isn't read)
            for rr in 0..r1 - r0 {
                let mut any = false;
                for l in 0..n {
                    let b = l * BLOCK_ROWS + rr;
                    let here = self.pos[b] != ABSENT;
                    scratch.present[l] = here;
                    if here {
                        any = true;
                        scratch.x[l] = self.x[b];
                        scratch.by[l] = self.by[b];
                        scratch.among[l] = self.among[b];
                    }
                }
                if !any {
                    continue;
                }
                if let Some((n_sleeves, sleeve)) = account {
                    for ((h, &here), &x) in held.iter_mut().zip(&scratch.present).zip(&scratch.x).take(n) {
                        if here && !x.is_nan() {
                            *h = x;
                        }
                    }
                    scratch.account(&held, n_sleeves, sleeve);
                } else {
                    scratch.row(c);
                }
                for l in 0..n {
                    self.out[l * BLOCK_ROWS + rr] = scratch.out[l];
                }
            }
            // scatter: lane by lane, in order
            for l in 0..n {
                let base = l * BLOCK_ROWS;
                for b in base..base + (r1 - r0) {
                    if self.pos[b] != ABSENT {
                        mine[self.pos[b]] = self.out[b];
                    }
                }
            }
            r0 = r1;
        }
    }
}

/// One lane of a live panel: its own kernel state and node values.
#[derive(Clone, Debug)]
struct Lane {
    ops: Vec<Op>,
    vals: Vec<f64>,
}

/// The mutable state of a live panel (the row schedule): one call per grid row.
#[derive(Clone, Debug)]
pub(crate) struct Rows {
    /// Fresh kernel state, copied for each new lane.
    fresh: Vec<Op>,
    lanes: Vec<Lane>,
    /// The `cs` nodes and their index, in order: a lane's other nodes run in the gaps between them.
    cs_nodes: Vec<(usize, Cs)>,
    scratch: Scratch,
    /// A row of NaN inputs (only for the planted bug that steps absent lanes).
    nan_row: Vec<f64>,
    /// The points reserved in each lane's time windows, lanes added later included.
    reserved: usize,
    pub overflow: Overflow,
}

impl Rows {
    pub fn new(ir: &Ir) -> Self {
        Rows {
            fresh: ir.ops.clone(),
            lanes: Vec::new(),
            cs_nodes: ir.ops.iter().enumerate().filter_map(|(i, op)| match op {
                Op::Cs(c) => Some((i, *c)),
                _ => None,
            }).collect(),
            scratch: Scratch::default(),
            nan_row: vec![NAN; ir.n_inputs],
            reserved: 0,
            overflow: Overflow::default(),
        }
    }

    pub fn lanes(&self) -> usize {
        self.lanes.len()
    }

    /// Append a lane with fresh state: exactly the state a backtest gives an
    /// instrument before its first row. Allocates.
    pub fn add_lane(&mut self) {
        let mut lane = match self.lanes.first() {
            Some(first) if planted(Bug::StaleNewLane) => first.clone(),
            _ => Lane { ops: self.fresh.clone(), vals: vec![NAN; self.fresh.len()] },
        };
        if self.reserved > 0 {
            reserve_time_windows(&mut lane.ops, self.reserved);
        }
        self.lanes.push(lane);
        self.scratch.resize(self.lanes.len());
    }

    /// Room for `n` points in every time window of every lane, including
    /// lanes added later.
    pub fn reserve_time_windows(&mut self, n: usize) {
        self.reserved = self.reserved.max(n);
        for lane in &mut self.lanes {
            reserve_time_windows(&mut lane.ops, n);
        }
    }

    /// Reserve room for `n` lanes in total, so adding them later doesn't grow the scratch space.
    pub fn reserve(&mut self, n: usize) {
        let more = n.saturating_sub(self.lanes.len());
        self.lanes.reserve(more);
        for v in [&mut self.scratch.x, &mut self.scratch.by, &mut self.scratch.among, &mut self.scratch.out] {
            v.reserve(more);
        }
        self.scratch.present.reserve(more);
        self.scratch.members.reserve(more);
    }

    /// One grid row: `values[l * n_in + c]` is input c of lane l, `presence[l]`
    /// whether lane l has this row (one entry per lane; checked by the caller).
    pub fn tick(&mut self, values: &[f64], presence: &[bool]) {
        let n_in = self.nan_row.len();
        let step_all = planted(Bug::AbsentStepsNan);
        let n_ops = self.fresh.len();
        let mut lo = 0;
        for seg in 0..=self.cs_nodes.len() {
            let (hi, c) = match self.cs_nodes.get(seg) {
                Some(&(i, c)) => (i, Some(c)),
                None => (n_ops, None),
            };
            for (l, lane) in self.lanes.iter_mut().enumerate() {
                let inputs = if presence[l] {
                    &values[l * n_in..(l + 1) * n_in]
                } else if step_all {
                    &self.nan_row[..]
                } else {
                    if planted(Bug::AbsentBrokerStepped) {
                        // the broker steps again on the lane's last bar, still in its node values
                        for i in lo..hi {
                            if matches!(lane.ops[i], Op::Broker(_)) {
                                run_range(&mut lane.ops, &mut lane.vals, &self.nan_row, &mut self.overflow, 0, i, i + 1);
                            }
                        }
                    }
                    continue;
                };
                run_range(&mut lane.ops, &mut lane.vals, inputs, &mut self.overflow, 0, lo, hi);
            }
            let Some(c) = c else { break };
            if let CsOp::Account { n, sleeve } = c.op {
                // each lane's held value lives in its own copy of the node
                for (l, lane) in self.lanes.iter_mut().enumerate() {
                    let x = lane.vals[c.x];
                    if let Op::Cs(mine) = &mut lane.ops[hi] {
                        if presence[l] && !x.is_nan() {
                            mine.held = x;
                        }
                        self.scratch.x[l] = mine.held;
                    }
                    self.scratch.present[l] = presence[l];
                }
                let lanes = self.lanes.len();
                let held = std::mem::take(&mut self.scratch.x);
                self.scratch.account(&held[..lanes], n, f64::from_bits(sleeve));
                self.scratch.x = held;
                for (l, lane) in self.lanes.iter_mut().enumerate() {
                    if presence[l] {
                        lane.vals[hi] = self.scratch.out[l];
                    }
                }
                lo = hi + 1;
                continue;
            }
            for (l, lane) in self.lanes.iter().enumerate() {
                if presence[l] {
                    self.scratch.x[l] = lane.vals[c.x];
                    if let Some(b) = c.by {
                        self.scratch.by[l] = lane.vals[b];
                    }
                    if let Some(a) = c.among {
                        self.scratch.among[l] = lane.vals[a];
                    }
                }
                self.scratch.present[l] = presence[l];
            }
            self.scratch.row(&c);
            for (l, lane) in self.lanes.iter_mut().enumerate() {
                if presence[l] {
                    lane.vals[hi] = self.scratch.out[l];
                }
            }
            lo = hi + 1;
        }
    }

    /// Lane `lane`'s nodes, whose kernels hold its state (for snapshots).
    pub fn lane_ops(&self, lane: usize) -> &[Op] {
        &self.lanes[lane].ops
    }

    pub fn lane_ops_mut(&mut self, lane: usize) -> &mut [Op] {
        &mut self.lanes[lane].ops
    }

    /// Node `node` of lane `lane` after the last row (NaN where the lane was absent is the caller's job).
    #[inline]
    pub fn value(&self, lane: usize, node: usize) -> f64 {
        self.lanes[lane].vals[node]
    }
}
