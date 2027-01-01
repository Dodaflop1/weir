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
//!   scattering one value back to each. The schedule runs in blocks of grid
//!   rows (design 0032, D4): each lane's kernel state, a `cs_account`'s held
//!   values and the portfolio carry from one block to the next, and from one
//!   call of a `Run` to the next, exactly as from one row to the next.
//! - **Row** (`Rows`, behind `PanelStream`): one call per grid row. A lane's
//!   nodes between two `cs` nodes run through `stream::run_range`, the same
//!   code a single-instrument tick runs; at a `cs` node every present lane's
//!   value goes through the same `cs_row`.
//!
//! The portfolio (design 0015) is a cross-lane node too: both schedules
//! run its one row function, `portfolio_row`, once per grid row, with the
//! present lanes' args (row by row over the grid in the batch schedule,
//! between the lane ranges in the row schedule), and its state is the
//! panel's, not a lane's.
//!
//! Both call the same kernel `step`s on the same values in the same order,
//! which is the argument for backtest == live; the tests check the bits.
//!
//! On the tick path (design 0006, §4.2): no `unwrap`, `expect`, `panic!` or
//! `unreachable!` (denied below); indexing is in range by construction (the
//! parser's checks, noted where it matters).
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable)]

use crate::batch::{eval_node, plan, run_region, schedule, take_outputs};
use crate::cs::{account_sum, cs_reg_row, cs_row, planted, reg_work, Bug, Cs, CsOp, Exposures};
use crate::ir::{reserve_time_windows, Ir, Op};
use crate::kernels::{output, Overflow, NAN};
use crate::portfolio::{self, portfolio_row, Portfolio};
use crate::snapshot::{Reader, SnapshotError, Writer};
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

/// A fill the portfolio made in a lane with no cell on that grid row (`absent="last_close"`): no output holds it,
/// though the lane's units and the account's cash do (LUC-172). `price` is a price, on a tick grid too.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct AbsentFill {
    pub row: usize,
    pub lane: usize,
    pub qty: f64,
    pub price: f64,
    pub cost: f64,
    /// The `fill_reason` code.
    pub reason: f64,
}

/// Scratch space for one `cs` row over N lanes.
#[derive(Clone, Debug)]
struct Scratch {
    /// The most `Cs::more` args of any node: a regression's `absorb` and exposures (design 0024).
    cols: usize,
    x: Vec<f64>,
    by: Vec<f64>,
    among: Vec<f64>,
    present: Vec<bool>,
    out: Vec<f64>,
    members: Vec<usize>,
    /// Sort keys, one per lane.
    keys: Vec<f64>,
    /// `Cs::more`'s values: arg `e`'s at `e * n..(e + 1) * n`.
    more: Vec<f64>,
    /// `cs_reg_row`'s work space.
    work: Vec<f64>,
}

impl Scratch {
    /// Empty, for the nodes of `ops`.
    fn new(ops: &[Op]) -> Self {
        let cols = ops.iter().map(|op| if let Op::Cs(c) = op { c.more.len() } else { 0 }).max().unwrap_or(0);
        Scratch { cols, x: vec![], by: vec![], among: vec![], present: vec![], out: vec![], members: vec![],
                  keys: vec![], more: vec![], work: vec![] }
    }

    /// The work space of `n` lanes: nothing unless a node is a regression, whose `cols` are one more than its
    /// exposures.
    fn work_len(&self, n: usize) -> usize {
        if self.cols == 0 { 0 } else { reg_work(n, self.cols - 1) }
    }

    /// Room for `more` lanes beyond the present ones.
    fn reserve(&mut self, more: usize) {
        for v in [&mut self.x, &mut self.by, &mut self.among, &mut self.out, &mut self.keys] {
            v.reserve(more);
        }
        self.present.reserve(more);
        self.members.reserve(more);
        self.more.reserve(more * self.cols);
        let work = self.work_len(more);
        self.work.reserve(work);
    }

    fn resize(&mut self, n: usize) {
        self.x.resize(n, NAN);
        self.by.resize(n, NAN);
        self.among.resize(n, NAN);
        self.present.resize(n, false);
        self.out.resize(n, NAN);
        self.members.resize(n, 0);
        self.keys.resize(n, NAN);
        self.more.resize(n * self.cols, NAN);
        self.work.resize(self.work_len(n), NAN);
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
        if let CsOp::Reg { p, .. } = c.op {
            let n = self.x.len();
            let (absorb, xs) = self.more[..n * (p as usize + 1)].split_at(n);
            let e = Exposures { absorb: c.absorbs.then_some(absorb), xs };
            cs_reg_row(c.op, &self.x, by, among, e, &self.present, &mut self.out, &mut self.members, &mut self.work);
            return;
        }
        cs_row(c.op, &self.x, by, among, &self.present, &mut self.out, &mut self.members, &mut self.keys);
    }
}

/// Where each lane steps in the batch schedule: lane after lane, lane l's
/// steps at `off[l]..off[l + 1]`, `steps[k]` the grid row of step k. Every
/// step is a present cell, except under the planted bug that steps absent
/// lanes (`present`, one flag per step, set only then).
struct Layout {
    steps: Vec<usize>,
    off: Vec<usize>,
    present: Option<Vec<bool>>,
}

impl Layout {
    /// Whether step k is a present cell.
    #[inline]
    fn present(&self, k: usize) -> bool {
        self.present.as_ref().map_or(true, |p| p[k])
    }

    /// The layout of the grid rows `at` of a dense lane-major presence mask
    /// (`presence[l * t + r]`); a step's row counts from `at.start`.
    fn dense(presence: &[bool], n: usize, t: usize, at: std::ops::Range<usize>) -> Layout {
        let step_all = planted(Bug::AbsentStepsNan);
        let present_at = |l: usize, r: usize| presence[l * t + at.start + r];
        let len = at.end - at.start;
        let mut steps: Vec<usize> = Vec::with_capacity(if step_all { n * len } else {
            (0..n).map(|l| presence[l * t + at.start..l * t + at.end].iter().filter(|&&p| p).count()).sum()
        });
        let mut off = vec![0usize; n + 1];
        for l in 0..n {
            steps.extend((0..len).filter(|&r| step_all || present_at(l, r)));
            off[l + 1] = steps.len();
        }
        let present = step_all.then(|| steps.iter().enumerate().map(|(k, &r)| {
            let l = off.partition_point(|&o| o <= k) - 1;
            present_at(l, r)
        }).collect());
        Layout { steps, off, present }
    }

    /// The layout of `t` grid rows of a long panel, from row `r0`: cell i at
    /// grid row `row[i]` of lane `lane[i]`, timestamp-major (checked by the caller: `row` never
    /// decreases, every cell in range and at most once). A counting sort by
    /// lane keeps each lane's cells in row order. Also returns each cell's
    /// step, `pos[i]`, so that `run_long` gathers the inputs and scatters
    /// the outputs in cell order: the timestamp-major side is read and
    /// written in order, and only the lane-major side jumps (LUC-71).
    fn long(row: &[usize], lane: &[usize], n: usize, r0: usize, t: usize) -> (Layout, Vec<usize>) {
        let off_by_one = planted(Bug::LongLaneOffByOne);
        let lane_of = |i: usize| if off_by_one { lane[i.saturating_sub(1)] } else { lane[i] };
        if planted(Bug::AbsentStepsNan) {
            // every lane steps on every grid row: dense, but only ever planted in the tests
            let pos: Vec<usize> = (0..row.len()).map(|i| lane_of(i) * t + row[i] - r0).collect();
            let mut present = vec![false; n * t];
            for &k in &pos {
                present[k] = true;
            }
            let layout = Layout {
                steps: (0..n).flat_map(|_| 0..t).collect(),
                off: (0..=n).map(|l| l * t).collect(),
                present: Some(present),
            };
            return (layout, pos);
        }
        let mut off = vec![0usize; n + 1];
        for i in 0..row.len() {
            off[lane_of(i) + 1] += 1;
        }
        for l in 0..n {
            off[l + 1] += off[l];
        }
        let mut cursor: Vec<usize> = off[..n].to_vec();
        let mut steps = vec![0usize; row.len()];
        let mut pos = vec![0usize; row.len()];
        for i in 0..row.len() {
            let k = &mut cursor[lane_of(i)];
            steps[*k] = row[i] - r0;
            pos[i] = *k;
            *k += 1;
        }
        (Layout { steps, off, present: None }, pos)
    }
}

/// Cells per block of the batch schedule (at least one grid row), chosen by
/// measurement against no blocks (`bench/results.md`). Results never depend on it.
pub(crate) const BLOCK_CELLS: usize = 1 << 18;

/// The batch schedule's state between two blocks, and between two calls
/// (design 0032, D3 and D4): each lane's kernels, and the state of the
/// cross-lane nodes. The rest is scratch, kept so that a block allocates
/// little.
#[derive(Clone, Debug)]
pub(crate) struct Run {
    /// Fresh kernel state, copied for each new lane.
    fresh: Vec<Op>,
    lane_ops: Vec<Vec<Op>>,
    /// By node: the cross-lane state of a `cs_account` or a portfolio.
    cross: Vec<CrossState>,
    slot: Vec<usize>,
    bufs: Vec<Vec<f64>>,
    compact: Vec<Vec<f64>>,
    scratch: Scratch,
    block: CsBlock,
    folio: FolioBlock,
    order: Vec<usize>,
    /// By lane: the feedback region's node values (design 0036, D11), one per node; empty without one.
    vals: Vec<Vec<f64>>,
}

/// A node's state that belongs to the panel, not to a lane.
#[derive(Clone, Debug)]
enum CrossState {
    None,
    /// `cs_account`: each lane's latest non-NaN value, NaN until it has one.
    Held(Vec<f64>),
    Portfolio(Box<Portfolio>),
}

impl Run {
    pub(crate) fn new(ir: &Ir, lanes: usize) -> Run {
        let (slot, n_bufs) = plan(ir);
        let cross = ir.ops.iter().map(|op| match op {
            Op::Cs(Cs { op: CsOp::Account { .. }, .. }) => CrossState::Held(Vec::new()),
            Op::Portfolio(p) => CrossState::Portfolio(p.clone()),
            _ => CrossState::None,
        }).collect();
        let mut run = Run { fresh: ir.ops.clone(), lane_ops: Vec::new(), cross, slot, bufs: vec![Vec::new(); n_bufs],
                            compact: vec![Vec::new(); ir.width()], scratch: Scratch::new(&ir.ops),
                            block: CsBlock::new(0, 0), folio: FolioBlock::default(), order: schedule(ir),
                            vals: Vec::new() };
        run.add_lanes(lanes);
        run
    }

    pub(crate) fn lanes(&self) -> usize {
        self.lane_ops.len()
    }

    /// `more` lanes after the others, each with fresh state.
    pub(crate) fn add_lanes(&mut self, more: usize) {
        let n = self.lanes().saturating_add(more); // never fewer lanes: past a usize, there is no memory for them
        self.lane_ops.resize_with(n, || self.fresh.clone());
        let region = self.fresh.iter().any(|op| matches!(op, Op::Trade(_)));
        self.vals.resize(n, vec![NAN; if region { self.fresh.len() } else { 0 }]);
        for c in &mut self.cross {
            match c {
                CrossState::None => {}
                CrossState::Held(h) => h.resize(n, NAN),
                CrossState::Portfolio(p) => p.add_lanes(n),
            }
        }
        self.scratch.resize(n);
        self.block = CsBlock::new(n, self.scratch.cols);
        self.folio = FolioBlock::default(); // sized on use
    }

    /// The next `rows` grid rows of a dense panel. `inputs[c][l * rows + r]`
    /// is input c of lane l at grid row r, `presence[l * rows + r]` whether
    /// lane l has that row, and `out[(j * lanes + l) * rows + r]` gets output
    /// j (NaN where absent). The caller has checked the shapes and the
    /// timestamps.
    pub(crate) fn run_dense(&mut self, ir: &Ir, inputs: &[&[f64]], presence: &[bool], rows: usize, out: &mut [f64],
                            block_cells: usize) -> PanelOverflow {
        let (n, t) = (self.lanes(), rows);
        let mut overflow = PanelOverflow::default();
        let step = (block_cells / n.max(1)).max(1);
        let mut r0 = 0;
        while r0 < t {
            let r1 = (r0 + step).min(t);
            let layout = Layout::dense(presence, n, t, r0..r1);
            // input columns gathered lane after lane (NaN where a lane steps while absent)
            for (v, c) in self.compact.iter_mut().zip(inputs) {
                v.clear();
                v.reserve_exact(layout.steps.len());
                for l in 0..n {
                    v.extend((layout.off[l]..layout.off[l + 1]).map(|k| {
                        if layout.present(k) { c[l * t + r0 + layout.steps[k]] } else { NAN }
                    }));
                }
            }
            self.execute(ir, &layout, r0, r1 - r0, &mut overflow, None);
            for (j, &o) in ir.outputs.iter().enumerate() {
                let src = column(ir, o, &self.compact, &self.bufs, &self.slot);
                for l in 0..n {
                    let dst = &mut out[(j * n + l) * t + r0..(j * n + l) * t + r1];
                    dst.fill(NAN);
                    for k in layout.off[l]..layout.off[l + 1] {
                        if layout.present(k) {
                            dst[layout.steps[k]] = output(src[k]); // every NaN as one NaN (LUC-137)
                        }
                    }
                }
            }
            r0 = r1;
        }
        overflow
    }

    /// The next `rows` grid rows of a long panel: `cells` present cells, cell
    /// i at grid row `row[i]` (from 0 at each call) of lane `lane[i]`,
    /// timestamp-major. `inputs[c][i]` is input c of cell i. `select` lists
    /// the outputs to store, by position in `ir.outputs` (`None`: every
    /// output): `out[m * cells + i]` gets output `select[m]` of cell i. The
    /// run itself doesn't depend on the selection: every node runs on the
    /// same buffers, and only the scatter below reads it, so a stored output
    /// has the same bits. Memory is proportional to a block's cells, never to
    /// `lanes * rows`. The caller has checked the shapes, the cells, the
    /// timestamps and the selection. `absent`, if given, gets the portfolio's
    /// fills in absent lanes, by grid row, then lane. Overflows and fills
    /// name this call's rows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_long(&mut self, ir: &Ir, inputs: &[&[f64]], row: &[usize], lane: &[usize], rows: usize,
                           select: Option<&[usize]>, out: &mut [f64], mut absent: Option<&mut Vec<AbsentFill>>,
                           block_cells: usize) -> PanelOverflow {
        if planted(Bug::BatchRunStartsAfresh) {
            *self = Run::new(ir, self.lanes());
        }
        let renumbered = planted(Bug::ChunkRenumbersLanes).then(|| by_arrival(lane, self.lanes()));
        let lane = renumbered.as_deref().unwrap_or(lane);
        let (n, cells) = (self.lanes(), row.len());
        let mut overflow = PanelOverflow::default();
        let all: Vec<usize>;
        let select = match select {
            Some(sel) => sel,
            None => {
                all = (0..ir.outputs.len()).collect();
                &all
            }
        };
        let shifted = planted(Bug::SelectedOutputShifted);
        let (mut r0, mut i0) = (0, 0);
        while r0 < rows {
            // a block: at least one grid row, whole rows, and the rows without a cell after them
            let mut i1 = (i0 + block_cells.max(1)).min(cells);
            while i1 < cells && row[i1] == row[i1 - 1] {
                i1 += 1;
            }
            let r1 = if i1 < cells { row[i1] } else { rows };
            let (layout, pos) = Layout::long(&row[i0..i1], &lane[i0..i1], n, r0, r1 - r0);
            // input columns gathered lane after lane, in cell order (NaN where a lane steps while absent)
            for (v, c) in self.compact.iter_mut().zip(inputs) {
                v.clear();
                v.resize(layout.steps.len(), NAN);
                for (&k, &x) in pos.iter().zip(&c[i0..i1]) {
                    v[k] = x;
                }
            }
            self.execute(ir, &layout, r0, r1 - r0, &mut overflow, absent.as_deref_mut());
            for (m, &j) in select.iter().enumerate() {
                let j = if shifted { select[(m + 1) % select.len()] } else { j };
                let src = column(ir, ir.outputs[j], &self.compact, &self.bufs, &self.slot);
                let dst = &mut out[m * cells + i0..m * cells + i1];
                if planted(Bug::LongScatterNextStep) {
                    for (d, &k) in dst.iter_mut().zip(&pos) {
                        *d = output(src[(k + 1) % layout.steps.len()]);
                    }
                    continue;
                }
                for (d, &k) in dst.iter_mut().zip(&pos) {
                    *d = output(src[k]); // every NaN as one NaN (LUC-137)
                }
            }
            (r0, i0) = (r1, i1);
        }
        overflow
    }

    /// The batch schedule proper on one block of `t` grid rows, the first
    /// being row `r0` of the call: node by node over the layout's steps, from
    /// `compact` (the block's inputs) into `bufs`, both lane after lane.
    fn execute(&mut self, ir: &Ir, layout: &Layout, r0: usize, t: usize, overflow: &mut PanelOverflow,
               mut absent: Option<&mut Vec<AbsentFill>>) {
        let (steps, off) = (&layout.steps[..], &layout.off[..]);
        let Run { lane_ops, cross, slot, bufs, compact, scratch, block, folio, order, vals, .. } = self;
        for b in bufs.iter_mut().filter(|b| b.len() < steps.len()) {
            b.clear();
            b.resize(steps.len(), 0.0);
        }
        for &i in &*order {
            match &ir.ops[i] {
                Op::Input(_) | Op::Slot(_) => continue,
                Op::Trade(_) => {
                    // design 0036, D11: the feedback region, each lane's row by row on its own steps
                    let Some(g) = &ir.region else { continue };
                    let mut mine: Vec<Vec<f64>> =
                        g.exports.iter().map(|&e| std::mem::take(&mut bufs[slot[e]])).collect();
                    for (l, (ops, vals)) in lane_ops.iter_mut().zip(vals.iter_mut()).enumerate() {
                        let (a, b) = (off[l], off[l + 1]);
                        let cols: Vec<&[f64]> =
                            g.reads.iter().map(|&j| &column(ir, j, compact, bufs, slot)[a..b]).collect();
                        let mut outs: Vec<&mut [f64]> = mine.iter_mut().map(|o| &mut o[a..b]).collect();
                        let mut local = Overflow::default();
                        run_region(g, ops, vals, &cols, &mut outs, b - a, &mut local, 0);
                        if local.count > 0 {
                            overflow.add(local.count, r0 + steps[a + local.first_row], l);
                        }
                    }
                    for (o, &e) in mine.into_iter().zip(&g.exports) {
                        bufs[slot[e]] = o;
                    }
                }
                Op::Cal(c) => {
                    // a calendar field (LUC-119): its timestamp input's gathered column, cell by cell
                    let mut mine = std::mem::take(&mut bufs[slot[i]]);
                    c.fill(&compact[c.src], &mut mine[..steps.len()]);
                    bufs[slot[i]] = mine;
                }
                Op::Cs(c) => {
                    let mut mine = std::mem::take(&mut bufs[slot[i]]);
                    {
                        let col = |j: usize| column(ir, j, compact, bufs, slot);
                        let more: Vec<&[f64]> = c.more.iter().map(|&a| col(a)).collect();
                        let args = CsArgs { x: col(c.x), by: c.by.map(col), among: c.among.map(col), more: &more };
                        let held = match &mut cross[i] {
                            CrossState::Held(h) => &mut h[..],
                            _ => &mut [],
                        };
                        block.run(c, args, &mut mine, layout, t, scratch, held);
                    }
                    bufs[slot[i]] = mine;
                }
                Op::Portfolio(p) => {
                    let mut mine = take_outputs(&ir.ops[i], i, slot, bufs);
                    if let CrossState::Portfolio(state) = &mut cross[i] {
                        let col = |j: usize| column(ir, j, compact, bufs, slot);
                        let args: Vec<&[f64]> = p.args().iter().map(|&a| col(a)).collect();
                        folio.run(state, &args, &mut mine, layout, r0, t, overflow, absent.as_deref_mut());
                    }
                    for (j, o) in mine.into_iter().enumerate() {
                        bufs[slot[i + j]] = o;
                    }
                }
                op => {
                    let mut mine = take_outputs(op, i, slot, bufs);
                    for (l, ops) in lane_ops.iter_mut().enumerate() {
                        let (a, b) = (off[l], off[l + 1]);
                        if a == b {
                            continue;
                        }
                        let col = |j: usize| -> &[f64] { &column(ir, j, compact, bufs, slot)[a..b] };
                        let mut outs: Vec<&mut [f64]> = mine.iter_mut().map(|o| &mut o[a..b]).collect();
                        let mut local = Overflow::default();
                        eval_node(&mut ops[i], &col, &mut outs, b - a, &mut local, 0);
                        if local.count > 0 {
                            overflow.add(local.count, r0 + steps[a + local.first_row], l);
                        }
                    }
                    for (j, o) in mine.into_iter().enumerate() {
                        bufs[slot[i + j]] = o;
                    }
                }
            }
        }
    }
}

/// The planted bug of design 0032, §4: the lanes numbered in the order a chunk first shows them.
fn by_arrival(lane: &[usize], n: usize) -> Vec<usize> {
    let mut number = vec![ABSENT; n];
    let mut next = 0;
    lane.iter().map(|&l| {
        if number[l] == ABSENT {
            number[l] = next;
            next += 1;
        }
        number[l]
    }).collect()
}

/// The batch schedule over a whole dense panel, in one call (see `Run::run_dense`).
pub(crate) fn run(ir: &Ir, inputs: &[&[f64]], presence: &[bool], lanes: usize, rows: usize, out: &mut [f64])
                  -> PanelOverflow {
    Run::new(ir, lanes).run_dense(ir, inputs, presence, rows, out, BLOCK_CELLS)
}

/// The batch schedule over a whole long panel, in one call (see `Run::run_long`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_long(ir: &Ir, inputs: &[&[f64]], row: &[usize], lane: &[usize], lanes: usize, rows: usize,
                       select: Option<&[usize]>, out: &mut [f64], absent: Option<&mut Vec<AbsentFill>>)
                       -> PanelOverflow {
    Run::new(ir, lanes).run_long(ir, inputs, row, lane, rows, select, out, absent, BLOCK_CELLS)
}

/// Node `o`'s column in the lane-after-lane layout: a gathered input, or its
/// buffer (which may be longer than the block's steps).
fn column<'a>(ir: &Ir, o: usize, compact: &'a [Vec<f64>], bufs: &'a [Vec<f64>], slot: &[usize]) -> &'a [f64] {
    match &ir.ops[o] {
        Op::Input(k) => &compact[*k],
        _ => &bufs[slot[o]],
    }
}

/// The batch schedule's portfolio node: every grid row goes through
/// `portfolio_row`, with the present lanes' args gathered from their columns
/// (lane after lane, at the layout's steps) and
/// each present lane's outputs scattered back to `mine`, one column per
/// output in the same layout. Every row runs, even one no lane is present
/// at, as in the row schedule: pending orders miss their fill there.
///
/// As for `CsBlock`, the args and outputs are transposed a block of rows at
/// a time, reading and writing each lane's slice in order, so the gather and
/// the scatter stay in cache however many lanes there are.
/// Overflows (a tick, or a lot the node can't apply, design 0015 §14) go to
/// `panel_overflow` with the `(row, lane)` they happened at, and fills in
/// absent lanes, which have no cell to scatter to, to `absent`.
#[derive(Clone, Debug, Default)]
struct FolioBlock {
    /// A block's cells, lane-major: cell (l, rr) at l * B + rr.
    pos: Vec<usize>,
    /// Arg a of a cell at (a * n + l) * B + rr, output m likewise.
    args: Vec<f64>,
    out: Vec<f64>,
}

impl FolioBlock {
    /// `t` grid rows, the first being row `at` of the call.
    #[allow(clippy::too_many_arguments)]
    fn run(&mut self, state: &mut Portfolio, args: &[&[f64]], mine: &mut [Vec<f64>], layout: &Layout, at: usize,
           t: usize, panel_overflow: &mut PanelOverflow, mut absent: Option<&mut Vec<AbsentFill>>) {
        const B: usize = PORTFOLIO_BLOCK_ROWS;
        let (steps, off) = (&layout.steps[..], &layout.off[..]);
        let (n, n_args, n_out) = (state.lanes(), state.args().len(), portfolio::N_OUT);
        let mut cursor: Vec<usize> = off[..n].to_vec();
        self.pos.resize(n * B, ABSENT);
        self.args.resize(n_args * n * B, NAN);
        self.out.resize(n_out * n * B, NAN);
        let FolioBlock { pos, args: block_args, out: block_out } = self;
        let mut present = vec![false; n];
        let mut row_args = vec![NAN; n_args * n];
        let mut out = vec![NAN; n * n_out];
        let mut overflow = Overflow::default();
        let mut r0 = 0;
        while r0 < t {
            let r1 = (r0 + B).min(t);
            pos.fill(ABSENT);
            // gather: lane by lane, reading each lane's next rows in order
            for l in 0..n {
                let mut k = cursor[l];
                while k < off[l + 1] && steps[k] < r1 {
                    let r = steps[k];
                    if layout.present(k) {
                        pos[l * B + r - r0] = k;
                        for (a, c) in args.iter().enumerate() {
                            block_args[(a * n + l) * B + r - r0] = c[k];
                        }
                    }
                    k += 1;
                }
                cursor[l] = k;
            }
            // each row of the block through `portfolio_row`; an absent lane's args are stale (not read)
            for rr in 0..r1 - r0 {
                for l in 0..n {
                    present[l] = pos[l * B + rr] != ABSENT;
                    if present[l] {
                        for a in 0..n_args {
                            row_args[a * n + l] = block_args[(a * n + l) * B + rr];
                        }
                    }
                }
                let before = overflow.count;
                portfolio_row(state, &present, &row_args, &mut out, &mut overflow, at + r0 + rr);
                if overflow.count > before {
                    let lane = state.take_overflow_lane().unwrap_or(0);
                    panel_overflow.add(overflow.count - before, at + r0 + rr, lane);
                }
                for l in 0..n {
                    if present[l] {
                        for m in 0..n_out {
                            block_out[(m * n + l) * B + rr] = out[l * n_out + m];
                        }
                    }
                }
                if let Some(fills) = absent.as_deref_mut() {
                    state.take_absent_fills(&present, &mut out, at + r0 + rr, fills);
                }
            }
            // scatter: output by output, lane by lane, in order
            for (m, o) in mine.iter_mut().enumerate() {
                for l in 0..n {
                    for rr in 0..r1 - r0 {
                        let k = pos[l * B + rr];
                        if k != ABSENT {
                            o[k] = block_out[(m * n + l) * B + rr];
                        }
                    }
                }
            }
            r0 = r1;
        }
    }
}

/// Rows per block of the portfolio's batch schedule (`FolioBlock`).
const PORTFOLIO_BLOCK_ROWS: usize = 16;

/// The batch schedule's `cs` node: rows go through `cs_row` one by one, but
/// the lanes' values are transposed into row order a block of rows at a
/// time, reading each lane's slice in order, so the gather and the scatter
/// stay in cache however many lanes there are.
///
/// A regression's `absorb` and exposures (design 0024) go through `more`, a
/// block of cells after another.
#[derive(Clone, Debug)]
struct CsBlock {
    n: usize,
    more: Vec<f64>,
    x: Vec<f64>,
    by: Vec<f64>,
    among: Vec<f64>,
    out: Vec<f64>,
    /// The cell's position in the gathered columns, or `ABSENT`.
    pos: Vec<usize>,
}

/// A `cs` node's gathered argument columns.
struct CsArgs<'a> {
    x: &'a [f64],
    by: Option<&'a [f64]>,
    among: Option<&'a [f64]>,
    /// `Cs::more`'s.
    more: &'a [&'a [f64]],
}

const BLOCK_ROWS: usize = 64;
const ABSENT: usize = usize::MAX;

impl CsBlock {
    /// For `n` lanes and nodes with up to `cols` args in `Cs::more`.
    fn new(n: usize, cols: usize) -> Self {
        let cells = n * BLOCK_ROWS;
        CsBlock { n, more: vec![NAN; cells * cols], x: vec![NAN; cells], by: vec![NAN; cells], among: vec![NAN; cells], out: vec![NAN; cells],
                  pos: vec![ABSENT; cells] }
    }

    /// Node `c` over every grid row: `args` are its gathered argument columns
    /// (lane after lane, at the layout's steps), `mine` its output column in
    /// the same layout. `held`: a `cs_account`'s, each lane's latest non-NaN
    /// value so far (NaN before its first), empty for the others.
    #[allow(clippy::too_many_arguments)]
    fn run(&mut self, c: &Cs, args: CsArgs, mine: &mut [f64], layout: &Layout, t: usize, scratch: &mut Scratch,
           held: &mut [f64]) {
        let CsArgs { x, by, among, more } = args;
        let (steps, off) = (&layout.steps[..], &layout.off[..]);
        let other_row = planted(Bug::CsReadsOtherRow);
        let n = self.n;
        let account = match c.op {
            CsOp::Account { n, sleeve } => Some((n, f64::from_bits(sleeve))),
            _ => None,
        };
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
                    if layout.present(k) {
                        let b = base + r - r0;
                        // the planted bug reads the lane's previous row (another timestamp's value)
                        self.x[b] = x[if other_row && k > off[l] { k - 1 } else { k }];
                        if let Some(v) = by {
                            self.by[b] = v[k];
                        }
                        if let Some(v) = among {
                            self.among[b] = v[k];
                        }
                        for (e, v) in more.iter().enumerate() {
                            self.more[e * n * BLOCK_ROWS + b] = v[k];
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
                        for e in 0..more.len() {
                            scratch.more[e * n + l] = self.more[e * n * BLOCK_ROWS + b];
                        }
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
                    scratch.account(held, n_sleeves, sleeve);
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

/// A cross-lane node of the row schedule: a `cs` node, or a portfolio with
/// the panel's state and its scratch space.
#[derive(Clone, Debug)]
enum Cross {
    Cs(Cs),
    Portfolio(Box<LivePortfolio>),
}

/// The portfolio of a live panel: its state, and its args (`N_ARGS * lanes`,
/// arg-major) and outputs (`lanes * N_OUT`) for one row, sized with the lanes.
#[derive(Clone, Debug)]
struct LivePortfolio {
    state: Portfolio,
    args: Vec<f64>,
    out: Vec<f64>,
}

impl LivePortfolio {
    fn resize(&mut self, n: usize) {
        self.state.add_lanes(n);
        self.args.resize(self.state.args().len() * n, NAN);
        self.out.resize(portfolio::N_OUT * n, NAN);
    }
}

/// The mutable state of a live panel (the row schedule): one call per grid row.
#[derive(Clone, Debug)]
pub(crate) struct Rows {
    /// Fresh kernel state, copied for each new lane.
    fresh: Vec<Op>,
    lanes: Vec<Lane>,
    /// The cross-lane nodes and their index, in order: a lane's other nodes run in the gaps between them.
    cross: Vec<(usize, Cross)>,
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
            cross: ir.ops.iter().enumerate().filter_map(|(i, op)| match op {
                Op::Cs(c) => Some((i, Cross::Cs(c.clone()))),
                Op::Portfolio(p) => {
                    Some((i, Cross::Portfolio(Box::new(LivePortfolio { state: (**p).clone(), args: Vec::new(),
                                                                       out: Vec::new() }))))
                }
                _ => None,
            }).collect(),
            scratch: Scratch::new(&ir.ops),
            nan_row: vec![NAN; ir.width()],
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
        let n = self.lanes.len();
        self.scratch.resize(n);
        for (_, c) in &mut self.cross {
            if let Cross::Portfolio(p) = c {
                p.resize(n);
            }
        }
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
        self.scratch.reserve(more);
        for (_, c) in &mut self.cross {
            if let Cross::Portfolio(p) = c {
                p.state.reserve(n);
                p.args.reserve(p.state.args().len() * more);
                p.out.reserve(portfolio::N_OUT * more);
            }
        }
    }

    /// One grid row: `values[l * n_in + c]` is input c of lane l, `presence[l]`
    /// whether lane l has this row (one entry per lane; checked by the caller).
    pub fn tick(&mut self, values: &[f64], presence: &[bool]) {
        let n_in = self.nan_row.len();
        let step_all = planted(Bug::AbsentStepsNan);
        let n_ops = self.fresh.len();
        let mut lo = 0;
        for seg in 0..=self.cross.len() {
            let hi = self.cross.get(seg).map_or(n_ops, |&(i, _)| i);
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
            let c = match self.cross.get_mut(seg) {
                None => break,
                Some((_, Cross::Cs(c))) => &*c,
                Some((_, Cross::Portfolio(p))) => {
                    let n = self.lanes.len(); // the portfolio has as many lanes (`add_lane`)
                    for (l, lane) in self.lanes.iter().enumerate() {
                        for (a, &src) in p.state.args().iter().enumerate() {
                            p.args[a * n + l] = if presence[l] { lane.vals[src] } else { NAN };
                        }
                    }
                    portfolio_row(&mut p.state, presence, &p.args, &mut p.out, &mut self.overflow, 0);
                    for (l, lane) in self.lanes.iter_mut().enumerate() {
                        if presence[l] {
                            let o = &p.out[l * portfolio::N_OUT..(l + 1) * portfolio::N_OUT];
                            lane.vals[hi..hi + portfolio::N_OUT].copy_from_slice(o);
                        }
                    }
                    lo = hi + 1;
                    continue;
                }
            };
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
            let lanes = self.lanes.len();
            for (l, lane) in self.lanes.iter().enumerate() {
                if presence[l] {
                    self.scratch.x[l] = lane.vals[c.x];
                    for (e, &a) in c.more.iter().enumerate() {
                        self.scratch.more[e * lanes + l] = lane.vals[a];
                    }
                    if let Some(b) = c.by {
                        self.scratch.by[l] = lane.vals[b];
                    }
                    if let Some(a) = c.among {
                        self.scratch.among[l] = lane.vals[a];
                    }
                }
                self.scratch.present[l] = presence[l];
            }
            self.scratch.row(c);
            for (l, lane) in self.lanes.iter_mut().enumerate() {
                if presence[l] {
                    lane.vals[hi] = self.scratch.out[l];
                }
            }
            lo = hi + 1;
        }
    }

    /// The first portfolio node's order for the next open, per lane, into
    /// `out` (one entry per lane): see `Portfolio::next_order`, written as
    /// the `order` output is (a NaN as `kernels::output` writes it, LUC-137).
    /// False, and nothing written, for a program without a portfolio.
    pub fn portfolio_orders(&self, out: &mut [f64]) -> bool {
        for (_, c) in &self.cross {
            if let Cross::Portfolio(p) = c {
                for (j, o) in out.iter_mut().enumerate() {
                    *o = output(p.state.next_order(j));
                }
                return true;
            }
        }
        false
    }

    /// The state of every portfolio node, in node order (for snapshots,
    /// after the lanes').
    pub fn save_cross(&self, w: &mut Writer) {
        if planted(Bug::PortfolioNotSaved) {
            return;
        }
        for (_, c) in &self.cross {
            if let Cross::Portfolio(p) = c {
                p.state.save(w);
            }
        }
    }

    /// Load what `save_cross` wrote, once every lane has been added.
    pub fn load_cross(&mut self, r: &mut Reader) -> Result<(), SnapshotError> {
        if planted(Bug::PortfolioNotSaved) {
            return Ok(());
        }
        for (_, c) in &mut self.cross {
            if let Cross::Portfolio(p) = c {
                p.state.load(r)?;
            }
        }
        Ok(())
    }

    /// Lane `lane`'s nodes, whose kernels hold its state (for snapshots).
    pub fn lane_ops(&self, lane: usize) -> &[Op] {
        &self.lanes[lane].ops
    }

    pub fn lane_ops_mut(&mut self, lane: usize) -> &mut [Op] {
        &mut self.lanes[lane].ops
    }

    /// Node `node` of lane `lane` after the last row, as an output: every NaN
    /// as one NaN (`kernels::output`, LUC-137). NaN where the lane was absent
    /// is the caller's job.
    #[inline]
    pub fn output(&self, lane: usize, node: usize) -> f64 {
        output(self.lanes[lane].vals[node])
    }
}
