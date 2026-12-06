//! Panels (design 0004, §4): many instruments in one program, one *lane* per
//! instrument. Every lane has its own kernel state and steps only on the rows
//! where it is present (D2); a `cs` node reads every present lane at a row.
//!
//! Two schedules, which agree bit for bit:
//!
//! - **Batch** (`run`, `run_long`): node by node, as the single-instrument
//!   column schedule, over *tiles* of grid rows (the whole grid for the
//!   dense layout; blocks of rows for the long one). Within a tile, a
//!   per-lane node runs lane by lane over that lane's present rows, gathered
//!   into one contiguous slice per lane, through the same `batch::eval_node`
//!   as a single instrument; a `cs` node runs row by row over the tile,
//!   gathering the present lanes, calling `cs_row` and scattering one value
//!   back to each. Every node's state carries from one tile to the next.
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

use crate::batch::{eval_node, plan, take_outputs};
use crate::cs::{account_sum, cs_row, planted, Bug, Cs, CsOp};
use crate::ir::{reserve_time_windows, Ir, Op};
use crate::kernels::{Overflow, NAN};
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

/// Where each lane steps in the batch schedule. The grid rows are cut into
/// *tiles* (consecutive rows); tile j covers grid rows `rows[j]..rows[j + 1]`
/// and the steps `cut[j * (n + 1)]..cut[j * (n + 1) + n]`, lane after lane:
/// lane l's steps in it are `cut[j * (n + 1) + l]..cut[j * (n + 1) + l + 1]`,
/// in row order, and `steps[k]` is the grid row of step k. The schedule runs
/// tile after tile, every node over a tile before the next tile, so a node's
/// state carries from one tile to the next exactly as from one row to the
/// next (as the single-instrument schedule's blocks do, `batch.rs`).
///
/// Every step is a present cell, except under the planted bug that steps
/// absent lanes (`present`, one flag per step, set only then).
struct Layout {
    n: usize,
    steps: Vec<usize>,
    rows: Vec<usize>,
    cut: Vec<usize>,
    present: Option<Vec<bool>>,
}

impl Layout {
    fn tiles(&self) -> usize {
        self.rows.len() - 1
    }

    /// Tile j: its rows, and its steps' rows, lane offsets and presence flags, relative to its first step.
    fn tile(&self, j: usize) -> Tile<'_> {
        let n = self.n;
        let cut = &self.cut[j * (n + 1)..(j + 1) * (n + 1)];
        let (s0, s1) = (cut[0], cut[n]);
        Tile {
            j,
            r0: self.rows[j],
            r1: self.rows[j + 1],
            s0,
            steps: &self.steps[s0..s1],
            off: cut.iter().map(|&c| c - s0).collect(),
            present: self.present.as_ref().map(|p| &p[s0..s1]),
        }
    }

    /// The most steps in a tile.
    fn widest(&self) -> usize {
        (0..self.tiles()).map(|j| self.cut[j * (self.n + 1) + self.n] - self.cut[j * (self.n + 1)]).max().unwrap_or(0)
    }

    /// The layout of a dense lane-major presence mask (`presence[l * t + r]`): one tile.
    fn dense(presence: &[bool], n: usize, t: usize) -> Layout {
        let step_all = planted(Bug::AbsentStepsNan);
        let mut steps: Vec<usize> = Vec::with_capacity(if step_all { n * t } else { presence.iter().filter(|&&p| p).count() });
        let mut off = vec![0usize; n + 1];
        for l in 0..n {
            steps.extend((0..t).filter(|&r| step_all || presence[l * t + r]));
            off[l + 1] = steps.len();
        }
        let present = step_all.then(|| steps.iter().enumerate().map(|(k, &r)| {
            let l = off.partition_point(|&o| o <= k) - 1;
            presence[l * t + r]
        }).collect());
        Layout { n, steps, rows: vec![0, t], cut: off, present }
    }

    /// The layout of a long panel: cell i at grid row `row[i]` of lane
    /// `lane[i]`, timestamp-major (checked by the caller: `row` never
    /// decreases, every cell in range and at most once), in tiles of about
    /// `tile_cells` cells, cut between grid rows. A tile's cells are then a
    /// range of the cells, `cells[j]..cells[j + 1]`, and its steps a
    /// permutation of them: a counting sort by lane within the tile keeps
    /// each lane's cells in row order. Also returns `cells` and, for each
    /// cell, its step (`pos[i]`).
    fn long(row: &[usize], lane: &[usize], n: usize, t: usize, tile_cells: usize) -> (Layout, Vec<usize>, Vec<usize>) {
        let off_by_one = planted(Bug::LongLaneOffByOne);
        let lane_of = |i: usize| if off_by_one { lane[i.saturating_sub(1)] } else { lane[i] };
        // tiles: a new one starts at the first cell of a row once the current one holds `tile_cells` cells
        let (mut rows, mut cells) = (vec![0usize], vec![0usize]);
        for i in 1..row.len() {
            if row[i] != row[i - 1] && i - cells[cells.len() - 1] >= tile_cells {
                rows.push(row[i]);
                cells.push(i);
            }
        }
        rows.push(t);
        cells.push(row.len());
        let tiles = rows.len() - 1;
        let step_all = planted(Bug::AbsentStepsNan); // every lane steps on every row: only ever planted in the tests
        let mut cut = vec![0usize; tiles * (n + 1)];
        let mut steps = Vec::with_capacity(row.len());
        let mut pos = vec![0usize; row.len()];
        let mut present = step_all.then(Vec::new);
        for j in 0..tiles {
            let (c0, c1, r0, r1) = (cells[j], cells[j + 1], rows[j], rows[j + 1]);
            let s0 = steps.len();
            let cut = &mut cut[j * (n + 1)..(j + 1) * (n + 1)];
            if let Some(present) = &mut present {
                let width = r1 - r0;
                for (l, c) in cut.iter_mut().enumerate() {
                    *c = s0 + l * width;
                }
                steps.extend((0..n).flat_map(|_| r0..r1));
                present.resize(steps.len(), false);
                for i in c0..c1 {
                    pos[i] = s0 + lane_of(i) * width + row[i] - r0;
                    present[pos[i]] = true;
                }
                continue;
            }
            for i in c0..c1 {
                cut[lane_of(i) + 1] += 1;
            }
            cut[0] = s0;
            for l in 0..n {
                cut[l + 1] += cut[l];
            }
            steps.resize(s0 + (c1 - c0), 0);
            let mut cursor: Vec<usize> = cut[..n].to_vec();
            for i in c0..c1 {
                let k = &mut cursor[lane_of(i)];
                steps[*k] = row[i];
                pos[i] = *k;
                *k += 1;
            }
        }
        (Layout { n, steps, rows, cut, present }, cells, pos)
    }
}

/// Tile j of a `Layout`, relative to its first step `s0`.
struct Tile<'a> {
    j: usize,
    r0: usize,
    r1: usize,
    s0: usize,
    steps: &'a [usize],
    off: Vec<usize>,
    present: Option<&'a [bool]>,
}

impl Tile<'_> {
    /// Whether the tile's step k is a present cell.
    #[inline]
    fn present(&self, k: usize) -> bool {
        self.present.map_or(true, |p| p[k])
    }

    fn len(&self) -> usize {
        self.steps.len()
    }
}

/// The batch schedule over a dense panel. `inputs[c][l * rows + r]` is input
/// c of lane l at grid row r, `presence[l * rows + r]` whether lane l has
/// that row, and `out[(j * lanes + l) * rows + r]` gets output j (NaN where
/// absent). The caller has checked the shapes and the timestamps.
pub(crate) fn run(ir: &Ir, inputs: &[&[f64]], presence: &[bool], lanes: usize, rows: usize, out: &mut [f64])
                  -> PanelOverflow {
    let (n, t) = (lanes, rows);
    let layout = Layout::dense(presence, n, t);
    // input columns gathered lane after lane (NaN where a lane steps while absent)
    let gather = |tile: &Tile, c: usize, v: &mut [f64]| {
        let c = inputs[c];
        for l in 0..n {
            for k in tile.off[l]..tile.off[l + 1] {
                v[k] = if tile.present(k) { c[l * t + tile.steps[k]] } else { NAN };
            }
        }
    };
    let scatter = |tile: &Tile, j: usize, src: &[f64]| {
        for l in 0..n {
            let dst = &mut out[(j * n + l) * t..(j * n + l + 1) * t];
            dst[tile.r0..tile.r1].fill(NAN);
            for k in tile.off[l]..tile.off[l + 1] {
                if tile.present(k) {
                    dst[tile.steps[k]] = src[k];
                }
            }
        }
    };
    execute(ir, &layout, gather, scatter)
}

/// The batch schedule over a long panel: `cells` present cells, cell i at
/// grid row `row[i]` of lane `lane[i]`, timestamp-major. `inputs[c][i]` is
/// input c of cell i, and `out[j * cells + i]` gets output j of cell i.
/// Memory is proportional to the cells, never to `lanes * rows`. The caller
/// has checked the shapes, the cells and the timestamps.
///
/// The run goes in tiles of about `tile_cells(lanes)` cells: each
/// node's columns are a tile long, so they stay in cache from node to node,
/// as in the single-instrument schedule's blocks.
pub(crate) fn run_long(ir: &Ir, inputs: &[&[f64]], row: &[usize], lane: &[usize], lanes: usize, rows: usize,
                       out: &mut [f64]) -> PanelOverflow {
    let cells = row.len();
    let (layout, bounds, pos) = Layout::long(row, lane, lanes, rows, tile_cells(lanes));
    // A tile's cells are a range of the cells, and its steps a permutation of
    // them: the gather and the scatter walk the tile's cells in order, through
    // `pos`, reading and writing the long columns in order while the tile's
    // own columns stay in cache.
    let cells_of = |tile: &Tile| bounds[tile.j]..bounds[tile.j + 1];
    let gather = |tile: &Tile, c: usize, v: &mut [f64]| {
        if tile.present.is_some() {
            v.fill(NAN); // steps where a lane is absent (planted)
        }
        let range = cells_of(tile);
        for (&k, &x) in pos[range.clone()].iter().zip(&inputs[c][range]) {
            v[k - tile.s0] = x;
        }
    };
    let scatter = |tile: &Tile, j: usize, src: &[f64]| {
        let range = cells_of(tile);
        for (d, &k) in out[j * cells..(j + 1) * cells][range.clone()].iter_mut().zip(&pos[range]) {
            *d = src[k - tile.s0];
        }
    };
    execute(ir, &layout, gather, scatter)
}

/// Cells per tile of a long panel (`Layout::long`), chosen by measurement
/// (`bench/results.md`): 16,384 to 65,536 cells run within noise of
/// each other; at 131,072 a node's columns no longer stay in cache. With
/// many lanes, a tile also holds about `TILE_STEPS_PER_LANE` steps of each,
/// so that running a node over a lane's steps costs more than calling it.
/// Results never depend on it: the tests vary it (`set_tile_cells`).
fn tile_cells(lanes: usize) -> usize {
    #[cfg(test)]
    if let Some(cells) = TILE_CELLS_FOR_TESTS.with(std::cell::Cell::get) {
        return cells;
    }
    TILE_CELLS.max(lanes.saturating_mul(TILE_STEPS_PER_LANE))
}

const TILE_CELLS: usize = 32_768;
const TILE_STEPS_PER_LANE: usize = 64;

#[cfg(test)]
thread_local! {
    static TILE_CELLS_FOR_TESTS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Run long panels on this thread in tiles of `cells` cells (`None` reverts).
#[cfg(test)]
pub(crate) fn set_tile_cells(cells: Option<usize>) {
    TILE_CELLS_FOR_TESTS.with(|c| c.set(cells.map(|c| c.max(1))));
}

/// The batch schedule proper, tile after tile and node by node within a
/// tile. `gather(tile, c, v)` fills `v` with input c at the tile's steps;
/// `scatter(tile, j, src)` takes output j's column at the tile's steps.
fn execute(ir: &Ir, layout: &Layout, mut gather: impl FnMut(&Tile, usize, &mut [f64]),
           mut scatter: impl FnMut(&Tile, usize, &[f64])) -> PanelOverflow {
    let n = layout.n;
    let width = layout.widest();
    let (slot, n_bufs) = plan(ir);
    let mut compact: Vec<Vec<f64>> = vec![vec![0.0f64; width]; ir.n_inputs];
    let mut bufs: Vec<Vec<f64>> = (0..n_bufs).map(|_| vec![0.0f64; width]).collect();
    let mut lane_ops: Vec<Vec<Op>> = (0..n).map(|_| ir.ops.clone()).collect(); // fresh state per lane
    // the cross-lane nodes' state, carried from tile to tile: a `cs_account`'s
    // latest value of each lane, and a portfolio's state
    let mut held: Vec<Vec<f64>> = ir.ops.iter().map(|op| match op {
        Op::Cs(c) if matches!(c.op, CsOp::Account { .. }) => vec![NAN; n],
        _ => Vec::new(),
    }).collect();
    let mut portfolios: Vec<Option<Portfolio>> = ir.ops.iter().map(|op| match op {
        Op::Portfolio(p) => {
            let mut state = (**p).clone(); // fresh state for this run
            state.add_lanes(n);
            Some(state)
        }
        _ => None,
    }).collect();
    let mut overflow = PanelOverflow::default();
    let mut scratch = Scratch::default();
    scratch.resize(n);
    let mut block = CsBlock::new(n);
    for tj in 0..layout.tiles() {
        let tile = layout.tile(tj);
        let len = tile.len();
        for (c, v) in compact.iter_mut().enumerate() {
            gather(&tile, c, &mut v[..len]);
        }
        let off = &tile.off;
        for i in 0..ir.ops.len() {
            match &ir.ops[i] {
                Op::Input(_) | Op::Slot(_) => continue,
                Op::Cs(c) => {
                    let mut mine = std::mem::take(&mut bufs[slot[i]]);
                    {
                        let col = |j: usize| &column(ir, j, &compact, &bufs, &slot)[..len];
                        let args = (col(c.x), c.by.map(col), c.among.map(col));
                        block.run(c, args, &mut mine[..len], &tile, &mut held[i], &mut scratch);
                    }
                    bufs[slot[i]] = mine;
                }
                Op::Portfolio(p) => {
                    let mut mine = take_outputs(&ir.ops[i], i, &slot, &mut bufs);
                    {
                        let col = |j: usize| &column(ir, j, &compact, &bufs, &slot)[..len];
                        let args: Vec<&[f64]> = p.args.iter().map(|&a| col(a)).collect();
                        if let Some(state) = &mut portfolios[i] {
                            run_portfolio(state, &args, &mut mine, &tile);
                        }
                    }
                    for (j, o) in mine.into_iter().enumerate() {
                        bufs[slot[i + j]] = o;
                    }
                }
                op => {
                    let mut mine = take_outputs(op, i, &slot, &mut bufs);
                    for l in 0..n {
                        let (a, b) = (off[l], off[l + 1]);
                        if a == b {
                            continue;
                        }
                        let col = |j: usize| -> &[f64] { &column(ir, j, &compact, &bufs, &slot)[a..b] };
                        let mut outs: Vec<&mut [f64]> = mine.iter_mut().map(|o| &mut o[a..b]).collect();
                        let mut local = Overflow::default();
                        eval_node(&mut lane_ops[l][i], &col, &mut outs, b - a, &mut local, 0);
                        if local.count > 0 {
                            overflow.add(local.count, tile.steps[a + local.first_row], l);
                        }
                    }
                    for (j, o) in mine.into_iter().enumerate() {
                        bufs[slot[i + j]] = o;
                    }
                }
            }
        }
        for (j, &o) in ir.outputs.iter().enumerate() {
            scatter(&tile, j, &column(ir, o, &compact, &bufs, &slot)[..len]);
        }
    }
    overflow
}

/// Node `o`'s column in the tile's lane-after-lane layout: a gathered input, or its buffer.
fn column<'a>(ir: &Ir, o: usize, compact: &'a [Vec<f64>], bufs: &'a [Vec<f64>], slot: &[usize]) -> &'a [f64] {
    match &ir.ops[o] {
        Op::Input(k) => &compact[*k],
        _ => &bufs[slot[o]],
    }
}

/// The batch schedule's portfolio node over one tile: every grid row goes
/// through `portfolio_row`, with the present lanes' args gathered from their
/// columns (lane after lane, at the tile's steps) and each present lane's
/// outputs scattered back to `mine`, one column per output in the same
/// layout. Every row runs, even one no lane is present at, as in the row
/// schedule: pending orders miss their fill there.
///
/// As for `CsBlock`, the args and outputs are transposed a block of rows at
/// a time, reading and writing each lane's slice in order, so the gather and
/// the scatter stay in cache however many lanes there are.
fn run_portfolio(state: &mut Portfolio, args: &[&[f64]], mine: &mut [Vec<f64>], tile: &Tile) {
    const B: usize = PORTFOLIO_BLOCK_ROWS;
    let (steps, off) = (tile.steps, &tile.off[..]);
    let (n, n_args, n_out) = (state.lanes(), portfolio::N_ARGS, portfolio::N_OUT);
    let mut cursor: Vec<usize> = off[..n].to_vec();
    // a block's cells, lane-major: cell (l, rr) at l * B + rr; arg a at (a * n + l) * B + rr, output m likewise
    let mut pos = vec![ABSENT; n * B];
    let mut block_args = vec![NAN; n_args * n * B];
    let mut block_out = vec![NAN; n_out * n * B];
    let mut present = vec![false; n];
    let mut row_args = vec![NAN; n_args * n];
    let mut out = vec![NAN; n * n_out];
    let mut overflow = Overflow::default(); // nothing overflows without ticks (phase 3)
    let mut r0 = tile.r0;
    while r0 < tile.r1 {
        let r1 = (r0 + B).min(tile.r1);
        pos.fill(ABSENT);
        // gather: lane by lane, reading each lane's next rows in order
        for l in 0..n {
            let mut k = cursor[l];
            while k < off[l + 1] && steps[k] < r1 {
                let r = steps[k];
                if tile.present(k) {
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
            portfolio_row(state, &present, &row_args, &mut out, &mut overflow, r0 + rr);
            for l in 0..n {
                if present[l] {
                    for m in 0..n_out {
                        block_out[(m * n + l) * B + rr] = out[l * n_out + m];
                    }
                }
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

/// Rows per block of the portfolio's batch schedule (`run_portfolio`).
const PORTFOLIO_BLOCK_ROWS: usize = 16;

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

    /// Node `c` over the tile's grid rows: `args` are its gathered argument
    /// columns (lane after lane, at the tile's steps), `mine` its output
    /// column in the same layout. `held` is a `cs_account`'s latest non-NaN
    /// value of each lane, carried from tile to tile (NaN before the first).
    fn run(&mut self, c: &Cs, args: (&[f64], Option<&[f64]>, Option<&[f64]>), mine: &mut [f64], tile: &Tile,
           held: &mut [f64], scratch: &mut Scratch) {
        let (x, by, among) = args;
        let (steps, off) = (tile.steps, &tile.off[..]);
        let other_row = planted(Bug::CsReadsOtherRow);
        let n = self.n;
        let account = match c.op {
            CsOp::Account { n, sleeve } => Some((n, f64::from_bits(sleeve))),
            _ => None,
        };
        let mut cursor: Vec<usize> = off[..n].to_vec();
        let mut r0 = tile.r0;
        while r0 < tile.r1 {
            let r1 = (r0 + BLOCK_ROWS).min(tile.r1);
            self.pos.fill(ABSENT);
            // gather: lane by lane, reading each lane's next rows in order
            for l in 0..n {
                let base = l * BLOCK_ROWS;
                let mut k = cursor[l];
                while k < off[l + 1] && steps[k] < r1 {
                    let r = steps[k];
                    if tile.present(k) {
                        let b = base + r - r0;
                        // the planted bug reads the lane's previous step (another timestamp's value)
                        self.x[b] = x[if other_row && k > off[l] { k - 1 } else { k }];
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
        self.args.resize(portfolio::N_ARGS * n, NAN);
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
                Op::Cs(c) => Some((i, Cross::Cs(*c))),
                Op::Portfolio(p) => {
                    Some((i, Cross::Portfolio(Box::new(LivePortfolio { state: (**p).clone(), args: Vec::new(),
                                                                       out: Vec::new() }))))
                }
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
        for v in [&mut self.scratch.x, &mut self.scratch.by, &mut self.scratch.among, &mut self.scratch.out] {
            v.reserve(more);
        }
        self.scratch.present.reserve(more);
        self.scratch.members.reserve(more);
        for (_, c) in &mut self.cross {
            if let Cross::Portfolio(p) = c {
                p.state.reserve(n);
                p.args.reserve(portfolio::N_ARGS * more);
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
                Some((_, Cross::Cs(c))) => *c,
                Some((_, Cross::Portfolio(p))) => {
                    let n = self.lanes.len(); // the portfolio has as many lanes (`add_lane`)
                    for (l, lane) in self.lanes.iter().enumerate() {
                        for (a, &src) in p.state.args.iter().enumerate() {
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

    /// The first portfolio node's order for the next open, per lane, into
    /// `out` (one entry per lane): see `Portfolio::next_order`. False, and
    /// nothing written, for a program without a portfolio.
    pub fn portfolio_orders(&self, out: &mut [f64]) -> bool {
        for (_, c) in &self.cross {
            if let Cross::Portfolio(p) = c {
                for (j, o) in out.iter_mut().enumerate() {
                    *o = p.state.next_order(j);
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

    /// Node `node` of lane `lane` after the last row (NaN where the lane was absent is the caller's job).
    #[inline]
    pub fn value(&self, lane: usize, node: usize) -> f64 {
        self.lanes[lane].vals[node]
    }
}
