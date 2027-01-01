//! A long panel's memory grows with its cells, not timestamps x instruments (LUC-57).
//!
//! This test binary installs a global allocator that tracks the bytes in use
//! and their peak, per thread, armed only around the call under test. The
//! same cells are spread over a grid of T rows and then of 2T and 8T rows:
//! the peak of a run through `Program::backtest_panel_long` (its columns, its
//! output and the engine's buffers) must stay (almost) the same, while a run
//! through the dense `Program::backtest_panel` grows with the grid.

// Not in the published crate, so not bound by its `rust-version` (Cargo.toml).
#![allow(clippy::incompatible_msrv)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::Path;

use weir_signals::Program;

struct Tracking;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static IN_USE: Cell<isize> = const { Cell::new(0) };
    static PEAK: Cell<isize> = const { Cell::new(0) };
}

fn track(delta: isize) {
    // `try_with`: thread-locals may already be gone while a thread exits
    if ARMED.try_with(Cell::get).unwrap_or(false) {
        let now = IN_USE.with(|c| {
            c.set(c.get() + delta);
            c.get()
        });
        PEAK.with(|p| p.set(p.get().max(now)));
    }
}

unsafe impl GlobalAlloc for Tracking {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        track(layout.size() as isize);
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        track(layout.size() as isize);
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        track(-(layout.size() as isize));
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        track(new_size as isize - layout.size() as isize);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Tracking = Tracking;

/// The peak of the bytes `f` allocates beyond what it started with.
fn peak_of(f: impl FnOnce()) -> isize {
    IN_USE.with(|c| c.set(0));
    PEAK.with(|p| p.set(0));
    ARMED.with(|a| a.set(true));
    f();
    ARMED.with(|a| a.set(false));
    PEAK.with(Cell::get)
}

fn golden(name: &str) -> Program {
    Program::load(Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/golden").join(name)).unwrap()
}

/// `lanes` lanes of `per_lane` cells each, lane l's spread evenly over `rows`
/// grid rows from a staggered start, as timestamp-major cells: a clock for
/// timestamp inputs, 0 for `Bool` inputs (no delisting, no rebalance flag),
/// prices for the rest.
fn cells(p: &Program, lanes: usize, per_lane: usize, rows: usize) -> (Vec<usize>, Vec<usize>, Vec<Vec<f64>>) {
    let step = rows / (2 * per_lane);
    let mut at: Vec<(usize, usize)> = (0..lanes)
        .flat_map(|l| (0..per_lane).map(move |i| (l * (rows / 2) / lanes + i * step, l)))
        .collect();
    at.sort_unstable();
    let row: Vec<usize> = at.iter().map(|&(r, _)| r).collect();
    let lane: Vec<usize> = at.iter().map(|&(_, l)| l).collect();
    let cols = p
        .inputs()
        .iter()
        .enumerate()
        .map(|(c, spec)| {
            at.iter()
                .enumerate()
                .map(|(i, &(r, l))| match (spec.is_time(), spec.unit()) {
                    (true, _) => 1.7e15 + 6e7 * r as f64,
                    (_, "Bool") => 0.0,
                    _ => 100.0 + ((r * 7 + l * 13 + i) % 50) as f64 * 0.5 + c as f64 * 0.25,
                })
                .collect()
        })
        .collect();
    (row, lane, cols)
}

/// The peak of a long run, everything included: the cells' columns, rows and
/// lanes, the output, and the engine's own buffers.
fn long_peak(p: &Program, lanes: usize, per_lane: usize, rows: usize) -> isize {
    peak_of(|| {
        let (row, lane, cols) = cells(p, lanes, per_lane, rows);
        let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        let mut out = vec![0.0; p.outputs().len() * row.len()];
        p.backtest_panel_long(&refs, &row, &lane, lanes, rows, &mut out).unwrap();
    })
}

/// The same for the dense grid: its input grids, presence mask and output.
fn dense_peak(p: &Program, lanes: usize, per_lane: usize, rows: usize) -> isize {
    peak_of(|| {
        let (row, lane, cols) = cells(p, lanes, per_lane, rows);
        let mut grids = vec![vec![f64::NAN; lanes * rows]; cols.len()];
        let mut presence = vec![false; lanes * rows];
        for (i, (&r, &l)) in row.iter().zip(&lane).enumerate() {
            presence[l * rows + r] = true;
            for (g, c) in grids.iter_mut().zip(&cols) {
                g[l * rows + r] = c[i];
            }
        }
        drop(cols);
        let refs: Vec<&[f64]> = grids.iter().map(Vec::as_slice).collect();
        let mut out = vec![0.0; p.outputs().len() * lanes * rows];
        p.backtest_panel(&refs, &presence, lanes, rows, &mut out).unwrap();
    })
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn a_long_panels_memory_grows_with_its_cells_not_the_grid() {
    let (lanes, per_lane, rows) = (40, 500, 4_000);
    for name in ["v8_panel_strategy.weir-ir", "v7_panel_cs.weir-ir", "v9_portfolio.weir-ir"] {
        let p = golden(name);
        let base = long_peak(&p, lanes, per_lane, rows);
        let twice = long_peak(&p, lanes, per_lane, 2 * rows);
        let eight = long_peak(&p, lanes, per_lane, 8 * rows);
        assert!(base > 0);
        // the same cells over twice and eight times the rows: no more than a few percent more
        assert!((twice as f64) < 1.05 * base as f64, "{name}: {base} bytes, then {twice} over twice the rows");
        assert!((eight as f64) < 1.10 * base as f64, "{name}: {base} bytes, then {eight} over eight times the rows");
        // doubling the cells (twice the lanes) about doubles it
        let more = long_peak(&p, 2 * lanes, per_lane, rows);
        assert!((more as f64) > 1.6 * base as f64, "{name}: {base} bytes, then {more} with twice the cells");
        // the dense grid grows with the rows: twice the rows, nearly twice the memory
        let (d1, d2) = (dense_peak(&p, lanes, per_lane, rows), dense_peak(&p, lanes, per_lane, 2 * rows));
        assert!((d2 as f64) > 1.8 * d1 as f64, "{name}: dense {d1} bytes, then {d2} over twice the rows");
        assert!(d1 > 2 * base, "{name}: dense {d1} bytes, long {base}");
    }
}

/// The peak of a panel run given in chunks of `step` grid rows (design 0032): a chunk's cells and output, the lanes'
/// state and the engine's buffers. The whole panel's columns are made outside it.
fn chunked_peak(p: &Program, d: &(Vec<usize>, Vec<usize>, Vec<Vec<f64>>), lanes: usize, rows: usize, step: usize)
                -> isize {
    let (row, lane, cols) = d;
    peak_of(|| {
        let mut run = p.panel_batch_run(lanes);
        for r0 in (0..rows).step_by(step) {
            let r1 = (r0 + step).min(rows);
            let (a, b) = (row.partition_point(|&r| r < r0), row.partition_point(|&r| r < r1));
            let at: Vec<usize> = row[a..b].iter().map(|r| r - r0).collect();
            let refs: Vec<&[f64]> = cols.iter().map(|c| &c[a..b]).collect();
            let mut out = vec![0.0; p.outputs().len() * (b - a)];
            run.run(&refs, &at, &lane[a..b], r1 - r0, &mut out).unwrap();
        }
    })
}

/// Design 0032, §5: a run in chunks holds one chunk, however many there are.
#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn a_chunked_runs_memory_does_not_grow_with_the_number_of_chunks() {
    let (lanes, rows, step) = (40, 1_000, 200);
    for name in ["v8_panel_strategy.weir-ir", "v7_panel_cs.weir-ir", "v9_portfolio.weir-ir"] {
        let p = golden(name);
        // every lane on every other row, so each chunk holds the same number of cells
        let few = cells(&p, lanes, rows / 4, rows);
        let many = cells(&p, lanes, 10 * rows / 4, 10 * rows);
        let (five, fifty) = (chunked_peak(&p, &few, lanes, rows, step), chunked_peak(&p, &many, lanes, 10 * rows, step));
        assert!(five > 0);
        assert!((fifty as f64) < 1.10 * five as f64, "{name}: {five} bytes over 5 chunks, {fifty} over 50");
        let whole = chunked_peak(&p, &many, lanes, 10 * rows, 10 * rows);
        assert!(whole > 4 * fifty, "{name}: {fifty} bytes in chunks, {whole} in one call");
    }
}
