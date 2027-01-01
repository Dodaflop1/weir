//! Panels (design 0004, §5): the guarantees on random panels, the golden
//! panels written by Python's reference engine, rejected calls, and the
//! planted bugs, each of which these checks must catch.
//!
//! The checks:
//!
//! - **goldens**: `tests/golden/*.panel-golden`, the Python engine's bits on
//!   panels with listings, delistings, gaps, ties, NaNs, groups, a filter and
//!   an order-sensitive sum, through both schedules (Rust == Python);
//! - **schedules**: the batch schedule equals the row schedule fed one
//!   cross-section at a time, lanes added as they list (backtest == live);
//! - **single instrument** (D2): a program without `cs_*` ops gives each lane
//!   what `Program::backtest` gives on that lane's own rows, and a `cs_*`
//!   program on one always-present lane equals the single-instrument run;
//! - **panel strategies** (phase 5): each lane's broker is the strategy run
//!   alone on that instrument's rows with its sleeve, the account outputs are
//!   the sleeves' latest values summed in lane order, and both schedules
//!   agree on random OHLC panels with gaps, listings and delistings;
//! - **the long layout** (LUC-57): `backtest_panel_long` on a panel's
//!   present cells, timestamp-major with the lanes of each row shuffled,
//!   gives every cell the bits `backtest_panel` gives it on the grid.

use std::path::{Path, PathBuf};

use crate::cs::{plant, Bug};
use crate::{PanelStream, Program, TickError};

pub(crate) fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("tests").join("golden")
}

/// Bitwise equality, NaNs included: every output NaN is the same NaN (LUC-137).
pub(crate) fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

/// A panel: `cols[c][l * rows + r]`, `presence[l * rows + r]`.
#[derive(Clone, Debug)]
pub(crate) struct Panel {
    pub lanes: usize,
    pub rows: usize,
    pub cols: Vec<Vec<f64>>,
    pub presence: Vec<bool>,
}

/// The expected outputs of each present cell: `(row, lane, outputs)`.
type Cells = Vec<(usize, usize, Vec<f64>)>;

/// A golden panel and the expected outputs of each present cell.
pub(crate) fn read_golden(name: &str) -> (Program, Panel, Cells) {
    let dir = golden_dir();
    let program = Program::load(dir.join(format!("{name}.weir-ir"))).unwrap();
    let text = std::fs::read_to_string(dir.join(format!("{name}.panel-golden"))).unwrap();
    let hex = |s: &str| f64::from_bits(u64::from_str_radix(s, 16).unwrap());
    let mut lines = text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty());
    let head: Vec<usize> = lines.next().unwrap().split_whitespace().skip(1).step_by(2).map(|v| v.parse().unwrap()).collect();
    let (lanes, rows) = (head[0], head[1]);
    let n_in = program.inputs().len();
    let mut p = Panel { lanes, rows, cols: vec![vec![f64::NAN; lanes * rows]; n_in], presence: vec![false; lanes * rows] };
    let mut cells = Vec::new();
    for line in lines {
        let (at, rest) = line.split_once(':').unwrap();
        let at: Vec<usize> = at.split_whitespace().map(|v| v.parse().unwrap()).collect();
        let (ins, outs) = rest.split_once("->").unwrap();
        for (c, v) in p.cols.iter_mut().zip(ins.split_whitespace()) {
            c[at[1] * rows + at[0]] = hex(v);
        }
        p.presence[at[1] * rows + at[0]] = true;
        cells.push((at[0], at[1], outs.split_whitespace().map(hex).collect()));
    }
    (program, p, cells)
}

pub(crate) const GOLDENS: [&str; 16] = ["v7_panel_cs", "v7_panel_ticked", "v8_panel_strategy", "v9_portfolio", "v10_panel_reverse",
                             "v9_portfolio_lots", "v11_portfolio_ticks", "v15_capacity_panel", "v16_margin_panel",
                             "v19_entry_orders_panel", "v21_percent_costs_panel", "v22_trade_management_panel",
                             "v29_sizing_panel", "v30_trade_state_panel", "v31_scaling_panel",
                             "v32_panel_cs_research"];
/// Panel goldens whose timetables cover only their own dates (design 0039, phase 2): checked by `check_goldens`,
/// but not run on the random panels the others are (whose rows would fall outside those timetables).
pub(crate) const DATED_GOLDENS: [&str; 1] = ["v23_cost_series_panel"];

/// The batch schedule: (k, lanes, rows) outputs.
pub(crate) fn batch(p: &Program, d: &Panel) -> Vec<f64> {
    let refs: Vec<&[f64]> = d.cols.iter().map(Vec::as_slice).collect();
    let mut out = vec![0.0; p.outputs().len() * d.lanes * d.rows];
    p.backtest_panel(&refs, &d.presence, d.lanes, d.rows, &mut out).unwrap();
    out
}

/// A panel's present cells in the long layout, timestamp-major: `(row, lane,
/// columns)`. An odd `seed` shuffles the lanes within each row (any order is
/// allowed there); an even one keeps them in lane order.
pub(crate) fn long_cells(d: &Panel, seed: u64) -> (Vec<usize>, Vec<usize>, Vec<Vec<f64>>) {
    let (n, t) = (d.lanes, d.rows);
    let mut rng = Rng(seed.wrapping_mul(0x2545_f491_4f6c_dd1d) | 1);
    let (mut row, mut lane) = (Vec::new(), Vec::new());
    for r in 0..t {
        let mut here: Vec<usize> = (0..n).filter(|&l| d.presence[l * t + r]).collect();
        if seed % 2 == 1 {
            for i in (1..here.len()).rev() {
                here.swap(i, rng.below(i as u64 + 1) as usize);
            }
        }
        for l in here {
            row.push(r);
            lane.push(l);
        }
    }
    let cols = d.cols.iter().map(|c| row.iter().zip(&lane).map(|(&r, &l)| c[l * t + r]).collect()).collect();
    (row, lane, cols)
}

/// The batch schedule on the long layout (`long_cells`), laid back onto
/// `batch`'s (k, lanes, rows) layout with NaN where absent.
pub(crate) fn batch_long(p: &Program, d: &Panel, seed: u64) -> Vec<f64> {
    let (n, t, k) = (d.lanes, d.rows, p.outputs().len());
    let (row, lane, cols) = long_cells(d, seed);
    let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
    let cells = row.len();
    let mut out = vec![0.0; k * cells];
    p.backtest_panel_long(&refs, &row, &lane, n, t, &mut out).unwrap();
    let mut dense = vec![f64::NAN; k * n * t];
    for j in 0..k {
        for i in 0..cells {
            dense[(j * n + lane[i]) * t + row[i]] = out[j * cells + i];
        }
    }
    dense
}

/// Where the long layout differs from the dense grid, if anywhere: every
/// output of every cell, bit for bit, and the overflow reports.
pub(crate) fn long_mismatch(p: &Program, d: &Panel, seed: u64) -> Option<String> {
    let (n, t) = (d.lanes, d.rows);
    let refs: Vec<&[f64]> = d.cols.iter().map(Vec::as_slice).collect();
    let mut dense = vec![0.0; p.outputs().len() * n * t];
    let a = p.backtest_panel(&refs, &d.presence, n, t, &mut dense).unwrap();
    let long = batch_long(p, d, seed);
    if let Some(i) = dense.iter().zip(&long).position(|(x, y)| !same(*x, *y)) {
        let (j, l, r) = (i / (n * t), i / t % n, i % t);
        return Some(format!("seed {seed}: output {j}, lane {l}, row {r}: {} (dense) != {} (long)", dense[i], long[i]));
    }
    let (row, lane, cols) = long_cells(d, seed);
    let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
    let mut out = vec![0.0; p.outputs().len() * row.len()];
    let b = p.backtest_panel_long(&refs, &row, &lane, n, t, &mut out).unwrap();
    (a != b).then(|| format!("seed {seed}: overflows {a:?} (dense) != {b:?} (long)"))
}

/// The row schedule, one cross-section per row, a lane added when it first
/// appears: the same layout as `batch`.
pub(crate) fn live(p: &Program, d: &Panel) -> Vec<f64> {
    let (n, t, k) = (d.lanes, d.rows, p.outputs().len());
    let mut out = vec![f64::NAN; k * n * t];
    let mut s: PanelStream = p.panel_stream();
    let mut lanes = 0;
    for r in 0..t {
        if let Some(l) = (0..n).rev().find(|&l| d.presence[l * t + r]) {
            lanes = lanes.max(l + 1);
        }
        let values: Vec<f64> = (0..lanes).flat_map(|l| d.cols.iter().map(move |c| c[l * t + r])).collect();
        let presence: Vec<bool> = (0..lanes).map(|l| d.presence[l * t + r]).collect();
        let mut row = vec![0.0; lanes * k];
        s.update(&values, &presence, &mut row).unwrap();
        for l in 0..lanes {
            for j in 0..k {
                out[(j * n + l) * t + r] = row[l * k + j];
            }
        }
    }
    out
}

/// Where `got` (k, lanes, rows) differs from the golden cells, if anywhere.
pub(crate) fn golden_mismatch(name: &str, d: &Panel, cells: &[(usize, usize, Vec<f64>)], got: &[f64]) -> Option<String> {
    let (n, t) = (d.lanes, d.rows);
    for (r, l, want) in cells {
        for (j, &w) in want.iter().enumerate() {
            let g = got[(j * n + l) * t + r];
            if !same(g, w) {
                return Some(format!("{name}: output {j} at row {r}, lane {l}: {g} != {w}"));
            }
        }
    }
    None
}

/// Every golden panel through both schedules, and the batch schedule on
/// both layouts: the first mismatch, if any.
pub(crate) fn check_goldens() -> Option<String> {
    for name in GOLDENS.iter().chain(&DATED_GOLDENS) {
        let (p, d, cells) = read_golden(name);
        if let Some(m) = golden_mismatch(name, &d, &cells, &batch(&p, &d)) {
            return Some(format!("backtest: {m}"));
        }
        if let Some(m) = golden_mismatch(name, &d, &cells, &batch_long(&p, &d, 1)) {
            return Some(format!("backtest_panel_long: {m}"));
        }
        if let Some(m) = golden_mismatch(name, &d, &cells, &live(&p, &d)) {
            return Some(format!("live: {m}"));
        }
    }
    None
}

// --------------------------------------------------------------- random panels

pub(crate) struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A random panel for `p`: 1 to 12 lanes that list and delist at random rows,
/// miss bars, hold NaNs and (half the time) coarse values with many ties.
/// Inputs whose declared unit is `Category` get small codes, `Bool` 0 / 1,
/// timestamps (`is_time`) a per-row clock; ticked inputs whole tick counts.
fn random_panel(p: &Program, seed: u64) -> Panel {
    random_panel_of(p, seed, false)
}

/// `random_panel`, with whole numbers in every value input when `ints` (for
/// IR 5 fixed-point programs, whose inputs declare no tick).
pub(crate) fn random_panel_of(p: &Program, seed: u64, ints: bool) -> Panel {
    let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let lanes = 1 + rng.below(12) as usize;
    let rows = [0, 1, 5, 40, 90][rng.below(5) as usize];
    let coarse = rng.below(2) == 0;
    let mut presence = vec![false; lanes * rows];
    for l in 0..lanes {
        let (mut a, mut b) = (rng.below(rows as u64 + 1) as usize, rng.below(rows as u64 + 1) as usize);
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        if rng.below(3) == 0 {
            a = 0;
        }
        if rng.below(3) == 0 {
            b = rows;
        }
        let gaps = [0, 10, 40][rng.below(3) as usize];
        for r in a..b {
            presence[l * rows + r] = rng.below(100) >= gaps;
        }
    }
    let clock: Vec<f64> = (0..rows).map(|r| 1.7e15 + 6e7 * r as f64).collect();
    let cols = p
        .inputs()
        .iter()
        .map(|spec| {
            (0..lanes * rows)
                .map(|cell| {
                    let r = cell % rows;
                    if spec.is_time() {
                        return clock[r];
                    }
                    if rng.below(100) < 6 {
                        return f64::NAN;
                    }
                    match spec.unit() {
                        "Category" => rng.below(3) as f64,
                        "Bool" => (rng.below(10) < 7) as u8 as f64,
                        _ if spec.tick().is_some() || ints => rng.below(80) as f64 + 400.0,
                        _ if coarse => (rng.below(9) as f64 - 4.0) * 0.5,
                        _ => (rng.unit() - 0.5) * 10f64.powi(rng.below(6) as i32 - 2),
                    }
                })
                .collect()
        })
        .collect();
    Panel { lanes, rows, cols, presence }
}

pub(crate) fn assert_same(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(same(*x, *y), "{what}: element {i}: {x} != {y}");
    }
}

/// `cs` programs written by Python's compiler (each a `signal.save()` body):
/// the goldens' programs, and two with a scan and a cs op inside a where.
pub(crate) fn cs_programs() -> Vec<Program> {
    let mut v: Vec<Program> = GOLDENS.iter().map(|n| read_golden(n).0).collect();
    // {"x": cs_zscore(scan(0, lambda p: p * 0.5 + a)), "y": where(cs_top(a, 2, by=s), cs_count(a), -a)}
    // over (a: Ratio, s: Category)
    v.push(Program::from_ir("weir-ir 7\nsignal s\ninput 0 a Ratio\ninput 1 s Category\noutput 0 x Ratio\n\
        output 1 y Ratio\ninputs 2\nlanes 1\nnodes 13\ninput 0 1 0.0\ninput 0 1 1.0\nscan 1 0 1 0.0\n{\n\
        input 0 1 0.0\ninput 0 1 1.0\nconst 0 1 0.5\nmul 2 0 2 0\nadd 2 3 1 0\nyield 1 4\n}\nconst 0 1 nan\n\
        cs_zscore 3 2 3 3 1 1.0\ncs_top 3 0 1 3 1 2.0\ncs_count 3 0 3 3 0\nneg 1 0 0\nwhere 3 5 6 7 0\n\
        rsum 1 4 1 2.0\nrmax 1 8 1 3.0\nsub 2 9 10 0\noutputs 2 11 8\n").unwrap());
    v
}

/// Programs without `cs` ops (for D2): a mix of stateful kernels (input 2
/// of `RICH` is the time windows' timestamp), and fixed point.
pub(crate) fn plain_programs() -> Vec<(Program, bool)> {
    vec![(Program::from_ir(crate::tests::RICH).unwrap().with_time_inputs(&[2]).unwrap(), false),
         (Program::from_ir(crate::tests::TICKED).unwrap(), true)]
}

#[test]
#[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
fn goldens_reproduce_the_python_engine() {
    assert_eq!(check_goldens(), None);
}

#[test]
#[cfg_attr(miri, ignore = "random programs: over 2 minutes under Miri")]
fn batch_equals_live_on_random_panels() {
    let programs = cs_programs().into_iter().map(|p| (p, false)).chain(plain_programs());
    for (i, (p, ints)) in programs.enumerate() {
        for seed in 0..40 {
            let d = random_panel_of(&p, seed * 31 + i as u64, ints);
            assert_same(&batch(&p, &d), &live(&p, &d), &format!("program {i}, seed {seed}"));
        }
    }
}

/// D2: on a panel, a program without `cs` ops gives each lane exactly what it
/// gives on that lane's present rows alone.
fn single_instrument_mismatch(p: &Program, d: &Panel) -> Option<String> {
    let (n, t, k) = (d.lanes, d.rows, p.outputs().len());
    let got = batch(p, d);
    for l in 0..n {
        let rows: Vec<usize> = (0..t).filter(|&r| d.presence[l * t + r]).collect();
        let cols: Vec<Vec<f64>> = d.cols.iter().map(|c| rows.iter().map(|&r| c[l * t + r]).collect()).collect();
        let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        let mut alone = vec![0.0; k * rows.len()];
        p.backtest(&refs, &mut alone).unwrap();
        for j in 0..k {
            for (m, &r) in rows.iter().enumerate() {
                let (g, a) = (got[(j * n + l) * t + r], alone[j * rows.len() + m]);
                if !same(g, a) {
                    return Some(format!("lane {l}, output {j}, row {r}: {g} != {a}"));
                }
            }
        }
    }
    None
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn a_lane_without_cs_ops_is_the_instrument_alone() {
    for (p, ints) in plain_programs() {
        for seed in 0..40 {
            let d = random_panel_of(&p, 1000 + seed, ints);
            assert_eq!(single_instrument_mismatch(&p, &d), None, "seed {seed}");
        }
    }
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn one_lane_always_present_is_the_single_instrument_run() {
    for p in cs_programs() {
        for seed in 0..20 {
            let mut d = random_panel(&p, 2000 + seed);
            let t = d.rows;
            d.lanes = 1;
            d.presence = vec![true; t];
            for c in &mut d.cols {
                c.truncate(t);
            }
            let refs: Vec<&[f64]> = d.cols.iter().map(Vec::as_slice).collect();
            let mut single = vec![0.0; p.outputs().len() * t];
            p.backtest(&refs, &mut single).unwrap();
            assert_same(&batch(&p, &d), &single, "backtest");
            assert_same(&live(&p, &d), &single, "live");
        }
    }
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn absent_cells_are_nan_and_their_values_ignored() {
    for p in cs_programs() {
        let d = random_panel(&p, 77);
        let mut noisy = d.clone();
        for c in &mut noisy.cols {
            for (cell, v) in c.iter_mut().enumerate() {
                if !d.presence[cell] {
                    *v = 1e300;
                }
            }
        }
        let (a, b) = (batch(&p, &d), batch(&p, &noisy));
        assert_same(&a, &b, "absent values");
        let cells = d.lanes * d.rows;
        for (i, v) in a.iter().enumerate() {
            if !d.presence[i % cells.max(1)] {
                assert!(v.is_nan());
            }
        }
    }
}

// -------------------------------------------------------------- rejected calls

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn panel_shapes_are_checked() {
    let p = cs_programs().pop().unwrap(); // two inputs, two outputs
    let p = &p;
    let col = [1.0; 6];
    let mut out = [0.0; 12];
    let run = |cols: &[&[f64]], presence: &[bool], out: &mut [f64]| p.backtest_panel(cols, presence, 3, 2, out);
    assert_eq!(run(&[&col], &[true; 6], &mut out), Err(TickError::InputCount { expected: 2, got: 1 }));
    assert_eq!(run(&[&col, &col[..5]], &[true; 6], &mut out),
               Err(TickError::ColumnLength { input: 1, expected: 6, got: 5 }));
    assert_eq!(run(&[&col, &col], &[true; 5], &mut out), Err(TickError::PresenceLength { expected: 6, got: 5 }));
    assert_eq!(run(&[&col, &col], &[true; 6], &mut out[..11]), Err(TickError::OutputCount { expected: 12, got: 11 }));
    assert!(run(&[&col, &col], &[true; 6], &mut out).is_ok());
    // no lanes, no rows
    assert!(p.backtest_panel(&[&[], &[]], &[], 0, 5, &mut []).is_ok());
}

/// `bad` must fail with `expected` and leave the stream exactly as it was.
fn assert_rejected(bad: impl FnOnce(&mut PanelStream) -> Result<(), TickError>, expected: TickError) {
    let (p, d, _) = read_golden("v7_panel_cs");
    let warm = |s: &mut PanelStream| {
        let (n, t, k) = (d.lanes, d.rows, p.outputs().len());
        for r in 0..t / 2 {
            let values: Vec<f64> = (0..n).flat_map(|l| d.cols.iter().map(move |c| c[l * t + r])).collect();
            let presence: Vec<bool> = (0..n).map(|l| d.presence[l * t + r]).collect();
            s.update(&values, &presence, &mut vec![0.0; n * k]).unwrap();
        }
    };
    let (mut s, mut fresh) = (p.panel_stream(), p.panel_stream());
    warm(&mut s);
    warm(&mut fresh);
    let before = format!("{s:?}");
    assert_eq!(bad(&mut s), Err(expected));
    assert_eq!(format!("{s:?}"), before);
    assert_eq!(format!("{fresh:?}"), before);
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn rejected_cross_sections_change_nothing() {
    // v7_panel_cs: inputs (a, s, f, t), 12 outputs, 8 lanes after warm-up; t is input 3.
    // Lane 0 is present on every row, so its last timestamp is that of row rows / 2 - 1.
    let (_, d, _) = read_golden("v7_panel_cs");
    let lane0_last = d.cols[3][d.rows / 2 - 1];
    let n = 8;
    let row = |t: f64| -> Vec<f64> { (0..n).flat_map(|_| [1.0, 0.0, 1.0, t]).collect() };
    let mut out = vec![0.0; n * 12];
    let later = row(2e15);
    assert_rejected(|s| s.update(&later[..8], &[true; 2], &mut out[..24]), TickError::LaneCount { lanes: 8, got: 2 });
    assert_rejected(|s| s.update(&later[..31], &[true; 8], &mut out), TickError::InputCount { expected: 32, got: 31 });
    assert_rejected(|s| s.update(&later, &[true; 8], &mut out[..95]), TickError::OutputCount { expected: 96, got: 95 });
    let mut back = later.clone();
    back[3] = lane0_last - 1.0; // lane 0's timestamp goes back
    assert_rejected(|s| s.update(&back, &[true; 8], &mut out),
                    TickError::LaneTimeWentBack { input: 3, lane: 0, row: None, last: lane0_last, got: lane0_last - 1.0 });
    let mut nan = later.clone();
    nan[4 * 2 + 3] = f64::NAN;
    assert_rejected(|s| s.update(&nan, &[true; 8], &mut out), TickError::LaneTimeIsNan { input: 3, lane: 2, row: None });
    // an absent lane's timestamp is not checked, and its outputs are NaN
    let mut absent = vec![true; 8];
    absent[2] = false;
    let (p, _, _) = read_golden("v7_panel_cs");
    let mut s = p.panel_stream();
    s.update(&later, &[true; 8], &mut out).unwrap();
    s.update(&nan, &absent, &mut out).unwrap();
    assert!(out[2 * 12..3 * 12].iter().all(|v| v.is_nan()));
}

#[test]
fn backtest_panel_checks_each_lanes_timestamps() {
    let (p, d, _) = read_golden("v7_panel_cs");
    let (n, t) = (d.lanes, d.rows);
    let mut bad = d.clone();
    let lane = 3;
    let rows: Vec<usize> = (0..t).filter(|&r| d.presence[lane * t + r]).collect();
    bad.cols[3][lane * t + rows[2]] = 0.0;
    let refs: Vec<&[f64]> = bad.cols.iter().map(Vec::as_slice).collect();
    let mut out = vec![0.0; p.outputs().len() * n * t];
    match p.backtest_panel(&refs, &bad.presence, n, t, &mut out) {
        Err(TickError::LaneTimeWentBack { input: 3, lane: 3, row: Some(r), got: 0.0, .. }) => assert_eq!(r, rows[2]),
        other => panic!("{other:?}"),
    }
    // an absent cell's timestamp is ignored
    let mut ok = d.clone();
    let absent = (0..t).find(|&r| !d.presence[lane * t + r]).unwrap();
    ok.cols[3][lane * t + absent] = f64::NAN;
    let refs: Vec<&[f64]> = ok.cols.iter().map(Vec::as_slice).collect();
    assert!(p.backtest_panel(&refs, &ok.presence, n, t, &mut out).is_ok());
}

/// A lane added after others have run gives exactly what a fresh
/// single-instrument stream gives on its rows.
#[test]
fn new_lanes_start_fresh() {
    let (p, _) = &plain_programs()[0];
    let (n_in, k) = (p.inputs().len(), p.outputs().len());
    let d = random_panel(p, 5);
    let mut s = p.panel_stream();
    let mut alone = p.stream();
    let mut out = vec![0.0; 2 * k];
    let mut single = vec![0.0; k];
    for r in 0..30 {
        let first = [r as f64 * 0.5, 1.0, r as f64];
        if r < 10 {
            s.update(&first, &[true], &mut out[..k]).unwrap();
            continue;
        }
        if r == 10 {
            assert_eq!(s.add_lane(), 1);
        }
        let second = [d.cols[0][r % d.cols[0].len().max(1)].max(-3.0), r as f64, r as f64];
        let values: Vec<f64> = first.iter().chain(&second).copied().collect();
        s.update(&values, &[true, true], &mut out).unwrap();
        alone.update_into(&second, &mut single).unwrap();
        assert_same(&out[k..], &single, &format!("row {r}"));
        assert_eq!(values.len(), 2 * n_in);
    }
    assert_eq!((s.lanes(), s.ticks()), (2, 30));
}

// ------------------------------------------------------------- planted bugs

/// With `bug` planted, `check` must report a failure; once reverted, it must pass.
pub(crate) fn assert_caught(bug: Bug, check: impl Fn() -> Option<String>) {
    assert_eq!(check(), None, "{bug:?}: fails before planting");
    plant(Some(bug));
    let caught = check();
    plant(None);
    assert!(caught.is_some(), "the planted bug {bug:?} went unnoticed");
    assert_eq!(check(), None, "{bug:?}: still failing after reverting");
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_absent_lane_stepped_with_nan_is_caught() {
    // both schedules step absent lanes, so they still agree with each other: the goldens catch it
    assert_caught(Bug::AbsentStepsNan, check_goldens);
    // and so does D2, on programs with no cs op at all
    assert_caught(Bug::AbsentStepsNan, || {
        plain_programs().iter().find_map(|(p, ints)| {
            (0..20).find_map(|s| single_instrument_mismatch(p, &random_panel_of(p, 1000 + s, *ints)))
        })
    });
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_reduction_in_value_order_is_caught() {
    assert_caught(Bug::ValueOrderSum, check_goldens);
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_ties_broken_by_value_are_caught() {
    assert_caught(Bug::TiesByValue, check_goldens);
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_absent_lanes_counted_are_caught() {
    assert_caught(Bug::AbsentCounted, check_goldens);
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_stale_new_lane_is_caught() {
    assert_caught(Bug::StaleNewLane, check_goldens);
    // only the live schedule adds lanes, so batch == live catches it too
    assert_caught(Bug::StaleNewLane, || {
        cs_programs().iter().find_map(|p| {
            (0..20).find_map(|s| {
                let d = random_panel(p, 3000 + s);
                let (a, b) = (batch(p, &d), live(p, &d));
                a.iter().zip(&b).position(|(x, y)| !same(*x, *y)).map(|i| format!("seed {s}, element {i}"))
            })
        })
    });
}

// ------------------------------------------------------- panel strategies

/// The golden panel strategy: inputs (open, high, low, close, _delist); the
/// broker's 15 outputs, then the account's equity (15) and cash (16).
pub(crate) fn strategy_program() -> Program {
    read_golden("v8_panel_strategy").0
}

const BROKER_OUT: usize = 15;
const ACCOUNT_EQUITY: usize = 15;
const N_SLEEVES: usize = 6;

/// A random OHLC panel for the strategy: up to 6 lanes listing and delisting
/// at random rows (a delisting row has `_delist` set), random gaps, random
/// walks with consistent bars, a few NaN opens.
pub(crate) fn strategy_panel(seed: u64) -> Panel {
    let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let lanes = 1 + rng.below(N_SLEEVES as u64) as usize;
    let rows = [1, 12, 50, 90][rng.below(4) as usize];
    let mut d = Panel { lanes, rows, cols: vec![vec![f64::NAN; lanes * rows]; 5], presence: vec![false; lanes * rows] };
    for l in 0..lanes {
        let a = if rng.below(2) == 0 { 0 } else { rng.below(rows as u64) as usize };
        let b = if rng.below(2) == 0 { rows } else { a + 1 + rng.below((rows - a) as u64) as usize };
        let gaps = [0, 10, 30][rng.below(3) as usize];
        let mut px = 20.0 + 80.0 * rng.unit();
        let mut last = None;
        for r in a..b {
            px = (px + (rng.unit() - 0.5) * 3.0).max(1.0);
            if r != a && rng.below(100) < gaps {
                continue;
            }
            let cell = l * rows + r;
            let c = px;
            let o = if rng.below(100) < 3 { f64::NAN } else { c + (rng.unit() - 0.5) * 2.0 };
            let (hi, lo) = (o.max(c), o.min(c));
            d.cols[0][cell] = o;
            d.cols[1][cell] = if o.is_nan() { c } else { hi } + rng.unit();
            d.cols[2][cell] = if o.is_nan() { c } else { lo } - rng.unit();
            d.cols[3][cell] = c;
            d.cols[4][cell] = 0.0;
            d.presence[cell] = true;
            last = Some(r);
        }
        if let Some(r) = last {
            if r + 1 < rows {
                d.cols[4][l * rows + r] = 1.0; // the instrument delists on its last row
            }
        }
    }
    d
}

/// Each lane's broker outputs equal the strategy run alone on that lane's rows.
fn sleeve_mismatch(p: &Program, d: &Panel) -> Option<String> {
    let (n, t, k) = (d.lanes, d.rows, p.outputs().len());
    let got = batch(p, d);
    for l in 0..n {
        let rows: Vec<usize> = (0..t).filter(|&r| d.presence[l * t + r]).collect();
        let cols: Vec<Vec<f64>> = d.cols.iter().map(|c| rows.iter().map(|&r| c[l * t + r]).collect()).collect();
        let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        let mut alone = vec![0.0; k * rows.len()];
        p.backtest(&refs, &mut alone).unwrap();
        for j in 0..BROKER_OUT {
            for (m, &r) in rows.iter().enumerate() {
                let (g, a) = (got[(j * n + l) * t + r], alone[j * rows.len() + m]);
                if !same(g, a) {
                    return Some(format!("lane {l}, output {j}, row {r}: {g} != {a}"));
                }
            }
        }
    }
    None
}

/// The account outputs, recomputed from the lanes' own equity and cash: each
/// lane's latest non-NaN value, summed in lane order with Neumaier
/// compensation, plus a sleeve for each sleeve no lane holds yet.
fn account_mismatch(p: &Program, d: &Panel, sleeve: f64) -> Option<String> {
    let (n, t) = (d.lanes, d.rows);
    let got = batch(p, d);
    for (acct, src) in [(ACCOUNT_EQUITY, 3), (ACCOUNT_EQUITY + 1, 2)] {
        let mut held = vec![f64::NAN; n];
        for r in 0..t {
            for (l, h) in held.iter_mut().enumerate() {
                let v = got[(src * n + l) * t + r];
                if d.presence[l * t + r] && !v.is_nan() {
                    *h = v;
                }
            }
            let mut acc = crate::kernels::Neumaier::default();
            let mut m = 0;
            for &v in held.iter().filter(|v| !v.is_nan()) {
                acc.add(v);
                m += 1;
            }
            if N_SLEEVES > m {
                acc.add((N_SLEEVES - m) as f64 * sleeve);
            }
            for l in 0..n {
                let g = got[(acct * n + l) * t + r];
                let want = if d.presence[l * t + r] { acc.value() } else { f64::NAN };
                if !same(g, want) {
                    return Some(format!("output {acct}, row {r}, lane {l}: {g} != {want}"));
                }
            }
        }
    }
    None
}

fn strategy_schedules_mismatch(p: &Program, seeds: std::ops::Range<u64>) -> Option<String> {
    seeds.into_iter().find_map(|s| {
        let d = strategy_panel(s);
        let (a, b) = (batch(p, &d), live(p, &d));
        a.iter().zip(&b).position(|(x, y)| !same(*x, *y)).map(|i| format!("seed {s}, element {i}"))
    })
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn panel_strategy_backtest_equals_live() {
    assert_eq!(strategy_schedules_mismatch(&strategy_program(), 0..60), None);
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn each_sleeve_is_the_strategy_alone_on_its_instrument() {
    let p = strategy_program();
    for seed in 0..60 {
        assert_eq!(sleeve_mismatch(&p, &strategy_panel(seed)), None, "seed {seed}");
    }
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn the_account_is_the_sum_of_the_sleeves() {
    let p = strategy_program();
    let mut filled = 0;
    for seed in 0..60 {
        let d = strategy_panel(seed);
        assert_eq!(account_mismatch(&p, &d, 10_000.0), None, "seed {seed}");
        filled += usize::from(d.lanes < N_SLEEVES);
    }
    assert!(filled > 10); // most panels leave some sleeves to cash
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
pub(crate) fn strategy_panels_cover_delistings_gaps_and_pending_orders() {
    let p = strategy_program();
    let (mut delist_closes, mut gaps_pending) = (0, 0);
    for seed in 0..60 {
        let d = strategy_panel(seed);
        let out = batch(&p, &d);
        let (n, t) = (d.lanes, d.rows);
        for l in 0..n {
            let rows: Vec<usize> = (0..t).filter(|&r| d.presence[l * t + r]).collect();
            for w in rows.windows(2) {
                let pending = out[(8 * n + l) * t + w[0]];
                if w[1] > w[0] + 1 && pending != 0.0 && !pending.is_nan() {
                    gaps_pending += 1; // an entry waits across absent rows
                }
            }
            if let Some(&last) = rows.last() {
                if d.cols[4][l * t + last] == 1.0 && out[(6 * n + l) * t + last] == 5.0 {
                    delist_closes += 1;
                    assert_eq!(out[l * t + last], 0.0, "a delisted lane must be flat");
                }
            }
        }
    }
    assert!(delist_closes >= 3, "{delist_closes}");
    assert!(gaps_pending >= 3, "{gaps_pending}");
}

/// `cs_account` over an input, on a cross-section whose compensated sum
/// depends on the order of the terms (in lane order it is 2^106, smallest
/// first 2^106 + 2^54), so a sum in value order is caught.
fn account_order_mismatch() -> Option<String> {
    let p = Program::from_ir("weir-ir 8\nsignal acct\ninput 0 x Notional\noutput 0 total Notional\ninputs 1\n\
        lanes 1\nnodes 3\ninput 0 1 0.0\nconst 0 1 nan\ncs_account 3 0 1 1 2 6.0 1.5\noutput 2\n").unwrap();
    let values = [2f64.powi(106), 2f64.powi(53), 2f64.powi(-55), 2f64.powi(-60), 0.5, 1.0];
    let d = Panel { lanes: 6, rows: 1, cols: vec![values.to_vec()], presence: vec![true; 6] };
    let mut acc = crate::kernels::Neumaier::default();
    for v in values {
        acc.add(v);
    }
    let want = acc.value(); // six lanes fill the six sleeves: no remainder term
    [batch(&p, &d), live(&p, &d)].iter().find_map(|got| {
        got.iter().find(|g| !same(**g, want)).map(|g| format!("{g} != {want}"))
    })
}

#[test]
fn the_account_sums_in_lane_order() {
    assert_eq!(account_order_mismatch(), None);
}

#[test]
fn cs_account_needs_ir_8_and_its_parameters() {
    let ir = |v: u32, params: &str| {
        format!("weir-ir {v}\nsignal acct\ninput 0 x Notional\noutput 0 total Notional\ninputs 1\nlanes 1\nnodes 3\n\
                 input 0 1 0.0\nconst 0 1 nan\ncs_account 3 0 1 1 {params}\noutput 2\n")
    };
    assert!(Program::from_ir(&ir(8, "2 3.0 100.0")).is_ok());
    let err = |text: &str| Program::from_ir(text).unwrap_err().to_string();
    assert!(err(&ir(7, "2 3.0 100.0")).contains("needs IR 8"));
    assert!(err(&ir(8, "2 0.0 100.0")).contains("two parameters"));
    assert!(err(&ir(8, "2 2.5 100.0")).contains("two parameters"));
    assert!(err(&ir(8, "2 3.0 inf")).contains("two parameters"));
    assert!(err(&ir(8, "1 3.0")).contains("two parameters"));
    let with_by = ir(8, "2 3.0 100.0").replace("cs_account 3 0 1 1", "cs_account 3 0 0 1");
    assert!(err(&with_by).contains("no `by` or `among`"));
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_absent_broker_stepped_is_caught() {
    // only the live schedule steps the absent broker, so batch == live catches it (the golden panel
    // has no order pending across a gap, so it can't)
    assert_caught(Bug::AbsentBrokerStepped, || strategy_schedules_mismatch(&strategy_program(), 0..30));
}

#[test]
fn planted_sleeves_in_value_order_are_caught() {
    assert_caught(Bug::SleevesInValueOrder, account_order_mismatch);
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_stale_new_lane_is_caught_on_strategies() {
    // a lane that lists late must start with a fresh broker and its own sleeve
    assert_caught(Bug::StaleNewLane, || strategy_schedules_mismatch(&strategy_program(), 0..30));
}

// ------------------------------------------------------------ the long layout

/// Programs and panels of every kind: the goldens, `cs` programs and plain
/// programs on random panels, and panel strategies (delistings, gaps, NaN
/// bars) on random OHLC panels. The portfolio's are in `portfolio_tests.rs`.
fn long_layout_mismatch(seeds: std::ops::Range<u64>) -> Option<String> {
    for name in GOLDENS {
        let (p, d, _) = read_golden(name);
        for seed in 0..2 {
            if let Some(m) = long_mismatch(&p, &d, seed) {
                return Some(format!("{name}: {m}"));
            }
        }
    }
    let programs = cs_programs().into_iter().map(|p| (p, false)).chain(plain_programs());
    for (i, (p, ints)) in programs.enumerate() {
        for seed in seeds.clone() {
            let d = random_panel_of(&p, seed * 31 + i as u64, ints);
            if let Some(m) = long_mismatch(&p, &d, seed) {
                return Some(format!("program {i}: {m}"));
            }
        }
    }
    let p = strategy_program();
    seeds.clone().find_map(|seed| long_mismatch(&p, &strategy_panel(seed), seed).map(|m| format!("strategy: {m}")))
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn the_long_layout_equals_the_dense_grid() {
    assert_eq!(long_layout_mismatch(0..40), None);
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn backtest_panel_long_checks_its_cells() {
    let p = cs_programs().pop().unwrap(); // two inputs, two outputs
    let col = [1.0; 4];
    let mut out = [0.0; 8];
    let run = |cols: &[&[f64]], row: &[usize], lane: &[usize], out: &mut [f64]| {
        p.backtest_panel_long(cols, row, lane, 3, 2, out)
    };
    let (row, lane) = ([0, 0, 1, 1], [2, 0, 0, 1]);
    assert!(run(&[&col, &col], &row, &lane, &mut out).is_ok());
    assert_eq!(run(&[&col], &row, &lane, &mut out), Err(TickError::InputCount { expected: 2, got: 1 }));
    assert_eq!(run(&[&col, &col], &row, &lane[..3], &mut out), Err(TickError::CellsLength { expected: 4, got: 3 }));
    assert_eq!(run(&[&col, &col[..3]], &row, &lane, &mut out),
               Err(TickError::ColumnLength { input: 1, expected: 4, got: 3 }));
    assert_eq!(run(&[&col, &col], &row, &lane, &mut out[..7]), Err(TickError::OutputCount { expected: 8, got: 7 }));
    assert_eq!(run(&[&col, &col], &[0, 0, 2, 2], &lane, &mut out),
               Err(TickError::CellOutOfRange { cell: 2, row: 2, lane: 0, rows: 2, lanes: 3 }));
    assert_eq!(run(&[&col, &col], &row, &[2, 0, 3, 1], &mut out),
               Err(TickError::CellOutOfRange { cell: 2, row: 1, lane: 3, rows: 2, lanes: 3 }));
    assert_eq!(run(&[&col, &col], &[0, 1, 0, 1], &lane, &mut out),
               Err(TickError::CellsOutOfOrder { cell: 2, row: 0, previous: 1 }));
    assert_eq!(run(&[&col, &col], &row, &[2, 0, 0, 0], &mut out), Err(TickError::DuplicateCell { cell: 3, row: 1, lane: 0 }));
    let e = run(&[&col, &col], &[0, 1, 0, 1], &lane, &mut out).unwrap_err().to_string();
    assert!(e.contains("timestamp-major"), "{e}");
    // no cells, and rows with no cell
    assert!(p.backtest_panel_long(&[&[], &[]], &[], &[], 0, 5, &mut []).is_ok());
    assert!(p.backtest_panel_long(&[&col[..1], &col[..1]], &[4], &[0], 1, 5, &mut out[..2]).is_ok());
}

#[test]
fn backtest_panel_long_checks_each_lanes_timestamps_as_the_grid_does() {
    let (p, d, _) = read_golden("v7_panel_cs");
    let (n, t) = (d.lanes, d.rows);
    let long_err = |d: &Panel| {
        let (row, lane, cols) = long_cells(d, 1);
        let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        p.backtest_panel_long(&refs, &row, &lane, n, t, &mut vec![0.0; p.outputs().len() * row.len()]).err()
    };
    let dense_err = |d: &Panel| {
        let refs: Vec<&[f64]> = d.cols.iter().map(Vec::as_slice).collect();
        p.backtest_panel(&refs, &d.presence, n, t, &mut vec![0.0; p.outputs().len() * n * t]).err()
    };
    let mut bad = d.clone();
    for (lane, value) in [(5, 0.0), (3, 0.0), (6, f64::NAN)] {
        let rows: Vec<usize> = (0..t).filter(|&r| d.presence[lane * t + r]).collect();
        bad.cols[3][lane * t + rows[2]] = value;
        let e = dense_err(&bad);
        assert!(e.is_some());
        assert_eq!(long_err(&bad), e, "lane {lane}");
    }
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_off_by_one_lane_map_is_caught() {
    assert_caught(Bug::LongLaneOffByOne, || long_layout_mismatch(0..10));
    assert_caught(Bug::LongLaneOffByOne, check_goldens);
}

// ------------------------------------------- the long layout at every presence (LUC-71)

/// The presences the long layout is checked at: full and mostly present
/// panels (stocks, futures, a fixed coin list) and sparse ones.
pub(crate) const PRESENCES: [u64; 4] = [100, 92, 50, 15];

/// `d` with a value in every cell, so that any presence can be laid over
/// it: an absent cell takes its lane's previous present value (its first
/// one before that), and time inputs get one clock for every lane.
fn filled(p: &Program, d: &Panel) -> Panel {
    let (n, t) = (d.lanes, d.rows);
    let mut out = d.clone();
    for l in 0..n {
        let first = (0..t).find(|&r| d.presence[l * t + r]);
        for (c, col) in out.cols.iter_mut().enumerate() {
            let mut last = first.map(|r| d.cols[c][l * t + r]);
            for r in 0..t {
                let cell = l * t + r;
                if d.presence[cell] {
                    last = Some(d.cols[c][cell]);
                } else if let Some(v) = last {
                    col[cell] = v;
                }
            }
        }
    }
    for (c, spec) in p.inputs().iter().enumerate() {
        if spec.is_time() {
            for (cell, v) in out.cols[c].iter_mut().enumerate() {
                *v = 1.7e15 + 8.64e10 * (cell % t) as f64;
            }
        }
    }
    out
}

/// The delisting flags of input `delist`: set on each lane's last present
/// row, unless that is the panel's last row.
fn set_delistings(d: &mut Panel, delist: usize) {
    let (n, t) = (d.lanes, d.rows);
    for l in 0..n {
        let last = (0..t).rev().find(|&r| d.presence[l * t + r]);
        for r in 0..t {
            d.cols[delist][l * t + r] = if Some(r) == last && r + 1 < t { 1.0 } else { 0.0 };
        }
    }
}

/// `d` laid out at about `pct`% of its cells, like a daily panel with
/// listings and delistings: each lane present over one span of the rows,
/// placed at random, with 1% of its bars missing below 100%. `delist`, if
/// given, is the input holding the delisting flags.
pub(crate) fn at_presence(p: &Program, d: &Panel, pct: u64, seed: u64, delist: Option<usize>) -> Panel {
    let mut rng = Rng(seed.wrapping_mul(0x2545_f491_4f6c_dd1d) | 1);
    let mut out = filled(p, d);
    let (n, t) = (d.lanes, d.rows);
    let span = ((t as u64 * pct + 50) / 100).min(t as u64) as usize;
    for l in 0..n {
        let start = rng.below((t - span + 1) as u64) as usize;
        for r in 0..t {
            out.presence[l * t + r] = (start..start + span).contains(&r) && (pct == 100 || rng.below(100) != 0);
        }
    }
    if let Some(c) = delist {
        set_delistings(&mut out, c);
    }
    out
}

/// Where the long layout differs from the dense grid at any of `PRESENCES`:
/// `cs` programs, plain programs (every stateful kernel kind) and the panel
/// strategy. The portfolio's are in `portfolio_tests.rs`.
fn presence_mismatch(seeds: std::ops::Range<u64>) -> Option<String> {
    for pct in PRESENCES {
        let programs = cs_programs().into_iter().map(|p| (p, false)).chain(plain_programs());
        for (i, (p, ints)) in programs.enumerate() {
            for seed in seeds.clone() {
                let d = at_presence(&p, &random_panel_of(&p, seed * 31 + i as u64, ints), pct, seed, None);
                if let Some(m) = long_mismatch(&p, &d, seed) {
                    return Some(format!("{pct}% present, program {i}: {m}"));
                }
            }
        }
        let p = strategy_program();
        for seed in seeds.clone() {
            let d = at_presence(&p, &strategy_panel(seed), pct, seed, Some(4));
            if let Some(m) = long_mismatch(&p, &d, seed) {
                return Some(format!("{pct}% present, strategy: {m}"));
            }
        }
    }
    None
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn the_long_layout_equals_the_dense_grid_at_every_presence() {
    // the panels are what they say: every cell at 100%, about the share asked for below
    let p = strategy_program();
    let (mut cells, mut present) = ([0usize; 4], [0usize; 4]);
    for seed in 0..12 {
        for (j, pct) in PRESENCES.into_iter().enumerate() {
            let d = at_presence(&p, &strategy_panel(seed), pct, seed, Some(4));
            cells[j] += d.presence.len();
            present[j] += d.presence.iter().filter(|&&x| x).count();
        }
    }
    assert_eq!(present[0], cells[0]);
    for j in 1..4 {
        let share = 100.0 * present[j] as f64 / cells[j] as f64;
        assert!((share - PRESENCES[j] as f64).abs() < 6.0, "{}%: {share:.1}%", PRESENCES[j]);
    }
    assert_eq!(presence_mismatch(0..12), None);
}

/// A hand case: three lanes over 40 rows, every cell present but lane 1's
/// rows 12..25, a stretch in the middle of its history. Each program's
/// stateful kernels must pick up on row 25 where they left off on row 11.
pub(crate) fn gap_panel(p: &Program, d: &Panel, delist: Option<usize>) -> Panel {
    let mut d = filled(p, d);
    let t = d.rows;
    d.presence.iter_mut().for_each(|x| *x = true);
    for r in 12..25 {
        d.presence[t + r] = false;
    }
    if let Some(c) = delist {
        set_delistings(&mut d, c);
    }
    d
}

/// A random panel of `p` with at least 3 lanes and 40 rows, cut to exactly that.
fn panel_of_3x40(p: &Program, ints: bool) -> Panel {
    let d = (0..).map(|s| random_panel_of(p, 7000 + s, ints)).find(|d| d.lanes >= 3 && d.rows >= 40).unwrap();
    cut(&d, 3, 40)
}

pub(crate) fn cut(d: &Panel, lanes: usize, rows: usize) -> Panel {
    let t = d.rows;
    let pick = |c: &Vec<f64>| (0..lanes).flat_map(|l| (0..rows).map(move |r| l * t + r)).map(|i| c[i]).collect();
    Panel {
        lanes,
        rows,
        cols: d.cols.iter().map(pick).collect(),
        presence: (0..lanes).flat_map(|l| (0..rows).map(move |r| d.presence[l * t + r])).collect(),
    }
}

/// Where the hand case fails: dense != long, or (programs without `cs`
/// ops, and the strategy's brokers) a lane's results != that lane run alone.
fn gap_mismatch() -> Option<String> {
    for (i, p) in cs_programs().iter().enumerate() {
        let d = gap_panel(p, &panel_of_3x40(p, false), None);
        if let Some(m) = long_mismatch(p, &d, i as u64) {
            return Some(format!("cs program {i}: {m}"));
        }
    }
    for (i, (p, ints)) in plain_programs().iter().enumerate() {
        let d = gap_panel(p, &panel_of_3x40(p, *ints), None);
        if let Some(m) = long_mismatch(p, &d, i as u64).or_else(|| single_instrument_mismatch(p, &d)) {
            return Some(format!("plain program {i}: {m}"));
        }
    }
    let p = strategy_program();
    let base = (0..).map(strategy_panel).find(|d| d.lanes >= 3 && d.rows >= 40).unwrap();
    let d = gap_panel(&p, &cut(&base, 3, 40), Some(4));
    long_mismatch(&p, &d, 0).or_else(|| sleeve_mismatch(&p, &d)).map(|m| format!("strategy: {m}"))
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn a_lane_absent_mid_history_resumes_where_it_left_off() {
    assert_eq!(gap_mismatch(), None);
    // with absent lanes stepped on NaN (a planted bug), both layouts fill the same NaN at the same
    // steps, so they still agree with each other: the NaN fill is the dense grid's, node kind by node kind
    plant(Some(Bug::AbsentStepsNan));
    let both = cs_programs()
        .into_iter()
        .map(|p| (p, false))
        .chain(plain_programs())
        .enumerate()
        .find_map(|(i, (p, ints))| long_mismatch(&p, &gap_panel(&p, &panel_of_3x40(&p, ints), None), i as u64))
        .or_else(|| {
            let p = strategy_program();
            let base = (0..).map(strategy_panel).find(|d| d.lanes >= 3 && d.rows >= 40).unwrap();
            long_mismatch(&p, &gap_panel(&p, &cut(&base, 3, 40), Some(4)), 0)
        });
    plant(None);
    assert_eq!(both, None);
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_scatter_from_the_next_step_is_caught() {
    assert_caught(Bug::LongScatterNextStep, || long_layout_mismatch(0..10));
    assert_caught(Bug::LongScatterNextStep, || presence_mismatch(0..4));
    assert_caught(Bug::LongScatterNextStep, gap_mismatch);
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_cs_reading_another_row_is_caught() {
    // shared by both layouts, so they still agree with each other: the goldens (Rust == Python) catch it
    assert_caught(Bug::CsReadsOtherRow, check_goldens);
}

// ------------------------------- output selection on the long layout (design 0017, phase 5)

/// A random output selection for a program with `k` outputs: a subset in a
/// random order, the first output alone, the last alone, every output in
/// reverse, or a selection with an index repeated, chosen by `seed`.
pub(crate) fn random_selection(k: usize, seed: u64) -> Vec<usize> {
    let mut rng = Rng(seed.wrapping_mul(0xd134_2543_de82_ef95) | 1);
    match seed % 5 {
        0 => vec![0],
        1 => vec![k - 1],
        2 => (0..k).rev().collect(),
        3 => {
            let j = rng.below(k as u64) as usize;
            vec![j, rng.below(k as u64) as usize, j]
        }
        _ => {
            let mut all: Vec<usize> = (0..k).collect();
            for i in (1..k).rev() {
                all.swap(i, rng.below(i as u64 + 1) as usize);
            }
            all.truncate(1 + rng.below(k as u64) as usize);
            all
        }
    }
}

/// Where `backtest_panel_long_outputs` with `select` differs from the full
/// run, if anywhere: each selected column, bit for bit, against the same
/// output of `backtest_panel_long` on the same cells and of `backtest_panel`
/// on the dense grid, and the overflow reports.
pub(crate) fn selected_mismatch(p: &Program, d: &Panel, seed: u64, select: &[usize]) -> Option<String> {
    let (n, t, k) = (d.lanes, d.rows, p.outputs().len());
    let (row, lane, cols) = long_cells(d, seed);
    let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
    let cells = row.len();
    let mut full = vec![0.0; k * cells];
    let a = p.backtest_panel_long(&refs, &row, &lane, n, t, &mut full).unwrap();
    let mut got = vec![f64::NAN; select.len() * cells];
    let b = p.backtest_panel_long_outputs(&refs, &row, &lane, n, t, select, &mut got).unwrap();
    let dense = batch(p, d);
    for (m, &j) in select.iter().enumerate() {
        for i in 0..cells {
            let (x, y, z) = (got[m * cells + i], full[j * cells + i], dense[(j * n + lane[i]) * t + row[i]]);
            if !same(x, y) || !same(x, z) {
                return Some(format!("seed {seed}, outputs {select:?}: output {j} of cell {i} (lane {}, row {}): \
                                     {x} (selected) != {y} (long) / {z} (dense)", lane[i], row[i]));
            }
        }
    }
    (a != b).then(|| format!("seed {seed}, outputs {select:?}: overflows {a:?} (full) != {b:?} (selected)"))
}

/// Selections of every kind, on the goldens, the `cs` and plain programs on
/// random panels, and the panel strategy (sleeves, delistings, gaps) at
/// every presence. The portfolio's are in `portfolio_tests.rs`.
fn selection_mismatch(seeds: std::ops::Range<u64>) -> Option<String> {
    for name in GOLDENS {
        let (p, d, _) = read_golden(name);
        for seed in 0..10 {
            if let Some(m) = selected_mismatch(&p, &d, seed, &random_selection(p.outputs().len(), seed)) {
                return Some(format!("{name}: {m}"));
            }
        }
    }
    let programs = cs_programs().into_iter().map(|p| (p, false)).chain(plain_programs());
    for (i, (p, ints)) in programs.enumerate() {
        for seed in seeds.clone() {
            let d = random_panel_of(&p, seed * 31 + i as u64, ints);
            if let Some(m) = selected_mismatch(&p, &d, seed, &random_selection(p.outputs().len(), seed)) {
                return Some(format!("program {i}: {m}"));
            }
        }
    }
    let p = strategy_program();
    for pct in PRESENCES {
        for seed in seeds.clone() {
            let d = at_presence(&p, &strategy_panel(seed), pct, seed, Some(4));
            if let Some(m) = selected_mismatch(&p, &d, seed, &random_selection(p.outputs().len(), seed)) {
                return Some(format!("{pct}% present, strategy: {m}"));
            }
        }
    }
    None
}

/// What a sweep selects from a panel strategy (`weir.sweep`): the account's
/// equity and the trade columns, never the broker's own equity or position,
/// which `cs_account` reads.
fn sweep_selection_mismatch(seeds: std::ops::Range<u64>) -> Option<String> {
    let p = strategy_program();
    let names = ["account_equity", "entry_price", "exit_price", "exit_reason", "trade_pnl"];
    let select: Vec<usize> = names.iter().map(|n| p.output_index(n).unwrap()).collect();
    seeds.clone().find_map(|seed| {
        let d = at_presence(&p, &strategy_panel(seed), PRESENCES[seed as usize % 4], seed, Some(4));
        selected_mismatch(&p, &d, seed, &select)
    })
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn selected_outputs_equal_the_full_run() {
    assert_eq!(selection_mismatch(0..30), None);
    assert_eq!(sweep_selection_mismatch(0..40), None);
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn backtest_panel_long_outputs_checks_its_selection() {
    let p = cs_programs().pop().unwrap(); // two inputs, two outputs
    let col = [1.0; 4];
    let (row, lane) = ([0, 0, 1, 1], [2, 0, 0, 1]);
    let run = |select: &[usize], out: &mut [f64]| p.backtest_panel_long_outputs(&[&col, &col], &row, &lane, 3, 2,
                                                                               select, out);
    let mut out = [0.0; 12];
    assert!(run(&[1], &mut out[..4]).is_ok());
    assert!(run(&[1, 0, 1], &mut out).is_ok());
    assert!(run(&[], &mut []).is_ok()); // nothing stored, everything run
    assert_eq!(run(&[0, 2], &mut out[..8]), Err(TickError::OutputIndex { index: 2, outputs: 2 }));
    assert_eq!(run(&[1], &mut out[..8]), Err(TickError::OutputCount { expected: 4, got: 8 }));
    let e = run(&[5], &mut out[..4]).unwrap_err().to_string();
    assert!(e.contains("output 5 was selected") && e.contains("2 outputs"), "{e}");
    // the cell checks are the full run's, in the same order
    assert_eq!(p.backtest_panel_long_outputs(&[&col], &row, &lane, 3, 2, &[9], &mut out),
               Err(TickError::InputCount { expected: 2, got: 1 }));
    assert_eq!(p.backtest_panel_long_outputs(&[&col, &col], &[0, 1, 0, 1], &lane, 3, 2, &[0], &mut out[..4]),
               Err(TickError::CellsOutOfOrder { cell: 2, row: 0, previous: 1 }));
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn an_unselected_output_still_runs() {
    // the account reads every sleeve's equity, a broker output: selecting the account alone must still
    // run the brokers, and must still give the account its bits
    let p = strategy_program();
    let account = p.output_index("account_equity").unwrap();
    for seed in 0..20 {
        let d = strategy_panel(seed);
        assert_eq!(selected_mismatch(&p, &d, seed, &[account]), None);
    }
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_selected_output_in_the_wrong_column_is_caught() {
    assert_caught(Bug::SelectedOutputShifted, || selection_mismatch(0..6));
    assert_caught(Bug::SelectedOutputShifted, || sweep_selection_mismatch(0..6));
}
