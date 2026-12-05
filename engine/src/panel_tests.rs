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
//!   program on one always-present lane equals the single-instrument run.

use std::path::{Path, PathBuf};

use crate::cs::{plant, Bug};
use crate::{PanelStream, Program, TickError};

fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("tests").join("golden")
}

fn same(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
}

/// A panel: `cols[c][l * rows + r]`, `presence[l * rows + r]`.
#[derive(Clone, Debug)]
struct Panel {
    lanes: usize,
    rows: usize,
    cols: Vec<Vec<f64>>,
    presence: Vec<bool>,
}

/// The expected outputs of each present cell: `(row, lane, outputs)`.
type Cells = Vec<(usize, usize, Vec<f64>)>;

/// A golden panel and the expected outputs of each present cell.
fn read_golden(name: &str) -> (Program, Panel, Cells) {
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

const GOLDENS: [&str; 2] = ["v7_panel_cs", "v7_panel_ticked"];

/// The batch schedule: (k, lanes, rows) outputs.
fn batch(p: &Program, d: &Panel) -> Vec<f64> {
    let refs: Vec<&[f64]> = d.cols.iter().map(Vec::as_slice).collect();
    let mut out = vec![0.0; p.outputs().len() * d.lanes * d.rows];
    p.backtest_panel(&refs, &d.presence, d.lanes, d.rows, &mut out).unwrap();
    out
}

/// The row schedule, one cross-section per row, a lane added when it first
/// appears: the same layout as `batch`.
fn live(p: &Program, d: &Panel) -> Vec<f64> {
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
fn golden_mismatch(name: &str, d: &Panel, cells: &[(usize, usize, Vec<f64>)], got: &[f64]) -> Option<String> {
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

/// Every golden panel through both schedules: the first mismatch, if any.
fn check_goldens() -> Option<String> {
    for name in GOLDENS {
        let (p, d, cells) = read_golden(name);
        if let Some(m) = golden_mismatch(name, &d, &cells, &batch(&p, &d)) {
            return Some(format!("backtest: {m}"));
        }
        if let Some(m) = golden_mismatch(name, &d, &cells, &live(&p, &d)) {
            return Some(format!("live: {m}"));
        }
    }
    None
}

// --------------------------------------------------------------- random panels

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
    fn unit(&mut self) -> f64 {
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
fn random_panel_of(p: &Program, seed: u64, ints: bool) -> Panel {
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

fn assert_same(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(same(*x, *y), "{what}: element {i}: {x} != {y}");
    }
}

/// `cs` programs written by Python's compiler (each a `signal.save()` body):
/// the goldens' programs, and two with a scan and a cs op inside a where.
fn cs_programs() -> Vec<Program> {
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
fn plain_programs() -> Vec<(Program, bool)> {
    vec![(Program::from_ir(crate::tests::RICH).unwrap().with_time_inputs(&[2]).unwrap(), false),
         (Program::from_ir(crate::tests::TICKED).unwrap(), true)]
}

#[test]
fn goldens_reproduce_the_python_engine() {
    assert_eq!(check_goldens(), None);
}

#[test]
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
fn a_lane_without_cs_ops_is_the_instrument_alone() {
    for (p, ints) in plain_programs() {
        for seed in 0..40 {
            let d = random_panel_of(&p, 1000 + seed, ints);
            assert_eq!(single_instrument_mismatch(&p, &d), None, "seed {seed}");
        }
    }
}

#[test]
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
fn panel_shapes_are_checked() {
    let p = &cs_programs()[2]; // two inputs, two outputs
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
fn assert_caught(bug: Bug, check: impl Fn() -> Option<String>) {
    assert_eq!(check(), None, "{bug:?}: fails before planting");
    plant(Some(bug));
    let caught = check();
    plant(None);
    assert!(caught.is_some(), "the planted bug {bug:?} went unnoticed");
    assert_eq!(check(), None, "{bug:?}: still failing after reverting");
}

#[test]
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
fn planted_reduction_in_value_order_is_caught() {
    assert_caught(Bug::ValueOrderSum, check_goldens);
}

#[test]
fn planted_ties_broken_by_value_are_caught() {
    assert_caught(Bug::TiesByValue, check_goldens);
}

#[test]
fn planted_absent_lanes_counted_are_caught() {
    assert_caught(Bug::AbsentCounted, check_goldens);
}

#[test]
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
