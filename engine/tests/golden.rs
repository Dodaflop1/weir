//! The golden files in `tests/golden/` (design 0006, §5.2): saved programs of
//! every IR version this engine reads, with input data and the output bits
//! Weir's Python reference engine produced when they were written. They are
//! never regenerated, so any change to what an existing program computes
//! fails here.
//!
//! `NAME.weir-ir` with `NAME.golden` must load and reproduce the bits through
//! both schedules (`Program::backtest` and `Stream::update_into`);
//! `NAME.weir-ir` with `NAME.panel-golden` is a panel program (design 0004)
//! with a panel of data: it must reproduce the bits through both panel
//! schedules (`Program::backtest_panel` and `PanelStream::update`, which
//! adds each lane when it first appears).
//! `NAME.weir-ir` with `NAME.error` must be refused with that error.
// Not in the published crate, so not bound by its `rust-version` (Cargo.toml).
#![allow(clippy::incompatible_msrv)]

use std::fs;
use std::path::{Path, PathBuf};

use weir_signals::{LoadError, Program};

fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("tests").join("golden")
}

fn cases(ext: &str) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = fs::read_dir(golden_dir())
        .expect("tests/golden exists")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == ext))
        .collect();
    v.sort();
    v
}

fn parse_hex(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s, 16).unwrap_or_else(|_| panic!("bad hex {s:?}")))
}

/// Bitwise equality, any NaN matching any NaN.
fn same(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
}

/// (input columns, expected rows of outputs)
fn read_golden(path: &Path) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let text = fs::read_to_string(path).unwrap();
    let (mut cols, mut rows): (Vec<Vec<f64>>, Vec<Vec<f64>>) = (Vec::new(), Vec::new());
    for line in text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
        let (ins, outs) = line.split_once("->").expect("a `->` on every row");
        let ins: Vec<f64> = ins.split_whitespace().map(parse_hex).collect();
        if cols.is_empty() {
            cols = vec![Vec::new(); ins.len()];
        }
        for (c, v) in cols.iter_mut().zip(ins) {
            c.push(v);
        }
        rows.push(outs.split_whitespace().map(parse_hex).collect());
    }
    (cols, rows)
}

#[test]
fn golden_programs_reproduce_their_bits() {
    let files = cases("golden");
    assert!(files.len() >= 10, "golden files missing: {files:?}");
    let mut versions = Vec::new();
    for golden in files {
        let name = golden.file_stem().unwrap().to_string_lossy().into_owned();
        let program = Program::load(golden.with_extension("weir-ir")).unwrap_or_else(|e| panic!("{name}: {e}"));
        versions.push(program.ir_version());
        let (cols, rows) = read_golden(&golden);
        let (t, k) = (rows.len(), program.outputs().len());
        assert_eq!(cols.len(), program.inputs().len(), "{name}");
        assert!(rows.iter().all(|r| r.len() == k), "{name}");
        let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();

        let mut batch = vec![0.0; t * k];
        program.backtest(&refs, &mut batch).unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut stream = program.stream();
        let mut out = vec![0.0; k];
        for (i, row) in rows.iter().enumerate() {
            let ins: Vec<f64> = cols.iter().map(|c| c[i]).collect();
            stream.update_into(&ins, &mut out).unwrap_or_else(|e| panic!("{name} tick {i}: {e}"));
            for j in 0..k {
                assert!(same(out[j], row[j]), "{name}: live output {j} at tick {i}: {} != {}", out[j], row[j]);
                assert!(same(batch[j * t + i], row[j]), "{name}: backtest output {j} at tick {i}");
            }
        }
    }
    versions.sort_unstable();
    versions.dedup();
    let (min, max) = Program::supported_ir_versions();
    // every version this engine reads has a golden file that runs (IR 17, 18 and 22 are reserved for designs it
    // doesn't have yet; `v17_reserved` pins their refusal)
    assert!(!Program::reads_ir_version(17) && !Program::reads_ir_version(18) && Program::reads_ir_version(19));
    assert!(Program::reads_ir_version(20) && Program::reads_ir_version(21) && !Program::reads_ir_version(22));
    assert!(Program::reads_ir_version(23));
    for v in (min..=max).filter(|&v| Program::reads_ir_version(v)) {
        assert!(versions.contains(&v), "no golden file runs IR {v}");
    }
}

/// A panel golden file: lanes, rows, lane-major input columns and presence,
/// and the expected outputs of each present cell, by row then lane.
struct PanelGolden {
    lanes: usize,
    rows: usize,
    cols: Vec<Vec<f64>>,
    presence: Vec<bool>,
    cells: Vec<(usize, usize, Vec<f64>)>,
}

fn read_panel_golden(path: &Path) -> PanelGolden {
    let text = fs::read_to_string(path).unwrap();
    let mut lines = text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty());
    let head: Vec<usize> = lines.next().unwrap().split_whitespace().skip(1).step_by(2)
        .map(|v| v.parse().unwrap()).collect();
    let (lanes, rows) = (head[0], head[1]);
    let mut g = PanelGolden { lanes, rows, cols: Vec::new(), presence: vec![false; lanes * rows], cells: Vec::new() };
    for line in lines {
        let (at, rest) = line.split_once(':').expect("`row lane:` on every line");
        let at: Vec<usize> = at.split_whitespace().map(|v| v.parse().unwrap()).collect();
        let (r, l) = (at[0], at[1]);
        let (ins, outs) = rest.split_once("->").expect("a `->` on every line");
        let ins: Vec<f64> = ins.split_whitespace().map(parse_hex).collect();
        if g.cols.is_empty() {
            g.cols = vec![vec![f64::NAN; lanes * rows]; ins.len()];
        }
        for (c, v) in g.cols.iter_mut().zip(ins) {
            c[l * rows + r] = v;
        }
        g.presence[l * rows + r] = true;
        g.cells.push((r, l, outs.split_whitespace().map(parse_hex).collect()));
    }
    g
}

#[test]
fn panel_golden_programs_reproduce_their_bits() {
    let files = cases("panel-golden");
    assert!(files.len() >= 2, "panel golden files missing: {files:?}");
    for golden in files {
        let name = golden.file_stem().unwrap().to_string_lossy().into_owned();
        let program = Program::load(golden.with_extension("weir-ir")).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(program.is_panel(), "{name}");
        let g = read_panel_golden(&golden);
        let (n, t, k) = (g.lanes, g.rows, program.outputs().len());
        let refs: Vec<&[f64]> = g.cols.iter().map(Vec::as_slice).collect();
        let mut batch = vec![0.0; k * n * t];
        program.backtest_panel(&refs, &g.presence, n, t, &mut batch).unwrap_or_else(|e| panic!("{name}: {e}"));
        for (r, l, want) in &g.cells {
            for (j, &w) in want.iter().enumerate() {
                let got = batch[(j * n + l) * t + r];
                assert!(same(got, w), "{name}: backtest output {j} at row {r}, lane {l}: {got} != {w}");
            }
        }
        // live: one cross-section per row; a lane is added when it first appears
        let mut stream = program.panel_stream();
        let mut lanes = 0;
        let n_in = program.inputs().len();
        for r in 0..t {
            if let Some(l) = (0..n).rev().find(|&l| g.presence[l * t + r]) {
                lanes = lanes.max(l + 1);
            }
            let values: Vec<f64> = (0..lanes).flat_map(|l| g.cols.iter().map(move |c| c[l * t + r])).collect();
            let presence: Vec<bool> = (0..lanes).map(|l| g.presence[l * t + r]).collect();
            let mut out = vec![0.0; lanes * k];
            stream.update(&values, &presence, &mut out).unwrap_or_else(|e| panic!("{name} row {r}: {e}"));
            assert_eq!(values.len(), lanes * n_in);
            for (rr, l, want) in g.cells.iter().filter(|c| c.0 == r) {
                for (j, &w) in want.iter().enumerate() {
                    let got = out[l * k + j];
                    assert!(same(got, w), "{name}: live output {j} at row {rr}, lane {l}: {got} != {w}");
                }
            }
            for l in (0..lanes).filter(|&l| !presence[l]) {
                assert!(out[l * k..(l + 1) * k].iter().all(|v| v.is_nan()), "{name}: absent lane {l} at row {r}");
            }
        }
        assert_eq!(stream.lanes(), n, "{name}");
    }
}

#[test]
fn saved_programs_declare_names_units_and_timestamps() {
    let p = Program::load(golden_dir().join("v7_mean_rev.weir-ir")).unwrap();
    assert_eq!((p.ir_version(), p.name(), p.writer()), (7, Some("mean_rev"), Some("weir-signals 0.1.0")));
    let ins: Vec<_> = p.inputs().iter().map(|s| (s.name(), s.unit(), s.is_time(), s.tick())).collect();
    assert_eq!(ins, [("close", "Price", false, None), ("t", "Time", true, None)]);
    assert_eq!(p.outputs()[0].name(), "value");
    assert_eq!(p.outputs()[0].unit(), "Ratio");
    assert_eq!(p.input_index("t"), Some(1));

    // the declared timestamp is checked with no `with_time_inputs` call
    let mut s = p.stream();
    s.update(&[1.0, 10.0]).unwrap();
    assert!(s.update(&[1.0, 9.0]).is_err());

    let f = Program::load(golden_dir().join("v7_fixed_point.weir-ir")).unwrap();
    assert_eq!(f.inputs()[0].tick(), Some((1, 100)));
    let s = Program::load(golden_dir().join("v7_strategy.weir-ir")).unwrap();
    let names: Vec<_> = s.outputs().iter().map(|o| o.name()).collect();
    assert_eq!(names.len(), 15);
    assert_eq!(&names[..4], ["position", "avg_price", "cash", "equity"]);
}

#[test]
fn refused_golden_files_give_their_error() {
    let files = cases("error");
    assert!(files.len() >= 2);
    for expected in files {
        let name = expected.file_stem().unwrap().to_string_lossy().into_owned();
        let want = fs::read_to_string(&expected).unwrap();
        let want: Vec<&str> = want.split_whitespace().collect();
        let err = Program::load(expected.with_extension("weir-ir")).expect_err(&name);
        let got = match &err {
            LoadError::Unsupported { op, .. } => format!("Unsupported {op}"),
            LoadError::NeedsPython { feature, .. } => format!("NeedsPython {feature}"),
            LoadError::UnsupportedVersion { found, .. } => format!("UnsupportedVersion {found}"),
            LoadError::Parse { .. } => "Parse".to_string(),
            other => format!("{other:?}"),
        };
        assert_eq!(got, want.join(" "), "{name}: {err}");
    }
    let future = Program::load(golden_dir().join("v24_future.weir-ir")).unwrap_err();
    assert_eq!(
        future.to_string(),
        "unsupported IR version 24: this engine reads IR 1 to 23; the file was written by weir-signals 24.0.0; \
         upgrade weir-signals"
    );
    let reserved = Program::load(golden_dir().join("v17_reserved.weir-ir")).unwrap_err();
    assert_eq!(
        reserved.to_string(),
        "unsupported IR version 17: this engine reads IR 1 to 23 except 17, 18 and 22, which are reserved for \
         designs this engine doesn't have yet; the file was written by weir-signals 17.0.0"
    );
}
