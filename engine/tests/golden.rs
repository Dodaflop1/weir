//! The golden files in `tests/golden/` (design 0006, §5.2): saved programs of
//! every IR version this engine reads, with input data and the output bits
//! Weir's Python reference engine produced when they were written. They are
//! never regenerated, so any change to what an existing program computes
//! fails here.
//!
//! `NAME.weir-ir` with `NAME.golden` must load and reproduce the bits through
//! both schedules (`Program::backtest` and `Stream::update_into`);
//! `NAME.weir-ir` with `NAME.error` must be refused with that error.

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
    // every version has a golden file that runs, except 6's panel programs, which are refused
    for v in min..=max {
        assert!(versions.contains(&v) || v == 6, "no golden file runs IR {v}");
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
    assert!(files.len() >= 3);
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
    let future = Program::load(golden_dir().join("v8_future.weir-ir")).unwrap_err();
    assert_eq!(
        future.to_string(),
        "unsupported IR version 8: this engine reads IR 1 to 7; the file was written by weir-signals 9.0.0; \
         upgrade weir-signals"
    );
}
