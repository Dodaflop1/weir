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
//! A program with event inputs (design 0023, IR 17) has its tables in
//! `NAME.events`: the backtests take them (`Program::backtest_events`,
//! `Program::backtest_panel_long_events`), and the streams have them pushed
//! before the first row, an instrument with no lane yet to a listing.
// Not in the published crate, so not bound by its `rust-version` (Cargo.toml).
#![allow(clippy::incompatible_msrv)]

use std::fs;
use std::path::{Path, PathBuf};

use weir_signals::{EventColumns, LoadError, Program};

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

/// Bitwise equality, NaNs included: every output NaN is the same NaN (LUC-137).
fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

/// The tables of `NAME.events`: per event input, its rows in the table's order as `(lane, values)`, `values`
/// being `known_at`, each field, then the period and revision when declared.
type Tables = Vec<Vec<(Option<usize>, Vec<f64>)>>;

fn read_events(path: &Path, program: &Program) -> Tables {
    let mut tables: Tables = vec![Vec::new(); program.event_inputs().len()];
    if tables.is_empty() {
        return tables;
    }
    let text = fs::read_to_string(path.with_extension("events")).unwrap();
    for line in text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
        let (at, vals) = line.split_once(':').expect("`input lane:` on every line");
        let at: Vec<&str> = at.split_whitespace().collect();
        let lane = if at[1] == "-" { None } else { Some(at[1].parse().unwrap()) };
        tables[at[0].parse::<usize>().unwrap()].push((lane, vals.split_whitespace().map(parse_hex).collect()));
    }
    tables
}

/// The tables as columns: `known_at`, the fields, the period, the revision and the lanes, per input.
struct Columns {
    known_at: Vec<f64>,
    fields: Vec<Vec<f64>>,
    period: Option<Vec<f64>>,
    revision: Option<Vec<f64>>,
    lane: Option<Vec<usize>>,
}

fn columns_of(program: &Program, tables: &Tables) -> Vec<Columns> {
    program.event_inputs().iter().zip(tables).map(|(e, rows)| {
        let nf = e.fields().len();
        let col = |j: usize| rows.iter().map(|(_, v)| v[j]).collect::<Vec<f64>>();
        Columns {
            known_at: col(0),
            fields: (0..nf).map(|j| col(1 + j)).collect(),
            period: e.has_period().then(|| col(1 + nf)),
            revision: e.has_revision().then(|| col(2 + nf)),
            lane: rows.first().and_then(|r| r.0).map(|_| rows.iter().map(|r| r.0.unwrap()).collect()),
        }
    }).collect()
}

fn event_refs(cols: &[Columns]) -> (Vec<Vec<&[f64]>>, Vec<&Columns>) {
    (cols.iter().map(|c| c.fields.iter().map(Vec::as_slice).collect()).collect(), cols.iter().collect())
}

/// Push every event to a stream before its first row: an event's values are its fields, then period, revision.
fn push_all(stream: &mut weir_signals::Stream, tables: &Tables) {
    for (k, rows) in tables.iter().enumerate() {
        stream.reserve_events(k, rows.len()).unwrap();
        for (_, v) in rows {
            stream.push_event(k, v[0], &v[1..]).unwrap();
        }
    }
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
#[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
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
        let tables = read_events(&golden, &program);
        if tables.is_empty() {
            program.backtest(&refs, &mut batch).unwrap_or_else(|e| panic!("{name}: {e}"));
        } else {
            let cols = columns_of(&program, &tables);
            let (fields, cols) = event_refs(&cols);
            let ev: Vec<EventColumns> = cols.iter().zip(&fields).map(|(c, f)| EventColumns {
                known_at: &c.known_at, fields: f, period: c.period.as_deref(), revision: c.revision.as_deref(),
                lane: None,
            }).collect();
            program.backtest_events(&refs, &ev, &mut batch).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
        let mut stream = program.stream();
        push_all(&mut stream, &tables);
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
    // every version this engine reads has a golden file that runs (IR 18, adjusted prices, since design 0020's
    // phase 2: `v18_adjusted`)
    assert!(Program::reads_ir_version(17) && Program::reads_ir_version(18) && Program::reads_ir_version(19));
    assert!(Program::reads_ir_version(20) && Program::reads_ir_version(21) && Program::reads_ir_version(22));
    assert!(Program::reads_ir_version(23) && Program::reads_ir_version(32));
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
#[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
fn panel_golden_programs_reproduce_their_bits() {
    let files = cases("panel-golden");
    assert!(files.len() >= 2, "panel golden files missing: {files:?}");
    for golden in files {
        let name = golden.file_stem().unwrap().to_string_lossy().into_owned();
        let program = Program::load(golden.with_extension("weir-ir")).unwrap_or_else(|e| panic!("{name}: {e}"));
        let tables = read_events(&golden, &program);
        // any program runs on a panel; one with event inputs (design 0023) needn't compare instruments
        assert!(program.is_panel() || !tables.is_empty(), "{name}");
        let g = read_panel_golden(&golden);
        let (n, t, k) = (g.lanes, g.rows, program.outputs().len());
        let refs: Vec<&[f64]> = g.cols.iter().map(Vec::as_slice).collect();
        let mut batch = vec![0.0; k * n * t];
        if tables.is_empty() {
            program.backtest_panel(&refs, &g.presence, n, t, &mut batch).unwrap_or_else(|e| panic!("{name}: {e}"));
        } else {
            // the long layout: the present cells, by row then lane
            let (row, lane): (Vec<usize>, Vec<usize>) = g.cells.iter().map(|c| (c.0, c.1)).unzip();
            let long: Vec<Vec<f64>> = g.cols.iter().map(|c| g.cells.iter().map(|&(r, l, _)| c[l * t + r]).collect())
                .collect();
            let long_refs: Vec<&[f64]> = long.iter().map(Vec::as_slice).collect();
            let cols = columns_of(&program, &tables);
            let (fields, cols) = event_refs(&cols);
            let ev: Vec<EventColumns> = cols.iter().zip(&fields).map(|(c, f)| EventColumns {
                known_at: &c.known_at, fields: f, period: c.period.as_deref(), revision: c.revision.as_deref(),
                lane: c.lane.as_deref(),
            }).collect();
            let mut out = vec![0.0; k * row.len()];
            program.backtest_panel_long_events(&long_refs, &row, &lane, n, t, &ev, &mut out)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            for (i, &(r, l, _)) in g.cells.iter().enumerate() {
                for j in 0..k {
                    batch[(j * n + l) * t + r] = out[j * row.len() + i];
                }
            }
        }
        for (r, l, want) in &g.cells {
            for (j, &w) in want.iter().enumerate() {
                let got = batch[(j * n + l) * t + r];
                assert!(same(got, w), "{name}: backtest output {j} at row {r}, lane {l}: {got} != {w}");
            }
        }
        // live: one cross-section per row; a lane is added when it first appears
        let mut stream = program.panel_stream();
        // every event pushed before the first row: a global input's to the panel, an instrument's to a listing
        // (numbered in order of first push) until its lane appears
        let mut listing_of: Vec<Option<usize>> = vec![None; n];
        let mut listed: Vec<usize> = Vec::new(); // the lane of each listing, in order
        for (kk, rows) in tables.iter().enumerate() {
            stream.reserve_events(kk, rows.len().max(1)).unwrap();
            for (l, v) in rows {
                match l {
                    None => {
                        stream.push_event(kk, None, v[0], &v[1..]).unwrap();
                    }
                    Some(l) => {
                        let j = *listing_of[*l].get_or_insert_with(|| {
                            listed.push(*l);
                            listed.len() - 1
                        });
                        stream.push_listing(j, kk, v[0], &v[1..]).unwrap();
                    }
                }
            }
        }
        let mut lanes = 0;
        let n_in = program.inputs().len();
        for r in 0..t {
            let before = lanes;
            if let Some(l) = (0..n).rev().find(|&l| g.presence[l * t + r]) {
                lanes = lanes.max(l + 1);
            }
            let values: Vec<f64> = (0..lanes).flat_map(|l| g.cols.iter().map(move |c| c[l * t + r])).collect();
            let presence: Vec<bool> = (0..lanes).map(|l| g.presence[l * t + r]).collect();
            let mut out = vec![0.0; lanes * k];
            let given: Vec<(usize, usize)> = (before..lanes)
                .filter_map(|l| listed.iter().position(|&x| x == l).map(|j| (l, j))).collect();
            stream.update_listings(&values, &presence, &given, &mut out)
                .unwrap_or_else(|e| panic!("{name} row {r}: {e}"));
            listed.retain(|l| !given.iter().any(|g| g.0 == *l));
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
    let future = Program::load(golden_dir().join("v33_future.weir-ir")).unwrap_err();
    assert_eq!(
        future.to_string(),
        "unsupported IR version 33: this engine reads IR 1 to 32; the file was written by weir-signals 33.0.0; \
         upgrade weir-signals"
    );
    // IR 28 and 29 belong to designs this engine doesn't have yet
    let reserved = Program::load(golden_dir().join("v28_future.weir-ir")).unwrap_err();
    assert_eq!(
        reserved.to_string(),
        "unsupported IR version 28: this engine reads IR 1 to 32 except 28 and 29, which are reserved for designs \
         this engine doesn't have yet; the file was written by weir-signals 28.0.0"
    );
}


/// A chain golden file (design 0038, phase 3): the contract bars, then each row that reaches the program, its stage
/// columns and outputs.
struct ChainGolden {
    t: Vec<f64>,
    k: Vec<usize>,
    ohlcv: [Vec<f64>; 5],
    stage: Vec<Vec<f64>>,
    outs: Vec<Vec<f64>>,
}

fn read_chain_golden(path: &Path) -> ChainGolden {
    let text = fs::read_to_string(path).unwrap();
    let mut g = ChainGolden { t: Vec::new(), k: Vec::new(), ohlcv: Default::default(), stage: Vec::new(),
                              outs: Vec::new() };
    for line in text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
        if let Some(rest) = line.strip_prefix("bar ") {
            let tok: Vec<&str> = rest.split_whitespace().collect();
            g.t.push(parse_hex(tok[0]));
            g.k.push(tok[1].parse().unwrap());
            for (c, v) in g.ohlcv.iter_mut().zip(&tok[2..7]) {
                c.push(parse_hex(v));
            }
        } else if let Some(rest) = line.strip_prefix("row ") {
            let (st, outs) = rest.split_once("->").expect("a `->` on every row");
            g.stage.push(st.split_whitespace().map(parse_hex).collect());
            g.outs.push(outs.split_whitespace().map(parse_hex).collect());
        } else {
            panic!("bad line {line:?}");
        }
    }
    g
}

#[test]
#[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
fn chain_golden_files_reproduce_their_bits() {
    let files = cases("chain-golden");
    assert!(files.len() >= 2, "chain golden files missing: {files:?}");
    for golden in files {
        let name = golden.file_stem().unwrap().to_string_lossy().into_owned();
        let program = Program::load(golden.with_extension("weir-ir")).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(program.ir_version(), 26, "{name}");
        let g = read_chain_golden(&golden);
        let bars = weir_signals::ChainBars { t: &g.t, contract: &g.k, open: &g.ohlcv[0], high: &g.ohlcv[1],
                                             low: &g.ohlcv[2], close: &g.ohlcv[3], volume: &g.ohlcv[4] };
        // the stage alone
        let run = program.run_chain(&bars, None).unwrap_or_else(|e| panic!("{name}: {e}"));
        let rows = run.rows;
        assert_eq!(rows, g.stage.len(), "{name}");
        for (i, want) in g.stage.iter().enumerate() {
            for (j, &w) in want.iter().enumerate() {
                assert!(same(run.columns[j * rows + i], w), "{name}: stage column {j} at row {i}");
            }
        }
        // the program on it, in the backtest schedule
        let k = program.outputs().len();
        let mut out = vec![0.0; k * g.t.len()];
        let (run, _) = program.backtest_chain(&bars, None, &mut out).unwrap_or_else(|e| panic!("{name}: {e}"));
        for (i, want) in g.outs.iter().enumerate() {
            for (j, &w) in want.iter().enumerate() {
                assert!(same(out[j * run.rows + i], w), "{name}: backtest output {j} at row {i}");
            }
        }
        // live, one row of contract bars at a time, snapshotted and restored at every seventh row
        let mut stream = program.stream();
        let mut o = vec![0.0; k];
        let (mut a, mut row) = (0, 0);
        while a < g.t.len() {
            let mut b = a;
            let mut row_bars = Vec::new();
            while b < g.t.len() && g.t[b] == g.t[a] {
                row_bars.push((g.k[b], [g.ohlcv[0][b], g.ohlcv[1][b], g.ohlcv[2][b], g.ohlcv[3][b], g.ohlcv[4][b]]));
                b += 1;
            }
            let ran = stream.update_chain(g.t[a], &row_bars, &mut o).unwrap_or_else(|e| panic!("{name}: {e}"));
            if ran {
                for (j, &w) in g.outs[row].iter().enumerate() {
                    assert!(same(o[j], w), "{name}: live output {j} at row {row}");
                }
                let st = stream.chain_row().expect("a row");
                for (j, &w) in g.stage[row].iter().enumerate() {
                    assert!(same(st[j], w), "{name}: live stage column {j} at row {row}");
                }
                row += 1;
                if row % 7 == 0 {
                    stream = weir_signals::Stream::restore(&program, &stream.snapshot())
                        .unwrap_or_else(|e| panic!("{name}: {e}"));
                }
            }
            a = b;
        }
        assert_eq!(row, g.outs.len(), "{name}");
    }
}
