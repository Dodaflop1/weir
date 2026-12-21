//! Higher timeframes in the Rust engine (design 0018, phases 3 and 4): the
//! IR 12 and 13 goldens in every schedule (batch in blocks of any size, tick
//! by tick, restarted from a snapshot at every row, per lane in both panel
//! schedules), `fresh` on the panel golden (dense and long layouts, the live
//! panel, restarts, each lane alone), the calendar tables (the cursor against
//! the expanded table, the parser's checks), and the planted bugs of §6 and
//! of phase 4, each caught and then reverted.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use crate::calendar::{Builder, Table};
use crate::cs::Bug;
use crate::panel_tests::{assert_caught, golden_dir, same};
use crate::{batch, LoadError, Program, Stream, TickError};

/// The IR 12 goldens (design 0018, §6): `"24/7"` UTC, New York across DST,
/// XNYS with a half day, CMES across Sunday evening, XHKG's lunch breaks; and
/// IR 13's `fresh` program on one instrument (lane 0 of its panel golden).
const GOLDENS: [&str; 6] = ["v12_utc", "v12_dst", "v12_xnys", "v12_cmes", "v12_xhkg", "v13_timeframes"];

/// A single-instrument golden: the program, its input columns, its expected output rows.
pub(crate) fn read_golden(name: &str) -> (Program, Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let dir = golden_dir();
    let program = Program::load(dir.join(format!("{name}.weir-ir"))).unwrap();
    let text = std::fs::read_to_string(dir.join(format!("{name}.golden"))).unwrap();
    let hex = |s: &str| f64::from_bits(u64::from_str_radix(s, 16).unwrap());
    let n = program.inputs().len();
    let mut cols = vec![Vec::new(); n];
    let mut rows = Vec::new();
    for line in text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
        let (ins, outs) = line.split_once("->").unwrap();
        for (c, v) in cols.iter_mut().zip(ins.split_whitespace()) {
            c.push(hex(v));
        }
        rows.push(outs.split_whitespace().map(hex).collect());
    }
    (program, cols, rows)
}

pub(crate) fn backtest(p: &Program, cols: &[Vec<f64>], block: usize) -> Vec<f64> {
    let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
    let t = cols[0].len();
    let mut out = vec![0.0; p.outputs().len() * t];
    let o = batch::run_blocked(&p.inner.ir, &refs, t, &mut out, block);
    assert_eq!(o.count, 0);
    out
}

/// The first mismatch of `got` (laid out as a backtest's output) with the golden rows.
pub(crate) fn mismatch(name: &str, what: &str, rows: &[Vec<f64>], got: &[f64]) -> Option<String> {
    let t = rows.len();
    for (i, row) in rows.iter().enumerate() {
        for (j, &want) in row.iter().enumerate() {
            if !same(got[j * t + i], want) {
                return Some(format!("{name} ({what}): output {j} at row {i}: {} != {want}", got[j * t + i]));
            }
        }
    }
    None
}

/// Tick by tick; at `split`, a snapshot restored into a fresh stream takes over.
pub(crate) fn live(p: &Program, cols: &[Vec<f64>], split: Option<usize>) -> Vec<f64> {
    let (t, k) = (cols[0].len(), p.outputs().len());
    let mut s = p.stream();
    let mut out = vec![0.0; k * t];
    let mut row = vec![0.0; k];
    for i in 0..t {
        if split == Some(i) {
            s = Stream::restore(p, &s.snapshot()).unwrap();
        }
        let ins: Vec<f64> = cols.iter().map(|c| c[i]).collect();
        s.update_into(&ins, &mut row).unwrap();
        for (j, &y) in row.iter().enumerate() {
            out[j * t + i] = y;
        }
    }
    out
}

/// Every golden in both schedules, the batch in blocks of 1, 7 and the default.
fn check_goldens() -> Option<String> {
    for name in GOLDENS {
        let (p, cols, rows) = read_golden(name);
        for block in [1, 7, batch::BLOCK] {
            if let Some(m) = mismatch(name, &format!("batch, blocks of {block}"), &rows, &backtest(&p, &cols, block)) {
                return Some(m);
            }
        }
        if let Some(m) = mismatch(name, "live", &rows, &live(&p, &cols, None)) {
            return Some(m);
        }
    }
    None
}

#[test]
#[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
fn goldens_reproduce_the_python_engine() {
    assert_eq!(check_goldens(), None);
}

/// Restarted from a snapshot at every row, mid-bucket included, each golden
/// continues bit for bit: the cursor, the open bucket and every gated node's
/// held outputs are in the snapshot.
#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn restarts_at_every_row_continue_bit_for_bit() {
    for name in GOLDENS {
        let (p, cols, rows) = read_golden(name);
        for split in 0..rows.len() {
            if let Some(m) = mismatch(name, &format!("restored at row {split}"), &rows, &live(&p, &cols, Some(split))) {
                panic!("{m}");
            }
        }
    }
}

/// A panel of two lanes per golden (design 0018, D8): lane 0 has every row,
/// lane 1 every row but a random third, listing later. Each lane gates on its
/// own rows, so lane 0 gives the golden, lane 1 what the program gives its rows
/// alone; the panel's batch, its long layout and its live schedule agree.
#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn each_lane_gates_on_its_own_rows() {
    // `v13_timeframes` ranks across lanes: `check_panel_golden` runs its lanes alone, on its per-lane outputs
    for name in GOLDENS.iter().filter(|&&n| n != "v13_timeframes") {
        let (p, cols, rows) = read_golden(name);
        let t = rows.len();
        let keep: Vec<bool> = (0..t).map(|i| i > t / 5 && (i * 7919) % 3 != 0).collect();
        let lane1: Vec<Vec<f64>> =
            cols.iter().map(|c| c.iter().zip(&keep).filter(|(_, &k)| k).map(|(&v, _)| v).collect()).collect();
        let alone = backtest(&p, &lane1, batch::BLOCK);
        let d = crate::panel_tests::Panel {
            lanes: 2,
            rows: t,
            cols: cols.iter().map(|c| c.iter().chain(c.iter()).copied().collect()).collect(),
            presence: (0..2 * t).map(|i| i < t || keep[i - t]).collect(),
        };
        let k = p.outputs().len();
        for (what, got) in [("batch", crate::panel_tests::batch(&p, &d)), ("live", crate::panel_tests::live(&p, &d)),
                            ("long", crate::panel_tests::batch_long(&p, &d, 3))] {
            let lane0: Vec<f64> = (0..k).flat_map(|j| got[(j * 2) * t..(j * 2 + 1) * t].to_vec()).collect();
            if let Some(m) = mismatch(name, &format!("panel {what}, lane 0"), &rows, &lane0) {
                panic!("{m}");
            }
            let n1 = lane1[0].len();
            for j in 0..k {
                let got1: Vec<f64> = (0..t).filter(|&r| keep[r]).map(|r| got[(j * 2 + 1) * t + r]).collect();
                for (r, (&a, &b)) in got1.iter().zip(&alone[j * n1..(j + 1) * n1]).enumerate() {
                    assert!(same(a, b), "{name} panel {what}, lane 1: output {j} at its row {r}: {a} != {b}");
                }
            }
        }
    }
}

// ------------------------------------------------------------- rejections

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn a_row_outside_the_table_or_too_close_is_rejected_before_any_kernel_steps() {
    let (p, cols, _) = read_golden("v12_xnys");
    let t = cols[0][0];
    let mut s = p.stream();
    let lo = match p.inner.ir.tf[0].tables.first() {
        Some(tab) => tab.lo,
        None => panic!("XNYS has a table"),
    };
    let before = s.snapshot();
    let err = s.update(&[lo - 1.0, 1.0]).unwrap_err();
    assert!(matches!(err, TickError::CalendarRange { input: 0, lane: None, row: None, .. }), "{err:?}");
    assert!(err.to_string().contains("outside the calendar table"), "{err}");
    assert_eq!(s.snapshot(), before, "a rejected tick changed nothing");
    s.update(&[t, 1.0]).unwrap();
    let before = s.snapshot();
    let err = s.update(&[t + 60_000_000.0, 1.0]).unwrap_err(); // one minute later: the bar is 30 minutes
    assert!(matches!(err, TickError::TooClose { input: 0, row: None, .. }), "{err:?}");
    assert_eq!(s.snapshot(), before);
    // history: the same checks, with the row
    let mut bad = cols.clone();
    bad[0][5] = bad[0][4] + 1.0;
    let refs: Vec<&[f64]> = bad.iter().map(Vec::as_slice).collect();
    let mut out = vec![0.0; p.outputs().len() * bad[0].len()];
    assert!(matches!(p.backtest(&refs, &mut out), Err(TickError::TooClose { row: Some(5), .. })));
    bad[0] = cols[0].iter().map(|&v| v + 4.0e15).collect();
    let refs: Vec<&[f64]> = bad.iter().map(Vec::as_slice).collect();
    assert!(matches!(p.backtest(&refs, &mut out), Err(TickError::CalendarRange { row: Some(0), .. })));
    assert!(matches!(p.stream().warmup(&refs), Err(TickError::CalendarRange { row: Some(0), .. })));
}

// ------------------------------------------------------------- tables

/// A table from its lines (everything after the `calendar` header).
fn table(shapes: &[&str], entries: &[&str]) -> Result<Table, String> {
    let mut b = Builder::new();
    for s in shapes {
        b.shape(s.split_whitespace().skip(1))?;
    }
    let mut lines = entries.iter().enumerate().map(|(i, l)| (i, *l));
    while let Some((_, l)) = lines.next() {
        let mut tok = l.split_whitespace();
        match tok.next() {
            Some("run") => b.single(tok)?,
            Some("group") => {
                let head = b.group(tok)?;
                b.finish_group(head, &mut lines).map_err(|(_, e)| e)?;
            }
            _ => return Err(format!("bad line {l}")),
        }
    }
    b.build()
}

/// The part each instant of `ts` (non-decreasing) is looked up in, with one
/// cursor that only moves forward, as the `Tf` kernel uses it: `(start, end,
/// date, part start)`, or None past the table.
fn walk(tab: &Table, ts: &[f64]) -> Vec<Option<(f64, f64, f64, f64)>> {
    let mut c = tab.locate(ts[0]);
    ts.iter()
        .map(|&t| {
            tab.seek(&mut c, t).then(|| {
                let at = tab.at(&c);
                (at.start, at.end, at.date, at.part_start)
            })
        })
        .collect()
}

/// A part as the tests expand it: `(start, end, date, part start, part end)`.
type Expanded = (f64, f64, f64, f64, f64);

/// A table of shapes with breaks, standalone runs and a group of a block of
/// two runs, and its parts expanded by hand.
fn hand_table() -> (Table, Vec<Expanded>) {
    let tab = table(
        &["shape 1 0 1", "shape 2 0 3 4 2"],
        &["run 1 -10 0 7 0 0", "group 3 40 7 2", "run 2 0 10 1 1 1", "run 1 25 0 3 0 0", "run 3 200 10 50 1 1"],
    )
    .unwrap();
    let mut want = vec![(-10.0, -9.0, 7.0, -10.0, -9.0)];
    for r in 0..3 {
        let (base, d) = (40.0 * r as f64, 7.0 * r as f64);
        for k in 0..2 {
            let s = base + 10.0 * k as f64;
            want.push((s, s + 6.0, 1.0 + d + k as f64, s, s + 3.0));
            want.push((s, s + 6.0, 1.0 + d + k as f64, s + 4.0, s + 6.0));
        }
        want.push((base + 25.0, base + 26.0, 3.0 + d, base + 25.0, base + 26.0));
    }
    for k in 0..3 {
        let s = 200.0 + 10.0 * k as f64;
        want.push((s, s + 6.0, 50.0 + k as f64, s, s + 3.0));
        want.push((s, s + 6.0, 50.0 + k as f64, s + 4.0, s + 6.0));
    }
    (tab, want)
}

#[test]
fn the_cursor_finds_the_first_part_ending_after_each_row() {
    let (tab, want) = hand_table();
    assert_eq!((tab.lo, tab.hi), (-10.0, 226.0));
    let expect = |t: f64| want.iter().find(|p| p.4 > t).map(|p| (p.0, p.1, p.2, p.3));
    let ts: Vec<f64> = (-24..430).map(|i| f64::from(i) / 2.0).collect();
    // one cursor moving forward over every instant, and over sparse instants (gaps of whole repetitions)
    let all: Vec<_> = ts.iter().map(|&t| expect(t)).collect();
    assert_eq!(walk(&tab, &ts), all);
    for step in [3, 17, 41, 80] {
        let sparse: Vec<f64> = ts.iter().step_by(step).copied().collect();
        let all: Vec<_> = sparse.iter().map(|&t| expect(t)).collect();
        assert_eq!(walk(&tab, &sparse), all, "every {step}th instant");
    }
    // a fresh cursor at every instant: the first row's binary search
    for &t in &ts {
        assert_eq!(walk(&tab, &[t])[0], expect(t), "t = {t}");
    }
}

/// One large group (a minute bucket of every weekday for 100 years) is
/// walked across gaps of any length in O(1) per row: the cursor jumps.
#[test]
fn the_cursor_jumps_over_long_gaps() {
    const MIN: i64 = 60_000_000;
    const DAY: i64 = 1440 * MIN;
    let tab = table(&["shape 1 0 60000000"], &[&format!("group 5200 {} 7 1", 7 * DAY), &format!("run 1440 0 {MIN} 0 0 0")])
        .unwrap();
    let mut c = tab.locate(0.0);
    for (i, t) in [0.0, 59e6, 6e7, 8.64e10 * 3.5, 3.0e15, 3.0e15 + 1.0, 3.1e15].into_iter().enumerate() {
        assert!(tab.seek(&mut c, t), "row {i}");
        let at = tab.at(&c);
        assert!(at.end > t && at.start <= t.max(at.start), "row {i}: {at:?} at {t}");
        let mut fresh = tab.locate(t);
        assert!(tab.seek(&mut fresh, t));
        assert_eq!(fresh, c, "row {i}");
    }
    assert!(!tab.seek(&mut c, tab.hi));
}

#[test]
fn malformed_tables_are_refused() {
    let bad: [(&[&str], &[&str], &str); 27] = [
        (&["shape 1 5 3"], &["run 1 0 0 0 0 0"], "starts at 0"),
        (&["shape 2 0 3 2 2"], &["run 1 0 0 0 0 0"], "with a gap"),
        // the canonical form (review of LUC-72): each of these is the table `run 4 0 10 0 1 0`, spelled otherwise
        (&["shape 1 0 3"], &["run 2 0 10 0 1 0", "run 2 20 10 2 1 0"], "continues the run before it"),
        (&["shape 1 0 3"], &["group 4 10 1 1", "run 1 0 0 0 0 0"], "continues the run before it"),
        (&["shape 1 0 3"], &["group 2 20 2 1", "run 2 0 10 0 1 0"], "saves no line"),
        (&["shape 1 0 3"], &["group 3 20 2 1", "run 2 0 10 0 1 0"], "continues the run before it"),
        (&["shape 1 0 3"], &["run 1 0 0 0 0 0", "run 3 10 10 1 1 0"], "continues the run before it"),
        (&["shape 1 0 3", "shape 1 0 4"], &["run 4 0 10 0 1 0"], "never used"),
        (&["shape 1 0 4", "shape 1 0 3"], &["run 4 0 10 0 1 1", "run 1 50 0 9 0 0"], "order of first use"),
        (&["shape 1 0 3", "shape 1 0 3"], &["run 4 0 10 0 1 0"], "repeats an earlier shape"),
        (&["shape 2 0 2 2 1"], &["run 4 0 10 0 1 0"], "with a gap"),
        (&["shape 1 0 3"], &["group 3 100 7 1", "run 2 0 10 0 1 0", "run 2 300 10 21 1 0"], "once more"),
        (&["shape 1 0 3"], &["group 2 200 14 2", "run 2 0 10 0 1 0", "run 2 100 10 7 1 0"], "repeats a block of 1"),
        (&["shape 1 0 3"], &["group 3 210 21 3", "run 2 0 10 0 1 0", "run 2 70 10 7 1 0", "run 2 140 10 14 1 0"],
         "repeats a block of 1"),
        // a date beyond 2^53 at a corner other than the last bucket of the last repetition
        (&["shape 1 0 5"], &["group 3 20 -100 1", "run 2 0 10 -9007199254740981 200 0"], "beyond 2^53"),
        (&["shape 1 0 0"], &["run 1 0 0 0 0 0"], "at least 1"),
        (&["shape 1 0 3"], &["run 1 0 0 0 0 1"], "not defined"),
        (&["shape 1 0 3"], &["run 1 0 5 0 0 0"], "steps of 0"),
        (&["shape 1 0 3"], &["run 2 0 2 0 1 0"], "overlap"),
        (&["shape 1 0 3"], &["run 0 0 0 0 0 0"], "at least 1"),
        (&["shape 1 0 3"], &["run 1 10 0 0 0 0", "run 1 5 0 0 0 0"], "out of order"),
        (&["shape 1 0 3"], &["run 1 9007199254740991 0 0 0 0"], "beyond 2^53"),
        (&["shape 1 0 3"], &["run 1 9007199254740992 0 0 0 0"], "beyond 2^53"),
        (&["shape 1 0 3"], &["group 1 10 1 1", "run 1 0 0 0 0 0"], "at least 2"),
        (&["shape 1 0 3"], &["group 3 2 1 1", "run 1 0 0 0 0 0"], "overlap"),
        (&["shape 1 0 3"], &["group 3 5000000000000000 0 1", "run 2 0 10 0 1 0"], "beyond 2^53"),
        (&["shape 1 0 3"], &[], "at least one bucket"),
    ];
    // two weeks a week apart, repeated every two weeks less an hour (a change of offset): not a doubled week
    assert!(table(&["shape 1 0 3"], &["group 3 1390 14 2", "run 2 0 10 0 1 0", "run 2 700 10 7 1 0"]).is_ok());
    for (shapes, entries, why) in bad {
        match table(shapes, entries) {
            Err(e) => assert!(e.contains(why), "{entries:?}: {e} (expected {why:?})"),
            Ok(_) => panic!("{shapes:?} {entries:?} was accepted"),
        }
    }
    // in a program: the line of the problem
    let ir = |cal: &str| {
        format!("weir-ir 12\ninput 0 t Time time\noutput 0 y Ratio\ninputs 1\n{cal}nodes 2\ninput 0 1 0.0\n\
                 tf 2 0 0 6 6.0 0.0 0.0 0.0 1.0 0.0\noutput 1\n")
    };
    assert!(Program::from_ir(&ir("calendar 0 1 1\nshape 1 0 3\nrun 1 0 0 0 0 0\n")).is_ok());
    for (cal, line) in [("calendar 1 1 1\nshape 1 0 3\nrun 1 0 0 0 0 0\n", 5),
                        ("calendar 0 1 1\nshape 1 0 3\nrun 1 0 1 0 0 0\n", 7),
                        ("calendar 0 1 2\nshape 1 0 3\nrun 1 0 0 0 0 0\n", 0),
                        ("calendar 0 1 1\nshape 1 0 3\ngroup 2 9 0 2\nrun 1 0 0 0 0 0\n", 0),
                        ("", 7)] {
        match Program::from_ir(&ir(cal)) {
            Err(LoadError::Parse { line: l, .. }) => assert!(line == 0 || l == line, "{cal}: line {l}, not {line}"),
            other => panic!("{cal}: {other:?}"),
        }
    }
    // an IR 11 file can't have them
    let old = ir("calendar 0 1 1\nshape 1 0 3\nrun 1 0 0 0 0 0\n").replace("weir-ir 12", "weir-ir 11");
    assert!(matches!(Program::from_ir(&old), Err(LoadError::Parse { line: 5, .. })));
}

#[test]
fn tf_nodes_and_gates_are_checked() {
    let ir = |nodes: &str, n: usize| {
        format!("weir-ir 12\ninput 0 t Time time\ninput 1 x Ratio\noutput 0 y Ratio\ninputs 2\nnodes {n}\n\
                 input 0 1 0.0\ninput 0 1 1.0\n{nodes}output {}\n", n - 1)
    };
    let tf = |x: usize, params: &str| format!("tf 2 {x} 0 6 {params}\n");
    let ok = format!("{}{}", tf(0, "6.0 0.0 86400000000.0 0.0 60000000.0 -1.0"), "rmean 1 1 1 3.0 on 2\n");
    assert!(Program::from_ir(&ir(&ok, 4)).is_ok());
    for (nodes, n, why) in [
        (tf(1, "7.0 0.0 86400000000.0 0.0 60000000.0 -1.0"), 3, "`fresh` (kind 7) needs IR 13"),
        (tf(1, "7.0 1.0 86400000000.0 0.0 60000000.0 -1.0"), 3, "`fresh` (kind 7) needs IR 13"),
        (tf(1, "11.0 0.0 86400000000.0 0.0 60000000.0 -1.0"), 3, "unknown kind"),
        (tf(1, "6.0 1.0 86400000000.0 0.0 60000000.0 -1.0"), 3, "mode"),
        (tf(1, "1.0 0.0 86400000000.0 0.0 86400000000.0 -1.0"), 3, "longer than the bar"),
        (tf(1, "1.0 0.0 86400000000.0 0.0 0.5 -1.0"), 3, "invalid bar"),
        (tf(1, "1.0 0.0 0.0 0.0 60000000.0 0.0"), 3, "not defined"),
        ("tf 2 1 1 6 1.0 0.0 86400000000.0 0.0 60000000.0 -1.0\n".to_string(), 3, "declared `time`"),
        ("const 0 1 1.0\ntf 2 1 2 6 1.0 0.0 86400000000.0 0.0 60000000.0 -1.0\n".to_string(), 4, "must be an input"),
        (format!("{}rmean 1 1 1 3.0 on 1\n", tf(0, "1.0 0.0 86400000000.0 0.0 60000000.0 -1.0")), 4, "not a completed"),
        (format!("{}rmean 1 1 1 3.0 on 2\n", tf(0, "1.0 0.0 86400000000.0 0.0 60000000.0 -1.0")), 4, "not a completed"),
        (format!("{}add 2 1 1 0 on 2\n", tf(0, "6.0 0.0 86400000000.0 0.0 60000000.0 -1.0")), 4, "stateful"),
        (format!("{}rmean 1 1 1 3.0 on 9\n", tf(0, "6.0 0.0 86400000000.0 0.0 60000000.0 -1.0")), 4, "not defined"),
        (format!("{}rmean 1 1 1 3.0 under 2\n", tf(0, "6.0 0.0 86400000000.0 0.0 60000000.0 -1.0")), 4, "unexpected"),
    ] {
        match Program::from_ir(&ir(&nodes, n)) {
            Err(LoadError::Parse { message, .. }) => assert!(message.contains(why), "{nodes}: {message}"),
            other => panic!("{nodes}: {other:?}"),
        }
    }
    // a timeframe's timestamp must be declared `time`
    let untimed = ir(&ok, 4).replace("input 0 t Time time", "input 0 t Time");
    assert!(matches!(Program::from_ir(&untimed), Err(LoadError::Parse { .. })));
    // `fresh` (kind 7) is IR 13's, completed only; IR 12 refuses it (above)
    let fresh = |mode: &str| ir(&tf(1, &format!("7.0 {mode} 86400000000.0 0.0 60000000.0 -1.0")), 3)
        .replace("weir-ir 12", "weir-ir 13");
    assert!(Program::from_ir(&fresh("0.0")).is_ok());
    match Program::from_ir(&fresh("1.0")) {
        Err(LoadError::Parse { message, .. }) => assert!(message.contains("mode"), "{message}"),
        other => panic!("{other:?}"),
    }
    // IR 11 ignored trailing tokens and has no `tf`: both stay as they were
    let old = ir(&ok, 4).replace("weir-ir 12", "weir-ir 11");
    assert!(matches!(Program::from_ir(&old), Err(LoadError::Parse { line: 9, .. })));
    let trailing = "weir-ir 11\ninput 0 x Ratio\noutput 0 y Ratio\ninputs 1\nnodes 2\ninput 0 1 0.0\nlag 1 0 1 1.0 on 0\n\
                    output 1\n";
    assert!(Program::from_ir(trailing).is_ok());
}

// ------------------------------------------------------------- planted bugs

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_cursor_stuck_at_a_gap_is_caught() {
    assert_caught(Bug::CursorStuckAtGap, check_goldens);
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_gate_stepping_on_false_is_caught() {
    assert_caught(Bug::GateStepsOnFalse, check_goldens);
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_run_off_by_one_period_is_caught() {
    assert_caught(Bug::RunOffByOnePeriod, check_goldens);
    // and by the cursor's walk over the hand-expanded table
    assert_caught(Bug::RunOffByOnePeriod, || {
        let (tab, want) = hand_table();
        let ts: Vec<f64> = (-20..420).map(|i| f64::from(i) / 2.0).collect();
        let all: Vec<_> = ts.iter().map(|&t| want.iter().find(|p| p.4 > t).map(|p| (p.0, p.1, p.2, p.3))).collect();
        (walk(&tab, &ts) != all).then(|| "the walk differs".to_string())
    });
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_so_far_reset_on_the_wrong_row_is_caught() {
    assert_caught(Bug::SoFarResetWrongRow, check_goldens);
}

// ------------------------------------------------------------- `fresh` on a panel (phase 4)

/// The outputs of `v13_timeframes` that read no other lane (no `cs_*` op):
/// `fresh`, `closed`, `last`, `mom`, `s_fresh`, `s_last`, `s_date`.
const PER_LANE: [usize; 7] = [0, 1, 2, 3, 7, 8, 11];

/// The live panel, one cross-section per row; at `split`, a snapshot
/// restored into a new panel stream takes over. The layout of `batch`.
pub(crate) fn live_panel(p: &Program, d: &crate::panel_tests::Panel, split: Option<usize>) -> Vec<f64> {
    let (n, t, k) = (d.lanes, d.rows, p.outputs().len());
    let mut out = vec![f64::NAN; k * n * t];
    let mut s = p.panel_stream();
    let mut lanes = 0;
    for r in 0..t {
        if split == Some(r) {
            s = crate::PanelStream::restore(p, &s.snapshot()).unwrap();
        }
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

/// Where `got` (k, lanes, rows) differs from the panel golden's cells.
fn panel_mismatch(what: &str, d: &crate::panel_tests::Panel, cells: &[(usize, usize, Vec<f64>)], got: &[f64])
    -> Option<String> {
    let (n, t) = (d.lanes, d.rows);
    cells.iter().find_map(|(r, l, want)| {
        want.iter().enumerate().find_map(|(j, &w)| {
            let g = got[(j * n + l) * t + r];
            (!same(g, w)).then(|| format!("v13_timeframes ({what}): output {j} at row {r}, lane {l}: {g} != {w}"))
        })
    })
}

/// Reset the state a planted `FreshAcrossLanes` shares between kernels.
fn reset_shared() {
    crate::kernels::FRESH_NEWEST.with(|c| c.set(f64::NAN));
}

/// The panel golden (design 0018, phase 4: `fresh`, lanes listing mid-day
/// and mid-session, a lane missing closing rows, one missing a whole day) in
/// the batch schedule on the dense and the long layout and in the live
/// panel, restarted from a snapshot every `every` rows; and each lane's
/// per-lane outputs equal to the lane run alone (0004 D2).
fn check_panel_golden(every: usize) -> Option<String> {
    let (p, d, cells) = crate::panel_tests::read_golden("v13_timeframes");
    reset_shared();
    if let Some(m) = panel_mismatch("batch", &d, &cells, &crate::panel_tests::batch(&p, &d)) {
        return Some(m);
    }
    for seed in [0, 1] {
        reset_shared();
        if let Some(m) = panel_mismatch("long", &d, &cells, &crate::panel_tests::batch_long(&p, &d, seed)) {
            return Some(m);
        }
    }
    for split in (0..d.rows).step_by(every).map(Some).chain([None]) {
        reset_shared();
        if let Some(m) = panel_mismatch(&format!("live, restored at row {split:?}"), &d, &cells, &live_panel(&p, &d, split)) {
            return Some(m);
        }
    }
    let (n, t, k) = (d.lanes, d.rows, p.outputs().len());
    for l in 0..n {
        let rows: Vec<usize> = (0..t).filter(|&r| d.presence[l * t + r]).collect();
        let cols: Vec<Vec<f64>> = d.cols.iter().map(|c| rows.iter().map(|&r| c[l * t + r]).collect()).collect();
        reset_shared();
        let alone = backtest(&p, &cols, batch::BLOCK);
        for &j in &PER_LANE {
            for (i, &r) in rows.iter().enumerate() {
                let want = cells.iter().find(|c| c.0 == r && c.1 == l).map(|c| c.2[j]);
                let got = alone[j * rows.len() + i];
                if want.map_or(true, |w| !same(got, w)) {
                    return Some(format!("lane {l} alone: output {j} at row {r}: {got} != {want:?}"));
                }
            }
        }
        debug_assert!(k > *PER_LANE.last().unwrap_or(&0));
    }
    None
}

#[test]
#[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
fn fresh_on_the_panel_golden_in_every_schedule() {
    assert_eq!(check_panel_golden(1), None);
}

/// `fresh` is what the golden's story says: lane 3 has no row on Thursday
/// (UTC), so on Friday it is the one lane whose completed day is stale; lane 1
/// misses Tuesday's closing row and is fresh again on its next row.
#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn fresh_marks_the_stale_lane() {
    let (p, d, cells) = crate::panel_tests::read_golden("v13_timeframes");
    let t = d.rows;
    let day = |r: usize| (r / 48) as i64; // 30-minute rows from Monday 00:00 UTC
    let out = crate::panel_tests::batch(&p, &d);
    let fresh = |l: usize, r: usize| out[l * t + r]; // output 0
    let friday: Vec<usize> = (0..t).filter(|&r| day(r) == 4 && d.presence[3 * t + r]).collect();
    assert!(!friday.is_empty());
    for &r in &friday[..friday.len() - 1] {
        assert_eq!(fresh(3, r), 0.0, "lane 3 at row {r}: its Thursday never completed");
    }
    assert_eq!(fresh(3, *friday.last().unwrap()), 1.0, "Friday's 23:30 row completes the day");
    // lane 1's first row on Wednesday closes Tuesday by the gap rule, and is fresh
    let r = (0..t).find(|&r| day(r) == 2 && d.presence[t + r]).unwrap();
    assert_eq!((out[(d.lanes + 1) * t + r], fresh(1, r)), (1.0, 1.0), "row {r}"); // `closed`, `fresh`
    assert_eq!(cells.len(), d.presence.iter().filter(|&&b| b).count());
}

/// A bucket shorter than the bar (design 0018, §14): hourly buckets of a
/// 09:30-16:00 New York session, 45-minute bars from 10:00 on 4 and 5 March
/// 2024 and a 20:00 row on the 4th. The 15:15 bar (to 16:00) completes
/// 14:30-15:30, but 15:30-16:00 has ended by its end with no row, so it isn't
/// fresh, nor at 20:00, until the next session's 10:00 row. This is the case
/// that tells `t + bar` from `t`: compared at the row's start, 15:15 would be
/// fresh. Python pins the same values (`ShortBuckets`).
#[test]
fn fresh_with_a_bucket_shorter_than_the_bar() {
    let p = Program::load(golden_dir().join("..").join("fixtures").join("fresh_short_buckets.weir-ir")).unwrap();
    const MIN: f64 = 60_000_000.0;
    let day0 = 1_709_510_400_000_000.0; // 2024-03-04 00:00 UTC; New York is UTC-5 until 10 March
    let mut t: Vec<f64> = (0..8).map(|k| day0 + 15.0 * 60.0 * MIN + 45.0 * MIN * f64::from(k)).collect();
    t.push(day0 + 25.0 * 60.0 * MIN); // 20:00 New York
    t.extend((0..8).map(|k| day0 + 39.0 * 60.0 * MIN + 45.0 * MIN * f64::from(k)));
    let x: Vec<f64> = (0..t.len()).map(|i| i as f64).collect();
    let want = [0., 1., 1., 1., 1., 1., 1., 0., 0., 1., 1., 1., 1., 1., 1., 1., 0.];
    let cols = vec![t, x];
    for (what, got) in [("batch", backtest(&p, &cols, batch::BLOCK)), ("live", live(&p, &cols, None)),
                        ("restored at row 8", live(&p, &cols, Some(8)))] {
        assert_eq!(got, want, "{what}");
    }
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_fresh_across_lanes_is_caught() {
    assert_caught(Bug::FreshAcrossLanes, || check_panel_golden(97));
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_fresh_only_on_the_closing_row_is_caught() {
    // lane 0 has every closing row, so the single-instrument golden can't see it: lane 1 of the panel does
    assert_caught(Bug::FreshOnlyOnClosingRow, || check_panel_golden(97));
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_fresh_not_restored_is_caught() {
    // the batch and an unbroken live run don't restore anything: only a restart sees it
    assert_caught(Bug::FreshNotRestored, || check_panel_golden(5));
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_fresh_by_bucket_length_is_caught() {
    // the same on `fmod` buckets; on the session calendar, wrong across nights, the weekend and Thanksgiving
    assert_caught(Bug::FreshByBucketLength, || check_panel_golden(97));
}

/// A panel's first row outside the table is reported in time order, the
/// lowest lane on a tie, as Python reports it: in the dense and the long
/// layout alike (review of LUC-72).
#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn a_panels_row_outside_the_table_is_the_earliest_in_time() {
    let (p, cols, _) = read_golden("v12_xnys");
    let t = cols[0].len();
    let past = 4.0e15; // far past the table
    for (bad0, bad1, want) in [(10, 5, (5, 1)), (5, 10, (5, 0)), (7, 7, (7, 0))] {
        let mut lanes = [cols.clone(), cols.clone()];
        for (l, bad) in [(0, bad0), (1, bad1)] {
            for v in &mut lanes[l][0][bad..] {
                *v += past; // this row and the later ones: a lane's timestamps still rise
            }
        }
        let d = crate::panel_tests::Panel {
            lanes: 2,
            rows: t,
            cols: (0..cols.len()).map(|c| lanes[0][c].iter().chain(&lanes[1][c]).copied().collect()).collect(),
            presence: vec![true; 2 * t],
        };
        let refs: Vec<&[f64]> = d.cols.iter().map(Vec::as_slice).collect();
        let mut out = vec![0.0; p.outputs().len() * 2 * t];
        match p.backtest_panel(&refs, &d.presence, 2, t, &mut out) {
            Err(TickError::CalendarRange { row: Some(r), lane: Some(l), .. }) => assert_eq!((r, l), want, "dense"),
            other => panic!("dense: {other:?}"),
        }
        let (row, lane, long) = crate::panel_tests::long_cells(&d, 3);
        let refs: Vec<&[f64]> = long.iter().map(Vec::as_slice).collect();
        let mut out = vec![0.0; p.outputs().len() * row.len()];
        match p.backtest_panel_long(&refs, &row, &lane, 2, t, &mut out) {
            Err(TickError::CalendarRange { row: Some(r), lane: Some(l), .. }) => assert_eq!((r, l), want, "long"),
            other => panic!("long: {other:?}"),
        }
    }
}
