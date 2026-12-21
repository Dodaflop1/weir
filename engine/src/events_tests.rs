//! Event inputs (design 0023, phase 3): hand cases of §6 on the Rust API, the
//! parser's checks of IR 17's lines, and the planted bugs of §6 that only
//! Rust can hold, each caught by the golden files and then reverted.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::fs;
use std::path::PathBuf;

use crate::cs::{plant, Bug};
use crate::panel_tests::same;
use crate::{EventColumns, PanelStream, Program, Stream, TickError};

const H: f64 = 3_600_000_000.0;
const T0: f64 = 1_704_067_200_000_000.0;

fn golden(name: &str) -> String {
    let p: PathBuf = [env!("CARGO_MANIFEST_DIR"), "..", "tests", "golden", name].iter().collect();
    fs::read_to_string(p).unwrap()
}

fn hex(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s, 16).unwrap())
}

/// A `.events` file: per input, `(lane, values)` in the table's order (`values`: `known_at`, then the rest).
fn events(name: &str, inputs: usize) -> Vec<Vec<(Option<usize>, Vec<f64>)>> {
    let mut out = vec![Vec::new(); inputs];
    for line in golden(name).lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
        let (at, vals) = line.split_once(':').unwrap();
        let at: Vec<&str> = at.split_whitespace().collect();
        let lane = (at[1] != "-").then(|| at[1].parse().unwrap());
        out[at[0].parse::<usize>().unwrap()].push((lane, vals.split_whitespace().map(hex).collect()));
    }
    out
}

/// `(inputs, outputs)` rows of a `.golden` file.
fn rows(name: &str) -> Vec<(Vec<f64>, Vec<f64>)> {
    golden(name).lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()).map(|l| {
        let (i, o) = l.split_once("->").unwrap();
        (i.split_whitespace().map(hex).collect(), o.split_whitespace().map(hex).collect())
    }).collect()
}

/// `v17_events` live, every event pushed first, with a snapshot and restore before row `split`: whether every
/// output matches the golden file.
fn single_matches(split: usize) -> bool {
    let p = Program::from_ir(&golden("v17_events.weir-ir")).unwrap();
    let mut s = p.stream();
    for (k, rows) in events("v17_events.events", 2).iter().enumerate() {
        s.reserve_events(k, rows.len()).unwrap();
        for (_, v) in rows {
            s.push_event(k, v[0], &v[1..]).unwrap();
        }
    }
    let mut out = vec![0.0; p.outputs().len()];
    let mut ok = true;
    for (r, (ins, want)) in rows("v17_events.golden").iter().enumerate() {
        if r == split {
            s = Stream::restore(&p, &s.snapshot()).unwrap();
        }
        s.update_into(ins, &mut out).unwrap();
        ok &= out.iter().zip(want).all(|(&a, &b)| same(a, b));
    }
    ok
}

/// A present cell of a panel golden: its lane, inputs and outputs.
type Cell = (usize, Vec<f64>, Vec<f64>);

/// `v17_events_panel` live, as `engine/tests/golden.rs` runs it (instruments' events in listings until their
/// lanes appear): whether every present cell matches the golden file.
fn panel_matches() -> bool {
    let p = Program::from_ir(&golden("v17_events_panel.weir-ir")).unwrap();
    let text = golden("v17_events_panel.panel-golden");
    let mut lines = text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty());
    let head: Vec<usize> = lines.next().unwrap().split_whitespace().skip(1).step_by(2).map(|v| v.parse().unwrap())
        .collect();
    let (n, t) = (head[0], head[1]);
    let mut cells: Vec<Vec<Cell>> = vec![Vec::new(); t];
    for l in lines {
        let (at, rest) = l.split_once(':').unwrap();
        let at: Vec<usize> = at.split_whitespace().map(|v| v.parse().unwrap()).collect();
        let (i, o) = rest.split_once("->").unwrap();
        cells[at[0]].push((at[1], i.split_whitespace().map(hex).collect(), o.split_whitespace().map(hex).collect()));
    }
    let mut s: PanelStream = p.panel_stream();
    let mut listed: Vec<usize> = Vec::new();
    for (k, rows) in events("v17_events_panel.events", 2).iter().enumerate() {
        s.reserve_events(k, rows.len()).unwrap();
        for (lane, v) in rows {
            match lane {
                None => {
                    s.push_event(k, None, v[0], &v[1..]).unwrap();
                }
                Some(l) => {
                    let j = listed.iter().position(|x| x == l).unwrap_or_else(|| {
                        listed.push(*l);
                        listed.len() - 1
                    });
                    s.push_listing(j, k, v[0], &v[1..]).unwrap();
                }
            }
        }
    }
    let (n_in, k) = (p.inputs().len(), p.outputs().len());
    let mut lanes = 0;
    let mut ok = true;
    for row in &cells {
        let before = lanes;
        lanes = lanes.max(row.iter().map(|c| c.0 + 1).max().unwrap_or(0));
        let mut values = vec![f64::NAN; lanes * n_in];
        let mut presence = vec![false; lanes];
        for (l, ins, _) in row {
            values[l * n_in..(l + 1) * n_in].copy_from_slice(ins);
            presence[*l] = true;
        }
        let given: Vec<(usize, usize)> =
            (before..lanes).filter_map(|l| listed.iter().position(|&x| x == l).map(|j| (l, j))).collect();
        listed.retain(|l| !given.iter().any(|g| g.0 == *l));
        let mut out = vec![0.0; lanes * k];
        s.update_listings(&values, &presence, &given, &mut out).unwrap();
        for (l, _, want) in row {
            ok &= out[l * k..(l + 1) * k].iter().zip(want).all(|(&a, &b)| same(a, b));
        }
    }
    assert_eq!(lanes, n);
    ok
}

#[test]
fn a_global_input_stepped_once_per_lane_is_caught() {
    assert!(panel_matches());
    plant(Some(Bug::GlobalSteppedPerLane));
    let caught = !panel_matches();
    plant(None);
    assert!(caught, "the golden panel didn't catch a global input stepped once per lane");
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn the_queue_left_out_of_a_snapshot_is_caught() {
    assert!(single_matches(usize::MAX) && single_matches(3) && single_matches(40));
    plant(Some(Bug::EventQueueNotSaved));
    let caught = !single_matches(3);
    plant(None);
    assert!(caught, "a restart that lost the pending events wasn't caught");
}

/// `ev.a` held, its `lag` by one event, `new_count` and `age` in hours, on hourly rows (`bar` 1h).
fn hourly() -> Program {
    Program::from_ir(&hourly_text()).unwrap()
}

#[test]
fn an_event_on_a_bar_end_is_visible_and_one_microsecond_later_is_not() {
    let p = hourly();
    let mut s = p.stream();
    s.push_event(0, T0 + H, &[1.0]).unwrap();
    s.push_event(0, T0 + 2.0 * H + 1.0, &[2.0]).unwrap();
    let mut out = [0.0; 4];
    s.update_into(&[T0], &mut out).unwrap(); // ends at T0 + H: the first is visible
    assert_eq!((out[0], out[2], out[3]), (1.0, 1.0, 0.0));
    s.update_into(&[T0 + H], &mut out).unwrap(); // ends at T0 + 2H: the second is 1 us too late
    assert_eq!((out[0], out[2]), (1.0, 0.0));
    s.update_into(&[T0 + 2.0 * H], &mut out).unwrap();
    assert_eq!((out[0], out[1], out[2]), (2.0, 1.0, 1.0));
}

#[test]
fn the_reviewers_case_late_events_go_after_on_time_ones() {
    // A (known 07:30) pushed after the 07:00 row, B (known 08:30) on time: the 08:00 row takes B, then A, whose
    // time is the row's end, 09:00
    let p = hourly();
    let mut s = p.stream();
    let mut out = [0.0; 4];
    s.update_into(&[T0 + 7.0 * H], &mut out).unwrap();
    let a = s.push_event(0, T0 + 7.5 * H, &[1.0]).unwrap();
    let b = s.push_event(0, T0 + 8.5 * H, &[2.0]).unwrap();
    assert!(a.late && !b.late && (a.seq, b.seq) == (0, 1));
    s.update_into(&[T0 + 8.0 * H], &mut out).unwrap();
    let taken: Vec<(f64, u64)> = s.taken_events(0).map(|e| (e.e, e.seq)).collect();
    assert_eq!(taken, [(T0 + 8.5 * H, 1), (T0 + 9.0 * H, 0)]);
    assert_eq!((out[0], out[1], out[2], out[3]), (1.0, 2.0, 2.0, 0.0)); // A last, B one event ago, A's age 0
    // its replay: the event log (times as applied) as a table gives the same row
    let mut batch = [0.0; 8];
    let known = [T0 + 8.5 * H, T0 + 9.0 * H];
    let a_vals = [2.0, 1.0];
    let fields: [&[f64]; 1] = [&a_vals];
    let ev = [EventColumns { known_at: &known, fields: &fields, period: None, revision: None, lane: None }];
    p.backtest_events(&[&[T0 + 7.0 * H, T0 + 8.0 * H]], &ev, &mut batch).unwrap();
    assert_eq!((batch[1], batch[3], batch[5], batch[7]), (1.0, 2.0, 2.0, 0.0));
}

#[test]
fn three_settlements_in_one_daily_bar() {
    let p = Program::from_ir(&golden_text_daily()).unwrap();
    let mut s = p.stream();
    for (i, k) in [0.0, 8.0, 16.0].iter().enumerate() {
        s.push_event(0, T0 + k * H, &[i as f64]).unwrap();
    }
    let mut out = [0.0; 4];
    s.update_into(&[T0 - 24.0 * H + 1.0], &mut out).unwrap(); // ends 1 us after the first
    assert_eq!(out[2], 1.0);
    s.update_into(&[T0 + 1.0], &mut out).unwrap(); // the other two
    assert_eq!((out[0], out[1], out[2]), (2.0, 1.0, 2.0));
}

fn golden_text_daily() -> String {
    "weir-ir 17\nsignal s\ninput 0 t Time time\noutput 0 a Ratio\noutput 1 lag Ratio\noutput 2 new Ratio\n\
     output 3 age Ratio\ninputs 1\nevent 0 ev scope instrument bar 86400000000.0 delay 0.0 period 0 revision 0 \
     fields 1\nfield 0 0 a Ratio\nevprog 0 2\n  input 0 1 0.0\n  lag 1 0 1 1.0\nnodes 5\n\
     ev 0 5 0.0 0.0 0.0 0.0 0.0\nev 0 5 0.0 0.0 1.0 0.0 0.0\nev 0 5 0.0 4.0 -1.0 0.0 0.0\n\
     ev 0 5 0.0 1.0 -1.0 0.0 0.0\nconst 0 1 3600000000.0\noutputs 4 0 1 2 3\n".to_string()
}

#[test]
fn rows_closer_than_the_bar_and_pushes_out_of_order_are_rejected() {
    let p = hourly();
    let mut s = p.stream();
    let mut out = [0.0; 4];
    s.update_into(&[T0], &mut out).unwrap();
    let before = s.snapshot();
    assert!(matches!(s.update_into(&[T0 + H - 1.0], &mut out), Err(TickError::EventRow { .. })));
    s.push_event(0, T0 + 5.0, &[1.0]).unwrap();
    assert!(matches!(s.push_event(0, T0 + 4.0, &[1.0]), Err(TickError::EventTimeWentBack { .. })));
    assert!(matches!(s.push_event(0, f64::NAN, &[1.0]), Err(TickError::EventTime { .. })));
    assert!(matches!(s.push_event(0, T0 + 6.0, &[1.0, 2.0]), Err(TickError::EventValues { expected: 1, got: 2, .. })));
    assert!(matches!(s.push_event(3, T0 + 6.0, &[1.0]), Err(TickError::NoEventInput { input: 3, inputs: 1 })));
    assert_ne!(s.snapshot(), before); // the one accepted push
    assert_eq!(s.queued_events(0), 1);
}

#[test]
fn the_parser_checks_ir_17s_lines() {
    let ok = hourly_text();
    assert!(Program::from_ir(&ok).is_ok());
    let bad = |from: &str, to: &str, needle: &str| {
        let text = ok.replacen(from, to, 1);
        match Program::from_ir(&text) {
            Err(e) => assert!(e.to_string().contains(needle), "{to}: {e}"),
            Ok(_) => panic!("accepted: {to}"),
        }
    };
    bad("weir-ir 17", "weir-ir 16", "IR 17");
    bad("scope instrument", "scope sometimes", "expected `event");
    bad("bar 3600000000.0", "bar 0.5", "invalid bar");
    bad("delay 0.0", "delay -1.0", "invalid delay");
    bad("revision 0", "revision 1", "needs `period 1`");
    bad("fields 1", "fields 0", "1 to");
    bad("field 0 0 a Ratio", "field 0 1 a Ratio", "declare them in order");
    bad("evprog 0 2", "evprog 0 3", "");
    bad("ev 0 5 0.0 0.0 0.0 0.0 0.0", "ev 0 5 1.0 0.0 0.0 0.0 0.0", "not declared");
    bad("ev 0 5 0.0 0.0 0.0 0.0 0.0", "ev 0 5 0.0 0.0 7.0 0.0 0.0", "not in event input");
    bad("ev 0 5 0.0 0.0 0.0 0.0 0.0", "ev 0 5 0.0 9.0 0.0 0.0 0.0", "unknown kind");
    bad("ev 0 5 0.0 0.0 0.0 0.0 0.0", "ev 0 5 0.0 0.0 0.0 0.0 2.0", "mode");
    bad("ev 0 5 0.0 4.0 -1.0 0.0 0.0", "ev 0 5 0.0 4.0 -1.0 5.0 0.0", "invalid window");
    bad("  lag 1 0 1 1.0", "  ev 0 5 0.0 0.0 0.0 0.0 0.0", "outside the main program");
    bad("  lag 1 0 1 1.0", "  cs_rank 3 0 0 0 1 0.0", "in an event program");
    bad("  lag 1 0 1 1.0", "  input 0 1 3.0", "out of range"); // inputs: the field, `e`, `period`
    bad("const 0 1 3600000000.0", "evper 2 0 0 2 0.0 0.0", "outside an event program");
    bad("input 0 t Time time", "input 0 t Time", "needs `t <input>`");
    // a named timestamp input must be declared `time`; with one, the name is optional
    let named = ok.replacen("fields 1\n", "fields 1 t 0\n", 1);
    assert!(Program::from_ir(&named).is_ok());
    let untimed = named.replacen("input 0 t Time time", "input 0 t Time", 1);
    assert!(Program::from_ir(&untimed).unwrap_err().to_string().contains("isn't declared `time`"));
}

fn hourly_text() -> String {
    "weir-ir 17\nsignal s\ninput 0 t Time time\noutput 0 a Ratio\noutput 1 lag Ratio\noutput 2 new Ratio\n\
     output 3 age Ratio\ninputs 1\nevent 0 ev scope instrument bar 3600000000.0 delay 0.0 period 0 revision 0 \
     fields 1\nfield 0 0 a Ratio\nevprog 0 2\n  input 0 1 0.0\n  lag 1 0 1 1.0\nnodes 5\n\
     ev 0 5 0.0 0.0 0.0 0.0 0.0\nev 0 5 0.0 0.0 1.0 0.0 0.0\nev 0 5 0.0 4.0 -1.0 0.0 0.0\n\
     ev 0 5 0.0 1.0 -1.0 0.0 0.0\nconst 0 1 3600000000.0\noutputs 4 0 1 2 3\n".to_string()
}

/// A push to the lane one past the last is an error naming the lane, not a panic, and changes nothing: before any
/// lane exists, and once two do.
#[test]
fn a_push_to_the_lane_after_the_last_is_an_error() {
    let mut s = hourly().panel_stream();
    let mut out = [0.0; 8];
    for lanes in [0, 2] {
        if lanes > 0 {
            s.update(&[T0, T0], &[true, true], &mut out).unwrap();
        }
        let before = s.snapshot();
        for lane in [lanes, lanes + 1] {
            assert_eq!(s.push_event(0, Some(lane), T0 + 1.5 * H, &[1.0]),
                       Err(TickError::EventLane { input: 0, lane: Some(lane), lanes }));
        }
        assert_eq!(s.snapshot(), before, "{lanes} lanes: a refused push changed the state");
    }
    // the last lane takes it, with the first sequence number
    assert_eq!(s.push_event(0, Some(1), T0 + 1.5 * H, &[1.0]).map(|p| (p.seq, p.late)), Ok((0, false)));
}
