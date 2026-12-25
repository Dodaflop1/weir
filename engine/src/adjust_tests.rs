//! Adjusted prices (design 0020, phase 2): the adjust kernel on the Rust API, IR 18's `adjust` op and `actions`
//! input, the capacity of §6.1 and the checks on an action's fields, and the planted bugs only Rust can hold, each
//! caught by the `v18_adjusted` golden files and then reverted. Rust == Python on random programs is checked from
//! Python (`tests/test_adjusted_rust.py`).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::fs;
use std::path::PathBuf;

use crate::cs::{plant, Bug};
use crate::ir::MAX_VERSION;
use crate::panel_tests::same;
use crate::{EventColumns, Program, Stream, TickError};

const D: f64 = 86_400_000_000.0;
const T0: f64 = 1_704_067_200_000_000.0;

fn golden(name: &str) -> String {
    let p: PathBuf = [env!("CARGO_MANIFEST_DIR"), "..", "tests", "golden", name].iter().collect();
    fs::read_to_string(p).unwrap()
}

fn hex(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s, 16).unwrap())
}

/// The actions of a `.events` file: `known_at`, then `effective`, `split`, `cash`, `roll`.
fn actions(name: &str) -> Vec<Vec<f64>> {
    golden(name).lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| l.split_once(':').unwrap().1.split_whitespace().map(hex).collect()).collect()
}

/// `(inputs, outputs)` rows of a `.golden` file.
fn rows(name: &str) -> Vec<(Vec<f64>, Vec<f64>)> {
    golden(name).lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()).map(|l| {
        let (i, o) = l.split_once("->").unwrap();
        (i.split_whitespace().map(hex).collect(), o.split_whitespace().map(hex).collect())
    }).collect()
}

/// The golden program `name` (`v18_adjusted`, `v33_back_adjusted`) live, each action pushed just before the first row that can see it, with a snapshot and restore
/// before row `split`: whether every output matches the golden file.
fn live_matches(name: &str, split: usize) -> bool {
    let p = Program::from_ir(&golden(&format!("{name}.weir-ir"))).unwrap();
    let acts = actions(&format!("{name}.events"));
    let mut s = p.stream();
    let mut out = vec![0.0; p.outputs().len()];
    let (mut ok, mut next) = (true, 0);
    for (r, (ins, want)) in rows(&format!("{name}.golden")).iter().enumerate() {
        if r == split {
            s = Stream::restore(&p, &s.snapshot()).unwrap();
        }
        while next < acts.len() && acts[next][0] <= ins[0] {
            s.push_event(0, acts[next][0], &acts[next][1..]).unwrap();
            next += 1;
        }
        s.update_into(ins, &mut out).unwrap();
        ok &= out.iter().zip(want).all(|(&a, &b)| same(a, b));
    }
    ok
}

fn single_matches(split: usize) -> bool {
    live_matches("v18_adjusted", split)
}

/// `v18_adjusted`'s backtest: whether it matches the golden file.
fn backtest_matches() -> bool {
    let p = Program::from_ir(&golden("v18_adjusted.weir-ir")).unwrap();
    let rows = rows("v18_adjusted.golden");
    let acts = actions("v18_adjusted.events");
    let col = |j: usize| -> Vec<f64> { rows.iter().map(|r| r.0[j]).collect() };
    let inputs: Vec<Vec<f64>> = (0..5).map(col).collect();
    let refs: Vec<&[f64]> = inputs.iter().map(Vec::as_slice).collect();
    let known: Vec<f64> = acts.iter().map(|a| a[0]).collect();
    let fields: Vec<Vec<f64>> = (1..5).map(|j| acts.iter().map(|a| a[j]).collect()).collect();
    let frefs: Vec<&[f64]> = fields.iter().map(Vec::as_slice).collect();
    let ev = [EventColumns { known_at: &known, fields: &frefs, period: None, revision: None, lane: None }];
    let (t, k) = (rows.len(), p.outputs().len());
    let mut out = vec![0.0; t * k];
    p.backtest_events(&refs, &ev, &mut out).unwrap();
    rows.iter().enumerate().all(|(i, (_, want))| (0..k).all(|j| same(out[j * t + i], want[j])))
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn the_pending_actions_left_out_of_a_snapshot_are_caught() {
    let splits = [6, 30, 52, 68, 101];
    assert!(single_matches(usize::MAX) && splits.iter().all(|&k| single_matches(k)));
    plant(Some(Bug::PendingActionsNotSaved));
    let caught = splits.iter().any(|&k| !single_matches(k));
    plant(None);
    assert!(caught, "a restart that lost the pending actions wasn't caught");
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn an_action_applied_when_it_becomes_visible_is_caught() {
    assert!(backtest_matches() && single_matches(usize::MAX));
    plant(Some(Bug::ActionAppliedWhenVisible));
    let caught = !backtest_matches() && !single_matches(usize::MAX);
    plant(None);
    assert!(caught, "an action applied before its effective time wasn't caught");
}

/// The adjust kernel's four channels as outputs: the product of the splits, of the rolls, the cash due on the
/// row and the row's step.
fn channels_text() -> String {
    "weir-ir 18\nsignal channels\ninput 0 t Time time\noutput 0 q Ratio\noutput 1 r Ratio\noutput 2 d Price\n\
     output 3 s Ratio\ninputs 1\nevent 0 actions scope instrument bar 0.0 delay 0.0 period 0 revision 0 fields 4\n\
     field 0 0 effective Time time\nfield 0 1 split Ratio\nfield 0 2 cash Price\nfield 0 3 roll Ratio\nevprog 0 0\n\
     nodes 4\nadjust 0 2 0.0 0.0\nadjust 0 2 0.0 1.0\nadjust 0 2 0.0 2.0\nadjust 0 2 0.0 3.0\noutputs 4 0 1 2 3\n"
        .to_string()
}

#[test]
fn hand_case_of_the_kernel() {
    let p = Program::from_ir(&channels_text()).unwrap();
    assert_eq!(p.ir_version(), 18);
    let actions = p.event_input("actions").unwrap();
    let mut s = p.stream();
    // effective before the data, announced after its first row: absorbed whenever it is seen
    s.push_event(actions, T0 + D, &[T0 - D, 3.0, 0.0, 1.0]).unwrap();
    // a split and a dividend due together, announced early; a roll effective between rows
    s.push_event(actions, T0 + D, &[T0 + 3.0 * D, 2.0, 0.0, 1.0]).unwrap();
    s.push_event(actions, T0 + D, &[T0 + 3.0 * D, 1.0, 0.5, 1.0]).unwrap();
    s.push_event(actions, T0 + 2.0 * D, &[T0 + 3.5 * D, 1.0, 0.0, 1.25]).unwrap();
    let mut out = [0.0; 4];
    let mut got = Vec::new();
    for i in 0..6 {
        s.update_into(&[T0 + i as f64 * D], &mut out).unwrap();
        got.push(out);
    }
    assert_eq!(got[0], [1.0, 1.0, 0.0, 1.0]);
    assert_eq!(got[1], [1.0, 1.0, 0.0, 1.0]); // the absorbed split: nothing moves
    assert_eq!(got[3], [2.0, 1.0, 0.5, 2.0]);
    assert_eq!(got[4], [2.0, 1.25, 0.0, 0.8]); // the roll, effective in the night before row 4
    assert_eq!(got[5], [2.0, 1.25, 0.0, 1.0]);
    let st = s.adjust_state().unwrap();
    assert_eq!((st[0], st[1], st[2], st[7]), (T0, 2.0, 1.25, 0.0));
    // the live checks' memory is state: it survives a snapshot
    assert!(s.set_adjust_memo(10.5, 1.0));
    let back = Stream::restore(&p, &s.snapshot()).unwrap();
    assert_eq!(back.adjust_state().unwrap()[5..7], [10.5, 1.0]);
}

/// Nine actions known at `T0`, effective from `T0 + 10 D`: nine pending after the first row.
fn nine() -> Vec<[f64; 5]> {
    (0..9).map(|i| [T0, T0 + (10 + i) as f64 * D, 2.0, 0.0, 1.0]).collect()
}

#[test]
fn the_capacity_is_eight_unless_reserved_live_and_in_a_backtest() {
    let p = Program::from_ir(&channels_text()).unwrap();
    let mut s = p.stream();
    for a in nine() {
        s.push_event(0, a[0], &a[1..]).unwrap();
    }
    let before = s.snapshot();
    let mut out = [0.0; 4];
    assert_eq!(s.update_into(&[T0], &mut out),
               Err(TickError::ActionsFull { event: 0, lane: None, row: None, capacity: 8 }));
    assert_eq!(s.snapshot(), before, "a refused update changed the stream");
    assert_eq!(s.reserve_actions(0), Err(TickError::ActionCapacity { capacity: 0 }));
    s.reserve_actions(9).unwrap();
    s.update_into(&[T0], &mut out).unwrap();
    assert_eq!(s.adjust_state().unwrap()[7], 9.0);
    // the backtest refuses the same row, unless given the same room
    let acts = nine();
    let known: Vec<f64> = acts.iter().map(|a| a[0]).collect();
    let fields: Vec<Vec<f64>> = (1..5).map(|j| acts.iter().map(|a| a[j]).collect()).collect();
    let frefs: Vec<&[f64]> = fields.iter().map(Vec::as_slice).collect();
    let ev = [EventColumns { known_at: &known, fields: &frefs, period: None, revision: None, lane: None }];
    let t: Vec<f64> = (0..3).map(|i| T0 + i as f64 * D).collect();
    let mut batch = vec![0.0; 12];
    assert_eq!(p.backtest_events(&[&t], &ev, &mut batch),
               Err(TickError::ActionsFull { event: 0, lane: None, row: Some(0), capacity: 8 }));
    p.backtest_events_with_actions(&[&t], &ev, 9, &mut batch).unwrap();
    assert_eq!(p.backtest_events_with_actions(&[&t], &ev, 0, &mut batch),
               Err(TickError::ActionCapacity { capacity: 0 }));
    // `warmup` checks its history the same way, and changes nothing when it refuses
    let mut w = p.stream();
    for a in nine() {
        w.push_event(0, a[0], &a[1..]).unwrap();
    }
    let before = w.snapshot();
    assert_eq!(w.warmup(&[&t]), Err(TickError::ActionsFull { event: 0, lane: None, row: Some(0), capacity: 8 }));
    assert_eq!(w.snapshot(), before);
    // an action announced on its own effective row never takes a slot
    let mut q = p.stream();
    for i in 0..20 {
        q.push_event(0, T0 + i as f64 * D, &[T0 + i as f64 * D, 2.0, 0.0, 1.0]).unwrap();
        q.update_into(&[T0 + i as f64 * D], &mut out).unwrap();
    }
    assert_eq!(out[0], 2f64.powi(19)); // the first is absorbed: effective at the first row
}

#[test]
fn a_panel_reserves_every_lane_and_lanes_added_later() {
    let p = Program::from_ir(&channels_text()).unwrap();
    let mut s = p.panel_stream();
    let mut out = vec![0.0; 8];
    s.update(&[T0, T0], &[true, true], &mut out).unwrap();
    for a in nine() {
        s.push_event(0, Some(1), a[0] + 1.0, &a[1..]).unwrap();
    }
    let at = T0 + D;
    assert_eq!(s.update(&[at, at], &[true, true], &mut out),
               Err(TickError::ActionsFull { event: 0, lane: Some(1), row: None, capacity: 8 }));
    s.reserve_actions(9).unwrap();
    s.update(&[at, at], &[true, true], &mut out).unwrap();
    for a in nine() {
        s.push_listing(0, 0, a[0] + 2.0, &a[1..]).unwrap();
    }
    let mut out3 = vec![0.0; 12];
    s.update_listings(&[at + D, at + D, at + D], &[true, true, true], &[(2, 0)], &mut out3).unwrap();
    assert_eq!(s.adjust_state(2).unwrap()[7], 9.0);
}

#[test]
fn an_action_with_an_invalid_field_is_refused() {
    let p = Program::from_ir(&channels_text()).unwrap();
    let mut s = p.stream();
    let bad = |field: usize, value: f64| {
        let mut v = [T0 + D, 2.0, 0.0, 1.0];
        v[field] = value;
        v
    };
    for (field, value) in [(0, f64::NAN), (0, f64::INFINITY), (0, T0 + 0.5), (0, 1e16), (1, 0.0), (1, -2.0), (1, f64::NAN), (2, -0.5),
                           (2, f64::INFINITY), (3, 0.0)] {
        let before = s.snapshot();
        let got = s.push_event(0, T0, &bad(field, value));
        assert!(matches!(got, Err(TickError::ActionValue { input: 0, row: None, field: f, .. }) if f == field),
                "{field} {value}: {got:?}");
        assert_eq!(s.snapshot(), before);
    }
    s.push_event(0, T0, &bad(2, 0.0)).unwrap(); // a split with no dividend: cash 0
    // a table is checked the same way, naming its row
    let known = [T0, T0];
    let (e, q, c, r) = ([T0, T0 + D], [2.0, 0.0], [0.0, 0.0], [1.0, 1.0]);
    let fields: [&[f64]; 4] = [&e, &q, &c, &r];
    let ev = [EventColumns { known_at: &known, fields: &fields, period: None, revision: None, lane: None }];
    let mut out = [0.0; 4];
    assert!(matches!(p.backtest_events(&[&[T0]], &ev, &mut out),
                     Err(TickError::ActionValue { row: Some(1), field: 1, .. })));
}

#[test]
fn the_parser_checks_ir_18s_lines() {
    let ok = channels_text();
    let bad = |from: &str, to: &str, needle: &str| {
        let text = ok.replacen(from, to, 1);
        match Program::from_ir(&text) {
            Err(e) => assert!(e.to_string().contains(needle), "{to}: {e}"),
            Ok(_) => panic!("accepted: {to}"),
        }
    };
    bad("weir-ir 18", "weir-ir 17", "invalid bar");
    bad("adjust 0 2 0.0 0.0", "adjust 0 2 0.0 4.0", "unknown channel");
    bad("adjust 0 2 0.0 0.0", "adjust 0 2 1.0 0.0", "not declared");
    bad("adjust 0 2 0.0 0.0", "adjust 0 1 0.0", "2 params");
    bad("field 0 1 split Ratio", "field 0 1 ratio Ratio", "isn't an `actions` input");
    bad("field 0 2 cash Price", "field 0 2 cash Ratio", "isn't an `actions` input");
    bad("scope instrument", "scope global", "isn't an `actions` input");
    bad("event 0 actions", "event 0 acts", "invalid bar");
    // `bar 0.0` belongs to the actions input alone: one with another shape is refused even when nothing reads it
    let other = ok.replacen("field 0 3 roll Ratio", "field 0 3 roll Ratio\nfield 0 4 extra Ratio", 1)
        .replacen("fields 4", "fields 5", 1)
        .replacen("nodes 4\nadjust 0 2 0.0 0.0\nadjust 0 2 0.0 1.0\nadjust 0 2 0.0 2.0\nadjust 0 2 0.0 3.0\n\
                   outputs 4 0 1 2 3", "nodes 1\nconst 0 1 1.0\noutputs 4 0 0 0 0", 1);
    assert!(Program::from_ir(&other).unwrap_err().to_string().contains("only the `actions` input"), "{other}");
    let ir17 = "weir-ir 17\nsignal s\ninput 0 t Time time\noutput 0 v Ratio\ninputs 1\nnodes 1\nadjust 0 2 0.0 0.0\n\
                output 0\n";
    assert!(Program::from_ir(ir17).unwrap_err().to_string().contains("needs IR 18"));
}

/// A dividend folded with a split that takes effect after it is in the shares of its own day: over the split's q. One
/// at the split's time, or after it, is in the new shares already.
#[test]
fn a_dividend_before_a_split_on_one_row_is_divided_by_it() {
    let p = Program::from_ir(&channels_text()).unwrap();
    let mut s = p.stream();
    for (day, split, cash, roll) in [(4.0, 2.0, 0.0, 1.0), (3.0, 1.0, 1.0, 1.0), (4.0, 1.0, 0.25, 1.0), // any order
                                     (5.0, 4.0, 0.0, 1.0), (6.0, 1.0, 0.125, 1.0), (7.0, 1.0, 0.0, 1.25)] {
        s.push_event(0, T0, &[T0 + day * D, split, cash, roll]).unwrap();
    }
    let mut out = [0.0; 4];
    s.update_into(&[T0 + D], &mut out).unwrap();
    let mut s = Stream::restore(&p, &s.snapshot()).unwrap();
    s.update_into(&[T0 + 8.0 * D], &mut out).unwrap(); // the days between have no row
    assert_eq!(out, [8.0, 1.25, 1.0 / 8.0 + 0.25 / 4.0 + 0.125, 2.0 * 4.0 / 1.25]);
}

/// The offset of back-adjusted prices (phase 5) as an output: channel 4 of an `actions` input with a `gap` field.
fn gap_text(version: u32) -> String {
    format!("weir-ir {version}\nsignal gaps\ninput 0 t Time time\noutput 0 g Price\ninputs 1\n\
             event 0 actions scope instrument bar 0.0 delay 0.0 period 0 revision 0 fields 5\n\
             field 0 0 effective Time time\nfield 0 1 split Ratio\nfield 0 2 cash Price\nfield 0 3 roll Ratio\n\
             field 0 4 gap Price\nevprog 0 0\nnodes 1\nadjust 0 2 0.0 4.0\noutputs 1 0\n")
}

#[test]
fn hand_case_of_the_gaps() {
    let p = Program::from_ir(&gap_text(MAX_VERSION)).unwrap();
    let mut s = p.stream();
    s.push_event(0, T0 + D, &[T0 - D, 1.0, 0.0, 1.0, 9.0]).unwrap(); // before the data: absorbed
    s.push_event(0, T0 + D, &[T0 + 3.0 * D, 1.0, 0.0, 1.0, 2.5]).unwrap();
    s.push_event(0, T0 + D, &[T0 + 3.5 * D, 1.0, 0.0, 1.0, -4.0]).unwrap();
    let mut got = Vec::new();
    for i in 0..5 {
        if i == 3 {
            s = Stream::restore(&p, &s.snapshot()).unwrap(); // with two rolls pending
        }
        let mut out = [0.0];
        s.update_into(&[T0 + i as f64 * D], &mut out).unwrap();
        got.push(out[0]);
    }
    assert_eq!(got, [0.0, 0.0, 0.0, 2.5, -1.5]);
    assert_eq!(s.adjust_state().unwrap()[8], -1.5);
    let e = s.push_event(0, T0 + 5.0 * D, &[T0 + 6.0 * D, 1.0, 0.0, 1.0, f64::NAN]).unwrap_err();
    assert!(matches!(e, TickError::ActionValue { field: 4, .. }), "{e}");
    assert!(e.to_string().contains("gap"), "{e}");
}

#[test]
fn a_gap_field_needs_its_ir_and_its_channel_the_field() {
    let needs = format!("needs IR {MAX_VERSION}");
    for (text, want) in [
        (gap_text(27), "unknown channel 4"),
        (gap_text(27).replace("0.0 4.0", "0.0 1.0"), &needs),
        (gap_text(MAX_VERSION).replace("fields 5", "fields 4").replace("field 0 4 gap Price\n", ""), "has no `gap` field"),
        (gap_text(MAX_VERSION).replace("0.0 4.0", "0.0 5.0"), "unknown channel 5 (0 to 4)"),
        (gap_text(MAX_VERSION).replace("gap Price", "gap Ratio"), "isn't an `actions` input"),
    ] {
        let e = Program::from_ir(&text).unwrap_err().to_string();
        assert!(e.contains(want), "{want}: {e}");
    }
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn planted_gap_bugs_are_caught() {
    let splits = [6, 30, 52, 68, 101];
    let good = || live_matches("v33_back_adjusted", usize::MAX)
        && splits.iter().all(|&k| live_matches("v33_back_adjusted", k));
    assert!(good());
    for bug in [Bug::GapsNotSaved, Bug::GapAddedWhenTaken, Bug::ActionAppliedWhenVisible, Bug::PendingActionsNotSaved] {
        plant(Some(bug));
        let caught = !good();
        plant(None);
        assert!(caught, "{bug:?} wasn't caught by v33_back_adjusted");
    }
}

#[test]
fn a_chain_with_gaps_is_refused() {
    let text = golden("v26_futures_legs.weir-ir").replace("weir-ir 26", &format!("weir-ir {MAX_VERSION}"));
    Program::from_ir(&text).unwrap();
    let gaps = text.replace("fields 4\n", "fields 5\n")
        .replace("field 0 3 roll Ratio\n", "field 0 3 roll Ratio\nfield 0 4 gap Price\n");
    assert_ne!(gaps, text);
    let e = Program::from_ir(&gaps).unwrap_err().to_string();
    assert!(e.contains("rolls by ratio"), "{e}");
}
