//! Design 0036, phase 5: pyramiding and partial exits (IR 32, §3.7, §3.8). Hand cases on the broker, the goldens
//! (`v32_scaling*`, which the Python engine wrote) in every block size and through snapshots, what the block refuses,
//! and the planted bugs of §8 that phase 5 can hold, each caught. (The Python suite checks random strategies bit for bit
//! against the Python engine, and the shared generator draws scaling brokers for the no-allocation, snapshot and
//! robustness tests.)

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use crate::broker::{Blocks, Broker, Scaling, N_ARGS, N_PARAMS};
use crate::cs::Bug;
use crate::kernels::NAN;
use crate::panel_tests::{assert_caught, check_goldens, golden_dir, same};
use crate::snapshot::{Reader, Writer};
use crate::trade_tests::replay_mismatch;
use crate::Program;

/// 100 units a trade with a 5% stop below the average: the params of a broker with `target_mode`, `frozen` levels and
/// `order` a commission of 1 per order.
fn params(target_mode: f64, entry_type: f64, frozen: f64) -> [f64; N_PARAMS] {
    [0.0, 0.0, 100.0, 1.0, 100_000.0, 0.0, 0.0, 0.0, 1.0, 2.0, target_mode, frozen, entry_type, 0.0, 0.0]
}

fn broker(p: &[f64; N_PARAMS], block: [f64; 5]) -> Broker {
    let args: Vec<usize> = (0..N_ARGS + 4).collect();
    let blocks = Blocks { scaling: Some(Scaling::new(&block).unwrap()), ..Blocks::default() };
    Broker::with_blocks(&args, p, None, blocks).unwrap()
}

/// One bar: its prices, the entry side, the exit (a fraction), the first target and the limit, then the first two legs'
/// fractions and the last two's levels. Returns the outputs.
fn bar(b: &mut Broker, ohlc: [f64; 4], entry: f64, exit: f64, limit: f64) -> Vec<f64> {
    let [o, h, l, c] = ohlc;
    b.step(&[o, h, l, c, entry, exit, -0.05, 0.1, limit, 0.0, NAN, 0.25, 0.25, 0.2, 0.3]);
    b.outputs().to_vec()
}

fn differs(what: &str, got: &[f64], want: &[(usize, f64)]) -> Option<String> {
    want.iter().find(|&&(j, w)| !same(got[j], w)).map(|&(j, w)| format!("{what}: output {j} is {}, not {w}", got[j]))
}

const FLAT: [f64; 4] = [10.0; 4];
// the outputs of a broker with three legs: the 18, two slots' units, two slots of four, then entries, entry_after,
// exit_size, leg_merged, three legs' units and two levels
const QTY1: usize = 18;
const ENTRIES: usize = 28;
const LEG1: usize = 32;

/// An add at 10.04 on 100 at 10.01: the average in the design's order of operations, to the bit.
fn average() -> Option<String> {
    let mut b = broker(&params(0.0, 0.0, 0.0), [2.0, 0.0, 1.0, 0.0, 0.0]);
    bar(&mut b, FLAT, 1.0, 0.0, NAN);
    bar(&mut b, [10.01; 4], 1.0, 0.0, NAN);
    let got = bar(&mut b, [10.04; 4], 0.0, 0.0, NAN);
    differs("average", &got, &[(0, 200.0), (1, (100.0 * 10.01 + 100.0 * 10.04) / 200.0), (20, 2.0)])
}

/// Three legs with a part first: four exits on one bar, the entry's commission in the last, and no leg twice.
fn four_exits() -> Option<String> {
    let mut b = broker(&params(2.0, 0.0, 0.0), [1.0, 1.0, 3.0, 2.0, 2.0]);
    bar(&mut b, FLAT, 1.0, 0.0, NAN);
    let held = bar(&mut b, FLAT, 0.0, 0.2, NAN);
    let got = bar(&mut b, [10.0, 14.0, 9.9, 13.0], 0.0, 0.0, NAN);
    differs("the legs", &held, &[(LEG1, 25.0), (LEG1 + 1, 25.0), (LEG1 + 2, 50.0), (ENTRIES + 2, 20.0)])
        .or_else(|| differs("four exits", &got, &[(5, 10.0), (6, 3.0), (7, -1.0), (QTY1, -20.0),
                                                  (15, 11.0), (17, 24.0), (QTY1 + 1, -25.0),
                                                  (20, 12.0), (22, 49.0), (23, -25.0),
                                                  (24, 13.0), (26, 88.0), (27, -30.0), (0, 0.0), (ENTRIES, 0.0)]))
}

/// The first leg fills on one bar and its level trades again on the next: nothing.
fn once() -> Option<String> {
    let mut b = broker(&params(2.0, 0.0, 1.0), [1.0, 0.0, 3.0, 2.0, 2.0]);
    bar(&mut b, FLAT, 1.0, 0.0, NAN);
    bar(&mut b, FLAT, 0.0, 0.0, NAN);
    let first = bar(&mut b, [10.0, 11.5, 10.0, 10.0], 0.0, 0.0, NAN);
    let again = bar(&mut b, [10.0, 11.5, 10.0, 10.0], 0.0, 0.0, NAN);
    differs("the first leg", &first, &[(0, 75.0), (5, 11.0)]).or_else(|| differs("again", &again, &[(0, 75.0), (5, NAN)]))
}

/// A limit add at 9.40 under a stop at 9.50: the stop is reached first, and the add goes with its position. Then one at
/// 9.60: it fills first, the legs are those of the larger position, and at the close the levels follow the average.
fn resting_adds() -> Option<String> {
    let new = || {
        let mut b = broker(&params(2.0, 1.0, 1.0), [2.0, 0.0, 3.0, 2.0, 2.0]);
        bar(&mut b, FLAT, 1.0, 0.0, 10.0);
        b
    };
    let mut b = new();
    bar(&mut b, FLAT, 1.0, 0.0, 9.4);
    let gone = bar(&mut b, [10.0, 10.1, 9.3, 9.45], 0.0, 0.0, NAN);
    let after = bar(&mut b, [9.45, 9.5, 9.3, 9.45], 0.0, 0.0, NAN);
    let mut b = new();
    bar(&mut b, FLAT, 1.0, 0.0, 9.6);
    let added = bar(&mut b, [10.0, 10.1, 9.55, 10.0], 0.0, 0.0, NAN);
    let avg = (100.0 * 10.0 + 100.0 * 9.6) / 200.0;
    differs("the stop first", &gone, &[(0, 0.0), (4, NAN), (5, 9.5), (8, 0.0)])
        .or_else(|| differs("after it", &after, &[(0, 0.0), (4, NAN)]))
        .or_else(|| differs("the add", &added, &[(0, 200.0), (1, avg), (4, 9.6), (10, avg * 0.95), (11, avg * 1.1),
                                                 (ENTRIES, 2.0), (LEG1, 50.0), (LEG1 + 2, 100.0)]))
}

/// A leg without units until an add inside the bar gives it some fills only on the rest of the bar's path.
fn after_an_add() -> Option<String> {
    let run = |last: [f64; 4]| {
        let mut b = broker(&params(2.0, 1.0, 0.0), [2.0, 0.0, 2.0, 2.0, 0.0]);
        let mut step = |[o, h, l, c]: [f64; 4], entry: f64, limit: f64, x: f64| {
            b.step(&[o, h, l, c, entry, 0.0, -0.5, 0.05, limit, 0.0, NAN, x, NAN, 0.5, NAN]);
            b.outputs().to_vec()
        };
        step([100.0; 4], 1.0, 99.0, 0.0);
        step([100.0, 100.0, 99.0, 100.0], 0.0, NAN, 0.0);
        step([100.0; 4], 1.0, 99.0, 0.5);
        step(last, 0.0, NAN, 0.0)
    };
    differs("the level passed before the add", &run([105.0, 105.0, 99.0, 100.0]), &[(0, 200.0), (4, 99.0), (5, NAN)])
        .or_else(|| differs("the close passes it", &run([100.0, 104.2, 95.0, 104.0]),
                            &[(0, 100.0), (4, 99.0), (5, 99.0 * 1.05), (6, 2.0)]))
}

fn hand_mismatch() -> Option<String> {
    average().or_else(four_exits).or_else(once).or_else(resting_adds).or_else(after_an_add)
}

/// The golden's strategy with a daily loss limit of 20 on closed trades only, on its data: the exit that reaches the
/// limit may be a part or a leg, and what it left is closed at the same price (design 0037, §3.2).
fn realized_limit() -> Option<String> {
    let text = std::fs::read_to_string(golden_dir().join("v32_scaling.weir-ir")).unwrap();
    let edited: Vec<String> = text.lines().map(|l| {
        if !l.starts_with("broker ") {
            return l.to_string();
        }
        let mut t: Vec<String> = l.split(' ').map(String::from).collect();
        // the 18 first params, entry orders' 2, trade management's 5, then the account rules' (daily: the fifth)
        let daily = 2 + t[1].parse::<usize>().unwrap() + 1 + 18 + 2 + 5 + 4;
        assert_eq!((t[daily].as_str(), t[daily + 1].as_str()), ("150.0", "0.0"));
        (t[daily], t[daily + 1]) = ("20.0".into(), "1.0".into());
        t.join(" ")
    }).collect();
    let p = Program::from_ir(&edited.join("\n")).unwrap();
    let at = |name: &str| p.outputs().iter().position(|o| o.name == name).unwrap();
    let (event, position, second) = (at("eval_event"), at("position"), at("exit2_reason"));
    let golden = std::fs::read_to_string(golden_dir().join("v32_scaling.golden")).unwrap();
    let (mut s, mut out, mut seen) = (p.stream(), vec![0.0; p.outputs().len()], 0);
    for (r, l) in golden.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()).enumerate() {
        let row: Vec<f64> = l.split_once("->").unwrap().0.split_whitespace()
            .map(|h| f64::from_bits(u64::from_str_radix(h, 16).unwrap())).collect();
        s.update_into(&row, &mut out).unwrap();
        if out[event] == 1.0 {
            if out[position] != 0.0 {
                return Some(format!("row {r}: {} units kept after the daily limit", out[position]));
            }
            seen += usize::from(out[second] == 8.0);
        }
    }
    if seen == 0 { Some("no part or leg reached the limit".into()) } else { None }
}

fn goldens_mismatch() -> Option<String> {
    replay_mismatch("v32_scaling").or_else(check_goldens)
}

#[test]
fn scaling_hand_cases() {
    assert_eq!(hand_mismatch(), None);
}

#[test]
#[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
fn the_scaling_goldens_hold() {
    assert_eq!(goldens_mismatch(), None);
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_scaling_bugs_are_caught() {
    for bug in [Bug::AddAverageReordered, Bug::EntryCommissionOnFirstPart, Bug::LegFillsTwice, Bug::LegsNotResizedByAdd,
                Bug::LevelsKeptAfterAdd, Bug::AddBeforeTheStop, Bug::AddKeptAfterExit, Bug::HeldFromOpenAfterAdd] {
        assert_caught(bug, hand_mismatch);
    }
    for bug in [Bug::AddAverageReordered, Bug::EntryCommissionOnFirstPart, Bug::LegsNotResizedByAdd,
                Bug::LevelsKeptAfterAdd, Bug::AddKeptAfterExit] {
        assert_caught(bug, goldens_mismatch);
    }
    assert_caught(Bug::RestKeptAfterBreach, realized_limit);
}

#[test]
fn the_scaling_block_is_checked() {
    let bad = [[1.0, 0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0, 0.0], [17.0, 0.0, 1.0, 0.0, 0.0],
               [2.5, 0.0, 1.0, 0.0, 0.0], [2.0, 2.0, 1.0, 0.0, 0.0], [2.0, 0.0, 4.0, 1.0, 1.0],
               [2.0, 0.0, 2.0, 0.0, 0.0], [2.0, 0.0, 1.0, 1.0, 0.0], [NAN, 0.0, 1.0, 0.0, 0.0]];
    for b in bad {
        assert!(Scaling::new(&b).is_err(), "{b:?}");
    }
    assert!(Scaling::new(&[2.0]).is_err());
    let args: Vec<usize> = (0..N_ARGS + 4).collect();
    let refused = |p: [f64; N_PARAMS], block: [f64; 5]| {
        let blocks = Blocks { scaling: Some(Scaling::new(&block).unwrap()), ..Blocks::default() };
        Broker::with_blocks(&args, &p, None, blocks).unwrap_err()
    };
    let legs = [1.0, 0.0, 2.0, 2.0, 0.0];
    assert!(refused(params(0.0, 0.0, 0.0), legs).contains("legs need a target"));
    assert!(refused(params(2.0, 0.0, 0.0), [1.0, 0.0, 2.0, 3.0, 0.0]).contains("a tick grid"));
    let mut pins = params(2.0, 0.0, 0.0);
    pins[13] = 1.0; // a breakeven that moves the target
    assert!(refused(pins, legs).contains("no breakeven that moves it"));
    // an older file can't have the bit
    let text = std::fs::read_to_string(golden_dir().join("v32_scaling.weir-ir")).unwrap();
    let e = Program::from_ir(&text.replace("weir-ir 32", "weir-ir 31")).unwrap_err().to_string();
    assert!(e.contains("scaling (design 0036), needs IR 32 or later"), "{e}");
}

#[test]
fn a_state_no_stream_can_be_in_is_refused() {
    let new = || broker(&params(2.0, 0.0, 0.0), [2.0, 1.0, 2.0, 2.0, 0.0]);
    let mut b = new();
    bar(&mut b, FLAT, 1.0, 0.0, NAN);
    bar(&mut b, FLAT, 0.0, 0.0, NAN);
    let mut bytes = [0u8; 512];
    let mut w = Writer::new(&mut bytes);
    b.save(&mut w);
    let n = w.written();
    assert!(new().load(&mut Reader::body(&bytes[..n])).is_ok());
    // the block's own state: entries, the part, two lots, four first values, then one leg's flag and four values
    let block = n - (8 * 8 + 1 + 4 * 8);
    for (at, v) in [(0, 3.0), (0, 0.0), (0, 1.5), (8, -1.0), (8 * 8 + 1, -1.0), (8 * 8 + 1, f64::INFINITY)] {
        let mut bad = bytes;
        bad[block + at..block + at + 8].copy_from_slice(&f64::to_le_bytes(v));
        assert!(new().load(&mut Reader::body(&bad[..n])).is_err(), "{v} at {at}");
    }
}
