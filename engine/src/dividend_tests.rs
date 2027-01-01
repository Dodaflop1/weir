//! Design 0020, phase 4: cash dividends in the broker (§6.3). Hand cases on the broker itself, then each planted bug
//! caught by them and by the `v28_dividends` golden (the Python suite checks the same runs bit for bit against the
//! Python engine).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::fs;
use std::path::PathBuf;

use crate::broker::{Blocks, Broker, N_PARAMS, O_SPLIT_TEST_OUTPUTS};
use crate::cs::{plant, Bug};
use crate::panel_tests::same;
use crate::snapshot::{Reader, Writer};
use crate::Program;

const NAN: f64 = f64::NAN;
const BUGS: [Bug; 6] = [Bug::DividendCreditsShorts, Bug::DividendAfterTheOpen, Bug::DividendBeforeSplit,
                        Bug::DividendMovesLevels, Bug::DividendNotInTrade, Bug::DividendNotSaved];

/// `units(100)` with absolute frozen stops and targets, splits and dividends, capital 10,000.
fn broker() -> Broker {
    let mut p = [0.0; N_PARAMS];
    p[2] = 100.0; // units(100)
    p[3] = 1.0; // point value
    p[4] = 10_000.0; // capital
    p[9] = 1.0; // stop: an absolute price
    p[10] = 1.0; // target: an absolute price
    p[11] = 1.0; // frozen
    Broker::with_blocks(&[0; 13], &p, None, Blocks { split: true, dividend: true, ..Blocks::default() }).unwrap()
}

/// One flat bar at `px`: the entry, the exit, the bar's split and its dividend.
fn bar(b: &mut Broker, px: f64, entry: f64, exit: f64, q: f64, d: f64) -> [f64; 15] {
    let (stop, target) = if entry > 0.0 { (5.0, 20.0) } else { (20.0, 5.0) };
    b.step(&[px, px, px, px, entry, exit, stop, target, NAN, NAN, NAN, q, d]);
    let mut out = [NAN; 15];
    out.copy_from_slice(&b.out[..O_SPLIT_TEST_OUTPUTS]);
    out
}

/// A round trip on `side` at $10 across a 2-for-1 split with a $0.50 dividend, then a $0.25 one on the bar whose open
/// closes it, a snapshot between them: (cash after the first, stop, target, cash at the end, the trade's P&L).
fn round_trip(side: f64) -> [f64; 5] {
    let mut b = broker();
    bar(&mut b, 10.0, side, NAN, 1.0, 0.0);
    bar(&mut b, 10.0, 0.0, NAN, 1.0, 0.0);
    let a = bar(&mut b, 4.5, 0.0, 1.0, 2.0, 0.5);
    let mut bytes = [0u8; 512];
    b.save(&mut Writer::new(&mut bytes));
    let mut c = broker();
    c.load(&mut Reader::body(&bytes)).unwrap();
    let z = bar(&mut c, 4.25, 0.0, NAN, 1.0, 0.25);
    [a[2], a[10], a[11], z[2], z[7]]
}

#[test]
fn a_dividend_is_paid_on_the_shares_held_into_its_bar() {
    // long: 200 shares x 0.50, then x 0.25: 150 in cash; bought for 1,000 and sold for 850, the trade breaks even
    assert_eq!(round_trip(1.0), [10_100.0, 2.5, 10.0, 10_000.0, 0.0]);
    // a short pays them
    assert_eq!(round_trip(-1.0), [9_900.0, 10.0, 2.5, 10_000.0, 0.0]);
}

#[test]
fn a_position_opened_on_the_ex_date_is_paid_nothing() {
    let mut b = broker();
    bar(&mut b, 10.0, 1.0, NAN, 1.0, 0.0);
    let o = bar(&mut b, 9.0, 0.0, NAN, 1.0, 1.0);
    assert_eq!((o[0], o[2]), (100.0, 10_000.0));
}

#[test]
fn a_value_that_is_no_dividend_pays_nothing() {
    for d in [NAN, -1.0, 0.0, f64::INFINITY] {
        let mut b = broker();
        bar(&mut b, 10.0, 1.0, NAN, 1.0, 0.0);
        bar(&mut b, 10.0, 0.0, NAN, 1.0, 0.0);
        assert_eq!(bar(&mut b, 10.0, 0.0, NAN, 1.0, d)[2], 10_000.0, "{d}");
    }
}

/// `v28_dividends` through a stream, restored from a snapshot every seven rows: whether it matches the golden file.
fn golden_matches() -> bool {
    let read = |name: &str| {
        let p: PathBuf = [env!("CARGO_MANIFEST_DIR"), "..", "tests", "golden", name].iter().collect();
        fs::read_to_string(p).unwrap()
    };
    let hex = |s: &str| f64::from_bits(u64::from_str_radix(s, 16).unwrap());
    let p = Program::from_ir(&read("v28_dividends.weir-ir")).unwrap();
    assert_eq!(p.ir_version(), crate::broker::DIVIDEND_VERSION);
    let mut s = p.stream();
    let mut out = vec![0.0; p.outputs().len()];
    for (i, line) in read("v28_dividends.golden").lines().filter(|l| !l.starts_with('#')).enumerate() {
        let (ins, outs) = line.split_once("->").unwrap();
        let ins: Vec<f64> = ins.split_whitespace().map(hex).collect();
        s.update_into(&ins, &mut out).unwrap();
        if !outs.split_whitespace().map(hex).zip(&out).all(|(w, &g)| same(w, g)) {
            return false;
        }
        if i % 7 == 6 {
            let Ok(restored) = crate::Stream::restore(&p, &s.snapshot()) else { return false };
            s = restored;
        }
    }
    true
}

#[test]
fn every_planted_bug_is_caught() {
    let good = (round_trip(1.0), round_trip(-1.0));
    assert!(golden_matches());
    for bug in BUGS {
        plant(Some(bug));
        let (got, golden) = ((round_trip(1.0), round_trip(-1.0)), golden_matches());
        plant(None);
        assert_ne!(got, good, "{bug:?} not caught by the hand cases");
        assert!(!golden, "{bug:?} not caught by v28_dividends");
    }
}
