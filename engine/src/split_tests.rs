//! Design 0020, phase 3: the broker across splits (§6.3, §7). The hand case of §1 on the broker itself, then each
//! planted bug of §7 caught by it and by the `v18_splits` golden (the Python suite checks the same runs bit for bit
//! against the Python engine).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::fs;
use std::path::PathBuf;

use crate::broker::{Blocks, Broker, N_PARAMS, O_SPLIT_TEST_OUTPUTS};
use crate::cs::{plant, Bug};
use crate::kernels::TickScale;
use crate::panel_tests::same;
use crate::Program;

const NAN: f64 = f64::NAN;

/// A broker of `units(1000)` with frozen absolute (or `from_entry`, `stop_mode` 2) stops and splits, on `tick`.
fn broker(stop_mode: f64, entry_type: f64, tick: Option<TickScale>) -> Broker {
    let mut p = [0.0; N_PARAMS];
    p[2] = 1000.0; // units(1000)
    p[3] = 1.0; // point value
    p[4] = 10_000.0; // capital
    p[9] = stop_mode;
    p[10] = 1.0; // target: an absolute price
    p[11] = 1.0; // frozen
    p[12] = entry_type;
    Broker::with_blocks(&[0; 12], &p, tick, Blocks { split: true, ..Blocks::default() }).unwrap()
}

/// One bar: open/high/low/close, the entry, the stop, the target, the limit and the bar's split.
#[allow(clippy::too_many_arguments)]
fn bar(b: &mut Broker, ohlc: [f64; 4], entry: f64, stop: f64, target: f64, limit: f64, q: f64) -> [f64; 15] {
    let [o, h, l, c] = ohlc;
    b.step(&[o, h, l, c, entry, NAN, stop, target, limit, NAN, NAN, q]);
    let mut out = [NAN; 15];
    out.copy_from_slice(&b.out[..O_SPLIT_TEST_OUTPUTS]);
    out
}

/// §1's long: 1,000 at $10 with a stop at $9.50 and a target at $12.03, then a 2-for-1 opening at $5.02. Returns
/// (position, avg, cash, equity, stop, target, exit price) on the split bar.
fn section_1(tick: Option<TickScale>) -> [f64; 7] {
    let scale = if tick.is_some() { 100.0 } else { 1.0 }; // on a cent grid the bars arrive as tick counts
    let mut b = broker(1.0, 0.0, tick);
    let flat = |px: f64| [px * scale; 4];
    bar(&mut b, flat(10.0), 1.0, 9.51, 12.03, NAN, 1.0);
    bar(&mut b, flat(10.0), 0.0, NAN, NAN, NAN, 1.0);
    let o = bar(&mut b, flat(5.02), 0.0, NAN, NAN, NAN, 2.0);
    [o[0], o[1], o[2], o[3], o[10], o[11], o[5]]
}

#[test]
fn a_split_rescales_the_position_and_its_levels() {
    let [qty, avg, cash, equity, stop, target, exit] = section_1(None);
    assert_eq!((qty, avg, cash, stop, target), (2000.0, 5.0, 10_000.0, 4.755, 6.015));
    assert!((equity - 10_040.0).abs() < 1e-9);
    assert!(exit.is_nan(), "no fake stop-out");
    // on a cent grid the levels go back on it by direction: a long's stop down, its target up (ticks)
    let [qty, _, _, _, stop, target, _] = section_1(TickScale::new(1, 100));
    assert_eq!((qty, stop, target), (2000.0, 475.0, 602.0));
}

#[test]
fn the_planted_bugs_are_caught() {
    let good = section_1(None);
    let good_ticked = section_1(TickScale::new(1, 100));
    for bug in [Bug::SplitDividesQuantity, Bug::SplitKeepsLevels, Bug::SplitAfterTheOpen] {
        plant(Some(bug));
        let got = section_1(None);
        plant(None);
        assert!(got.iter().zip(&good).any(|(a, b)| a.to_bits() != b.to_bits()), "{bug:?} not caught");
    }
    plant(Some(Bug::SplitRoundsNearest));
    let got = section_1(TickScale::new(1, 100));
    plant(None);
    assert_ne!(got[4..6], good_ticked[4..6], "re-rounding to nearest not caught");
}

/// A pending entry decided before a split and filled on its bar: (the stop it fills with, the limit it rests at).
fn pending(stop_mode: f64, entry_type: f64) -> (f64, f64) {
    let mut b = broker(stop_mode, entry_type, None);
    let stop = if stop_mode == 2.0 { -0.02 } else { 9.0 };
    bar(&mut b, [10.0; 4], 1.0, stop, NAN, 9.0, 1.0);
    let o = bar(&mut b, [5.0, 5.0, 4.0, 5.0], 0.0, NAN, NAN, NAN, 2.0);
    (o[10], o[4])
}

#[test]
fn pending_levels_are_rescaled_but_ratios_are_not() {
    assert_eq!(pending(1.0, 0.0), (4.5, 5.0)); // an absolute stop halves; the market entry fills at the open
    assert_eq!(pending(2.0, 0.0), (4.9, 5.0)); // from_entry(-0.02): 2% of the new fill
    assert_eq!(pending(1.0, 1.0), (4.5, 4.5)); // the resting limit at 9 rests at 4.5 and fills there
    for (bug, mode, entry) in [(Bug::SplitKeepsPending, 1.0, 0.0), (Bug::SplitKeepsPending, 1.0, 1.0),
                               (Bug::SplitDividesRatios, 2.0, 0.0)] {
        let good = pending(mode, entry);
        plant(Some(bug));
        let got = pending(mode, entry);
        plant(None);
        assert_ne!(got, good, "{bug:?} not caught (stop mode {mode}, entry type {entry})");
    }
}

/// `v18_splits`'s backtest: whether it matches the golden file.
fn golden_matches() -> bool {
    let read = |name: &str| {
        let p: PathBuf = [env!("CARGO_MANIFEST_DIR"), "..", "tests", "golden", name].iter().collect();
        fs::read_to_string(p).unwrap()
    };
    let hex = |s: &str| f64::from_bits(u64::from_str_radix(s, 16).unwrap());
    let p = Program::from_ir(&read("v18_splits.weir-ir")).unwrap();
    let rows: Vec<(Vec<f64>, Vec<f64>)> = read("v18_splits.golden").lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let (i, o) = l.split_once("->").unwrap();
            (i.split_whitespace().map(hex).collect(), o.split_whitespace().map(hex).collect())
        })
        .collect();
    let n_in = rows[0].0.len();
    let inputs: Vec<Vec<f64>> = (0..n_in).map(|j| rows.iter().map(|r| r.0[j]).collect()).collect();
    let refs: Vec<&[f64]> = inputs.iter().map(Vec::as_slice).collect();
    let (t, k) = (rows.len(), p.outputs().len());
    let mut out = vec![0.0; t * k];
    p.backtest(&refs, &mut out).unwrap();
    rows.iter().enumerate().all(|(i, (_, want))| (0..k).all(|j| same(out[j * t + i], want[j])))
}

#[test]
#[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
fn the_golden_catches_every_planted_split_bug() {
    assert!(golden_matches());
    for bug in [Bug::SplitDividesQuantity, Bug::SplitKeepsLevels, Bug::SplitKeepsPending, Bug::SplitAfterTheOpen,
                Bug::SplitRoundsNearest] {
        plant(Some(bug));
        let ok = golden_matches();
        plant(None);
        assert!(!ok, "{bug:?} not caught by v18_splits");
    }
}
