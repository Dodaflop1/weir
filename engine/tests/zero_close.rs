//! A portfolio with no lots meets a close that isn't above 0 at a rebalance (LUC-173, design 0015 §12), on an
//! existing IR 9 program: a target of 0 closes the instrument, another gives no order and holds it aside, and the
//! other instrument rebalances. Before LUC-173 the first gave a NaN order (`0 / 0`), which this file pinned from
//! before phase 3 (`0e31e83`); it was changed in place, saved programs included, with the owner's approval.

// Not in the published crate, so not bound by its `rust-version` (Cargo.toml).
#![allow(clippy::incompatible_msrv)]

use weir_signals::Program;

const ZERO_CLOSE_IR: &str = "weir-ir 9
writer weir-tests 0
signal zero_close
input 0 open Price
input 1 close Price
input 2 w Ratio
input 3 reb Bool
output 0 order Volume
output 1 units Volume
output 2 equity Notional
inputs 4
lanes 1
nodes 31
input 0 1 0.0
input 0 1 1.0
input 0 1 2.0
input 0 1 3.0
const 0 1 nan
const 0 1 0.0
portfolio 7 0 1 2 3 5 4 4 13 1000.0 0.0 0.0 0.0 0.0 0.0 1.0 1.0 0.0 0.0 0.0 0.0 0.0
";

/// The outputs (order, units and equity, each A's three rows, then B's), checked to be the row schedule's too, the
/// overflows of both schedules and the live snapshot's hash. A closes at `close` on row 1, with weight `w`.
fn zero_close_run(close: f64, w: f64) -> (Vec<f64>, u64, u64, u64) {
    let mut text = ZERO_CLOSE_IR.to_string();
    for j in 1..25 {
        text.push_str(&format!("slot 1 6 1 {j}.0\n"));
    }
    text.push_str("outputs 3 10 6 19\n"); // order, units, equity
    let p = Program::from_ir(&text).unwrap();
    // lane-major rows of [open, close, w, reb]: A's close is the odd one, at the rebalance of row 1
    let a = [[10.0, 10.0, 0.5, 1.0], [10.0, close, w, 1.0], [10.0, 10.0, 0.5, 0.0]];
    let b = [[10.0, 10.0, 0.5, 1.0], [10.0, 10.0, 0.5, 1.0], [10.0, 10.0, 0.5, 0.0]];
    let (n, t) = (2, 3);
    let mut cols = vec![vec![0.0; n * t]; 4];
    for (l, lane) in [a, b].iter().enumerate() {
        for (r, v) in lane.iter().enumerate() {
            for c in 0..4 {
                cols[c][l * t + r] = v[c];
            }
        }
    }
    let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
    let mut out = vec![0.0; 3 * n * t];
    let ov = p.backtest_panel(&refs, &vec![true; n * t], n, t, &mut out).unwrap();
    let mut s = p.panel_stream();
    let mut o = vec![0.0; n * 3];
    for r in 0..t {
        let vals: Vec<f64> = (0..n).flat_map(|l| (0..4).map(move |c| (l, c))).map(|(l, c)| cols[c][l * t + r]).collect();
        s.update(&vals, &[true, true], &mut o).unwrap();
        for l in 0..n {
            for k in 0..3 {
                assert_eq!(o[l * 3 + k].to_bits(), out[(k * n + l) * t + r].to_bits(), "row {r} lane {l} output {k}");
            }
        }
    }
    let snap = s.snapshot();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325; // FNV-1a over the snapshot
    for b in snap {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    (out, ov.count, s.overflowed(), h)
}

#[test]
fn a_target_of_0_closes_at_a_close_of_0() {
    let (out, batch_overflows, live_overflows, hash) = zero_close_run(0.0, 0.0);
    let want = [
        50.0, -50.0, 0.0, 50.0, -25.0, 0.0, // order
        0.0, 50.0, 0.0, 0.0, 50.0, 25.0, // units
        1000.0, 500.0, 1000.0, 1000.0, 500.0, 1000.0, // equity
    ];
    assert_eq!(out, want);
    assert_eq!((batch_overflows, live_overflows), (0, 0));
    assert_eq!(hash, 0x0167_3e69_02d8_1e4e, "the snapshot's bytes");
    // at -5: 250 left, and B's 500 worth goes to half of it
    let (out, ..) = zero_close_run(-5.0, 0.0);
    assert_eq!(out[..6], [50.0, -50.0, 0.0, 50.0, -37.5, 0.0]);
    assert_eq!(out[6..12], [0.0, 50.0, 0.0, 0.0, 50.0, 12.5]);
}

#[test]
fn another_target_has_no_size_at_a_close_not_above_0() {
    // A keeps its 50 units, worth what they are worth, held aside; B goes to half of its own 500,
    // or of the equity where that is less (250 at -5)
    for (close, b) in [(0.0, 25.0), (-0.0, 25.0), (-5.0, 12.5), (5e-324, 25.0)] {
        let (out, batch_overflows, live_overflows, _) = zero_close_run(close, 0.5);
        assert_eq!(out[..6], [50.0, 0.0, 0.0, 50.0, b - 50.0, 0.0], "orders at {close}");
        assert_eq!(out[6..12], [0.0, 50.0, 50.0, 0.0, 50.0, b], "units at {close}");
        assert_eq!((batch_overflows, live_overflows), (0, 0));
    }
}
