//! A portfolio with no lots meets a close of exactly 0 at a rebalance
//! (design 0015, §14): its target is 0 / 0, a NaN order, which phase 3 must
//! not count as a lot it can't apply. The expected bits, overflow counts and
//! snapshot hash were taken from main before phase 3 (`0e31e83`), so this
//! pins phase 2's results for an existing IR 9 program.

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

fn zero_close_run() -> (Vec<u64>, u64, u64, u64) {
    let mut text = ZERO_CLOSE_IR.to_string();
    for j in 1..25 {
        text.push_str(&format!("slot 1 6 1 {j}.0\n"));
    }
    text.push_str("outputs 3 10 6 19\n"); // order, units, equity
    let p = Program::from_ir(&text).unwrap();
    // lane-major rows of [open, close, w, reb]: A's close is 0 at the rebalance of row 1 (weight 0: 0 / 0)
    let a = [[10.0, 10.0, 0.5, 1.0], [10.0, 0.0, 0.0, 1.0], [10.0, 10.0, 0.5, 0.0]];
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
    }
    let snap = s.snapshot();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325; // FNV-1a over the snapshot
    for b in snap {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    (out.iter().map(|v| v.to_bits()).collect(), ov.count, s.overflowed(), h)
}

#[test]
fn a_zero_close_without_lots_keeps_phase_2s_results() {
    let (bits, batch_overflows, live_overflows, hash) = zero_close_run();
    // Lane A's order at the zero close is NaN: main gave x86's `0 / 0`, the
    // negative NaN (`0xfff8000000000000`); since LUC-137 every output NaN is
    // the positive quiet NaN, on every platform. The state keeps its own NaN:
    // the snapshot's hash below is main's.
    let want: [u64; 18] = [
        0x4049000000000000, 0x7ff8000000000000, 0, 0x4049000000000000, 0xc039000000000000, 0, // order
        0, 0x4049000000000000, 0x4049000000000000, 0, 0x4049000000000000, 0x4039000000000000, // units
        0x408f400000000000, 0x407f400000000000, 0x408f400000000000, 0x408f400000000000, 0x407f400000000000,
        0x408f400000000000, // equity
    ];
    assert_eq!(bits, want, "the outputs differ from main's");
    assert!(f64::from_bits(bits[1]).is_nan(), "lane A's order at the zero close is NaN, as before phase 3");
    assert_eq!((batch_overflows, live_overflows), (0, 0), "a NaN order without a lot is not an overflow");
    assert_eq!(hash, 0xfd78_65fb_09aa_e41a, "the snapshot's bytes differ from main's");
}
