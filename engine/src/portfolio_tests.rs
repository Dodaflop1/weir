//! The portfolio (design 0015, phase 2): the guarantees on random portfolio
//! programs and random OHLC panels, and §8's planted bugs, each of which
//! these checks must catch.
//!
//! - **goldens**: `tests/golden/v9_portfolio.*`, the Python engine's bits
//!   (Rust == Python; the Python suite also compares the two engines on its
//!   own random portfolios, `tests/test_portfolio.py`);
//! - **schedules**: the batch schedule equals the row schedule fed one
//!   cross-section at a time, lanes added as they list (backtest == live);
//! - **single instrument**: one lane, always present, equals the
//!   single-instrument run through `Program::backtest` and `Stream`;
//! - **the account**: equity = cash + Σ units · mark, recomputed here in lane
//!   order, and no long-only portfolio ever holds negative units.

use crate::cs::Bug;
use crate::panel_tests::{assert_caught, assert_same, batch, check_goldens, live, read_golden, same, Panel, Rng};
use crate::portfolio::{self, solve_equity, Portfolio, N_OUT};
use crate::Program;

/// The random portfolio programs' inputs: `t`, `open`, `close`, `x`, `flag`, `_delist`.
const N_IN: usize = 6;
const OUT_UNITS: usize = 0;
const OUT_MARK: usize = 1;
const OUT_EQUITY: usize = portfolio::N_LANE_OUT;
const OUT_CASH: usize = portfolio::N_LANE_OUT + 1;
const OUT_SHORTFALLS: usize = portfolio::N_LANE_OUT + 10;

/// IR 7's declaration lines for `inputs` (name, unit; `t` is the clock) and `n_out` outputs.
fn decls(inputs: &[(&str, &str)], n_out: usize) -> String {
    let mut s = String::new();
    for (i, (name, unit)) in inputs.iter().enumerate() {
        s.push_str(&format!("input {i} {name} {unit}{}\n", if *unit == "Time" { " time" } else { "" }));
    }
    for j in 0..n_out {
        s.push_str(&format!("output {j} out{j} Ratio\n"));
    }
    s
}

const INPUTS: [(&str, &str); N_IN] =
    [("t", "Time"), ("open", "Price"), ("close", "Price"), ("x", "Ratio"), ("flag", "Bool"), ("_delist", "Bool")];

/// A random portfolio program, as IR 9 text: one of five weight rules (a
/// cross-sectional rank, a z-score, a constant, `1 / count`, the raw input),
/// one of three rebalance rules (the `flag` input, every bar, `close > open`)
/// and random parameters (fill model, costs, long only, cap, buffer, borrow,
/// cost basis, absent rule). Returns the program, whether it is long only, and
/// whether absent lanes trade at their last close.
fn random_program(seed: u64) -> (Program, bool, bool) {
    let mut rng = Rng(seed.wrapping_mul(0x2545_f491_4f6c_dd1d) | 1);
    let mut pick = |v: &[f64]| v[rng.below(v.len() as u64) as usize];
    let mut nodes: Vec<String> = (0..N_IN).map(|i| format!("input 0 1 {i}.0")).collect();
    nodes.push("const 0 1 nan".into()); // %6: an empty slot
    let add = |nodes: &mut Vec<String>, line: String| {
        nodes.push(line);
        nodes.len() - 1
    };
    let w = match seed % 5 {
        0 => {
            let r = add(&mut nodes, "cs_rank 3 3 6 6 1 1.0".into());
            let c = add(&mut nodes, "const 0 1 0.3".into());
            add(&mut nodes, format!("sub 2 {r} {c} 0"))
        }
        1 => {
            let z = add(&mut nodes, "cs_zscore 3 3 6 6 1 1.0".into());
            let c = add(&mut nodes, "const 0 1 0.5".into());
            add(&mut nodes, format!("mul 2 {z} {c} 0"))
        }
        2 => add(&mut nodes, "const 0 1 0.4".into()),
        3 => {
            let n = add(&mut nodes, "cs_count 3 2 6 6 0".into());
            let one = add(&mut nodes, "const 0 1 1.0".into());
            add(&mut nodes, format!("div 2 {one} {n} 0"))
        }
        _ => 3,
    };
    let reb = match pick(&[0.0, 1.0, 2.0]) as u8 {
        0 => 4,
        1 => add(&mut nodes, "const 0 1 1.0".into()),
        _ => add(&mut nodes, "gt 2 2 1 0".into()),
    };
    let long_only = pick(&[0.0, 1.0, 1.0]);
    let borrow = pick(&[0.0, 0.03]);
    let params = [pick(&[1_000.0, 100_000.0]), pick(&[0.0, 1.0]), pick(&[0.0, 0.05]), pick(&[0.0, 0.001, 0.01]),
                  pick(&[0.0, 0.01]), pick(&[0.0, 0.5]), long_only, pick(&[1.0, 1.5, 2.0]), pick(&[0.0, 0.01, 0.05]),
                  borrow, 0.0, pick(&[0.0, 1.0]), pick(&[0.0, 0.0, 0.0, 1.0])];
    let last_close = params[12] == 1.0;
    let t = if borrow > 0.0 { 0 } else { 6 };
    let p = nodes.len();
    let params: Vec<String> = params.iter().map(|v| format!("{v:?}")).collect();
    nodes.push(format!("portfolio 7 1 2 {w} {reb} 5 6 {t} 13 {}", params.join(" ")));
    for j in 1..N_OUT {
        nodes.push(format!("slot 1 {p} 1 {j}.0"));
    }
    let outs: Vec<String> = (0..N_OUT).map(|j| (p + j).to_string()).collect();
    let text = format!("weir-ir 9\n{}inputs {N_IN}\nlanes 1\nnodes {}\n{}\noutputs {N_OUT} {}\n",
                       decls(&INPUTS, N_OUT), nodes.len(), nodes.join("\n"), outs.join(" "));
    let program = Program::from_ir(&text).unwrap_or_else(|e| panic!("seed {seed}: {e}\n{text}"));
    (program, long_only == 1.0, last_close)
}

/// A random OHLC panel for the portfolio programs: up to 8 lanes listing and
/// delisting at random rows (a delisting row has `_delist` set), gaps,
/// random walks, a few NaN opens and closes, a random signal `x` with NaNs
/// and ties, and a rebalance flag set in one lane of some rows. Every row
/// has a clock tick, a day apart.
fn portfolio_panel(seed: u64) -> Panel {
    let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let lanes = 1 + rng.below(8) as usize;
    let rows = [1, 12, 50, 90][rng.below(4) as usize];
    let mut d = Panel { lanes, rows, cols: vec![vec![f64::NAN; lanes * rows]; N_IN], presence: vec![false; lanes * rows] };
    let flag_rate = [5, 30, 100][rng.below(3) as usize];
    let flag_lane: Vec<usize> = (0..rows).map(|_| rng.below(lanes as u64) as usize).collect();
    let flag_on: Vec<bool> = (0..rows).map(|_| rng.below(100) < flag_rate).collect();
    for l in 0..lanes {
        let a = if rng.below(2) == 0 { 0 } else { rng.below(rows as u64) as usize };
        let b = if rng.below(2) == 0 { rows } else { a + 1 + rng.below((rows - a) as u64) as usize };
        let gaps = [0, 10, 30][rng.below(3) as usize];
        let mut px = 20.0 + 80.0 * rng.unit();
        let mut last = None;
        for r in a..b {
            let o = px * (1.0 + (rng.unit() - 0.5) * 0.04);
            px = (o * (1.0 + (rng.unit() - 0.5) * 0.06)).max(1.0);
            if r != a && rng.below(100) < gaps {
                continue;
            }
            let cell = l * rows + r;
            d.cols[0][cell] = 1.7e15 + 8.64e10 * r as f64;
            d.cols[1][cell] = if rng.below(100) < 3 { f64::NAN } else { o };
            d.cols[2][cell] = if rng.below(100) < 2 { f64::NAN } else { px };
            d.cols[3][cell] = if rng.below(100) < 5 { f64::NAN } else { (rng.below(9) as f64 - 4.0) * 0.5 };
            d.cols[4][cell] = if flag_on[r] && flag_lane[r] == l { 1.0 } else { 0.0 };
            d.cols[5][cell] = 0.0;
            d.presence[cell] = true;
            last = Some(r);
        }
        if let Some(r) = last {
            if r + 1 < rows {
                d.cols[5][l * rows + r] = 1.0; // the instrument delists on its last row
            }
        }
    }
    d
}

/// The cases the checks run over: (seed, program, long only, absent lanes trade at their last close, panel).
fn cases(seeds: std::ops::Range<u64>) -> impl Iterator<Item = (u64, Program, bool, bool, Panel)> {
    seeds.map(|s| {
        let (p, long_only, last_close) = random_program(s);
        (s, p, long_only, last_close, portfolio_panel(s))
    })
}

/// Batch != live on any case, if anywhere.
fn schedules_mismatch(seeds: std::ops::Range<u64>) -> Option<String> {
    cases(seeds).find_map(|(s, p, _, _, d)| {
        let (a, b) = (batch(&p, &d), live(&p, &d));
        a.iter().zip(&b).position(|(x, y)| !same(*x, *y)).map(|i| format!("seed {s}, element {i}"))
    })
}

/// The account against an independent recomputation: equity = cash +
/// Σ units · mark over the lanes holding units, in lane order with Neumaier
/// compensation (written again here), and no negative units when long only.
/// Absent lanes hold their last units and mark (read from their last
/// present row), so the programs whose absent lanes trade at their last
/// close (unseen fills) are left out.
fn account_mismatch(seeds: std::ops::Range<u64>) -> Option<String> {
    for (s, p, long_only, _, d) in cases(seeds).filter(|c| !c.3) {
        let (n, t) = (d.lanes, d.rows);
        let out = batch(&p, &d);
        let at = |j: usize, l: usize, r: usize| out[(j * n + l) * t + r];
        let mut held = vec![(0.0f64, f64::NAN); n];
        for r in 0..t {
            let here: Vec<usize> = (0..n).filter(|&l| d.presence[l * t + r]).collect();
            for &l in &here {
                held[l] = (at(OUT_UNITS, l, r), at(OUT_MARK, l, r));
                if long_only && held[l].0 < 0.0 {
                    return Some(format!("seed {s}: lane {l} holds {} at row {r}, long only", held[l].0));
                }
            }
            let Some(&l0) = here.first() else { continue };
            let (mut sum, mut comp) = (at(OUT_CASH, l0, r), 0.0f64);
            for &(u, m) in &held {
                if u != 0.0 {
                    let v = u * m;
                    let nxt = sum + v;
                    comp += if sum.abs() >= v.abs() { (sum - nxt) + v } else { (v - nxt) + sum };
                    sum = nxt;
                }
            }
            let (want, got) = (sum + comp, at(OUT_EQUITY, l0, r));
            if !same(want, got) {
                return Some(format!("seed {s}: equity at row {r}: {got} != {want}"));
            }
        }
    }
    None
}

#[test]
fn portfolio_backtest_equals_live() {
    assert_eq!(schedules_mismatch(0..120), None);
}

#[test]
fn the_account_is_cash_plus_the_holdings_in_lane_order() {
    assert_eq!(account_mismatch(0..120), None);
}

#[test]
fn random_portfolios_trade() {
    // the cases are not vacuous: they fill, short, miss orders, scale buys and delist with positions open
    let (mut fills, mut shorts, mut missed, mut shortfalls, mut delists, mut busts) = (0, 0, 0, 0, 0, 0);
    for (_, p, _, _, d) in cases(0..120) {
        let (n, t) = (d.lanes, d.rows);
        let out = batch(&p, &d);
        let at = |j: usize, l: usize, r: usize| out[(j * n + l) * t + r];
        for l in 0..n {
            for r in (0..t).filter(|&r| d.presence[l * t + r]) {
                fills += !at(5, l, r).is_nan() as usize;
                shorts += (at(OUT_UNITS, l, r) < 0.0) as usize;
                missed += (at(12, l, r) > 0.0) as usize;
                shortfalls += (at(OUT_SHORTFALLS, l, r) > 0.0) as usize;
                delists += !at(9, l, r).is_nan() as usize;
                busts += (at(OUT_EQUITY + 11, l, r) == 1.0) as usize;
            }
        }
    }
    assert!(fills > 500 && shorts > 50 && missed > 20 && shortfalls > 20 && delists > 10,
            "fills {fills}, shorts {shorts}, missed {missed}, shortfalls {shortfalls}, delists {delists}, \
             busts {busts}");
}

#[test]
fn one_lane_always_present_is_the_single_instrument_run() {
    for (s, p, _, _, mut d) in cases(0..60) {
        let t = d.rows;
        d.lanes = 1;
        d.presence = vec![true; t];
        for c in &mut d.cols {
            c.truncate(t); // lane 0's cells: NaN where it was absent (NaN bars, weights and flags)
        }
        d.cols[0] = (0..t).map(|r| 1.7e15 + 8.64e10 * r as f64).collect();
        let refs: Vec<&[f64]> = d.cols.iter().map(Vec::as_slice).collect();
        let k = p.outputs().len();
        let mut single = vec![0.0; k * t];
        p.backtest(&refs, &mut single).unwrap();
        assert_same(&batch(&p, &d), &single, &format!("seed {s}: backtest"));
        assert_same(&live(&p, &d), &single, &format!("seed {s}: live"));
        let mut stream = p.stream();
        let mut row = vec![0.0; k];
        for r in 0..t {
            let ins: Vec<f64> = d.cols.iter().map(|c| c[r]).collect();
            stream.update_into(&ins, &mut row).unwrap();
            for j in 0..k {
                assert!(same(row[j], single[j * t + r]), "seed {s}: stream output {j} at row {r}");
            }
        }
    }
}

#[test]
fn portfolio_programs_need_ir_9_lanes_and_valid_parameters() {
    let base = |version: u32, lanes: bool, params: &str, lot: usize| {
        format!("weir-ir {version}\n{}inputs 2\n{}nodes {}\ninput 0 1 0.0\ninput 0 1 1.0\nconst 0 1 nan\n\
                 const 0 1 1.0\nportfolio 7 0 1 3 3 2 {lot} 2 13 {params}\n{}outputs 1 4\n",
                decls(&[("open", "Price"), ("close", "Price")], 1), if lanes { "lanes 1\n" } else { "" },
                5 + N_OUT - 1,
                (1..N_OUT).map(|j| format!("slot 1 4 1 {j}.0\n")).collect::<String>())
    };
    let ok = "1000.0 0.0 0.0 0.001 0.0 0.0 1.0 1.0 0.01 0.0 0.0 0.0 0.0";
    assert!(Program::from_ir(&base(9, true, ok, 2)).is_ok());
    let refused = |text: String, needle: &str| match Program::from_ir(&text) {
        Err(e) => assert!(e.to_string().contains(needle), "{e}"),
        Ok(_) => panic!("accepted: {text}"),
    };
    refused(base(8, true, ok, 2), "needs IR 9");
    refused(base(9, false, ok, 2), "`lanes 1`");
    refused(base(9, true, ok, 3), "lots");
    refused(base(9, true, "1000.0 0.0 0.0 0.001 0.0 0.0 1.0 1.0 0.01 0.0 5.0 0.0 0.0", 2), "minimum notional");
    refused(base(9, true, "1000.0 2.0 0.0 0.001 0.0 0.0 1.0 1.0 0.01 0.0 0.0 0.0 0.0", 2), "fill model");
    refused(base(9, true, "0.0 0.0 0.0 0.001 0.0 0.0 1.0 1.0 0.01 0.0 0.0 0.0 0.0", 2), "capital");
    refused(base(9, true, "1000.0 0.0 nan 0.001 0.0 0.0 1.0 1.0 0.01 0.0 0.0 0.0 0.0", 2), "finite");
    refused(base(9, true, "1000.0 0.0 0.0 0.001 0.0 0.0 1.0 1.0", 2).replace(" 13 1000.0", " 8 1000.0"), "13 params");
}

// ------------------------------------------------------------- planted bugs

/// The account over holdings whose compensated sum depends on the order of
/// the terms, against a lane-order oracle (Python's `account_order_mismatch`).
fn account_order_mismatch() -> Option<String> {
    let values = [2f64.powi(106), 2f64.powi(53), 2f64.powi(-55), 2f64.powi(-60), 0.5, 1.0];
    let n = values.len();
    let mut p = Portfolio::new(&[0; portfolio::N_ARGS],
                               &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
    p.add_lanes(n);
    p.set_holdings_for_tests(0.0, &values);
    let mut args = vec![1.0; portfolio::N_ARGS * n];
    for a in [2, 3, 4, 5] {
        args[a * n..(a + 1) * n].fill(0.0);
    }
    args[6 * n..].fill(f64::NAN);
    let mut out = vec![f64::NAN; n * N_OUT];
    portfolio::portfolio_row(&mut p, &vec![true; n], &args, &mut out, &mut Default::default(), 0);
    let got = out[OUT_EQUITY];
    let (mut sum, mut comp) = (0.0f64, 0.0f64);
    for v in values {
        let nxt = sum + v;
        comp += if sum.abs() >= v.abs() { (sum - nxt) + v } else { (v - nxt) + sum };
        sum = nxt;
    }
    let want = sum + comp;
    (!same(got, want)).then(|| format!("{got} != {want}"))
}

/// The hand case of the sells that fund the buys: with no buffer, A's sale
/// pays for B's purchase only if it fills first.
fn sells_fund_buys_mismatch() -> Option<String> {
    let ins = [("open", "Price"), ("close", "Price"), ("w", "Ratio"), ("reb", "Bool")];
    let mut text = format!("weir-ir 9\n{}inputs 4\nlanes 1\nnodes 31\ninput 0 1 0.0\ninput 0 1 1.0\n\
                            input 0 1 2.0\ninput 0 1 3.0\nconst 0 1 nan\nconst 0 1 0.0\n", decls(&ins, 1));
    // open, close, weight, rebalance; no delisting, no lot, no clock
    text.push_str("portfolio 7 0 1 2 3 5 4 4 13 1000.0 0.0 0.0 0.0 0.0 0.0 1.0 1.0 0.0 0.0 0.0 0.0 0.0\n");
    for j in 1..N_OUT {
        text.push_str(&format!("slot 1 6 1 {j}.0\n"));
    }
    text.push_str(&format!("outputs 1 {}\n", 6 + OUT_SHORTFALLS));
    let p = Program::from_ir(&text).unwrap();
    // rows: A bought at row 0, sold for B at row 1 (A opens higher at row 2: its sale funds B fully)
    let rows = 3;
    let a = [[10.0, 10.0, 1.0, 1.0], [10.0, 11.0, 0.0, 1.0], [11.0, 11.0, 0.0, 0.0]];
    let b = [[20.0, 20.0, 0.0, 1.0], [20.0, 20.0, 1.0, 1.0], [20.0, 20.0, 1.0, 0.0]];
    let mut cols = vec![vec![0.0; 2 * rows]; 4];
    for (l, lane) in [a, b].iter().enumerate() {
        for (r, v) in lane.iter().enumerate() {
            for c in 0..4 {
                cols[c][l * rows + r] = v[c];
            }
        }
    }
    let d = Panel { lanes: 2, rows, cols, presence: vec![true; 2 * rows] };
    let out = batch(&p, &d);
    let n = out.iter().fold(0.0f64, |m, &v| if v > m { v } else { m });
    (n > 0.0).then(|| format!("{n} shortfalls"))
}

/// A two-cycle of adjacent floats resolves to the smaller.
fn two_cycle_mismatch() -> Option<String> {
    let (a, b) = (0.5f64, f64::from_bits(0.5f64.to_bits() + 1));
    let got = solve_equity(1.0, &[0], |_, x| if x == a { 1.0 - b } else { 1.0 - a });
    (got != a).then(|| format!("took {got}"))
}

#[test]
fn the_goldens_catch_most_planted_bugs() {
    for bug in [Bug::SolvePreTrade, Bug::AbsentTradesAtMark, Bug::DelistingLeftOpen, Bug::RebalanceLaneZero,
                Bug::RebalanceEveryBar, Bug::BuysBeforeSells] {
        assert_caught(bug, check_goldens);
    }
}

#[test]
fn planted_account_in_value_order_is_caught() {
    assert_caught(Bug::PortfolioValueOrder, account_order_mismatch);
}

#[test]
fn planted_buys_before_sells_are_caught() {
    assert_caught(Bug::BuysBeforeSells, sells_fund_buys_mismatch);
}

#[test]
fn planted_two_cycle_to_the_max_is_caught() {
    assert_caught(Bug::TwoCycleMax, two_cycle_mismatch);
}

#[test]
fn planted_stale_new_portfolio_lane_is_caught() {
    // the batch schedule makes every lane at the start; only the live one adds lanes as they list
    assert_caught(Bug::StaleNewLane, || schedules_mismatch(0..60));
}

#[test]
fn planted_delisting_left_open_is_caught_on_random_panels() {
    // a lane that delisted holds nothing from its last row on
    let check = || {
        cases(0..60).find_map(|(s, p, _, _, d)| {
            let (n, t) = (d.lanes, d.rows);
            let out = batch(&p, &d);
            (0..n).find_map(|l| {
                let last = (0..t).rev().find(|&r| d.presence[l * t + r])?;
                let cell = l * t + last;
                let u = out[(OUT_UNITS * n + l) * t + last];
                let tradable = !d.cols[1][cell].is_nan() && !d.cols[2][cell].is_nan(); // else it can't close
                (d.cols[5][cell] == 1.0 && tradable && u != 0.0).then(|| format!("seed {s}: lane {l} holds {u}"))
            })
        })
    };
    assert_caught(Bug::DelistingLeftOpen, check);
}

#[test]
fn golden_portfolio_runs_in_both_schedules() {
    let (p, d, _) = read_golden("v9_portfolio");
    assert_eq!(p.ir_version(), 9);
    assert_same(&batch(&p, &d), &live(&p, &d), "v9_portfolio");
}
