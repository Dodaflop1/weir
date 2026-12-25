//! The portfolio (design 0015, phases 2 and 3): the guarantees on random
//! portfolio programs and random OHLC panels, and §8's planted bugs, each of
//! which these checks must catch.
//!
//! - **goldens**: `tests/golden/v9_portfolio.*`, `v9_portfolio_lots.*` and
//!   `v11_portfolio_ticks.*` (lots, a minimum notional, a tick grid), the Python engine's bits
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
use crate::portfolio::{self, lot_scale, lot_units, solve_equity, Portfolio, N_OUT};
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
    // phase 3: a lot (none, or a constant) and a minimum notional
    let lot = match pick(&[0.0, 1.0, 2.0, 3.0]) as u8 {
        0 => 6,
        1 => add(&mut nodes, "const 0 1 0.01".into()),
        2 => add(&mut nodes, "const 0 1 1.0".into()),
        _ => add(&mut nodes, "const 0 1 0.25".into()),
    };
    let min_notional = pick(&[0.0, 0.0, 5.0, 50.0]);
    let params = [pick(&[1_000.0, 100_000.0]), pick(&[0.0, 1.0]), pick(&[0.0, 0.05]), pick(&[0.0, 0.001, 0.01]),
                  pick(&[0.0, 0.01]), pick(&[0.0, 0.5]), long_only, pick(&[1.0, 1.5, 2.0]), pick(&[0.0, 0.01, 0.05]),
                  borrow, min_notional, pick(&[0.0, 1.0]), pick(&[0.0, 0.0, 0.0, 1.0])];
    let last_close = params[12] == 1.0;
    let t = if borrow > 0.0 { 0 } else { 6 };
    let p = nodes.len();
    let params: Vec<String> = params.iter().map(|v| format!("{v:?}")).collect();
    nodes.push(format!("portfolio 7 1 2 {w} {reb} 5 {lot} {t} 13 {}", params.join(" ")));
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
pub(crate) fn cases(seeds: std::ops::Range<u64>) -> impl Iterator<Item = (u64, Program, bool, bool, Panel)> {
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
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn the_long_layout_equals_the_dense_grid_on_portfolios() {
    for (seed, p, _, _, d) in cases(0..40) {
        assert_eq!(crate::panel_tests::long_mismatch(&p, &d, seed), None);
    }
}

/// LUC-172: with `absent="last_close"` a lane without a cell can trade. No output holds those fills, so
/// `backtest_panel_long_absent_fills` returns them: with them, a lane's units at each of its cells are the units at
/// its last one plus every fill since. The outputs are the ones every other entry point gives.
#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn the_fills_in_absent_lanes_make_the_units_add_up() {
    let (mut made, mut runs) = (0, 0);
    for (s, p, _, last_close, d) in cases(0..200) {
        let (n, t) = (d.lanes, d.rows);
        let (row, lane, cols) = crate::panel_tests::long_cells(&d, s);
        let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        let k = p.outputs().len();
        let (mut out, mut plain) = (vec![0.0; k * row.len()], vec![0.0; k * row.len()]);
        let a = p.backtest_panel_long(&refs, &row, &lane, n, t, &mut plain).unwrap();
        let (b, fills) = p.backtest_panel_long_absent_fills(&refs, &row, &lane, n, t, &[], None, 8, &mut out).unwrap();
        assert_eq!(a, b);
        assert!(out.iter().zip(&plain).all(|(x, y)| same(*x, *y)), "seed {s}");
        assert!(fills.is_empty() || last_close, "seed {s}: an absent lane traded");
        assert!(fills.windows(2).all(|w| (w[0].row, w[0].lane) < (w[1].row, w[1].lane)), "seed {s}: order");
        for f in &fills {
            assert!(!d.presence[f.lane * t + f.row], "seed {s}: a cell's fill is in its outputs");
        }
        made += fills.len();
        runs += usize::from(!fills.is_empty());
        let cell = |r: usize, l: usize| row.iter().zip(&lane).position(|(&x, &y)| (x, y) == (r, l));
        let at = |m: usize, i: usize| out[m * row.len() + i];
        for l in 0..n {
            let mut units = 0.0;
            for r in 0..t {
                units += fills.iter().filter(|f| (f.row, f.lane) == (r, l)).map(|f| f.qty).sum::<f64>();
                let Some(i) = cell(r, l) else { continue };
                units += [5, 9].iter().map(|&m| at(m, i)).filter(|q| !q.is_nan()).sum::<f64>();
                let got = at(OUT_UNITS, i);
                assert!((units - got).abs() <= 1e-9 * (1.0 + got.abs()), "seed {s}, lane {l}, row {r}: {units} {got}");
            }
        }
    }
    assert!(runs > 10 && made > 50, "{runs} runs, {made} fills");
}

/// LUC-71: the same at 100%, 92%, 50% and 15% of the cells present, and
/// with a lane absent mid-history (rows 12..25 of lane 1, on a panel cut to 3 x 40).
fn presence_mismatch(seeds: std::ops::Range<u64>) -> Option<String> {
    use crate::panel_tests::{at_presence, long_mismatch, PRESENCES};
    for pct in PRESENCES {
        for (seed, p, _, _, d) in cases(seeds.clone()) {
            if let Some(m) = long_mismatch(&p, &at_presence(&p, &d, pct, seed, Some(5)), seed) {
                return Some(format!("{pct}% present: {m}"));
            }
        }
    }
    for (seed, p, _, _, _) in cases(seeds) {
        let d = (seed..).map(portfolio_panel).find(|d| d.lanes >= 3 && d.rows >= 40).unwrap();
        let d = crate::panel_tests::gap_panel(&p, &crate::panel_tests::cut(&d, 3, 40), Some(5));
        if let Some(m) = long_mismatch(&p, &d, seed) {
            return Some(format!("lane absent mid-history: {m}"));
        }
    }
    None
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn the_long_layout_equals_the_dense_grid_on_portfolios_at_every_presence() {
    assert_eq!(presence_mismatch(0..20), None);
    assert_caught(Bug::LongScatterNextStep, || presence_mismatch(0..4));
}

/// Design 0017, phase 5: random output selections on random portfolios, at
/// every presence, and the columns a sweep's reduction reads.
fn selection_mismatch(seeds: std::ops::Range<u64>) -> Option<String> {
    use crate::panel_tests::{at_presence, random_selection, selected_mismatch, PRESENCES};
    for pct in PRESENCES {
        for (seed, p, _, _, d) in cases(seeds.clone()) {
            let d = at_presence(&p, &d, pct, seed, Some(5));
            if let Some(m) = selected_mismatch(&p, &d, seed, &random_selection(p.outputs().len(), seed)) {
                return Some(format!("{pct}% present: {m}"));
            }
        }
    }
    let names = ["equity", "cash", "turnover", "rebalanced", "scaled", "clipped", "shortfalls", "weight", "fill_qty",
                 "fill_price", "fill_cost", "fill_reason", "delist_qty", "delist_price", "delist_cost"];
    cases(seeds).find_map(|(seed, p, _, _, d)| {
        let select: Vec<usize> = names.iter().filter_map(|n| p.output_index(n)).collect();
        selected_mismatch(&p, &d, seed, &select)
    })
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn selected_outputs_equal_the_full_run_on_portfolios() {
    assert_eq!(selection_mismatch(0..20), None);
    assert_caught(Bug::SelectedOutputShifted, || selection_mismatch(0..4));
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn portfolio_backtest_equals_live() {
    assert_eq!(schedules_mismatch(0..120), None);
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn the_account_is_cash_plus_the_holdings_in_lane_order() {
    assert_eq!(account_mismatch(0..120), None);
}

#[test]
#[cfg_attr(miri, ignore = "random programs: over 2 minutes under Miri")]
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
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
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
    // phase 3: a lot series (arg 5) and a minimum notional are IR 9 values
    assert!(Program::from_ir(&base(9, true, ok, 3)).is_ok());
    assert!(Program::from_ir(&base(9, true, "1000.0 0.0 0.0 0.001 0.0 0.0 1.0 1.0 0.01 0.0 5.0 0.0 0.0", 2)).is_ok());
    refused(base(9, true, "1000.0 0.0 0.0 0.001 0.0 0.0 1.0 1.0 0.01 0.0 -5.0 0.0 0.0", 2), "min_notional");
    // a tick grid (two more params) needs IR 11, a valid tick and a whole number of ticks of slippage
    let ticked = |version: u32, params: &str| base(version, true, params, 2).replace(" 2 13 ", " 2 15 ");
    let tok = "1000.0 0.0 1.0 0.001 0.0 0.0 1.0 1.0 0.01 0.0 0.0 0.0 0.0 1 100";
    assert!(Program::from_ir(&ticked(11, tok)).is_ok());
    refused(ticked(10, tok), "needs IR 11");
    refused(ticked(11, "1000.0 0.0 1.5 0.001 0.0 0.0 1.0 1.0 0.01 0.0 0.0 0.0 0.0 1 100"), "whole number of ticks");
    refused(ticked(11, "1000.0 0.0 1.0 0.001 0.0 0.0 1.0 1.0 0.01 0.0 0.0 0.0 0.0 0 100"), "portfolio");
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

/// Phase 3's planted bug against the cash invariant: a cash account of 1,000
/// buying at 400 with lots of 1, at the close, with no buffer. Toward zero it
/// holds 2 lots; to the nearest 3 (1,200), and the shortfall scaling's 2.5
/// rounds to 3 again, so the cash ends below `-1e-12 * equity`.
fn lots_cash_mismatch() -> Option<String> {
    let ins = [("open", "Price"), ("close", "Price"), ("w", "Ratio"), ("reb", "Bool")];
    let mut text = format!("weir-ir 9\n{}inputs 4\nlanes 1\nnodes 32\ninput 0 1 0.0\ninput 0 1 1.0\n\
                            input 0 1 2.0\ninput 0 1 3.0\nconst 0 1 nan\nconst 0 1 0.0\nconst 0 1 1.0\n",
                           decls(&ins, 2));
    // open, close, weight, rebalance; no delisting, lots of 1, no clock; fills at the close, no buffer
    text.push_str("portfolio 7 0 1 2 3 5 6 4 13 1000.0 1.0 0.0 0.0 0.0 0.0 1.0 1.0 0.0 0.0 0.0 0.0 0.0\n");
    for j in 1..N_OUT {
        text.push_str(&format!("slot 1 7 1 {j}.0\n"));
    }
    text.push_str(&format!("outputs 2 {} {}\n", 7 + OUT_CASH, 7 + OUT_EQUITY));
    let p = Program::from_ir(&text).unwrap();
    let d = Panel { lanes: 1, rows: 2, cols: vec![vec![400.0; 2], vec![400.0; 2], vec![1.0; 2], vec![1.0, 0.0]],
                    presence: vec![true; 2] };
    let out = batch(&p, &d); // (output, lane, row)
    (0..2).find_map(|r| {
        let (cash, equity) = (out[r], out[2 + r]);
        (cash < -1e-12 * equity).then(|| format!("row {r}: a cash account's cash is {cash} (equity {equity})"))
    })
}

/// A one-account hand program on `open`, `close`, `w`, `reb` and `lot`
/// (no delisting, no clock), a cash account with no buffer and no costs, with
/// minimum notional `min`, run as a batch over `lanes`, each a list of rows
/// `[open, close, w, reb, lot]`; returns output `m` of lane `l` at row `r`.
fn hand_lots(min: f64, lanes: &[&[[f64; 5]]]) -> impl Fn(usize, usize, usize) -> f64 {
    let ins = [("open", "Price"), ("close", "Price"), ("w", "Ratio"), ("reb", "Bool"), ("lot", "Volume")];
    let mut text = format!("weir-ir 9\n{}inputs 5\nlanes 1\nnodes 31\ninput 0 1 0.0\ninput 0 1 1.0\n\
                            input 0 1 2.0\ninput 0 1 3.0\ninput 0 1 4.0\nconst 0 1 nan\n", decls(&ins, N_OUT));
    text.push_str(&format!("portfolio 7 0 1 2 3 5 4 5 13 1000.0 0.0 0.0 0.0 0.0 0.0 1.0 1.0 0.0 0.0 {min:?} 0.0 0.0\n"));
    for j in 1..N_OUT {
        text.push_str(&format!("slot 1 6 1 {j}.0\n"));
    }
    let outs: Vec<String> = (0..N_OUT).map(|j| (6 + j).to_string()).collect();
    text.push_str(&format!("outputs {N_OUT} {}\n", outs.join(" ")));
    let p = Program::from_ir(&text).unwrap();
    let (n, rows) = (lanes.len(), lanes[0].len());
    let mut cols = vec![vec![0.0; n * rows]; 5];
    for (l, lane) in lanes.iter().enumerate() {
        for (r, v) in lane.iter().enumerate() {
            for c in 0..5 {
                cols[c][l * rows + r] = v[c];
            }
        }
    }
    let out = batch(&p, &Panel { lanes: n, rows, cols, presence: vec![true; n * rows] });
    move |m, l, r| out[(m * n + l) * rows + r]
}

/// A shortfall's scaled buys (an opening gap from 10 to 11, so the cash pays
/// for 1000/1100 of them): A's position is rounded to its lot of 1 (90 k =
/// 81.8 -> 81), and B's buy, 10 k = 9.09 units, 90.9 at the close of 10, is
/// below the minimum of 95 and dropped (Python's hand case).
fn scaled_min_mismatch() -> Option<String> {
    let o = hand_lots(95.0, &[&[[10.0, 10.0, 0.9, 1.0, 1.0], [11.0, 11.0, 0.9, 0.0, 1.0]],
                              &[[10.0, 10.0, 0.1, 1.0, 0.0], [11.0, 11.0, 0.1, 0.0, 0.0]]]);
    let (a, b) = (o(5, 0, 1), o(5, 1, 1)); // fill_qty
    (a != 81.0 || !b.is_nan()).then(|| format!("fills A {a}, B {b}: want 81 and none"))
}

/// The position after a scaled buy is rounded, not the order: A holds 33
/// (lots of 1), the lot becomes 2 and the target 100, the order 67; at an
/// opening gap to 11, 67 k = 60.9, so the position 93.9 rounds to 92.
fn scaled_position_mismatch() -> Option<String> {
    let o = hand_lots(0.0, &[&[[10.0, 10.0, 0.33, 1.0, 1.0], [10.0, 10.0, 1.0, 1.0, 2.0], [11.0, 11.0, 1.0, 0.0, 2.0]]]);
    let units = o(0, 0, 2);
    (units != 92.0).then(|| format!("units {units}, want 92"))
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_scaled_buys_not_checked_again_are_caught() {
    assert_caught(Bug::ScaledBuyNotChecked, scaled_min_mismatch);
    assert_caught(Bug::ScaledBuyNotChecked, check_goldens);
}

#[test]
fn planted_scaled_orders_rounded_instead_of_positions_are_caught() {
    assert_caught(Bug::ScaledOrderRounded, scaled_position_mismatch);
}

#[test]
fn planted_lots_to_the_nearest_are_caught_by_the_cash_invariant() {
    assert_caught(Bug::LotsNearest, lots_cash_mismatch);
    crate::cs::plant(Some(Bug::LotsNearest));
    let caught = lots_cash_mismatch();
    crate::cs::plant(None);
    assert_eq!(caught.as_deref(), Some("row 0: a cash account's cash is -200 (equity 1000)"));
}

#[test]
fn lots_read_as_exact_decimals_and_round_toward_zero() {
    let frac = |l: f64| lot_scale(l).map(|s| format!("{s:?}"));
    assert_eq!(frac(1e-5).as_deref(), Some("TickScale { p: 1, q: 100000 }"));
    assert_eq!(frac(0.25).as_deref(), Some("TickScale { p: 1, q: 4 }"));
    assert_eq!(frac(5.0).as_deref(), Some("TickScale { p: 5, q: 1 }"));
    assert_eq!(frac(123.456).as_deref(), Some("TickScale { p: 15432, q: 125 }"));
    for bad in [0.0, -0.01, f64::INFINITY, f64::NAN, 1.0 / 3.0, 2f64.powi(60), 1e-16, 0.1 + 0.2] {
        assert!(lot_scale(bad).is_none(), "{bad}");
    }
    assert_eq!(lot_units(0.30000000000000004, 0.1), 0.3); // float noise snaps
    assert_eq!(lot_units(0.29999999, 0.1), 0.2);
    assert_eq!(lot_units(2.7, 1.0), 2.0);
    assert_eq!(lot_units(-7.9, 5.0), -5.0); // toward zero for a short
    assert_eq!(lot_units(2.5, f64::NAN), 2.5); // fractional
    assert_eq!(lot_units(2.5, 0.0), 2.5);
    assert!(lot_units(2.5, -1.0).is_nan()); // an unreadable lot: no order
    assert!(lot_units(1e300, 0.01).is_nan()); // more than 2^53 lots
    assert!(lot_units(f64::INFINITY, 0.01).is_nan());
}

#[test]
#[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
fn the_goldens_catch_most_planted_bugs() {
    for bug in [Bug::SolvePreTrade, Bug::AbsentTradesAtMark, Bug::DelistingLeftOpen, Bug::RebalanceLaneZero,
                Bug::RebalanceEveryBar, Bug::BuysBeforeSells, Bug::LotsNearest] {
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
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_stale_new_portfolio_lane_is_caught() {
    // the batch schedule makes every lane at the start; only the live one adds lanes as they list
    assert_caught(Bug::StaleNewLane, || schedules_mismatch(0..60));
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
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
#[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
fn golden_portfolio_runs_in_both_schedules() {
    let (p, d, _) = read_golden("v9_portfolio");
    assert_eq!(p.ir_version(), 9);
    assert_same(&batch(&p, &d), &live(&p, &d), "v9_portfolio");
}

// ------------------------------------------------------------------ snapshots

/// The cross-sections of a panel, one per row, a lane added when it first
/// appears: (values lane-major, presence).
fn sections(d: &Panel) -> Vec<(Vec<f64>, Vec<bool>)> {
    let (n, t) = (d.lanes, d.rows);
    let mut lanes = 0;
    (0..t)
        .map(|r| {
            if let Some(l) = (0..n).rev().find(|&l| d.presence[l * t + r]) {
                lanes = lanes.max(l + 1);
            }
            let values = (0..lanes).flat_map(|l| d.cols.iter().map(move |c| c[l * t + r])).collect();
            (values, (0..lanes).map(|l| d.presence[l * t + r]).collect())
        })
        .collect()
}

fn feed(s: &mut crate::PanelStream, rows: &[(Vec<f64>, Vec<bool>)]) -> Vec<u64> {
    let k = s.program().outputs().len();
    let mut all = Vec::new();
    for (values, presence) in rows {
        let mut out = vec![0.0; presence.len() * k];
        s.update(values, presence, &mut out).unwrap();
        all.extend(out.iter().map(|v| v.to_bits()));
    }
    all
}

/// Split points on trading portfolios: A runs every row; B runs `k`,
/// snapshots, is restored into C, and C runs the rest. A's and C's outputs
/// are bit-identical, and so are their final snapshots. Returns the first
/// mismatch, and counts the splits with an order pending, a position held,
/// and a lane listing after the split.
fn split_mismatch(seeds: std::ops::Range<u64>) -> (Option<String>, [usize; 4]) {
    let mut seen = [0usize; 4]; // splits, with a pending order, with a position, with a listing after
    for (s, p, _, _, d) in cases(seeds) {
        let rows = sections(&d);
        let mut a = p.panel_stream();
        let all = feed(&mut a, &rows);
        let mut rng = Rng(s | 1);
        for k in [0, d.rows, rng.below(d.rows as u64 + 1) as usize, rng.below(d.rows as u64 + 1) as usize] {
            let mut b = p.panel_stream();
            let before = feed(&mut b, &rows[..k]);
            let snap = b.snapshot();
            let mut c = match crate::PanelStream::restore(&p, &snap) {
                Ok(c) => c,
                Err(e) => return (Some(format!("seed {s}: restore at row {k}: {e}")), seen),
            };
            if c.snapshot() != snap {
                return (Some(format!("seed {s}: restoring at row {k} changed the state")), seen);
            }
            let after = feed(&mut c, &rows[k..]);
            if before.into_iter().chain(after).collect::<Vec<_>>() != all {
                return (Some(format!("seed {s}: split at row {k}: the outputs differ")), seen);
            }
            if c.snapshot() != a.snapshot() {
                return (Some(format!("seed {s}: split at row {k}: the final states differ")), seen);
            }
            // what the split cut through, from the uninterrupted outputs of row k - 1
            if k > 0 && k < d.rows {
                let k_out = p.outputs().len();
                let width: usize = rows[..k - 1].iter().map(|r| r.1.len() * k_out).sum();
                let last = &all[width..width + rows[k - 1].1.len() * k_out];
                let any = |j: usize| last.chunks(k_out).any(|o| { let v = f64::from_bits(o[j]); !v.is_nan() && v != 0.0 });
                seen[0] += 1;
                seen[1] += any(4) as usize;
                seen[2] += any(OUT_UNITS) as usize;
                seen[3] += (a.lanes() > b.lanes()) as usize;
            }
        }
    }
    (None, seen)
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn a_restored_portfolio_continues_bit_for_bit() {
    let (m, [splits, pending, held, listed]) = split_mismatch(0..120);
    assert_eq!(m, None);
    // the splits cut through pending orders, open positions and later listings
    assert!(pending * 5 > splits && held * 2 > splits && listed * 8 > splits,
            "{splits} splits: {pending} with an order pending, {held} with a position, {listed} listings after");
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn a_restored_single_instrument_portfolio_continues_bit_for_bit() {
    for (s, p, _, _, d) in cases(0..60) {
        let t = d.rows;
        let rows: Vec<Vec<f64>> = (0..t).map(|r| {
            let mut v: Vec<f64> = d.cols.iter().map(|c| c[r]).collect();
            v[0] = 1.7e15 + 8.64e10 * r as f64; // lane 0's cells, with the clock where it is absent
            v
        }).collect();
        let run = |st: &mut crate::Stream, rows: &[Vec<f64>]| -> Vec<u64> {
            let mut out = vec![0.0; st.program().outputs().len()];
            rows.iter().flat_map(|r| {
                st.update_into(r, &mut out).unwrap();
                out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            }).collect()
        };
        let mut a = p.stream();
        let all = run(&mut a, &rows);
        let k = Rng(s | 1).below(t as u64 + 1) as usize;
        let mut b = p.stream();
        let mut joined = run(&mut b, &rows[..k]);
        let mut c = crate::Stream::restore(&p, &b.snapshot()).unwrap();
        joined.extend(run(&mut c, &rows[k..]));
        assert!(joined == all && c.snapshot() == a.snapshot(), "seed {s}: split at tick {k}");
    }
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_portfolio_missing_from_the_snapshot_is_caught() {
    // design 0015 §9 phase 4: a restored live portfolio that starts afresh (no cash spent, nothing held or pending)
    assert_caught(Bug::PortfolioNotSaved, || split_mismatch(0..60).0);
}

// ------------------------------------------------------------ live (phase 4)

/// `tests/fixtures/portfolio_long_short.weir-ir`: weights `w` at closes where `flag` is 1, long/short, gross 2.
pub(crate) fn long_short() -> Program {
    Program::load(crate::panel_tests::golden_dir().join("..").join("fixtures").join("portfolio_long_short.weir-ir"))
        .unwrap()
}

/// The bust case of `tests/test_portfolio_live.py`: A long and B short at
/// day 0's close; B triples at day 2's close and the account busts; B has
/// no bar at day 3, so its liquidation waits for day 4. Each row is (values
/// lane-major: open, close, w, flag, _delist per lane; presence).
pub(crate) fn bust_rows() -> Vec<(Vec<f64>, Vec<bool>)> {
    let (t, n) = (true, f64::NAN);
    vec![
        (vec![10.0, 10.0, 1.0, 1.0, 0.0, 10.0, 10.0, -1.0, 1.0, 0.0], vec![t, t]),
        (vec![10.0, 10.0, 1.0, 0.0, 0.0, 10.0, 10.0, -1.0, 0.0, 0.0], vec![t, t]),
        (vec![10.0, 9.0, 1.0, 1.0, 0.0, 10.0, 22.0, -1.0, 1.0, 0.0], vec![t, t]),
        (vec![9.0, 9.0, 1.0, 1.0, 0.0, n, n, n, n, n], vec![t, false]),
        (vec![9.0, 9.0, 1.0, 1.0, 0.0, 22.0, 22.0, -1.0, 1.0, 0.0], vec![t, t]),
    ]
}

#[test]
fn portfolio_orders_include_the_liquidation_of_a_bust_account() {
    let p = long_short();
    let k = p.outputs().len();
    let (units, order, stopped) = (OUT_UNITS, 4, portfolio::N_LANE_OUT + 11);
    let mut s = p.panel_stream();
    let mut out = vec![0.0; 2 * k];
    let mut orders = [0.0; 2];
    let mut got = Vec::new();
    for (values, presence) in bust_rows() {
        s.update(&values, &presence, &mut out).unwrap();
        assert!(s.portfolio_orders(&mut orders).unwrap());
        got.push((orders, out[order], out[k + order], out[units], out[k + units], out[stopped]));
    }
    let (o0, o1, o2, o3, o4) = (got[0], got[1], got[2], got[3], got[4]);
    assert_eq!((o0.0, o0.5), ([o0.1, o0.2], 0.0)); // a rebalance: the `order` outputs
    assert!(o0.1 > 0.0 && o0.2 < 0.0);
    assert_eq!(o1.0, [0.0, 0.0]); // no rebalance
    assert_eq!((o2.0, o2.1, o2.2, o2.5), ([-o2.3, -o2.4], 0.0, 0.0, 1.0)); // bust: every holding, not in `order`
    assert_eq!(o3.0, [0.0, -o2.4]); // A filled; B was absent and still has to close
    assert_eq!(o4.0, [0.0, 0.0]);
    assert_eq!(o4.4, 0.0);
    // the wrong length is refused; a program without a portfolio says so
    assert!(s.portfolio_orders(&mut [0.0; 3]).is_err());
    let (g, _, _) = read_golden("v8_panel_strategy");
    assert!(!g.panel_stream().portfolio_orders(&mut []).unwrap());
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn portfolio_orders_are_the_order_outputs_until_a_bust() {
    let mut checked = 0;
    // `absent="last_close"` (refused live) gives absent lanes orders too: left out
    for (s, p, _, _, d) in cases(0..120).filter(|c| !c.3) {
        let k = p.outputs().len();
        let mut st = p.panel_stream();
        for (values, presence) in sections(&d) {
            let mut out = vec![0.0; presence.len() * k];
            st.update(&values, &presence, &mut out).unwrap();
            let mut orders = vec![0.0; presence.len()];
            assert!(st.portfolio_orders(&mut orders).unwrap());
            let row = out.chunks(k).zip(&presence).find(|(_, &p)| p).map(|(o, _)| o);
            if row.map_or(true, |o| o[portfolio::N_LANE_OUT + 11] != 0.0) {
                break; // no lane present to read `stopped` from, or bust: the hand case covers the liquidation
            }
            for (l, &here) in presence.iter().enumerate() {
                let want = if here { out[l * k + 4] } else { 0.0 };
                assert_eq!(orders[l].to_bits(), want.to_bits(), "seed {s}, lane {l}");
                checked += usize::from(want != 0.0);
            }
        }
    }
    assert!(checked > 500, "{checked} orders checked");
    // lane A's close is 0 at a rebalance with weight 0, as in `tests/zero_close.rs`: the order that closes it
    // (a NaN one, 0 / 0, before LUC-173)
    let p = long_short();
    let k = p.outputs().len();
    let mut st = p.panel_stream();
    let (mut last, mut held) = ([0.0; 2], 0.0);
    for values in [[10.0, 10.0, 0.5, 1.0, 0.0, 10.0, 10.0, 0.5, 1.0, 0.0],
                   [10.0, 0.0, 0.0, 1.0, 0.0, 10.0, 10.0, 0.5, 1.0, 0.0]] {
        let mut out = vec![0.0; 2 * k];
        st.update(&values, &[true, true], &mut out).unwrap();
        let mut orders = [0.0; 2];
        assert!(st.portfolio_orders(&mut orders).unwrap());
        for l in 0..2 {
            assert_eq!(orders[l].to_bits(), out[l * k + 4].to_bits(), "lane {l}");
        }
        (last, held) = (orders, out[0]);
    }
    assert_eq!(last[0], -held, "lane A closes at the zero close");
    assert!(held > 0.0);
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_orders_from_post_fill_positions_are_caught() {
    // the goldens rebalance on rows whose open filled the previous orders
    assert_caught(Bug::OrdersFromPostFillPositions, check_goldens);
}

#[test]
fn a_portfolio_snapshot_with_the_wrong_lane_count_is_refused() {
    let (p, _, _) = random_program(3);
    let d = portfolio_panel(5);
    let mut s = p.panel_stream();
    feed(&mut s, &sections(&d));
    let snap = s.snapshot();
    // the portfolio's lane count is the last u64 field before its lanes: find it by its value and position
    let lanes = s.lanes() as u64;
    let state_len = 8 + s.lanes() * 5 * 8 + 4 * 8 + 2 + 3 * 8;
    let at = snap.len() - 8 - state_len;
    assert_eq!(snap[at..at + 8], lanes.to_le_bytes());
    let mut bad = snap.clone();
    bad[at..at + 8].copy_from_slice(&(lanes + 1).to_le_bytes());
    let n = bad.len();
    let sum = crate::snapshot::fnv1a(&bad[..n - 8]);
    bad[n - 8..].copy_from_slice(&sum.to_le_bytes());
    let e = crate::PanelStream::restore(&p, &bad).unwrap_err();
    assert!(e.to_string().contains("lane count"), "{e}");
}

/// Two instruments, each with its own split (design 0020, §6.3): half the account in each at row 1's opens (10 and
/// 20), then lane 1 splits 2-for-1 on row 2 and lane 0 1-for-2 on row 3. Only the splitting lane's units and mark
/// change, by exactly its ratio, and the equity never does. In both schedules.
#[test]
fn each_lane_of_a_portfolio_splits_by_its_own_ratio() {
    let inputs = [("open", "Price"), ("close", "Price"), ("flag", "Bool"), ("_split", "Ratio")];
    let slots: String = (1..N_OUT).map(|j| format!("slot 1 6 1 {j}.0\n")).collect();
    let outs: String = (0..N_OUT).map(|j| format!(" {}", 6 + j)).collect();
    let p = Program::from_ir(&format!(
        "weir-ir 18\n{}inputs 4\nlanes 1\nnodes {}\ninput 0 1 0.0\ninput 0 1 1.0\ninput 0 1 2.0\ninput 0 1 3.0\n\
         const 0 1 0.5\nconst 0 1 nan\n\
         portfolio 8 0 1 4 2 5 5 5 3 16 1000.0 0.0 0.0 0.0 0.0 0.0 1.0 1.0 0.0 0.0 0.0 0.0 0.0 0 0 2\n\
         {slots}outputs {N_OUT}{outs}\n", decls(&inputs, N_OUT), 6 + N_OUT)).unwrap();
    let (lanes, rows) = (2, 4);
    // by lane, then row; the open and the close are the same
    let px = [10.0, 10.0, 10.0, 20.0, 20.0, 20.0, 10.0, 10.0];
    let flag = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let split = [1.0, 1.0, 1.0, 0.5, 1.0, 1.0, 2.0, 1.0];
    let d = Panel { lanes, rows, cols: vec![px.to_vec(), px.to_vec(), flag.to_vec(), split.to_vec()],
                    presence: vec![true; lanes * rows] };
    let units = [[0.0, 50.0, 50.0, 25.0], [0.0, 25.0, 50.0, 50.0]];
    let out = batch(&p, &d);
    assert_same(&out, &live(&p, &d), "backtest and live");
    let at = |j: usize, l: usize, r: usize| out[(j * lanes + l) * rows + r];
    for (l, want) in units.iter().enumerate() {
        for (r, &u) in want.iter().enumerate() {
            assert_eq!((at(OUT_UNITS, l, r), at(OUT_MARK, l, r)), (u, px[l * rows + r]), "lane {l}, row {r}");
            assert_eq!(at(OUT_EQUITY, l, r), 1000.0, "lane {l}, row {r}");
        }
    }
}
