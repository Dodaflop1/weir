//! Design 0019's rolling operators in the Rust engine (phase 2): the IR 14
//! golden in every schedule (batch in blocks of any size, tick by tick,
//! restarted from a snapshot at every row, the panel golden in the dense and
//! long layouts and the live panel, each lane alone), phase 1's Python
//! snapshot restored and continued, a brute-force order-statistic oracle, the
//! parser's checks, and the planted bugs of §6.4 and §11, each caught and then
//! reverted.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use crate::cs::Bug;
use crate::panel_tests::{assert_caught, golden_dir, same, Panel};
use crate::tf_tests::{backtest, live_panel, mismatch, read_golden};
use crate::{batch, LoadError, Program, Stream};

const GOLDEN: &str = "v14_rolling";

/// The golden's last output, `xs_rank`, ranks across lanes; every other output reads its own lane only.
const CROSS_LANE: usize = 44;

/// Tick by tick; at `split`, a snapshot restored into a fresh stream takes over. `Err` if it doesn't restore.
fn live(p: &Program, cols: &[Vec<f64>], split: Option<usize>) -> Result<Vec<f64>, String> {
    let (t, k) = (cols[0].len(), p.outputs().len());
    let mut s = p.stream();
    let mut out = vec![0.0; k * t];
    let mut row = vec![0.0; k];
    for i in 0..t {
        if split == Some(i) {
            s = Stream::restore(p, &s.snapshot()).map_err(|e| format!("restore at row {i}: {e}"))?;
        }
        let ins: Vec<f64> = cols.iter().map(|c| c[i]).collect();
        s.update_into(&ins, &mut row).unwrap();
        for (j, &y) in row.iter().enumerate() {
            out[j * t + i] = y;
        }
    }
    Ok(out)
}

/// The golden in the batch schedule (blocks of 1, 7 and the default) and tick by tick.
fn check_golden() -> Option<String> {
    let (p, cols, rows) = read_golden(GOLDEN);
    for block in [1, 7, batch::BLOCK] {
        if let Some(m) = mismatch(GOLDEN, &format!("batch, blocks of {block}"), &rows, &backtest(&p, &cols, block)) {
            return Some(m);
        }
    }
    match live(&p, &cols, None) {
        Ok(got) => mismatch(GOLDEN, "live", &rows, &got),
        Err(e) => Some(e),
    }
}

/// Restarted from a snapshot at every `every`th row.
fn check_restarts(every: usize) -> Option<String> {
    let (p, cols, rows) = read_golden(GOLDEN);
    (0..rows.len()).step_by(every).find_map(|split| match live(&p, &cols, Some(split)) {
        Ok(got) => mismatch(GOLDEN, &format!("restored at row {split}"), &rows, &got),
        Err(e) => Some(e),
    })
}

fn check_golden_and_restarts() -> Option<String> {
    check_golden().or_else(|| check_restarts(23))
}

#[test]
#[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
fn the_golden_reproduces_the_python_engine() {
    assert_eq!(check_golden(), None);
}

/// Every kernel's state is in the snapshot: the rings, the deques, the
/// counters and moments, the runs, the row counter, the gated nodes' held outputs.
#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn restarts_at_every_row_continue_bit_for_bit() {
    assert_eq!(check_restarts(1), None);
}

/// Where `got` (k, lanes, rows) differs from the panel golden's cells.
fn panel_mismatch(what: &str, d: &Panel, cells: &[(usize, usize, Vec<f64>)], got: &[f64]) -> Option<String> {
    let (n, t) = (d.lanes, d.rows);
    cells.iter().find_map(|(r, l, want)| {
        want.iter().enumerate().find_map(|(j, &w)| {
            let g = got[(j * n + l) * t + r];
            (!same(g, w)).then(|| format!("{GOLDEN} ({what}): output {j} at row {r}, lane {l}: {g} != {w}"))
        })
    })
}

/// The panel golden in the dense and long batch layouts and the live panel
/// (restarted every `every` rows), and each lane alone (0004 D2): every
/// per-lane output of a lane equals the lane's rows run as one instrument.
fn check_panel(every: usize) -> Option<String> {
    let (p, d, cells) = crate::panel_tests::read_golden(GOLDEN);
    if let Some(m) = panel_mismatch("batch", &d, &cells, &crate::panel_tests::batch(&p, &d)) {
        return Some(m);
    }
    for seed in [0, 1] {
        if let Some(m) = panel_mismatch("long", &d, &cells, &crate::panel_tests::batch_long(&p, &d, seed)) {
            return Some(m);
        }
    }
    for split in (0..d.rows).step_by(every).map(Some).chain([None]) {
        let got = live_panel(&p, &d, split);
        if let Some(m) = panel_mismatch(&format!("live, restored at row {split:?}"), &d, &cells, &got) {
            return Some(m);
        }
    }
    let (n, t) = (d.lanes, d.rows);
    for l in 0..n {
        let rows: Vec<usize> = (0..t).filter(|&r| d.presence[l * t + r]).collect();
        let cols: Vec<Vec<f64>> = d.cols.iter().map(|c| rows.iter().map(|&r| c[l * t + r]).collect()).collect();
        let alone = backtest(&p, &cols, batch::BLOCK);
        for j in (0..p.outputs().len()).filter(|&j| j != CROSS_LANE) {
            for (i, &r) in rows.iter().enumerate() {
                let want = cells.iter().find(|c| c.0 == r && c.1 == l).map(|c| c.2[j]);
                let got = alone[j * rows.len() + i];
                if want.map_or(true, |w| !same(got, w)) {
                    return Some(format!("lane {l} alone: output {j} at row {r}: {got} != {want:?}"));
                }
            }
        }
    }
    None
}

#[test]
#[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
fn the_panel_golden_in_every_schedule() {
    assert_eq!(check_panel(1), None);
}

/// A snapshot the Python engine of phase 1 wrote (main before LUC-103, design
/// 0019 §11 amendment 3: the tags and layouts are kept) restores here and
/// continues with the outputs phase 1 recorded.
#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn a_phase_1_python_snapshot_restores_and_continues() {
    let dir = golden_dir().join("snapshots");
    let p = Program::load(golden_dir().join(format!("{GOLDEN}.weir-ir"))).unwrap();
    let bytes = std::fs::read(dir.join("rolling_phase1.weir-state")).unwrap();
    let text = std::fs::read_to_string(dir.join("rolling_phase1.ticks")).unwrap();
    let hex = |s: &str| f64::from_bits(u64::from_str_radix(s, 16).unwrap());
    let mut s = Stream::restore(&p, &bytes).unwrap();
    let mut out = vec![0.0; p.outputs().len()];
    let mut n = 0;
    for line in text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
        let (ins, outs) = line.split_once("->").unwrap();
        let ins: Vec<f64> = ins.split_whitespace().map(hex).collect();
        s.update_into(&ins, &mut out).unwrap();
        for (j, (got, want)) in out.iter().zip(outs.split_whitespace().map(hex)).enumerate() {
            assert!(same(*got, want), "tick {n} after the snapshot, output {j}: {got} != {want}");
        }
        n += 1;
    }
    assert_eq!(n, 170);
    // and the Rust engine writes the same bytes Python did at that point
    let (_, cols, _) = read_golden(GOLDEN);
    let mut fresh = p.stream();
    for i in 0..230 {
        let ins: Vec<f64> = cols.iter().map(|c| c[i]).collect();
        fresh.update_into(&ins, &mut out).unwrap();
    }
    assert_eq!(fresh.snapshot(), bytes);
}

// ------------------------------------------------------------- an independent oracle

/// A small deterministic generator.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// A value on a coarse grid (ties), with -0.0, +0.0, NaN and infinities among them.
    fn value(&mut self) -> f64 {
        match self.next() % 40 {
            0 => f64::NAN,
            1 => -0.0,
            2 => 0.0,
            3 => f64::INFINITY,
            4 => f64::NEG_INFINITY,
            k => (k % 9) as f64 * 0.5 - 2.0,
        }
    }
}

/// What a window's order statistic is, re-sorting the window from scratch:
/// the quantile written out for each mode, independently of `rolling.rs`.
fn brute(window: &[f64], kind: u8, q: f64, interp: u8, x: f64) -> f64 {
    if window.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let mut s = window.to_vec();
    s.sort_by(f64::total_cmp);
    let k = s.len();
    match kind {
        0 => {
            if k % 2 == 1 {
                s[k / 2]
            } else {
                (s[k / 2] + s[k / 2 - 1]) / 2.0
            }
        }
        1 => {
            if k == 1 {
                return s[0];
            }
            let pos = q * (k - 1) as f64;
            let lo = pos.floor() as usize;
            if lo as f64 == pos {
                return s[lo];
            }
            let frac = pos - lo as f64;
            match interp {
                0 => s[lo] + (s[lo + 1] - s[lo]) * frac,
                1 => s[lo],
                2 => s[lo + 1],
                3 => s[if frac == 0.5 { lo + lo % 2 } else if frac < 0.5 { lo } else { lo + 1 }],
                _ => (s[lo] + s[lo + 1]) / 2.0,
            }
        }
        _ => {
            let below = s.iter().filter(|&&v| v < x).count();
            let upto = s.iter().filter(|&&v| v <= x).count();
            (below + 1 + upto) as f64 / 2.0
        }
    }
}

/// Every count-window order statistic of a random series, against `brute`, bit for bit (the sign of a zero included).
fn check_brute_force() -> Option<String> {
    for (seed, n) in [(1u64, 3usize), (2, 4), (3, 7), (4, 12)] {
        let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let xs: Vec<f64> = (0..500).map(|_| rng.value()).collect();
        for (kind, q, interp) in [(0u8, 0.0, 0u8), (1, 0.3, 0), (1, 0.0, 1), (1, 0.55, 2), (1, 0.375, 3), (1, 0.9, 4),
                                  (1, 0.5, 1), (2, 0.0, 0)] {
            let ir = format!("weir-ir 14\ninput 0 x Ratio\noutput 0 y Ratio\ninputs 1\nnodes 2\ninput 0 1 0.0\n\
                              rord 1 0 7 {kind}.0 {n}.0 {q:?} {interp}.0 0.0 1.0 0.0\noutput 1\n");
            let p = Program::from_ir(&ir).unwrap();
            let got = backtest(&p, std::slice::from_ref(&xs), batch::BLOCK);
            for i in n - 1..xs.len() {
                let want = brute(&xs[i + 1 - n..=i], kind, q, interp, xs[i]);
                let want = if kind == 2 && xs[i].is_nan() { f64::NAN } else { want };
                let want = crate::kernels::output(want); // written as outputs are: every NaN as one NaN (LUC-137)
                if !same(got[i], want) {
                    return Some(format!("n {n} kind {kind} q {q} interp {interp} at {i}: {} != {want}", got[i]));
                }
            }
        }
    }
    None
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn order_statistics_equal_a_brute_force_resort() {
    assert_eq!(check_brute_force(), None);
}

// ------------------------------------------------------------- the parser

#[test]
fn the_parser_checks_the_new_ops() {
    let ir = |v: u32, node: &str, n: usize| {
        let inputs = (0..n).map(|i| format!("input {i} x{i} Ratio\n")).collect::<String>();
        let nodes = (0..n).map(|i| format!("input 0 1 {i}.0\n")).collect::<String>();
        format!("weir-ir {v}\n{inputs}output 0 y Ratio\ninputs {n}\nnodes {}\n{nodes}{node}\noutput {n}\n", n + 1)
    };
    for (node, n) in [("rord 1 0 7 1.0 5.0 0.3 0.0 0.0 1.0 0.0", 1), ("trord 2 0 1 7 2.0 5000000.0 0.0 0.0 1.0 0.0 1.0", 2),
                      ("rco 2 0 1 3 6.0 2.0 1.0", 2), ("trco 3 0 1 2 3 0.0 1000000.0 0.0", 3), ("rmdev 1 0 1 3.0", 1),
                      ("rwsum 1 0 4 3.0 0.25 -1.0 2.5", 1)] {
        assert!(Program::from_ir(&ir(14, node, n)).is_ok(), "{node}");
        match Program::from_ir(&ir(13, node, n)) {
            Err(LoadError::Parse { message, .. }) => assert!(message.contains("needs IR 14"), "{node}: {message}"),
            other => panic!("{node}: {other:?}"),
        }
    }
    for (node, n, why) in [
        ("rord 1 0 7 3.0 5.0 0.3 0.0 0.0 1.0 0.0", 1, "kind"),
        ("rord 1 0 7 1.0 5.0 1.5 0.0 0.0 1.0 0.0", 1, "outside 0 to 1"),
        ("rord 1 0 7 1.0 5.0 nan 0.0 0.0 1.0 0.0", 1, "outside 0 to 1"),
        ("rord 1 0 7 1.0 5.0 0.3 6.0 0.0 1.0 0.0", 1, "interpolation"),
        ("rord 1 0 7 2.0 5.0 0.0 0.0 3.0 1.0 0.0", 1, "rank method"),
        ("rord 1 0 7 2.0 5.0 0.0 0.0 0.0 0.5 0.0", 1, "ascending"),
        ("rord 1 0 7 2.0 0.0 0.0 0.0 0.0 1.0 0.0", 1, "window"),
        ("rord 1 0 6 2.0 5.0 0.0 0.0 0.0 1.0", 1, "takes 7 params"),
        ("trord 1 0 7 2.0 5000000.0 0.0 0.0 0.0 1.0 0.0", 1, "takes 2 args"),
        ("trord 2 0 1 7 2.0 0.5 0.0 0.0 0.0 1.0 0.0", 2, "duration"),
        ("rco 2 0 1 3 7.0 5.0 1.0", 2, "kind"),
        ("rco 2 0 1 3 0.0 1.0 1.0", 2, "at least 2"),
        ("rco 2 0 1 3 0.0 5.0 2.0", 2, "has_x"),
        ("rmdev 1 0 1 0.0", 1, "window"),
        ("rwsum 1 0 3 2.0 1.0 inf", 1, "not finite"),
        ("rwsum 1 0 3 3.0 1.0 1.0", 1, "n weights"),
    ] {
        match Program::from_ir(&ir(14, node, n)) {
            Err(LoadError::Parse { message, line, .. }) => {
                assert!(message.contains(why), "{node}: {message}");
                assert!(line > 0, "{node}: the error names the line");
            }
            other => panic!("{node}: {other:?}"),
        }
    }
}

// ------------------------------------------------------------- snapshots

/// A snapshot whose ring was changed (under a valid checksum) loads the sorted
/// window of that ring, never one the snapshot claims: after the next tick the
/// window's minimum is the changed value.
fn check_sorted_rebuilt_on_load() -> Option<String> {
    let ir = "weir-ir 14\ninput 0 x Ratio\noutput 0 y Ratio\ninputs 1\nnodes 2\ninput 0 1 0.0\n\
              rord 1 0 7 1.0 4.0 0.0 1.0 0.0 1.0 0.0\noutput 1\n";
    let p = Program::from_ir(ir).unwrap();
    let mut s = p.stream();
    for v in [12345.625, 3.0, 1.0, 2.0] {
        s.update(&[v]).unwrap();
    }
    let mut bytes = s.snapshot();
    let three = 3.0f64.to_le_bytes();
    let at = bytes.windows(8).position(|w| w == three)?; // the ring's second value
    bytes[at..at + 8].copy_from_slice(&(-7.5f64).to_le_bytes());
    reseal(&mut bytes);
    let mut r = match Stream::restore(&p, &bytes) {
        Ok(r) => r,
        Err(e) => return Some(format!("refused: {e}")),
    };
    let y = r.update(&[5.0]).unwrap();
    (y != -7.5).then(|| format!("a sorted window that isn't its ring's: {y}"))
}

/// A valid checksum over `bytes` after an edit, so the edit reaches the kernels' `load` checks.
fn reseal(bytes: &mut [u8]) {
    let body = bytes.len() - 8;
    let sum = crate::snapshot::fnv1a(&bytes[..body]);
    bytes[body..].copy_from_slice(&sum.to_le_bytes());
}

/// A program of one `rco` / `trco` node over inputs `y`, `x` (and `t`), its kind and window given.
fn co_program(node: &str, timed: bool) -> Program {
    let (t_in, n) = if timed { ("input 2 t Time time\n", 3) } else { ("", 2) };
    let ins = (0..n).map(|i| format!("input 0 1 {i}.0\n")).collect::<String>();
    Program::from_ir(&format!("weir-ir 14\ninput 0 y Ratio\ninput 1 x Ratio\n{t_in}output 0 o Ratio\ninputs {n}\n\
                               nodes {}\n{ins}{node}\noutput {n}\n", n + 1)).unwrap()
}

/// The `u64` at `back` bytes before the checksum (the last node's state ends there), rewritten by `f`.
fn edit_u64(bytes: &mut [u8], back: usize, f: impl Fn(u64) -> u64) {
    let at = bytes.len() - 8 - back;
    let v = u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
    bytes[at..at + 8].copy_from_slice(&f(v).to_le_bytes());
    reseal(bytes);
}

/// A co-moment kernel's snapshot whose runs of equal values, or whose row counter, disagree with its window
/// (under a valid checksum) is refused: `load` checks them against the pairs it holds (design 0019, §11.2).
/// `rco`'s state ends with the row counter, then nine `f64` moments and the runs `rx`, `ry`; `trco`'s ends
/// with the same moments and runs.
#[test]
fn co_moment_snapshots_with_wrong_runs_or_counter_are_refused() {
    let ys = [1.0, 2.5, 2.0, 4.0, 3.5, 5.0, 4.5, 6.0, 7.0, 6.5, 8.0, 9.5];
    let xs = [1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 5.0, 5.0, 6.0, 6.0, 6.0, 7.0]; // the latest x ends a run of 1
    for (timed, node) in [(false, "rco 2 0 1 3 4.0 5.0 1.0"), (false, "rco 2 0 1 3 4.0 5.0 0.0"),
                          (true, "trco 3 0 1 2 3 4.0 5000000.0 1.0")] {
        let p = co_program(node, timed);
        let mut s = p.stream();
        for (i, (&y, &x)) in ys.iter().zip(&xs).enumerate() {
            let row = if timed { vec![y, x, 1e15 + 1e6 * i as f64] } else { vec![y, x] };
            s.update(&row).unwrap();
        }
        let good = s.snapshot();
        assert!(Stream::restore(&p, &good).is_ok(), "{node}");
        // rx (16 bytes before the checksum's end of state: rx, then ry): one more than the window shows
        for bump in [|v: u64| v + 1, |_| 0] {
            let mut bad = good.clone();
            edit_u64(&mut bad, 16, bump);
            assert!(Stream::restore(&p, &bad).is_err(), "{node}: a run that doesn't match the window loaded");
        }
        if !timed && node.ends_with("0.0") {
            // the row counter: before the moments (9 f64) and the runs (2 u64)
            for f in [|v: u64| v + 1, |_| 0, |_| 3] {
                let mut bad = good.clone();
                edit_u64(&mut bad, 8 * 9 + 16 + 8, f);
                assert!(Stream::restore(&p, &bad).is_err(), "{node}: a row counter that doesn't match loaded");
            }
        }
    }
}

/// The column schedule's fast path (`RollCo::run`) keeps the runs of equal values as `step` does: on a
/// count window that becomes constant by sliding, the batch equals the live run bit for bit, and the
/// covariance is exactly 0 (the correlation NaN) from the tick the window holds one value only.
#[test]
fn the_fast_path_keeps_the_runs_of_equal_values() {
    let n = 5usize;
    let mut xs = vec![0.1, 0.2, 0.3];
    xs.extend(std::iter::repeat(0.3).take(2 * n));
    xs.extend([0.7, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.9]);
    let ys: Vec<f64> = (0..xs.len()).map(|i| ((i * 7919) % 13) as f64 * 0.25).collect();
    for kind in [0, 1] {
        let p = co_program(&format!("rco 2 0 1 3 {kind}.0 {n}.0 1.0"), false);
        let cols = vec![ys.clone(), xs.clone()];
        let batch = backtest(&p, &cols, batch::BLOCK);
        let live = live(&p, &cols, None).unwrap();
        for i in 0..xs.len() {
            assert!(same(batch[i], live[i]), "kind {kind} at {i}: batch {} != live {}", batch[i], live[i]);
            let constant = i + 1 >= n && xs[i + 1 - n..=i].iter().all(|&v| v == xs[i]);
            if constant {
                assert!(if kind == 0 { batch[i] == 0.0 } else { batch[i].is_nan() }, "kind {kind} at {i}: {}", batch[i]);
            }
        }
    }
}

/// `rolling_meandev`'s first pass (the mean) adds the window oldest first, as Python's: on a window of
/// values from 1e-21 to 1e30 the order shows in the last bits (newest first gives ...064e29).
#[test]
fn meandev_sums_oldest_first() {
    let w = [-2.41e-15, -5.72e+29, 0.0034, 7.7e+29, -8.55e+28, -8.11e+27, -7.57e-21, -2.42e-12, 1.89e-17, 9.89e-19,
             -4.67e+29];
    let p = Program::from_ir("weir-ir 14\ninput 0 x Ratio\noutput 0 d Ratio\ninputs 1\nnodes 2\ninput 0 1 0.0\n\
                              rmdev 1 0 1 11.0\noutput 1\n").unwrap();
    let got = backtest(&p, &[w.to_vec()], batch::BLOCK);
    assert_eq!(got[10].to_bits(), 1.8647388429752067e29f64.to_bits(), "{}", got[10]);
}

#[test]
fn the_sorted_window_is_rebuilt_from_the_ring() {
    assert_eq!(check_sorted_rebuilt_on_load(), None);
}

// ------------------------------------------------------------- planted bugs (§6.4, §11)

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_removal_by_numeric_order_is_caught() {
    assert_caught(Bug::RemovedByNumericOrder, check_golden);
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_leaving_value_kept_beside_a_duplicate_is_caught() {
    assert_caught(Bug::LeavingKeptBesideDuplicate, check_golden);
    assert_caught(Bug::LeavingKeptBesideDuplicate, check_brute_force);
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_nan_inserted_is_caught() {
    assert_caught(Bug::NanInserted, check_golden);
    assert_caught(Bug::NanInserted, check_brute_force);
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_pct_counting_nan_ticks_is_caught() {
    assert_caught(Bug::PctCountsNanTicks, check_golden);
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_linear_interpolation_written_otherwise_is_caught() {
    assert_caught(Bug::LinearWrittenOtherwise, check_golden);
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_no_recompute_is_caught() {
    assert_caught(Bug::NoRecompute, check_golden);
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_pivot_not_moved_is_caught() {
    assert_caught(Bug::PivotNotMoved, check_golden);
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_pair_with_only_x_nan_complete_is_caught() {
    assert_caught(Bug::OnlyXNanComplete, check_golden);
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_x_not_shifted_is_caught() {
    assert_caught(Bug::XNotShifted, check_golden);
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_ddof_0_in_cov_is_caught() {
    assert_caught(Bug::CovDdof0, check_golden);
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_corr_not_clamped_is_caught() {
    assert_caught(Bug::CorrNotClamped, check_golden);
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_r2_not_clamped_is_caught() {
    assert_caught(Bug::R2NotClamped, check_golden);
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_no_run_counter_is_caught() {
    assert_caught(Bug::NoRunCounter, check_golden);
}

#[test]
fn planted_sorted_window_saved_is_caught() {
    assert_caught(Bug::SortedWindowSaved, check_sorted_rebuilt_on_load);
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_regression_counter_not_saved_is_caught() {
    // the batch and an unbroken live run don't restore anything: only a restart sees it
    assert_caught(Bug::RegressionCounterNotSaved, check_golden_and_restarts);
}
