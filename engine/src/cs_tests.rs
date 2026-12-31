//! Design 0024's cross-sectional research ops (IR 28): the golden panel
//! through both schedules, random programs, the parser's checks of the ops'
//! params, hand cases, and the planted bugs, each of which these must catch.

use crate::cs::{plant, Bug};
use crate::panel_tests::{assert_caught, batch, golden_mismatch, live, read_golden, same, Panel};
use crate::Program;

const GOLDEN: &str = "v28_panel_cs_research";

/// Where a schedule differs from the golden panel, if anywhere.
fn golden() -> Option<String> {
    let (p, d, cells) = read_golden(GOLDEN);
    golden_mismatch(GOLDEN, &d, &cells, &batch(&p, &d)).or_else(|| golden_mismatch(GOLDEN, &d, &cells, &live(&p, &d)))
}

/// A panel program over `inputs` columns whose one output is `node`, its first empty slot `inputs`.
fn program(inputs: usize, node: &str) -> Result<Program, String> {
    let mut text = String::from("weir-ir 28\nwriter weir-tests 0\nsignal one\n");
    for i in 0..inputs {
        text += &format!("input {i} x{i} Ratio\n");
    }
    text += &format!("output 0 y Ratio\ninputs {inputs}\nlanes 1\nnodes {}\n", inputs + 2);
    for i in 0..inputs {
        text += &format!("input 0 1 {i}.0\n");
    }
    text += &format!("const 0 1 nan\n{node}\noutput {}\n", inputs + 1);
    Program::from_ir(&text).map_err(|e| e.to_string())
}

/// `node` on one cross-section: `cols[c][l]` is input `c` of lane `l`, every lane present.
fn row(node: &str, cols: &[&[f64]]) -> Vec<f64> {
    let p = program(cols.len(), node).unwrap();
    let lanes = cols[0].len();
    let d = Panel { lanes, rows: 1, cols: cols.iter().map(|c| c.to_vec()).collect(), presence: vec![true; lanes] };
    let (a, b) = (batch(&p, &d), live(&p, &d));
    assert!(a.iter().zip(&b).all(|(x, y)| same(*x, *y)), "{node}: {a:?} != {b:?}");
    a
}

fn differs(got: &[f64], want: &[f64]) -> Option<String> {
    (got.len() != want.len() || !got.iter().zip(want).all(|(a, b)| same(*a, *b))).then(|| format!("{got:?} != {want:?}"))
}

/// `r / n > 0.8` is `bucket == 5` and `r / n <= 0.2` is `bucket == 1`, ties included (case study 2's rule).
fn case_study_rule() -> Option<String> {
    for n in 1..40_usize {
        let x: Vec<f64> = (0..n).map(|j| ((j * 7 + 3) % (n / 2 + 1)) as f64).collect();
        let (b, r) = (row("cs_bucket 3 0 1 1 1 5.0", &[&x]), row("cs_rank 3 0 1 1 1 1.0", &[&x]));
        for (j, (b, r)) in b.iter().zip(&r).enumerate() {
            if (*b == 5.0) != (*r > 0.8) || (*b == 1.0) != (*r <= 0.2) {
                return Some(format!("n = {n}, lane {j}: bucket {b}, rank {r}"));
            }
        }
    }
    None
}

#[test]
fn the_golden_panel_matches_the_python_engine() {
    plant(None);
    assert_eq!(golden(), None);
    assert_eq!(case_study_rule(), None);
}

#[test]
fn buckets_ties_and_small_groups() {
    let nan = f64::NAN;
    assert_eq!(row("cs_bucket 3 0 1 1 1 2.0", &[&[1.0, 2.0, 3.0, 3.0, 3.0, 4.0]]), [1.0, 1.0, 2.0, 2.0, 2.0, 2.0]);
    assert_eq!(row("cs_bucket 3 0 1 1 1 2.0", &[&[0.0, -0.0, 1.0, 2.0]]), [1.0, 1.0, 2.0, 2.0]);
    assert_eq!(row("cs_bucket 3 0 1 1 1 1000.0", &[&[5.0]]), [1000.0]);
    assert_eq!(differs(&row("cs_std 3 0 1 1 1 1.0", &[&[4.0]]), &[nan]), None);
    assert_eq!(row("cs_std 3 0 1 1 1 1.0", &[&[0.1, 0.1, 0.1]]), [0.0; 3]);
    // infinities have no spread to measure (inf - inf), as in pandas
    assert_eq!(differs(&row("cs_std 3 0 1 1 1 1.0", &[&[f64::NEG_INFINITY; 3]]), &[nan; 3]), None);
}

#[test]
fn a_tail_just_below_a_whole_number_is_that_number() {
    let x: Vec<f64> = (0..100).map(f64::from).collect();
    let w = row("cs_winsorize 3 0 1 1 2 0.29 0.07", &[&x]); // 0.29 * 100 = 28.999999999999996
    assert_eq!((w[0], w[28], w[29], w[92], w[99]), (29.0, 29.0, 29.0, 92.0, 92.0));
    let w = row("cs_winsorize 3 0 1 1 2 0.01 0.01", &[&x[..99]]); // less than one member: nothing clipped
    assert_eq!(w, x[..99]);
}

/// The 5 members' status, and the slope of the first exposure.
fn fit(cols: &[&[f64]], absorb: bool) -> (f64, f64) {
    let (k, p) = (cols.len(), cols.len() - 1 - usize::from(absorb));
    let xs: Vec<String> = (1..=p).map(|i| i.to_string()).collect();
    let g = if absorb { k - 1 } else { k };
    let node = |kind| format!("cs_reg {} 0 {k} {k} {g} {} 4 {kind} 0.0 {p}.0 {}.0", 4 + p, xs.join(" "), p + 1);
    (row(&node("5.0"), cols)[0], row(&node("0.0"), cols)[0])
}

fn collinear() -> Option<String> {
    let (y, x) = ([0.3, -1.2, 0.4, 0.8, -0.5], [1.0, 2.5, 0.5, 4.0, 3.0]);
    let near: Vec<f64> = x.iter().zip(&y).map(|(x, z)| 3.0 * x + 1e-9 * z).collect();
    let (status, slope) = fit(&[&y, &x, &near], false);
    (status != 0.0 || !slope.is_nan()).then(|| format!("status {status}, slope {slope}"))
}

/// A constant computed in two ways, a rounding apart: no spread, so no slope (its size would be about 1e16).
fn nearly_constant() -> Option<String> {
    let y = [0.3, -1.2, 0.4, 0.8, -0.5];
    let up = f64::from_bits(0.1f64.to_bits() + 1);
    let (status, slope) = fit(&[&y, &[0.1, up, 0.1, 0.1, up]], false);
    (status != 0.0 || !slope.is_nan()).then(|| format!("status {status}, slope {slope}"))
}

#[test]
fn regressions_say_when_they_cannot_be_solved() {
    assert_eq!(collinear(), None);
    assert_eq!(nearly_constant(), None);
    let (y, x) = ([0.3, -1.2, 0.4, 0.8, -0.5], [1.0, 2.5, 0.5, 4.0, 3.0]);
    assert_eq!(fit(&[&y, &x], false).0, 1.0);
    assert!(fit(&[&y[..1], &x[..1]], false).0.is_nan(), "too few members have no status");
    // 1 exposure and 4 groups need 5 members
    assert!(fit(&[&y[..4], &x[..4], &[0.0, 0.0, 1.0, 2.0]], true).0.is_finite());
    assert!(fit(&[&y[..4], &x[..4], &[0.0, 1.0, 2.0, 3.0]], true).0.is_nan());
    // constant in every absorbed group, at a value whose compensated mean isn't exact: collinear, never noise
    let (status, slope) = fit(&[&[0.3, -1.2, 0.4, 0.8, -0.5, 0.9], &[0.1, 0.1, 0.1, 0.7, 0.7, 0.7],
                                &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]], true);
    assert!(status == 0.0 && slope.is_nan());
    // infinite values give NaN for the group
    assert!(fit(&[&[0.3, f64::INFINITY, 0.4], &x[..3]], false).1.is_nan());
    assert!(fit(&[&y[..3], &[1.0, f64::NEG_INFINITY, 2.0]], false).1.is_nan());
}

#[test]
fn the_parser_checks_the_params() {
    let bad = |inputs, node: &str, want: &str| {
        let e = program(inputs, node).expect_err(node);
        assert!(e.contains(want) && e.contains("line "), "{node}: {e}");
    };
    bad(1, "cs_quantile 3 0 1 1 2 1.5 0.0", "`q` from 0 to 1");
    bad(1, "cs_quantile 3 0 1 1 2 nan 0.0", "`q` from 0 to 1");
    bad(1, "cs_quantile 3 0 1 1 2 0.5 6.0", "interpolation from 0 to 5");
    bad(1, "cs_quantile 3 0 1 1 1 0.5", "two parameters");
    bad(1, "cs_std 3 0 1 1 1 0.0", "which is 1");
    bad(1, "cs_winsorize 3 0 1 1 2 0.5 0.0", "below 0.5");
    bad(1, "cs_winsorize 3 0 1 1 2 -0.1 0.0", "below 0.5");
    bad(1, "cs_winsorize 3 0 1 1 1 0.1", "two parameters");
    bad(1, "cs_bucket 3 0 1 1 1 1.0", "at least 2");
    bad(1, "cs_bucket 3 0 1 1 1 1001.0", "at most 1000");
    bad(1, "cs_bucket 2 0 1 1 5.0", "takes 3 args");
    bad(2, "cs_reg 5 0 2 2 2 1 4 6.0 0.0 1.0 2.0", "unknown kind 6");
    bad(2, "cs_reg 5 0 2 2 2 1 4 0.0 1.0 1.0 2.0", "exposure 1 is not one of its 1");
    bad(2, "cs_reg 5 0 2 2 2 1 4 0.0 0.0 0.0 2.0", "1 to 16 exposures");
    bad(2, "cs_reg 5 0 2 2 2 1 4 0.0 0.0 17.0 18.0", "1 to 16 exposures");
    bad(2, "cs_reg 5 0 2 2 2 1 4 0.0 0.0 1.0 1.0", "at least p + 1 = 2");
    bad(2, "cs_reg 5 0 2 2 2 1 4 0.0 0.0 1.0 nan", "at least p + 1 = 2");
    bad(2, "cs_reg 5 0 2 2 2 1 4 0.0 0.0 2.0 3.0", "takes 6 args");
    bad(2, "cs_reg 5 0 2 2 2 1 3 0.0 0.0 1.0", "4 parameters");
    bad(2, "cs_reg 5 0 2 2 2 9 4 0.0 0.0 1.0 2.0", "not defined before use");
    assert!(program(2, "cs_reg 5 0 2 2 2 1 4 5.0 0.0 1.0 2.0").is_ok());
}

#[test]
fn the_ops_need_ir_28_and_a_panel() {
    let text = "weir-ir 28\ninput 0 x Ratio\noutput 0 y Ratio\ninputs 1\nlanes 1\nnodes 3\ninput 0 1 0.0\nconst 0 1 nan\n\
                cs_std 3 0 1 1 1 1.0\noutput 2\n";
    assert!(Program::from_ir(text).is_ok());
    let old = Program::from_ir(&text.replace("weir-ir 28", "weir-ir 27")).unwrap_err().to_string();
    assert!(old.contains("`cs_std` needs IR 28 or later (this file is IR 27)"), "{old}");
    let one = Program::from_ir(&text.replace("lanes 1\n", "")).unwrap_err().to_string();
    assert!(one.contains("`lanes 1` line"), "{one}");
}

#[test]
fn one_instrument_is_a_cross_section_of_one() {
    let (p, _, _) = read_golden(GOLDEN);
    let row = [1.5, 1.0, 20.0, 0.5, 2.0, 1.0];
    let cols: Vec<&[f64]> = row.iter().map(std::slice::from_ref).collect();
    let k = p.outputs().len();
    let (mut a, mut b) = (vec![0.0; k], vec![0.0; k]);
    p.backtest(&cols, &mut a).unwrap();
    p.stream().update_into(&row, &mut b).unwrap();
    assert_eq!(differs(&a, &b), None);
    assert_eq!(a[0], 1.5); // a quantile of one value
    let d = Panel { lanes: 1, rows: 1, cols: row.iter().map(|&v| vec![v]).collect(), presence: vec![true] };
    assert_eq!(differs(&a, &batch(&p, &d)), None);
}

#[test]
fn planted_bucket_bugs_are_caught() {
    assert_caught(Bug::BucketByFloor, case_study_rule);
    assert_caught(Bug::BucketByFloor, golden);
    assert_caught(Bug::BucketTiesByLane, golden);
}

#[test]
fn planted_winsorize_and_std_bugs_are_caught() {
    assert_caught(Bug::WinsorizeCountsPresent, golden);
    assert_caught(Bug::WinsorizeInterpolates, golden);
    assert_caught(Bug::StdNanAtZeroSpread, golden);
    assert_caught(Bug::LinearWrittenOtherwise, golden); // the rolling quantile's planted bug: the code is shared
}

#[test]
fn planted_regression_bugs_are_caught() {
    assert_caught(Bug::RegUncentred, golden);
    assert_caught(Bug::RegNoPivotTest, collinear);
    assert_caught(Bug::RegNoPivotTest, golden);
    assert_caught(Bug::RegNoLevelTest, nearly_constant);
    assert_caught(Bug::RegPooledMean, golden);
    assert_caught(Bug::RegIgnoresAmong, golden);
    assert_caught(Bug::RegValueOrder, golden);
}
