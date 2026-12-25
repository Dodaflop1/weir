//! A backtest in chunks (design 0032, §4): however the rows are cut, a
//! `BatchRun` and a `PanelBatchRun` give the bits, and the overflow reports,
//! of one whole backtest; and the planted bugs these checks must catch.

use crate::batch::BLOCK;
use crate::cs::{plant, Bug};
use crate::panel_tests::{cs_programs, golden_dir, long_cells, plain_programs, random_panel_of, read_golden, same,
                         strategy_panel, strategy_program, Panel, Rng, DATED_GOLDENS, GOLDENS};
use crate::portfolio_tests::cases;
use crate::tests::{columns, RICH, TICKED};
use crate::{panel, Program, TickError};

/// Cuts of `t` rows into chunks, by `kind`: every row alone, pairs, around the block size, or random lengths (empty
/// chunks among them).
fn cuts(t: usize, kind: usize, rng: &mut Rng) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut a = 0;
    while a < t {
        let len = match kind {
            0 => 1,
            1 => 2,
            2 => BLOCK - 1,
            3 => BLOCK,
            4 => BLOCK + 1,
            _ => {
                let most = [4, 60, 3000][rng.below(3) as usize];
                rng.below(most) as usize
            }
        };
        let b = (a + len).min(t);
        out.push((a, b));
        a = b;
    }
    out
}

/// Where a run in the chunks `at` differs from the whole backtest, if anywhere.
fn single_mismatch(p: &Program, cols: &[Vec<f64>], at: &[(usize, usize)]) -> Option<String> {
    let (t, k) = (cols[0].len(), p.outputs().len());
    let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
    let mut whole = vec![0.0; k * t];
    let over = p.backtest(&refs, &mut whole).unwrap();
    let mut run = p.batch_run();
    let (mut count, mut first) = (0, None);
    for &(a, b) in at {
        let refs: Vec<&[f64]> = cols.iter().map(|c| &c[a..b]).collect();
        let mut out = vec![0.0; k * (b - a)];
        let o = run.run(&refs, &mut out).unwrap();
        count += o.count;
        first = first.or(o.first_row.map(|r| a + r));
        for j in 0..k {
            for r in a..b {
                let (x, y) = (out[j * (b - a) + r - a], whole[j * t + r]);
                if !same(x, y) {
                    return Some(format!("output {j}, row {r}: {x} (chunks {at:?}) != {y}"));
                }
            }
        }
    }
    ((count, first) != (over.count, over.first_row)).then(|| format!("overflows {count} {first:?} != {over:?}"))
}

/// The single-instrument golden programs without event inputs, with their columns.
fn single_goldens() -> Vec<(String, Program, Vec<Vec<f64>>)> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(golden_dir()).unwrap() {
        let path = e.unwrap().path();
        if path.extension().map_or(true, |x| x != "golden") || path.with_extension("events").exists() {
            continue;
        }
        let p = Program::load(path.with_extension("weir-ir")).unwrap();
        let mut cols: Vec<Vec<f64>> = vec![Vec::new(); p.inputs().len()];
        for line in std::fs::read_to_string(&path).unwrap().lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
            let (ins, _) = line.split_once("->").unwrap();
            for (c, v) in cols.iter_mut().zip(ins.split_whitespace()) {
                c.push(f64::from_bits(u64::from_str_radix(v, 16).unwrap()));
            }
        }
        out.push((path.file_stem().unwrap().to_string_lossy().into_owned(), p, cols));
    }
    assert!(out.len() >= 10, "golden files missing");
    out
}

fn singles_mismatch() -> Option<String> {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for (name, p, cols) in single_goldens() {
        for kind in [0, 1, 5, 5, 5] {
            if let Some(m) = single_mismatch(&p, &cols, &cuts(cols[0].len(), kind, &mut rng)) {
                return Some(format!("{name}: {m}"));
            }
        }
    }
    for (ir, ticked) in [(RICH, false), (TICKED, true)] {
        let p = Program::from_ir(ir).unwrap();
        let cols = columns(p.inputs().len(), 3 * BLOCK + 5, 11, ticked);
        for kind in 0..9 {
            if let Some(m) = single_mismatch(&p, &cols, &cuts(cols[0].len(), kind, &mut rng)) {
                return Some(format!("ticked {ticked}: {m}"));
            }
        }
    }
    None
}

#[test]
#[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
fn any_cut_gives_the_whole_backtest() {
    assert_eq!(singles_mismatch(), None);
}

#[test]
#[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
fn planted_fresh_kernels_per_chunk_are_caught() {
    plant(Some(Bug::BatchRunStartsAfresh));
    let (single, panel) = (singles_mismatch(), goldens_mismatch());
    plant(None);
    assert!(single.is_some() && panel.is_some());
}

/// A panel's cells in one or more calls of a `PanelBatchRun`, cut at grid rows, and its overflows; the engine's own
/// blocks hold `block` cells.
#[allow(clippy::type_complexity)]
fn panel_mismatch(p: &Program, d: &Panel, seed: u64, kind: usize, rng: &mut Rng) -> Option<String> {
    let (n, t, k) = (d.lanes, d.rows, p.outputs().len());
    let (row, lane, cols) = long_cells(d, seed);
    let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
    let cells = row.len();
    let mut whole = vec![0.0; k * cells];
    let (over, fills) = p.backtest_panel_long_absent_fills(&refs, &row, &lane, n, t, &[], None, 8, &mut whole).unwrap();
    let mut run = p.panel_batch_run(n);
    let (mut count, mut first, mut made) = (0, None, Vec::new());
    for (r0, r1) in cuts(t, kind, rng) {
        let (a, b) = (row.partition_point(|&r| r < r0), row.partition_point(|&r| r < r1));
        let refs: Vec<&[f64]> = cols.iter().map(|c| &c[a..b]).collect();
        let at: Vec<usize> = row[a..b].iter().map(|r| r - r0).collect();
        let mut out = vec![0.0; k * (b - a)];
        let (o, f) = run.run_absent_fills(&refs, &at, &lane[a..b], r1 - r0, &mut out).unwrap();
        count += o.count;
        first = first.or(o.first.map(|(r, l)| (r0 + r, l)));
        made.extend(f.into_iter().map(|mut x| {
            x.row += r0;
            x
        }));
        for j in 0..k {
            for i in a..b {
                let (x, y) = (out[j * (b - a) + i - a], whole[j * cells + i]);
                if !same(x, y) {
                    return Some(format!("output {j}, row {}, lane {}: {x} != {y}", row[i], lane[i]));
                }
            }
        }
    }
    if made != fills {
        return Some(format!("absent fills {made:?} != {fills:?}"));
    }
    if (count, first) != (over.count, over.first) {
        return Some(format!("overflows {count} {first:?} != {over:?}"));
    }
    // the schedule's own blocks, of any size
    for block in [1, 1 + rng.below(40) as usize, usize::MAX / 2] {
        let mut out = vec![0.0; k * cells];
        let o = panel::Run::new(&p.inner.ir, n).run_long(&p.inner.ir, &refs, &row, &lane, t, None, &mut out, None, block);
        if let Some(i) = out.iter().zip(&whole).position(|(x, y)| !same(*x, *y)) {
            return Some(format!("blocks of {block} cells: element {i}: {} != {}", out[i], whole[i]));
        }
        if (o.count, o.first) != (over.count, over.first) {
            return Some(format!("blocks of {block} cells: {o:?} != {over:?}"));
        }
        let dense_refs: Vec<&[f64]> = d.cols.iter().map(Vec::as_slice).collect();
        let mut dense = vec![0.0; k * n * t];
        panel::Run::new(&p.inner.ir, n).run_dense(&p.inner.ir, &dense_refs, &d.presence, t, &mut dense, block);
        for j in 0..k {
            for i in 0..cells {
                let (x, y) = (dense[(j * n + lane[i]) * t + row[i]], whole[j * cells + i]);
                if !same(x, y) {
                    return Some(format!("dense blocks of {block} cells: output {j}, cell {i}: {x} != {y}"));
                }
            }
        }
    }
    None
}

fn goldens_mismatch() -> Option<String> {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    for name in GOLDENS.iter().chain(&DATED_GOLDENS) {
        let (p, d, _) = read_golden(name);
        for (seed, kind) in [0, 1, 5, 5, 5].into_iter().enumerate() {
            if let Some(m) = panel_mismatch(&p, &d, seed as u64, kind, &mut rng) {
                return Some(format!("{name}, seed {seed}: {m}"));
            }
        }
    }
    None
}

#[test]
#[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
fn any_cut_of_a_golden_panel_gives_the_whole_backtest() {
    assert_eq!(goldens_mismatch(), None);
}

#[test]
#[cfg_attr(miri, ignore = "random programs: over 2 minutes under Miri")]
fn any_cut_of_a_random_panel_gives_the_whole_backtest() {
    let mut rng = Rng(77);
    let programs = cs_programs().into_iter().map(|p| (p, false)).chain(plain_programs());
    for (i, (p, ints)) in programs.enumerate() {
        for seed in 0..12 {
            let d = random_panel_of(&p, seed * 31 + i as u64, ints);
            let kind = [0, 1, 5, 5][seed as usize % 4];
            assert_eq!(panel_mismatch(&p, &d, seed, kind, &mut rng), None, "program {i}, seed {seed}");
        }
    }
    let p = strategy_program();
    for seed in 0..20 {
        assert_eq!(panel_mismatch(&p, &strategy_panel(seed), seed, 5, &mut rng), None, "strategy, seed {seed}");
    }
}

#[test]
#[cfg_attr(miri, ignore = "random programs: over 2 minutes under Miri")]
fn any_cut_of_a_random_portfolio_gives_the_whole_backtest() {
    let mut rng = Rng(78);
    let mut absent = 0;
    for (s, p, _, last_close, d) in cases(0..120) {
        absent += last_close as usize;
        let kind = [0, 1, 5, 5][s as usize % 4];
        assert_eq!(panel_mismatch(&p, &d, s, kind, &mut rng), None, "seed {s}");
    }
    assert!(absent > 10, "the portfolios should include some that trade absent lanes");
}

#[test]
#[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
fn planted_lanes_renumbered_per_chunk_are_caught() {
    plant(Some(Bug::ChunkRenumbersLanes));
    let m = goldens_mismatch();
    plant(None);
    assert!(m.is_some());
}

#[test]
fn lanes_can_be_added_between_chunks() {
    let p = Program::from_ir(TICKED).unwrap();
    let mut run = p.panel_batch_run(1);
    let mut out = [0.0; 3];
    run.run(&[&[8.0], &[1.0]], &[0], &[0], 1, &mut out).unwrap();
    run.add_lanes(2);
    assert_eq!(run.lanes(), 3);
    let mut late = [0.0; 3];
    run.run(&[&[8.0], &[1.0]], &[0], &[2], 1, &mut late).unwrap();
    assert!(out.iter().zip(&late).all(|(a, b)| same(*a, *b)), "a new lane starts fresh: {out:?}, {late:?}");
    let e = run.run(&[&[8.0], &[1.0]], &[0], &[3], 1, &mut late).unwrap_err();
    assert!(matches!(e, TickError::CellOutOfRange { lane: 3, lanes: 3, .. }), "{e}");
}

/// The timestamps are checked from one chunk to the next, and a refused chunk changes nothing.
#[test]
fn a_refused_chunk_changes_nothing() {
    // `rolling_sum(x, "10us")` over `(x: Price, t: Time)`
    let ir = "weir-ir 7\nsignal s\ninput 0 x Price\ninput 1 t Time time\noutput 0 value Price\ninputs 2\nnodes 3\n\
              input 0 1 0.0\ninput 0 1 1.0\ntrsum 2 0 1 1 10.0\noutput 2\n";
    let p = Program::from_ir(ir).unwrap();
    let mut run = p.batch_run();
    let mut out = [0.0; 2];
    run.run(&[&[1.0, 2.0], &[5.0, 6.0]], &mut out).unwrap();
    let e = run.run(&[&[9.0, 9.0], &[4.0, 8.0]], &mut out).unwrap_err();
    assert_eq!(e, TickError::TimeWentBack { input: 1, row: Some(0), last: 6.0, got: 4.0 });
    assert!(run.run(&[&[9.0]], &mut out[..1]).is_err());
    run.run(&[&[], &[]], &mut []).unwrap(); // an empty chunk keeps the last timestamp
    assert!(run.run(&[&[9.0], &[4.0]], &mut out[..1]).is_err());
    run.run(&[&[4.0], &[7.0]], &mut out[..1]).unwrap();
    assert_eq!(out[0], 7.0);

    let mut run = p.panel_batch_run(2);
    run.run(&[&[1.0, 2.0], &[5.0, 6.0]], &[0, 1], &[0, 1], 2, &mut out).unwrap();
    // lane 0 may be behind lane 1, but not behind itself
    let e = run.run(&[&[9.0], &[4.0]], &[0], &[0], 1, &mut out[..1]).unwrap_err();
    assert_eq!(e, TickError::LaneTimeWentBack { input: 1, lane: 0, row: Some(0), last: 5.0, got: 4.0 });
    run.run(&[&[4.0], &[5.0]], &[0], &[0], 1, &mut out[..1]).unwrap();
    assert_eq!(out[0], 5.0);
}

#[test]
fn a_program_with_event_inputs_is_refused() {
    let p = Program::load(golden_dir().join("v17_events.weir-ir")).unwrap();
    let n = p.inputs().len();
    let e = p.batch_run().run(&vec![&[][..]; n], &mut []).unwrap_err();
    assert_eq!(e, TickError::EventTables { expected: p.event_inputs().len(), got: 0 });
    let e = p.panel_batch_run(1).run(&vec![&[][..]; n], &[], &[], 0, &mut []).unwrap_err();
    assert_eq!(e, TickError::EventTables { expected: p.event_inputs().len(), got: 0 });
}
