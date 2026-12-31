//! Loading never panics (design 0006, §4.2 and §6): truncated, corrupted and
//! random files give a `LoadError`, and any file that does load runs without
//! panicking. Deterministic and dependency-free, so it runs on every
//! `cargo test`; the `cargo fuzz` targets in `engine/fuzz/` search further.
// Not in the published crate, so not bound by its `rust-version` (Cargo.toml).
#![allow(clippy::incompatible_msrv)]

mod common;

use std::panic::{catch_unwind, AssertUnwindSafe};

use common::{golden_files, long_windows, random_program, random_rows, Rng, KINDS};
use weir_signals::{LoadError, Program};

/// Load `bytes`; if that succeeds, run the program a little through both
/// schedules. Panics (fails the test) only if the engine panics.
fn exercise(bytes: &[u8], what: &str, rng: &mut Rng) -> Result<(), LoadError> {
    let seed = rng.next();
    let res = catch_unwind(AssertUnwindSafe(|| {
        let program = Program::from_bytes(bytes)?;
        let mut rng = Rng(seed | 1);
        let (n, k) = (program.inputs().len(), program.outputs().len());
        if n > 64 {
            return Ok(()); // a corrupted input count: nothing more to learn from running it
        }
        let t = 12;
        let cols: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let mut c: Vec<f64> = (0..t).map(|_| rng.value()).collect();
                if program.inputs()[i].is_time() {
                    c = (0..t).map(|r| r as f64 * 1e6).collect();
                }
                c
            })
            .collect();
        let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        let mut out = vec![0.0; t * k.max(1)];
        let _ = program.backtest(&refs, &mut out[..t * k]);
        let mut stream = program.stream();
        let mut row_out = vec![0.0; k];
        for r in 0..t {
            let row: Vec<f64> = cols.iter().map(|c| c[r]).collect();
            let _ = stream.update_into(&row, &mut row_out);
            let _ = stream.update(&row[..n.saturating_sub(r % 2)]); // also wrong input counts
        }
        // as a panel: lanes listing and delisting at random, wrong shapes now and then
        let lanes = 1 + rng.below(5);
        let pcols: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..lanes * t).map(|c| if program.inputs()[i].is_time() { (c % t) as f64 } else { rng.value() })
                .collect())
            .collect();
        let presence: Vec<bool> = (0..lanes * t).map(|_| rng.below(3) > 0).collect();
        let refs: Vec<&[f64]> = pcols.iter().map(Vec::as_slice).collect();
        let mut pout = vec![0.0; lanes * t * k];
        let _ = program.backtest_panel(&refs, &presence, lanes, t, &mut pout);
        let _ = program.backtest_panel(&refs, &presence[1..], lanes, t, &mut pout);
        let mut panel = program.panel_stream();
        for r in 0..t {
            let live = 1 + r * lanes / t;
            let values: Vec<f64> = (0..live).flat_map(|l| pcols.iter().map(move |c| c[l * t + r])).collect();
            let mask: Vec<bool> = (0..live).map(|l| presence[l * t + r]).collect();
            let _ = panel.update(&values, &mask, &mut vec![0.0; live * k]);
            let _ = panel.update(&values[..values.len().saturating_sub(r % 2)], &mask, &mut vec![0.0; live * k]);
        }
        Ok(())
    }));
    match res {
        Ok(r) => r,
        Err(_) => panic!("the engine panicked on {what}: {:?}", String::from_utf8_lossy(bytes)),
    }
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn truncated_files_are_load_errors() {
    let mut rng = Rng(1);
    for (name, bytes) in golden_files() {
        let full_ok = exercise(&bytes, &name, &mut rng).is_ok();
        for cut in 0..bytes.len() {
            let r = exercise(&bytes[..cut], &format!("{name} cut at {cut}"), &mut rng);
            // only a cut inside the final newline (or the trailing blank) can still load
            if r.is_ok() {
                assert!(full_ok && bytes[cut..].iter().all(|b| b.is_ascii_whitespace() || b.is_ascii_digit()),
                        "{name} cut at {cut} loaded");
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn every_single_byte_corruption_is_survived() {
    let mut rng = Rng(2);
    let mut refused = 0usize;
    let mut total = 0usize;
    for (name, bytes) in golden_files() {
        for i in 0..bytes.len() {
            for b in [0x00, b' ', b'\n', b'9', b'-', b'x', b'{', 0xff, bytes[i] ^ 0x01, bytes[i].wrapping_add(1)] {
                if b == bytes[i] {
                    continue;
                }
                let mut m = bytes.clone();
                m[i] = b;
                total += 1;
                refused += exercise(&m, &format!("{name} byte {i} = {b:#04x}"), &mut rng).is_err() as usize;
            }
        }
        // deletions and duplications of each line
        let text = String::from_utf8(bytes.clone()).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        for i in 0..lines.len() {
            let mut del = lines.clone();
            del.remove(i);
            exercise(del.join("\n").as_bytes(), &format!("{name} without line {i}"), &mut rng).ok();
            let mut dup = lines.clone();
            dup.insert(i, lines[i]);
            exercise(dup.join("\n").as_bytes(), &format!("{name} with line {i} twice"), &mut rng).ok();
        }
    }
    // most corruptions are caught as errors (the rest change a number or a name)
    assert!(refused * 2 > total, "{refused} of {total} refused");
}

#[test]
#[cfg_attr(miri, ignore = "random programs: over 2 minutes under Miri")]
fn random_bytes_and_token_soup_are_survived() {
    let mut rng = Rng(3);
    for _ in 0..3000 {
        let len = rng.below(200);
        let bytes: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
        exercise(&bytes, "random bytes", &mut rng).ok();
    }
    // plausible-looking files: a header, then lines of IR words and numbers
    const WORDS: [&str; 42] = [
        "weir-ir", "inputs", "nodes", "input", "output", "outputs", "const", "add", "div", "lag", "rmean", "rstd",
        "rmin", "ema", "scan", "{", "}", "yield", "slot", "where", "trsum", "tema", "broker", "iadd", "imul",
        "irsum", "t2p", "p2t", "lanes", "cs_rank", "cs_bucket", "cs_reg", "signal", "writer", "derived", "time", "tick=1/100", "Price",
        "nan", "-1", "1e308", "18446744073709551616",
    ];
    for _ in 0..20_000 {
        let mut text = format!("weir-ir {}\n", 1 + rng.below(8));
        for _ in 0..rng.below(14) {
            for _ in 0..1 + rng.below(7) {
                if rng.below(2) == 0 {
                    text.push_str(WORDS[rng.below(WORDS.len())]);
                } else {
                    text.push_str(&rng.below(5).to_string());
                }
                text.push(' ');
            }
            text.push('\n');
        }
        exercise(text.as_bytes(), "token soup", &mut rng).ok();
    }
}

#[test]
fn non_utf8_bytes_name_their_line() {
    match Program::from_bytes(b"weir-ir 7\nsignal \xff\n") {
        Err(LoadError::Parse { line: 2, message }) => assert!(message.contains("UTF-8"), "{message}"),
        other => panic!("{other:?}"),
    }
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn generated_programs_load_and_run() {
    // the generator the allocation test and the benchmark share must produce
    // valid programs of every kind, and running them must not panic
    let mut rng = Rng::new(4);
    let (mut capacity, mut margin, mut entry_orders, mut percent, mut management, mut series) = (0, 0, 0, 0, 0, 0);
    let (mut sizing, mut trade, mut scaling) = (0, 0, 0);
    let (mut regressions, mut stressed) = (0, 0);
    for i in 0..48 * KINDS.len() {
        let kind = KINDS[i % KINDS.len()];
        let text = random_program(&mut rng, kind);
        // design 0021: the shared generator draws capacity brokers (IR 15), which the no-allocation, snapshot
        // and robustness tests then run
        capacity += usize::from(text.starts_with("weir-ir 15\n") && text.contains("\nbroker 14 "));
        // design 0022: and margin and financing brokers (IR 16), with capacity now and then
        margin += usize::from(text.starts_with("weir-ir 16\n"));
        // design 0036: and entry-orders brokers (IR 19), with the other blocks now and then
        entry_orders += usize::from(text.starts_with("weir-ir 19\n"));
        // design 0039: and percent-costs brokers (IR 21), with the other blocks now and then
        percent += usize::from(text.starts_with("weir-ir 21\n"));
        // design 0036, phase 2: and trade-management brokers (IR 22), with the other blocks now and then
        management += usize::from(text.starts_with("weir-ir 22\n"));
        // design 0039, phase 2: and cost-series brokers (IR 23), timetables among them
        series += usize::from(text.starts_with("weir-ir 23\n"));
        // design 0036, phase 3: and sizing brokers (IR 29), with the other blocks now and then
        sizing += usize::from(text.starts_with("weir-ir 29\n"));
        // design 0036, phase 4: and brokers whose rules read their trade (IR 30), with the other blocks now and then
        trade += usize::from(text.starts_with("weir-ir 30\n"));
        // design 0036, phase 5: and brokers that add to a position or close it in parts (IR 31), a trade among them
        scaling += usize::from(text.starts_with("weir-ir 31\n"));
        // design 0024: and regressions across the lanes (IR 32)
        regressions += usize::from(text.contains("\ncs_reg "));
        // design 0026: and brokers with a delay or the worst fill (IR 33), with the other blocks now and then
        stressed += usize::from(text.starts_with("weir-ir 33\n"));
        let program = Program::from_ir(&text).unwrap_or_else(|e| panic!("{kind:?} program {i}: {e}\n{text}"));
        let rows = random_rows(&mut rng, &program, 50, 0.0);
        let n = program.inputs().len();
        let mut out = vec![0.0; program.outputs().len()];
        let mut stream = program.stream();
        for row in rows.chunks(n) {
            stream.update_into(row, &mut out).unwrap();
        }
        exercise(text.as_bytes(), "a generated program", &mut rng).unwrap();
    }
    assert!(capacity >= 60, "only {capacity} capacity programs");
    assert!(margin >= 60, "only {margin} margin and financing programs");
    assert!(entry_orders >= 60, "only {entry_orders} entry-orders programs");
    assert!(percent >= 60, "only {percent} percent-costs programs");
    assert!(management >= 60, "only {management} trade-management programs");
    assert!(series >= 60, "only {series} cost-series programs");
    assert!(sizing >= 60, "only {sizing} sizing programs");
    assert!(trade >= 60, "only {trade} trade-state programs");
    assert!(scaling >= 60, "only {scaling} scaling programs");
    assert!(regressions >= 10, "only {regressions} programs with a cross-sectional regression");
    assert!(stressed >= 60, "only {stressed} stressed programs");
}

/// Counts that would size an allocation are bounded before anything is allocated: an `inputs` count far
/// beyond any signal (IR 1-6 name no inputs, so nothing else bounds it), and arg, param and output counts
/// longer than their line. Each is a `Parse` error on its line, never an abort.
#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn huge_counts_are_parse_errors() {
    for (text, line) in [
        ("weir-ir 5\ninputs 3000000000\nnodes 1\nconst 0 1 1.0\noutput 0\n", 2),
        ("weir-ir 6\ninputs 65537\nnodes 1\nconst 0 1 1.0\noutput 0\n", 2),
        ("weir-ir 5\ninputs 1\nnodes 1\ninput 7199254740981 0 1 0.0\noutput 0\n", 4),
        ("weir-ir 5\ninputs 1\nnodes 1\ninput 0 7199254740981 0.0\noutput 0\n", 4),
        ("weir-ir 5\ninputs 1\nnodes 1\ninput 0 1 0.0\noutputs 7199254740981 0\n", 5),
    ] {
        match Program::from_ir(text) {
            Err(LoadError::Parse { line: l, .. }) => assert_eq!(l, line, "{text:?}"),
            other => panic!("{text:?}: {other:?}"),
        }
    }
    // the bound itself still loads
    let ok = "weir-ir 5\ninputs 65536\nnodes 1\nconst 0 1 1.0\noutput 0\n";
    assert_eq!(Program::from_ir(ok).unwrap().inputs().len(), 65536);
}

/// A window is a count a file chooses, up to 999,999,999 ticks, and every
/// count-window kernel used to reserve it whole at load: 8 to 16 GB each, an
/// abort on a smaller machine or under the fuzzers' 2 GB limit (LUC-107). Now
/// such a file loads and runs through every schedule, its windows growing only
/// as they fill (`no_alloc.rs` counts the bytes). One past the cap is refused.
#[test]
fn the_largest_windows_load_and_run() {
    let mut rng = Rng(5);
    exercise(long_windows(999_999_999).as_bytes(), "999,999,999-tick windows", &mut rng).unwrap();
    assert!(matches!(Program::from_ir(&long_windows(1_000_000_000)), Err(LoadError::Parse { .. })));
}
