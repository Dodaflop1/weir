//! Snapshots (design 0006, D7 and §6): a restored stream continues bit for
//! bit, and bad bytes are refused without a panic.
//!
//! - **Split point.** For random programs of every kind (scans with stateful
//!   bodies, time windows, fixed point, the broker with one exit slot or two
//!   (design 0016), strategies, `cs_*` ops, panel strategies, portfolios) and
//!   every golden program, and random split points
//!   `k`: stream A runs all `n` ticks; stream B runs `k`, snapshots, is
//!   restored into C, and C runs the rest. A's and C's outputs are
//!   bit-identical, and so are their final snapshots. Panels too, with lanes
//!   listing (some absent at their listing) before and after the split.
//! - **Refusals.** A snapshot of another program, including one that differs
//!   only in a parameter, or only in which inputs are timestamps; the other
//!   kind of stream; every single-byte corruption (the checksum); truncation
//!   at every length; another format version.
//! - **Impossible state.** Every single-byte corruption again, with the
//!   checksum recomputed so the bytes reach the kernels' `load`: each gives
//!   an error or a stream that runs without panicking, and whose snapshot is
//!   the bytes it was restored from.
//! - **From Python.** `tests/golden/snapshots/`: a snapshot Weir's Python
//!   reference engine wrote (phase 5), restored here and run on with the
//!   output bits Python recorded; a stream fed the same ticks writes the
//!   same bytes. `tests/test_snapshots.py` does the reverse with `weir-run`.

// Not in the published crate, so not bound by its `rust-version` (Cargo.toml).
#![allow(clippy::incompatible_msrv)]

mod common;

use std::panic::{catch_unwind, AssertUnwindSafe};

use common::{golden_files, random_program, random_rows, Kind, Rng, Steps, KINDS};
use weir_signals::{PanelStream, Program, SnapshotError, Stream};

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// FNV-1a 64, as the format's checksum.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The same bytes with the length field and the checksum made valid again,
/// as a forger (or the fuzzer) would.
fn reseal(bytes: &[u8]) -> Vec<u8> {
    let mut v = bytes.to_vec();
    let len = v.len();
    v[14..22].copy_from_slice(&(len as u64).to_le_bytes());
    let sum = fnv1a(&v[..len - 8]);
    v[len - 8..].copy_from_slice(&sum.to_le_bytes());
    v
}

/// Golden programs that load, and random programs of every kind.
fn programs(count: usize, seed: u64) -> Vec<(String, Program)> {
    let mut v: Vec<(String, Program)> = golden_files()
        .into_iter()
        .filter_map(|(name, bytes)| Program::from_bytes(&bytes).ok().map(|p| (name, p)))
        .collect();
    let mut rng = Rng::new(seed);
    for i in 0..count {
        let kind = KINDS[i % KINDS.len()];
        let text = random_program(&mut rng, kind);
        let p = Program::from_ir(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        v.push((format!("random {kind:?} #{i}:\n{text}"), p));
    }
    v
}

/// Run `rows` through `stream`, returning every output of every tick.
fn run(stream: &mut Stream, rows: &[f64]) -> Vec<u64> {
    let (n, k) = (stream.program().inputs().len(), stream.program().outputs().len());
    let mut out = vec![0.0; k];
    let mut all = Vec::new();
    for row in rows.chunks(n.max(1)).take(if n == 0 { 0 } else { usize::MAX }) {
        stream.update_into(row, &mut out).unwrap();
        all.extend(bits(&out));
    }
    all
}

/// A, B and C as the module docs say; `None` if they agree.
fn split_mismatch(program: &Program, rows: &[f64], k: usize) -> Option<String> {
    let n = program.inputs().len().max(1);
    let mut a = program.stream();
    let all = run(&mut a, rows);
    let mut b = program.stream();
    let before = run(&mut b, &rows[..k * n]);
    let snap = b.snapshot();
    let mut c = match Stream::restore(program, &snap) {
        Ok(c) => c,
        Err(e) => return Some(format!("restore at tick {k}: {e}")),
    };
    if c.snapshot() != snap {
        return Some(format!("the restored stream's snapshot differs from the one it was restored from (tick {k})"));
    }
    let after = run(&mut c, &rows[k * n..]);
    let joined: Vec<u64> = before.into_iter().chain(after).collect();
    if joined != all {
        let w = program.outputs().len().max(1);
        let at = joined.iter().zip(&all).position(|(x, y)| x != y).unwrap_or(0);
        return Some(format!("split at tick {k}: tick {} output {} is {:016x}, uninterrupted {:016x}",
                            at / w, at % w, joined[at], all[at]));
    }
    if c.ticks() != a.ticks() || c.overflowed() != a.overflowed() {
        return Some(format!("split at tick {k}: counts differ"));
    }
    if c.snapshot() != a.snapshot() {
        return Some(format!("split at tick {k}: the final snapshots differ"));
    }
    None
}

fn streams_mismatch(count: usize, seed: u64) -> Option<String> {
    let mut rng = Rng::new(seed);
    for (name, program) in programs(count, seed) {
        let ticks = 40 + rng.below(160);
        let rows = random_rows(&mut rng, &program, ticks, 1.7e15);
        for k in [0, ticks, rng.below(ticks + 1), rng.below(ticks + 1), rng.below(ticks + 1)] {
            if let Some(m) = split_mismatch(&program, &rows, k) {
                return Some(format!("{m}\n{name}"));
            }
        }
    }
    None
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn the_programs_include_two_exit_brokers() {
    // IR 10 is IR 9 plus brokers with two exit slots: the generator writes it only for them (one kind in 28 is a
    // plain strategy since design 0036's phase 4 added the trade-state kinds: 440 programs)
    let n = programs(440, 42).iter().filter(|(_, p)| p.ir_version() == 10).count();
    assert!(n >= 15, "only {n} programs with a broker with two exit slots");
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn a_restored_stream_continues_bit_for_bit() {
    if let Some(m) = streams_mismatch(280, 42) {
        panic!("{m}");
    }
}

/// One cross-section: input values (lane-major) and presence, one entry per lane so far.
type Section = (Vec<f64>, Vec<bool>);

/// Cross-sections over `rows` timestamps with up to `max_lanes` lanes, which
/// list one after another at random rows (lane 0 at the first), sometimes
/// absent at their listing; then present three times in four.
fn panel_data(rng: &mut Rng, program: &Program, rows: usize, max_lanes: usize) -> Vec<Section> {
    let specs = program.inputs();
    let mut listed: Vec<usize> = (0..max_lanes).map(|l| if l == 0 { 0 } else { rng.below(rows) }).collect();
    listed.sort_unstable();
    let steps = Steps::of(program);
    let mut t = steps.first(1.7e15);
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        t += steps.step(rng);
        let lanes = listed.iter().filter(|&&at| at <= r).count();
        let mut values = Vec::with_capacity(lanes * specs.len());
        let mut presence = Vec::with_capacity(lanes);
        for &at in &listed[..lanes] {
            presence.push(if at == r { rng.below(3) > 0 } else { rng.below(4) > 0 });
            for s in specs {
                values.push(if s.is_time() {
                    t
                } else if s.unit() == "Price" && rng.below(2) == 0 {
                    rng.price()
                } else {
                    rng.value()
                });
            }
        }
        out.push((values, presence));
    }
    out
}

fn run_panel(panel: &mut PanelStream, sections: &[Section]) -> Vec<u64> {
    let k = panel.program().outputs().len();
    let mut all = Vec::new();
    for (values, presence) in sections {
        let mut out = vec![0.0; presence.len() * k];
        panel.update(values, presence, &mut out).unwrap();
        all.extend(bits(&out));
    }
    all
}

fn panels_mismatch(count: usize, seed: u64) -> Option<String> {
    let mut rng = Rng::new(seed);
    let (mut listed_after, mut splits) = (0, 0);
    for (name, program) in programs(count, seed) {
        let rows = 20 + rng.below(80);
        let lanes = 1 + rng.below(5);
        let data = panel_data(&mut rng, &program, rows, lanes);
        let mut a = program.panel_stream();
        let all = run_panel(&mut a, &data);
        for k in [0, rows, rng.below(rows + 1), rng.below(rows + 1)] {
            let mut b = program.panel_stream();
            let before = run_panel(&mut b, &data[..k]);
            let snap = b.snapshot();
            let mut c = match PanelStream::restore(&program, &snap) {
                Ok(c) => c,
                Err(e) => return Some(format!("restore at row {k}: {e}\n{name}")),
            };
            if c.lanes() != b.lanes() || c.snapshot() != snap {
                return Some(format!("restoring at row {k} changed the panel\n{name}"));
            }
            let after = run_panel(&mut c, &data[k..]);
            let joined: Vec<u64> = before.into_iter().chain(after).collect();
            if joined != all {
                return Some(format!("panel split at row {k}: the outputs differ\n{name}"));
            }
            if c.snapshot() != a.snapshot() || c.ticks() != a.ticks() || c.overflowed() != a.overflowed() {
                return Some(format!("panel split at row {k}: the final states differ\n{name}"));
            }
            splits += 1;
            listed_after += usize::from(a.lanes() > b.lanes());
        }
    }
    // lanes listing after the split are the case a lane count gets wrong
    assert!(listed_after * 4 > splits, "only {listed_after} of {splits} splits had lanes listing after them");
    None
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn a_restored_panel_continues_bit_for_bit() {
    if let Some(m) = panels_mismatch(200, 7) {
        panic!("{m}");
    }
}

/// A stream of `program` after `ticks` random ticks.
fn warmed(program: &Program, ticks: usize, seed: u64) -> Stream {
    let mut rng = Rng::new(seed);
    let rows = random_rows(&mut rng, program, ticks, 1.7e15);
    let mut s = program.stream();
    run(&mut s, &rows);
    s
}

fn warmed_panel(program: &Program, rows: usize, seed: u64) -> PanelStream {
    let mut rng = Rng::new(seed);
    let data = panel_data(&mut rng, program, rows, 3);
    let mut p = program.panel_stream();
    run_panel(&mut p, &data);
    p
}

fn ir(body: &str) -> String {
    format!("weir-ir 7\nsignal s\ninput 0 x Price\ninput 1 t Time time\noutput 0 y Price\ninputs 2\nnodes 3\n\
             input 0 1 0.0\ninput 0 1 1.0\n{body}\noutput 2\n")
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn a_snapshot_of_another_program_is_refused() {
    let progs = programs(40, 3);
    for (i, (_, p)) in progs.iter().enumerate() {
        let snap = warmed(p, 30, i as u64).snapshot();
        for (j, (_, q)) in progs.iter().enumerate() {
            let r = Stream::restore(q, &snap);
            if p.fingerprint() == q.fingerprint() {
                assert!(r.is_ok(), "{i} into {j}");
            } else {
                assert_eq!(r.err(), Some(SnapshotError::WrongProgram { expected: q.fingerprint(), found: p.fingerprint() }));
            }
        }
    }
    // programs that differ only in a parameter have the same kernels and the
    // same state layout: only the fingerprint tells them apart
    for (a, b) in [("ema 1 0 1 20.0", "ema 1 0 1 30.0"), ("trsum 2 0 1 1 60000000.0", "trsum 2 0 1 1 1000000.0"),
                   ("pow 1 0 1 2.0", "pow 1 0 1 3.0"), ("tema 2 0 1 1 5000000.0", "tema 2 0 1 1 6000000.0")] {
        let (p, q) = (Program::from_ir(&ir(a)).unwrap(), Program::from_ir(&ir(b)).unwrap());
        assert_ne!(p.fingerprint(), q.fingerprint(), "{a} / {b}");
        let snap = warmed(&p, 30, 1).snapshot();
        assert!(matches!(Stream::restore(&q, &snap), Err(SnapshotError::WrongProgram { .. })), "{a} into {b}");
    }
    // IR 1-6 doesn't declare timestamps: the same text with other time inputs is another program
    let old = Program::from_ir("weir-ir 3\ninputs 2\nnodes 3\ninput 0 1 0.0\ninput 0 1 1.0\ntrsum 2 0 1 1 10.0\noutput 2\n")
        .unwrap();
    let timed = old.with_time_inputs(&[1]).unwrap();
    let snap = warmed(&timed, 20, 2).snapshot();
    let e = Stream::restore(&old, &snap).unwrap_err();
    assert_eq!(e, SnapshotError::WrongProgram { expected: old.fingerprint(), found: old.fingerprint() });
    assert!(e.to_string().contains("other timestamp inputs"), "{e}");
    assert!(Stream::restore(&timed, &snap).is_ok());
}

#[test]
fn a_snapshot_of_the_other_kind_of_stream_is_refused() {
    let p = Program::from_ir(&ir("rsum 1 0 1 3.0")).unwrap();
    let single = warmed(&p, 10, 1).snapshot();
    let panel = warmed_panel(&p, 10, 1).snapshot();
    assert_eq!(PanelStream::restore(&p, &single).err(), Some(SnapshotError::WrongKind { panel: false }));
    assert_eq!(Stream::restore(&p, &panel).err(), Some(SnapshotError::WrongKind { panel: true }));
    assert!(Stream::restore(&p, &panel).unwrap_err().to_string().contains("PanelStream::restore"));
}

/// Snapshots to damage: random programs of every kind, as streams and as panels.
fn victims() -> Vec<(Program, Vec<u8>, bool)> {
    let mut v = Vec::new();
    for (i, (_, p)) in programs(12, 11).into_iter().enumerate().skip(10) {
        v.push((p.clone(), warmed(&p, 25, i as u64).snapshot(), false));
        if i % 3 == 0 {
            v.push((p.clone(), warmed_panel(&p, 12, i as u64).snapshot(), true));
        }
    }
    v
}

fn restore(p: &Program, bytes: &[u8], panel: bool) -> Result<Vec<u8>, SnapshotError> {
    if panel {
        PanelStream::restore(p, bytes).map(|s| s.snapshot())
    } else {
        Stream::restore(p, bytes).map(|s| s.snapshot())
    }
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn every_single_byte_corruption_is_refused() {
    for (p, snap, panel) in victims() {
        assert_eq!(restore(&p, &snap, panel).as_ref(), Ok(&snap));
        for at in 0..snap.len() {
            for flip in [0x01u8, 0x80, 0xff] {
                let mut bad = snap.clone();
                bad[at] ^= flip;
                let r = catch_unwind(AssertUnwindSafe(|| restore(&p, &bad, panel)));
                match r {
                    Err(_) => panic!("restore panicked on byte {at} ^ {flip:#04x}"),
                    Ok(Ok(_)) => panic!("byte {at} ^ {flip:#04x} was accepted"),
                    Ok(Err(_)) => {}
                }
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn truncation_at_every_length_is_refused() {
    for (p, snap, panel) in victims() {
        for len in 0..snap.len() {
            match restore(&p, &snap[..len], panel) {
                Err(SnapshotError::Truncated { got, .. }) => assert_eq!(got, len),
                other => panic!("{len} of {} bytes: {other:?}", snap.len()),
            }
        }
        let mut long = snap.clone();
        long.push(0);
        assert!(matches!(restore(&p, &long, panel), Err(SnapshotError::Corrupt { .. })));
    }
}

#[test]
fn another_format_version_is_refused() {
    let p = Program::from_ir(&ir("lag 1 0 1 2.0")).unwrap();
    let mut snap = warmed(&p, 5, 1).snapshot();
    snap[10] = 2;
    let e = Stream::restore(&p, &reseal(&snap)).unwrap_err();
    assert_eq!(e, SnapshotError::UnsupportedVersion { found: 2, min: 1, max: 1 });
    assert!(e.to_string().contains("upgrade weir-signals"), "{e}");
    // even cut short, once the version is there
    assert!(matches!(Stream::restore(&p, &snap[..16]), Err(SnapshotError::UnsupportedVersion { found: 2, .. })));
    assert!(matches!(Stream::restore(&p, b"not a snapshot at all"), Err(SnapshotError::Corrupt { offset: 0, .. })));
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn impossible_state_is_refused_or_runs_without_panicking() {
    let mut rng = Rng::new(5);
    let (mut accepted, mut refused) = (0, 0);
    for (p, snap, panel) in victims() {
        // the bytes after the header, up to the checksum: the kernels' state
        for at in 31..snap.len() - 8 {
            let mut bad = snap.clone();
            bad[at] ^= [0x01u8, 0x80, 0xff][rng.below(3)];
            let bad = reseal(&bad);
            let r = catch_unwind(AssertUnwindSafe(|| {
                let again = restore(&p, &bad, panel)?;
                assert_eq!(again, bad, "a restored stream's snapshot is the bytes it came from");
                // and it runs
                if panel {
                    let mut s = PanelStream::restore(&p, &bad)?;
                    let lanes = s.lanes() + 1; // and one listing
                    let rows = random_rows(&mut Rng::new(at as u64), &p, 10 * lanes, 1.8e15);
                    let mut out = vec![0.0; lanes * p.outputs().len()];
                    for values in rows.chunks(lanes * p.inputs().len()) {
                        let _ = s.update(values, &vec![true; lanes], &mut out);
                    }
                } else {
                    let mut s = Stream::restore(&p, &bad)?;
                    let rows = random_rows(&mut Rng::new(at as u64), &p, 20, 1.8e15);
                    let mut out = vec![0.0; p.outputs().len()];
                    for row in rows.chunks(p.inputs().len()) {
                        let _ = s.update_into(row, &mut out);
                    }
                }
                Ok::<(), SnapshotError>(())
            }));
            match r {
                Err(_) => panic!("byte {at} of a resealed snapshot: a panic"),
                Ok(Ok(())) => accepted += 1,
                Ok(Err(_)) => refused += 1,
            }
        }
    }
    // most changes to floats are possible state; changes to counts and positions aren't
    assert!(accepted > 0 && refused > 0, "{accepted} accepted, {refused} refused");
}

#[test]
fn snapshot_into_writes_into_a_buffer_of_yours() {
    let p = Program::from_ir(&ir("trmax 2 0 1 1 5000000.0")).unwrap();
    let s = warmed(&p, 40, 3);
    let snap = s.snapshot();
    assert_eq!(s.snapshot_len(), snap.len());
    let mut buf = vec![0xAAu8; snap.len() + 5];
    assert_eq!(s.snapshot_into(&mut buf), Ok(snap.len()));
    assert_eq!(&buf[..snap.len()], &snap[..]);
    assert_eq!(&buf[snap.len()..], &[0xAA; 5], "bytes after the snapshot are left alone");
    let e = s.snapshot_into(&mut buf[..snap.len() - 1]).unwrap_err();
    assert_eq!(e, SnapshotError::BufferTooSmall { needed: snap.len(), got: snap.len() - 1 });
    let panel = warmed_panel(&p, 10, 3);
    let mut buf = vec![0u8; panel.snapshot_len()];
    assert_eq!(panel.snapshot_into(&mut buf), Ok(buf.len()));
    assert_eq!(buf, panel.snapshot());
}

#[test]
fn restoring_keeps_the_counts_and_the_timestamp_check() {
    let p = Program::from_ir(&ir("ema 1 0 1 3.0")).unwrap();
    let mut s = p.stream();
    s.update(&[1.0, 100.0]).unwrap();
    s.update(&[2.0, 200.0]).unwrap();
    let mut r = Stream::restore(&p, &s.snapshot()).unwrap();
    assert_eq!(r.ticks(), 2);
    // the restored stream remembers the last timestamp it accepted
    assert!(r.update(&[3.0, 150.0]).is_err());
    assert_eq!(r.update(&[3.0, 200.0]).unwrap().to_bits(), s.update(&[3.0, 200.0]).unwrap().to_bits());
    // a fresh stream's snapshot restores to a fresh stream
    let fresh = Stream::restore(&p, &p.stream().snapshot()).unwrap();
    assert_eq!(fresh.ticks(), 0);
    assert_eq!(fresh.snapshot(), p.stream().snapshot());
    let _ = Kind::Signal;
}

/// The golden snapshot's program, its input rows, their output bits, the
/// row the snapshot was taken before, and the snapshot.
type PythonGolden = (Program, Vec<Vec<f64>>, Vec<Vec<u64>>, usize, Vec<u8>);

/// `tests/golden/snapshots/golden_state.*`: the program, the ticks with their
/// output bits and a `snapshot` line, and the snapshot Python wrote there.
fn python_golden() -> PythonGolden {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/golden/snapshots");
    let program = Program::load(dir.join("golden_state.weir-ir")).unwrap();
    let state = std::fs::read(dir.join("golden_state.weir-state")).unwrap();
    let text = std::fs::read_to_string(dir.join("golden_state.ticks")).unwrap();
    let hex = |h: &str| u64::from_str_radix(h, 16).unwrap();
    let (mut rows, mut outs, mut split) = (Vec::new(), Vec::new(), None);
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        if line == "snapshot" {
            split = Some(rows.len());
            continue;
        }
        let (ins, out) = line.split_once("->").unwrap();
        rows.push(ins.split_whitespace().map(|h| f64::from_bits(hex(h))).collect());
        outs.push(out.split_whitespace().map(hex).collect());
    }
    (program, rows, outs, split.unwrap(), state)
}

#[test]
fn a_snapshot_written_by_python_restores_and_continues() {
    let (program, rows, outs, k, state) = python_golden();
    // the same ticks give the same bytes here
    let mut fresh = program.stream();
    let mut out = vec![0.0; program.outputs().len()];
    for (row, want) in rows.iter().zip(&outs).take(k) {
        fresh.update_into(row, &mut out).unwrap();
        assert_eq!(bits(&out), as_outputs(want));
    }
    assert_eq!(fresh.snapshot(), state);
    // and Python's bytes restore to a stream that continues with Python's output bits
    let mut restored = Stream::restore(&program, &state).unwrap();
    assert_eq!(restored.ticks(), k as u64);
    assert_eq!(restored.snapshot(), state);
    for (row, want) in rows.iter().zip(&outs).skip(k) {
        restored.update_into(row, &mut out).unwrap();
        assert_eq!(bits(&out), as_outputs(want));
    }
    // the state's NaN payloads came through: the snapshots are the same bytes
    assert_eq!(restored.snapshot(), fresh_after(&program, &rows));
}

/// Output bits Python recorded before LUC-137 as an output is written now:
/// every NaN as `OUTPUT_NAN` (a NaN's payload lives on in the state, not the
/// outputs).
fn as_outputs(bits: &[u64]) -> Vec<u64> {
    bits.iter().map(|&b| if f64::from_bits(b).is_nan() { weir_signals::OUTPUT_NAN } else { b }).collect()
}

/// A fresh stream's snapshot after every row.
fn fresh_after(program: &Program, rows: &[Vec<f64>]) -> Vec<u8> {
    let mut s = program.stream();
    for row in rows {
        s.update(row).unwrap();
    }
    s.snapshot()
}
