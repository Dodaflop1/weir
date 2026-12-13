//! `Stream::restore` / `PanelStream::restore` on any bytes: a stream or a
//! `SnapshotError`, never a panic (design 0006, §6). A restored stream then
//! ticks without panicking, and its snapshot is the bytes it came from.
//!
//! The first byte picks a program and a mode:
//!
//! - raw: the bytes as they come (the header and checksum checks);
//! - resealed: the bytes with a valid length and checksum written over them,
//!   so they reach the kernels' `load` checks;
//! - edited: a real snapshot of the program after ticks the fuzzer chooses,
//!   with bytes the fuzzer chooses written into it, resealed. This keeps the
//!   fuzzer near valid state, where a missing check would hide.
//!
//! The programs include the IR 17 goldens (design 0023), whose snapshots
//! hold event queues, cursors and listings: their edited snapshots are taken
//! after hourly rows with events pushed between them.
#![no_main]

use libfuzzer_sys::fuzz_target;
use weir_signals::{PanelStream, Program, Stream};

#[allow(dead_code)] // the other targets use the rest
mod programs;
use programs::{event_programs, programs, tick_time, Bytes};

/// FNV-1a 64: the snapshot's checksum (docs/rust.md, "Snapshots").
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Write a valid length (bytes 14..22) and checksum (the last 8 bytes).
fn reseal(v: &mut Vec<u8>) {
    if v.len() < 31 {
        v.resize(31, 0);
    }
    let len = v.len();
    v[14..22].copy_from_slice(&(len as u64).to_le_bytes());
    let sum = fnv1a(&v[..len - 8]);
    v[len - 8..].copy_from_slice(&sum.to_le_bytes());
}

/// Restore, and if that works, tick and snapshot again.
fn exercise(program: &Program, bytes: &[u8], panel: bool, b: &mut Bytes) {
    let (n, k) = (program.inputs().len(), program.outputs().len());
    if panel {
        let Ok(mut s) = PanelStream::restore(program, bytes) else { return };
        assert_eq!(s.snapshot(), bytes, "a restored panel's snapshot is the bytes it came from");
        let lanes = s.lanes() + 1;
        let mut out = vec![0.0; lanes * k];
        for _ in 0..4 {
            let values: Vec<f64> = (0..lanes * n).map(|_| b.f64()).collect();
            let presence: Vec<bool> = (0..lanes).map(|_| b.u8() % 2 == 0).collect();
            let _ = s.update(&values, &presence, &mut out);
        }
    } else {
        let Ok(mut s) = Stream::restore(program, bytes) else { return };
        assert_eq!(s.snapshot(), bytes, "a restored stream's snapshot is the bytes it came from");
        let mut out = vec![0.0; k];
        for _ in 0..8 {
            let row: Vec<f64> = (0..n).map(|_| b.f64()).collect();
            let _ = s.update_into(&row, &mut out);
        }
        let _ = s.snapshot();
    }
}

/// Push up to three events around `t` (some late, some ahead) through `push(input, lane, known_at, values)`.
fn push_some(b: &mut Bytes, program: &Program, t: f64, mut push: impl FnMut(usize, usize, f64, &[f64])) {
    for _ in 0..b.u8() % 4 {
        let e = b.u8() as usize % program.event_inputs().len();
        let input = &program.event_inputs()[e];
        let at = (t + 3.6e9 * (f64::from(b.u8() % 8) - 2.0) / 2.0).floor();
        let mut v: Vec<f64> = (0..input.values()).map(|_| f64::from(b.u8()) / 8.0).collect();
        if input.has_period() {
            v[input.fields().len()] = t - 3.6e9 * f64::from(b.u8() % 4) * 24.0;
        }
        push(e, b.u8() as usize % 3, at, &v);
    }
}

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let control = b.u8();
    let all = if control & 0x80 != 0 { event_programs() } else { programs() };
    let program = &all[b.u8() as usize % all.len()];
    let events = !program.event_inputs().is_empty();
    let panel = control & 1 == 1;
    match (control >> 1) % 3 {
        0 => {
            let bytes = b.0.to_vec();
            exercise(program, &bytes, panel, &mut Bytes(&[]));
        }
        1 => {
            let mut bytes = b.0.to_vec();
            reseal(&mut bytes);
            exercise(program, &bytes, panel, &mut Bytes(&[]));
        }
        _ => {
            // a real snapshot after a few ticks of fuzzer data
            let (n, k) = (program.inputs().len(), program.outputs().len());
            let ticks = b.u8() % 32;
            let mut snap = if panel {
                let mut s = program.panel_stream();
                let lanes = 1 + (b.u8() % 3) as usize;
                let mut out = vec![0.0; lanes * k];
                let mut last = 0.0;
                for _ in 0..ticks {
                    let t = if events { 1.7e15 + 3.6e9 * f64::from(1 + b.u8() % 40) } else { tick_time(&mut b, program, last) };
                    if events {
                        push_some(&mut b, program, t, |e, lane, at, v| {
                            let _ = if program.event_inputs()[e].is_global() {
                                s.push_event(e, None, at, v)
                            } else if lane < s.lanes() {
                                s.push_event(e, Some(lane), at, v)
                            } else {
                                s.push_listing(0, e, at, v)
                            };
                        });
                    }
                    let values: Vec<f64> =
                        (0..lanes * n).map(|i| if program.inputs()[i % n].is_time() { t } else { b.f64() }).collect();
                    if s.update(&values, &vec![true; lanes], &mut out).is_ok() {
                        last = t;
                    }
                }
                s.snapshot()
            } else {
                let mut s = program.stream();
                let mut out = vec![0.0; k];
                let mut last: f64 = 0.0;
                for _ in 0..ticks {
                    // timestamps that move on, so a timeframe's state is mid-bucket now and then
                    let t = if events { last.max(1.7e15) + 3.6e9 * f64::from(1 + b.u8() % 2) } else { tick_time(&mut b, program, last) };
                    if events {
                        push_some(&mut b, program, t, |e, _, at, v| {
                            let _ = s.push_event(e, at, v);
                        });
                    }
                    let row: Vec<f64> =
                        program.inputs().iter().map(|s| if s.is_time() { t } else { b.f64() }).collect();
                    if s.update_into(&row, &mut out).is_ok() {
                        last = t;
                    }
                }
                s.snapshot()
            };
            // then the fuzzer's edits: (offset, value) pairs
            for _ in 0..b.u8() % 8 {
                let at = b.u64() as usize % snap.len();
                snap[at] = b.u8();
            }
            reseal(&mut snap);
            exercise(program, &snap, panel, &mut b);
        }
    }
});
