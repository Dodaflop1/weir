//! `Stream::update` / `update_into` on a fixed set of programs, driven by
//! arbitrary `f64` bit patterns and timestamps, with wrong input and output
//! counts now and then. Never a panic, and the oracle of the whole design:
//! the ticks the stream accepted, run as a backtest, give the same bits
//! (backtest == live).
#![no_main]

use libfuzzer_sys::fuzz_target;

mod programs;
use programs::{programs, same, tick_time, Bytes};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let all = programs();
    let program = &all[b.u8() as usize % all.len()];
    let (n, k) = (program.inputs().len(), program.outputs().len());
    let mut stream = program.stream();
    if b.u8() % 2 == 0 {
        stream.reserve_time_windows(b.u8() as usize);
    }
    let mut last = 0.0;
    let mut accepted: Vec<Vec<f64>> = vec![Vec::new(); n];
    let mut live: Vec<Vec<f64>> = vec![Vec::new(); k];
    let mut out = vec![0.0; k];
    while !b.is_empty() && accepted.first().map_or(live[0].len(), Vec::len) < 2000 {
        let control = b.u8();
        let mut row: Vec<f64> = Vec::with_capacity(n + 1);
        for spec in program.inputs() {
            row.push(if spec.is_time() { tick_time(&mut b, program, last) } else { b.f64() });
        }
        match control % 16 {
            0 => {
                // a wrong input count: rejected, nothing changes
                row.push(b.f64());
                assert!(stream.update(&row).is_err());
                continue;
            }
            1 => {
                assert!(stream.update_into(&row, &mut vec![0.0; k + 1]).is_err());
                continue;
            }
            _ => {}
        }
        if stream.update_into(&row, &mut out).is_ok() {
            for (c, v) in accepted.iter_mut().zip(&row) {
                c.push(*v);
            }
            for (o, v) in live.iter_mut().zip(&out) {
                o.push(*v);
            }
            if let Some(t) = program.inputs().iter().position(|s| s.is_time()) {
                last = row[t];
            }
        }
    }
    let t = live[0].len();
    let cols: Vec<&[f64]> = accepted.iter().map(Vec::as_slice).collect();
    let mut batch = vec![0.0; t * k];
    program.backtest(&cols, &mut batch).expect("ticks the stream accepted backtest");
    for (j, o) in live.iter().enumerate() {
        for (i, &v) in o.iter().enumerate() {
            assert!(same(v, batch[j * t + i]), "output {j} at tick {i}: live {v:?}, backtest {:?}", batch[j * t + i]);
        }
    }
});
