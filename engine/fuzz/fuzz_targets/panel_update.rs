//! `PanelStream::update` on the same programs, as panels of 1 to 8 lanes
//! with arbitrary presence, values and per-lane timestamps, and calls with
//! too few lanes now and then. Never a panic, and the cross-sections the
//! stream accepted, run as a panel backtest, give the same bits.
#![no_main]

use libfuzzer_sys::fuzz_target;

mod programs;
use programs::{programs, same, tick_time, Bytes};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let all = programs();
    let program = &all[b.u8() as usize % all.len()];
    let (n, k) = (program.inputs().len(), program.outputs().len());
    let lanes = 1 + b.u8() as usize % 8;
    let time = program.inputs().iter().position(|s| s.is_time());
    let mut panel = program.panel_stream();
    let mut last = vec![0.0; lanes];
    // accepted rows: values lane-major per row, and presence
    let mut rows: Vec<(Vec<f64>, Vec<bool>, Vec<f64>)> = Vec::new();
    let mut out = vec![0.0; lanes * k];
    while !b.is_empty() && rows.len() < 500 {
        let mask = b.u8();
        let presence: Vec<bool> = (0..lanes).map(|l| mask >> (l % 8) & 1 == 1).collect();
        let mut values = Vec::with_capacity(lanes * n);
        for &lt in &last {
            for c in 0..n {
                values.push(if Some(c) == time { tick_time(&mut b, program, lt) } else { b.f64() });
            }
        }
        if mask == 0xff && lanes > 1 && panel.lanes() == lanes {
            // fewer lanes than the stream has: rejected, nothing changes
            assert!(panel.update(&values[..n], &presence[..1], &mut out[..k]).is_err());
            continue;
        }
        if panel.update(&values, &presence, &mut out).is_ok() {
            if let Some(t) = time {
                for l in (0..lanes).filter(|&l| presence[l]) {
                    last[l] = values[l * n + t];
                }
            }
            rows.push((values, presence, out.clone()));
        }
    }
    let r = rows.len();
    // the grid, lane-major
    let mut cols = vec![vec![0.0; lanes * r]; n];
    let mut grid_presence = vec![false; lanes * r];
    for (row, (values, presence, _)) in rows.iter().enumerate() {
        for l in 0..lanes {
            grid_presence[l * r + row] = presence[l];
            for c in 0..n {
                cols[c][l * r + row] = values[l * n + c];
            }
        }
    }
    let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
    let mut batch = vec![0.0; k * lanes * r];
    program.backtest_panel(&refs, &grid_presence, lanes, r, &mut batch).expect("accepted rows backtest");
    for (row, (_, _, live)) in rows.iter().enumerate() {
        for l in 0..lanes {
            for j in 0..k {
                let (a, z) = (live[l * k + j], batch[(j * lanes + l) * r + row]);
                assert!(same(a, z), "row {row} lane {l} output {j}: live {a:?}, backtest {z:?}");
            }
        }
    }
});
