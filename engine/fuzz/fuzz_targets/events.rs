//! Event inputs (design 0023, phase 3): `push_event` interleaved with `update`
//! on the IR 17 goldens, any bits in any order (late events, ties, bad
//! times, wrong value counts, full queues), with snapshots restored mid-run.
//! Never a panic, a rejected push or row changes nothing, a restored stream's
//! snapshot is the bytes it came from, and the oracle of the design: the rows
//! the stream accepted, with the events it took at the times it applied them
//! (its event log), run as a backtest, give the same bits (backtest == live).
//! Panels too, with listings and a global input: no panic, and snapshots
//! round-trip.
#![no_main]

use libfuzzer_sys::fuzz_target;
use weir_signals::{EventColumns, PanelStream, Program, Stream, TickError};

#[allow(dead_code)] // the other targets use the rest
mod programs;
use programs::{event_programs, same, Bytes};

const H: f64 = 3_600_000_000.0;
const T0: f64 = 1.7e15;

/// A `known_at` near the rows (`last` the last row's start): mostly within a few hours of it, sometimes any bits.
fn known(b: &mut Bytes, last: f64) -> f64 {
    match b.u8() % 8 {
        0 => b.f64(),
        1 => (last - H * f64::from(b.u8() % 4)).floor(),
        _ => (last + H * f64::from(b.u8()) / 64.0).floor(),
    }
}

/// An event's values: its fields, period and revision when declared, or a wrong count now and then.
fn values(b: &mut Bytes, program: &Program, e: usize, last: f64) -> Vec<f64> {
    let input = &program.event_inputs()[e];
    let mut n = input.values();
    if b.u8() % 32 == 0 {
        n = (n + 1 + (b.u8() % 2) as usize) % (n + 2);
    }
    let mut v: Vec<f64> = (0..n).map(|_| if b.u8() % 4 == 0 { b.f64() } else { f64::from(b.u8()) / 16.0 }).collect();
    if input.has_period() && n > input.fields().len() && b.u8() % 8 != 0 {
        v[input.fields().len()] = last - H * f64::from(b.u8() % 8) * 24.0;
    }
    v
}

fn single(b: &mut Bytes, program: &Program) {
    let (n, k, n_ev) = (program.inputs().len(), program.outputs().len(), program.event_inputs().len());
    let t_in = program.event_inputs()[0].time_input();
    let mut stream = program.stream();
    if b.u8() % 2 == 0 {
        stream.reserve_events(b.u8() as usize % n_ev, b.u8() as usize).unwrap();
    }
    let mut last = T0;
    let mut accepted: Vec<Vec<f64>> = vec![Vec::new(); n];
    let mut live: Vec<Vec<f64>> = vec![Vec::new(); k];
    // the event log: per input, (known_at as applied less the delay, values) in the order applied
    let mut log: Vec<Vec<(f64, Vec<f64>)>> = vec![Vec::new(); n_ev];
    let mut out = vec![0.0; k];
    while !b.is_empty() && live[0].len() < 500 {
        match b.u8() % 8 {
            0..=2 => {
                let e = b.u8() as usize % (n_ev + 1); // one past the last input now and then
                let (at, v) = (known(b, last), if e < n_ev { values(b, program, e, last) } else { vec![1.0] });
                let clock = if b.u8() % 2 == 0 { f64::NAN } else { last + H * f64::from(b.u8() % 3) / 2.0 };
                let before = stream.snapshot();
                if stream.push_event_at(e, at, &v, clock).is_err() {
                    assert_eq!(stream.snapshot(), before, "a rejected push changed the state");
                }
            }
            3 => {
                let snap = stream.snapshot();
                stream = Stream::restore(program, &snap).expect("a stream restores its own snapshot");
                assert_eq!(stream.snapshot(), snap, "a restored stream's snapshot is the bytes it came from");
            }
            _ => {
                let t = match b.u8() % 16 {
                    0 => b.f64(),
                    1 => last,
                    _ => last + H * f64::from(1 + b.u8() % 3),
                };
                let row: Vec<f64> = (0..n).map(|i| if i == t_in { t } else { b.f64() }).collect();
                let before = stream.snapshot();
                match stream.update_into(&row, &mut out) {
                    Ok(()) => {
                        for (c, v) in accepted.iter_mut().zip(&row) {
                            c.push(*v);
                        }
                        for (o, v) in live.iter_mut().zip(&out) {
                            o.push(*v);
                        }
                        last = t;
                        for (e, l) in log.iter_mut().enumerate() {
                            let delay = program.event_inputs()[e].delay();
                            for ev in stream.taken_events(e) {
                                l.push((ev.e - delay, ev.values.to_vec()));
                            }
                        }
                    }
                    Err(_) => assert_eq!(stream.snapshot(), before, "a rejected row changed the state"),
                }
            }
        }
    }
    // backtest == live: the accepted rows with the event log
    let t = live[0].len();
    let cols: Vec<&[f64]> = accepted.iter().map(Vec::as_slice).collect();
    let tables: Vec<(Vec<f64>, Vec<Vec<f64>>, Option<Vec<f64>>)> = log.iter().enumerate().map(|(e, l)| {
        let input = &program.event_inputs()[e];
        let nf = input.fields().len();
        (l.iter().map(|x| x.0).collect(), (0..nf).map(|j| l.iter().map(|x| x.1[j]).collect()).collect(),
         input.has_period().then(|| l.iter().map(|x| x.1[nf]).collect()))
    }).collect();
    let fields: Vec<Vec<&[f64]>> = tables.iter().map(|t| t.1.iter().map(Vec::as_slice).collect()).collect();
    let ev: Vec<EventColumns> = tables.iter().zip(&fields).map(|(t, f)| EventColumns {
        known_at: &t.0, fields: f, period: t.2.as_deref(), revision: None, lane: None,
    }).collect();
    let mut batch = vec![0.0; t * k];
    match program.backtest_events(&cols, &ev, &mut batch) {
        Ok(_) => {}
        // a late event applied at a row ending beyond 2^53 µs has no time a table can hold
        Err(TickError::EventTime { .. }) => return,
        Err(e) => panic!("the stream's rows and event log don't backtest: {e}"),
    }
    for (j, o) in live.iter().enumerate() {
        for (i, &v) in o.iter().enumerate() {
            assert!(same(v, batch[j * t + i]), "output {j} at row {i}: live {v:?}, backtest {:?}", batch[j * t + i]);
        }
    }
}

fn panel(b: &mut Bytes, program: &Program) {
    let (n, k, n_ev) = (program.inputs().len(), program.outputs().len(), program.event_inputs().len());
    let t_in = program.event_inputs()[0].time_input();
    let mut s = program.panel_stream();
    let mut last = T0;
    for _ in 0..200 {
        if b.is_empty() {
            break;
        }
        match b.u8() % 8 {
            0..=2 => {
                let e = b.u8() as usize % n_ev;
                let (at, v) = (known(b, last), values(b, program, e, last));
                let lane = match b.u8() % 4 {
                    0 => None,
                    x => Some((x as usize - 1 + b.u8() as usize) % (s.lanes() + 1)),
                };
                let _ = if b.u8() % 3 == 0 {
                    s.push_listing(b.u8() as usize % (s.listings() + 2), e, at, &v)
                } else {
                    s.push_event(e, lane, at, &v)
                };
            }
            3 => {
                let snap = s.snapshot();
                s = PanelStream::restore(program, &snap).expect("a panel restores its own snapshot");
                assert_eq!(s.snapshot(), snap, "a restored panel's snapshot is the bytes it came from");
            }
            4 => {
                let _ = s.drop_listing(b.u8() as usize % (s.listings() + 1));
            }
            _ => {
                let lanes = s.lanes() + (b.u8() % 2) as usize;
                let t = if b.u8() % 16 == 0 { b.f64() } else { last + H * f64::from(1 + b.u8() % 2) };
                let values: Vec<f64> = (0..lanes * n).map(|i| if i % n == t_in { t } else { b.f64() }).collect();
                let presence: Vec<bool> = (0..lanes).map(|_| b.u8() % 4 != 0).collect();
                let listings: Vec<(usize, usize)> = if lanes > s.lanes() && s.listings() > 0 && b.u8() % 2 == 0 {
                    vec![(s.lanes(), b.u8() as usize % s.listings())]
                } else {
                    Vec::new()
                };
                let mut out = vec![0.0; lanes * k];
                let before = s.snapshot();
                match s.update_listings(&values, &presence, &listings, &mut out) {
                    Ok(()) => last = t,
                    Err(_) => assert_eq!(s.snapshot(), before, "a rejected cross-section changed the state"),
                }
            }
        }
    }
}

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let all = event_programs();
    let program = &all[b.u8() as usize % all.len()];
    if b.u8() % 2 == 0 {
        single(&mut b, program);
    } else {
        panel(&mut b, program);
    }
});
