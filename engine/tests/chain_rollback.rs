//! A futures-chain row refused after the chain stage has run (design 0038, §6.2) leaves the stream as it was:
//! `Stream::update_chain` puts back the stage, its open interest and the roll it queued. Each test refuses one row
//! at a point the row's own checks can't see, compares the snapshots, then gives the stream the golden chain's
//! remaining rows: every output, and the final state, equal those of a stream that never saw the refused row.

use std::path::Path;

use weir_signals::{ChainRefusal, Program, Stream, TickError};

const HOUR: f64 = 3_600_000_000.0;

type Row = (f64, Vec<(usize, [f64; 5])>);

fn golden(name: &str) -> String {
    std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/golden").join(name)).unwrap()
}

/// The golden chain's contract bars, by row.
fn rows() -> Vec<Row> {
    let hex = |s: &str| f64::from_bits(u64::from_str_radix(s, 16).unwrap());
    let mut rows: Vec<Row> = Vec::new();
    for line in golden("v26_futures_legs.chain-golden").lines().filter_map(|l| l.strip_prefix("bar ")) {
        let tok: Vec<&str> = line.split_whitespace().collect();
        let (t, k) = (hex(tok[0]), tok[1].parse().unwrap());
        let bar = [hex(tok[2]), hex(tok[3]), hex(tok[4]), hex(tok[5]), hex(tok[6])];
        match rows.last_mut() {
            Some((last, r)) if *last == t => r.push((k, bar)),
            _ => rows.push((t, vec![(k, bar)])),
        }
    }
    rows
}

/// The row the golden chain's roll fills on.
fn fill_row(program: &Program, rows: &[Row]) -> usize {
    let mut s = program.stream();
    let mut out = vec![0.0; program.outputs().len()];
    rows.iter().position(|(t, r)| s.update_chain(*t, r, &mut out).unwrap() && s.last_roll().map_or(false, |l| l.1))
        .expect("the golden chain rolls")
}

/// A stream after the first `n` rows.
fn after(program: &Program, rows: &[Row], n: usize) -> Stream {
    let mut s = program.stream();
    let mut out = vec![0.0; program.outputs().len()];
    for (t, r) in &rows[..n] {
        s.update_chain(*t, r, &mut out).unwrap();
    }
    s
}

/// Everything a caller can see of the stream's chain, its snapshot first.
fn state(s: &Stream) -> (Vec<u8>, String) {
    (s.snapshot(), format!("{:?}", (s.chain_row(), s.pending_roll(), s.last_roll(), s.held_contract(), s.chain_counts(),
                                    s.chain_live_state(), s.adjust_state(), s.queued_events(0), s.ticks())))
}

/// Feed both streams `rows`: the same outputs, bit for bit, and the same state at the end.
fn assert_same_future(refused: &mut Stream, clean: &mut Stream, rows: &[Row]) {
    let k = refused.program().outputs().len();
    let (mut a, mut b) = (vec![0.0; k], vec![0.0; k]);
    for (i, (t, r)) in rows.iter().enumerate() {
        assert_eq!(refused.update_chain(*t, r, &mut a), clean.update_chain(*t, r, &mut b), "row {i} after the refusal");
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a), bits(&b), "row {i} after the refusal");
    }
    assert_eq!(state(refused), state(clean), "the final state");
}

/// An open-interest value the row at `t` reads, so a refusal has it to put back.
fn publish(s: &mut Stream, t: f64) {
    s.open_interest(1, t + 1.0, 5_000.0).unwrap();
}

/// The program itself refuses the row: more actions pending than its adjust kernel has room for. On the fill row the
/// chain's roll is already queued behind them, and is taken back; on a row without a fill there is none.
#[test]
fn a_row_the_program_refuses_takes_back_the_stage_and_its_roll() {
    let program = Program::from_ir(&golden("v26_futures_legs.weir-ir")).unwrap();
    let rows = rows();
    let fill = fill_row(&program, &rows);
    for i in [fill - 5, fill] {
        let mut s = after(&program, &rows, i);
        let (t, bars) = &rows[i];
        // two actions announced before the roll is, effective long after the chain's end
        for k in [2.0, 1.0] {
            s.push_event(0, rows[i - 1].0 - k, &[t + 1e5 * HOUR, 1.0, 0.0, 1.0]).unwrap();
        }
        publish(&mut s, *t);
        s.reserve_actions(1).unwrap();
        let mut clean = s.clone();
        let before = state(&s);
        let mut out = vec![0.0; program.outputs().len()];
        for _ in 0..2 {
            assert_eq!(s.update_chain(*t, bars, &mut out),
                       Err(TickError::ActionsFull { event: 0, lane: None, row: None, capacity: 1 }));
            assert_eq!(state(&s), before, "row {i}: a refused row changed the state");
        }
        s.reserve_actions(8).unwrap();
        clean.reserve_actions(8).unwrap();
        // past the fill, then an action of other values, which must not read any the refused roll left behind
        let (next, later) = rows[i..].split_at(fill + 3 - i);
        assert_same_future(&mut s, &mut clean, next);
        for x in [&mut s, &mut clean] {
            x.push_event(0, later[0].0 - 1.0, &[later[0].0, 1.0, 0.0, 1.25]).unwrap();
        }
        assert_same_future(&mut s, &mut clean, later);
        assert_eq!(s.last_roll().map(|r| r.0.filled), Some(rows[fill].0));
    }
}

/// The roll itself can't be queued: the actions input has no room.
#[test]
fn a_roll_that_cannot_be_queued_takes_back_the_stage() {
    let program = Program::from_ir(&golden("v26_futures_legs.weir-ir")).unwrap();
    let rows = rows();
    let fill = fill_row(&program, &rows);
    let mut s = after(&program, &rows, fill);
    publish(&mut s, rows[fill].0);
    s.reserve_events(0, 0).unwrap();
    let mut clean = s.clone();
    let before = state(&s);
    let mut out = vec![0.0; program.outputs().len()];
    for _ in 0..2 {
        assert_eq!(s.update_chain(rows[fill].0, &rows[fill].1, &mut out),
                   Err(TickError::EventQueueFull { input: 0, capacity: 0 }));
        assert_eq!(state(&s), before, "a refused row changed the state");
    }
    s.reserve_events(0, 8).unwrap();
    clean.reserve_events(0, 8).unwrap();
    assert_same_future(&mut s, &mut clean, &rows[fill..]);
}

/// The stage refuses the row half way through its fill: the calendar has no session there. (The contracts' last
/// trades are moved past the calendar's end, so that the row's own checks accept it.)
#[test]
fn a_fill_the_stage_refuses_half_way_is_taken_back() {
    let mut text = golden("v26_futures_legs.weir-ir");
    for (from, to) in [("NQZ26 1797604200000000 ", "NQZ26 1900000000000000 "),
                       ("NQH27 1805463000000000 ", "NQH27 1900000000000001 ")] {
        assert_eq!(text.matches(from).count(), 1);
        text = text.replace(from, to);
    }
    let program = Program::from_ir(&text).unwrap();
    let rows = rows();
    let fill = fill_row(&program, &rows);
    let mut s = after(&program, &rows, fill);
    let late = 1_890_000_000_000_000.0;
    publish(&mut s, rows[fill].0);
    let mut clean = s.clone();
    let before = state(&s);
    let mut out = vec![0.0; program.outputs().len()];
    for _ in 0..2 {
        assert_eq!(s.update_chain(late, &rows[fill].1, &mut out),
                   Err(TickError::Chain { row: None, t: late, reason: ChainRefusal::NoSession { after: late } }));
        assert_eq!(state(&s), before, "a refused row changed the state");
    }
    assert_same_future(&mut s, &mut clean, &rows[fill..]);
}
