//! Tests of the public API: rejected calls change nothing (D4, D5), and the
//! two schedules agree bit for bit.

use super::{LoadError, Program, Stream, TickError};

/// `{"s": rolling_sum(x, "10us"), "m": ema(x, 3), "z": x - lag(x, 1)}` over
/// `(x: Price, t: Time)`, as the Python compiler writes it.
const WINDOWS: &str = "weir-ir 4\ninputs 2\nnodes 6\ninput 0 1 0.0\ninput 0 1 1.0\ntrsum 2 0 1 1 10.0\n\
                       ema 1 0 1 3.0\nlag 1 0 1 1.0\nsub 2 0 4 0\noutputs 3 2 3 5\n";

fn program() -> Program {
    Program::from_ir(WINDOWS).unwrap().with_time_inputs(&[1]).unwrap()
}

/// The full state of a stream, including every kernel's buffers.
fn state(s: &Stream) -> String {
    format!("{s:?}")
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// A few accepted ticks, so the state is not the initial one.
fn warmed() -> Stream {
    let mut s = program().stream();
    for (x, t) in [(1.0, 0.0), (2.5, 3.0), (f64::NAN, 3.0), (-4.0, 8.0)] {
        s.update(&[x, t]).unwrap();
    }
    s
}

/// `bad` must fail with `expected` and leave the stream exactly as it was:
/// same state, and the same outputs afterwards as a stream that never saw it.
fn assert_rejected(bad: impl FnOnce(&mut Stream) -> Result<(), TickError>, expected: TickError) {
    let mut s = warmed();
    let before = state(&s);
    assert_eq!(bad(&mut s), Err(expected));
    assert_eq!(state(&s), before);
    let mut fresh = warmed();
    let mut a = [0.0; 3];
    let mut b = [0.0; 3];
    for (x, t) in [(3.0, 9.0), (5.0, 15.0), (6.0, 30.0)] {
        s.update_into(&[x, t], &mut a).unwrap();
        fresh.update_into(&[x, t], &mut b).unwrap();
        assert_eq!(bits(&a), bits(&b));
    }
    assert_eq!(s.ticks(), fresh.ticks());
}

#[test]
fn wrong_input_counts_leave_the_state_unchanged() {
    for n in [0, 1, 3] {
        let row = vec![1.0; n];
        let e = TickError::InputCount { expected: 2, got: n };
        assert_rejected(|s| s.update(&row).map(|_| ()), e.clone());
        assert_rejected(|s| s.update_into(&row, &mut [0.0; 3]), e.clone());
        let cols: Vec<&[f64]> = vec![&[1.0, 2.0]; n];
        assert_rejected(|s| s.warmup(&cols), e.clone());
        assert_rejected(|s| s.warmup_into(&cols, &mut [0.0; 6]), e);
    }
    assert_rejected(|s| s.update_into(&[1.0, 9.0], &mut [0.0; 2]), TickError::OutputCount { expected: 3, got: 2 });
    assert_rejected(|s| s.warmup_into(&[&[1.0], &[9.0]], &mut [0.0; 2]), TickError::OutputCount { expected: 3, got: 2 });
    assert_rejected(|s| s.warmup(&[&[1.0, 2.0], &[9.0]]), TickError::ColumnLength { input: 1, expected: 2, got: 1 });
}

#[test]
fn backwards_timestamps_leave_the_state_unchanged() {
    let back = |got, row| TickError::TimeWentBack { input: 1, row, last: 8.0, got };
    assert_rejected(|s| s.update(&[1.0, 7.0]).map(|_| ()), back(7.0, None));
    assert_rejected(|s| s.update(&[1.0, f64::NEG_INFINITY]).map(|_| ()), back(f64::NEG_INFINITY, None));
    assert_rejected(|s| s.update_into(&[1.0, 7.999], &mut [0.0; 3]), back(7.999, None));
    assert_rejected(|s| s.update(&[1.0, f64::NAN]).map(|_| ()), TickError::TimeIsNan { input: 1, row: None });
    // history: row 0 is compared with the last tick, later rows with the row before
    assert_rejected(|s| s.warmup(&[&[1.0, 2.0], &[7.0, 9.0]]), back(7.0, Some(0)));
    assert_rejected(
        |s| s.warmup_into(&[&[1.0, 2.0, 3.0], &[8.0, 12.0, 11.0]], &mut [0.0; 9]),
        TickError::TimeWentBack { input: 1, row: Some(2), last: 12.0, got: 11.0 },
    );
    assert_rejected(|s| s.warmup(&[&[1.0, 2.0], &[9.0, f64::NAN]]), TickError::TimeIsNan { input: 1, row: Some(1) });
}

#[test]
fn equal_timestamps_and_nan_values_are_accepted() {
    let mut s = warmed();
    assert!(s.update(&[1.0, 8.0]).is_ok());
    assert!(s.update(&[f64::NAN, 8.0]).is_ok());
    assert!(s.warmup(&[&[1.0, 2.0], &[8.0, 8.0]]).is_ok());
    assert_eq!(s.ticks(), 8);
    // a later tick is checked against the end of the history
    assert!(matches!(s.update(&[1.0, 7.0]), Err(TickError::TimeWentBack { last: 8.0, .. })));
}

#[test]
fn without_time_inputs_any_timestamp_goes() {
    let mut s = Program::from_ir(WINDOWS).unwrap().stream();
    assert!(s.update(&[1.0, 8.0]).is_ok());
    assert!(s.update(&[1.0, 7.0]).is_ok());
}

#[test]
fn backtest_equals_the_stream_bit_for_bit() {
    let x = [1.0, 2.5, f64::NAN, -4.0, 3.0, 5.0, 6.0, 1e300, -0.0];
    let t = [0.0, 3.0, 3.0, 8.0, 9.0, 15.0, 30.0, 31.0, 31.0];
    let p = program();
    let mut batch = vec![0.0; 3 * x.len()];
    assert_eq!(p.backtest(&[&x, &t], &mut batch).unwrap().count, 0);
    let mut live = vec![0.0; 3 * x.len()];
    let mut s = p.stream();
    let mut row = [0.0; 3];
    for i in 0..x.len() {
        s.update_into(&[x[i], t[i]], &mut row).unwrap();
        for j in 0..3 {
            live[j * x.len() + i] = row[j];
        }
    }
    assert_eq!(bits(&batch), bits(&live));
    let mut warm = vec![0.0; 3 * x.len()];
    p.stream().warmup_into(&[&x, &t], &mut warm).unwrap();
    assert_eq!(bits(&batch), bits(&warm));
    assert_eq!(p.stream().update(&[x[0], t[0]]).unwrap().to_bits(), batch[0].to_bits());
    // a backtest checks its timestamps too
    let back = [0.0, 3.0, 2.0, 8.0, 9.0, 15.0, 30.0, 31.0, 31.0];
    assert_eq!(
        p.backtest(&[&x, &back], &mut batch),
        Err(TickError::TimeWentBack { input: 1, row: Some(2), last: 3.0, got: 2.0 })
    );
}

#[test]
fn clones_are_independent() {
    let mut a = warmed();
    let mut b = a.clone();
    assert_eq!(a.update(&[2.0, 9.0]).unwrap().to_bits(), b.update(&[2.0, 9.0]).unwrap().to_bits());
    a.update(&[3.0, 10.0]).unwrap();
    assert_ne!(state(&a), state(&b));
}

#[test]
fn program_metadata() {
    let p = program();
    assert_eq!(p.ir_version(), 4);
    let names: Vec<_> = p.inputs().iter().map(|i| (i.name(), i.unit(), i.is_time())).collect();
    assert_eq!(names, [("x0", "", false), ("x1", "", true)]);
    assert_eq!(p.outputs().len(), 3);
    assert_eq!(p.input_index("x1"), Some(1));
    assert_eq!(p.output_index("y2"), Some(2));
    assert_eq!(p.input_index("close"), None);
    assert!(matches!(p.with_time_inputs(&[2]), Err(LoadError::NoSuchInput { index: 2, inputs: 2 })));
    fn send_sync<T: Send + Sync>() {}
    send_sync::<Program>();
    fn send<T: Send>() {}
    send::<Stream>();
}

#[test]
fn load_errors() {
    match Program::from_ir("weir-ir 99\ninputs 0\n") {
        Err(e @ LoadError::UnsupportedVersion { found: 99, min: 1, max: 5 }) => {
            assert_eq!(e.to_string(), "unsupported IR version 99: this engine reads IR 1 to 5")
        }
        other => panic!("{other:?}"),
    }
    match Program::from_ir(&WINDOWS.replace("ema 1 0 1 3.0", "ema 1 7 1 3.0")) {
        Err(e @ LoadError::Parse { line: 7, .. }) => assert!(e.to_string().starts_with("line 7: argument %7")),
        other => panic!("{other:?}"),
    }
    assert!(matches!(Program::from_ir(""), Err(LoadError::Parse { line: 0, .. })));
    assert!(matches!(Program::from_ir("hello"), Err(LoadError::Parse { line: 1, .. })));
    assert!(matches!(Program::load("/nonexistent/weir.ir"), Err(LoadError::Io(_))));
}
