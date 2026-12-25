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
        Err(e @ LoadError::UnsupportedVersion { found: 99, min: 1, max: 31, writer: None }) => {
            assert_eq!(e.to_string(), "unsupported IR version 99: this engine reads IR 1 to 31; upgrade weir-signals")
        }
        other => panic!("{other:?}"),
    }
    // IR 28 and 29 belong to designs this engine doesn't have yet
    match Program::from_ir("weir-ir 29\ninputs 0\n") {
        Err(e @ LoadError::UnsupportedVersion { .. }) => assert_eq!(
            e.to_string(),
            "unsupported IR version 29: this engine reads IR 1 to 31 except 28 and 29, which are reserved for \
             designs this engine doesn't have yet"
        ),
        other => panic!("{other:?}"),
    }
    assert!(!Program::reads_ir_version(28) && !Program::reads_ir_version(29) && Program::reads_ir_version(30));
    assert!(Program::reads_ir_version(31));
    // IR 18 is adjusted prices (design 0020, phase 2)
    assert!(Program::reads_ir_version(18));
    assert!(Program::from_ir("weir-ir 18\nsignal one\noutput 0 value Ratio\ninputs 0\nnodes 1\nconst 0 1 1.0\noutput 0\n").is_ok());
    assert!(Program::reads_ir_version(17));
    match Program::from_ir(&WINDOWS.replace("ema 1 0 1 3.0", "ema 1 7 1 3.0")) {
        Err(e @ LoadError::Parse { line: 7, .. }) => assert!(e.to_string().starts_with("line 7: argument %7")),
        other => panic!("{other:?}"),
    }
    assert!(matches!(Program::from_ir(""), Err(LoadError::Parse { line: 0, .. })));
    assert!(matches!(Program::from_ir("hello"), Err(LoadError::Parse { line: 1, .. })));
    assert!(matches!(Program::load("/nonexistent/weir.ir"), Err(LoadError::Io(_))));
}

/// A panel program (IR 6, design 0004) loads, and on one instrument is a
/// cross-section of one lane, always present.
#[test]
fn panel_programs_run_on_one_instrument() {
    // {"z": cs_zscore(lag(x, 1), by=s), "r": cs_rank(cs_zscore(...))} over (x, s)
    let ir = "weir-ir 6\ninputs 2\nlanes 1\nnodes 6\ninput 0 1 0.0\ninput 0 1 1.0\nconst 0 1 nan\n\
              lag 1 0 1 1.0\ncs_zscore 3 3 1 2 1 1.0\ncs_rank 3 0 1 2 1 0.0\noutputs 2 4 5\n";
    let p = Program::from_ir(ir).unwrap();
    assert!(p.is_panel());
    let mut s = p.stream();
    let mut out = [0.0; 2];
    for (x, g) in [(1.0, 0.0), (2.0, 0.0), (f64::NAN, 0.0), (3.0, f64::NAN)] {
        s.update_into(&[x, g], &mut out).unwrap();
        // a z-score of one value is NaN; a rank of one present, non-NaN value with a group is 1
        assert!(out[0].is_nan());
        assert_eq!(out[1].to_bits(), if x.is_nan() || g.is_nan() { f64::NAN.to_bits() } else { 1.0f64.to_bits() });
    }
    assert!(!Program::from_ir(WINDOWS).unwrap().is_panel());
}

/// Kernels of every kind, as the Python compiler writes them: rolling std/var
/// (window 7 and 2), a rolling mean longer than a block and a rolling max one
/// tick longer, ema, cumsum, ffill, conditions, a pure scan and a scan whose
/// body keeps state (`barssince`, `rcount`), and time windows.
pub(crate) const RICH: &str = "weir-ir 4\n\
inputs 3\n\
nodes 28\n\
input 0 1 0.0\n\
rstd 1 0 1 7.0\n\
input 0 1 1.0\n\
rvar 1 2 1 2.0\n\
rmean 1 2 1 1000.0\n\
rsum 1 0 1 3.0\n\
add 2 4 5 0\n\
rmax 1 0 1 1025.0\n\
ema 1 0 1 5.0\n\
cumsum 1 2 0\n\
add 2 8 9 0\n\
ffill 1 0 0\n\
add 2 10 11 0\n\
gt 2 0 2 0\n\
rcount 1 13 1 4.0\n\
lt 2 0 2 0\n\
barssince 1 15 0\n\
add 2 14 16 0\n\
const 0 1 1.0\n\
add 2 0 18 0\n\
sub 2 0 1 0\n\
scan 3 19 20 0 1 0.0\n\
{\n\
  input 0 1 0.0\n\
  input 0 1 1.0\n\
  input 0 1 2.0\n\
  input 0 1 3.0\n\
  gt 2 3 0 0\n\
  max2 2 0 2 0\n\
  min2 2 0 1 0\n\
  where 3 4 5 6 0\n\
  yield 1 7\n\
}\n\
scan 2 2 0 2 0.0 0.0\n\
{\n\
  input 0 1 0.0\n\
  input 0 1 1.0\n\
  input 0 1 2.0\n\
  input 0 1 3.0\n\
  gt 2 0 3 0\n\
  barssince 1 4 0\n\
  const 0 1 2.0\n\
  gt 2 5 6 0\n\
  where 3 7 3 0 0\n\
  gt 2 2 0 0\n\
  rcount 1 9 1 5.0\n\
  add 2 1 10 0\n\
  yield 2 8 11\n\
}\n\
slot 1 22 1 1.0\n\
input 0 1 2.0\n\
trstd 2 0 24 1 3.0\n\
tema 2 2 24 1 2.0\n\
add 2 25 26 0\n\
outputs 10 1 3 6 7 12 17 21 22 23 27\n";

/// Fixed point on a 0.25 tick: overflow is counted per row, so its first row
/// must not depend on the blocks.
pub(crate) const TICKED: &str = "weir-ir 5\ninputs 2\nnodes 8\ninput 0 1 0.0\nirsum 1 0 1 3.0\nt2p 1 1 2 1 4\n\
                      input 0 1 1.0\nicumsum 1 3 0\nt2p 1 4 2 1 4\nisub 2 0 3 0\nt2p 1 6 2 1 4\noutputs 3 2 5 7\n";

/// Deterministic test data: `n` columns of `t` values with NaNs, infinities and
/// (for `ticked`) whole tick counts, some near 2^53 so sums overflow.
fn columns(n: usize, t: usize, seed: u64, ticked: bool) -> Vec<Vec<f64>> {
    let mut s = seed | 1;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    (0..n)
        .map(|j| {
            let mut clock = 0.0;
            (0..t)
                .map(|_| {
                    let r = next();
                    let u = (r >> 11) as f64 / (1u64 << 53) as f64;
                    if j == n - 1 && !ticked {
                        clock += (r % 3) as f64; // the timestamp column: never goes back
                        return clock;
                    }
                    match r % 100 {
                        // NaNs of both signs, some with a payload: every output NaN must still be one NaN (LUC-137)
                        0 => f64::NAN,
                        1 => -f64::NAN,
                        2 => f64::from_bits(0x7ff8_0000_0000_0001),
                        3 => f64::from_bits(0xfff8_0000_dead_beef),
                        4 if !ticked => f64::INFINITY,
                        5 if ticked => (1i64 << 52) as f64,
                        _ if ticked => ((r >> 40) % 2001) as f64 - 1000.0,
                        _ => (u - 0.5) * 10.0,
                    }
                })
                .collect()
        })
        .collect()
}

/// Feed the rows one by one to a fresh stream.
fn streamed(p: &Program, cols: &[Vec<f64>], t: usize) -> (Vec<f64>, u64) {
    let k = p.outputs().len();
    let mut out = vec![0.0; k * t];
    let mut s = p.stream();
    let mut row_in = vec![0.0; cols.len()];
    let mut row_out = vec![0.0; k];
    for i in 0..t {
        for (r, c) in row_in.iter_mut().zip(cols) {
            *r = c[i];
        }
        s.update_into(&row_in, &mut row_out).unwrap();
        for j in 0..k {
            out[j * t + i] = row_out[j];
        }
    }
    (out, s.overflowed())
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn backtest_blocks_carry_state_bit_for_bit() {
    use crate::batch::{run_blocked, BLOCK};
    for (ir, ticked) in [(RICH, false), (TICKED, true)] {
        let p = Program::from_ir(ir).unwrap();
        let n = p.inputs().len();
        // lengths around the block size: one short, exact, one over, two blocks and a bit
        for (seed, t) in [BLOCK - 1, BLOCK, BLOCK + 1, 2 * BLOCK + 3].into_iter().enumerate() {
            let cols = columns(n, t, 7 + seed as u64, ticked);
            let refs: Vec<&[f64]> = cols.iter().map(|c| &c[..]).collect();
            let (live, live_over) = streamed(&p, &cols, t);
            let mut out = vec![0.0; p.outputs().len() * t];
            let over = p.backtest(&refs, &mut out).unwrap();
            assert_eq!(bits(&out), bits(&live), "t = {t}");
            assert_eq!(over.count, live_over, "t = {t}");
            if ticked {
                assert!(over.count > 0, "the ticked data should overflow");
            }
            // any block size gives the same bits and the same first overflow row
            let whole = run_blocked(&p.inner.ir, &refs, t, &mut out, t);
            for block in [1, 2, 3, 7, 64, BLOCK + 1] {
                let o = run_blocked(&p.inner.ir, &refs, t, &mut out, block);
                assert_eq!(bits(&out), bits(&live), "t = {t}, block = {block}");
                assert_eq!(o, whole, "t = {t}, block = {block}");
            }
        }
    }
}

/// `rolling_sum(x, "10us") / lag(x, 1)` over `(x: Price, t: Time)`, as `signal.save()` writes it.
const SAVED: &str = "weir-ir 7\nwriter weir-signals 0.1.0\nsignal s\ninput 0 x Price\ninput 1 t Time time\n\
                     output 0 value Ratio\ninputs 2\nnodes 5\ninput 0 1 0.0\ninput 0 1 1.0\ntrsum 2 0 1 1 10.0\n\
                     lag 1 0 1 1.0\ndiv 2 2 3 0\noutput 4\n";

#[test]
fn ir7_declares_inputs_outputs_and_timestamps() {
    let p = Program::from_ir(SAVED).unwrap();
    assert_eq!((p.ir_version(), p.name(), p.writer()), (7, Some("s"), Some("weir-signals 0.1.0")));
    assert_eq!(p.input_index("t"), Some(1));
    assert_eq!(p.output_index("value"), Some(0));
    assert!(p.inputs()[1].is_time() && !p.inputs()[0].is_time());
    let mut s = p.stream();
    s.update(&[1.0, 5.0]).unwrap();
    assert_eq!(s.update(&[1.0, 4.0]), Err(TickError::TimeWentBack { input: 1, row: None, last: 5.0, got: 4.0 }));
    // with_time_inputs still replaces the marks
    let mut s = p.with_time_inputs(&[]).unwrap().stream();
    s.update(&[1.0, 5.0]).unwrap();
    s.update(&[1.0, 4.0]).unwrap();
    // a tick declaration
    let ticked = SAVED.replace("input 0 x Price", "input 0 x Price tick=1/100");
    assert_eq!(Program::from_ir(&ticked).unwrap().inputs()[0].tick(), Some((1, 100)));
}

#[test]
fn fingerprint_ignores_writer_signal_comments_and_spacing() {
    let base = Program::from_ir(SAVED).unwrap().fingerprint();
    for same in [
        SAVED.replace("writer weir-signals 0.1.0", "writer weir-signals 9.9.9"),
        SAVED.replace("signal s\n", "signal renamed\n# a comment\n\n"),
        SAVED.replace("div 2 2 3 0", "div  2 2\t3 0  "),
        SAVED.replace("weir-ir 7\n", "# saved by hand\nweir-ir 7\n"),
    ] {
        assert_eq!(Program::from_ir(&same).unwrap().fingerprint(), base, "{same}");
    }
    for different in [
        SAVED.replace("lag 1 0 1 1.0", "lag 1 0 1 2.0"),
        SAVED.replace("input 0 x Price", "input 0 close Price"),
        SAVED.replace("output 0 value Ratio", "output 0 value Price"),
        SAVED.replace("input 1 t Time time", "input 1 t Time"),
    ] {
        assert_ne!(Program::from_ir(&different).unwrap().fingerprint(), base, "{different}");
    }
}

#[test]
fn ir7_declaration_errors() {
    let parse_line = |text: &str| match Program::from_ir(text) {
        Err(LoadError::Parse { line, message }) => (line, message),
        other => panic!("{text}: {other:?}"),
    };
    for (bad, line, needle) in [
        (SAVED.replace("input 1 t Time time", "input 2 t Time time"), 5, "declare them in order"),
        (SAVED.replace("input 1 t Time time", "input 1 x Time time"), 5, "declared twice"),
        (SAVED.replace("input 1 t Time time", "input 1 t Time sometimes"), 5, "unknown input flag"),
        (SAVED.replace("input 1 t Time time", "input 1 t Time time tick=1/100"), 5, "can't have a tick"),
        (SAVED.replace("input 0 x Price", "input 0 x Price tick=0/1"), 4, "positive tick"),
        (SAVED.replace("input 1 t Time time\n", ""), 6, "declares 1 `input` lines"),
        (SAVED.replace("output 0 value Ratio\n", ""), 13, "declares 0 `output` lines"),
        (SAVED.replace("output 0 value Ratio", "output 0 value"), 6, "missing output unit"),
        (SAVED.replace("signal s", "signal s t"), 3, "one `signal <name>` line"),
        (SAVED.replace("signal s", "nodes 3"), 3, "unexpected `nodes` before `inputs`"),
        (SAVED.replace("weir-ir 7", "weir-ir 6"), 2, "need IR 7"),
        (format!("{SAVED}output 4\n"), 15, "unexpected line after the output line"),
    ] {
        let (l, message) = parse_line(&bad);
        assert_eq!(l, line, "{bad}: {message}");
        assert!(message.contains(needle), "{message}");
    }
}

/// IR 24 (LUC-119): `x * hour(t, Test/Zone)`, the field's column declared as input 2 and computed from a zone at
/// UTC-5 until 1e12 µs, UTC-4 after.
const CALENDAR: &str = "weir-ir 24\nsignal s\ninput 0 x Ratio\ninput 1 t Time time\n\
                        input 2 hour(t,_Test/Zone) Ratio\noutput 0 out0 Ratio\nlabel 0 scaled\n\
                        zone 0 Test/Zone 0 100000000000000 2\noffset 0 -18000000000\n\
                        offset 1000000000000 -14400000000\nderived 2 hour 1 zone 0\n\
                        inputs 3\nnodes 3\ninput 0 1 0.0\ninput 0 1 2.0\nmul 2 0 1 0\noutput 2\n";

#[test]
fn ir24_computes_calendar_fields() {
    let p = Program::from_ir(CALENDAR).unwrap();
    assert_eq!(p.ir_version(), 24);
    assert_eq!(p.inputs().len(), 2); // the field is computed, not fed
    assert_eq!(p.output_index("scaled"), Some(0));
    // the fingerprint is the in-process text's, where the field is an input Python feeds
    let in_process = "weir-ir 7\ninput 0 x Ratio\ninput 1 t Time time\ninput 2 hour(t,_Test/Zone) Ratio\n\
                      output 0 out0 Ratio\ninputs 3\nnodes 3\ninput 0 1 0.0\ninput 0 1 2.0\nmul 2 0 1 0\noutput 2\n";
    let fed = Program::from_ir(in_process).unwrap();
    assert_eq!(p.fingerprint(), fed.fingerprint());
    // 1970-01-01 14:00 UTC is 09:00 local (UTC-5); 1e12 µs + 14h is 1970-01-13 03:46 UTC, 23:46 local (UTC-4)
    let t = [14.0 * 3.6e9, 1e12 + 14.0 * 3.6e9];
    let mut out = [0.0; 2];
    p.backtest(&[&[2.0, 3.0], &t], &mut out).unwrap();
    assert_eq!(out, [18.0, 69.0]);
    let mut s = p.stream();
    assert_eq!(s.update(&[2.0, t[0]]), Ok(18.0));
    assert!(matches!(s.update(&[2.0, 1e14]), Err(TickError::CalendarRange { input: 1, lo, hi, .. })
                     if lo == 0.0 && hi == 1e14));
    assert_eq!(fed.inputs().len(), 3);
    // a field that doesn't match its input's name, and a pre-24 file with the lines
    assert!(Program::from_ir(&CALENDAR.replace("derived 2 hour", "derived 2 minute")).is_err());
    assert!(Program::from_ir(&CALENDAR.replace("weir-ir 24", "weir-ir 23")).is_err());
    // a second section for one zone, even with other offsets, is refused at its line
    let twice = CALENDAR.replace("derived 2 hour 1 zone 0", "zone 1 Test/Zone 0 100000000000000 1\noffset 0 32400000000\n\
                                                          derived 2 hour 1 zone 1");
    match Program::from_ir(&twice) {
        Err(LoadError::Parse { line: 11, message }) => assert!(message.contains("repeats zone"), "{message}"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn ir24_labels_are_checked_without_calendar_fields() {
    let plain = "weir-ir 24\ninput 0 x Ratio\noutput 0 out0 Ratio\noutput 1 out1 Ratio\nlabel 0 a\n\
                 inputs 1\nnodes 2\ninput 0 1 0.0\nneg 1 0 0\noutputs 2 0 1\n";
    let p = Program::from_ir(plain).unwrap();
    assert_eq!((p.outputs()[0].name(), p.outputs()[1].name()), ("a", "out1"));
    for (bad, line, what) in [("label 0 a\nlabel 7 zzz", 6, "isn't declared"), ("label 0 out1", 5, "another output"),
                              ("label 0 a\nlabel 0 b", 6, "once per output")] {
        match Program::from_ir(&plain.replace("label 0 a", bad)) {
            Err(LoadError::Parse { line: l, message }) => {
                assert_eq!(l, line, "{bad}: {message}");
                assert!(message.contains(what), "{bad}: {message}");
            }
            other => panic!("{bad}: {other:?}"),
        }
    }
}

#[test]
fn derived_lines_need_python() {
    let text = SAVED.replace("output 0 value Ratio", "derived hour America/New_York 1\noutput 0 value Ratio");
    match Program::from_ir(&text) {
        Err(e @ LoadError::NeedsPython { line: 6, .. }) => {
            assert!(matches!(&e, LoadError::NeedsPython { feature, .. } if feature == "hour"));
            assert!(e.to_string().contains("calendar field `hour`"), "{e}");
        }
        other => panic!("{other:?}"),
    }
}

/// LUC-137: `a + b` where `a` and `b` are NaNs of opposite signs. Which one an
/// addition returns is the hardware's (and the compiler's: the column
/// schedule's vectorised loop may swap the operands), so every output NaN is
/// written as the positive quiet NaN, in both schedules, whatever the
/// operands' signs and payloads.
#[test]
fn every_output_nan_is_one_nan_in_both_schedules() {
    // `{a + b, -(a + b), a * b, a}` over `(a, b)`
    const IR: &str = "weir-ir 4\ninputs 2\nnodes 5\ninput 0 1 0.0\ninput 0 1 1.0\nadd 2 0 1 0\nneg 1 2 0\n\
                      mul 2 0 1 0\noutputs 4 2 3 4 0\n";
    let p = Program::from_ir(IR).unwrap();
    let nans = [f64::NAN, -f64::NAN, f64::from_bits(0x7ff8_0000_0000_0001), f64::from_bits(0xfff4_0000_0000_0001)];
    let t = 4096; // several blocks, long enough for the vectorised loops
    let a: Vec<f64> = (0..t).map(|i| if i % 5 == 4 { i as f64 } else { nans[i % 4] }).collect();
    let b: Vec<f64> = (0..t).map(|i| if i % 7 == 6 { 1.0 } else { nans[(i + 1) % 4] }).collect();
    let mut out = vec![0.0; 4 * t];
    p.backtest(&[&a, &b], &mut out).unwrap();
    let (live, _) = streamed(&p, &[a.clone(), b.clone()], t);
    assert_eq!(bits(&out), bits(&live));
    let mut fed = vec![0.0; 4 * t];
    p.stream().warmup_into(&[&a, &b], &mut fed).unwrap();
    assert_eq!(bits(&out), bits(&fed));
    for (i, &x) in out.iter().enumerate() {
        assert!(!x.is_nan() || x.to_bits() == crate::OUTPUT_NAN, "output {i}: {:#x}", x.to_bits());
    }
    assert!(out.iter().filter(|x| x.is_nan()).count() > t, "most outputs should be NaN");
    assert!(out.iter().any(|x| !x.is_nan()), "some outputs should be numbers");
}
