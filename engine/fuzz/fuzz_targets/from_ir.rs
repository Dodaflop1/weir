//! `Program::from_bytes` / `from_ir` on any bytes, UTF-8 or not: a program or
//! a `LoadError`, never a panic. A program that loads then runs a few ticks.
//!
//! The bytes are also spliced into a program with timeframes (IR 12) as its
//! calendar table, after `calendar 0 `, so the fuzzer reaches the table
//! parser's checks (sorted, non-overlapping, within 2^53, parts inside their
//! buckets, the canonical form) without having to find the rest of a valid
//! file first; a table that loads is then walked by a stream.
#![no_main]

use libfuzzer_sys::fuzz_target;
use weir_signals::Program;

fuzz_target!(|data: &[u8]| {
    table(data);
    let loaded = Program::from_bytes(data);
    if let Ok(text) = std::str::from_utf8(data) {
        assert_eq!(Program::from_ir(text).is_ok(), loaded.is_ok());
    }
    let Ok(program) = loaded else { return };
    let _ = program.fingerprint();
    let (n, k) = (program.inputs().len(), program.outputs().len());
    if n > 256 || k > 256 {
        return;
    }
    let mut stream = program.stream();
    let mut out = vec![0.0; k];
    for i in 0..8 {
        let row: Vec<f64> = (0..n).map(|c| if program.inputs()[c].is_time() { i as f64 } else { [f64::NAN, 1.0, -0.0, 1e300][i % 4] }).collect();
        let _ = stream.update_into(&row, &mut out);
    }
    let mut panel = program.panel_stream();
    let values = vec![1.0; 2 * n];
    let _ = panel.update(&values, &[true, false], &mut vec![0.0; 2 * k]);
});

/// A program whose calendar table the fuzzer writes (`@`): a completed and a
/// so-far accessor on it, a gated rolling mean, and `fresh` (whose second
/// cursor finds the bucket after each completed one).
const TEMPLATE: &str = "weir-ir 13\ninput 0 t Time time\ninput 1 x Ratio\noutput 0 y Ratio\noutput 1 s Ratio\n\
                        output 2 f Bool\ninputs 2\ncalendar 0 @\nnodes 7\ninput 0 1 0.0\ninput 0 1 1.0\n\
                        tf 2 1 0 6 1.0 0.0 0.0 0.0 1.0 0.0\ntf 2 0 0 6 6.0 0.0 0.0 0.0 1.0 0.0\n\
                        rmean 1 2 1 3.0 on 3\ntf 2 1 0 6 2.0 1.0 0.0 0.0 1.0 0.0\ntf 2 0 0 6 7.0 0.0 0.0 0.0 1.0 0.0\n\
                        outputs 3 4 5 6\n";

fn table(data: &[u8]) {
    let Ok(text) = std::str::from_utf8(data) else { return };
    if text.len() > 4096 {
        return;
    }
    let Ok(program) = Program::from_ir(&TEMPLATE.replace('@', text)) else { return };
    let mut stream = program.stream();
    let mut out = [0.0; 3];
    // timestamps from -4 to 3000 in steps of 1 to 4: a table the fuzzer writes holds small numbers
    let mut t = -4.0;
    for i in 0..512u32 {
        t += f64::from(1 + i % 4);
        let _ = stream.update_into(&[t, f64::from(i)], &mut out);
    }
}
