//! `Program::from_bytes` / `from_ir` on any bytes, UTF-8 or not: a program or
//! a `LoadError`, never a panic. A program that loads then runs a few ticks.
#![no_main]

use libfuzzer_sys::fuzz_target;
use weir_signals::Program;

fuzz_target!(|data: &[u8]| {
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
