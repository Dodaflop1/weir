//! Loading never panics (design 0006, §4.2 and §6): truncated, corrupted and
//! random files give a `LoadError`, and any file that does load runs without
//! panicking. Deterministic and dependency-free, so it runs on every
//! `cargo test`; the `cargo fuzz` targets of phase 3 search further.

use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

use weir_signals::{LoadError, Program};

fn golden_files() -> Vec<(String, Vec<u8>)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("tests").join("golden");
    let mut v: Vec<(String, Vec<u8>)> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "weir-ir"))
        .map(|p| (p.file_name().unwrap().to_string_lossy().into_owned(), fs::read(&p).unwrap()))
        .collect();
    v.sort();
    assert!(v.len() >= 10);
    v
}

/// xorshift64*: deterministic random numbers without a dependency.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn value(&mut self) -> f64 {
        match self.below(10) {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            3 => f64::from_bits(self.next()),
            4 => 0.0,
            _ => (self.next() % 2_000_000) as f64 / 1000.0 - 1000.0,
        }
    }
}

/// Load `bytes`; if that succeeds, run the program a little through both
/// schedules. Panics (fails the test) only if the engine panics.
fn exercise(bytes: &[u8], what: &str, rng: &mut Rng) -> Result<(), LoadError> {
    let seed = rng.next();
    let res = catch_unwind(AssertUnwindSafe(|| {
        let program = Program::from_bytes(bytes)?;
        let mut rng = Rng(seed | 1);
        let (n, k) = (program.inputs().len(), program.outputs().len());
        if n > 64 {
            return Ok(()); // a corrupted input count: nothing more to learn from running it
        }
        let t = 12;
        let cols: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let mut c: Vec<f64> = (0..t).map(|_| rng.value()).collect();
                if program.inputs()[i].is_time() {
                    c = (0..t).map(|r| r as f64 * 1e6).collect();
                }
                c
            })
            .collect();
        let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        let mut out = vec![0.0; t * k.max(1)];
        let _ = program.backtest(&refs, &mut out[..t * k]);
        let mut stream = program.stream();
        let mut row_out = vec![0.0; k];
        for r in 0..t {
            let row: Vec<f64> = cols.iter().map(|c| c[r]).collect();
            let _ = stream.update_into(&row, &mut row_out);
            let _ = stream.update(&row[..n.saturating_sub(r % 2)]); // also wrong input counts
        }
        // as a panel: lanes listing and delisting at random, wrong shapes now and then
        let lanes = 1 + rng.below(5);
        let pcols: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..lanes * t).map(|c| if program.inputs()[i].is_time() { (c % t) as f64 } else { rng.value() })
                .collect())
            .collect();
        let presence: Vec<bool> = (0..lanes * t).map(|_| rng.below(3) > 0).collect();
        let refs: Vec<&[f64]> = pcols.iter().map(Vec::as_slice).collect();
        let mut pout = vec![0.0; lanes * t * k];
        let _ = program.backtest_panel(&refs, &presence, lanes, t, &mut pout);
        let _ = program.backtest_panel(&refs, &presence[1..], lanes, t, &mut pout);
        let mut panel = program.panel_stream();
        for r in 0..t {
            let live = 1 + r * lanes / t;
            let values: Vec<f64> = (0..live).flat_map(|l| pcols.iter().map(move |c| c[l * t + r])).collect();
            let mask: Vec<bool> = (0..live).map(|l| presence[l * t + r]).collect();
            let _ = panel.update(&values, &mask, &mut vec![0.0; live * k]);
            let _ = panel.update(&values[..values.len().saturating_sub(r % 2)], &mask, &mut vec![0.0; live * k]);
        }
        Ok(())
    }));
    match res {
        Ok(r) => r,
        Err(_) => panic!("the engine panicked on {what}: {:?}", String::from_utf8_lossy(bytes)),
    }
}

#[test]
fn truncated_files_are_load_errors() {
    let mut rng = Rng(1);
    for (name, bytes) in golden_files() {
        let full_ok = exercise(&bytes, &name, &mut rng).is_ok();
        for cut in 0..bytes.len() {
            let r = exercise(&bytes[..cut], &format!("{name} cut at {cut}"), &mut rng);
            // only a cut inside the final newline (or the trailing blank) can still load
            if r.is_ok() {
                assert!(full_ok && bytes[cut..].iter().all(|b| b.is_ascii_whitespace() || b.is_ascii_digit()),
                        "{name} cut at {cut} loaded");
            }
        }
    }
}

#[test]
fn every_single_byte_corruption_is_survived() {
    let mut rng = Rng(2);
    let mut refused = 0usize;
    let mut total = 0usize;
    for (name, bytes) in golden_files() {
        for i in 0..bytes.len() {
            for b in [0x00, b' ', b'\n', b'9', b'-', b'x', b'{', 0xff, bytes[i] ^ 0x01, bytes[i].wrapping_add(1)] {
                if b == bytes[i] {
                    continue;
                }
                let mut m = bytes.clone();
                m[i] = b;
                total += 1;
                refused += exercise(&m, &format!("{name} byte {i} = {b:#04x}"), &mut rng).is_err() as usize;
            }
        }
        // deletions and duplications of each line
        let text = String::from_utf8(bytes.clone()).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        for i in 0..lines.len() {
            let mut del = lines.clone();
            del.remove(i);
            exercise(del.join("\n").as_bytes(), &format!("{name} without line {i}"), &mut rng).ok();
            let mut dup = lines.clone();
            dup.insert(i, lines[i]);
            exercise(dup.join("\n").as_bytes(), &format!("{name} with line {i} twice"), &mut rng).ok();
        }
    }
    // most corruptions are caught as errors (the rest change a number or a name)
    assert!(refused * 2 > total, "{refused} of {total} refused");
}

#[test]
fn random_bytes_and_token_soup_are_survived() {
    let mut rng = Rng(3);
    for _ in 0..3000 {
        let len = rng.below(200);
        let bytes: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
        exercise(&bytes, "random bytes", &mut rng).ok();
    }
    // plausible-looking files: a header, then lines of IR words and numbers
    const WORDS: [&str; 40] = [
        "weir-ir", "inputs", "nodes", "input", "output", "outputs", "const", "add", "div", "lag", "rmean", "rstd",
        "rmin", "ema", "scan", "{", "}", "yield", "slot", "where", "trsum", "tema", "broker", "iadd", "imul",
        "irsum", "t2p", "p2t", "lanes", "cs_rank", "signal", "writer", "derived", "time", "tick=1/100", "Price",
        "nan", "-1", "1e308", "18446744073709551616",
    ];
    for _ in 0..20_000 {
        let mut text = format!("weir-ir {}\n", 1 + rng.below(8));
        for _ in 0..rng.below(14) {
            for _ in 0..1 + rng.below(7) {
                if rng.below(2) == 0 {
                    text.push_str(WORDS[rng.below(WORDS.len())]);
                } else {
                    text.push_str(&rng.below(5).to_string());
                }
                text.push(' ');
            }
            text.push('\n');
        }
        exercise(text.as_bytes(), "token soup", &mut rng).ok();
    }
}

#[test]
fn non_utf8_bytes_name_their_line() {
    match Program::from_bytes(b"weir-ir 7\nsignal \xff\n") {
        Err(LoadError::Parse { line: 2, message }) => assert!(message.contains("UTF-8"), "{message}"),
        other => panic!("{other:?}"),
    }
}
