//! Measures the Cranelift prototype against the interpreter on the benchmark
//! signals (IR dumped from `bench/bench.py` into `ir/`), and profiles where
//! the interpreter's time goes. Prints Markdown; see README.md.
//!
//!     cargo run --release            # 1M and 10M ticks
//!     cargo run --release -- quick   # 100k ticks

mod fused;
mod ir;
mod jit;

use std::hint::black_box;
use std::time::Instant;
use jit::Lowering::{Mask, Select};
use weir_engine::program::Program;

const SIGNALS: [&str; 6] = ["mean_rev", "vwap_dev", "zscore_100", "ema_cross", "ut_bot", "bands"];

// ------------------------------------------------------------------ data

struct Rng(u64);
impl Rng {
    fn u(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        (-2.0 * self.u().ln()).sqrt() * (std::f64::consts::TAU * self.u()).cos()
    }
}

/// Like `bench.py`'s data: close = 100 exp(cumsum N(0, 2e-4)), vol = lognormal(5, 1),
/// high / low a little either side of close. Column order follows each signal's inputs.
fn data(sig: &str, t: usize, nan_frac: f64) -> Vec<Vec<f64>> {
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    let (mut close, mut vol, mut high, mut low) = (vec![0.0; t], vec![0.0; t], vec![0.0; t], vec![0.0; t]);
    let mut lc = 0.0f64;
    for i in 0..t {
        lc += 2e-4 * r.normal();
        close[i] = 100.0 * lc.exp();
        vol[i] = (5.0 + r.normal()).exp();
        high[i] = close[i] * (1.0 + 5e-4 * r.u());
        low[i] = close[i] * (1.0 - 5e-4 * r.u());
    }
    let mut cols = match sig {
        "ut_bot" => vec![high, low, close],
        "zscore_100" | "ema_cross" => vec![close],
        _ => vec![close, vol],
    };
    if nan_frac > 0.0 {
        for c in &mut cols {
            for x in c.iter_mut() {
                if r.u() < nan_frac {
                    *x = f64::NAN;
                }
            }
        }
    }
    cols
}

fn same(a: &[f64], b: &[f64]) -> usize {
    // the guarantee tests' definition: bit-identical, or both NaN
    a.iter().zip(b).filter(|(x, y)| !(x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))).count()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn time<F: FnMut()>(reps: usize, mut f: F) -> f64 {
    median(
        (0..reps)
            .map(|_| {
                let s = Instant::now();
                f();
                s.elapsed().as_secs_f64()
            })
            .collect(),
    )
}

fn ir_text(sig: &str) -> String {
    std::fs::read_to_string(format!("{}/ir/{sig}.ir", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

// ------------------------------------------------------------------ runs

/// The hand-fused Rust loop for a signal, if there is one.
fn fused_batch(sig: &str, cols: &[Vec<f64>], t: usize) -> Option<Vec<f64>> {
    let mut out = vec![0.0; t];
    match sig {
        "ema_cross" => fused::ema_cross(&cols[0], &mut out),
        "zscore_100" => fused::zscore_100(&cols[0], &mut out),
        "ut_bot" => fused::ut_bot(&cols[0], &cols[1], &cols[2], &mut out),
        _ => return None,
    }
    Some(out)
}

fn interp_batch(p: &Program, cols: &[Vec<f64>], t: usize) -> Vec<f64> {
    let refs: Vec<&[f64]> = cols.iter().map(|c| c.as_slice()).collect();
    let mut out = vec![0.0; t * p.outputs.len()];
    p.batch(&refs, t, &mut out).unwrap();
    out
}

fn interp_rows(p: &Program, cols: &[Vec<f64>], t: usize) -> Vec<f64> {
    let k = p.outputs.len();
    let mut s = p.stream();
    let mut row = vec![0.0; cols.len()];
    let mut o = vec![0.0; k];
    let mut out = vec![0.0; t * k];
    for i in 0..t {
        for (r, c) in row.iter_mut().zip(cols) {
            *r = c[i];
        }
        s.update_into(&row, &mut o);
        for j in 0..k {
            out[j * t + i] = o[j];
        }
    }
    out
}

fn jit_batch(c: &jit::Compiled, cols: &[Vec<f64>], t: usize) -> Vec<f64> {
    let refs: Vec<&[f64]> = cols.iter().map(|c| c.as_slice()).collect();
    let mut out = vec![0.0; t * c.n_outputs];
    c.instance().batch(c, &refs, t, &mut out);
    out
}

fn jit_rows(c: &jit::Compiled, cols: &[Vec<f64>], t: usize) -> Vec<f64> {
    let k = c.n_outputs;
    let mut inst = c.instance();
    let mut row = vec![0.0; cols.len()];
    let mut o = vec![0.0; k];
    let mut out = vec![0.0; t * k];
    for i in 0..t {
        for (r, c) in row.iter_mut().zip(cols) {
            *r = c[i];
        }
        inst.tick(c, &row, &mut o);
        for j in 0..k {
            out[j * t + i] = o[j];
        }
    }
    out
}

fn fmt_t(s: f64) -> String {
    if s >= 1.0 {
        format!("{:.0} ms", s * 1e3)
    } else if s >= 0.01 {
        format!("{:.1} ms", s * 1e3)
    } else {
        format!("{:.2} ms", s * 1e3)
    }
}

// ------------------------------------------------------------------ sections

fn correctness() {
    println!("### Correctness (mismatches, NaN == NaN, else bit for bit)\n");
    println!("Every path against the interpreter's batch output, at 200,000 ticks, on clean data and with 3% NaN inputs.\n");
    println!("| signal | data | interp rows | JIT batch (select) | JIT rows (select) | JIT batch (mask) | JIT rows (mask) |");
    println!("|---|---|---:|---:|---:|---:|---:|");
    let t = 200_000;
    for sig in SIGNALS {
        let text = ir_text(sig);
        let p = Program::parse(&text).unwrap();
        let c = jit::compile(&ir::parse(&text), Select).unwrap();
        let m = jit::compile(&ir::parse(&text), Mask).unwrap();
        for (label, nan) in [("clean", 0.0), ("3% NaN", 0.03)] {
            let cols = data(sig, t, nan);
            let base = interp_batch(&p, &cols, t);
            println!(
                "| `{sig}` | {label} | {} | {} | {} | {} | {} |",
                same(&base, &interp_rows(&p, &cols, t)),
                same(&base, &jit_batch(&c, &cols, t)),
                same(&base, &jit_rows(&c, &cols, t)),
                same(&base, &jit_batch(&m, &cols, t)),
                same(&base, &jit_rows(&m, &cols, t))
            );
            if let Some(h) = fused_batch(sig, &cols, t) {
                println!("| `{sig}` | {label}, hand-fused Rust | | {} | | | |", same(&base, &h));
            }
        }
    }
    println!();
}

fn speed(sizes: &[usize]) {
    println!("### Batch (full history), median of 5\n");
    println!("| signal | ticks | interpreter | JIT (select) | JIT (mask) | best JIT speedup | interp ns/tick | best JIT ns/tick | hand-fused Rust ns/tick² | Numba ns/tick¹ |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    let numba = [47.0, 84.0, 38.0, 3.0, 4.0, 39.0];
    for &t in sizes {
        for (si, sig) in SIGNALS.iter().enumerate() {
            let text = ir_text(sig);
            let p = Program::parse(&text).unwrap();
            let c = jit::compile(&ir::parse(&text), Select).unwrap();
            let m = jit::compile(&ir::parse(&text), Mask).unwrap();
            let cols = data(sig, t, 0.0);
            let ti = time(5, || {
                black_box(interp_batch(&p, &cols, t));
            });
            let tj = time(5, || {
                black_box(jit_batch(&c, &cols, t));
            });
            let tm = time(5, || {
                black_box(jit_batch(&m, &cols, t));
            });
            let best = tj.min(tm);
            let hand = if fused_batch(sig, &cols, 1).is_some() {
                let th = time(5, || {
                    black_box(fused_batch(sig, &cols, t));
                });
                format!("{:.1}", th / t as f64 * 1e9)
            } else {
                "".into()
            };
            println!(
                "| `{sig}` | {t} | {} | {} | {} | {:.1}× | {:.1} | {:.1} | {hand} | {} |",
                fmt_t(ti),
                fmt_t(tj),
                fmt_t(tm),
                ti / best,
                ti / t as f64 * 1e9,
                best / t as f64 * 1e9,
                numba[si]
            );
        }
    }
    println!("\n¹ Numba in-loop per tick from `bench/results.md` (same machine type, not rerun here).");
    println!("² One Rust loop over the same inlined kernels and NaN rules, compiled by rustc/LLVM: roughly the ceiling for a JIT that keeps Weir's semantics.\n");

    let t = 1_000_000;
    println!("### Live path in a compiled loop (one `update` per tick, no Python), {t} ticks, median of 3\n");
    println!("| signal | interpreter `Stream::update_into` | JIT `tick` (select) | JIT `tick` (mask) | best speedup |");
    println!("|---|---:|---:|---:|---:|");
    for sig in SIGNALS {
        let text = ir_text(sig);
        let p = Program::parse(&text).unwrap();
        let c = jit::compile(&ir::parse(&text), Select).unwrap();
        let m = jit::compile(&ir::parse(&text), Mask).unwrap();
        let cols = data(sig, t, 0.0);
        let ti = time(3, || {
            black_box(interp_rows(&p, &cols, t));
        });
        let tj = time(3, || {
            black_box(jit_rows(&c, &cols, t));
        });
        let tm = time(3, || {
            black_box(jit_rows(&m, &cols, t));
        });
        let ns = |x: f64| x / t as f64 * 1e9;
        println!("| `{sig}` | {:.1} ns | {:.1} ns | {:.1} ns | {:.1}× |", ns(ti), ns(tj), ns(tm), ti / tj.min(tm));
    }
    println!();
}

fn compile_cost() {
    println!("### Compile cost (IR text to callable code, both functions, mask lowering), median of 20\n");
    println!("| signal | IR nodes | compile time | machine code |");
    println!("|---|---:|---:|---:|");
    for sig in SIGNALS {
        let text = ir_text(sig);
        let mut bytes = 0;
        let tc = time(20, || {
            let c = jit::compile(&ir::parse(&text), Mask).unwrap();
            bytes = c.code_bytes;
            black_box(c);
        });
        let nodes = text.lines().filter(|l| !l.trim().is_empty()).count() - 4;
        println!("| `{sig}` | {nodes} | {:.2} ms | {bytes} B |", tc * 1e3);
    }
    println!();
}

/// Marginal cost of each top-level node: time the prefix program ending at
/// node i (with node i as its output) minus the prefix ending at i - 1.
fn profile(t: usize) {
    println!("### Where the interpreter's time goes ({t} ticks)\n");
    println!("Marginal cost of each node, in ns per tick: the prefix program ending at that node minus the one before it (median of 7). Columns: the batch (backtest) schedule and the row (live) schedule.\n");
    for sig in ["ema_cross", "ut_bot", "zscore_100", "mean_rev"] {
        let text = ir_text(sig);
        let (header, blocks) = ir::top_level_blocks(&text);
        let cols = data(sig, t, 0.0);
        println!("**`{sig}`**\n");
        println!("| node | batch ns/tick | row ns/tick |");
        println!("|---|---:|---:|");
        let (mut prev_b, mut prev_r) = (0.0, 0.0);
        let (mut by_kind_b, mut by_kind_r) = (std::collections::BTreeMap::new(), std::collections::BTreeMap::new());
        for i in 0..blocks.len() {
            let ir = format!("{}\nnodes {}\n{}\noutput {i}\n", header.join("\n"), i + 1, blocks[..=i].join("\n"));
            let p = Program::parse(&ir).unwrap();
            let tb = time(7, || {
                black_box(interp_batch(&p, &cols, t));
            }) / t as f64
                * 1e9;
            let tr = time(7, || {
                black_box(interp_rows(&p, &cols, t));
            }) / t as f64
                * 1e9;
            let head = blocks[i].split_whitespace().next().unwrap().to_string();
            let kind = match head.as_str() {
                "input" => "input",
                "const" => "const",
                "rmean" | "rsum" | "rstd" | "rvar" | "rmin" | "rmax" => "rolling kernel",
                "ema" | "lag" => "ema / lag",
                "scan" => "scan",
                _ => "elementwise (arith, compare, where)",
            };
            let (db, dr) = (tb - prev_b, tr - prev_r);
            *by_kind_b.entry(kind).or_insert(0.0) += db;
            *by_kind_r.entry(kind).or_insert(0.0) += dr;
            let label = blocks[i].lines().next().unwrap().trim();
            println!("| %{i} `{label}` | {db:.1} | {dr:.1} |");
            prev_b = tb;
            prev_r = tr;
        }
        println!("| **total** | **{prev_b:.1}** | **{prev_r:.1}** |");
        let mut parts: Vec<String> = by_kind_b
            .iter()
            .map(|(k, v)| format!("{k} {v:.1} / {:.1}", by_kind_r[k]))
            .collect();
        parts.sort();
        println!("\nBy kind (batch / row ns per tick): {}.\n", parts.join("; "));
    }
}

fn main() {
    if let Some(sig) = std::env::args().nth(1).filter(|a| a.starts_with("disasm=")) {
        // WEIR_JIT_DISASM=1 cargo run --release -- disasm=ema_cross
        let low = if std::env::args().any(|a| a == "select") { Select } else { Mask };
        jit::compile(&ir::parse(&ir_text(&sig[7..])), low).unwrap();
        return;
    }
    let quick = std::env::args().any(|a| a == "quick");
    println!("<!-- generated by engine/experiments/jit (cargo run --release{}) -->\n", if quick { " -- quick" } else { "" });
    correctness();
    compile_cost();
    if quick {
        speed(&[100_000]);
        profile(100_000);
    } else {
        speed(&[1_000_000, 10_000_000]);
        profile(1_000_000);
    }
}
