//! How long one `Stream::update` takes (design 0006, §6), on four saved
//! programs: a z-score, ATR Trend, a time-window EMA and a strategy (the
//! files in `benches/programs/`, written by `programs/make.py`).
//!
//!     cargo bench --bench tick
//!
//! Each program is warmed up, then timed with `Instant` around batches of
//! `BATCH` consecutive updates (one update is shorter than the clock's
//! resolution); a batch's time divided by `BATCH` is one sample. The table
//! gives the p50, p99 and max of the samples, in nanoseconds per update.
//! Not a CI gate: shared runners are too noisy.
// Not in the published crate, so not bound by its `rust-version` (Cargo.toml).
#![allow(clippy::incompatible_msrv)]

use std::hint::black_box;
use std::time::Instant;

use weir_signals::Program;

const BATCH: usize = 64;
const SAMPLES: usize = 20_000;
const WARMUP: usize = 20_000;

const PROGRAMS: [(&str, &str); 4] = [
    ("z-score (20 bars)", include_str!("programs/zscore.weir-ir")),
    ("ATR Trend", include_str!("programs/atr_trend.weir-ir")),
    ("time-window EMA (5 min half-life, 10 min std)", include_str!("programs/time_ema.weir-ir")),
    ("ATR Trend strategy (broker)", include_str!("programs/atr_trend_strategy.weir-ir")),
];

/// xorshift64*: deterministic data without a dependency.
struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `ticks` rows for `program`: one bar per second of a random walk, with
/// inputs filled by name (open, high, low, close, t, and the strategy's
/// take-profit and stop-loss percentages).
fn rows(program: &Program, ticks: usize) -> Vec<f64> {
    let mut rng = Rng(0x5eed);
    let mut close = 100.0f64;
    let mut v = Vec::with_capacity(ticks * program.inputs().len());
    for i in 0..ticks {
        let open = close;
        close = (close * (1.0 + 0.002 * (rng.unit() - 0.5))).max(1.0);
        let (high, low) = (open.max(close) + 0.05 * rng.unit(), open.min(close) - 0.05 * rng.unit());
        for spec in program.inputs() {
            v.push(match spec.name() {
                "open" => open,
                "high" => high,
                "low" => low,
                "close" => close,
                "t" => 1.7e15 + i as f64 * 1e6,
                "tp_pct" => 2.0,
                "sl_pct" => 1.0,
                other => panic!("no data for input `{other}`"),
            });
        }
    }
    v
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn main() {
    println!("| Program | Inputs | Nodes | p50 (ns) | p99 (ns) | max (ns) |");
    println!("|---|---:|---:|---:|---:|---:|");
    for (name, text) in PROGRAMS {
        let program = Program::from_ir(text).expect("a benchmark program loads");
        let n = program.inputs().len();
        let data = rows(&program, WARMUP + SAMPLES * BATCH);
        let (warm, timed) = data.split_at(WARMUP * n);
        let mut stream = program.stream();
        stream.reserve_time_windows(1024);
        for row in warm.chunks(n) {
            black_box(stream.update(row).expect("warm-up tick"));
        }
        let mut samples = Vec::with_capacity(SAMPLES);
        for batch in timed.chunks(BATCH * n) {
            let start = Instant::now();
            for row in batch.chunks(n) {
                black_box(stream.update(black_box(row)).expect("tick"));
            }
            samples.push(start.elapsed().as_nanos() as f64 / BATCH as f64);
        }
        samples.sort_by(f64::total_cmp);
        let nodes = text.lines().find_map(|l| l.strip_prefix("nodes ")).unwrap_or("?");
        println!(
            "| {name} | {n} | {nodes} | {:.1} | {:.1} | {:.1} |",
            percentile(&samples, 0.5),
            percentile(&samples, 0.99),
            samples[samples.len() - 1]
        );
    }
}
