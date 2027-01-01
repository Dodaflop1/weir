# Benchmark results

Weir against pandas, Polars and Numba, on six signals:

| signal | what it exercises |
|---|---|
| `mean_rev` | EMA, rolling std and a rolling-mean mask |
| `vwap_dev` | rolling VWAP, then a 200-tick z-score of the deviation |
| `zscore_100` | a plain rolling z-score |
| `ema_cross` | EMA(12) / EMA(26) crossover, +1 / -1 / 0 |
| `ut_bot` | UT Bot's ATR trailing stop: a recursive `scan` (from `case-studies/tradingview-strategies/ut_bot.py`) |
| `bands` | one signal with four outputs (`z`, `entry`, `exit`, `ma`) sharing work |

To reproduce with the benchmark dependencies (including Polars, PyArrow and Numba):

```bash
pip install -r bench/requirements.txt
python scripts/build_engine.py
python bench/bench.py              # or: python bench/bench.py 100000  for a quick run
python bench/bench.py --frame-inputs-only  # rerun just the frame-input benchmark
```

The script refreshes the generated tables and preserves the surrounding notes.

## Reading the numbers

**Live updates are where Weir wins, against pandas and Polars.** Neither has an incremental mode, so a live
system recomputes the signal over a trailing buffer on every tick: 170 µs to 1.5 ms a tick. Weir's `update()`
costs 2.0–3.9 µs, so it is roughly 80–460× faster per tick (the lead over Polars is about half the lead over pandas, because Polars recomputes faster).

**Numba beats Weir on recursive signals if you write the streaming loop by hand.** A jitted O(1)
step called from Python costs 0.7–2.1 µs a tick, a third to a half of Weir's `update()`. In a compiled loop it costs
5–95 ns a tick, compared with Weir's 43–195 ns (Weir's live path runs the row schedule, one tick through the whole
graph at a time). The gap is largest on simple recursive signals. On `ema_cross` and `ut_bot`, Numba compiles a
handful of scalar operations into one tight loop, while Weir runs a graph of generic kernels:

- `ema_cross` is 1.9–2.9× slower in batch in Weir than in Numba, but 2–3× faster than pandas.
- `ut_bot` is 6–10× slower than in Numba. It is still about 15× faster than the plain-Python loop that pandas
  and Polars users are left with, because the stop has no vectorised form.

Even per tick live, that plain-Python loop (1.06 µs a bar) is faster than Weir's `update()` (2.7 µs), because
Weir pays for a Python-to-Rust call each tick.

**Batch rolling statistics are where Weir now wins.** On `mean_rev`, `vwap_dev` and `zscore_100`, Weir is
1.4–2.1× faster than the best of pandas, Polars and Numba at every size. On `bands` it is 1.2× slower than Numba
at 100k ticks and 1.5–1.7× faster at 1M and 10M: the multi-output signal does its shared work once.
Single-threaded Polars is fast on single-column rolling expressions but slow on `bands`. The batch numbers improved
by 1.3–5× with the blocked column schedule (see [the before/after table](#blocked-column-schedule-luc-25)).

**Accuracy is where Weir is clearly ahead of the hand-written loop.** The idiomatic Numba kernels (sliding
Welford variance, running sums) and pandas drift to 1e-6–1e-5 relative error over 10M ticks. Weir stays at
1e-15 on `mean_rev`, and at the signal's own conditioning limit elsewhere. Polars is also accurate. You can
make the Numba loop as accurate (Weir re-centres its rolling variance periodically), but that is more code to
write and test.

**What Numba costs that the tables don't show:** about 0.5–0.75 s of JIT compilation per signal in each fresh process.
You also write the state, ring buffers, warm-up and NaN handling by hand for every signal. These Numba kernels
assume gap-free input, and handling NaNs would slow them down. Batch and live share code only if you
structure the code that way. Weir derives the live kernel from the same definition, and checks lookahead and
units at compile time.

**Caveats.** The machine is a shared 4-vCPU cloud VM, so 10M-tick runs vary by about 10–20% between runs, and
hosts differ: Numba's own times on the host above are 30–50% higher than on the one the previous tables came from. The
README's earlier pandas-only numbers came from a different machine (Windows, AMD Zen 4). Polars is pinned to
one thread to match the others; with all cores, its multi-expression selects (`bands`) would gain the most.

## Blocked column schedule (LUC-25)

The backtest schedule used to run each node over the whole history before moving on to the next node, so every
intermediate column (80 MB at 10M ticks) went through main memory. It now runs every node over a block of
1,024 ticks, then the next block, reusing each block buffer once its last reader has run; kernel state carries
across blocks exactly as across ticks. Two kernels also gained a specialised column loop: `scan` bodies made only
of pure operations (most `scan`s, including `ut_bot`'s) run as a flat instruction list without the generic node
dispatch, and `rstd`/`rvar` run their steady state (full window, no NaN, no recompute due) in a tighter loop. All
three do the same IEEE operations in the same order, so the outputs are bit for bit those of the previous engine
(checked on all six signals, with and without NaN and ±inf, NaN signs included).

Weir batch time in ns per tick, median of 3 alternating runs of each engine on one host (5 timings each, through
`Signal.backtest`, so it includes the Python call and building the result):

| signal | ticks | before | after | speedup |
|---|---:|---:|---:|---:|
| `mean_rev` | 1,000,000 | 56.1 | 29.9 | 1.9× |
| `vwap_dev` | 1,000,000 | 62.5 | 42.8 | 1.5× |
| `zscore_100` | 1,000,000 | 35.3 | 27.2 | 1.3× |
| `ema_cross` | 1,000,000 | 46.9 | 13.8 | 3.4× |
| `ut_bot` | 1,000,000 | 159.6 | 58.8 | 2.7× |
| `bands` | 1,000,000 | 97.5 | 52.5 | 1.9× |
| `mean_rev` | 10,000,000 | 70.7 | 32.0 | 2.2× |
| `vwap_dev` | 10,000,000 | 90.7 | 45.3 | 2.0× |
| `zscore_100` | 10,000,000 | 47.5 | 29.0 | 1.6× |
| `ema_cross` | 10,000,000 | 84.8 | 16.4 | 5.2× |
| `ut_bot` | 10,000,000 | 209.0 | 63.2 | 3.3× |
| `bands` | 10,000,000 | 106.7 | 53.4 | 2.0× |

Almost all of the gain is the blocking. Measured separately in Rust:

- **Block size** barely matters between 256 and 16,384 ticks (within this VM's noise); 64 is about 30% slower
  at 1M ticks, from per-block dispatch. One block for the whole history is the old behaviour.
- **`scan`:** the flat instruction list saves about 8 ns per tick on `ut_bot` (about 15% of what is left).
  Flattening further (one dispatch per operation instead of two) made no measurable difference, so it was left out.
- **`rstd`:** the steady-state loop runs `rstd` alone 15–20% faster (about 13 instead of 15 ns per tick). The
  rest is the latency of the Welford update itself: two dependent divisions per tick, which stay because they
  are what keeps the result accurate and identical.

<!-- generated by bench/bench.py: everything between these markers is rewritten -->

Machine: Linux 6.18.44-fc-v1252, Intel(R) Xeon(R) Processor @ 2.10GHz (4 logical CPUs), Python 3.13.18, numpy 2.5.3, pandas 3.0.5, polars 2.2.0 (POLARS_MAX_THREADS=1), pyarrow 26.0.1, numba 0.68.1, weir 0.1.0 (rustc 1.97.0).

Batch timings are the median of 5 runs (3 for the Python loop); per-tick timings are the median of 3 passes. Single thread throughout. Every implementation is checked before it is timed (see [bench.py](bench.py)).

### Batch (full history)

| signal | ticks | pandas | Polars | Numba | Weir | Weir vs fastest other |
|---|---:|---:|---:|---:|---:|---:|
| `mean_rev` | 100,000 | 6.9 ms | 5.2 ms | 7.1 ms | 3.0 ms | 1.71× faster |
| `vwap_dev` | 100,000 | 6.2 ms | 8.8 ms | 7.9 ms | 4.3 ms | 1.44× faster |
| `zscore_100` | 100,000 | 4.5 ms | 4.1 ms | 4.3 ms | 2.7 ms | 1.52× faster |
| `ema_cross` | 100,000 | 3.5 ms | 8.4 ms | 0.51 ms | 1.5 ms | 2.9× slower |
| `ut_bot` | 100,000 | 93.4 ms¹ | 93.4 ms¹ | 0.61 ms | 5.9 ms | 9.7× slower |
| `bands` | 100,000 | 8.6 ms | 19.6 ms | 6.6 ms | 8.1 ms | 1.2× slower |
| `mean_rev` | 1,000,000 | 83.3 ms | 60.1 ms | 62.6 ms | 32.5 ms | 1.85× faster |
| `vwap_dev` | 1,000,000 | 69.2 ms | 107.1 ms | 91.5 ms | 46.1 ms | 1.50× faster |
| `zscore_100` | 1,000,000 | 41.8 ms | 38.5 ms | 44.3 ms | 28.1 ms | 1.37× faster |
| `ema_cross` | 1,000,000 | 32.9 ms | 69.2 ms | 5.4 ms | 14.8 ms | 2.7× slower |
| `ut_bot` | 1,000,000 | 1,064 ms¹ | 1,064 ms¹ | 8.0 ms | 69.8 ms | 8.7× slower |
| `bands` | 1,000,000 | 83.7 ms | 234.4 ms | 74.0 ms | 50.1 ms | 1.48× faster |
| `mean_rev` | 10,000,000 | 907.2 ms | 726.2 ms | 665.7 ms | 312.0 ms | 2.13× faster |
| `vwap_dev` | 10,000,000 | 1,276 ms | 1,233 ms | 841.0 ms | 471.8 ms | 1.78× faster |
| `zscore_100` | 10,000,000 | 686.6 ms | 439.1 ms | 453.2 ms | 288.9 ms | 1.52× faster |
| `ema_cross` | 10,000,000 | 513.2 ms | 793.7 ms | 83.3 ms | 157.8 ms | 1.9× slower |
| `ut_bot` | 10,000,000 | — | — | 94.5 ms | 600.2 ms | 6.4× slower |
| `bands` | 10,000,000 | 1,296 ms | 2,589 ms | 868.4 ms | 515.5 ms | 1.68× faster |

¹ No vectorised form exists, because the stop depends on its own previous value; this is the plain-Python loop a pandas or Polars user falls back to (the Pine transcription in `case-studies/tradingview-strategies/ut_bot.py`). Not timed above 1,000,000 ticks.

### Accuracy (max relative error vs exact two-pass recomputation, 2,000 sampled ticks)

Discrete outputs (`ema_cross`, `ut_bot`, and `entry` / `exit` of `bands`) must match exactly across all implementations; the error below is over the continuous outputs. The only exception allowed is a knife-edge tick, where Weir's `z` is within 1e-6 of an `entry` / `exit` threshold, so the decision depends on rounding: Numba flipped 1 of 10,000,000 at bands T=10,000,000, pandas flipped 3 of 10,000,000 at bands T=10,000,000.

| signal | ticks | pandas | Polars | Numba | Weir |
|---|---:|---:|---:|---:|---:|
| `mean_rev` | 100,000 | 2.8e-08 | 2.6e-10 | 1.1e-08 | 8.1e-15 |
| `vwap_dev` | 100,000 | 3.3e-10 | 3.3e-10 | 1.8e-09 | 4.3e-10 |
| `zscore_100` | 100,000 | 7.0e-09 | 4.0e-10 | 4.2e-09 | 4.0e-10 |
| `bands` | 100,000 | 2.8e-08 | 4.0e-10 | 2.0e-08 | 4.0e-10 |
| `mean_rev` | 1,000,000 | 3.7e-07 | 5.7e-11 | 1.1e-07 | 6.4e-15 |
| `vwap_dev` | 1,000,000 | 1.1e-09 | 1.1e-09 | 5.5e-09 | 1.8e-10 |
| `zscore_100` | 1,000,000 | 2.3e-07 | 3.8e-09 | 4.6e-07 | 3.8e-09 |
| `bands` | 1,000,000 | 4.3e-07 | 1.0e-10 | 1.1e-07 | 1.0e-10 |
| `mean_rev` | 10,000,000 | 7.3e-06 | 1.3e-09 | 6.6e-06 | 5.8e-15 |
| `vwap_dev` | 10,000,000 | 4.2e-10 | 4.2e-10 | 4.6e-09 | 3.2e-10 |
| `zscore_100` | 10,000,000 | 1.2e-06 | 8.2e-09 | 7.9e-06 | 8.2e-09 |
| `bands` | 10,000,000 | 1.2e-05 | 8.4e-09 | 1.3e-05 | 2.0e-10 |

### Live (one new tick → one signal value)

pandas and Polars have no incremental mode, so they recompute the signal on a trailing buffer each tick. Numba runs the same jitted O(1) step as its batch loop, called once per tick from Python, like Weir's `update()`. The last two columns run the whole stream inside compiled code (Numba's batch loop, Weir's `warmup()`), so they show the per-tick cost without a Python call.

| signal | pandas (recompute) | Polars (recompute) | Numba step via Python | Weir via Python | Numba in-loop | Weir in-loop |
|---|---:|---:|---:|---:|---:|---:|
| `mean_rev` | 1,089 µs | 276 µs | 1.04 µs | 2.67 µs | 77 ns | 70 ns |
| `vwap_dev` | 1,069 µs | 482 µs | 1.55 µs | 2.42 µs | 95 ns | 90 ns |
| `zscore_100` | 581 µs | 173 µs | 0.80 µs | 2.07 µs | 37 ns | 43 ns |
| `ema_cross` | 909 µs | 354 µs | 0.68 µs | 1.96 µs | 5 ns | 67 ns |
| `ut_bot` | 1.06 µs² | 1.06 µs² | 1.08 µs | 2.74 µs | 6 ns | 195 ns |
| `bands` | 1,506 µs | 803 µs | 2.06 µs | 3.94 µs | 63 ns | 107 ns |

² The plain-Python loop's cost per bar (from the batch run), since that loop is already incremental.

### Numba compile time (first call, fresh process)

| `mean_rev` | `vwap_dev` | `zscore_100` | `ema_cross` | `ut_bot` | `bands` |
|---:|---:|---:|---:|---:|---:|
| 0.79 s | 0.84 s | 0.59 s | 0.55 s | 0.58 s | 0.75 s |

<!-- end generated -->

## Weir backtest input formats

Every row runs Weir's `zscore_100` signal on the same 1,000,000 null-free Float64 values. In the
two-chunk case, Polars and Arrow split the column into two equal chunks and pandas keeps the
same contiguous column as the baseline. Before timing, the benchmark checks the extracted
values and backtest outputs for exact agreement, including NaN positions, and checks whether
the extracted NumPy array shares the original column buffers.

Input conversion measures Weir's column extraction and normalisation. Total backtest includes
input conversion, Rust execution and construction of the native result. Both are medians of
nine warm runs with the input frames constructed ahead of time.

Polars and Arrow both shared the input buffer with a single chunk and copied the input with
two chunks. Joining the chunks increases conversion time by allocating and filling a contiguous
buffer. Compare `Total vs pandas` within each layout to see how much that affects this signal.
Conversion can account for more of the total on lighter signals.

<!-- generated by bench/bench.py --frame-inputs-only: everything between these markers is rewritten -->

Machine: Linux 6.18.44-fc-v1252, Intel(R) Xeon(R) Processor @ 2.10GHz (4 logical CPUs), Python 3.13.18, numpy 2.5.3, pandas 3.0.5, polars 2.2.0 (POLARS_MAX_THREADS=1), pyarrow 26.0.1, numba 0.68.1, weir 0.1.0 (rustc 1.97.0).

| Layout | Input | Input buffer | Input conversion | Total backtest | Total vs pandas |
|---|---|---|---:|---:|---:|
| Single chunk | pandas | Shared | 52.51 µs | 28.4 ms | 1.00× |
| Single chunk | Polars | Shared | 6.70 µs | 26.5 ms | 0.93× |
| Single chunk | Arrow | Shared | 8.17 µs | 26.8 ms | 0.94× |
| Two chunks | pandas | Shared | 38.38 µs | 28.0 ms | 1.00× |
| Two chunks | Polars | Copied | 756 µs | 32.6 ms | 1.17× |
| Two chunks | Arrow | Copied | 666 µs | 28.2 ms | 1.01× |

<!-- end generated -->

## Panels: a cross-sectional momentum signal (design 0004, phase 3)

`cs_zscore(close / lag(close, 20) - 1)`: each instrument's own 20-bar momentum, z-scored across the
instruments present at each date. The panels are daily bars in a long frame indexed by (date,
instrument), with a quarter of the instruments listing late, a quarter delisting early and 3% of
bars missing. pandas runs `close.groupby(level=1).shift(20)` and a z-score with
`groupby(level=0).transform("mean")` / `transform("std")`, which is how a pandas user writes it.

```bash
python scripts/build_engine.py
python bench/panel_bench.py           # or --quick, which prints without rewriting this file
```

Before timing, the script checks that Weir's two engines agree bit for bit and that pandas agrees to
1e-12 (pandas sums each date's cross-section in its own order; the largest difference was 1.3e-15).
Times are medians of 7 runs (one for the Python engine), single-threaded, from the long frame to the
result. "Of which the engine" is `batch_panel` alone: the Rust call on the laid-out grid. "Panel
strategy" is a long/short strategy on the same z-score (`@strategy(sleeves=n)`, three runs), from the
long OHLC frame to the `PanelResult`, trades included.

**Reading the numbers.** End to end from a long frame, Weir is now faster than pandas' `groupby` code
at every size: 2.0× at 100 × 250, 1.4× at 100 × 2,520 and 1.1× at 500 × 2,520, with the same checks as
before (duplicate pairs and per-instrument time order, design 0004 D1). Before LUC-40 it was up to
2.2× *slower* (246 ms against 113 ms at 500 × 2,520), because most of its time went into checking and
laying out the long frame in Python. Loading now reads the MultiIndex's own codes instead of building
per-row label arrays (no `get_level_values`, no factorising, timestamps converted once per distinct
value), checks duplicates and time order on the grid without a sort, and lays the grid out lane-major,
the engine's own layout, so no array is transposed around the Rust call; the per-row arrays and the
reference checks run only when a check fails, to give the exact error. At 500 × 2,520 that bookkeeping
went from about 150 ms to about 25 ms, so the engine is now more than half of the time. The Rust
engine is 15–25× faster than Weir's Python reference engine end to end (7–8× before, when both paid
the same loading cost). Panel strategies load the same way, but most of their time is still building
each instrument's trades (`PanelResult`), which LUC-39 speeds up. Live, one cross-section of 100 to 500
instruments costs 12–29 µs through the Python binding, most of it the ctypes call and array conversions.

<!-- generated by bench/panel_bench.py: everything between these markers is rewritten -->

Machine: Linux 6.18.44-fc-v1252, Intel(R) Xeon(R) Processor @ 2.30GHz (4 logical CPUs), Python 3.13.18, numpy 2.5.3, pandas 3.0.5, weir 0.2.0 (rustc 1.100.1).

| Instruments × days | Rows | Weir, Rust engine | of which the engine | Weir, Python engine | pandas `groupby` | Weir (Rust) vs pandas | engine alone vs pandas | Rust vs Python engine | Live, per cross-section | Panel strategy, Rust engine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 × 250 | 21,327 | 2.3 ms | 0.9 ms | 34.0 ms | 4.7 ms | 2.0× faster | 5.4× faster | 14.5× faster | 16 µs | 295.2 ms |
| 100 × 2,520 | 214,903 | 11.0 ms | 4.8 ms | 286.3 ms | 15.6 ms | 1.4× faster | 3.2× faster | 25.9× faster | 12 µs | 442.5 ms |
| 500 × 2,520 | 1,080,755 | 81.2 ms | 45.2 ms | 1,415 ms | 92.7 ms | 1.1× faster | 2.1× faster | 17.4× faster | 29 µs | 2,425 ms |

<!-- end generated -->

**Quintiles and regression residuals** (design 0024, `python bench/panel_bench.py --research`), on the same kind of
panel: `cs_bucket` of a 20-day momentum, and `cs_residual` of it on three exposures, against the pandas code for each.

<!-- generated by bench/panel_bench.py --research: everything between these markers is rewritten -->

Machine: Linux 6.18.44-fc-v5705, Intel(R) Xeon(R) Processor @ 2.30GHz (4 logical CPUs), Python 3.13.18, numpy 2.5.5, pandas 3.1.2, weir 0.9.0 (rustc 1.97.0).

| 500 instruments × 2,520 days, 1,080,755 rows | Weir, Rust engine | Weir, Python engine | pandas | Weir (Rust) vs pandas |
|---|---:|---:|---:|---:|
| `cs_bucket(x, 5)`; pandas: `groupby` with `qcut` | 178.0 ms | 3,214 ms | 2,415 ms | 13.6× faster |
| `cs_residual(y, [x1, x2, x3])`; pandas: `groupby` with `lstsq` | 262.0 ms | 12,251 ms | 1,814 ms | 6.9× faster |

<!-- end generated -->

## Parameter sweeps (design 0017, phase 2)

`weir.sweep`, on LUC-57's long panel layout, at the sizes of [design 0017 §5.2](../docs/design/0017-parameter-sweeps.md#52-time-and-memory-at-realistic-sizes), on synthetic random walks shaped like its rows: UT Bot (the TradingView case study's ATR trailing stop, a `scan`; reversing, 0.04% commission, 100% of equity) over a random search of its key value (0.5 to 4.0) and ATR period (5 to 30). Rust engine, a 4-vCPU cloud VM, 4 worker processes (forked). One process per row, so each row's peak memory is its own.

```bash
python bench/sweep_bench.py                      # all three rows (about 18 minutes)
python bench/sweep_bench.py intraday             # or one row: intraday, daily5000, daily20000
```

| Sweep | Data | Time, 4 workers | Per setting | Parent's peak: sweep / with `report()` | Largest worker | `report()` |
|---|---|---:|---:|---:|---:|---:|
| 2,000 settings × 1 instrument × 4 years of 15-minute bars | 140,256 bars | **11.9 s** | 6.0 ms | **193 MB** / 282 MB | 110 MB | 0.7 s |
| 5,000 settings × 200 instruments × 10 years daily, sleeves | 484,375 rows (2,610 dates; some instruments list late or delist early) | **257 s** (4.3 min) | 51.5 ms | **359 MB** / 584 MB | 325 MB | 2.2 s |
| 20,000 settings, the same panel | the same | **1,042 s** (17.4 min) | 52.1 ms | **1,046 MB** / 1,967 MB | 332 MB | 6.3 s |

- **Time:** the first row matches the design's 11 s. The daily panel is about 20% over the design's 3.5 and 14 minutes: its time is the engine's, about 165 ms of a setting's 205 ms of CPU on one worker, and the long entry point (LUC-57) costs this 92%-present panel more than the dense one did (213 s and 834 s on the dense layout).
- **Memory** never holds settings × bars. The parent holds the data, the returns (22, 100 and 398 MB: periods × settings float64) and the trades closed per period. Each worker holds the laid-out data and one setting's outputs. Forked workers share the parent's pages copy-on-write, so the machine's peak is below the parent's plus four workers'. `report()` adds about two copies of the returns matrix: the phase-1 statistics copy it to read NaN as zero and to drop duplicate columns.
- **The baseline** ("after loading the data") is Python, pandas, Weir and the data: 86 MB and 140 MB.
- §5.2's last row, 100 settings × 208 coins × 15-minute bars (case study 3b's shape), is the design's phase 5: see [Intraday panel sweeps](#intraday-panel-sweeps-design-0017-phase-5).

## Intraday panel sweeps (design 0017, phase 5)

§5.2's fifth row: 100 settings × 208 coins × 15-minute bars, on case study 3b's own panel (`case-studies/crypto-intraday`, `python fetch_data.py`): 7,527,026 bars on a grid of 239,464 timestamps × 208 coins, 15.1% present. The sweep is the study's UT Bot (long-only, one $10,000 sleeve per coin, entries only in member months; `sweeps.UtBot`), over a random search of its key value (0.5 to 4.0) and ATR period (5 to 30), 100 settings (seed 1). Rust engine, a 4-vCPU cloud VM with 15 GB, forked workers. Each configuration runs in a process of its own, so each peak is its own. The runs without the output selection (every output stored, as in phase 2) use fewer settings: their time per setting and their peaks don't depend on the count.

```bash
python bench/intraday_panel_sweep_bench.py               # every configuration (about 8 minutes); --synthetic without the data
python bench/intraday_panel_sweep_bench.py --stages      # one setting, stage by stage (the second table)
```

| Configuration | Time | Per setting | Design's estimate | Parent's peak (data loaded) | Largest worker |
|---|---:|---:|---|---:|---:|
| 100 settings, 1 worker, output selection | **281 s** | 2.81 s | 230 s | 3,030 MB (760 MB) | |
| 100 settings, 4 workers, output selection | **82 s** | 0.82 s | about 65 s | 854 MB (760 MB) | **2,998 MB** |
| 10 settings, 1 worker, every output stored | 33 s | 3.34 s | | 3,685 MB (761 MB) | |
| 20 settings, 4 workers, every output stored | 18 s | 0.88 s | | 853 MB (760 MB) | 3,676 MB |

One setting, stage by stage (`--stages`: the published setting, each column in a fresh process; resident set from `VmRSS` after each step, peaks from `ru_maxrss`; the engine's working set is the engine call's peak minus the stored outputs):

| Stage | Output selection (5 of 17 outputs) | Every output |
|---|---:|---:|
| The panel loaded (pandas) | 581 MB | 582 MB |
| The layout (shared by every setting) | +192 MB | +192 MB |
| The engine call: time | 2.8 s | 3.0 s |
| The engine call: peak above the layout | 2,010 MB | 2,699 MB |
| of which the stored outputs | 287 MB | 976 MB |
| of which the engine's working set | 1,723 MB | 1,723 MB |
| Run and reduction (`stats()`, returns, trades) | 3.4 s | 3.6 s |

- **Time** is 22% (one worker) and 26% (four) over the design's estimate, which scaled UT Bot's single-instrument cost per bar (148 ns) to 7.5 M bars. On the panel the engine takes 2.6 to 2.8 s per setting, about 360 ns per bar, as the daily panel's long layout did (§13: 165 ms for 484,375 rows); the rest is the reduction and the layout's share. 4 workers ran 3.4× faster than one.
- **The selection saves the stored outputs, 689 MB per setting** here (12 of 17 columns of 57 MB each): a quarter of a setting's peak (2,699 to 2,010 MB above the layout). The strategy is long-only, so its broker has no second exit, and the sweep stores 5 columns: `account_equity`, `entry_price`, `exit_price`, `exit_reason` and `trade_pnl` (7 with a reversing strategy's `exit2_price` and `exit2_pnl`).
- **The design's 0.24 GB per worker** counted the stored columns only (and 1.0 GB without the selection, which is the 17 columns' 976 MB). The worker's peak is set by the engine's own working memory, 1.72 GB with or without the selection. By the sizes of what `run_long` allocates (worked out from the column length, not measured separately), that is the 7 input columns gathered lane by lane (0.40 GB), the layout's step and position indices (0.12 GB), and one 57 MB column per live node, the broker's 15 outputs among them, all written at once. Freeing an unselected output's column after its last reader was tried and saved nothing measurable on this strategy, because the peak is reached at the broker, so it was left out. A panel schedule blocked in time (0004 §9) is what would bring the working set down; it is not part of this phase.
- **The machine's peak** with 4 workers is below the parent's 854 MB plus four workers' 3.0 GB, since the workers share the parent's pages (the 760 MB of data) copy-on-write: about 10 GB at most, which fits this 15 GB VM. Without the selection the same sweep would need about 2.7 GB more.

## Panel layouts: dense against long (LUC-71)

Since LUC-57 every panel backtest runs on the long layout (`batch_panel_long`: the present cells
only). The dense layout (`batch_panel`: a timestamps × instruments grid) still exists in both
engines, and the two give the same bits. This table times both on the same panels, at four
presences, stage by stage:

```bash
python bench/panel_layout_bench.py           # rewrites the table below
python bench/panel_layout_bench.py --quick   # smaller panels, prints only
```

**Layout (Python)** covers the long table, the grid, the input arrays and the layout itself (dense:
`lay_out` per input). **FFI copies** covers the argument conversions in `RustProgram.batch_panel*`.
**Engine call** is the C call. **Back to long rows** is dense's `gather`. **Result** builds the
returned frames. The panels are daily: N instruments, each listed over one span, with 1% of bars
missing.

What the profile showed before the fix:

- **Python side: long is cheaper.** It skips `lay_out` and `gather`. On a strategy or a portfolio,
  which have many outputs, that saves 60 to 130 ms.
- **FFI:** `batch_panel_long` copied the `t` and `lane` indices from `intp` to `uintp` on every
  call. It now passes a view (about 2 ms per 1.2 M cells).
- **Engine call: long was slower at high presence.** This is the regression LUC-68 measured. An
  instrumented build split the call (500 × 2,520 at 92%, ms, dense / long):

  | Program | Layout | Gather inputs | Node loop | Scatter outputs |
  |---|---:|---:|---:|---:|
  | plain signal | 1.3 / 7.3 | 2.9 / 5.5 | 14.8 / 17.4 | 1.8 / 5.3 |
  | portfolio | 1.5 / 9.5 | 23 / 37 | 465 / 410 | 95 / 189 |

  The node loop is the same code in both (`execute`), within noise. The extra time was in
  `Layout::long` and in the transposition around the loop. `run_long` walked the cells lane after
  lane (`cell`, step → cell), so it read the timestamp-major inputs and wrote the timestamp-major
  outputs with a stride of about N cells. Nearly every access missed the cache. The dense path does
  the same transposition in numpy, in timestamp order.

**The fix (`engine/src/panel.rs`):** `Layout::long` returns each cell's step (`pos`, cell → step)
instead of `cell`. `run_long` gathers the inputs (`compact[pos[i]] = input[i]`) and scatters the
outputs (`out[i] = column[pos[i]]`) in cell order, so the timestamp-major side is read and written
sequentially. The memory is unchanged, since `pos` is the same size as `cell`. The node loop is
untouched, so the bits are unchanged.

Long / dense on the Rust engine, 500 × 2,520, before (`main`) and after the fix. Both runs use
this script, with dense and long alternating and the median of 15 pairs' ratios:

| Present | Plain signal | `cs_*` signal | Strategy | Portfolio |
|---:|---:|---:|---:|---:|
| 100% | 0.97 → 0.93 | 1.09 → 1.00 | 0.92 → 0.94 | 0.90 → 0.87 |
| 92% | 1.16 → 0.98 | 1.15 → 1.02 | 0.99 → 0.96 | 1.00 → 0.90 |
| 50% | 0.99 → 0.86 | 0.96 → 0.90 | 0.89 → 0.91 | 0.83 → 0.81 |
| 15% | 0.66 → 0.72 | 0.75 → 0.81 | 0.91 → 0.91 | 0.71 → 0.73 |

A separate check with 31 alternating pairs gave long / dense at 92% of 1.20 → 0.99 (plain signal)
and 1.15 → 1.02 (`cs_*`), and at 100% of 1.10 → 1.01 and 0.98 → 0.94. Noise on this machine is
about ±15% for one run, less for a median of pairs. The engine call alone is still a few ms slower
on long for one-output signals at high presence; long saves that much in Python (`lay_out` and
`gather`).

Memory on the sparse panel of `bench/panel_memory.py` (50,000 × 200, 15% present) is unchanged by
the fix. The engine's working memory is the same before and after (57, 68, 308 and 411 MB for the
four programs), and the peak RSS is within ±12 MB, which is allocator noise.

**Why not a dense fallback above a presence threshold:** before the fix, a threshold would have
helped only signals with few outputs. Strategies and portfolios were already as fast or faster on
long at every presence, because dense pays `lay_out` and `gather` in Python. Dense also costs memory
in proportion to timestamps × instruments for every output. After the fix, there is nothing for a
threshold to win.

**Tests:** dense == long, bit for bit, at 100%, 92%, 50% and 15% presence and with an instrument
absent for a stretch in the middle of its history. In Rust this covers `cs` programs, programs with
every stateful kernel kind, the panel strategy and portfolios, and the gap case is also checked
against each lane run alone and with absent lanes stepped on NaN. In Python
(`tests/test_sparse_panels.py`) it covers the four programs above on both engines. A planted bug,
`LongScatterNextStep` (cell i scattered from step `pos[i] + 1`), is caught by every one of these
checks.

<!-- generated by bench/panel_layout_bench.py: everything between these markers is rewritten -->

Machine: Linux 6.18.44-fc-v1252, Intel(R) Xeon(R) Processor @ 2.30GHz (4 logical CPUs), Python 3.13.18, numpy 2.5.3, pandas 3.0.5, weir 0.4.0 (rustc 1.97.0).

Milliseconds, medians of runs alternating dense and long; long / dense is the median of the pairs' ratios. Each stage cell is dense / long.

| Engine | Panel | Present | Program | Dense | Long | Long / dense | Layout (Python) | FFI copies | Engine call | Back to long rows | Result |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rust | 500 × 2,520 | 100% | signal | 73.3 | 67.9 | 0.93 | 26.5 / 21.6 | 2.2 / 0.1 | 40.0 / 44.5 | 3.1 / 0.0 | 1.3 / 1.6 |
| rust | 500 × 2,520 | 100% | cs_signal | 90.0 | 91.7 | 1.00 | 26.6 / 21.4 | 2.1 / 0.1 | 55.0 / 68.4 | 3.3 / 0.0 | 3.0 / 1.6 |
| rust | 500 × 2,520 | 100% | strategy | 1,036 | 966 | 0.94 | 62.9 / 28.7 | 2.4 / 0.2 | 310 / 339 | 78.6 / 0.0 | 583 / 598 |
| rust | 500 × 2,520 | 100% | portfolio | 1,213 | 1,052 | 0.87 | 114 / 76.6 | 2.7 / 0.2 | 671 / 689 | 133 / 0.0 | 292 / 284 |
| rust | 500 × 2,520 | 92% | signal | 57.8 | 56.0 | 0.98 | 27.2 / 20.5 | 1.9 / 0.1 | 24.1 / 33.9 | 3.1 / 0.0 | 1.0 / 1.5 |
| rust | 500 × 2,520 | 92% | cs_signal | 62.5 | 64.3 | 1.02 | 23.7 / 18.2 | 1.7 / 0.1 | 33.8 / 44.8 | 2.5 / 0.0 | 0.9 / 1.1 |
| rust | 500 × 2,520 | 92% | strategy | 988 | 927 | 0.96 | 57.0 / 23.8 | 1.9 / 0.2 | 257 / 313 | 74.5 / 0.0 | 598 / 599 |
| rust | 500 × 2,520 | 92% | portfolio | 1,115 | 998 | 0.90 | 95.0 / 69.9 | 2.0 / 0.2 | 623 / 664 | 127 / 0.0 | 259 / 264 |
| rust | 500 × 2,520 | 50% | signal | 22.4 | 19.1 | 0.86 | 9.9 / 8.0 | 1.1 / 0.1 | 9.7 / 10.6 | 1.2 / 0.0 | 0.4 / 0.5 |
| rust | 500 × 2,520 | 50% | cs_signal | 33.3 | 29.1 | 0.90 | 10.5 / 9.0 | 1.2 / 0.1 | 19.4 / 19.8 | 1.6 / 0.0 | 0.5 / 0.5 |
| rust | 500 × 2,520 | 50% | strategy | 706 | 670 | 0.91 | 35.8 / 13.3 | 1.4 / 0.2 | 160 / 167 | 59.4 / 0.0 | 458 / 487 |
| rust | 500 × 2,520 | 50% | portfolio | 623 | 511 | 0.81 | 58.0 / 33.9 | 1.6 / 0.2 | 339 / 348 | 88.1 / 0.0 | 133 / 136 |
| rust | 500 × 2,520 | 15% | signal | 9.0 | 6.1 | 0.72 | 4.1 / 2.8 | 0.4 / 0.0 | 3.8 / 3.0 | 0.3 / 0.0 | 0.2 / 0.2 |
| rust | 500 × 2,520 | 15% | cs_signal | 13.9 | 11.3 | 0.81 | 4.1 / 2.8 | 0.4 / 0.0 | 8.9 / 8.2 | 0.4 / 0.0 | 0.2 / 0.2 |
| rust | 500 × 2,520 | 15% | strategy | 476 | 439 | 0.91 | 16.8 / 5.5 | 0.9 / 0.2 | 79.1 / 55.8 | 7.7 / 0.0 | 373 / 377 |
| rust | 500 × 2,520 | 15% | portfolio | 223 | 163 | 0.73 | 20.8 / 10.7 | 0.7 / 0.2 | 150 / 110 | 10.8 / 0.0 | 41.1 / 41.3 |
| python | 50 × 250 | 100% | signal | 11.8 | 11.4 | 0.98 | 0.7 / 0.7 | 0.0 / 0.0 | 10.9 / 10.6 | 0.1 / 0.0 | 0.1 / 0.1 |
| python | 50 × 250 | 100% | cs_signal | 13.0 | 13.1 | 1.03 | 0.7 / 0.7 | 0.0 / 0.0 | 12.1 / 12.3 | 0.1 / 0.0 | 0.1 / 0.1 |
| python | 50 × 250 | 100% | strategy | 101 | 100 | 0.99 | 1.3 / 1.1 | 0.0 / 0.0 | 64.7 / 64.8 | 0.3 / 0.0 | 34.6 / 33.9 |
| python | 50 × 250 | 100% | portfolio | 71.0 | 70.6 | 0.99 | 2.0 / 1.8 | 0.0 / 0.0 | 63.2 / 63.7 | 0.5 / 0.0 | 5.4 / 5.1 |
| python | 50 × 250 | 92% | signal | 11.1 | 11.1 | 1.00 | 0.7 / 0.7 | 0.0 / 0.0 | 10.2 / 10.3 | 0.1 / 0.0 | 0.1 / 0.1 |
| python | 50 × 250 | 92% | cs_signal | 12.3 | 12.8 | 1.03 | 0.7 / 0.6 | 0.0 / 0.0 | 11.5 / 12.1 | 0.1 / 0.0 | 0.1 / 0.1 |
| python | 50 × 250 | 92% | strategy | 98.8 | 97.6 | 0.98 | 1.2 / 1.1 | 0.0 / 0.0 | 60.9 / 61.0 | 0.3 / 0.0 | 36.3 / 35.5 |
| python | 50 × 250 | 92% | portfolio | 68.0 | 67.8 | 1.00 | 1.8 / 1.8 | 0.0 / 0.0 | 59.7 / 60.4 | 0.4 / 0.0 | 5.9 / 5.5 |
| python | 50 × 250 | 50% | signal | 5.9 | 5.8 | 0.97 | 0.7 / 0.6 | 0.0 / 0.0 | 5.1 / 5.1 | 0.0 / 0.0 | 0.1 / 0.1 |
| python | 50 × 250 | 50% | cs_signal | 7.2 | 7.3 | 1.02 | 0.7 / 0.6 | 0.0 / 0.0 | 6.5 / 6.6 | 0.0 / 0.0 | 0.1 / 0.1 |
| python | 50 × 250 | 50% | strategy | 69.5 | 69.1 | 1.00 | 1.1 / 0.9 | 0.0 / 0.0 | 34.3 / 34.4 | 0.2 / 0.0 | 33.8 / 33.5 |
| python | 50 × 250 | 50% | portfolio | 38.2 | 37.8 | 0.99 | 1.4 / 1.4 | 0.0 / 0.0 | 32.3 / 32.3 | 0.3 / 0.0 | 4.2 / 4.1 |
| python | 50 × 250 | 15% | signal | 2.2 | 2.2 | 0.97 | 0.5 / 0.5 | 0.0 / 0.0 | 1.7 / 1.6 | 0.0 / 0.0 | 0.1 / 0.1 |
| python | 50 × 250 | 15% | cs_signal | 3.2 | 3.0 | 0.93 | 0.5 / 0.5 | 0.0 / 0.0 | 2.6 / 2.4 | 0.0 / 0.0 | 0.1 / 0.1 |
| python | 50 × 250 | 15% | strategy | 45.1 | 44.3 | 0.98 | 0.9 / 0.8 | 0.0 / 0.0 | 13.0 / 12.7 | 0.1 / 0.0 | 31.2 / 30.8 |
| python | 50 × 250 | 15% | portfolio | 17.6 | 16.9 | 0.95 | 1.3 / 1.1 | 0.0 / 0.0 | 14.2 / 13.7 | 0.1 / 0.0 | 2.0 / 2.0 |

<!-- end generated -->

<!-- rolling_bench 1000000:begin -->

## Rolling order statistics, co-moments and filters (design 0019), 1,000,000 ticks

Generated by `python bench/rolling_bench.py` (1,000,000 ticks, one a second, prices on a cent grid with 200 NaN; best of 5; one thread). Python 3.13.18, pandas 3.0.5, Polars 2.2.0, x86_64, 4 CPUs.

Backtest of the whole column. "Faster" is the faster of pandas and Polars divided by Weir (above 1: Weir is faster). "—": the library has no such operator (Polars has no time-window covariance, correlation or regression, and no mean deviation or weighted sum; pandas has no weighted sum, and its mean deviation is a Python `apply`, timed once).

| op | window | Weir | pandas | Polars | faster | check |
|---|---|---:|---:|---:|---:|---|
| median | 20 | 62 ms | 289 ms | 224 ms | 3.6× | = pandas, bit for bit |
| median | 200 | 87 ms | 366 ms | 267 ms | 3.1× | = pandas, bit for bit |
| median | 2000 | 169 ms | 453 ms | 289 ms | 1.7× | = pandas, bit for bit |
| quantile | 20 | 65 ms | 270 ms | 211 ms | 3.2× | = pandas, bit for bit |
| quantile | 200 | 84 ms | 339 ms | 255 ms | 3.1× | = pandas, bit for bit |
| quantile | 2000 | 164 ms | 425 ms | 284 ms | 1.7× | = pandas, bit for bit |
| rank | 20 | 66 ms | 235 ms | 232 ms | 3.5× | = pandas, bit for bit |
| rank | 200 | 90 ms | 324 ms | 274 ms | 3.0× | = pandas, bit for bit |
| rank | 2000 | 179 ms | 445 ms | 329 ms | 1.8× | = pandas, bit for bit |
| cov | 20 | 24 ms | 46 ms | 19 ms | 0.8× | max rel. error vs exact: Weir 1e-13, pandas 3e-08, Polars 5e-12 |
| cov | 200 | 24 ms | 45 ms | 16 ms | 0.7× | max rel. error vs exact: Weir 3e-14, pandas 3e-10, Polars 1e-11 |
| cov | 2000 | 24 ms | 46 ms | 18 ms | 0.7× | max rel. error vs exact: Weir 9e-14, pandas 6e-11, Polars 1e-12 |
| corr | 20 | 30 ms | 91 ms | 24 ms | 0.8× | max rel. error vs exact: Weir 1e-13, pandas 8e-08, Polars 5e-12 |
| corr | 200 | 32 ms | 75 ms | 21 ms | 0.6× | max rel. error vs exact: Weir 2e-14, pandas 1e-08, Polars 1e-11 |
| corr | 2000 | 25 ms | 74 ms | 19 ms | 0.8× | max rel. error vs exact: Weir 9e-14, pandas 1e-09, Polars 1e-12 |
| slope | 20 | 24 ms | 66 ms | 32 ms | 1.3× | max rel. error vs exact: Weir 1e-13, pandas 4e-08, Polars 5e-12 |
| slope | 200 | 23 ms | 68 ms | 34 ms | 1.5× | max rel. error vs exact: Weir 2e-14, pandas 3e-08, Polars 1e-11 |
| slope | 2000 | 25 ms | 76 ms | 32 ms | 1.3× | max rel. error vs exact: Weir 8e-14, pandas 1e-09, Polars 1e-12 |
| meandev | 20 | 70 ms | 3,672 ms | — | 52.4× | = numpy to 1e-12 |
| meandev | 200 | 516 ms | 3,687 ms | — | 7.1× | = numpy to 1e-12 |
| weighted | 20 | 29 ms | — | — |  | = numpy to 1e-12 |
| weighted | 200 | 133 ms | — | — |  | = numpy to 1e-12 |
| weighted | 2000 | 880 ms | — | — |  | = numpy to 1e-12 |
| median | time 20 s | 59 ms | 268 ms | 219 ms | 3.7× | = pandas, bit for bit |
| median | time 200 s | 79 ms | 354 ms | 266 ms | 3.4× | = pandas, bit for bit |
| median | time 2000 s | 162 ms | 470 ms | 289 ms | 1.8× | = pandas, bit for bit |
| quantile | time 20 s | 64 ms | 278 ms | 214 ms | 3.3× | = pandas, bit for bit |
| quantile | time 200 s | 88 ms | 347 ms | 265 ms | 3.0× | = pandas, bit for bit |
| quantile | time 2000 s | 166 ms | 441 ms | 292 ms | 1.8× | = pandas, bit for bit |
| rank | time 20 s | 65 ms | 245 ms | 228 ms | 3.5× | = pandas, bit for bit |
| rank | time 200 s | 90 ms | 344 ms | 294 ms | 3.3× | = pandas, bit for bit |
| rank | time 2000 s | 185 ms | 452 ms | 328 ms | 1.8× | = pandas, bit for bit |
| cov | time 20 s | 38 ms | 66 ms | — | 1.7× | max rel. error vs exact: Weir 6e-14, pandas 3e-08 |
| cov | time 200 s | 39 ms | 64 ms | — | 1.7× | max rel. error vs exact: Weir 1e-14, pandas 3e-10 |
| cov | time 2000 s | 39 ms | 66 ms | — | 1.7× | max rel. error vs exact: Weir 6e-14, pandas 6e-11 |
| corr | time 20 s | 42 ms | 87 ms | — | 2.1× | max rel. error vs exact: Weir 6e-14, pandas 8e-08 |
| corr | time 200 s | 45 ms | 96 ms | — | 2.2× | max rel. error vs exact: Weir 7e-15, pandas 1e-08 |
| corr | time 2000 s | 39 ms | 85 ms | — | 2.2× | max rel. error vs exact: Weir 8e-14, pandas 1e-09 |
| slope | time 20 s | 37 ms | 84 ms | — | 2.3× | max rel. error vs exact: Weir 6e-14, pandas 4e-08 |
| slope | time 200 s | 36 ms | 90 ms | — | 2.5× | max rel. error vs exact: Weir 8e-15, pandas 3e-08 |
| slope | time 2000 s | 37 ms | 91 ms | — | 2.5× | max rel. error vs exact: Weir 6e-14, pandas 1e-09 |

Live, per tick: through Python (`update`, one call per tick) and inside the engine (the row schedule in Rust, `warmup` over the whole column).

| op | window | `update` | in the engine |
|---|---|---:|---:|
| median | 20 | 6.1 µs | 71 ns |
| quantile | 20 | 6.2 µs | 71 ns |
| rank | 20 | 6.2 µs | 76 ns |
| cov | 20 | 6.0 µs | 38 ns |
| corr | 20 | 6.3 µs | 49 ns |
| slope | 20 | 6.8 µs | 35 ns |
| meandev | 20 | 6.1 µs | 75 ns |
| weighted | 20 | 6.1 µs | 36 ns |

<!-- rolling_bench 1000000:end -->

<!-- rolling_bench 10000000:begin -->

## Rolling order statistics, co-moments and filters (design 0019), 10,000,000 ticks

Generated by `python bench/rolling_bench.py` (10,000,000 ticks, one a second, prices on a cent grid with 200 NaN; best of 3; one thread). Python 3.13.18, pandas 3.0.5, Polars 2.2.0, x86_64, 4 CPUs.

Backtest of the whole column. "Faster" is the faster of pandas and Polars divided by Weir (above 1: Weir is faster). "—": the library has no such operator (Polars has no time-window covariance, correlation or regression, and no mean deviation or weighted sum; pandas has no weighted sum, and its mean deviation is a Python `apply`, timed once).

| op | window | Weir | pandas | Polars | faster | check |
|---|---|---:|---:|---:|---:|---|
| median | 20 | 655 ms | 2,769 ms | 2,295 ms | 3.5× | = pandas, bit for bit; Polars differs (its NaN handling) |
| median | 200 | 814 ms | 3,513 ms | 2,624 ms | 3.2× | = pandas, bit for bit; Polars differs (its NaN handling) |
| quantile | 20 | 661 ms | 2,831 ms | 2,152 ms | 3.3× | = pandas, bit for bit |
| quantile | 200 | 860 ms | 3,506 ms | 2,646 ms | 3.1× | = pandas, bit for bit |
| rank | 20 | 785 ms | 2,570 ms | 2,285 ms | 2.9× | = pandas, bit for bit |
| rank | 200 | 937 ms | 3,385 ms | 2,843 ms | 3.0× | = pandas, bit for bit |
| cov | 20 | 347 ms | 838 ms | 192 ms | 0.6× | max rel. error vs exact: Weir 4e-14, pandas 1e-08, Polars 2e-12 |
| cov | 200 | 353 ms | 848 ms | 206 ms | 0.6× | max rel. error vs exact: Weir 1e-13, pandas 7e-10, Polars 2e-12 |
| corr | 20 | 357 ms | 1,075 ms | 225 ms | 0.6× | max rel. error vs exact: Weir 3e-14, pandas 5e-06, Polars 2e-12 |
| corr | 200 | 304 ms | 1,007 ms | 218 ms | 0.7× | max rel. error vs exact: Weir 1e-13, pandas 3e-07, Polars 2e-12 |
| slope | 20 | 307 ms | 980 ms | 372 ms | 1.2× | max rel. error vs exact: Weir 4e-14, pandas 1e-05, Polars 2e-12 |
| slope | 200 | 326 ms | 1,080 ms | 418 ms | 1.3× | max rel. error vs exact: Weir 1e-13, pandas 6e-07, Polars 2e-12 |
| meandev | 20 | 770 ms | 34,296 ms | — | 44.5× | = numpy to 1e-12 |
| meandev | 200 | 5,426 ms | 35,817 ms | — | 6.6× | = numpy to 1e-12 |
| weighted | 20 | 317 ms | — | — |  | = numpy to 1e-12 |
| weighted | 200 | 1,363 ms | — | — |  | = numpy to 1e-12 |
| median | time 20 s | 657 ms | 2,769 ms | 2,305 ms | 3.5× | = pandas, bit for bit; Polars differs (its NaN handling) |
| median | time 200 s | 833 ms | 3,683 ms | 2,693 ms | 3.2× | = pandas, bit for bit; Polars differs (its NaN handling) |
| quantile | time 20 s | 671 ms | 2,793 ms | 2,107 ms | 3.1× | = pandas, bit for bit |
| quantile | time 200 s | 851 ms | 3,460 ms | 2,577 ms | 3.0× | = pandas, bit for bit |
| rank | time 20 s | 726 ms | 2,556 ms | 2,383 ms | 3.3× | = pandas, bit for bit |
| rank | time 200 s | 981 ms | 3,473 ms | 2,967 ms | 3.0× | = pandas, bit for bit |
| cov | time 20 s | 449 ms | 756 ms | — | 1.7× | max rel. error vs exact: Weir 2e-14, pandas 1e-08 |
| cov | time 200 s | 422 ms | 831 ms | — | 2.0× | max rel. error vs exact: Weir 1e-13, pandas 7e-10 |
| corr | time 20 s | 531 ms | 1,103 ms | — | 2.1× | max rel. error vs exact: Weir 2e-14, pandas 5e-06 |
| corr | time 200 s | 497 ms | 1,253 ms | — | 2.5× | max rel. error vs exact: Weir 9e-14, pandas 3e-07 |
| slope | time 20 s | 488 ms | 1,300 ms | — | 2.7× | max rel. error vs exact: Weir 2e-14, pandas 1e-05 |
| slope | time 200 s | 416 ms | 1,043 ms | — | 2.5× | max rel. error vs exact: Weir 1e-13, pandas 6e-07 |

Live, per tick: through Python (`update`, one call per tick) and inside the engine (the row schedule in Rust, `warmup` over the whole column).

| op | window | `update` | in the engine |
|---|---|---:|---:|
| median | 20 | 6.5 µs | 71 ns |
| quantile | 20 | 6.2 µs | 73 ns |
| rank | 20 | 6.2 µs | 77 ns |
| cov | 20 | 6.1 µs | 39 ns |
| corr | 20 | 6.1 µs | 42 ns |
| slope | 20 | 6.6 µs | 39 ns |
| meandev | 20 | 6.3 µs | 78 ns |
| weighted | 20 | 5.9 µs | 36 ns |

<!-- rolling_bench 10000000:end -->

**Reading the design 0019 tables.** Order statistics are 1.7–3.6× faster than the faster of pandas and Polars at
every window and size, bit for bit equal to pandas; the gap narrows at n = 2,000, where moving the sorted window
starts to show (design 0019, D2). Regression slopes and time-window co-moments are faster too. **Count-window
`rolling_cov` and `rolling_corr` are slower than Polars**, by 1.3–1.7×: Polars keeps raw sums (`Σx`, `Σxy`, …),
which cost fewer divisions per tick than Weir's shifted Welford updates and periodic exact recompute (D5), and their
error against exact arithmetic is about 100× Weir's here (pandas', from the same kind of sums, about 10⁵×). Design
0019's target (no slower than the faster of the two at n ≤ 2,000) is missed on those two rows; Weir keeps the
accurate algorithm. `rolling_meandev` and `rolling_weighted` are O(n) per tick by design (§3.3, §3.4).

## Data checks (design 0028, phase 1)

`python bench/data_checks.py`: `make_panel(50_000, 200, 0.15)` (1,495,748 rows), 15-minute OHLC with listings and delistings, plus a `volume` column with 1% zeros; rust engine, best of 5. A signal backtest and loading run no check (D1); a strategy or portfolio backtest runs the bar checks once on its layout and W0934 on its fills. The budget is 1% of a strategy backtest (D10). The time inside the checks is measured within the backtest's own run, because the run-to-run noise of a 1-second backtest is larger than 1%.

| step | time | note |
|---|---:|---|
| load: panel.grid(panel.from_long(df, {})) | 19.3 ms |  |
| signal backtest (no check) | 87.8 ms |  |
| bar checks W0931-W0933 (and reading `volume`) | 5.6 ms |  |
| bar checks, 10% of the bars missing their low | 14.9 ms | 149,232 false candidates |
| W0934 on the strategy's bars, 1% of the bars dry | 7.8 ms | 6,617 fills |
| W0934 on the strategy's bars, none dry | 0.9 ms |  |
| strategy backtest | 1,024.3 ms |  |
| strategy backtest: inside the checks | 12.7 ms | 1.24% of the backtest |
| portfolio backtest | 995.3 ms |  |
| portfolio backtest: inside the checks | 9.2 ms | 0.92% of the backtest |
| weir.check_data(df) | 69.2 ms | 1,495,748 rows |
| one instrument: the bar checks alone (a fresh index) | 9.6 ms | 2,000,000 rows |
| one instrument, 1% of the bars dry: strategy backtest | 483.8 ms |  |
| one instrument, 1% of the bars dry: inside the checks | 20.8 ms | 4.31% of the backtest |
| one instrument, none dry: strategy backtest | 471.0 ms |  |
| one instrument, none dry: inside the checks | 11.1 ms | 2.36% of the backtest |

## Reading the trade (design 0036, phase 4)

`python bench/trade_bench.py`: one bracketed strategy (an EMA cross, a stop and a target relative to the entry) without a `Trade`, with an exit that reads one field (`trade.bars`), and with one that reads five through a rolling mean and a lag (a feedback region of 13 nodes). The time is the engine's own, best of 3 for the Rust engine and 1 run for the Python engine, on a shared 4-core cloud machine.

| Engine | Rows | Version | Trades | Time | ns a bar | Against none |
|---|---|---|---|---|---|---|
| rust | 1,000,000 | none | 3,382 | 171.5 ms | 171.5 | 1.00x |
| rust | 1,000,000 | one read | 4,543 | 253.4 ms | 253.4 | 1.48x |
| rust | 1,000,000 | five reads | 3,840 | 340.0 ms | 340.0 | 1.98x |
| rust | 10,000,000 | none | 33,564 | 1,733.7 ms | 173.4 | 1.00x |
| rust | 10,000,000 | one read | 45,564 | 2,578.2 ms | 257.8 | 1.49x |
| rust | 10,000,000 | five reads | 38,418 | 3,418.7 ms | 341.9 | 1.97x |
| rust, live rows | 200,000 | none | | 89.1 ms | 445.3 | 1.00x |
| rust, live rows | 200,000 | one read | | 120.8 ms | 604.2 | 1.36x |
| rust, live rows | 200,000 | five reads | | 131.6 ms | 658.2 | 1.48x |
| python | 1,000,000 | none | 3,382 | 18,151.2 ms | 18,151.2 | 1.00x |
| python | 1,000,000 | one read | 4,543 | 30,210.8 ms | 30,210.8 | 1.66x |
| python | 1,000,000 | five reads | 3,840 | 41,087.5 ms | 41,087.5 | 2.26x |

- The nodes between the trade and the broker run one bar at a time instead of a block at a time (design 0036, D11). The indicators still run as columns, so the cost is set by how much of the program reads the trade, not by its size.
- The Python engine isn't timed at 10,000,000 rows: it holds every column as Python floats, about 20 GB by their count, more than the machine's memory.
- A strategy without a `Trade` takes 2 to 3% longer than before the broker's step was split in two (168 ms against 173 ms at 1,000,000 rows, five runs of each in turn).

## Backtests in chunks (design 0032)

`python bench/chunked_bench.py single 100000000 --hash`, and `panel 5000 250` for the one-year minute panel. The table and what it shows are in [design 0032, §9](../docs/design/0032-chunked-input.md#9-phases-1-to-3-as-built).

The panel schedule's block size (`BLOCK_CELLS`, 2^18 cells) was run on six panels of 1M to 2M cells (20 to 3,000 instruments) against the unblocked schedule before it: every one was faster (4% to 34%) with less memory. Other sizes were not compared.
