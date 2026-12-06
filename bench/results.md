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

## Long panels: the batch schedule in tiles

LUC-57 moved panel backtests from the dense timestamps × instruments grid (`batch_panel`) to the long
layout of present cells (`batch_panel_long`). On a sparse panel that saves memory and time; on a nearly
dense one the long entry point was measurably slower, and parameter sweeps on such a panel spent most of
their time in it (LUC-68: 834 s for 20,000 settings on the dense layout, 1,042 s on the long one). The
long batch schedule now runs in *tiles* of about 32,768 cells, and it is faster than the dense grid ever
was on that panel. Outputs are unchanged bit for bit.

```bash
python scripts/build_engine.py
python bench/panel_long_bench.py                 # this build
python bench/panel_long_bench.py --lib OLD.so    # and another build of the engine library, interleaved
```

The panel and the strategy are `bench/sweep_bench.py`'s daily row: 200 instruments × 2,610 business
days, 484,375 present cells (92.8% of the grid), UT Bot with one sleeve per instrument (5 inputs, 20
outputs), Rust engine. The script runs one backtest, records the arrays it hands the engine, and then
times the engine calls alone on them, 30 rounds, every build and entry point interleaved in one process
(this VM's timings drift by ±10% from one process to the next, more than the differences between
some of the variants tried). Every call's outputs are checked bit for bit against the first's.

| Engine call | Before (the LUC-57 merge) | After |
|---|---:|---:|
| `batch_panel_long` (the long layout; what backtests call) | 159.3 ms (min 154.0) | **94.5 ms** (min 84.7) |
| `batch_panel` (the dense grid, for comparison) | 139.3 ms (min 131.3) | 140.8 ms (min 128.9) |

Medians of 30 rounds, one core of the 4-vCPU cloud VM. End to end, on the sweep (`bench/sweep_bench.py
daily5000 --settings 2000`, 4 workers, the same VM, the sweep's branch with each engine build):

| Sweep, 2,000 settings | Time, 4 workers | Per setting | Largest worker |
|---|---:|---:|---:|
| Before | 104.5 s | 52.2 ms | 325 MB |
| After | **59.4 s** | **29.7 ms** | 224 MB |

At 29.7 ms per setting, the 20,000-setting row would take about 600 s (projected, not run), against
834 s on the dense layout and 1,042 s on the long one before.

**Where the time went.** Timed inside the engine, the two entry points spent the same ~95 ms running
the nodes: both ran every node over every lane's present rows, gathered lane after lane into one column
per node. The difference was moving data between layouts. The long layout's cells are timestamp-major,
the nodes' columns lane-major, so the input gather (5 columns) and the output scatter (20 columns)
were transposes that took a cache miss per value: about 19 ms for the layout and the gather and 47 ms
for the scatter, against 12 ms and 32 ms for the dense grid's lane-major copies (which `panel.lay_out`
had already transposed in Python).
Two cheaper fixes did not help in a real call: walking the cells in their own order (sequential on the
long side; the lane side is then 200 streams that each advance one value per row) cuts the scatter by a
third to a half on a warm buffer but not on the freshly allocated output a call writes, where each page fault evicts
the 200 streams; and blocking the transpose by rows changed nothing measurable.

**What changed** (`engine/src/panel.rs`). The long schedule cuts the grid rows into tiles of about
32,768 cells (cut between rows, so memory still follows the cells, not the grid) and runs every node
over a tile before the next tile, lane after lane within it, as the single-instrument schedule runs in
blocks of rows. Because the cells are timestamp-major, a tile's cells are one contiguous range of the
long columns, and its lane-after-lane steps a permutation of that range: the gather and the scatter are
transposes within a few hundred kilobytes, and the scatter writes each output straight into the
caller's array. Every node's columns are a tile long, so they stay in cache from one node to the next,
and the engine's buffers are a tile long instead of the whole panel. Kernel state carries from one
tile to the next exactly as from one row to the next: per-lane kernels as before, a `cs_account`'s
last value of each lane and a portfolio's state now held across tiles. 16,384 to 65,536 cells per tile
ran within noise of each other; 131,072 was about 25% slower. With many instruments a tile also holds about
64 steps of each, so that a node's work on a lane outweighs the call. The dense entry point runs as one
tile, as before. The tests run the long layout against the dense grid at tile sizes from 1 cell (a
tile per row) to 61, portfolios and planted bugs included.

`backtest_panel_long` also checks timestamp inputs in one pass in the cells' order, each lane against
its own last value; the lane-by-lane pass that names the error, as `backtest_panel` would, runs only
when that finds one. (This panel's program has no timestamp input, so it plays no part above.)
