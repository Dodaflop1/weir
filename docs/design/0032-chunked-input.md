# Design: backtests over data larger than memory, read from Parquet in chunks (LUC-93)

Status: **proposed, awaiting the owner's approval.** No code until it is approved. The questions for the owner are in §7. A throwaway prototype, not committed, is measured in §3.

## 1. Problem

Every backtest loads the whole frame into memory, then hands contiguous columns to the engine. The engine doesn't need that:

- the single-instrument batch schedule already runs in blocks of 1,024 ticks, carrying kernel state from block to block exactly as from tick to tick (LUC-25, `engine/src/batch.rs`);
- no op may look ahead, so no node needs any row after the current one.

The whole-history copy is a property of the API around the engine, not of the computation.

It is also the limit on what Weir can run. Case study 3b (7.5M panel rows) adds 3.0 GB to the process for one backtest, about 400 bytes per row (0004 §12). A panel of every US-listed stock's one-minute bars is about 8,000 instruments × 390 bars × 252 days, roughly **790M rows a year**. At 400 bytes a row that is about 300 GB a year, and the raw OHLCV columns alone are 30 GB a year. No laptop holds that. The same data split into time-ordered chunks of a million rows needs a few hundred MB at any moment.

**Goal:** `backtest` over a Parquet dataset in time order, chunk by chunk, with memory bounded by the chunk size and the number of instruments, not by the history. The guarantees must hold unchanged:

- a chunked run is bit for bit the in-memory backtest of the same rows;
- the result equals a live run's `warmup` of those rows;
- Rust == Python.

## 2. Decisions to approve

- **D1. One reader, in Python, on pyarrow.**
  - `weir.read_parquet(path, *, columns=None, chunk_rows=1_000_000, filters=None)` returns a `Chunks` source: an iterator of Arrow record batches in file order, with the schema and the row count from the metadata.
  - `path` is a file, a directory or a list of files (a pyarrow dataset), read in the order given and sorted by name for a directory.
  - Polars `scan_parquet(...).collect_batches()` and any iterable of Arrow batches or pandas frames are accepted too, as `weir.chunks(iterable)`.
  - Weir writes no Parquet decoder of its own. pyarrow is already the frame-input dependency (`python/weir/frames.py`), and it stays optional: `read_parquet` imports it lazily, as now.
- **D2. Same entry points, a new kind of input.**
  - `sig.backtest(weir.read_parquet(...))` works for signals, strategies and portfolios, on one instrument or on a long panel.
  - What changes is the result (D5). There is no separate `backtest_chunked`, so sweeps (0017) and every later design take a `Chunks` wherever they take a frame.
  - **Sweeps.** Today a sweep prepares one layout and runs many programs over it, in worker processes (0017 D2, §5.3). Chunked, each worker reads the data once, chunk by chunk, and runs its share of the settings over each chunk, holding one `BatchRun` per setting. That multiplies the state and chunk-output terms of the memory bound by the settings a worker holds, and the whole bound by the workers (D6). Workers can bound it by taking settings in groups, at one re-read of the data per group.
- **D3. The engine gets a resumable batch run.** This is the only engine change. Rust:
  - `Program::batch_run() -> BatchRun`, with `BatchRun::run(&mut self, inputs, out) -> Result<Overflows, TickError>`;
  - `Program::panel_batch_run(lanes) -> PanelBatchRun`, with `run(inputs, row, lane, rows, out)` (the arguments of `backtest_panel_long`, for one chunk) and `add_lanes(n)`.

  Each call runs the existing blocked schedule over one chunk, starting from the state the previous call left. `Program::backtest` becomes `batch_run().run(all)`, so one code path remains. C gets the matching `weir_batch_run_*` entry points, and Python's `RustProgram` and `PyProgram` get `batch_run()`.

  **The Python reference engine is the oracle, decided here.** `PyProgram.batch_run()` keeps the node states `PyProgram.batch` builds today (and, for panels, `batch_panel_long`'s per-lane states) between calls, instead of starting fresh, and runs its existing column code over each chunk. Rust == Python is then checked chunk by chunk on the same chunkings (§4), as it is for whole runs today.

  **No IR change.** No op, no IR version, no fingerprint and no snapshot format changes. A `BatchRun` is a schedule over the same program.
- **D4. A chunk boundary is a block boundary.** Nothing else changes in the schedule, so bit-for-bit follows from what is already tested: results never depend on the block size (`run_blocked`, `tests/test_guarantees.py`).

  A panel chunk never splits a timestamp. The reader cuts at the last complete timestamp and carries the remainder into the next chunk, because `cs_*` ops and the portfolio need the whole cross-section of a row (0004 D3).

  This means **the panel batch schedule must be blocked in time.** Today it gathers each lane's present cells over the whole history and runs each node over the lane's whole slice; 0004 §9 says "the panel schedule is not blocked in time; its memory is the number of present cells times the number of live buffers". Under D3 each lane keeps its kernel state between calls, and a chunk is gathered per lane, run, and scattered back, with the same order of operations per lane as today.
- **D5. Results stream out; only small things are kept.**

  A chunked backtest returns a `ChunkedResult`. In memory it keeps only what grows with instruments, trades and *periods*, never with rows:

  - **Per-bar equity is not kept.** For a single instrument the equity curve has one value per row, and for a panel one per timestamp; at minute bars over years either is large. The 1B-row benchmark (§5) would need about 16 GB for equity and its index. Per-bar equity, the account's included, goes to `out=` with the other per-row outputs.
  - **Per-period bins are kept instead:** each period's closing equity on `stats()`'s `freq` grid, as sweeps keep them (0017 D6, D16). That is 2,520 values for ten years of business days.
  - **`stats()`** is computed from those bins plus O(1) accumulators fed at bar resolution, wherever `Result.stats()` reads per-bar equity: the running peak and maximum drawdown, the first ruined bar, and the bar count for the two halves, taken from the pre-pass or the Parquet metadata. It must equal `Result.stats()` on the same rows exactly, and that is tested (§4). `stats(freq=None)`, per-bar statistics, needs `out=` and reads it back chunk by chunk.
  - **Trades,** built incrementally from each chunk's rows, with an open trade carried to the next chunk.
  - **Overflow and warning counts.**

  With no `out=`, the per-row outputs are dropped. A signal's `ChunkedResult` without `out=` has only the counts, so the user can tell nothing was kept.

  Asking for per-row outputs in memory (`out=None, keep=True`) is allowed. It costs what it costs today, and the docs say so.
- **D6. Memory bound, stated and tested.** Peak memory added by a chunked backtest is at most about

  `workers × [ chunk_rows × (inputs + settings × (live buffers + outputs)) × 8 B + settings × lanes × state + settings × (periods × 8 B + trades) ]`

  - `workers` and `settings` are 1 for a plain backtest. For a sweep they are its worker processes and the settings each holds at once (D2).
  - `chunk_rows` defaults to 1M.
  - `live buffers` is the program's buffer plan (`batch::plan`).
  - `state` is the per-lane kernel state, including windows: a 20-bar window is 20 doubles per lane, and a time window is the documented allocation exception.

  The default chunk is about 0.4 GB for a panel strategy at 0004 §12's 400 bytes a row, and about 0.1 GB for a plain signal on one instrument.

  `read_parquet(..., memory="2GB")` picks `chunk_rows` from the program's plan instead.
- **D7. Whole-history steps move to a key-only pre-pass.** No *op* needs the whole history, because there is no lookahead. But a few Python steps around the engine read the whole frame today. A chunked run handles each of them as follows:

  | step | today | chunked |
  |---|---|---|
  | lane order: first timestamp, then name (0004 §4, §11) | from the grid | **from the pre-pass:** each instrument's first timestamp, ties broken by name. Numbering lanes as they arrive would be wrong when two instruments list at the same timestamp in reverse name order. That changes lane-order `cs_*` sums and the portfolio's fill order (0015 §5.4), so chunked would differ from in-memory. A planted bug numbers lanes in arrival order (§4) |
  | lane count, for `reserve_lanes` and "more instruments than sleeves" | from the grid | from the pre-pass |
  | delisting flags: a lane's last row before the panel's last timestamp (0004 §10) | from the grid | from the pre-pass: each lane's last timestamp |
  | W0901 and W0902 (panel-wide statistics) | from the grid | from the pre-pass |
  | `Category` labels numbered over the sorted history (0004 §11) | from the column | from the pre-pass: the distinct values of the category columns |
  | spacing checks (0018 §11 `warmup`; `bar=` in 0022 and 0023) | whole column first | checked per chunk, with the previous chunk's last timestamp carried, so an error names the same first row |
  | `_split` / `_cash` columns (0020 §4.2) and `funding_per_bar` (0022 §5.1), whole-frame joins in Python | joined once | read as 0023 event inputs (D8). Until then, joined per chunk with an event that falls in a gap carried to the lane's next present row, as `split_column` already folds it |
  | 0020's pending-action overflow, "raised before running" | scans the action table | the same: the action table is an event table, small and read whole (D8) |

  The pre-pass reads only the timestamp, instrument and category columns, with Parquet's column projection, and keeps **per-lane aggregates**: first and last timestamp, count, distinct categories. That is O(instruments), not the keys themselves. For the minute-bar panel the pre-pass reads about 12 GB of keys a year and keeps about 8,000 entries.

  Everything after the run that is post-hoc stays post-hoc, over `out=`, not in memory:
  - 0017 §17's shifted random-entry control, which needs the real run's fills and each instrument's room R, so a second run over the data;
  - 0021's `weir.capacity` sweep over capital.

  Both are already multi-run, so chunking costs them one re-read per run and nothing else.
- **D8. Event tables are read whole; bars are chunked.** 0023's event inputs (and 0020's actions and 0022's funding through them) are sparse tables. They are small next to the bars: corporate actions for every US stock over 20 years are on the order of hundreds of thousands of rows (an estimate).

  0023's batch path (§5.1) runs its subprogram column-wise over the whole event table, then a forward cursor maps each row to its last visible event. Chunked, that pass runs once up front, and the cursor's position becomes part of `BatchRun`'s state, so each chunk continues it. It is the same cursor, the same comparison `end(t) ≥ known_at + delay` and the same order. W0918 ("events for an instrument with no rows") is decided after the last chunk.

  An event table too large to hold is out of scope (§8).
- **D9. Ordering is checked, never fixed silently.**
  - In memory, a panel frame not sorted by time is reordered once (0004 §12). A chunked source can't be reordered without reading it all, so it must already be in time order: single instrument by timestamp, panel by timestamp. Within a timestamp, rows may come in any instrument order, as `backtest_panel_long` already allows: lanes are numbered by the pre-pass (D7), not by row order, so this order doesn't matter.
  - The engine already rejects out-of-order cells (`CellsOutOfOrder`) and timestamps that go back. Across chunks, the first row of a chunk is checked against the last of the previous one, with the same errors.
  - The error message says how to sort the dataset (`pyarrow.dataset` or Polars `sink_parquet`).
- **D10. Parquet read options are fixed by Weir.** The prototype found that `pyarrow.parquet.ParquetFile.iter_batches` with the default `pre_buffer=True` keeps every column chunk it has read until the iterator ends. Memory then grows by the whole file (§3). Both paths are covered:

  - **files:** `ParquetFile.iter_batches` is given `pre_buffer=False`;
  - **directories and lists of files,** read through `pyarrow.dataset`: the scanner is given `fragment_scan_options=ParquetFragmentScanOptions(pre_buffer=False)`, since its default is also `True` (checked on pyarrow 26.0.1).

  The memory test (§5) runs both paths and would catch a regression.

## 3. The prototype (not committed)

**Machine:** Linux 6.18.44, Intel Xeon @ 2.10 GHz, 4 vCPUs, 15 GB RAM, Python 3.13.18, pyarrow 26.0.1, the engine at `c853f68` (main).

**Data:** a 50M-row single-instrument file (`high`, `low`, `close`, `vol`; 1.66 GB on disk, row groups of 1M), made with `bench/bench.py`'s `make_data`.

**Method:** each mode runs in its own process, which reports peak RSS (`getrusage`) and a SHA-256 of the output column.

- *Full* reads the file with `pq.read_table`, then calls `Signal.backtest`.
- *Chunked* reads with `iter_batches` and feeds each batch to `sig.live().warmup(...)`. That is today's only way to carry state across calls: it uses the **row** schedule, which D3 replaces with the batch schedule.

| signal | mode | time | peak RSS (193 MB after imports) | output hash |
|---|---|---:|---:|---|
| `ut_bot` | full | 4.8 s (95 ns/row) | **4,698 MB** | `32017e962e141d55` |
| `ut_bot` | chunks of 1M, `pre_buffer` default | 11.4 s | 1,503 MB | `32017e962e141d55` |
| `ut_bot` | chunks of 1M, `pre_buffer=False` | 14.6 s (293 ns/row) | **373 MB** | `32017e962e141d55` |
| `zscore_100` | full | 2.4 s (47 ns/row) | **2,261 MB** | `940be00b5bde9328` |
| `zscore_100` | chunks of 1M, `pre_buffer=False` | 3.8 s (77 ns/row) | **279 MB** | `940be00b5bde9328` |
| `zscore_100` | chunks of 100k, `pre_buffer=False` | 3.2 s (64 ns/row) | **249 MB** | `940be00b5bde9328` |

What it shows:

- **Bit for bit.** Chunked output equals the full backtest's on both signals and at both chunk sizes. That holds even through the row schedule, which is the batch == live guarantee at work.
- **Memory is bounded by the chunk:** 56–180 MB above the imports, flat over 50 chunks (RSS sampled every 10 chunks), against 2.1–4.5 GB for the full load. With the default `pre_buffer`, RSS grew by about 24 MB per chunk, the size of the columns read. Hence D10.
- **The row schedule is the wrong engine for it:** 1.6–3× slower than the full backtest including the read. The 293 ns/row for `ut_bot` is not broken down. It is the row schedule's per-tick cost (`Stream::update_into` in a compiled loop measured 150–208 ns for `ut_bot` on the two hosts of 0001 §8.2), plus `LiveSignal.warmup`'s Python work per chunk, the Arrow-to-numpy conversions, the read and the hashing. Reading alone is 5–12 ns/row here: a loop that only converts the batches to numpy takes 0.24 s for one column and 0.61 s for three, over 50M rows. D3's resumable batch run should bring a chunked run to the full backtest's cost plus reading, because a chunk boundary is a block boundary. That is the expectation to verify, not a measurement.

**What the prototype does not test:** D3's `BatchRun` and D4's time-blocked panel schedule don't exist yet, so it shows that chunking bounds memory and keeps the bits through today's row schedule, not the speed or the panel behaviour of the proposed engine path. The machine is host A of 0001 §8.2.

Panels were not prototyped. Running them chunked needs D4's time-blocked panel schedule, which is the main engine work. `LivePanel.warmup` steps one timestamp at a time from Python and is too slow to stand in. The panel memory bound in D6 is derived from 0004 §12's measured 400 bytes per row.

## 4. Guarantees under chunking

- **Batch == live.** Unchanged in kind: a `BatchRun` is the batch schedule with its state kept between calls, and a chunk boundary is a block boundary (D4). The guarantee tests add: random programs × random chunkings (lengths 1, 2, `BLOCK - 1`, `BLOCK`, `BLOCK + 1`, random) must equal the single-call backtest and a `Stream` fed the same rows, bit for bit, including overflow reports. On panels, random chunkings at timestamp boundaries must equal `backtest_panel_long` over all rows, and the dense run.
- **Rust == Python.** `PyProgram.batch_run()` is the reference: the same chunks give the same bits, and the goldens run chunked through both.
- **No lookahead.** Strengthened rather than weakened: a chunk physically cannot see a later chunk. The planted-bug suite adds a kernel whose state isn't kept between calls (fresh state per chunk), caught by chunked == whole. It also adds a panel lane renumbered per chunk, caught by the goldens.
- **No allocation or panic on the tick path.** Unchanged, since live doesn't change. `BatchRun::run` allocates only its block buffers, at the first call or when a call brings more lanes.
- **MSRV 1.66.** `BatchRun` is plain Rust with no new dependency.
- **No IR change.** Saved programs, fingerprints, snapshots and goldens are untouched (D3).
- **Results:** `ChunkedResult.stats()` equals `Result.stats()` on the same rows, and its trades equal `Result.trades`, exactly, on random strategies, portfolios and chunkings, including chunks that split an open trade or a period bin.
- **More planted bugs:** lanes numbered in arrival order instead of from the pre-pass (D7), caught by chunked == in-memory on panels whose instruments list at the same timestamp out of name order; and a period bin closed at a chunk boundary instead of at the period's end.

## 5. Benchmark plan

- **`bench/chunked_bench.py`, a new benchmark:**
  - single instrument: 10M, 100M and 1B rows, generated to Parquet once and cached outside the repository;
  - panel: 5,000 instruments × 390 bars × 250 days (about 490M rows, one synthetic year of minute bars) with listings, delistings and gaps.
  - Columns: full in-memory backtest where it fits, chunked at 100k, 1M and 10M rows.
  - It reports time per row and peak RSS, and the output hash against the full run where the full run fits.
- **Memory test in CI** (small): a 5M-row file at `chunk_rows=100_000` must not grow peak RSS by more than 2× the D6 bound. The Rust test `engine/tests/panel_memory.rs` gets a chunked variant with its counting allocator: peak independent of the number of chunks.
- **Pass criteria:**
  - chunked at 1M rows within 1.2× of the full backtest's time on single instruments, reading included;
  - the panel strategy's peak within the D6 bound;
  - the one-year minute panel completes on a 16 GB machine;
  - bit for bit everywhere.

## 6. Phases

1. `BatchRun` for single instruments (Rust, C, both Python engines), `read_parquet`, and `ChunkedResult` for signals and strategies, with `out=`. Guarantee tests, D10.
2. The time-blocked panel batch schedule and `PanelBatchRun`. Re-measure 0004 §12's table: in memory it should not get slower or bigger.
3. The pre-pass (D7), panel `ChunkedResult` (account per timestamp, trades) and portfolios.
4. Event inputs chunked (D8), once 0023 lands. Sweeps over chunks (D2).

## 7. Questions for the owner

1. **Require Parquet files already sorted by time?** Recommended: yes. Sorting data larger than memory is a job for the tool that wrote it, and Weir says how in the error message (D9). Within a timestamp, instruments may come in any order.
2. **Drop the per-row outputs when no `out=` path is given?** Recommended: yes, by default. Keeping them in memory defeats the point of reading in chunks. The result still has the statistics, the trades and per-period equity, and says that nothing per row was kept. `keep=True` brings the per-row outputs back, at today's memory cost.
3. **Read the key columns twice?** Recommended: yes. Lane order, delistings and the panel warnings need each instrument's first and last timestamp before the run starts (D7). A pass over just the timestamp and instrument columns costs one extra read of those columns, about 12 GB a year for the minute-bar panel, and keeps one entry per instrument.
4. **Build order.** Recommended: single instruments first (phase 1), then the time-blocked panel schedule (phase 2). The panel schedule is the main engine change, and phase 1 proves the API and the guarantees before it.

## 8. Out of scope

- Reading other formats natively (CSV, Arrow IPC, databases). Any iterable of Arrow batches works through `weir.chunks`.
- Event tables larger than memory.
- Parallel chunks: chunks are sequential by construction. Running instruments in parallel is #4.
- Re-sorting unsorted datasets (D9).
- Out-of-core result analysis beyond trades and stats: `out=` is a Parquet file for the user's own tools.
