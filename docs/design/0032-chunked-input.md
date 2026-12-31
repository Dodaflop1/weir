# Design: backtests over data larger than memory, read from Parquet in chunks (LUC-93)

Status: **Approved (owner, 11 Dec 2026)**, with every recommended answer of §7. A throwaway prototype, not committed, is measured in §3.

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

## 7. Owner's decisions, 11 Dec 2026

Every question was accepted as recommended.

1. **Require Parquet files already sorted by time?** Decided: yes. Sorting data larger than memory is a job for the tool that wrote it, and Weir says how in the error message (D9). Within a timestamp, instruments may come in any order.
2. **Drop the per-row outputs when no `out=` path is given?** Decided: yes, by default. Keeping them in memory defeats the point of reading in chunks. The result still has the statistics, the trades and per-period equity, and says that nothing per row was kept. `keep=True` brings the per-row outputs back, at today's memory cost.
3. **Read the key columns twice?** Decided: yes. Lane order, delistings and the panel warnings need each instrument's first and last timestamp before the run starts (D7). A pass over just the timestamp and instrument columns costs one extra read of those columns, about 12 GB a year for the minute-bar panel, and keeps one entry per instrument.
4. **Build order.** Decided: single instruments first (phase 1), then the time-blocked panel schedule (phase 2). The panel schedule is the main engine change, and phase 1 proves the API and the guarantees before it.

## 8. Out of scope

- Reading other formats natively (CSV, Arrow IPC, databases). Any iterable of Arrow batches works through `weir.chunks`.
- Event tables larger than memory.
- Parallel chunks: chunks are sequential by construction. Running instruments in parallel is #4.
- Re-sorting unsorted datasets (D9).
- Out-of-core result analysis beyond trades and stats: `out=` is a Parquet file for the user's own tools.

## 9. Phases 1 to 3 as built

**The engine.** `Program::batch_run()` gives a `BatchRun` and `Program::panel_batch_run(lanes)` a `PanelBatchRun` (`engine/src/chunks.rs`). They are the schedules `backtest` and `backtest_panel_long` run, with the state kept: `batch::Run` and `panel::Run` hold the kernels, and a whole backtest is one call of a fresh one. `rows` and `row` count from 0 at each call, and so do the rows an overflow or an error names. Timestamps, and a timeframe's `bar=` spacing, are checked from one call to the next, before anything runs, so a refused chunk changes nothing. `add_lanes(n)` adds `n` lanes.

- **The panel schedule is blocked in time (D4), inside a call too.** It runs blocks of 2¹⁸ cells, whole grid rows. What a node keeps between two rows of the panel moved from the call to the run: each lane's kernels, `cs_account`'s held values and the portfolio. So its working memory is a block, not the history, for a whole backtest as well.
- **C:** `weir_batch_run_new`, `_free` and `_rows`, and `weir_panel_batch_run_new`, `_free`, `_add_lanes`, `_lanes` and `_rows`. The fills in absent lanes (0015's `absent="last_close"`) are in a private function, as for a whole backtest.
- **Python:** `PyProgram.batch_run()` and `panel_batch_run(lanes)` run the reference engine's column code over each chunk from kept kernels, and `RustProgram` has the same two.

**Around it** (`python/weir/chunked.py`):

- **Sources.** `weir.read_parquet` and `weir.chunks` give a `Chunks`. The index is the one pandas wrote to the file (its metadata), so `backtest(read_parquet(path))` is `backtest(pd.read_parquet(path))`: a DatetimeIndex, a (timestamp, instrument) MultiIndex for a panel, or none. D1 names no argument for the timestamp and instrument columns, so a panel written without pandas has no way yet to say which they are (`weir.chunks` over frames with `set_index` does it).
- **What reads the data twice (D7).** A panel, always; a `Category` input of labels; and a strategy or portfolio on dated bars, whose `stats()` halves are cut at the middle of its dates (from the first and last row group of a file, else a pass over the index). An iterator that can be read only once is refused there.
- **D10 needed more than `pre_buffer=False`.** pyarrow also reads each row group's whole column chunks, decodes on several threads and, in the scanner, reads ahead of a slower consumer. The files are read through a 64 kB buffer, on one thread below 1M-row chunks, and the scanner is given one row group at a time.
- **The result (D5).** From each chunk it keeps the few rows a result is read from (fills, the first bar of an exit that waits, splits) and hands them at the end to the code of `Result`, `PanelResult` and `PortfolioResult`, with the bar numbers put back. So the trades, a portfolio's fills and the warnings come from one implementation. Equity is kept at each local day's last value, with the points around the middle of the sample and the ruin, and `weir.research.stats` runs on those points. So any `freq` made of whole days works, not only the default; others need `out=` or `keep=True`, and read the one equity column whole.
- **What is kept per row.** Nothing that can come on every bar, but what the result shows of it. A rebalance keeps its turnover and its time (about 16 bytes; the first version kept the whole row, and a portfolio that rebalanced on every one of 20M bars added 11.5 GB; now 0.84 GB, with 0.32 GB of turnover in the result). An exit that waits for volume keeps its first bar. Refused entries, refused stop-limits, ambiguous bars and volume caps are counted. Two things can still grow with the rows without a trade: the turnover, and with funding the distinct distances between bars (W0951), one number each.
- **A source read twice must give the same rows.** An object whose `__iter__` returns the same iterator each time counts as one that can be read once. Every pass counts its rows and takes a checksum of their times, and a source that differs from one pass to the next is refused.
- **One index from many chunks.** Chunks can have their times in different units: they are compared as times and joined in the unit pandas gives one frame made of them. Times with a zone beside times without are refused, and so is a row without a time (NaT), since the order could not be checked. (A whole backtest runs such a row.)
- **Periods.** `"24h"` is not a day on bars across a clock change, because pandas counts the hours that pass: there it reads every bar's equity, from `out=` or `keep=True`.
- **Partitioned folders** (`day=1/x.parquet`) give their columns as `pd.read_parquet` does. Hidden files and folders are left out, as pyarrow leaves them out, and so are the folders in which Weir keeps something beside a data file (`a.parquet.weir`).
- **`out=`** can't name a file that is being read, a file in the folder that is read, or a folder. A folder's files are listed once, when the source is made. Another file that is there is replaced once the run is complete. `out=` and `keep=` on a whole table are refused, and sweeps and `check_data` say that they need one.
- **Warnings** are the whole backtest's, given once at the end, with its counts and first rows. An error inside a chunk that names a row says where the chunk starts; the order, spacing and duplicate checks name the whole run's row.
- **Tracked datasets** (design 0027, §4.7) are refused in chunks: their file, a copy of it, and their frames (proposed wording).
- **Not carried over:** `ChunkedResult` has no `by_year`, `costs()`, `excursions()`, `margin`, `capacity` or `evaluation`, and `stats()` takes no `benchmark=`. Asking for one of them, or for `bars`, `equity`, `cash` or `weights`, says where to find it. Event inputs, adjusted prices and sweeps are phase 4; futures chains are refused.

**What 0.9.0 added, and how it is read in chunks.** The first version was built on 0.8.1. 0.9.0 then added checks and reports that look at the whole table:

- *Bars' times in any pandas type* become dates chunk by chunk. Datetime objects whose offset changes with the clocks are read in UTC over the whole index, so the first pass finds that out.
- *W0939* (an `instrument` column that nothing reads), *W0983* (times in another unit, dates as text) and *W0984* (a panel that may be the wrong way round) need the distinct names, the first, second and last times, and the values of both index levels. They are collected as the chunks go by, and the warnings are given once, at the end. *W0937* (rows back in time) can't come: such a source is refused (D9), an index of dates written as text included, where a whole backtest only warns.
- *`Category` columns.* Whether a column holds labels or codes, and the numbers that columns compared with each other share, are settled in the pass that numbers the labels (D7). So a column whose first chunk holds only blanks or codes is read as the whole one is.
- *Splits from `actions=`*: whose they are is checked against the instruments of the whole panel.
- *Results.* `stats()` counts the drawdown from the opening equity. An account rule's close at the open and the entry after it are two trades: which came first is read from the rows around them, all of which are kept.

As a check beyond the tests in the repository, up to two backtests of a pandas frame from every test in 91 of the other test files were also run in chunks cut at random (30 December 2026, by hand), and compared (outputs, trades, fills, warnings, errors, `stats()`). 1,978 were compared. It found five faults, now fixed and tested: the type of a panel's instrument names, the name of a one-instrument portfolio's index, offsets that change with the clocks, a repeated `volume` column that nothing reads, and an overflow of an instrument with no row in the chunk. What still differs is by design: tests that plant a fault, and the refusal of a panel that is the wrong way round, which quotes the values of the first chunk instead of the whole index.

**Tests.** `engine/src/chunks_tests.rs`: every golden and random panels, portfolios and strategies in random cuts, against the whole call (outputs, overflows, fills in absent lanes), and the schedule's own blocks of any size. `tests/test_chunked_engines.py`: the same on random programs through both Python-side engines. `tests/test_chunked.py`: everything `ChunkedResult` gives, the warnings included, against the whole backtest, on the random corpora of the order layer, capacity, margin, cost series, trade management, account rules, splits, panels and portfolios. `tests/test_chunked_tables.py`: the same for what 0.9.0 reads of a whole table (below). Memory: `engine/tests/panel_memory.rs` (the peak of 50 chunks is that of 5) and `tests/test_chunked_memory.py` (§5's test, on both readers). **Planted bugs, each caught:** fresh kernels per chunk (in Rust and Python), lanes renumbered per chunk, lanes in arrival order, a day's bin closed at a chunk's end, and pyarrow's default `pre_buffer`.

**Measured** (`bench/chunked_bench.py`; Linux, 4 vCPUs, 15 GB RAM, Python 3.13.18, pyarrow 27.0.0, Rust engine; reading included, the peak is what the run added to the process). "D6's columns" is D6's bound without its state and trades terms.

| program | rows | run | ns/row | peak added | D6's columns |
|---|---:|---|---:|---:|---:|
| `zscore_100` | 100M | whole | 47 | 5,165 MB | |
| | | chunks of 1M | 49 | 96 MB | 40 MB |
| `ut_bot` | 100M | whole | 83 | 8,772 MB | |
| | | chunks of 1M | 84 | 160 MB | 88 MB |
| a strategy, 304,453 trades | 10M | whole | 279 | 5,072 MB | |
| | | chunks of 1M | 259 | 439 MB | 328 MB |
| panel, `cs_zscore`, 500 instruments | 17M | whole | 114 | 1,835 MB | |
| | | chunks of 1M | 221 | 253 MB | 48 MB |
| panel strategy, 500 instruments | 17M | whole | 731 | 10,286 MB | |
| | | chunks of 1M | 782 | 589 MB | 344 MB |
| `zscore_100` * | 1B | chunks of 1M | 60 | 91 MB | 40 MB |
| `ut_bot` * | 1B | chunks of 1M | 105 | 133 MB | 88 MB |
| panel, `cs_zscore`, 5,000 instruments * | 429M | chunks of 1M | 282 | 264 MB | 48 MB |
| panel strategy, 5,000 instruments * | 429M | chunks of 1M | 740 | 835 MB | 344 MB |

\* Before the last change to the reader, which decodes a file's columns on several threads for chunks of 1M rows or more (`ut_bot` at 100M went from 95 to 84 ns).

Every row with a whole run gave its bits: a SHA-256 of every per-row output, and the trades and `stats()`. Against §5's criteria:

- **Time, single instruments, chunks of 1M:** within 1.2× of the whole backtest (1.04× and 1.01×). Chunks of 100,000 took about 1.4×. A panel has no criterion: the strategy took 1.07×, and the cheap `cs_zscore` signal 1.9×, since the keys are read twice and the instruments decoded.
- **The one-year minute panel completes** (429M rows, 5,000 instruments, 250 days): 5.3 minutes for the strategy, with 835 MB added.
- **The panel strategy's peak is over D6's column term:** 1.7× at 500 instruments and 2.4× at 5,000, where the state of 5,000 brokers and 228,461 trades add to it. D6 counts neither pyarrow's own buffers nor the copies between it, pandas and the engine. So the bound is right in kind (flat in the rows) and low in size.
- **The memory test** (5M rows, chunks of 100,000) passes at under 2× the bound on both readers.
- **Trades are kept**, so a strategy that trades often grows with them: 3.0M trades over 100M rows added 2.8 GB.

**In memory, the blocked panel schedule** (0004 §12's benchmark, `bench/panel_memory.py`, 1.5M rows; the peak RSS a backtest adds, before and after on this machine): plain signal 71 to 14 MB, `cs_*` signal 82 to 14 MB, portfolio 722 to 366 MB. The strategy stayed at 645 MB: its engine buffers went from 308 to 27 MB, but the peak is now set after the engine, by the result's own columns. Time over the four: 0.13 to 0.12 s, 0.18 to 0.17 s, 1.34 to 1.57 s (portfolio) and 1.58 to 1.53 s, one run each; the engine call alone, best of three, was 4% to 34% faster on six other panels, the portfolio's 8% faster.

### What proves the time blocks keep every bit

The time blocks also run every ordinary panel backtest (`backtest_panel`, `backtest_panel_long` and what calls them), so they need their own evidence. Why it should hold: a block is whole grid rows, every node runs the same kernel `step`s on the same values in the same order per lane, and what a node carries from row to row (lane kernels, `cs_account`'s held values, the portfolio) is kept between blocks. What checks it:

| check | what it shows | where |
|---|---|---|
| Every panel golden, its bits written by the Python engine or an earlier version, reproduced with no file changed | the new schedule gives the old bits | `golden.rs::panel_golden_programs_reproduce_their_bits`, `panel_tests.rs::goldens_reproduce_the_python_engine` |
| The programs saved by past releases | the same, for released programs | `release_fixtures.rs`, `tests/test_release_fixtures.py` |
| Blocks of one row, of 1 to 40 cells and of the whole panel, on both layouts, for every golden, random `cs_*` programs, strategies and 120 portfolios: outputs and overflow reports | no result depends on where a block ends | `chunks_tests.rs`, `any_cut_of_a_golden_panel_…`, `…_random_panel_…`, `…_random_portfolio_gives_the_whole_backtest` (`panel_mismatch`) |
| Batch against the live row schedule, which has no blocks | backtest == live | `batch_equals_live_on_random_panels`, `portfolio_backtest_equals_live` |
| Rust against the Python engine, which has no blocks | an independent schedule agrees | `tests/test_chunked_engines.py::Panels`, and the panel suites that were there before |
| The engine before the change against the one after, on six panels of 0.9M to 2M cells (a `cs_*` signal, a plain signal, a strategy, a portfolio; 20 to 3,000 instruments): the same hash of all outputs | the shipped block size, over several blocks | run once by hand; the next row is the test for it |
| A panel of 288,609 cells, which crosses a block end at the shipped size: a signal against the Python engine, and a strategy (53,822 trades) and a portfolio (24,015 fills) against hashes recorded with the engine before the change (9557bd8). Fresh state from the block's end on gives other bits | the shipped block size, on every run of the suite | `tests/test_panel_blocks.py` |
| Fresh kernels per call, and lanes renumbered per call, planted | the checks above can fail | `planted_fresh_kernels_per_chunk_are_caught`, `planted_lanes_renumbered_per_chunk_are_caught` |

### An honest memory estimate for D6 (approved by the owner, 31 December 2026)

D6's formula leaves out what the measurements show: pyarrow's buffers, the copies between it, pandas and the engine, a panel's keys and positions, and the real size of a trade and of a lane's state. Proposed in its place, for a plain backtest (one worker, one setting):

`40 MB + chunk_rows × (8 B × (inputs + live buffers + outputs) + r) + lanes × 60 kB + trades × 900 B`

with `r` = 70 B a row for one instrument and 230 B for a panel. The other terms of D6 are unchanged: 8 B a period, and a sweep's multiplication by settings and workers, which has not been built or measured. A program with long windows can hold more than 60 kB a lane.

| run | measured | D6's columns | formula | measured / formula |
|---|---:|---:|---:|---:|
| `zscore_100`, chunks of 100k / 1M / 10M | 36 / 96 / 543 MB | 4 / 40 / 400 MB | 51 / 150 / 1,140 MB | 0.71 / 0.64 / 0.48 |
| `ut_bot`, chunks of 100k / 1M / 10M | 54 / 160 / 890 MB | 9 / 88 / 880 MB | 56 / 198 / 1,620 MB | 0.96 / 0.81 / 0.55 |
| `zscore_100`, `ut_bot`, 1B rows | 91, 133 MB | 40, 88 MB | 150, 198 MB | 0.61, 0.67 |
| strategy, 304,453 trades | 439 MB | 328 MB | 712 MB | 0.62 |
| strategy, 3,034,782 trades | 2,825 MB | 328 MB | 3,169 MB | 0.89 |
| panel `cs_zscore`, 500 / 5,000 lanes | 253 / 264 MB | 48 / 48 MB | 348 / 618 MB | 0.73 / 0.43 |
| panel strategy, 500 lanes, 9,147 trades | 589 MB | 344 MB | 652 MB | 0.90 |
| panel strategy, 5,000 lanes, 228,461 trades | 835 MB | 344 MB | 1,120 MB | 0.75 |

The constants were fitted to these runs, on one machine and one pyarrow version, first with **12 kB** a lane. That version was then tried on five shapes it had not seen, and **two of them went over it**, both with 2,000 instruments:

| new shape | rows | trades | measured | limit at 12 kB a lane | measured / limit | limit at 60 kB | measured / limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50 instruments, many trades | 4.4M | 152,211 | 620 MB | 752 MB | 0.82 | 754 MB | 0.82 |
| 2,000 instruments, few trades | 27.8M | 5,605 | 660 MB | 643 MB | **1.03** | 739 MB | 0.89 |
| the same, chunks of 300k | 27.8M | 5,605 | 322 MB | 241 MB | **1.34** | 337 MB | 0.96 |
| 50 instruments, a portfolio (fills for trades) | 4.4M | 95,711 | 621 MB | 813 MB | 0.76 | 815 MB | 0.76 |
| one instrument, few trades, chunks of 3M | 20M | 2,061 | 1,082 MB | 1,236 MB | 0.88 | 1,236 MB | 0.88 |

The first fit had put memory of the lanes down to trades. At 60 kB a lane all 19 runs fit, but that constant was chosen after seeing them.

**The corrected formula was then tried on shapes that neither fit had seen** (30 December 2026, after main's 0.9.0 was merged; same machine). The first ten were chosen beforehand to differ in lanes, chunks, trades, outputs, capacity and windows. **Nine are under it and one is over, by 10%.** The other six vary that one, to find out why: **four of them are over too, by up to 23%.**

| new shape | rows | trades | measured | limit | measured / limit |
|---|---:|---:|---:|---:|---:|
| signal with 12 outputs, 300 instruments, chunks of 500k | 3.2M | | 215 MB | 281 MB | 0.76 |
| signal with 12 outputs, one instrument, chunks of 700k | 15M | | 141 MB | 240 MB | 0.59 |
| a portfolio, 1,000 instruments, chunks of 600k (fills for trades) | 6.9M | 14,903 | 421 MB | 525 MB | 0.80 |
| many trades, 1,000 instruments, chunks of 200k | 6.9M | 239,607 | 355 MB | 430 MB | 0.83 |
| few trades, 10,000 instruments, chunks of 1M | 14.2M | 1,734 | 746 MB | 1,216 MB | 0.61 |
| the same, chunks of 250k | 14.2M | 1,734 | 344 MB | 785 MB | 0.44 |
| `capacity=`, 3,000 instruments, chunks of 700k | 8.4M | 287,689 | 903 MB | 987 MB | 0.91 |
| a 3,900-bar mean, 400 instruments, chunks of 400k | 5.5M | 1,058 | 323 MB | 295 MB | **1.10** |
| many trades, one instrument, chunks of 50k | 15M | 456,315 | 453 MB | 471 MB | 0.96 |
| few trades, 10 instruments, chunks of 2M | 5.6M | 1,148 | 1,028 MB | 1,190 MB | 0.86 |
| the eighth with a 14-bar mean | 5.5M | 0 | 313 MB | 294 MB | **1.07** |
| with a 7,800-bar mean | 5.5M | 478 | 341 MB | 294 MB | **1.16** |
| with a 15,000-bar mean | 5.5M | 11 | 360 MB | 294 MB | **1.23** |
| a 14-bar mean, chunks of 800k | 5.5M | 0 | 510 MB | 523 MB | 0.97 |
| a 3,900-bar mean, 1,000 instruments | 6.9M | 856 | 351 MB | 330 MB | **1.06** |
| a 14-bar mean, 1,000 instruments | 6.9M | 0 | 317 MB | 330 MB | 0.96 |

Two terms are too small. A panel's fixed part is nearer 100 MB than 40 MB: it shows where chunks are small and instruments few, and elsewhere the generous 230 B a row and 60 kB a lane hide it. And a window's own memory is missing (about 8 B a bar of the window, for each instrument). The merge didn't cause it: the version before it measures the same (311 MB in place of 309 MB).

**So the formula is an estimate, not a limit.** Over all 35 runs the peak was between 0.43 and 1.23 times it. A third fit to the same runs would only look better.

**What was still missing: fills** (31 December 2026). The runs above had few fills for each trade. A review found portfolios at up to 2.4 times the formula, and runs made to check it went up to 7.5 times. A fill keeps its bar's columns, then a row of the table of fills, then what it adds to its trade. So the formula now is

`fixed + chunk_rows × (8 B × (inputs + live buffers + outputs) + r) + lanes × 60 kB + trades × 900 B + fills × f + rebalances × 40 B`

with a fixed part of 40 MB and `r` = 70 B for one instrument, 100 MB and 140 B for a panel (where 40 MB and 230 B were too low for small chunks), and `f` = 1,200 B for each of a portfolio's fills, or 900 B for each fill of a strategy beyond the first two of its trade. The fixed parts and `f` were fitted to the first nine runs below; the last five were not used for it.

| run | rows | trades | fills | measured | before | now |
|---|---:|---:|---:|---:|---:|---:|
| portfolio, 50 instruments, chunks of 100k | 0.4M | 21,717 | 191,455 | 331 MB | 2.52 | 0.80 |
| the same, chunks of 20k | 0.4M | 21,922 | 194,028 | 286 MB | 3.74 | 0.78 |
| portfolio, 10 instruments, chunks of 2k | 0.4M | 22,864 | 203,810 | 309 MB | 4.94 | 0.84 |
| portfolio, one instrument, chunks of 100k | 2M | 40,397 | 140,515 | 271 MB | 2.10 | 0.89 |
| the same, more rebalances | 2M | 73,551 | 407,340 | 704 MB | 4.43 | 1.04 |
| strategy, `capacity=`, 1,000 fills a trade | 2M | 1,000 | 1.0M | 716 MB | 7.46 | 0.72 |
| strategy, one instrument, chunks of 100k | 2M | 500,000 | | 471 MB | 0.89 | 0.89 |
| signal, 200 instruments, 1 output, chunks of 200k | 1.4M | | | 76 MB | 0.71 | 0.51 |
| the same, 60 outputs | 1.4M | | | 331 MB | 1.12 | 0.98 |
| *new:* portfolio, 300 instruments, chunks of 150k | 1.3M | 78,396 | 698,005 | 1,042 MB | 4.50 | 0.93 |
| *new:* portfolio, 20 instruments, chunks of 60k | 0.4M | 16,950 | 112,112 | 205 MB | 2.10 | 0.71 |
| *new:* portfolio, one instrument, chunks of 400k | 6M | 74,869 | 224,923 | 436 MB | 1.37 | 0.73 |
| *new:* strategy, 1,000 instruments, chunks of 50k | 1.8M | 35,096 | | 107 MB | 0.66 | 0.49 |
| *new:* signal, 1,000 instruments, 20 outputs, chunks of 100k | 1.8M | | | 116 MB | 0.74 | 0.56 |

("Before" and "now" are the measured memory divided by the formula, before and after.) A million fills take about 1 GB, whatever the chunk.

**Built from it** (approved by the owner, 31 December 2026): `chunked.about` is the formula, and the docs say "about", never "at most". The memory test in CI fails above 1.5 times it, on a strategy with few trades and on portfolios with many fills. `memory=` picks `chunk_rows` so that 1.5 times the formula fits, and it refuses a size too small for chunks of 1,000 rows. The numbers of trades, fills and rebalances aren't known before a run, so `memory=` leaves them out and its docs say what each adds.

### Not built yet: event tables for a batch run (phase 4; approved by the owner, 31 December 2026)

D8 says the event pass runs once up front and the cursor becomes part of the run's state, but names no signature. Proposed, from the types `backtest_events_with_actions` already takes:

```rust
impl Program {
    /// One table per event input, in `event_inputs()` order; `actions` as in `backtest_events_with_actions`.
    pub fn batch_run_events(&self, events: &[EventColumns], actions: usize) -> Result<BatchRun, TickError>;
    /// A per-instrument table names each event's lane (`EventColumns::lane`), as in `backtest_panel_long_events`.
    pub fn panel_batch_run_events(&self, lanes: usize, events: &[EventColumns], actions: usize)
                                  -> Result<PanelBatchRun, TickError>;
}
```

```c
WeirBatchRun *weir_batch_run_new_events(const WeirProgram *p, const WeirEventTable *tables, size_t n_tables,
                                        size_t actions, char *err, size_t err_len);
WeirPanelBatchRun *weir_panel_batch_run_new_events(const WeirProgram *p, size_t lanes, const WeirEventTable *tables,
                                                   size_t n_tables, size_t actions, char *err, size_t err_len);
```

- **The run is the same type**, and `run` and `weir_*_rows` don't change. The run copies what it needs of the tables, so they may be freed after the call.
- **Errors in a table** (its shape, order, lanes, revisions, a capacity of 0) come from the constructor. Errors that need a row (`EventRow`, `ActionsFull`) come from `run`, before any row of that chunk runs, with the row counted from 0 in the chunk.
- **`batch_run()` keeps refusing** a program with event inputs, at `run`, as now.
- **`add_lanes` on a run with per-instrument tables** adds lanes without events. A caller who knows the events knows the lanes, so all of them are normally given at the start.
- All four are additions: nothing in the frozen header or the Rust API changes.
