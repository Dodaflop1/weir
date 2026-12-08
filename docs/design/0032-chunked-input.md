# Design: backtests over data larger than memory, read from Parquet in chunks (LUC-93)

Status: **proposed, awaiting the owner's approval.** No code until it is approved. A throwaway prototype, not committed, is measured in §3.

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
  - What changes is the result (D5). There is no separate `backtest_chunked`, so sweeps (0017) and every later design take a `Chunks` wherever they take a frame. A sweep reads the data once per chunk for all its settings. Today it prepares one layout and runs many programs (0017 §5.3); chunked, it holds one stream state per setting.
- **D3. The engine gets a resumable batch run.** This is the only engine change. Rust:
  - `Program::batch_run() -> BatchRun`, with `BatchRun::run(&mut self, inputs, out) -> Result<Overflows, TickError>`;
  - `Program::panel_batch_run(lanes) -> PanelBatchRun`, with `run(inputs, row, lane, rows, out)` (the arguments of `backtest_panel_long`, for one chunk) and `add_lanes(n)`.

  Each call runs the existing blocked schedule over one chunk, starting from the state the previous call left. `Program::backtest` becomes `batch_run().run(all)`, so one code path remains. C gets the matching `weir_batch_run_*` entry points, and Python's `RustProgram` and `PyProgram` get `batch_run()`. `PyProgram` gets the same (to be scoped in phase 1; its batch keeps kernel state per node, so the change is expected to be small).
- **D4. A chunk boundary is a block boundary.** Nothing else changes in the schedule, so bit-for-bit follows from what is already tested: results never depend on the block size (`run_blocked`, `tests/test_guarantees.py`).

  A panel chunk never splits a timestamp. The reader cuts at the last complete timestamp and carries the remainder into the next chunk, because `cs_*` ops and the portfolio need the whole cross-section of a row (0004 D3).

  This means **the panel batch schedule must be blocked in time.** Today it gathers each lane's present cells over the whole history and runs each node over the lane's whole slice; 0004 §9 says "the panel schedule is not blocked in time; its memory is the number of present cells times the number of live buffers". Under D3 each lane keeps its kernel state between calls, and a chunk is gathered per lane, run, and scattered back, with the same order of operations per lane as today.
- **D5. Results stream out; only small things are kept.**

  A chunked backtest returns a `ChunkedResult`. In memory it keeps only what is O(instruments + trades + timestamps), never O(rows):

  - `stats` and the account's equity curve, one value per timestamp;
  - the trade list, built incrementally from each chunk's rows, with an open trade carried to the next chunk;
  - overflow and warning counts.

  The per-row outputs go to `out=`, a Parquet path written chunk by chunk with the input's index columns. With no `out=` they are dropped. A signal's `ChunkedResult` without `out=` has only the counts, so the user can tell nothing was kept.

  Asking for per-row outputs in memory (`out=None, keep=True`) is allowed. It costs what it costs today, and the docs say so.
- **D6. Memory bound, stated and tested.** Peak memory added by a chunked backtest is at most about

  `chunk_rows × (inputs + live buffers + outputs) × 8 B + lanes × state + timestamps × account width × 8 B + trades`

  - `chunk_rows` defaults to 1M.
  - `live buffers` is the program's buffer plan (`batch::plan`).
  - `state` is the per-lane kernel state, including windows: a 20-bar window is 20 doubles per lane, and a time window is the documented allocation exception.

  The default chunk is about 0.4 GB for a panel strategy at 0004 §12's 400 bytes a row, and about 0.1 GB for a plain signal on one instrument.

  `read_parquet(..., memory="2GB")` picks `chunk_rows` from the program's plan instead.
- **D7. Whole-history steps move to a key-only pre-pass.** No *op* needs the whole history, because there is no lookahead. But a few Python steps around the engine read the whole frame today. A chunked run handles each of them as follows:

  | step | today | chunked |
  |---|---|---|
  | lane order: first timestamp, then name (0004 §4) | from the grid | assigned as lanes appear. Chunks are time-ordered and a timestamp is never split, so this is the same order |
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

  An event table too large to hold is out of scope (§7).
- **D9. Ordering is checked, never fixed silently.**
  - In memory, a panel frame not sorted by time is reordered once (0004 §12). A chunked source can't be reordered without reading it all, so it must already be in time order: single instrument by timestamp, panel by timestamp then any instrument order.
  - The engine already rejects out-of-order cells (`CellsOutOfOrder`) and timestamps that go back. Across chunks, the first row of a chunk is checked against the last of the previous one, with the same errors.
  - The error message says how to sort the dataset (`pyarrow.dataset` or Polars `sink_parquet`).
- **D10. Parquet read options are fixed by Weir.** The prototype found that `pyarrow.parquet.ParquetFile.iter_batches` with the default `pre_buffer=True` keeps every column chunk it has read until the iterator ends. Memory then grows by the whole file (§3). `read_parquet` passes `pre_buffer=False`. The memory test (§5) would catch a regression.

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
- **The row schedule is the wrong engine for it:** 1.6–3× slower than the full backtest including the read. `ut_bot`'s 293 ns/row is its live `update_into` cost (§8 of 0001: 170–208 ns) plus the read. D3's resumable batch run removes that difference. A chunk boundary is a block boundary, so it should cost what the full backtest costs, plus reading. Reading alone is 5–12 ns/row here: a loop that only converts the batches to numpy takes 0.24 s for one column and 0.61 s for three, over 50M rows.

Panels were not prototyped. Running them chunked needs D4's time-blocked panel schedule, which is the main engine work. `LivePanel.warmup` steps one timestamp at a time from Python and is too slow to stand in. The panel memory bound in D6 is derived from 0004 §12's measured 400 bytes per row.

## 4. Guarantees under chunking

- **Batch == live.** Unchanged in kind: a `BatchRun` is the batch schedule with its state kept between calls, and a chunk boundary is a block boundary (D4). The guarantee tests add: random programs × random chunkings (lengths 1, 2, `BLOCK - 1`, `BLOCK`, `BLOCK + 1`, random) must equal the single-call backtest and a `Stream` fed the same rows, bit for bit, including overflow reports. On panels, random chunkings at timestamp boundaries must equal `backtest_panel_long` over all rows, and the dense run.
- **Rust == Python.** `PyProgram.batch_run()` is the reference: the same chunks give the same bits, and the goldens run chunked through both.
- **No lookahead.** Strengthened rather than weakened: a chunk physically cannot see a later chunk. The planted-bug suite adds a kernel whose state isn't kept between calls (fresh state per chunk), caught by chunked == whole. It also adds a panel lane renumbered per chunk, caught by the goldens.
- **No allocation or panic on the tick path.** Unchanged, since live doesn't change. `BatchRun::run` allocates only its block buffers, at the first call or when a call brings more lanes.
- **MSRV 1.66.** `BatchRun` is plain Rust with no new dependency.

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

## 7. Out of scope

- Reading other formats natively (CSV, Arrow IPC, databases). Any iterable of Arrow batches works through `weir.chunks`.
- Event tables larger than memory.
- Parallel chunks: chunks are sequential by construction. Running instruments in parallel is #4.
- Re-sorting unsorted datasets (D9).
- Out-of-core result analysis beyond trades and stats: `out=` is a Parquet file for the user's own tools.
