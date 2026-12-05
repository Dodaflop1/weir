# Design: cross-sectional operations across many instruments (#4)

Status: **approved** (D1–D7 as recommended). Phase 1 (panel input and lanes in the Python engine), phase 2 (`cs_*` operators in the Python engine, LUC-29), phase 3 (Rust lanes and `Cs` kernels, the panel FFI, LUC-32, §9) and **phase 5 (per-instrument brokers with sleeves, LUC-36, §10) are implemented**; phases 4 (live panels from Python and the `Assembler`) and 6 (portfolio broker) are not yet. The phase 2 question on ticked prices is settled: `cs_mean`, `cs_demean`, `cs_sum` and `cs_zscore` of a ticked `Price` convert to a plain `Price` first, and the order-only ops read tick counts (§8). Panel programs are IR 6; 0006's saved format moves to IR 7.

## 1. Problem

Most quant signals are cross-sectional: rank 12-month momentum across a universe at each date, demean a value by sector, hold the top 20. Weir runs one instrument at a time, so today this happens in pandas after the signal, where nothing checks for lookahead and nothing guarantees that live trading computes the same thing.

Cross-sections bring three problems that single-instrument signals don't have:

- **Alignment.** Instruments tick at different times, miss bars, list and delist. A cross-section at *t* has to say which instruments it contains.
- **Survivorship bias.** A universe chosen with knowledge of the future (today's index members, instruments with a complete history) is lookahead along the instrument axis.
- **Completeness in live trading.** A cross-sectional value at *t* needs every instrument's tick for *t*. In a backtest they are all in the file. Live, they arrive one by one, and some never come. Something has to decide when *t* is complete, and that decision has to be replayable, or backtest == live breaks.

**Goal:** panel inputs, per-instrument kernel state, and `cs_*` operators, while the three guarantees keep holding and stay tested: backtest == live bit for bit, no lookahead, and Rust == Python. As the issue says, the lookahead check covers the time axis; the cross-section at *t* is fair game, provided *t* is complete by a rule that live trading can follow.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative |
|---|---|---|---|
| D1 | Data model | **A long frame keyed by (timestamp, instrument) is the canonical input**; wide frames (one per input, timestamps × instruments) are accepted and converted. Internally the engine holds a dense grid: one row per distinct timestamp, one *lane* per instrument, plus a presence mask. The timestamp key is µs, as in 0003. | A new `Panel` type the user builds. It adds a concept for no gain over a `MultiIndex`. A ragged (per-instrument) layout saves memory on sparse data but makes the cross-section at *t* a merge; it can replace the dense grid later behind the same API. |
| D2 | What is a tick for an instrument's own time-series state (`lag`, `rolling_mean`, `ema`)? | **The instrument's own rows.** A lane steps only on rows where the instrument is present, so `lag(x, 1)` is its previous bar, not "NaN because another instrument ticked". Running a panel signal without `cs_*` ops gives, for each instrument, bit for bit what the single-instrument signal gives on that instrument's own frame. | Step every lane on every grid row, feeding NaN when absent. `lag` and window counts would then depend on *other* instruments' clocks, and adding an instrument to the universe would change everyone else's values. |
| D3 | Who is in the cross-section at *t*? | **Instruments present at exactly *t* (same µs) with a non-NaN value.** Absent instruments are not counted and get no output row. Data on different clocks must be put on a common clock first (resampling is a data step, out of scope); a backtest whose average cross-section has fewer than 2 instruments raises a warning that says so. | "As of" cross-sections that carry an instrument's last value forward for a staleness window (`stale="5min"`). Useful for ticks, but stale values are a quiet source of backtest/live differences. A later option, not the default. |
| D4 | Survivorship and universe lookahead | **The universe is data, not a list.** An instrument is in the cross-section only where it has rows, so one that lists or delists mid-history simply appears or disappears. Filters are causal Bool series (`among=liquid`), checked by the existing lookahead rules. The compiler rejects instrument selection by full-sample statistics (W0102, as today) and "will delist" / "has a next row" (new **W0107**, the instrument-axis twin of W0105). Data that was *already* filtered by survivorship can't be detected at compile time, so `backtest` runs a cheap check and warns (**W0901**, a runtime warning) when no instrument ever delists over a long history. | A static `universe=[...]` list as the filter. That is exactly how survivor-only universes get in, so it is only accepted for live trading (D6), where the instruments are known. |
| D5 | First operators, ties and NaNs | **`cs_rank`, `cs_demean`, `cs_zscore`, `cs_mean`, `cs_count`, `cs_top`/`cs_bottom`, each with optional `by=` (groups) and `among=` (a Bool filter).** NaN in, NaN out: NaN and absent values are excluded from every statistic. Ties in `cs_rank` average (pandas `method="average"`). `cs_top(x, n)` breaks ties by instrument order, so it selects exactly `min(n, count)`. `cs_zscore` uses `ddof=1` like pandas; fewer than 2 values or zero spread gives NaN. | Ties in `cs_top` all included (can exceed *n*, so position counts jump around); `ddof=0` (differs from pandas' default, which the acceptance tests use). |
| D6 | When is a timestamp complete in live trading? | **The engine takes one cross-section per call, and the caller decides completeness through an `Assembler` with an explicit, logged rule:** *t* closes when every expected instrument has reported *t*, when any instrument reports a later timestamp (watermark), or at a deadline. A tick that arrives after its *t* closed is *late*: it is dropped (that instrument is absent at *t*, for its own state too) and reported. Live keeps a log of exactly what each cross-section contained, and `backtest(live.log)` reproduces live bit for bit. | Per-instrument `update` with the engine waiting for the cross-section internally. It hides a policy that matters for P&L inside the engine, and a late tick would leave no trace. |
| D7 | Connection to the order layer | **v1: one broker per instrument, each with its own sleeve of capital** (`capital / n_sleeves`, fixed at the start). It reuses the #14 `Broker` kernel unchanged, one per lane, and equity is the sum of sleeves. Sizing that couples instruments (`percent_of_equity` of the *whole* account, target weights) waits for a portfolio broker with its own design doc. | A portfolio broker now. Top-N and long-short strategies really want target weights with shared cash, but that changes the fill model (rebalancing order, cash shortfalls), so it deserves its own review rather than riding on this one. |

## 3. API sketch

```python
from weir import signal, strategy, Orders, Price, Volume, Ratio, Category, Bool
from weir import cs_rank, cs_zscore, cs_demean, cs_top, lag, log, rolling_mean, where, units

@signal
def sector_momentum(close: Price, volume: Volume, sector: Category) -> Ratio:
    mom = log(lag(close, 21) / lag(close, 252))                    # per instrument, its own bars (D2)
    liquid = rolling_mean(close * volume, 20) > 1e6                # causal universe filter (D4)
    return cs_zscore(cs_demean(mom, by=sector, among=liquid), among=liquid)

# Backtest: long frame indexed by (timestamp, instrument) ...
z = sector_momentum.backtest(df_long)              # Series with the same (timestamp, instrument) index
# ... or one wide frame per input (timestamps x instruments); a per-instrument constant may be a Series
z = sector_momentum.backtest(close=wide_close, volume=wide_vol, sector=sector_by_ticker)

# Live: one complete cross-section per call
live = sector_momentum.live(universe=["AAPL", "MSFT", ...])        # lanes; `live.add("NEWCO")` on a listing
out = live.update(t, {"AAPL": dict(close=189.2, volume=5.1e7, sector=3), ...})   # {instrument: value}

# Or per-instrument ticks through an assembler (D6)
asm = live.assembler(expect="universe", deadline="2s")
for inst, t, row in feed:
    for step in asm.push(inst, t, **row):      # yields zero or more closed cross-sections
        act(step.values, step.late, step.missing)
asm.poll(now)                                  # closes timestamps whose deadline passed
assert sector_momentum.backtest(live.log).equals(recorded)       # bit for bit
```

- **A signal becomes a panel signal by using a `cs_*` op.** A signal without one still accepts a panel and runs each instrument independently (D2), so every existing signal works on many instruments for free.
- **`Category`** is a new input type for group keys (sector, country): integer codes, usable only in `by=`, `==` and `!=`. Arithmetic on it is a units error (W0209).
- **Units:** `cs_rank` and `cs_zscore` return `Ratio`; `cs_demean` and `cs_mean` keep the unit; `cs_top` returns `Bool`; `cs_count` is a `Ratio`. `cs_rank(pct=True)` gives `rank / count` like pandas.
- **Validation:** duplicate (timestamp, instrument) pairs raise with the first offending pair, and each instrument's timestamps must be non-decreasing, as in 0003.

### Lookahead along the instrument axis

| Pattern | Result |
|---|---|
| `cs_rank(mom)` at *t* reads other instruments at *t* | allowed: the cross-section at *t* is fair game once *t* is complete (D6) |
| `cs_rank(lag(mom, -1))` | W0101, as today |
| filter by `close.count() == len(history)`, `close.notna().all()` | W0102: full-sample statistic |
| `is_last_bar(inst)`, `has_next(inst)`, "drop instruments that delist" | **W0107**: knowing that an instrument's next row doesn't exist is lookahead (survivorship) |
| a universe passed as a static list to `backtest` | rejected, with a hint to filter with a causal `among=` |
| a data file with no delistings over 3+ years and 50+ instruments | **W0901** runtime warning: probably survivor-only data |
| `cs_*` inside a `scan` step | **W0306** in v1 (the body runs per lane; see §4) |

## 4. Engine design

- **Lanes.** A panel program has the same IR as today plus a lane count *N*. Every node value is a vector of *N* floats per row. Stateless ops map over lanes. Each stateful op (`lag`, windows, `ema`, `scan`, time windows) holds *N* copies of its kernel state, built from the existing kernels, and a lane steps only when its presence bit is set (D2). An absent lane's output is NaN and its state is untouched, the same rule `Ema` already uses for NaN.
- **Presence** is an implicit Bool input per row and lane. In backtests it comes from the long frame's rows; live, from which instruments the cross-section contains.
- **Cross-sectional ops** are a new node kind, `Op::Cs(CsOp, args)`. At each row it gathers the lanes that are present, non-NaN and pass `among=`, splits them by `by=` if given, and writes one value per lane. Every reduction runs **in lane order** with the Neumaier summation the windows already use, so both engines add the same numbers in the same order. Ranks sort `(value, lane)` pairs, which makes ties and `cs_top`'s tie-break deterministic. Cost is O(N log N) per row for ranks and O(N) for the rest.
- **The two schedules.** The row schedule (`Stream`) runs `run_row` with vectors. The batch schedule keeps its column-at-a-time loop: a per-lane stateful node runs lane by lane over that lane's present rows (gathered, run with the existing `run`, scattered back), and a `Cs` node runs row by row over the grid. Both call the same per-element `step` and the same `Cs` row function, which is the argument for Rust == Python and backtest == live, as it was for `scan` and `Broker`.
- **Listings live.** `live.add(inst)` appends a lane with fresh state, which is exactly the backtest's state for an instrument before its first row. A delisted lane just stays absent. Lane order is the order instruments were first seen, and the backtest uses the same order (sorted by first timestamp, then by name), so ties break identically.
- **`scan` bodies stay per lane.** A scan's state is per instrument, and a `cs_*` op inside the step would need all lanes to step together; W0306 rejects it in v1.
- **The broker (D7)** becomes per-lane like any other stateful node: `N` `Broker` states, each stepping on its lane's present rows. The account-level outputs (`equity`, `cash`) are summed across lanes in lane order by a `cs_sum` node.
- **IR:** the next free IR version (4 went to #34, 5 to fixed-point prices in #38; phase 2 took **6**, so 0006's saved format is now IR 7), a `lanes 1` line marking a panel program, and new ops `cs_rank`, `cs_mean`, `cs_demean`, `cs_zscore`, `cs_count`, `cs_top`, `cs_sum`, with `by` and `among` as optional arguments (an empty slot is a constant NaN) and `n`, `pct`, `ddof` as parameters. Single-instrument programs keep their current semantics, which is a panel with one lane always present.
- **FFI:** `weir_panel_batch(inputs, presence, t, n, out)` with lane-major arrays, and `weir_stream_update_panel(values, presence, out)`. No variable-length data crosses the boundary; the long-frame and assembler bookkeeping are Python.
- **Assembler (Python only).** It buffers per-instrument ticks by timestamp, closes a timestamp by the D6 rule, calls `update` once per closed cross-section, and appends what it sent (including presence) to `live.log`. The engine never sees time-of-arrival, so its output is a pure function of the log.

## 5. Testing

- **The three guarantees, extended to panels.** The random program generator draws panel signals (random `cs_*` ops with random `by=` and `among=`) and random panels: 1–12 instruments, random listings and delistings, missing bars, coarse rounding so ties are common, NaNs. Backtest == live (feeding cross-sections), causality, and Rust == Python must all hold.
- **Causality along both axes.** Changing any value at a timestamp after *t*, for any instrument, must leave every output at or before *t* unchanged. Adding an instrument whose rows all lie after *t* must too.
- **Single-instrument equivalence (D2).** A panel signal with no `cs_*` op, run on a panel, equals the single-instrument signal run on each instrument's own frame, bit for bit.
- **pandas parity (the acceptance criterion).** `cs_rank` against `groupby(level=0).rank(method="average", pct=...)`, `cs_demean`/`cs_zscore` against `groupby(level=0).transform`, with `by=` as an extra group key, on random panels with NaNs and ties. `cs_top` against `rank(method="first", ascending=False) <= n` in lane order. Values must match to the last bit where pandas sums in the same order, and otherwise to 1e-12, documented per op.
- **Assembler.** Random arrival orders and delays for the same panel: every run's `live.log`, re-run as a backtest, reproduces its live outputs bit for bit; with no late ticks the log equals the original panel; with late ticks the difference is exactly the reported `late` rows.
- **Survivorship checks.** W0107 for each pattern in the table, and W0901 fires on a panel with delisted instruments removed and stays quiet on the full one.
- **Planted bugs,** as for `scan` and the broker: an absent lane stepped with NaN, a reduction summed in value order instead of lane order, ties broken by value, absent lanes counted in `cs_count`, a late tick included, a new lane created with non-fresh state. Each must be caught.

## 6. Phases

Each phase is a PR that leaves main green.

1. **Panel input and lanes in the Python reference engine** (D1, D2): long and wide frames, presence, per-lane state, validation. No `cs_*` ops yet; single-instrument equivalence tests.
2. **`cs_*` operators in Python** (D3, D5), `Category`, `by=`, `among=`, W0107/W0209/W0306, the W0901 warning, and pandas parity. This closes the issue's acceptance criteria on the reference engine.
3. **Rust lanes and `Cs` kernels**, the panel FFI, and the extended guarantee tests and planted bugs.
4. **Live panels and the `Assembler`** (D6): `live(universe=)`, `add`, the log and its replay test.
5. **Per-instrument brokers with sleeves** (D7): `@strategy` on panels, summed equity, `stats()` for the account.
6. **Portfolio broker** (target weights, shared cash): a separate design doc first.

## 7. Out of scope

- A portfolio broker, target weights and rebalancing (D7, phase 6).
- "As of" cross-sections with stale values, and resampling ticks onto a common clock (D3).
- Point-in-time index membership data. Weir can take it as an `among=` input, but doesn't supply it.
- Cross-sectional regression and neutralisation against several factors (`cs_residual`). They need small linear solves per row; a later addition on the same `Cs` node.
- Sparse (ragged) storage for very large, sparse universes (D1).
- `cs_*` inside `scan` steps (W0306).

## 8. Phase 2 as built

Decisions taken while implementing phase 2 (LUC-29), within D3–D5:

- **Ticked prices (the open question).** `cs_mean`, `cs_demean`, `cs_sum` and `cs_zscore` do arithmetic, and a mean of tick counts is usually off the grid, so they convert a `Price(tick=...)` to a plain `Price` first (`as_float`) and return a plain `Price` (a ratio for `cs_zscore`). `cs_rank`, `cs_count`, `cs_top` and `cs_bottom` only compare values; tick counts order exactly like the prices, so they read the counts with no conversion. A fixed-point `cs_sum` (exact integer sums) can come later if a strategy needs one; phase 5's `cs_sum` of equity is not ticked.
- **Outside the cross-section is NaN** for every op, `cs_count`, `cs_top` and `cs_bottom` included: a present instrument with a NaN value, a NaN group or `among` false or NaN gets NaN, not 0 or false. That keeps "NaN in, NaN out" and makes `cs_top(x, n)` true for exactly `min(n, count)` instruments and false for the rest of the cross-section.
- **Zero spread** in `cs_zscore` means all values in the group are equal, tested exactly. (A compensated mean of three 0.1s is not exactly 0.1, so a test on the computed std would let tiny non-zero deviations through as z-scores of ±1.) The std is two-pass: the mean, then the squared deviations summed in lane order.
- **IR.** Every cs node has three args, `(x, by, among)`, an empty slot being a constant NaN, and its parameters: `pct` (0/1) for `cs_rank`, `n` for `cs_top` / `cs_bottom`, `ddof` (always 1) for `cs_zscore`. The `lanes 1` line follows `inputs`. A program without `cs_*` ops keeps writing IR 4 or 5. A constant `among=True` is no filter; a constant `among=False` folds the op to NaN.
- **Rust refused panel programs cleanly** until phase 3 (superseded by §9): IR 6 parses, and a `cs_*` op or `lanes` line gives `LoadError::Unsupported { line, op }` naming the first one. Python never sends one: `engine="auto"` runs a program with `cs_*` ops on the Python engine, and `engine="rust"` raises a `ValueError` naming the op. A `cs_*` program on a single instrument (a plain frame, or `live()`) is a panel of one lane, always present, so `backtest` and `live` still agree bit for bit.
- **`cs_sum`** is public as well as being phase 5's equity node, with the same `by=` / `among=` and NaN for an empty cross-section.
- **Category** values are whole-number codes or labels (strings are numbered in sorted order). `Category == 3`, `Category != other` are allowed; arithmetic, comparisons by order, windows, lags, `where` branches and `cs_*` of a Category are **W0209**, as is a `by=` that is not a Category. A `scan` state cannot be a Category.
- **W0107** is raised by `has_next`, `is_last_bar` and `will_delist`, which exist only to explain why. `x.count()`, `x.all()` and `x.any()` are W0102 like the other full-sample statistics, so `close.notna().all()` is caught.
- **W0306** fires only for a `cs_*` op that depends on the scan's state; a cs value computed outside the state may be read inside the step (it is a capture, computed outside the loop).
- **Runtime warnings** are `weir.WeirWarning`. W0901 fires with at least 50 instruments over at least 3 years when no instrument's last row comes before the final 1% of the panel's timestamps (a missing last bar or two is not a delisting). D3's "fewer than 2 instruments on average" warning is **W0902**, for programs with `cs_*` ops. `backtest(universe=[...])` raises a `ValueError` pointing at `among=`.
- **Schedules.** The column schedule runs node by node: a per-lane node over each lane's present rows with the existing column code, a cs node row by row over the grid with `cs_row`. Tests check it bit for bit against an independent row-at-a-time schedule (the one live panels will use) on random panel programs.
- **pandas tolerances** (§5): `cs_rank` (with and without `pct`), `cs_count`, `cs_top` and `cs_bottom` match pandas bit for bit. `cs_sum`, `cs_mean` and `cs_demean` match to 1e-12 times the group's largest |x|, and `cs_zscore` to 1e-12 relative, because pandas sums groups in its own order; all four also match bit for bit an oracle that sums in lane order with Neumaier compensation. Neumaier sums are order-independent on almost all random data, so the test panels plant a cross-section whose sum depends on the order, which is what lets the "summed in value order" planted bug be caught.

## 9. Phase 3 as built

Decisions taken while implementing phase 3 (LUC-32):

- **One `cs_row`, two schedules.** `engine/src/cs.rs` is a line-by-line port of `cs_row` / `_cs_group`: the same membership test (present, value not NaN, group not NaN, `among` neither NaN nor 0), the same groups (`-0.0` and `0.0` are one), Neumaier sums in lane order, `(value, lane)` sorts compared the way Python compares floats (so `-0.0 == 0.0` and ties fall to the lane), average ranks, `ddof` from the IR and exact-equality zero spread. It never allocates: the caller passes the scratch space. `engine/src/panel.rs` runs it in both schedules.
- **Batch schedule.** Node by node, as §4 says. Each lane's present rows are gathered once into a contiguous slice per lane (lane after lane), and a per-lane node runs over each lane's slice with fresh kernel state through `batch::eval_node`, the same per-node column code as a single instrument (refactored out of the blocked single-instrument loop). A `cs` node runs row by row over the grid, gathering the lanes present at that row. Buffers are reused with the single-instrument plan: a lane only ever writes its own slice of a buffer, so reuse is safe across lanes. The panel schedule is not blocked in time; its memory is the number of present cells times the number of live buffers.
- **Row schedule.** `PanelStream` keeps one copy of the node values and kernel state per lane, and runs each lane's nodes between two `cs` nodes with `stream::run_range`, the code a single-instrument tick runs; a `cs` node then reads every present lane. A lane added to a live panel starts from the program's fresh state.
- **Public API.** `Program::backtest_panel(inputs, presence, lanes, rows, out)` with lane-major arrays, `Program::panel_stream()`, and `PanelStream::{update, add_lane, reserve_lanes, lanes, ticks, overflowed}`. `update` takes one cross-section with one presence entry per lane; more lanes than before is a listing (fresh lanes), fewer is `TickError::LaneCount`. New `TickError`s: `PresenceLength`, `LaneCount`, `LaneTimeWentBack` and `LaneTimeIsNan` (timestamps are checked per lane, on present cells only). Every error leaves the stream unchanged. `LoadError::Unsupported` stays in the enum (it is `#[non_exhaustive]`) but nothing produces it now.
- **Single instrument.** A panel program run through `Program::backtest` or `Stream` is one lane, always present, as in Python: a `cs` node there calls the same `cs_row` with one lane.
- **IR.** The parser accepts `cs_*` nodes only with IR 6's `lanes 1` line, never inside a `scan` body (W0306 in the compiler), with exactly three args and the parameters phase 2 writes (`pct` 0/1, `n` ≥ 1, a whole `ddof`). An arg that is a constant NaN is an empty `by` / `among` slot.
- **C ABI.** `weir_panel_batch(program, columns, n_columns, presence, lanes, rows, out, err, err_len, overflow)` and `weir_stream_update_panel(panel_stream, values, n_values, presence, lanes, out, n_out)`, with `weir_panel_stream_new` / `_free` / `_last_error` / `_lanes` / `_overflowed`. Presence crosses as bytes. `WeirTickError` gained a `lane` field and kinds 6–9.
- **Python.** `engine="auto"` now runs panels and `cs_*` programs on Rust; `engine="python"` still runs the reference engine. `RustProgram.batch_panel` mirrors `PyProgram.batch_panel`, and `RustProgram.panel_stream()` exposes the live panel for tests (the user-facing `live(universe=...)` is phase 4). A fixed-point overflow warning on a panel names the long row of the earliest overflowing (row, lane) cell; the Python engine names the lowest long row, so the two can name different rows when a frame isn't sorted by time.
- **Saving.** W0502 is gone: panel programs save as IR 7 with the `lanes 1` line, and `weir-run --panel` runs a saved panel program on a `weirpanl` data file through either schedule. The golden files `v7_panel_cs` and `v7_panel_ticked` (`.panel-golden`, one line per present cell) pin both schedules to the Python engine's bits, and `v6_panel` now has a single-instrument `.golden` instead of its `.error`.
- **Planted bugs** live in the Rust kernels behind a `cfg(test)` switch (`cs::plant`), so release builds carry none of it: an absent lane stepped with NaN (in both schedules, so only the goldens and single-instrument equivalence can catch it, and they do), a reduction summed in value order, ties ranked one after another by value, absent lanes counted in `cs_count`, and a new live lane created as a copy of lane 0. The unit tests in `engine/src/panel_tests.rs` plant each one, require a check to fail, revert it and require the checks to pass. The Python engine's planted bugs from phase 2 stay in `tests/test_cross_section.py`.
- **Tests.** Python: Rust == Python bit for bit on random panel programs and random panels (1–12 instruments, listings, delistings, gaps, coarse rounding, NaNs; programs with `log` / `exp` / `pow` are left out of the cross-engine comparison, as in the guarantee tests, because libm and Python may differ by an ulp), Rust's live panel fed one cross-section at a time == its backtest == Python's row schedule, pandas parity on both engines, single-instrument equivalence on both engines, and save / load parity through `weir-run --panel`. Rust: the goldens through both schedules, batch == live and D2 on random panels, and no panic on corrupted files run as panels.
- **Batch `cs` nodes are transposed in blocks.** Gathering each row's lanes directly from the lane-major columns reads with a stride of the panel's length; the batch schedule instead transposes 64 rows at a time, reading each lane's slice in order, so it stays in cache for any number of lanes. The rows still go through `cs_row` one by one, in order.
- **Benchmark.** `bench/panel_bench.py` (results in `bench/results.md`), a `cs_zscore` momentum signal over 100 to 500 instruments and 250 to 2,520 days: the Rust engine is 7–8× faster than the Python engine, and the engine alone is 1.3–5× faster than pandas' `groupby` code, but end to end from a long frame Weir was up to 2.2× slower than pandas, because most of the time was phase 1's validation and layout of the long frame in Python (pandas does no such checks). LUC-40 made loading fast: `from_long` reads the MultiIndex's codes (timestamps converted once per distinct value, per-row label arrays built only for error messages), `grid` checks duplicate pairs and each instrument's time order on the grid with no sort and lays it out lane-major (the engine's layout, so no transposes around the call), and any failed check reruns the reference path, which raises the exact error as before. End to end Weir is now 1.1–2× faster than pandas (500 × 2,520: 246 ms → 81 ms, against 93–113 ms for pandas).

## 10. Phase 5 as built

Decisions taken while implementing phase 5 (LUC-36), within D7:

- **`@strategy(sleeves=n)`.** `n_sleeves` is a parameter of the strategy, not the number of instruments in the panel. The panel's count includes instruments that only list later, so it reads the future, and a live process can't know it. It would also make the program depend on the data. Each instrument's broker starts with `capital / n` (the broker's `capital` parameter, computed once in Python). A panel backtest without `sleeves=` raises, and so does one with more instruments than sleeves. A sleeve that no instrument has used yet counts as cash in the account. Without `sleeves=` a strategy is exactly what it was.
- **The broker is a per-lane node, unchanged.** Both panel schedules already give every stateful node one state per lane, stepped only on the lane's present rows, so the #14 kernel runs per lane in both engines as it is. A `cs_*` op may come before the brokers: `entry=where(cs_top(mom, 3), 1, 0)` is a top-N strategy.
- **An absent bar leaves the broker untouched.** Pending orders keep waiting, and take effect at the lane's next present bar: a pending market entry or exit fills at that bar's open, and a resting limit and the brackets are checked against that bar's range. This is what the instrument's own frame does (D2), so each sleeve equals the strategy run alone on that instrument with `capital / n`. A present bar with a NaN open, high, low or close is still skipped as in #14.
- **The account is a new op, `cs_account`, not `cs_sum`.** `cs_sum` only sees the lanes present at a row, so an absent lane's sleeve would drop out of the account. `cs_account(x)` keeps each lane's latest non-NaN value (its one float of state per lane, the only `cs` op with state). At each row it sums the lanes that hold a value, in lane order with the same Neumaier compensation, and then adds `(n − m) · sleeve` for the sleeves no lane holds yet. Because only lanes holding a value are summed, the total doesn't depend on how many not-yet-listed lanes a grid has, so a backtest and a live panel that adds lanes as they list add the same numbers in the same order. A NaN equity (a NaN bar) keeps the sleeve's last value. The strategy gets two outputs, `account_equity` and `account_cash`, after the broker's 15. They hold the same value in every present lane of a row, and `PanelResult.equity` / `.cash` take one per timestamp. Params are `(n_sleeves, sleeve)`, with empty `by` / `among` slots.
- **IR 8.** By 0006's version rule a new op is a new version: IR 8 is IR 7 plus `cs_account`. A program with it is written as IR 8 with declaration lines both by `save()` and by `ir.to_text()`, so the ctypes text needs no special case. Other programs keep their versions. The golden `v8_future` (a refused version) became `v9_future`. The new goldens are `v8_panel_strategy.panel-golden`, which has delistings with a position open, gaps and a NaN open, and `v8_panel_strategy.golden`, the same program on one instrument.
- **Delisting: closed at the last close.** The strategy gets one more input, `_delist` (a `Bool`, after any `_entry`). It is true on an instrument's last bar when the instrument delists, and it is ORed into the broker's market-on-close argument, so a position open then is closed at that bar's close. The fill follows the market-on-close rules: slippage against the trader, commission charged, exit reason `"close"`. This is LUC-35's rule, exit at the last close. An entry pending for that bar's open fills and then closes at the close, a round trip. In a backtest the flag is derived: an instrument whose last row comes before the panel's last timestamp delists on that row, and one that trades to the end doesn't, so its position stays open (`open_trades`). A `_delist` column in the data overrides the derivation. A missing last bar or two looks like a delisting. Live, the caller sets `_delist` on the last bar, as an exchange announces delistings ahead; `LiveStrategy.update` defaults it to false. Knowing that a bar is the last is lookahead for a signal (W0107), but here it is a fill rule fed as data, not something the rules can read.
- **`when_in_position="reverse"` is refused with sleeves** (W0405). With a reversal at the delisting bar's open, that bar would hold two exits, which the per-bar columns can't represent (the same reason #14 refuses market-on-close with reversals). Reversing strategies still run one instrument at a time. Supporting them on panels is a follow-up.
- **Python API.** `strategy.backtest(panel)` takes long and wide frames, as signals do, and returns a `PanelResult`. It has `bars` (every broker column per (timestamp, instrument) row, plus the account's), `equity` and `cash` (the account per timestamp), `instruments` (in lane order), `res[name]` (that instrument's `Result`, with its sleeve as capital), `trades` (all closed trades with an `instrument` column; `entry_bar` / `exit_bar` count the instrument's own bars), `open_trades` and `stats()` (the account's equity, every trade, `capital`). The trade lists are derived in Python, as 0006 says. A strategy with sleeves on a single frame defaults `_delist` to false.
- **`random_entry_control`** works on panels. Each instrument gets as many random entries as it really had, with the same sides, at random positions among its own bars (never its last). Positions don't depend on the frame's row order, so a long frame and wide frames draw the same runs. The account's Sharpe is compared.
- **Live.** Rust's `PanelStream` runs panel strategies, one cross-section per call, adding lanes as instruments list. Python's `live(universe=...)` is phase 4 and still to come. A single-instrument `live()` of a strategy with sleeves works and takes `_delist`.
- **W0902** (cross-sections of fewer than 2 instruments) is only for programs that compare instruments; `cs_account` alone doesn't trigger it.
- **Tests** (`tests/test_panel_strategies.py`, `engine/src/panel_tests.rs`). On random panel strategies (random rules, and rules from the random program generator, with every sizing and cost), random OHLC panels (listings, delistings, gaps, NaN bars, coarse prices) and both engines:
  - Rust == Python, bit for bit.
  - Backtest == live: Rust's `PanelStream`, fed one cross-section at a time with lanes added as they list, and an independent Python row schedule that creates a lane's kernels when it lists.
  - Each sleeve's broker columns equal the strategy run alone on that instrument, with `capital / n`, except on the bar it delists.
  - The account equals an independent lane-order sum.
  - No delisted instrument keeps a position.
  - A one-lane panel equals today's single-instrument strategy, bit for bit.
  - Long and wide frames agree.
  - Saved strategies run through `weir-run --panel` with the same bits.
  - Hand cases: a pending order waiting across absent bars, a late listing starting fresh with its sleeve, and a delisting close.
- **Planted bugs**, each caught and then reverted:
  - **An absent lane's broker stepped:** stepped again on the lane's last bar, in Rust's live schedule (`Bug::AbsentBrokerStepped`), caught by batch == live on random strategy panels. In Python, a forward-filled gap is caught by the pending-order hand case.
  - **Sleeves summed in value order:** `Bug::SleevesInValueOrder` in Rust, and a patched `account_sum` in Python, caught on a cross-section whose compensated sum depends on the order.
  - **A new lane given non-fresh broker state:** Rust's `Bug::StaleNewLane`, caught by batch == live on strategies; in Python, the first lane's broker shared with later lanes, caught by the sleeve check.
  - **A delisted position left open:** the delisting flags patched to zero, caught by the delisting check.

