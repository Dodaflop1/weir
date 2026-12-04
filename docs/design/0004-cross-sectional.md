# Design: cross-sectional operations across many instruments (#4)

Status: **approved** (D1–D7 as recommended). Phase 1 (panel input and lanes in the Python engine) and **phase 2 (`cs_*` operators in the Python engine, LUC-29) are implemented**; phases 3–6 are not yet. The phase 2 question on ticked prices is settled: `cs_mean`, `cs_demean`, `cs_sum` and `cs_zscore` of a ticked `Price` convert to a plain `Price` first, and the order-only ops read tick counts (§8). Panel programs are IR 6; 0006's saved format moves to IR 7.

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
- **Rust refuses panel programs cleanly** until phase 3: IR 6 parses, and a `cs_*` op or `lanes` line gives `LoadError::Unsupported { line, op }` naming the first one. Python never sends one: `engine="auto"` runs a program with `cs_*` ops on the Python engine, and `engine="rust"` raises a `ValueError` naming the op. A `cs_*` program on a single instrument (a plain frame, or `live()`) is a panel of one lane, always present, so `backtest` and `live` still agree bit for bit.
- **`cs_sum`** is public as well as being phase 5's equity node, with the same `by=` / `among=` and NaN for an empty cross-section.
- **Category** values are whole-number codes or labels (strings are numbered in sorted order). `Category == 3`, `Category != other` are allowed; arithmetic, comparisons by order, windows, lags, `where` branches and `cs_*` of a Category are **W0209**, as is a `by=` that is not a Category. A `scan` state cannot be a Category.
- **W0107** is raised by `has_next`, `is_last_bar` and `will_delist`, which exist only to explain why. `x.count()`, `x.all()` and `x.any()` are W0102 like the other full-sample statistics, so `close.notna().all()` is caught.
- **W0306** fires only for a `cs_*` op that depends on the scan's state; a cs value computed outside the state may be read inside the step (it is a capture, computed outside the loop).
- **Runtime warnings** are `weir.WeirWarning`. W0901 fires with at least 50 instruments over at least 3 years when no instrument's last row comes before the final 1% of the panel's timestamps (a missing last bar or two is not a delisting). D3's "fewer than 2 instruments on average" warning is **W0902**, for programs with `cs_*` ops. `backtest(universe=[...])` raises a `ValueError` pointing at `among=`.
- **Schedules.** The column schedule runs node by node: a per-lane node over each lane's present rows with the existing column code, a cs node row by row over the grid with `cs_row`. Tests check it bit for bit against an independent row-at-a-time schedule (the one live panels will use) on random panel programs.
- **pandas tolerances** (§5): `cs_rank` (with and without `pct`), `cs_count`, `cs_top` and `cs_bottom` match pandas bit for bit. `cs_sum`, `cs_mean` and `cs_demean` match to 1e-12 times the group's largest |x|, and `cs_zscore` to 1e-12 relative, because pandas sums groups in its own order; all four also match bit for bit an oracle that sums in lane order with Neumaier compensation. Neumaier sums are order-independent on almost all random data, so the test panels plant a cross-section whose sum depends on the order, which is what lets the "summed in value order" planted bug be caught.
