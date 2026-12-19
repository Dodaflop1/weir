# Codebase health and speed audit: 0.8.0

Linear LUC-121. An audit of release 0.8.0 (`main` at `48b76dd`, tag `v0.8.0`): where Weir is slow, where its code is
messy, and what each fix would gain. Nothing here changes code. Each fix is meant to be built later, one at a time,
after the owner picks it.

Scope: `python/weir/` (except `research.py`, which the bull-flag shadow run hashes), `engine/`, `engine-capi/` and
the docs. `case-studies/bull-flag/` was not touched either.

## In short

- **Live updates are where the time goes, and almost none of it is the engine.** A plain signal's `update()` costs
  1.0–2.3 µs, of which the Rust engine is 30–160 ns. The rest is Python: checking and converting the values, the
  ctypes call and copying the outputs back.
- **Two input types make live updates much slower.** A timestamp input (`Time`) adds about 5 µs to every update,
  and each price on a tick grid (`Price(tick=...)`) adds about 15 µs. A strategy on a tick grid costs 78 µs a bar
  live, against 11 µs without the grid. Both are small, low-risk fixes in Python, already prototyped.
- **Backtests copy their results twice.** Building the results table in one step instead makes a 1M-bar strategy
  backtest 31% faster, and a 10M-tick signal with four outputs 21% faster, with identical results.
- **The recursive-signal gap is still open.** LUC-93's fix (design 0001 §8, native code for common `scan`
  bodies) was approved but never built. `ut_bot` is still 6–10× slower than Numba, and `ta.rma`'s recursive part
  costs 3–6× an `ema`.
- **The code is in better shape than its file sizes suggest.** Very little is copied verbatim. The engine has no
  `unsafe` code, no dead C ABI symbols and no panics on the tick path. The real debt is logic kept in step by
  hand: in several places, adding an operator or an IR version means editing 7–9 places, and in a few of them a
  forgotten edit still compiles.

## How this was measured

- **Host.** A 4-vCPU cloud VM: Intel Xeon @ 2.30 GHz, Linux 6.18.44, Python 3.13.18, numpy 2.5.3, pandas 3.0.5,
  Polars 2.2.0 (one thread), Numba 0.68.1, rustc 1.97.0. This is the same machine type as host B in design 0001
  §8.2. `bench/results.md` came from a 2.10 GHz host, so compare ratios, not times, across the two.
- **Benchmarks.** `bench/bench.py` (1M and 10M ticks), `bench/rolling_bench.py`, `bench/panel_bench.py --quick`,
  `bench/sweep_bench.py intraday` (200 settings) and `cargo bench --bench tick`. `bench/results.md` was restored
  after each run.
- **Profiles.** py-spy 0.4.4, with `--native` for the engine's own frames. `perf` was not used.
- **Prototypes.** Each speed fix's gain was measured on a throwaway script that replaced one function at run time.
  Those scripts are outside the repository and were never committed. Before timing, each prototype was checked to
  give identical outputs: values bit for bit including NaN, and equal frames, trades and stats. A gain marked
  **measured** comes from such a prototype; **estimated** means it was worked out from a profile and not built.
- **Code health.** Function lengths come from an `ast` script (Python) and a brace-matching script (Rust).
  Duplication was found by normalised-AST and token comparison plus `diff` of the candidate ranges. Dead code was
  found with vulture, then each name was confirmed by grepping the whole repository: python, tests, docs, examples,
  case studies, bench, scripts, the C header and `__all__`. Anything that couldn't be backed up this way was
  dropped.

## Ranked findings

Ranked by gain against risk: the first rows give the most for the least risk. **S** is speed and **C** is code
health. "Parity" means backtest == live, and Rust == the Python reference engine, bit for bit. No fix in this
list changes a public API, except where the last column says so.

| # | Finding, in plain words | Gain | Risk | Public API |
|---:|---|---|---|---|
| 1 | [S1](#s1-a-price-on-a-tick-grid-makes-live-updates-15-slower): a price on a tick grid makes live updates about 15× slower | live signal 16.9 → 2.6 µs a tick (measured); strategy about 78 → 15 µs a bar (estimated) | low–medium | no |
| 2 | [S2](#s2-a-timestamp-input-makes-each-live-update-4-slower): a timestamp input makes each live update 4× slower (5 µs more a tick) | 6.0 → 1.4 µs a tick (measured) | low | no |
| 3 | [S3](#s3-backtest-results-are-copied-twice-on-the-way-out): backtest results are copied twice on the way out | 31% off a 1M-bar strategy backtest, 21% off a 10M-tick multi-output signal (measured) | low | no |
| 4 | [S4](#s4-a-strategys-live-update-recomputes-its-column-names-every-bar): a strategy's live update recomputes its column names every bar | 12.6 → 7.1 µs a bar (measured) | low | no |
| 5 | [C1](#c1-a-forgotten-case-in-the-engines-matches-compiles-silently): a forgotten case in the engine's `match`es compiles silently | closes a hole that can drop an op's state from snapshots | none | no |
| 6 | [S5](#s5-each-live-update-pays-for-the-ctypes-call-several-times-over): each live update pays for the ctypes call several times over | `update()` 0.72–1.08 → 0.44–0.63 µs at the binding (measured) | low | no |
| 7 | [C2](#c2-the-ir-version-is-chosen-in-two-places): the IR version is chosen in two places | prevents a saved program getting a different fingerprint from the one that ran | low | no |
| 8 | [S6](#s6-panel-strategy-results-are-built-one-instrument-at-a-time): panel strategy results are built one instrument at a time | 3–5× faster panel strategy backtests (estimated) | low–medium | no |
| 9 | [S7](#s7-luc-93s-native-scan-bodies-were-approved-but-not-built): LUC-93's native `scan` bodies were approved but not built | `ut_bot` 2.1–2.6× faster (design 0001's measurement); `ta.rma`/`ta.atr` users too | medium | no |
| 10 | [C3](#c3-the-order-of-fills-within-a-bar-is-written-four-times): the order of fills within a bar is written four times | one place to change; pairs with S6 | low–medium | no |
| 11 | [C4](#c4-the-c-abi-repeats-its-error-plumbing): the C ABI repeats its error plumbing | about 250 of 2,436 lines | none | no |
| 12 | [C5](#c5-brokerrs-is-5541-lines-and-its-main-function-471): `broker.rs` is 5,541 lines and its main function 471 | easier review of the most parity-critical file | none for the move; medium for `step_bar` | no |
| 13 | [C6](#c6-backtest-sweep-and-live-build-the-same-results-by-hand): backtest, sweep and live build the same results by hand | one place that keeps them equal | low | no |
| 14 | [C7](#c7-four-python-modules-should-split): four Python modules should split | smaller files with clear owners | low with re-exports | module paths: decide before 1.0 |
| 15 | [C8](#c8-twelve-functions-run-over-150-lines): twelve functions run over 150 lines | readability | low, except the two broker functions | no |
| 16 | [C9](#c9-the-same-rolling-variance-arithmetic-three-times): the same rolling-variance arithmetic three times | one copy of a hot, exact loop | medium | no |
| 17 | [C10](#c10-dead-code-about-40-lines): dead code, about 40 lines | less to read | none | no |
| 18 | [C11](#c11-the-two-engines-spell-the-same-errors-separately): the two engines spell the same errors separately | one place for 13 message templates | low | no |
| 19 | [C12](#c12-cheap-lock-ins-for-the-engine): cheap lock-ins for the engine | keeps today's clean state clean | none | no |
| 20 | [C13](#c13-three-grammars-for-durations): three grammars for durations | users get one rule | low | **yes**: accepted inputs change |
| 21 | [C14](#c14-small-items): small items | tidiness | none | no |

## Speed findings

### S1. A price on a tick grid makes live updates 15× slower

**In plain words:** when a price input is declared on a tick grid, each live update checks it with code written
for whole columns, which costs about 15 µs per price.

- **Where:** `python/weir/ticks.py:37` (`tick_counts`). It is called with a one-element array for every ticked
  input on every update: `compiler.py:2383` (signals and strategies), `live.py:383` and `live.py:796` (portfolios
  and panels), and `futures.py:1488` (futures chains).
- **Cost (measured):** for a one-value array, `tick_counts` makes about 50 Python-level calls, most of them numpy's,
  and enters two `np.errstate` context managers: 14.3 µs in all. A signal with one ticked input costs 16.9 µs a tick live, against 0.95 µs with
  a plain `Price`. A strategy with ticked OHLC, the order layer's usual setup, costs 77.8 µs a bar, against
  11.2 µs with plain prices.
- **Fix:** add a scalar path for one plain float. Do the same IEEE steps in Python floats: scale, round half to
  even, the same tolerance with `math.ulp` for `np.spacing`, and the same range check. Fall back to the column
  code for anything unusual (NaN, off the grid, near 2^48 ticks), so errors keep their exact text.
- **Gain:** a prototype took the one-input signal from 16.2 to 2.6 µs a tick (**measured**). Most of what remains
  is the prototype's own wrapping, so a direct path should be lower. For a strategy with four ticked prices, about
  78 → 15 µs a bar (**estimated**: four scalar checks instead of four array checks).
- **Risk to parity: low–medium.** A backtest converts whole columns, and live must give the same tick counts bit
  for bit. The prototype agreed with `tick_counts` on 201,004 of 201,005 values. The one difference was `-0.0`:
  Python's `round()` returns `0.0`, while `np.rint` keeps the sign. So the fix must copy the sign, and needs a
  randomised test of the scalar path against the column path, including -0.0, NaN, values off the grid and values
  near the limits.
- **Public API:** none.

### S2. A timestamp input makes each live update 4× slower

**In plain words:** a live update with a timestamp checks it with code written for whole columns, which costs
more than the rest of the update together.

- **Where:** `python/weir/clock.py:59` (`scalar_us`) wraps the value in a one-element array and calls `to_us`
  (`clock.py:31`). `to_us` runs eight numpy operations and an `any()` on it (`clock.py:51`). It is called per tick from
  `compiler.py:2379`, and `futures.py:1443` and `1503`. `live.py:56` (`_us`) is a second converter with the same
  pattern (see C14).
- **Cost (measured):** a signal with a `Time` input costs 6.0 µs a tick when the time is given as microseconds,
  and 4.2 µs when it is a `datetime`. Without the input it costs 1.0 µs. The `update` column of the rolling
  operators' table in `bench/results.md` (6.0–6.8 µs) is mostly this cost, because those signals take `t: Time`.
- **Fix:** a scalar path for a plain `float` or `int`: finite, whole, and within ±2^53 (`MAX_US`), the same
  predicate on one value. Anything else falls back to today's code.
- **Gain:** 6.0 → 1.4 µs a tick, 4.2× (**measured**, identical values on every tick).
- **Risk to parity: low.** It returns the same float, and the fallback keeps every error unchanged.
- **Public API:** none.

### S3. Backtest results are copied twice on the way out

**In plain words:** after the engine finishes, Weir copies the whole result table twice to build the pandas
frame. Building it in one step is a third faster for strategies.

- **Where:** `python/weir/orders.py:1172` (`Strategy._shape`) and `python/weir/compiler.py:1995`
  (`Signal._shape`, signals with several outputs). Both build `pd.DataFrame(dict(zip(names, rows)))`. For a
  strategy, `_pad` (`orders.py:1144`) has already copied every output row into a new array. pandas then copies
  every column again to build one block.
- **Cost (measured):** in a 1M-bar strategy backtest (ATR Trend, 284 ms), 55% of the time is `_shape`: `_pad`
  27% and the frame 29%. The engine itself is about 38%.
- **Fix:** pass the `(k, T)` array to pandas as one block: `pd.DataFrame(arr.T, columns=names, index=index,
  copy=False)`. The frame comes out with the same float64 block and column order.
- **Gain (measured):** the ATR Trend strategy at 1M bars takes 277 → 192 ms (−31%), with equal `bars`, `trades`
  and `stats()`. `bands` (four outputs) at 10M ticks takes 473 → 375 ms (−21%), with an equal frame. That widens
  Weir's lead over Numba on `bands` (518 ms on this host). Removing `_pad`'s own copy too, when no column needs
  padding, would gain more (not measured).
- **Risk to parity: low.** Only the frame's construction changes, not its values. The frame becomes a view of a
  freshly allocated array that nothing else holds.
- **Public API:** none: same frame, same dtypes.

### S4. A strategy's live update recomputes its column names every bar

**In plain words:** on every live bar, a strategy re-derives its column names from its compiled program, three
times, though they can never change.

- **Where:** `python/weir/orders.py:1136` (`_broker_names`) and `1130` (`_base_columns`) are properties that
  re-scan the IR for the broker node and decode its flags on every access. `_pad_values` (`orders.py:1158`) uses
  them on every bar, called from `LiveStrategy.update` (`orders.py:3968`). In addition,
  `RustStream.update_all` returns `list(self._out)` (`engine_rust.py:908`): `list()` over a ctypes array of 4
  doubles costs 310 ns, against 100 ns for `self._out[:]`.
- **Cost (measured):** a strategy's live update costs 12.6 µs a bar. The engine's share is 0.21 µs (p50 of
  `cargo bench --bench tick` on the same strategy). In the profile, 47% of the bar is `_pad_values`, and 29% of the bar is
  re-deriving the broker's names there and in `_step`.
- **Fix:** compute the names once per strategy, for example with `functools.cached_property`. A strategy's IR is
  set once, in `compiler.py:1058`, and never reassigned. Return a slice of the output array instead of `list()`.
- **Gain (measured):** 12.6 → 8.2 µs a bar from the cache, and 7.1 µs with the slice too (1.8×). The `Step`s
  were identical on all 50,000 bars.
- **Risk to parity: low.** Same values and same order. The only assumption is that the IR doesn't change after
  compile, and nothing assigns it.
- **Public API:** none.

### S5. Each live update pays for the ctypes call several times over

**In plain words:** the engine does 3–12% of the work of a live update. The rest is the Python wrapper around it,
which can be made 1.5–2× cheaper without touching the engine.

- **Where:** `python/weir/engine_rust.py:853` (`RustStream.update`), `901` (`update_all`) and
  `python/weir/compiler.py:2366` (`LiveSignal.update`).
- **Cost (measured):** one update, split by layer (ns, median of 7 passes over 100,000 ticks):

  | signal | inputs | `live.update` | `RustStream.update` | fill buffer + ctypes | ctypes call alone | engine alone |
  |---|---:|---:|---:|---:|---:|---:|
  | `mean_rev` | 2 | 1,381 | 1,200 | 766 | 492 | 49 |
  | `zscore_100` | 1 | 995 | 782 | 645 | 473 | 32 |
  | `ema_cross` | 1 | 1,034 | 802 | 660 | 490 | 50 |
  | `ut_bot` | 3 | 1,362 | 1,081 | 914 | 611 | 158 |
  | `bands` | 2 | 2,318 | 1,559 | 935 | 699 | 88 |

  The cheapest possible ctypes call into the library (a one-argument getter) costs 174–188 ns. Today's costs come
  from four places:

  - The `argtypes` conversion of a `POINTER(c_double)` on every call.
  - Filling the buffer one element at a time (121 ns for two values, against 58 ns for a slice).
  - For any NaN output, a second ctypes call to ask whether the tick was rejected. `mean_rev` outputs NaN on 68% of
    ticks.
  - For several outputs, `list()` over the output array, plus the `dict` in `LiveSignal.update`.
- **Fix:** call the existing export `weir_stream_update_checked` (a status code, with the value through a pointer)
  with ctypes arguments built once, fill the buffer by slice, and raise on a non-zero status. That leaves no second
  call for NaN outputs. Add a fast path in `LiveSignal.update` for a signal with no time, tick, derived, event or
  split inputs, decided once at construction. Use `self._out[:]` (S4).
- **Gain:** a prototype of the binding layer, with the rejection check kept, takes `RustStream.update` from
  0.72–1.08 µs to 0.44–0.63 µs (**measured**, identical outputs on 100,000 ticks of `mean_rev`, `zscore_100`,
  `ema_cross` and `ut_bot`). With the `LiveSignal` fast path, a whole `update()` should come to about 0.6–1.0 µs
  (**estimated**), close to Numba's jitted step called from Python (0.47–0.72 µs on this host).
- **Going further (not recommended before 1.0):** a CPython extension (PyO3 with the stable ABI) would bring a
  call to roughly 100–250 ns (**estimated**, not measured). It would also add the engine's first dependency, a
  second binding to maintain, and a change to how wheels are built.
- **Risk to parity: low.** The engine and the values passed are unchanged. A rejected tick must still raise the
  same error and change nothing, and the existing backtest == live and error tests cover that.
- **Public API:** none. No C ABI change: the export already exists and is in `weir.h`.

### S6. Panel strategy results are built one instrument at a time

**In plain words:** a panel strategy's backtest spends almost all its time building small pandas tables, one per
instrument, after the engine has finished.

- **Where:** `python/weir/orders.py:3567` (`PanelResult.__init__`) calls `_trade_table` (`orders.py:2185`) once
  per instrument. Each call builds a pandas frame, inserts two time columns, adds an `instrument` column with
  `assign`, and then everything is concatenated and sorted.
- **Cost (measured):** 200 instruments × 400 days: the strategy takes 255–329 ms over two runs, and the signal on
  the same panel 4.5 ms. 93% of the profile is `PanelResult.__init__`, and at least 70% of it is per-instrument
  pandas work (`DataFrame.__init__`, `insert`, `assign`). That is a fixed cost of about 1.5 ms per instrument.
- **Fix:** pair the trades of every instrument at once in numpy, the way `sweep.closed_trades` (`sweep.py:209`)
  already does with its `group` argument. Then build one frame and sort it once. This is also the natural place to
  fix C3.
- **Gain:** 3–5× on the panel strategy backtest (**estimated** from the profile; not prototyped).
- **Risk: low–medium.** Engine outputs are unchanged, but the trade table must come out identical: row order, the
  `entry_bar`/`exit_bar` counts within each instrument, dtypes, the split and capacity columns, and the open
  trades. The existing panel tests compare trade tables.
- **Public API:** none.

### S7. LUC-93's native scan bodies were approved but not built

**In plain words:** the planned fix for slow recursive indicators (UT Bot's stop, `ta.rma`, `ta.atr`) was
approved in December and has not been started. The gap it targets is still there.

- **Where:** `engine/src/ir.rs:286`–`370` (`Scan::tick`, `Scan::run`, `Scan::run_pure`). This is still the
  interpreter that design 0001 §8.2 profiled. There is no registry of canonical bodies anywhere in `engine/src`,
  and `bench/bench.py` doesn't have the `rma_atr` or `supertrend` cases §8.5 planned.
- **Cost (measured, this host):**
  - `ut_bot` is 9.9× slower than Numba at 1M ticks (40.9 against 4.1 ms) and 6.3× at 10M (448 against 71 ms).
  - `ema_cross` is 2.8× and 1.7× slower.
  - Live, inside the engine, `ut_bot` costs 162 ns a tick (Numba 4 ns).
  - `ta.rma(close, 14)` costs 21–23 ns a tick against 2.2–4.7 ns for the `ema` kernel. Taking out its seed
    (`ffill(rolling_mean)`, 7–9 ns), its `scan` alone is 3.0–6.3× an `ema`. That is past design 0019's own gate of
    2× (D8).
  - `ta.atr(14)` costs 25–27 ns a tick.
- **Fix:** build design 0001 §8.3 D2 as approved: native loops for canonical `scan` bodies, matched exactly at
  load, in both `Scan::run` and `Scan::tick`, with the oracles of D4. Start with UT Bot's stop, then the seeded
  average behind `ta.rma`, `ta.atr`, `ta.rsi` and `ta.dmi`, after the §8.5 gate. Add the §8.5 bench cases first,
  so before and after can be compared.
- **Gain:** `ut_bot` 44–47 → 17–19 ns a tick (2.1–2.6×). That was measured by the design's own end-to-end
  prototype on host B, which is not in the repository, so it was not re-measured here. The `ta.rma` gain is
  **estimated**: its `scan` is about 14 ns of its 21–23 ns.
- **Risk to parity: medium.** This is new code on the parity-critical path. D3 and D4 keep the IR, snapshots and
  output bits unchanged, and use the Python engine running the `scan` as written as the oracle, mutant bodies
  that must not match, batch == live, and planted bugs.
- **Public API:** none. No IR change, so saved programs and fingerprints are unaffected.

## Code-health findings

### C1. A forgotten case in the engine's matches compiles silently

**In plain words:** in a few places in the engine, adding a new operation and forgetting one spot still compiles
and quietly does the wrong thing, such as leaving the operation's state out of snapshots.

- **Where:**
  - `engine/src/ir.rs:394`, `449` and `505`: `reserve_one`, `save_op` and `load_op` end in `_ => {}`, although
    the snapshot `tag()` match is exhaustive. A new stateful `Op` missed there compiles, and its state is not saved
    or restored.
  - `make_rolling` (`ir.rs:1196`–`1202`, `1255`) treats any unlisted name as `rwsum`, and `make_operator`
    (`ir.rs:1277`–`1282`, `1320`) as `valuewhen`. So a name added to the op list without its own arm parses as
    the wrong op.
  - `engine-capi/src/lib.rs:204` maps any future refusal (the enum is `#[non_exhaustive]`) to code 18, which is
    also `Retract`'s code.
- **Cost:** adding an `Op` already touches 9 `match`es in 3 files (`ir.rs` 278, 411, 443, 499, 1326, 1342, 2415;
  `batch.rs:218`; `stream.rs:50`). A new stateful kernel needs 8 places in Rust and about 11 in Python. Its
  snapshot tag number is typed by hand in both languages (`kernels.rs:2064`, `engine_py.py:6524`). Wildcards make
  a miss silent.
- **Fix:** list every case. Stateless ops get an explicit `=> {}`. Unknown names become a load error. The C ABI
  gets a distinct code for an unknown refusal. Add a test that the two tag tables agree. About 15 lines.
- **Gain:** a forgotten case becomes a compile error, so this class of snapshot bug can't ship.
- **Risk:** none. Behaviour, snapshots, goldens and fingerprints are unchanged today.
- **Public API:** none (an unknown-refusal code only matters for refusals added later).

### C2. The IR version is chosen in two places

**In plain words:** the rule that picks a saved program's format version is written out twice, and the two
copies must be edited together.

- **Where:** `python/weir/compiler.py:402`–`433`, an 18-branch `if/elif` in `IR.to_text`, and `compiler.py:2083`
  –`2098`, the same 17 tests as a chain of conditional expressions in `Signal.saved_ir`.
- **Cost:** every new IR version must be added to both, in the same order. If they drift, `save()` writes a
  different version header from `to_text()`, and a program loaded from the file gets a different fingerprint from
  the one that ran the backtest.
- **Fix:** one `IR.feature_version()` that both call.
- **Risk: low.** Check that the IR text goldens stay byte for byte.
- **Public API:** none.

### C3. The order of fills within a bar is written four times

**In plain words:** the rule for which fill comes first within a bar (exit, entry, close-out, second exit) is
coded in four places that must agree.

- **Where:** `orders.fill_events` (`orders.py:2066`), `orders._trade_table` (`orders.py:2185`),
  `sweep.closed_trades` (`sweep.py:209`, which repeats `_trade_table`'s event block line for line: the only
  15-line verbatim copy in the package) and `orders._cost_events` (`orders.py:2630`). The capacity path already
  shares one helper (`walk_trades`).
- **Fix:** one numpy helper for the event order, used by all four. Best done with S6.
- **Risk: low–medium.** `res.trades`, the sweep's statistics and `res.costs()` must stay identical. Tests exist
  for each.
- **Public API:** none.

### C4. The C ABI repeats its error plumbing

**In plain words:** in the layer Python calls into, the same error-handling code is pasted many times.

- **Where** (`engine-capi/src/lib.rs`):
  - `status` (567–579) and `panel_status` (1789–1801) are identical, as `diff` shows. A third copy is inline at
    1007–1016.
  - The bodies of `weir_stream_last_error` (722) and `weir_panel_stream_last_error` (1084) are identical.
  - At least four batch entry points repeat the same result-to-error-buffer block (506, 789, 855, 921).
  - The stream functions repeat the same null check, `catch_unwind` and status wrapper (53 `catch_unwind` calls in all).
- **Cost:** about 250 of 2,436 lines, and a fix to the error path must be repeated in every copy. A small
  inconsistency has already crept in: `len * outputs` is unchecked at 502, 661 and 1468, while the panel paths
  use `checked_mul`.
- **Fix:** private helper functions, keeping every `extern "C" fn` signature written out literally, because
  `engine-capi/tests/header.rs` reads those signatures from the source. Not a macro, for the same reason.
- **Risk:** none. The ABI is unchanged.
- **Public API:** none.

### C5. broker.rs is 5,541 lines and its main function 471

**In plain words:** the file that decides every fill is too big to review comfortably, and most of its bulk is
tests and setup code that can move out without changing a line of logic.

- **Where:** `engine/src/broker.rs`. Lines 3413–5541 (2,128 lines) are an inline test module. `step_bar`
  (2737–3207, 471 lines) is the bar's whole fill logic. `with_blocks` (998–1257, 260 lines) builds a struct with
  84 fields. `broker/account.rs` already shows the pattern of a submodule.
- **Fix, in two steps:**
  1. A pure move. Tests go to `broker/tests.rs`, and the layout constants, option blocks, intrabar path, roll,
     margin, fills and snapshot code go to files under `broker/`. That takes `broker.rs` to about 3,400 lines and
     then much less.
  2. Split `step_bar` into methods along its existing numbered phases: open and intrabar (2850), close (2989),
     then the rest (3019). The Python mirror, `Broker.step` (`engine_py.py:4631`, 338 lines), splits the same way
     in the same change, so the two stay comparable side by side.
- **Risk:** none for step 1. Medium for step 2, which is the most parity-sensitive code in the crate: it needs the
  goldens, the property tests and the tick benchmark before and after. Grouping `with_blocks`' fields must keep
  the snapshot write order.
- **Public API:** none. `Broker` is private (design 0006).

### C6. Backtest, sweep and live build the same results by hand

**In plain words:** the code that makes a sweep's row match a backtest, and a live replay match a backtest, is
copied rather than shared.

- **Where:**
  - A panel `PortfolioResult` is built in `portfolio.py:376`, `sweep.py:533` and `live.py:1386`. Its
    single-instrument form is in `portfolio.py:398` and `sweep.py:524`.
  - `PanelResult` is built in `orders.py:1894` and `live.py:1232`.
  - The sleeves errors are copied in `orders.py:1884` and `sweep.py:590`, and the sweep's copies have lost their
    hints.
  - The W0907 text is in `portfolio.py:369` and `sweep.py:542`, with a comment saying it is "kept in step by hand".
  - The event-feeding loop is written twice, in `PyStream.feed` (`engine_py.py:7150`) and
    `RustStream._feed_events` (`engine_rust.py:924`), with identical `_push_table` helpers.
- **Fix:** small factory methods on the result classes, and one event-feeding helper both engines call.
- **Risk: low.** These copies are what keep `live.warmup(log)` equal to `backtest`, so the factories must take
  over exactly what each copy does today.
- **Public API:** none.

### C7. Four Python modules should split

**In plain words:** four files hold several unrelated jobs each, and they can be cut into smaller files that still
import the same way.

Sizes:

- `engine_py.py`: 7,629 lines.
- `orders.py`: 4,033 lines, with 112 module-level functions and classes.
- `expr.py`: 3,199 lines.
- `compiler.py`: 2,540 lines.

Proposed splits, highest value first:

- **`orders.py`** into order types, trade tables, splits, the cost report, summaries and results. `Step` and
  `LiveStrategy` move to `live.py`.
- **`engine_py.py`** into a package whose files mirror the Rust files (kernels, broker, portfolio, events, stream).
  That keeps the reference engine readable next to the Rust it specifies. Its broker IR layout section (3041–3520)
  is the only part the front end needs.
- **`compiler.py`** into the IR (`IR`, lowering, `to_text`) and `Signal`. `LiveSignal` moves to `live.py`, which
  also removes the compiler ↔ live import cycle.
- **`expr.py`** by operator family. Lowest value: it is long, but each operator is short and independent.

- **Fix:** keep each old module as a facade that re-exports what moved, so every import in tests, docs and case
  studies keeps working. Moves only, with no logic changes.
- **Risk: low** with facades. No parity risk if each step is a pure move.
- **Public API: decide before 1.0 (LUC-99).** These module paths are not in the generated reference, which comes
  from `weir.__all__`. But they are importable, and `case-studies/crypto-universe/study.py:87` uses
  `weir.orders.BROKER_OUTPUTS`. Before 1.0, decide whether module paths below `weir` are public. If they aren't,
  say so in the docs, and the facades can go later.

### C8. Twelve functions run over 150 lines

**In plain words:** a dozen functions are long enough to be hard to read in one go. Most of them split cleanly
along their existing steps.

| Lines | Function | Where | Split |
|---:|---|---|---|
| 471 | `step_bar` | `engine/src/broker.rs:2737` | by phase (C5); medium risk |
| 338 | `Broker.step` | `python/weir/engine_py.py:4631` | with `step_bar`, never alone |
| 260 | `with_blocks` | `engine/src/broker.rs:998` | by flag block (C5) |
| 257 | `fragility` | `python/weir/fragility.py:516` | by report section; low risk |
| 239 | `parse_ops` | `engine/src/ir.rs:633` | one function per op family |
| 233 | `TickError::fmt` | `engine/src/lib.rs:2004` | message helpers per variant group |
| 229 | `walk_forward` | `python/weir/overfitting.py:604` | split, fit, score phases; low risk |
| 213 | `Broker.__init__` | `python/weir/engine_py.py:3593` | with `with_blocks` |
| 205 | `Strategy._broker` | `python/weir/orders.py:1336` | by flag block; low risk |
| 171 | `parse_body` | `engine/src/ir.rs:2133` | with `parse_ops` |
| 165 | `parse_decls` | `engine/src/ir.rs:1857` | one function per declaration kind |
| 158 | `compile_rules` | `python/weir/account_rules.py:171` | per rule; low risk |

Just under the line: `expr.scan` (148), `sweep.sweep` (135), `orders.cost_table` (131) and `events.resolve` (131).

### C9. The same rolling-variance arithmetic three times

**In plain words:** the running mean and variance at the heart of `rolling_std` and `zscore` is written out three
times in the Rust kernels.

- **Where:** `RollVar` (`engine/src/kernels.rs:1006`) and `TimeVar` (`kernels.rs:1610`) have identical
  `add`/`remove` bodies: `diff` of 1024–1046 against 1637–1659 prints nothing. `RollVar::run`
  (`kernels.rs:1145`–`1186`), the batch fast path, inlines the same arithmetic a third time. `RollCo`
  (`rolling.rs:772`) already shows the cleaner pattern, with shared `add`/`remove` on one struct.
- **Fix:** one shared struct for the running moments, used by all three, with the operations in the same order
  and the snapshot save/load order unchanged.
- **Risk: medium.** It is the hot path of the signals that beat Numba, and it is parity-critical. It needs the
  goldens, the property tests and `bench.py` before and after.
- **Public API:** none.
- **Also:** CONTRIBUTING.md says "there must be no code path that only batch or only live takes", but design 0019
  allows such batch-only fast paths. One of the two should be reworded.

### C10. Dead code, about 40 lines

**In plain words:** a handful of names are defined and never used. Removing them is safe.

Each name below was confirmed unused by `git grep -nw NAME` across the whole repository. None is in `__all__` or
the docs.

- **Never referenced:**
  - `futures.held_warning` (`futures.py:1190`): its callers were removed in `3b40b79`.
  - `events._on_this` (`events.py:320`) and `EventClock.on_name` (`events.py:307`).
  - `orders.ONE_EXIT` / `TWO_EXIT` (`orders.py:75`–`76`) and `Strategy.ROLL_INPUTS` (`orders.py:1033`).
  - `engine_py.PORTFOLIO_ARGS` (`engine_py.py:5735`) and `SPLIT_VERSION` (`engine_py.py:3115`).
  - `CAPACITY_PARAMS = 21` (`engine_py.py:3128`), which is also misleading: Rust's `CAPACITY_PARAMS` is 3 and
    means something else.
- **Written but never read:**
  - `Broker.o_cost` (`engine_py.py:3746`); its name is also listed in `tests/test_broker_splits.py:993`.
  - futures `source_row` (`futures.py:375`) and `_pending_legs` (`futures.py:1434`).
- **Ignored parameter:** `carried_only` in `_roll_view` (`futures.py:1643`) and `_roll_dict` (`futures.py:1867`).
  Callers pass it, but neither body reads it, on either engine, so it is no parity risk.
- **Rust:** no dead code. The only `allow(dead_code)` is the planted-bug enum in `cs.rs:70`, which is needed.
  Every one of the 82 C exports is declared in `weir.h` and called by `smoke.c` or Python. CI runs clippy with
  `-D warnings`.

**Risk:** none. **Public API:** none.

### C11. The two engines spell the same errors separately

**In plain words:** when a live event is rejected, the Rust binding rebuilds the Python engine's error messages by
hand instead of sharing them.

- **Where:**
  - `_event_error` (`engine_rust.py:369`–`412`) rebuilds `check_event`'s text (`engine_py.py:2343`–`2361`).
  - `RustPanelStream.push_event` and `push_listing` (`engine_rust.py:992`–`1025`) re-run `PyPanelStream`'s checks
    (`engine_py.py:7312`–`7340`).
  - In all, 13 message templates appear in about 35 places, some up to five times (the `reserve_actions` message,
    for example).
- **Fix:** one set of message builders that both engines call.
- **Risk: low.** The tests compare both engines' error text.
- **Public API:** none.

### C12. Cheap lock-ins for the engine

**In plain words:** the engine is clean on several counts today, and a few one-line settings would keep it that
way.

- `engine/src` has no `unsafe` at all. Add `#![forbid(unsafe_code)]` to `engine/src/lib.rs` so it stays that way.
- The `deny(clippy::unwrap_used, ..., panic, unreachable)` guard is in 15 files, but not in `lib.rs` (the tick
  path), `ir.rs` (the loader) or `batch.rs`. `batch.rs` has two `unreachable!()` (135 and 175), both guarded by
  checks at load.
- `engine/Cargo.toml`'s `include` excludes four `*_tests.rs` files but ships four others: `rolling_tests.rs`,
  `events_tests.rs`, `adjust_tests.rs` and `split_tests.rs`. They read data from the repository (`tests/golden`, a
  ticks file), contrary to the manifest's own comment.
- `engine-capi/src/lib.rs:1437` and `1519` hard-code `8` instead of `DEFAULT_ACTION_CAPACITY`
  (`engine/src/events.rs:64`).

**Risk:** none. **Public API:** none.

### C13. Three grammars for durations

**In plain words:** "1h30min" is a valid duration in some places and an error in others, depending on which
function reads it.

- **Where:**
  - `expr._duration_us` (`expr.py:1336`) uses a regex with the units us, ms, s, min, h and d.
  - `orders._duration_us` (`orders.py:768`) uses `pd.Timedelta`.
  - `futures._bar_us` (`futures.py:243`) uses `calendars.parse_spec`.
- **Cost:** "1h30min", "1W" and "2 days" are accepted by `@strategy(bar=)`, margin and account rules (the
  `pd.Timedelta` path), but rejected with W0301 by `timeframe()`, `Events(bar=)` and `session_close`.
- **Fix:** one parser, and decide which inputs it accepts.
- **Risk: low** for the engines, since the IR stores whole microseconds.
- **Public API: yes.** It changes which inputs users may pass, so it belongs before 1.0 (LUC-99).

### C14. Small items

**In plain words:** minor tidying, each safe on its own.

- **Stack walk:** the "first frame outside the weir package" walk exists six times: `engine_py.py:2775` and
  `engine_rust.py:136` are identical, plus `diagnostics.py:57`, `compiler.py:902`, `checks.py:350` and
  `relative.py:319`. Keep one, in `diagnostics.py`.
- **Timestamps:** there are two scalar converters, `clock.scalar_us` (via `pd.Timestamp`) and `live._us` (via
  `pd.Index`). Fold them together with S2.
- **Byte-identical twins:** `orders._has_column` and `portfolio._has`. Also, `engine_py.TIME_OPS` equals
  `expr._TIMED`.
- **Hand-typed values:**
  - The live "actions" push is written twice (`live.py:1147`, `orders.py:3975`), and both hard-code the four
    field names that `compiler.ACTION_FIELDS` already defines.
  - `orders.py:1476`–`1508` re-spells the flag-word order instead of reading `engine_py.FLAG_ORDER`.
  - In Rust, `DAY_US` is defined four times, `YEAR_US` twice, and 2^53 is typed out in many places. The timestamp
    "NaN or went back" check is written seven times (`lib.rs` 569, 742, 903, 1159, 1333; `chain_api.rs` 175, 511).
- **Function-local imports:** there are 258 imports of package modules inside functions. Only 31 break a real
  import cycle, so the other 228 make nothing lazier: `import weir` has already loaded those modules. `import
  weir` takes about 0.1 s, half of it numpy, so this is about readability, not start-up time.

## Decisions to make before 1.0 (LUC-99)

None of the speed fixes changes a public API. These items do, or could:

- **C13, durations:** which duration strings users may pass, in one rule for every argument.
- **C7, module paths:** whether `weir.orders`, `weir.engine_py` and the other module paths below `weir` are public.
  Splitting with re-export facades is safe either way, but the answer decides whether the facades must stay
  forever.
- **Three public Rust methods with no caller or test:** `Program::backtest_panel_long_events_outputs`
  (`event_api.rs:1408`), `Program::contract_index` (`chain_api.rs:114`) and `ChainRun::column_names`
  (`chain_api.rs:75`). They are published on crates.io. Either give each a doctest, so they are tested, or remove
  them before 1.0. After 1.0, removal is a breaking change.

## Benchmarks on this host

### Signals against pandas, Polars and Numba

`python bench/bench.py 1000000 10000000`, ms per backtest (1M / 10M ticks):

| signal | pandas | Polars | Numba | Weir | Weir vs the fastest other |
|---|---:|---:|---:|---:|---:|
| `mean_rev` | 58.2 / 750 | 41.7 / 451 | 38.3 / 408 | 27.7 / 266 | 1.38× / 1.53× faster |
| `vwap_dev` | 68.4 / 873 | 78.4 / 834 | 51.2 / 559 | 35.6 / 359 | 1.44× / 1.56× faster |
| `zscore_100` | 27.6 / 459 | 24.3 / 325 | 24.7 / 269 | 21.3 / 223 | 1.14× / 1.21× faster |
| `ema_cross` | 21.9 / 400 | 42.8 / 505 | 3.2 / 63.6 | 9.0 / 107 | 2.8× / 1.7× slower |
| `ut_bot` | 599 / — | 599 / — | 4.1 / 71.2 | 40.9 / 448 | 9.9× / 6.3× slower |
| `bands` | 49.0 / 1,052 | 142 / 1,964 | 47.9 / 518 | 40.7 / 463 | 1.18× / 1.12× faster |

Live, through Python: Weir's `update()` takes 1.50–2.76 µs, and Numba's jitted step called from Python
0.47–0.72 µs. Inside compiled loops, Weir takes 31–162 ns a tick and Numba 3–51 ns.

Weir's own times are lower than in `bench/results.md`, but Numba's and Polars' are lower still on this faster
host. So Weir's lead on the rolling signals is narrower here: 1.1–1.6× rather than 1.4–2.1×. Design 0001 §8.4's
"at least 1.4× faster" target holds for `mean_rev` and `vwap_dev`, but not for `zscore_100` or `bands`, on this
host. This is a difference between hosts, not a regression: Weir's own times improved. Still, it makes the 1.4×
target depend on the machine it is measured on.

### What one live update costs

`cargo bench --bench tick`, p50 per `Stream::update` inside Rust:

- z-score: 33.5 ns.
- ATR Trend: 106.3 ns.
- Time-window EMA: 111.2 ns.
- ATR Trend strategy: 210.0 ns.

Through Python, the same kinds of program cost:

- 1.0–2.3 µs for a plain signal (S5).
- 6.0 µs with a `Time` input (S2).
- 16.9 µs with a ticked price (S1).
- 12.6 µs a bar for a strategy (S4), and 77.8 µs for one on a tick grid (S1).

### Panels, sweeps and rolling operators

- **Panels** (`bench/panel_bench.py --quick`):

  | Panel | Weir (Rust), end to end | of which the engine | pandas | Live, per cross-section | Panel strategy |
  |---|---:|---:|---:|---:|---:|
  | 50 × 200 | 0.8 ms | 0.2 ms | 1.5 ms | 10 µs | 63.5 ms |
  | 200 × 400 | 3.1 ms | 1.7 ms | 4.4 ms | 17 µs | 255 ms |

  The panel strategy's time is S6.
- **Sweeps** (`bench/sweep_bench.py intraday --settings 200`): 10.4 ms per setting on 4 workers, and 28.7 ms on 1.
  On one worker the profile is 48% engine and 32% reduction, and most of the reduction is the statistics in
  `research.py`, which this audit leaves alone (the shadow run hashes it). Nothing else in the sweep is worth a
  finding. Recompiling the strategy for each setting is about 5%.
- **Rolling operators** (`bench/rolling_bench.py --repeat 3`): close to `bench/results.md`. The co-moments
  (`cov`, `corr`) are still 0.7–0.8× Polars on count windows, with 10–300× smaller errors (1e-13 against 5e-12, for example). Their
  `update` column, 6.0–6.5 µs, is S2.

### LUC-93: did design 0001 §8 close the recursive gap?

No, because it hasn't been built:

- `ut_bot` is 6.3–9.9× slower than Numba, as `bench/results.md` reported (6–10×), and `ema_cross` 1.7–2.8×.
- The native `scan` bodies (D2), the registry, the `rma_atr` and `supertrend` bench cases (§8.5) and the §8.5 gate
  measurement for seeded averages are all absent.
- The gate reading taken for this audit has `ta.rma`'s `scan` at 3.0–6.3× an `ema`, past 0019 D8's 2× threshold.
  So the seeded average qualifies for a registry entry.

See S7.

## Checked and clean

- **Rust:**
  - No `unsafe` in `engine/src`.
  - No `unwrap`, `expect` or `panic!` outside tests, and no allocation on the tick path beyond the documented
    exception when a lane is added.
  - No dead items.
  - Every C export is declared and used.
  - `broker.rs` and `portfolio.rs` already share their helpers.
- **Python:** verbatim copying is rare: 34 duplicated lines out of 35,912, at 5-line windows.
- **Start-up:** `import weir` takes about 0.1 s.

## Noticed outside the audit's scope

**Futures chains: a check that runs in a backtest but not live.** For a daily chain, a backtest checks each
contract's first bar against the calendar (`engine/src/chain_api.rs:194`–`197`; in Python, `futures.py:982`). The
live path checks only the spacing between bars, so a first bar between sessions is refused in a backtest and
accepted live (`chain_api.rs:531`–`533`; `futures.py:1492`). Both engines do the same, so this is not drift between
Rust and Python. But data accepted live may not replay as a backtest. It needs a decision, then a test.

## What wasn't measured

- **The gain from S7's native bodies** is design 0001 §8.2's measurement, since the prototype is not in the
  repository. `ta.rma`'s gain is estimated.
- **S6's gain** is estimated from the profile; it was not prototyped.
- **S5:** the `LiveSignal` fast path and a CPython extension are estimated. Only the binding layer was prototyped.
- **Sweep rows** `daily5000` and `daily20000` (4–17 minutes each) were not re-run, and the intraday panel sweep
  needs the case study's downloaded data. The panel benchmark ran with `--quick` (50 × 200 and 200 × 400).
- **Hardware counters:** `perf` was not used; py-spy `--native` gave the engine's frames.
- **Memory** was not profiled beyond what `sweep_bench.py` prints.
