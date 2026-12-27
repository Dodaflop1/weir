# Design: data checks and `weir.check_data` (LUC-89)

Status: **Approved** (owner, 11 Dec 2026), with D1–D12 as recommended and Q1–Q5 answered as recommended (§2.1). The function is renamed `weir.check_data` (D12). Proposed 8 December 2026 and revised the same day after review (§3.2's gate, W0934 under `capacity=`, the calendar arguments, the questions). Phase 1 is built (LUC-124, §10), and so is phase 2, the calendar checks (§12). It adds runtime warnings and one function. It needs no IR change, no Rust change, and it changes no output of any backtest, live run or saved program. The timings in §7 come from throwaway scripts run on the current `main` (Rust engine, a cloud VM). The scripts are described there and are not committed.

## 1. Problem

Some data mistakes can be found with a check and a warning, with no new modelling:

- **A survivor-only universe.** W0901 already flags a panel in which no instrument delists (0004 D4). It runs on every panel backtest. This design reuses it and adds nothing to it.
- **Fills on bars with zero or missing volume.** Without `capacity=` (0021), a strategy fills on a bar on which nothing traded, at a price that may be a vendor's carried-forward close. With `capacity=`, an open fill can still land on such a bar, because 0021 D1 sizes it by the decision bar's volume, and a forced close always fills (0021 D7).
- **Broken bars.** Two bars at the same timestamp, a high below the low, an open or close outside the bar's range, a price of zero or below. Today these run silently. The broker then fills a stop "inside" a bar that can't exist.
- **Unexpected gaps.** An instrument with bars missing between its listing and its delisting, measured against its calendar (0018 D3): an outage, a vendor hole, or a holiday the calendar doesn't know.

Each of these is cheap to detect. Today a user finds them only by reading the data or by noticing a strange trade. The guarantees are not touched: a warning never changes an output, so backtest == live and Rust == Python hold trivially, and nothing runs on the tick path.

### 1.1 What is already checked, and what this design leaves alone

| Already | Where | This design |
|---|---|---|
| Timestamps going backwards | `clock.check_order`, `panel.check_per_instrument`: `ValueError`, on a panel or a program with a `Time` input | unchanged; one instrument's index in a program without a `Time` input was not checked until W0937 (§11) |
| A duplicate (timestamp, instrument) pair in a panel, long or wide | `panel._grid_reference`, `panel.from_wide`: `ValueError` | unchanged; W0930 covers the one case left, a single instrument's bars (D5) |
| Rows closer together than `bar=` under a timeframe | `engine_py.check_spacing`: `ValueError` | unchanged |
| Bars straddling a timeframe's bucket | W0909 | unchanged |
| Survivor-only panels | W0901 (`panel.survivor_only`) | reused as is (D4) |
| No usable volume where an order was due, with `capacity=` | 0021's W0912 (fills refused) | W0934 counts only fills that happened, so the two never count the same fill (D6) |
| A corporate action announced after its effective time | 0020's W0911 | not repeated |
| Unannounced splits in raw data | out of scope in 0020 §10 | still out of scope (§9) |

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | When do the checks run? | **Three tiers.** **On load** (building the long table and grid, which every backtest and sweep does): nothing new. **On a strategy or portfolio backtest:** the bar checks W0930–W0933 on the `open`, `high`, `low` and `close` the broker fills on, and W0934 on its fills. A signal backtest runs none of them: a signal doesn't fill, and it may run on ticks, quotes or prices that aren't bars. **In `weir.check_data(data)`:** all of them, plus the calendar checks W0935 and W0936, which need `calendar=` and `bar=` that the data doesn't carry, plus W0901. | (a) **Everything on load:** the fused bar check costs 26–33% of loading a 1.5M-row panel (5.2–6.7 ms against 20 ms, §7), which fails "no measurable slowdown". (b) **Only in `weir.check_data`:** the users who most need the bar checks are the ones who don't call it. A strategy is where a broken bar changes a result, and there the cost is under 1%. |
| D2 | Warning or error? | **All warnings** (`weir.WeirWarning`), as W0901 and W0909 are. `weir.check_data(..., strict=True)` raises a `ValueError` listing every finding, for pipelines that want to stop. The existing errors in §1.1 stay errors. | **Errors for impossible bars** (high below low, duplicate bars): a dataset with three bad bars in ten years would stop every backtest until it is cleaned, and some data is legitimately odd (W0933, D7). An error is one keyword away with `strict=True`. |
| D3 | Codes | **W0930** duplicate bar timestamps; **W0931** high below low; **W0932** open or close outside [low, high]; **W0933** a price that isn't positive and finite; **W0934** fills on bars with zero or missing volume; **W0935** bars missing against the calendar; **W0936** rows off the calendar. W0937–W0939 were reserved with no use assigned (Q5); §11 uses them. Survivorship stays **W0901**. Each code gets an `EXPLANATIONS` entry, so `weir explain W0931` works. | One code, "bad data", with sub-kinds: the existing codes are one per finding, and a user silences one kind of finding (D8), not all of them. |
| D4 | Survivorship | **Reuse W0901 unchanged, with no new code.** `weir.check_data` runs `panel.survivor_only` with the same thresholds (50 instruments, 3 years, 1% tail), so `weir.check_data` and a backtest never disagree about it. Its report also states the fact behind it, "delisted: 0 of 12 instruments", which the user can read on a panel too small for W0901. | (a) **Lower thresholds in `weir.check_data`:** a 10-stock study panel with no delistings is usually just a short sample, so the warning would mostly be noise. (b) **A second code for "no listings either":** today's index members that listed during the sample still list late, so it adds little. |
| D5 | Duplicate timestamps (W0930) | **Single-instrument bars only.** Panels already refuse a duplicate pair (§1.1). One instrument's equal timestamps are legal for signals ("several ticks in one µs", 0003), so W0930 runs only where the data are bars: a strategy or portfolio backtest, and `weir.check_data` when the data has OHLC columns. Equal timestamps on bars mean two bars at one time, usually a file appended twice or a DST fold stamped in local time. | Refuse equal timestamps for strategies: a breaking change for code that runs today, for a finding a warning reports as well. |
| D6 | Fills on zero or missing volume (W0934) | **After every strategy or portfolio backtest, with or without `capacity=`, if the data has a column named `volume`** (by name, as 0021 D2 finds it). Every fill that happened (entry, exit, second exit, rebalance) on a fill bar whose volume is NaN, zero or negative is counted. The message gives the count, the share of all fills, how many were forced (delisting closes and liquidations), and the first one. **With `capacity=`**, 0021 refuses intrabar and close fills on such a bar (W0912), so they never reach W0934. What is left are open fills, which 0021 D1 sizes by the decision bar's volume (`open_volume`), and forced fills (0021 D7, W0913). The message then says so, and doesn't suggest `capacity=`. Reading the fill bar's volume here is not lookahead: it is a report after the run, not a fill rule. | (a) **Quiet under `capacity=`** (this doc's first draft): it assumed 0021 refuses every such fill, which is false for open fills and forced fills. (b) **The decision bar's volume:** the question is whether anything traded where the fill is booked. (c) **Warn on zero-volume bars at all:** pre-market bars with volume 0 are normal (the bull-flag data has them on every pre-market bar, 0021 D3), and they matter only if a fill lands there. |
| D7 | Which prices count as invalid (W0933) | **Zero, negative, and ±inf** in `open`, `high`, `low` or `close`. NaN is a missing bar, as the engines already treat it, and is not flagged. It is a warning, because some series are legitimately at or below zero: spreads, WTI on 20 April 2020, rates, and 0020's difference-adjusted futures. Inputs typed `BackAdjustedPrice` (0020 phase 5) are not checked. | Exempt every futures-like input: Weir doesn't know which inputs are futures, and a negative stock price is exactly the case to catch. |
| D8 | How to silence a check | **Python's warning filters,** which work today for every `W09xx`: `warnings.filterwarnings("ignore", message="W0933")`. `weir.check_data` takes `ignore={"W0933", ...}`. No new keyword on `backtest`. | A `checks=` argument on `backtest`: one more keyword on every entry point (backtest, sweep, portfolio) for what the standard filters already do. |
| D9 | Reporting | **Once per code per backtest, with the count and the first occurrence** (timestamp and, on a panel, instrument), as W0909 and W0912 do. **In a sweep, once per data layout, not per setting.** The bar checks depend only on the data, so `sweep` runs them once on its shared layout. W0934 depends on the fills, so it is gathered per code by 0017 §13's warning collector, as W0910 is. | One warning per bad row: a bad file prints thousands of lines and hides the other warnings. |
| D10 | Cost | **No new work on load. At most 1% of a strategy or portfolio backtest. Signal backtests are unchanged.** The bar checks are one fused vectorised pass (§3.2), 5–7 ms on 1.5M rows against a 900 ms strategy backtest. The per-row detail is computed only when the fused pass finds something. W0934 reads only the rows with a fill. `weir.check_data` targets under 0.2 s per million rows, calendar checks included (§7). | Checking a sample of rows: the defects are rare by nature, so a sample misses them. |
| D11 | Live and Rust | **No checks on the tick path.** Live keeps its current validation. `weir.check_data(live.log)` works, because the log is a long frame (0004 §11). The checks are Python-only, before or after the engine, so `weir-run` and Rust users don't get them. | Per-tick checks in `update`: they would touch the tick path and both engines for a warning that changes no output. A live data-quality monitor is a different feature (§9). |
| D12 | What `weir.check_data` takes and returns | **`weir.check_data(data, *, bar=None, calendar=None, tz=None, hours="regular", columns=None, ignore=(), strict=False) -> CheckReport`.** `data` is anything a backtest takes: a frame for one instrument, a long panel, or a dict of wide frames. Columns are found by name (`open`, `high`, `low`, `close`, `volume`), and `columns=` maps other names. `bar`, `calendar`, `tz` and `hours` mean what they mean in `timeframe()` (0018 D3, D4, W0212): `tz=` applies to `"24/7"` only (UTC by default), so daily bars stamped at local midnight sit on the grid. The calendar checks run only when `bar` is given, and **then `calendar=` is required, with no default**: `bar=` alone raises a `ValueError` asking for `"24/7"`, an exchange code or a `Calendar`. A `"24/7"` default would count every night and weekend of equity data as missing bars (Q4). **It returns a report and doesn't warn:** the call itself is the request. **The name is `check_data`, not `check`,** so it doesn't clash with the existing `weir check` command (`python -m weir check FILE`), which imports files and compiles their signals. This design adds no command. | (a) **Warn instead of returning:** a report can be inspected, tested (`assert weir.check_data(df).ok`) and printed. (b) **A method on signals** (`sig.check(data)`): the data's problems don't depend on the program, and a check before writing any program is the common case. |

### 2.1 Owner's decisions, 11 Dec 2026

The owner accepted every recommendation:

1. **Q1, impossible bars: accepted as recommended. They are warnings** (D2). A high below the low (W0931) and two bars at one timestamp (W0930) warn rather than raise, and `weir.check_data(..., strict=True)` raises for anyone who wants an error.
2. **Q2, where the bar checks run: accepted as recommended. They run on strategy and portfolio backtests only** (D1). Signal backtests and loading run no new check.
3. **Q3, W0934 under `capacity=`: accepted as recommended. It stays on, counting only fills that happened** (D6): under 0021, open fills sized by the decision bar's volume and forced closes. It never counts a fill W0912 refused.
4. **Q4, `bar=` without `calendar=`: accepted as recommended. It is an error asking for a calendar** (D12). `calendar=` has no default.
5. **Q5, W0937–W0939: accepted as recommended. They stay reserved, with no use assigned.** A later warning for unannounced splits (0020 §10) may claim one in its own design.

## 3. The checks

Messages follow the existing runtime warnings: the code, what was found, how often and where first, and what to do. `{n}`, `{first}` and the like are filled in. On a single instrument `{first}` is the timestamp. On a panel it is `'AAPL' at 2021-03-04 14:30:00+00:00`.

### 3.1 W0930: duplicate bar timestamps

> W0930: {n} bars share a timestamp with the bar before them, first at {first}: two bars at one time are usually a file appended twice or local timestamps across a DST change. Drop the duplicates, or stamp the bars in UTC.

`np.diff(us) == 0` on one instrument's timestamps.

### 3.2 W0931, W0932, W0933: broken bars

> W0931: high below low on {n} bars, first at {first} (high {h}, low {l}). No trade can print such a bar, so the broker's stops and limits on it are meaningless. Fix or drop these bars.

> W0932: the open or close lies outside [low, high] on {n} bars, first at {first} ({which} {x} outside [{l}, {h}]). Usually the high and low come from a different session or source than the open and close. Rebuild the bars from one source.

> W0933: {n} bars have a price that isn't positive and finite, first at {first} ({col} = {x}). If the series can really go to zero or below (a spread, a difference-adjusted future), silence this code; otherwise these are vendor placeholders.

The fast path is one pass that marks **candidate** bars: a superset of every bar W0931, W0932 or W0933 would report.

```python
cand = (np.fmax(o, c) > h) | (np.fmin(o, c) < l) | (h < l) | ~(l > 0) | ~(h < np.inf)
```

The exact per-code masks then run on the candidate rows only (`np.flatnonzero(cand)`), to count each code and find its first row. Usually there are none, and the check ends after the gate.

- `fmax` and `fmin` skip a NaN, so a missing open doesn't hide a close above the high.
- `h < l` catches a high below the low even when both the open and the close are missing.
- `~(l > 0)` is true for a zero, negative, −inf **or missing** low. `~(h < inf)` is true for a +inf **or missing** high. A bar with a missing low or high is therefore always a candidate, and the exact pass decides it. This is what catches a placeholder close of 0 on a bar whose other prices are missing.
- A bar that passes all five terms has `0 < l ≤ min(o, c) ≤ max(o, c) ≤ h < inf` over its present prices, so none of the three codes applies.

Checked exhaustively: on all 4,096 bars with each price drawn from {NaN, +inf, −inf, −1, 0, 1, 2, 3}, the gate misses no bar that the exact masks report. 74 bars are false candidates, all with a missing low or high, and the exact pass clears them. The exact masks treat a missing price as missing: it is never itself reported, but the bar's present prices are still checked against each other and against zero. Equality is legal: `close == high` and a flat bar `high == low` pass.

A data set with many bars missing their low or high makes many false candidates, and the exact pass's cost grows with them. The benchmark (§5) includes a panel where 10% of the bars have no low, so that cost is measured rather than assumed.

### 3.3 W0934: fills on bars with zero or missing volume

> W0934: {n} of {total} fills ({pct}) were on bars with zero or missing volume, first at {first} ({kind} at {price}); {forced} of them were forced (delisting closes or liquidations). Nothing traded on those bars, so the fill price is a vendor's placeholder, often the previous close. Pass `capacity=Capacity(...)` to refuse such fills (design 0021), or drop the bars.

Under `capacity=` the last sentence reads instead: "These are open fills sized by the decision bar's volume (design 0021 D1) and forced closes, which `capacity=` doesn't refuse; drop the bars if no trade could have happened there."

A fill row is one whose `entry_price`, `exit_price` or `exit2_price` is not NaN (a portfolio's `fills` frame). Its volume is the `volume` column of the same row.

### 3.4 W0935, W0936: the calendar

Both need `weir.check_data(data, bar=..., calendar=...)`. The expected bars are the starts `open + k·bar` with start < close in each session of the calendar (skipping breaks), or every multiple of `bar` on `"24/7"`. The grid is built once for the panel's span and shared by every instrument.

> W0935: {n} expected bars are missing across {k} instruments, first {inst} from {from} to {to} ({m} bars); {s} whole sessions are missing, which usually means a holiday the calendar doesn't know. Missing bars mean no trading, or a hole in the data. Check the vendor, or the calendar's holidays.

Gaps are counted per instrument **between its first and its last row only**. A listing or a delisting is not a gap. The report breaks the count into whole sessions and bars within sessions, and lists the ten longest gaps.

> W0936: {n} rows are off the calendar, first at {first}: {a} start outside every session, {b} are not on the {bar} grid. Pass `hours="extended"` if the data holds pre- and post-market bars, or check `bar=`.

This is 0018's W0909 for data without a timeframe: misaligned bars (15-minute bars stamped at :07) and bars at the wrong hours show up before any program is written.

### 3.5 W0901 in `weir.check_data`

Unchanged: `panel.survivor_only(g)` on the panel's grid, with its message.

## 4. API sketch

```python
import weir

rep = weir.check_data(bars)                                       # one instrument or a panel
rep = weir.check_data(panel, bar="15min", calendar="XNYS")        # with the calendar checks
rep = weir.check_data(df, columns={"close": "Adj Close"}, ignore={"W0933"})

rep.ok            # True when there are no findings
rep.codes         # ["W0931", "W0935"]
rep               # prints one line per finding plus the facts: rows, instruments, span, delisted 0 of 12, zero-volume bars 3.1%
rep.rows("W0931") # the flagged rows, as a frame indexed like the input
rep.gaps          # W0935's gaps: instrument, from, to, bars, whole sessions
weir.check_data(df, strict=True)   # ValueError listing every finding
```

```text
weir.check_data: 1,235,105 rows, 100 instruments, 2015-01-02 to 2024-12-31 calendar XNYS, bar 30min
  W0931  high below low on 3 bars, first 'XYZ' at 2019-06-03 14:00:00+00:00 (high 10.1, low 10.4)
  W0935  1,257 expected bars missing across 98 instruments; 0 whole sessions
  facts  delisted 61 of 100 instruments; zero-volume bars 0.0%
```

**Where it lives.** A new module, `python/weir/checks.py`: `check_data`, `CheckReport`, `Finding`, and the check functions that `compiler.py`, `orders.py`, `portfolio.py` and `sweep.py` call after the build. `weir/__init__.py` exports `check_data`. `diagnostics.py` gets the seven `EXPLANATIONS` entries. `panel.py` is unchanged except for what W0901 already exposes.

**Backtests.** A strategy or portfolio backtest calls `checks.bars(open, high, low, close, us, lanes)` after building its layout (D10) and `checks.fills(result, volume)` after the run (D6). Both warn as W0909 does, pointing at the user's call. Neither touches the arrays passed to the engine.

## 5. Testing

- **Planted bad data.** A generator of clean OHLC data (the 0004 panel generator: listings, delistings, gaps, NaN bars, late listings, and single instruments) plants each defect at random rows: a duplicated bar, swapped high and low, a close above the high, an open below the low, a zero, a negative and an infinite price, **bars with a missing low or high next to a bad present price** (open, high and low missing with a close of 0; a missing low with a negative open), bars with both the open and the close missing and the high below the low, a zero and a NaN volume under a fill, a dropped bar inside a session, a dropped whole session, a bar at :07, a Saturday bar. For each, the test asserts the exact count, the first occurrence and the code, in `weir.check_data` and in the backtest's warning. It also asserts that nothing else fires.
- **The gate, exhaustively.** Every bar with each price drawn from {NaN, +inf, −inf, −1, 0, 1, 2, 3} (4,096 bars): the gate followed by the exact pass reports exactly what the exact masks report alone.
- **No false positives.** On a few hundred clean random datasets, nothing fires: flat bars, `close == high`, NaN bars, all-NaN rows, listings and delistings (never a W0935 gap), early closes and breaks on a calendar, legal equal timestamps in a signal backtest.
- **Results unchanged.** Every strategy and portfolio test's outputs are bit for bit the same with the checks on and with all codes filtered out. The goldens are not regenerated.
- **The tiers.** Loading a panel and a signal backtest call no check, asserted with a patched `checks` module. A strategy backtest calls it once. A sweep over 50 settings warns once for a bar check and gathers W0934 per 0017 §13.
- **W0934's boundary with 0021.** With `capacity=` on the same data: an intrabar fill on a zero-volume bar is refused (W0912) and not counted by W0934; an open fill on a zero-volume bar after a decision bar with volume is counted by W0934, with the `capacity=` wording; a delisting close on a zero-volume bar is counted by both W0913 and W0934 as forced. No fill is counted by both W0912 and W0934.
- **Planted bugs**, each caught by a named test:
  - a gap counted across two instruments' rows (lane boundary not masked);
  - a gap counted before a listing or after a delisting;
  - a bar starting exactly at the session close counted as expected;
  - W0934 reading the decision bar's volume instead of the fill bar's;
  - NaN prices flagged as W0931–W0933;
  - a gate that drops the missing-low or missing-high candidates (the first draft's `l <= 0`), caught by the exhaustive test;
  - the bar checks repeated per setting in a sweep.
- **Cost.** `bench/data_checks.py` times §7's cases, plus a panel where 10% of the bars have no low, and records them in `bench/results.md`. It is a benchmark, not a CI assertion, because timings on shared runners are noisy.

## 6. Phases

1. **The bar and fill checks:** W0930–W0934 in strategy and portfolio backtests, the sweep's once-per-layout rule, `weir.check_data` without the calendar checks, `CheckReport`, the explanations, the tests and the benchmark.
2. **The calendar checks:** W0935 and W0936 in `weir.check_data`, and `rep.gaps`.

## 7. The prototype (not committed)

Throwaway scripts in the session's scratch directory, on `main` at c853f68, with the Rust engine. The panel is `bench/panel_memory.py`'s `make_panel(50_000, 200, 0.15)`: 1,495,748 rows of 15-minute OHLC, with listings and delistings staggered. Best of 5 runs (best of 2 for the strategy):

| Step | Time |
|---|---|
| Load: `panel.grid(panel.from_long(df, {}))` | 20 ms |
| A signal backtest (`rolling_mean(close, 20)`) | 46 ms |
| A strategy backtest (`@strategy(sleeves=200)`, a moving-average rule) | 901 ms |
| W0931–W0933 as separate masks (13 array operations) | 11.4 ms |
| W0931–W0933 fused (a first version of §3.2's expression) | 5.2 ms |
| W0931–W0933 fused, §3.2's expression as written (timed apart, on random arrays of the same length) | 6.7 ms |
| A gate with per-instrument min and max over all four prices (proposed in review) | 17.0 ms |
| A 24/7 gap check (per-lane `diff` against `bar`) | 10.8 ms |
| W0901 | < 0.1 ms |

The fused check costs under 1% of the strategy backtest (0.6–0.7%) and 11–14% of the signal backtest. This is why D1 runs it on strategies and portfolios only, and on nothing at load.

The calendar check was prototyped on `Calendar.session("America/New_York", "09:30", "16:00")` with one holiday, ten years of 30-minute bars, and 100 instruments with random listing and delisting dates. 0.1% of the bars inside each instrument's life were dropped (1,235,105 rows kept). Building the expected grid (33,904 bar starts) took 12 ms. Counting missing and off-grid bars per instrument (a `lexsort`, two `searchsorted`s and an `add.reduceat`) took 97 ms. It found exactly the 1,257 planted gaps and no off-grid rows. The sort dominates. A panel already in a `Grid` has its lanes in order (`by_lane`), so the build can reuse it.

## 8. Rules this keeps

- **Guarantees.** No output, IR, fingerprint or golden changes. Nothing runs on the tick path. Rust is untouched.
- **No lookahead.** Every check is a report about data or fills after the fact. None feeds a signal or a fill.
- **Codes.** W0930–W0936 used, W0937–W0939 reserved (used since 0.9.0, §11). 0020's W0911, 0021's W0912–W0913, 0022's W0914–W0916, 0023's W0917–W0919 and 0019's W0920 are not touched.

## 9. Out of scope

- **Unannounced splits** (a 1-for-10 jump with no action), left to a later runtime warning by 0020 §10. Whether that warning would take a code from W0937–W0939 is Q5.
- **Outliers** (a 50% bar that reverts next bar): a statistical judgement with a threshold, not a check that is either right or wrong.
- **Repairing data.** `weir.check_data` reports and `rows()` points. Dropping or fixing bars stays the user's step, as resampling is (0003 §7).
- **A live data-quality monitor** (per-tick checks, stale feeds). It touches the tick path and needs its own design (D11).
- **Checks on non-OHLC inputs** (fundamentals, events, categories).

## 10. Phase 1 as built (LUC-124)

Phase 1 is built as §6 lists it: W0930–W0934 in strategy and portfolio backtests, the sweep's once-per-layout rule, `weir.check_data` without the calendar checks, `CheckReport`, the explanations, `tests/test_data_checks.py` and `bench/data_checks.py`. No IR, Rust, output or fingerprint changes. What the design left open, and how it was settled:

1. **Where the checks live.** `python/weir/checks.py` holds the gate, the exact masks, W0934, `check_data` and `CheckReport`. A strategy or portfolio runs the bar checks when it lays out its data (`_prepare_single`, `_prepare_panel`), and stores what it found on the layout. A signal's layout runs nothing (`Signal._fills_bars` is False). W0934 runs after the engine: `Strategy.backtest` from its bars, `Portfolio.backtest` from its `PortfolioResult`, and the sweep's reduction from the outputs it already keeps.
2. **The sweep.** The checks run once per layout, and the findings are cached on it. Like W0901, each setting that shares the layout warns again from the cache, as it would alone. 0017 §13's collector then shows each code once, as `[setting 0, and 49 more of the sweep's settings]`, for the bar codes and W0934 alike. Under `fork` the parent lays out the first layout before the workers start, and that warned directly too: the code then appeared twice, once on its own and once from the collector, and W0901 already did this before this design. The parent's call is now quiet, so each code comes once. On threads (`workers="threads:n"`) a sweep can't catch warnings, because that changes process-wide state. The data checks therefore send their findings to a per-thread list (`checks.collecting`), and the collector gathers them, so threads also show each code once. Other codes on threads are still left to Python's filters, as before. The random-entry control's runs (`with_entries()` probes, in `weir.research` and in `SweepResult.random_entry_control`) run no data check at all, because the strategy's own backtest has already warned about the same data. `SweepResult.random_entry_control`'s rerun of each sampled setting is quiet too, because the sweep has already shown its checks. A sweep over `with_entries()` strategies runs, with no checks. A panel sweep of a two-exit strategy now also stores `exit2_reason`, so W0934 names a second exit and counts a forced one exactly as the backtest does. `_Holdings` (walk-forward's rerun) prepares its layout inside its existing quiet block.
3. **Which prices are checked.** The raw `open`, `high`, `low` and `close` columns of the data, not the engine's tick counts, so messages quote prices as given. A strategy reads all four. A portfolio reads `open` and `close`, plus `high` and `low` only when they are inputs of its own. W0931 and W0932 need both a high and a low. Without them only W0933 applies, and the gate is then exact: `fmin(prices) <= 0 | fmax(prices) == inf`. The exhaustive test covers every subset of the four prices.
4. **W0932 skips a bar whose high is below its low.** W0931 reports that bar, and "outside [low, high]" means nothing on an inverted range.
5. **W0930 reads one instrument's clock.** That is the `Time` input the strategy or portfolio already resolves as its clock (`_time_name`, the input its financing accrues on). Failing that, without a `DatetimeIndex` (a Polars, Arrow or dict input, or a pandas frame with a `RangeIndex`), it is the program's only `Time` column. Failing that, it is the `DatetimeIndex`. Another `Time` input, such as a session date or a listing time, repeats legitimately and is never read. With several `Time` inputs and none resolved, W0930 reads the index, or nothing. The message names the column when the clock is one (``in `t` ``). On an index, one pass over its integers (`asi8[1:] > asi8[:-1]`) skips the check when the timestamps strictly increase, which is the common case. A repeat is any row whose timestamp an earlier row already has, sorted or not. In `check_data` W0930 reads the `DatetimeIndex`, or the column named by `columns={"time": ...}`. A panel refuses that key: its timestamps are its index. Rows with no timestamp (NaT) are counted in the facts (`missing_times`, printed as "N rows have no timestamp") and are not compared. On a long panel `check_data` reports duplicate (timestamp, instrument) pairs, which a backtest refuses, then checks the rest without them, and `facts["rows"]` still counts every input row. A `RangeIndex` names rows `row i`.
6. **W0934's details.** A strategy's fills are its entries, exits and second exits (a non-NaN `entry_price`, `exit_price`, `exit2_price`). A forced fill is a `liquidation`, or a `close` on a delisting row. A portfolio's fills are its `fills` rows: rebalances and liquidations, then delisting closes. Liquidations and delisting closes are forced. The kind in the message is `entry`, the exit reason (`stop`, `rest`, `close`, ...) or the portfolio's reason. At a row with several fills on a dry bar, the entry is named first, then the exit, then the second exit. Portfolios take no `capacity=`, so their last sentence is "Drop the bars, or fill them from a source with trades" instead of suggesting `capacity=`. Under `capacity=` the last sentence depends on `open_from`. With `"decision"` it names the open fills sized by the decision bar and the forced closes. With `"fill_bar"`, a dry bar also refuses fills at the open, so it names only the forced closes. W0934 skips the second exit's columns for a broker that can't exit twice in a bar. Finding the dry rows takes one reduction (`volume.min() > 0`) when there are none. **The `volume` column is read only if it is numeric.** A program may not use it, so text there (`"n/a"`) skips W0934 and the volume fact rather than raising.
7. **`check_data`'s signature in phase 1** is `check_data(data, *, columns=None, ignore=(), strict=False)`. `bar=`, `calendar=`, `tz=` and `hours=` come with phase 2's checks, so no keyword does nothing. `ignore=` accepts W0901 and W0930–W0936 and refuses any other code, which catches a typo. `columns=` refuses a name the data doesn't have, for the same reason. W0934 needs fills, so `check_data` doesn't run it. Its facts give the share of bars with zero or missing volume instead.
8. **`CheckReport`** has `ok`, `codes`, `findings` (one `Finding` per code: `code`, `count`, `summary`, `advice`, `rows`, `message`), `facts`, `report[code]` and `rows(code)`. `rows` gives a pandas frame of the input's rows for a pandas frame or long panel. For a wide panel it gives a long frame indexed by (timestamp, instrument). For a dict of arrays or a Polars or Arrow frame it gives the checked columns, indexed by row number. W0901's finding carries the backtest's message, cut into its summary and its advice. The `delisted k of N` fact counts instruments by the same rule as W0901: the last row comes before the final 1% of the timestamps.
9. **Message wording.** The design's W0930 text joins its two halves with a colon. As built, they are two sentences, because the report prints each finding's first half on its own line, and the first reads "bars repeat an earlier bar's timestamp", which also covers an unsorted index.
10. **Warnings point at the user's call** (the first frame outside the `weir` package), so `warnings.filterwarnings(..., module=...)` and the reported line are the user's.
11. **The gate.** With all four prices it compares block by block, into reused buffers: `0 < low`, `high < inf` and four plain comparisons, `low <= open`, `low <= close`, `open <= high` and `close <= high`. A bar failing any of them is a candidate, and a block whose bars all pass yields nothing. That is fewer operations than §3.2's expression and allocates nothing per block. A missing open or close now also makes a bar a candidate, which the exact pass clears. The exhaustive test checks that the gate misses nothing and that every false candidate is missing a price. It runs on the 4,096 bars tiled five times, so the blocks' edges fall among them. With fewer prices (a portfolio reading only the open and close, or `check_data` on part of the columns), the gate is `candidates`: the fmin/fmax form, exact for W0933. **W0932's message** prints the range when both bounds are present (`open 8 outside [9, 11]`). When one is missing it says `below the low 9` or `above the high 11`.

### Cost

`python bench/data_checks.py` (the table is in `bench/results.md`) runs on `make_panel(50_000, 200, 0.15)`, 1,495,748 rows, and on one instrument with 2,000,000 one-minute bars, each run on a fresh index. It uses the Rust engine on a cloud VM, which is slower and noisier than §7's: the same timing varies by up to 30% between runs. The checks run on the backtest's own thread, in blocks of 16,384 rows, so their temporaries stay in the CPU cache. Their warnings come after the engine has run, together with W0934's.

The benchmark measures the time spent in the checks inside a backtest's own run, with each check function wrapped in a timer. Timing a backtest with the checks and again without them can't measure it, because runs of the same backtest differ by 2–10% from noise alone.

- **Panel.** The bar checks take 5.6–7.1 ms, and W0934 0.7–1.5 ms when no fill lands on a dry bar: about 0.65% of a 1.0–1.1 s strategy backtest on clean data. When W0934 fires (1% of the bars dry), it also counts every fill for its share figure, and the checks take 1.2–1.45% of the strategy backtest and 0.9% of the portfolio backtest. With 10% of the bars missing their low (149,232 false candidates), the bar checks take 15 ms.
- **One instrument, 2,000,000 bars.** On clean data the checks take 11–12 ms of a 0.41–0.47 s backtest, 2.4–2.9%. When W0934 fires, they take 18–21 ms, 4.3–4.5%. Cold, in place, that is the gate 6.6 ms, the index test 1.3 ms and the dry scan 0.9 ms, plus reading the columns. The passes over 80 MB of columns are bound by memory speed. A one-instrument backtest costs about 0.2 µs a bar, a third of a panel's cost per row, so the same checks weigh about three times as much. Before the review's fixes they took 25–29 ms on this frame.
- **Running them beside the engine was tried and dropped.** The engine's call releases the GIL, so a thread could hide the checks behind it, at about 0.7% on clean data. The owner chose the simpler code (11 Dec 2026).
- **Budget (D10 as decided, 11 Dec 2026).** At most 1% holds for panel backtests on clean data. The owner accepted about 3% for one-instrument backtests on clean data, about 4.5% when W0934 fires, and the extra cost of W0934's share figure on panels when it fires (up to about 1.45%).
- Loading and signal backtests run no check. `weir.check_data` takes 54–70 ms on the panel (the load, the grid and W0901 included), about 0.05 s per million rows.

## 11. How the table is laid out (added for 0.9.0)

Three mistakes ran without a word, because each gives data that is valid for some program. The checks are in `checks.given`, `checks.given_panel` and `checks.alone`. They run for every backtest, a signal's too, and for a live `warmup`, on the thread that lays out the data, and never change an output. `update` checks nothing (D11).

- **Rows back in time.** One instrument's `DatetimeIndex` in a program without a `Time` column. If the times never increase, over more than two different times, the backtest raises a `ValueError` (one repeated timestamp doesn't hide it). Otherwise **W0937** counts the rows that step back and names the first. A partial step back isn't an error, because bars stamped in local time go back an hour when the clocks do. `weir.check_data` reports both as W0937. Equal timestamps stay W0930's. The advice is a stable sort, or, when the table holds several instruments (W0939), the index by time and instrument, because sorting would leave them running as one.
- **One instrument's data for several.** **W0938** when the program has a `cs_*` operator or `sleeves=` above 1 and the data isn't a panel. **W0939** when the data has a column named `instrument` with more than one value that no input reads. Both are valid on purpose (one stock of a panel program, futures contracts joined end to end), so neither is an error.
- **Units.** **W0983** when whole-number times that the program reads are of a size that `weir run` refuses (0034): dates such as 20240101, seconds or milliseconds; and dates with a time, such as 202401010930. Numbers given as text count. An event or actions table's `known_at` is checked too, and `live.event`'s, because events in 1970 are visible from the first row. Microseconds counted from 0 pass through the same sizes, so the check is silent when the first time is from 0 to one day in the suspected unit, when it is whole seconds and no larger than the step to the next time (each bar's end, counted from 0), or when the last would be before 1990 in it. The price: seconds whose first row is a 0 placeholder, or that all lie before 1990, are missed. A `known_at` gets only the 1990 rule, because a wrong unit there is lookahead. A count that starts elsewhere can still look the same, so it is a warning. Nanoseconds were already refused, and the error now names them.
- **The levels of a panel's index.** **W0984** when a panel may be indexed by (instrument, time) instead of (time, instrument): one level holds whole numbers and the other dates, and the levels' names don't say which is which, or say what the values don't bear out. When names and values leave no doubt, the backtest raises a `ValueError` instead (`index_order.py`).
- **Other times in the index.** An index of Arrow timestamps, Python `date` or `datetime` objects, or periods is read as a `DatetimeIndex`, so the first check covers it. An index of dates written as text, all in one ISO form such as `2024-01-31`, is read for its order only, and a strategy or portfolio also warns **W0983** where that is far off, because `stats()` then counts each bar as one business day. It is when the bars have less than half or more than 1.25 times as many different times as business days: intraday, weekly and monthly bars, and daily ones with weekends, but not ordinary daily bars. **W0983** also reads a panel's index when the program places the splits of an actions table by it, and the table has a split of an instrument in the data.

A check never stops a run: if a value can't be compared, hashed or named, there is no finding. A live object shows W0938, W0939 and W0983 once, not at every `warmup`; an event or actions table in another unit warns at every `warmup` that is given it.

Weir can't see the order of rows without times in the pandas index or a `Time` input (Polars, Arrow, a dict, a plain date column), so nothing is checked there. W0937–W0939 were reserved (Q5) and are now used.

## 12. Phase 2 as built

Phase 2 is built as §6 lists it: W0935 and W0936 in `weir.check_data`, and `rep.gaps`. The code is in `python/weir/checks.py` and the tests in `tests/test_calendar_checks.py`. No IR, Rust, output or fingerprint changes, and a backtest runs nothing new. What the design left open, and how it was settled:

1. **The grid.** `BarGrid` builds it from 0018's own sessions (`calendars.Table`, the `"1D"` table; on `"24/7"`, the days between its local midnights), so half days, holidays, breaks, overnight sessions and daylight saving come from the one implementation. A bar starts at `open + k·bar`, and again from the end of a break, as in 0018 §3.2 and in a paper run (0034 §14). Only the sessions around the data are built, and nothing is cached.
2. **Which bar lengths.** Up to one day. On a calendar with sessions the length need not divide a day (130-minute bars cut a New York session in three). On `"24/7"` it must, because the bars would have no fixed place otherwise.
3. **`"24/7"` in a time zone.** Bars start where the local clock reads a multiple of `bar`. When an hour is skipped, the bar that was due just then starts at the jump (0018 §3.2): at 02:00 in New York, a two-hour bar. A jump that comes between two bars, such as 00:01 in St John's until 2011, starts none, though 0018's buckets begin one there. When an hour repeats, both of its passes have bars: 0018's local buckets keep only the first, but the data really holds 25 hours that day, and flagging four good 15-minute bars every autumn would be a false finding.
4. **Daily bars** on a calendar with sessions may be stamped with the session's open or with its date (midnight, UTC or the calendar's zone). §3.4 names only the open. Read literally, every daily file stamped with dates would be off the calendar and wholly missing. The owner's decision H of 0034 (23 December 2026) already reads daily bars this way in a paper run, and this follows it. `gaps` stamps its bars as the data does.
5. **What a row is.** A row whose prices are all NaN is a row, so its bar isn't missing (§5's "NaN bars" stay silent). In a wide panel an empty cell is no row, as everywhere else. A row off the grid still marks its instrument's first or last moment.
6. **Counting.** `{s}` whole sessions are counted per instrument, as the bars are: one unknown holiday on 100 instruments is 100. A session is whole when all its bars are missing. On `"24/7"` the unit is a day, and the message says so. W0935's message also gives the bars missing within sessions, the other half of §3.4's breakdown.
7. **`rep.gaps`** has every gap, not only ten: a row for each run of consecutive missing bars of one instrument, which may span nights and holidays, the longest first. Its columns are `instrument` (panels only), `from`, `to` (the starts of the first and last missing bar), `bars` and `whole_sessions`, in the data's time zone. Printing the report lists the ten longest. Without `bar=` it is None, so "not checked" can't be read as "no gaps". A missing bar has no row, so `rows("W0935")` is empty. `facts` gains `calendar` and `bar`.
8. **Arguments that would do nothing are refused:** `calendar=`, `tz=` or `hours=` without `bar=`, as §10 point 7 has it. So is a row outside the range the calendar covers (0018 D10), and data with no timestamps.
9. **W0936's advice depends on the data and the calendar.** It says that times without a zone are read as UTC when they have none, and that a bar is stamped with its start (a daily bar with its date or its open). For bars shorter than a day it suggests `hours="extended"` only where the calendar has extended sessions. Exchange calendars have none, so there it says to describe them with a `Calendar(..., extended=)`.
10. **The diagnostics pages.** These two codes never warn, so their examples end in `strict=True`, and the docs build accepts its `ValueError` when it names exactly the page's code.
11. **A second row for one session is a W0936** (daily bars: one stamped with the date, another with the open). Two rows at the same time stay W0930's alone.
12. **"Usually a holiday"** is said only of a session in which no instrument has a row. A session that only some instruments miss is their own hole.
13. **The grid's size is limited,** because its memory follows the span over `bar`, not the rows: two rows ten years apart at one bar a second took 5 GB. More than 50 million expected bars, and more than about twice the data's own timestamps (whole days are counted, so the ends of the first and last day are allowed for), is a `ValueError` before anything is built.
14. **Odd clock changes on `"24/7"`** follow the local clock too: a change that goes back into the day before (St John's until 2011), and a date that a zone skipped whole (Samoa, 30 December 2011), which has no bar. `timeframe()` has no bucket for that date either, since 0.9.0.
15. **The times are §11's.** Arrow timestamps, Python dates and periods in the index are read once, where the data comes in, and dates written as text in one ISO form are read as a backtest reads them for its order. `check_data` reads such text for W0930 and W0937 too, with or without `bar=`. A mistake that §11 names gets no second finding here: rows out of order are only W0937's; a panel that may be indexed by (instrument, time) gets W0984 and no calendar check (`gaps` is then None), unless the caller ignores W0984; and whole-number times in seconds, milliseconds or written as dates are a `ValueError` that names the unit, because every bar would be off a calendar in 1970.

Points 9 and 11 to 14 come from the independent review of the pull request (25 December 2026).

**Confirmed on 25 December 2026,** under the owner's general approval of that day: daily bars stamped with their date are accepted (point 4), both passes of a repeated hour are expected on `"24/7"` (point 3), and whole missing sessions are counted per instrument (point 6).

**Cost.** Measured once on a 4-core cloud VM, best of 5. On §7's panel (1,495,748 rows, `bar="15min"`, `"24/7"`), `check_data` takes 0.17 s with the calendar checks and 0.07 s without: 0.12 s per million rows in all, under D10's 0.2 s. On 1.2 million rows of 30-minute New York bars over ten years it takes 0.15 s. One instrument with 2,000,000 one-minute bars takes 0.36 s, 0.18 s per million.
