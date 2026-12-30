# Design: rolling order statistics, correlation and regression, and an indicator library (LUC-80)

Status: **Approved** by the owner (8 December 2026), with every decision as recommended. The answers to §8 are recorded there. **Phase 1 built** (LUC-94): the four kernel families on the Python engine. **Phase 2 built** (LUC-103): the Rust kernels and IR 14, keeping phase 1's snapshot tags and layouts (§11 amendment 3), so phase-1 snapshots restore in both engines, except those of a signal that also uses a calendar field, which both refuse cleanly (`WrongProgramError`: its program text, and so its fingerprint, now lists the derived calendar inputs). `engine="auto"` runs these ops in Rust, except in a strategy with `capacity=` (Python only until design 0021's phase 2). **Phase 3 built** (LUC-109): `weir.ta` with TradingView's convention, checked against Pine's reference manual (transcribed) and TA-Lib, its definitions and default arguments pinned by goldens. Not yet checked against TradingView's own values: the script and the tests that read its export are in place and skip without it; until then §3.5's open questions follow the manual, with three stated departures, and D10's freeze starts at the first release that ships the library (see [§12](#12-as-built-phase-3-luc-109)). **Amendments (LUC-94), approved by the owner on 9 December 2026:** the r² clamp, the constant-window rule, the snapshot-tag rule for phase 2, a planted bug and a diagnostic code; see [§11](#11-amendment-phase-1s-findings-luc-94-approved). A throwaway prototype (§9, not committed) checked the conventions against TA-Lib and transcriptions of Pine's reference manual, and timed the two main kernels against pandas and Polars.

## 1. Problem

Weir has no rolling median, quantile, rank, covariance, correlation or regression, and no RSI, ATR, MACD, Bollinger bands, Keltner channels or stochastics. Today:

- **`x.median()`, `x.rank()` and `x.quantile(q)` are W0102** (full-sample lookahead), and the hint for `median` says "use `rolling_mean(x, n)`", because there is no causal median to point to.
- **Every case study rebuilds its indicators by hand.** `case-studies/tradingview-strategies/strategies.py` defines `rma(x, n)` as `ema(x, 2 * n - 1)` and `true_range` with `lag` and `maximum`, and builds RSI inline in `ewo_signal`. `ut_bot.py` imports them. Its docstrings already say the first few dozen bars differ from TradingView's.
- **The hand-built copies are slightly wrong, and not only in the warm-up.** The prototype (§9) ran the case study's own code against a transcription of Pine's reference manual on 3,000 synthetic bars:

  | Indicator | Hand-built vs Pine's definition | Why |
  |---|---|---|
  | RSI(14) | 271 rows differ by more than 1e-9 relative, the last at row 284; 13 rows NaN in one and not the other; up to 31% apart | `rma` seeded with the first value instead of a 14-bar SMA, and it starts one bar early |
  | RSI(14) on a flat start | hand-built **0**, Pine **100**, TA-Lib **50** | `where(gain + loss > 0, …, 0.0)` against Pine's `down == 0 ? 100`; three references, three answers |
  | ATR(14) | 258 rows differ, up to 17% | the seed again, and `true_range` is NaN on the first bar where Pine's `ta.tr(true)` is `high - low` |
  | Bollinger upper (20, 2) with `rolling_std` | **every row** differs, up to 0.25% | `rolling_std` is the sample std (ddof = 1, pandas). Pine's `ta.stdev` and TA-Lib's `BBANDS` use the population std |

- **The references don't agree with each other either.** On the same series, Pine's documented EMA and TA-Lib's differ over the first 159 rows (TA-Lib seeds with an SMA and starts at bar `n - 1`). Their MACD lines differ over the first 854 rows, and their ATRs over the first 252 (TA-Lib's starts one bar later, without the first bar's true range). So there is no single "RSI". An indicator is a formula *plus a convention*, and the library has to name the convention it follows.

**Goal:** the missing rolling operators, built like the existing `rolling_*` (one `step` kernel, fixed state, both engines, both schedules), and a library of standard indicators written in Weir, each following a named convention and checked against a published reference. Every guarantee holds and is tested: **backtest == live bit for bit**, **Rust == Python**, **no lookahead**, **no allocation or panic on the tick path** (0006 D6), and **old saved programs keep their exact outputs** (0006 D2). A new one also holds: **a change to the library can't silently change the output of a program that uses it** (D10).

### 1.1 Conventions this builds on

- **Count windows** (`rolling_sum/mean/var/std/min/max`, `rolling_count`): NaN until `n` ticks have been seen, and NaN while a NaN is inside the window. This is pandas' `rolling(n)` with its default `min_periods = n`.
- **Time windows** (0003 D5): `(t - w, t]`, closed on the right, NaN values skipped (`min_periods=1`). NaN only when the window holds no value, or fewer than two for `rolling_var/std`. Their state grows with the window. That is the documented exception to "no allocation", covered by `Stream::reserve_time_windows`.
- **Accuracy:** sums are Neumaier-compensated; `RollVar` is Welford with a pivot plus an exact two-pass recompute every `n` ticks. The README's benchmark checks against exact two-pass recomputation, not pandas, because pandas drifts.
- **Ties:** `cs_rank` averages ties, as pandas' `rank(method="average")` does, and `pct=True` is `rank / count`.
- **Clocks** (0018 §3.5): every stateful op takes `on=`. On a timeframe it steps once per completed bar.
- **Versions** (0006 D2): a new op is a new IR version. A change to the output bits of an existing op is a new op name, or a version bump that refuses old files. Goldens are generated once and never regenerated.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | Which operators are engine primitives | **Four new kernel families, one IR version (D13):** (1) **order statistics over a sorted window**: `rolling_median`, `rolling_quantile`, `rolling_rank`; (2) **bivariate co-moments**: `rolling_cov`, `rolling_corr`, `rolling_regression` (slope, intercept, fitted, residual, r²); (3) **`rolling_meandev`**, the mean absolute deviation around the window's mean, which CCI needs; (4) **`rolling_weighted(x, weights)`**, a fixed-weight moving sum (WMA, ALMA, SWMA, triangular). **Everything else is a library function written in Weir (D8):** seeded averages, RSI, ATR, MACD, bands, stochastics, beta, percent rank. | (a) **Compose order statistics from existing ops:** a median is not a composition of sums, extrema and lags without O(n²) nodes. (b) **Rank and quantile as library functions over a primitive median:** they need the whole sorted window, which only the kernel has. (c) **Regression as a library function over `rolling_mean` of `x*y`, `x*x`:** the raw-moment formula `E[xy] − E[x]E[y]` cancels catastrophically on prices (1e6 ± 1e-3 is exactly what the README's accuracy test is about). (d) **Indicators as kernels** (an `Rsi` kernel and so on): dozens of kernels, each in two engines and the IR, for formulas that are a few lines of existing ops. A wrong convention would then need an IR change to fix. (e) **No `rolling_meandev` and no `rolling_weighted`:** CCI, WMA, HMA and ALMA would then be left out. Neither has an O(1) update or a composition (§3.3, §3.4). |
| D2 | Order-statistic algorithm | **A ring of the window's values plus a sorted array of its non-NaN values.** On each tick: binary-search the leaving value and remove it, binary-search the new one and insert it (`memmove`). Then read the quantile by index, or the rank by two binary searches. **Cost per tick:** O(log n) comparisons plus an O(n) `memmove` of 8-byte values, at most `n` of them (cache-friendly up to a few thousand). **Memory:** exactly 2n `f64`, allocated at load. `Vec::insert` within capacity doesn't allocate. The order is IEEE total order without NaN (−0.0 before +0.0), so both engines hold the same array and selected values are the same bits. Measured in the prototype at 59–68 ns per tick for n = 20–200 and 195 ns at n = 2,000. pandas (a skiplist) takes 221–290 ns and Polars 306–452 ns, on the same data. | (a) **Indexable skiplist** (pandas): O(log n), but random levels and a node per value. It needs an arena to avoid allocating on the tick path, and a seeded generator so both engines build the same structure. pandas' skiplist was slower than the prototype's sorted array at every n measured (§9). (b) **Two heaps with lazy deletion:** gives the median only, not ranks or other quantiles, and its garbage grows without bound. (c) **An order-statistic tree in a fixed arena:** O(log n) for everything, but about 300 lines per engine that must agree bit for bit. Worth it only for windows far above 2,000; it can replace the sorted array later without changing an output bit, because outputs depend only on the window's contents. |
| D3 | Quantile interpolation | **pandas' five modes plus the nearest rank**: `interpolation="linear"` (the default, numpy and Hyndman–Fan type 7), `"lower"`, `"higher"`, `"nearest"`, `"midpoint"`, and **`"nearest_rank"`** (Hyndman–Fan type 1: the value at sorted index `ceil(q·k) − 1`, index 0 for `q = 0`). **The rank is computed with a snap, identically in both engines:** `p = q·k` (one IEEE product), `r = floor(p + 0.5)`; if `|p − r| ≤ 8·2⁻⁵²·max(p, 1)` the rank is `r`, else `ceil(p)`; the index is `max(rank, 1) − 1`. Without the snap, `q = 0.07` and `k = 100` give `p = 7.000000000000001` and index 7 instead of 6. Exact arithmetic on the stored `f64` doesn't help, because 0.07 is stored as slightly more than 7/100; the snap reads `q` as the decimal the user wrote. The tolerance covers the rounding of `q` and of the product for any `k` below 2⁵³. Both engines use these operations and no others, so they agree bit for bit, and the hand cases include `q = 0.07, k = 100` (index 6), `q = 0.19, k = 10` (index 1) and `q` exactly on a rank (`0.5, k = 10`: index 4). The sixth is Pine's `ta.percentile_nearest_rank`, which none of pandas' five reproduce: at k = 10 and q = 0.19 it picks index 1, pandas' `nearest` index 2 (checked in pandas). The five pandas modes use the same arithmetic expressions as pandas' `roll_quantile`, read from its source in phase 1, so results equal pandas' bit for bit **except the sign of a zero**: pandas doesn't define which zero a window of −0.0 and +0.0 returns (on `[0, −0, −0, 0, −0, 1]`, `rolling(3).median()` gives +0 then −0 where D2's total order gives −0 then +0), so the oracle compares zeros as equal. Rust == Python stays bit for bit, zeros included. `rolling_median(x, n)` is `rolling(n).median()` on the same terms. **Ticked prices:** `lower`, `higher`, `nearest` and `nearest_rank` select a window value, so they keep the tick (as `rolling_max` does). `linear`, `midpoint` and the median always become a plain `Price` (as `rolling_mean` does), even over an odd count window where the median happens to select a value: if the unit depended on whether `n` is odd, a sweep over `n` (0017) could compile for some settings and not others. A median on the grid is `rolling_quantile(x, n, 0.5, interpolation="lower")`. Pine's `ta.percentile_linear_interpolation` maps to whichever mode reproduces it in phase 3's fixture (§3.6). If none does, its mode is added in phase 3, before the IR version is released. | (a) **Only `linear`:** Pine's nearest-rank percentile, and a quantile that stays on the tick grid, couldn't be written. (b) **All nine Hyndman–Fan types:** nobody has asked for them, and each one is another expression to keep identical in both engines. (c) **The median keeps the tick for odd `n`:** exact, but the unit then depends on a parameter that sweeps vary. (d) **`nearest_rank` without the snap**, or with exact rational arithmetic: picks one rank too high whenever the decimal `q` times `k` is a whole number but the stored `q` is a little above it. |
| D4 | Rank convention | **pandas' `rolling(n).rank()`: the rank of the current value among the window's values, the current one included.** 1 is the smallest. `method="average"` (the default, as `cs_rank`), `"min"` or `"max"`; `ascending=True`; `pct=False`, where `pct=True` is `rank / count`, as `cs_rank`. **Cost:** D2's update plus two binary searches (values less than, and less than or equal to, the current one). Pine's `ta.percentrank` counts the *previous* `n` values that are ≤ the current one, so it is a library composition: `100 * (rolling_rank(x, n + 1, method="max") - 1) / n` (§3.6). | (a) **Pine's convention as the primitive:** it excludes the current value, unlike pandas, Polars and `cs_rank`. The pandas form expresses Pine's exactly, but not the other way round. (b) **`method="first"`/`"dense"`:** "first" depends on arrival order within ties, which the sorted array doesn't keep; "dense" needs a count of distinct values. Both are left out until asked for. |
| D5 | Co-moment algorithm | **Bivariate Welford add/remove on values shifted by a pivot per input, with an exact two-pass recompute every `n` ticks that re-centres both pivots.** This is `RollVar` with a second input and a cross term. **Cost per tick:** O(1) amortised: a constant number of flops, plus an O(n) recompute once every `n` ticks. **Memory:** 2n `f64` (a ring of pairs) and seven scalars. Every output is computed from `(k, mean_x, mean_y, Cxx, Cyy, Cxy)`. The prototype ran at 14 ns per tick at every n. pandas took 40–48 ns and Polars 21–24. Its error against exact rational arithmetic was 1e-13 or less, where pandas' was **1.5e-6** at n = 20 and 5e-10 at n = 2,000 (§9). | (a) **Running raw sums `Σx, Σy, Σxy, Σx², Σy²`** (pandas' approach): that is where pandas' 1.5e-6 error comes from. (b) **Recompute two-pass on every tick:** exact but O(n) per tick, for no gain over the periodic recompute, which is already exact to an ulp. |
| D6 | Regression | **`rolling_regression(y, n, x=None)` returns a `Regression` handle** with `.slope`, `.intercept`, `.fitted`, `.residual` and `.r2`, ordinary least squares in the window. **With `x`:** y on x, the intercept at `x = 0`, `fitted` at the current `x`, `residual = y - fitted`. **Without `x`:** x is the bar offset, 0 now and −1 for the bar before, so `.intercept == .fitted` is Pine's `ta.linreg(y, n, 0)` and `.slope` is per bar. **With a time window:** x is `t - t_now`, and the slope is `y`'s unit per `Duration`, so the unit algebra (0003 D2) checks it. The kernel is D5's, with x as the row counter: covariance doesn't change when every x shifts by one, so the window can slide without touching the stored x values. `r2 = Cxy² / (Cxx·Cyy)`. **Units:** slope y/x, intercept, fitted and residual y, r² `Ratio`. `rolling_cov(x, y, n)` is in `x·y` (ddof = 1, pandas); `rolling_corr` is a `Ratio`, clamped to [−1, 1]. | (a) **Separate functions** (`rolling_slope`, `rolling_intercept`, …): five names for one fit. The handle follows `timeframe`'s accessors (0018), and it can be unpacked like Pine's tuple returns. (b) **x counting up from the oldest bar** (0 … n−1): then the intercept is the fitted value `n - 1` bars ago, which is rarely what anyone wants. Pine's `ta.linreg` is the fitted value now. (c) **A multi-output node:** the IR has none. Each accessor is one node, as `ohlc` is four `tf` nodes (0018 §5.2). Sharing state between nodes with the same inputs is a later optimisation and changes no output. |
| D7 | NaN, warm-up and time windows | **Exactly the existing `rolling_*` rules.** **Count windows:** NaN until `n` ticks have been seen, and while a NaN is inside the window. A tick where *either* input of a two-input op is NaN counts as a NaN, which is pandas' rule for complete pairs with `min_periods = n`. **Time windows:** `(t - w, t]`, NaN values (and incomplete pairs) skipped. Order statistics are NaN when the window is empty. Covariance, correlation and regression are NaN with fewer than two pairs. **Degenerate windows:** correlation and r² are NaN when either variance is 0, as pandas returns. The slope is NaN when `Cxx = 0`. A rank is NaN when the current value is NaN. **Infinities:** order statistics hold them as values (`linear` between −inf and +inf is NaN, as in pandas, and tested). Co-moments with an infinity in the window are NaN, as `TimeVar` does. `rolling_meandev` and `rolling_weighted` count ticks only; a duration is W0301, as for `rolling_count`. All new ops take `on=`. **Amendment (§11, LUC-94, approved):** a window is also constant when the run of equal values among its latest pairs reaches k. | (a) **Skip NaN in count windows** (`min_periods=1`): the opposite of every existing count window, and of pandas' default. (b) **Zero instead of NaN for a constant window's correlation:** reads as "uncorrelated" when it is undefined. Strategies that want zero write `fillna(…, 0.0)`. |
| D8 | Library functions and their building blocks | **A module, `weir.ta`, of plain Python functions that build Weir expressions** from public operators, as the case study does today. They expand at compile time into ordinary nodes, so the IR, both engines and every test of the guarantees see nothing new. Seeded averages are `scan`s (§3.5). Multi-output indicators return a `NamedTuple` in Pine's order (`mid, upper, lower = ta.bb(close, 20, 2)`), so a port reads line for line. `ta.*` passes `on=` through to every stateful op it builds, so `ta.rsi(day.last(close), 14)` is a daily RSI (0018). | (a) **Indicators as `@signal`s:** they would need annotated inputs and outputs and couldn't take `on=`, `convention=` or a window as plain arguments. (b) **A kernel per seeded average** (an `ema` with `seed="sma"`): the `scan` is O(1) and already exact. It becomes a kernel only if the benchmark (§6.5) shows the `scan` costs more than 2× an `ema`. |
| D9 | Which convention each indicator follows, and how to pick another | **TradingView's `ta.*` by default**, because the case studies port Pine scripts and users check against TradingView's charts. Each function's docstring names its convention and its reference (the Pine function, the formula, the warm-up, what it does with NaN). **Other conventions are a keyword:** `convention="talib"` where TA-Lib differs (SMA-seeded EMA, MACD, ATR's start, RSI on a flat start), and `"pandas"` for averages (`ewm(span, adjust=False)`, seeded with the first value). Wilder's original definitions are TradingView's for RSI, ATR and ADX, so `"wilder"` is an alias where it applies and W0301 elsewhere. **Smoothing choices** are their own keywords where TradingView's indicator dialog has them: `ta.bb(…, ma="sma")`, `ta.kc(…, ma="ema", band="tr")`, `ta.stoch(…, smooth_k=1, d=3)`. The building blocks (`ta.rma`, `ta.sma`, `ta.tr`, `ta.stdev(biased=True)`) are public, so any other variant can be written from them. | (a) **TA-Lib by default:** TA-Lib is the usual reference in Python, but this project's users port Pine scripts and compare against TradingView. Both stay available. (b) **One function per convention** (`rsi_tv`, `rsi_talib`): the convention is then in the name but can't be switched by a parameter in a sweep (0017). (c) **No conventions, only building blocks:** this is today's situation, and the case study shows where it leads. |
| D10 | Where the library lives, and how it is versioned | **`weir.ta`, imported as `from weir import ta`.** Two layers protect programs. **Saved programs:** a `ta` function compiles into ordinary nodes, so a saved `.weir-ir` holds the expanded formula, not a call. A later Weir can't change its output (0006 D2). **Source programs:** each definition is **frozen**. Its compiled IR text, for every convention and a canonical set of arguments, is a golden file (`tests/golden/ta/`), generated once and never regenerated, together with its outputs on a fixed series. Any edit that changes a definition fails CI. A definition found to be wrong is never edited. The corrected one gets a new convention name (`"tradingview-2"`). **The default never moves:** `ta.rsi(close, 14)` means the first `"tradingview"` definition forever. If that definition is found wrong, every call that uses it, by default or by name, gets a compile-time **warning, W0920**, that names the difference and the corrected convention, and its output stays the same until the user writes `convention="tradingview-2"`. A changelog line records the fix. `ta.__version__` is printed by `explain()` for programs that use the library. | (a) **Versioned modules** (`weir.ta.v1`, `weir.ta.v2`): an explicit pin, but every program carries the version in its imports, and one fix means two copies of every function. The frozen-definition rule gives the same guarantee with one line per fix. (b) **A separate package** (`weir-ta`): versions it independently, but users would need to keep two versions in step, and the golden files that freeze it live in this repository's CI anyway. (c) **Edit in place with a changelog entry:** exactly the silent change the issue asks to prevent. (d) **Move the default to the corrected definition in a minor release:** silently changes every program that relies on the default, the same breach as (c). (e) **Require `convention=` on every call:** safe, but noisy for the common case, and the warning in the recommendation gives the same safety only where a definition has actually changed. |
| D11 | References and licences | **Three references per indicator, by availability.** (1) **TradingView's own values:** a Pine script that embeds a fixed synthetic OHLCV series (ours, so its data has no licence question) as an array, rebuilds it as a series bar by bar, and plots every `ta.*` output. They are exported with "Export chart data" and committed as a CSV with the script. (2) **TA-Lib** (BSD-3; the Python wrapper is BSD-2), an optional test dependency (`pip install weir-signals[ta-test]`; wheels are on PyPI). It checks `convention="talib"`, and CI installs it. (3) **Pine's reference-manual pseudo-code, transcribed** in the test suite, as `ut_bot.py`'s `pine_reference` already does. It runs everywhere, and it checks the NaN and warm-up behaviour that a gap-free exported series can't show. The tolerance against (1) and (2) is 1e-9 relative, or the export's precision if that is coarser (§6.3). | (a) **TradingView values on real market data:** they would carry the data vendor's licence into the repository. (b) **TA-Lib only:** it disagrees with TradingView's definitions on RSI (flat starts), ATR and MACD, and has no Keltner channel (§1), and TradingView is what users check against. (c) **pandas-ta or other Python ports as references:** they are ports themselves, with their own convention choices; a port tested against a port proves little. |
| D12 | Tests of the guarantees | **The new primitives join every existing harness**, as the time windows and `tf` did: the random program generator (count and time windows, both inputs of two-input ops, ties, NaN, ±inf, constant windows, ticked prices), Rust == Python bit for bit, batch == live (both schedules, `Stream`, `PanelStream`, `warmup` then `update`), snapshots split at random ticks and restored in the other engine, future noise and prefix equality, the counting allocator, and the fuzz targets. **Independent oracles:** pandas for order statistics (bit for bit), exact rational arithmetic for co-moments and regression (pandas is not the reference, as in the README's benchmark), numpy for `rolling_weighted` and `rolling_meandev`. **Planted bugs** for each kernel (§6.4). The library adds its references (D11), its frozen goldens (D10), and a "no lookahead" check per indicator. | Test the library through the case study only: the case study runs one convention of five indicators on two markets. |
| D13 | IR | **One new IR version: IR 14**, provisionally, in the wave 1 build order (0019 is 14, 0021 is 15, 0022 is 16, 0023 is 17, 0020 is 18). If the order changes, the next free version at build time wins, as 0018 did. Ops `rord` / `trord` (order statistics: `kind` = median, quantile, rank; `q`; interpolation; rank method, ascending, pct), `rco` / `trco` (co-moments: `kind` = cov, corr, slope, intercept, fitted, residual, r2; whether x is given), `rmdev`, and `rwsum` (the weights in the node's params). Fingerprints are unchanged for programs without them. The library adds nothing to the IR. | One op per function (`rmedian`, `rquantile`, `rrank`, …): the same kernels under more names. 0018's `tf` set the precedent of one op with a `kind`. |
| D14 | Speed | **A benchmark script, `bench/rolling_bench.py`, run before and after phase 2.** It times every new operator, count and time windows, at n = 20, 200 and 2,000 and 1M and 10M rows, against pandas and Polars, plus live per-tick cost. Every result is first checked against the oracles of D12, as `bench.py` does. **Target:** Weir's backtest no slower than the faster of pandas and Polars for every op at n ≤ 2,000, and at least as accurate as both. The results go into `bench/results.md` and the README's benchmark section, losses included. | Benchmark against TA-Lib's indicators too: they compute different numbers in the warm-up (§1), and they are C loops without live state, so the comparison says little. It can be added as a footnote. |

## 3. Semantics

### 3.1 Order statistics

```python
rolling_median(x, n, t=None, on=None)
rolling_quantile(x, n, q, interpolation="linear", t=None, on=None)
rolling_rank(x, n, method="average", ascending=True, pct=False, t=None, on=None)
```

- **`n`** is a count (≥ 1) or a duration, as for every `rolling_*`. **`q`** is a constant in [0, 1]. Outside it is W0301. A series `q` is W0301 too: the kernel's selection index would change per tick, which is legal but untested, and nobody has asked for it.
- **Per tick** (count window): if the ring is full, remove the leaving value from the sorted array (a NaN only decrements the NaN count). Write the new value to the ring, and insert it unless it is NaN. If fewer than `n` ticks have been seen or `nans > 0`, output NaN; else output the order statistic. A time window does the same with a deque of `(t, x)` and evicts every point with `t0 <= t - w`.
- **Removal finds the leaving value by total order** (the first element equal to it bit for bit, −0.0 and +0.0 distinct), so the array is identical in both engines after any sequence of ticks. The Python engine sorts by the key `(x, copysign(1, x))`, which is the same order without NaN.
- **Units:** a quantile or median keeps the input's unit. The tick follows D3. A rank is a `Ratio`. A `Bool` input is W0302, as for the other rolling ops.
- **Snapshots** write the ring (or deque), the head, the count and the NaN count. The sorted array is not written: `load` rebuilds it from the ring. `load` is not the tick path, and an inconsistent array can then never be loaded.

### 3.2 Co-moments and regression

```python
rolling_cov(x, y, n, t=None, on=None)          # ddof = 1, unit x·y
rolling_corr(x, y, n, t=None, on=None)         # Ratio in [-1, 1]
reg = rolling_regression(y, n, x=None, t=None, on=None)
reg.slope, reg.intercept, reg.fitted, reg.residual, reg.r2
slope, intercept, fitted, residual, r2 = reg   # unpacks in this order
```

- **State:** a ring of `(x, y)` pairs, `k` (the complete pairs in the window), pivots `px` and `py`, means of the shifted values, and `Cxx`, `Cyy`, `Cxy`. Add and remove are Welford's updates. Every `n` ticks (when the head wraps, as `RollVar`), they are recomputed exactly in two passes with Neumaier sums, and the pivots move to the oldest complete pair.
- **x without `x=`:** the row counter, an integer in an `f64`, exact below 2^53. It is shifted by the pivot like any x, so its size never matters. Time windows use `t` (µs) in the same way.
- **Outputs**, with `k ≥ 2` (count windows also need the window full and NaN-free):
  - `cov = Cxy / (k - 1)`
  - `corr = clamp(Cxy / sqrt(Cxx·Cyy), -1, 1)`, NaN if `Cxx` or `Cyy` ≤ 0
  - `slope = Cxy / Cxx`, NaN if `Cxx` ≤ 0
  - `ȳ = mean_y + py`, the window's mean of y, and `dx = (x_now - px) - mean_x`, the current x's distance from the window's mean x (the subtraction `x_now - px` comes first: it is exact for the row counter and for timestamps)
  - `fitted = ȳ + slope · dx`, the line's value at the current x; `residual = y_now - fitted`
  - **without `x=`** (count windows: x is the row counter; time windows: x is `t` in µs): `intercept = fitted`. The intercept is the line's value at the current bar (x = 0 is now, as D6 defines), not at the counter's origin, so it is never computed from the absolute counter
  - **with `x=`:** `intercept = ȳ - slope · (mean_x + px)`, the line's value at x = 0
  - `r2 = Cxy² / (Cxx·Cyy)`, NaN if either is ≤ 0. **Amendment (§11, LUC-94, approved):** clamped to at most 1, and Cxx (Cyy) is exactly 0 in a window constant in x (y)
- **The expressions are written once,** in this order, in both engines, so Rust == Python bit for bit. They are tested against exact rationals (to 1e-12 relative) and against pandas (to pandas' own drift).
- **Snapshots** write the ring, counters, pivots and moments, as `RollVar` does. `load` checks `k` against the ring's complete pairs.

### 3.3 `rolling_meandev`

`rolling_meandev(x, n)` is `Σ|xᵢ - m| / n` with `m` the window's mean, which is Pine's `ta.dev`, used by CCI. The mean moves every tick, so every term changes. There is no O(1) update, and no composition of existing ops gives it. **Per tick:** two passes over the ring, oldest first: a Neumaier sum for `m`, then a Neumaier sum of `|xᵢ - m|`. **Cost:** O(n). **Memory:** n `f64`. Count windows only. The same fixed order in both engines makes it bit-identical. An O(log n) version (a sorted array with prefix sums) is possible, but CCI windows are 20 bars.

### 3.4 `rolling_weighted`

`rolling_weighted(x, weights)` is `Σ wᵢ · x[t - n + 1 + i]`, with `weights` a constant sequence, oldest first, `n = len(weights)`. It is the general moving filter behind `ta.wma` (weights 1 … n, normalised), `ta.swma` (1, 2, 2, 1 over 6), `ta.alma` (Gaussian) and triangular averages. **Per tick:** one pass over the ring, **newest first**, plain multiply-add in that fixed order. That is the order of Pine's reference loops (`x[i] * weight` for i = 0 … n−1, newest first), so Pine's values match to an ulp or so, and both engines match bit for bit. TA-Lib's `WMA` uses an incremental formula, so it matches to the 1e-9 tolerance. **Cost:** O(n). **Memory:** 2n `f64` (the ring and the weights, which are stored in the IR node's params). Count windows only. NaN until `n` ticks have been seen and while a NaN is inside the window. A `Price` input with weights that sum to 1 stays a `Price`. Weights that don't sum to 1 give the same unit, documented as "a weighted sum". The unit algebra can't see the sum of the weights, and normalising silently would change the meaning.

*Considered:* an O(1) WMA from the regression kernel (`wma = mean + slope · (n - 1) / 6`, exact in real arithmetic). It covers only linear weights, and in floating point it differs from the references' direct sum by more than an ulp.

### 3.5 Seeded averages, written in Weir

The three averages behind most indicators, as the library writes them:

| `ta.*` | TradingView (per the reference manual) | `convention="talib"` | `convention="pandas"` |
|---|---|---|---|
| `ta.sma(x, n)` | `rolling_mean(x, n)` | the same | the same |
| `ta.ema(x, n)` | α = 2/(n+1), seeded with the first value: Weir's `ema(x, n)` | seeded with the SMA of the first `n` values, NaN before | `ema(x, n)` |
| `ta.rma(x, n)` | α = 1/n, seeded with the SMA of the first `n` values | the same | `ema(x, 2n − 1)` (the case study's `rma`) |

An SMA-seeded average is a `scan`:

```python
def _seeded(x, n, alpha, on=None):
    seed = ffill(rolling_mean(x, n))              # NaN until the first full window, then never NaN
    def step(seeded, s):
        return True, where(seeded, alpha * x + (1 - alpha) * s, seed)
    _, s = scan((False, 0.0), step, unit=(Bool, Price), on=on)   # a plain Price: the step's output is off any tick grid
    return s
```

- **Warm-up:** `seed` is NaN until `n` values have been seen, so the `scan` outputs NaN and keeps its state (the `scan` rule). On the first full window it takes the SMA, and the recursion starts on the next tick. This is the manual's `na(sum[1]) ? ta.sma(src, length) : …`.
- **NaN after the warm-up:** a NaN `x` makes the `scan` output NaN for that tick and keep its state, as Weir's `ema` does. `ffill` keeps `seed` from blocking it for `n` ticks. The manual's pseudo-code would instead turn the state to `na` and re-seed after `n` clean bars. TradingView's bars have no NaN, so its references can't show the difference. The transcription test (D11 (3)) pins Weir's behaviour, and the docstring states it.
- **Whether the built-ins follow the manual on the first bars** (in particular whether `ta.ema` seeds with the first value or with an SMA, which the manual and some community ports disagree on) is exactly what phase 3's exported values settle. If the built-in differs from the manual, the library follows the built-in, and the docstring says so.

### 3.6 The indicators of the first release

Every function takes plain arguments (series, window lengths, multipliers), `convention=` where §1 shows the references differ, and `on=`. Each returns series with units.

| Function | TradingView definition (default) | Differs under `"talib"` | Built from |
|---|---|---|---|
| `ta.tr(high, low, close)` | `ta.tr(true)`: `high - low` on the first bar | NaN on the first bar | `lag`, `maximum`, `where` |
| `ta.atr(h, l, c, n)` | `ta.rma(ta.tr(true), n)` | TR of the first bar left out; seed one bar later | `ta.rma` |
| `ta.rsi(x, n)` | `ta.rma` of gains and losses; `down == 0 → 100`, `up == 0 → 0` | flat start gives 50 (§1) | `ta.rma`, `where` |
| `ta.macd(x, fast, slow, signal)` → `(macd, signal, hist)` | `ta.ema`s | SMA-seeded EMAs aligned at `slow − 1` | `ta.ema` |
| `ta.bb(x, n, mult, ma="sma")` → `(mid, upper, lower)` | `ta.stdev` **biased** (population) | the same (TA-Lib is population too) | `ta.stdev` |
| `ta.stdev(x, n, biased=True)` | Pine's default | | `rolling_std · sqrt((n−1)/n)`, or the unbiased one |
| `ta.kc(h, l, c, n, mult, ma="ema", band="tr")` → `(mid, upper, lower)` | TradingView's built-in Keltner: EMA basis, EMA of the true range | not in TA-Lib | `ta.ema`, `ta.tr` |
| `ta.stoch(c, h, l, n)`, `ta.stoch_kd(c, h, l, n, smooth_k, d)` → `(k, d)` | `100 · (c − lowest) / (highest − lowest)`, smoothed by SMA | TA-Lib's `STOCH` slow %K/%D defaults differ; arguments map explicitly | `rolling_min/max`, `ta.sma` |
| `ta.cci(x, n)` | `(x − sma) / (0.015 · ta.dev)` | the same | `rolling_meandev` |
| `ta.wma`, `ta.swma`, `ta.alma`, `ta.hma`, `ta.vwma` | Pine's definitions | where TA-Lib has them | `rolling_weighted`, `rolling_sum` |
| `ta.dmi(h, l, c, di_len, adx_len)` → `(plus, minus, adx)` | Wilder's, through `ta.rma` | seeding | `ta.rma` |
| `ta.mfi`, `ta.obv`, `ta.willr`, `ta.roc`, `ta.mom`, `ta.change` | Pine's | where TA-Lib differs | sums, `cumsum`, `rolling_min/max`, `lag` |
| `ta.supertrend(h, l, c, mult, n)` → `(line, direction)` | Pine's `ta.supertrend` | not in TA-Lib | `ta.atr`, `scan` |
| `ta.donchian(h, l, n)` → `(mid, upper, lower)` | | | `rolling_min/max` |
| `ta.linreg(y, n, offset=0)` | `intercept + slope · (n − 1 − offset)` in Pine's x; here `reg.fitted - offset · reg.slope` | `LINEARREG` | `rolling_regression` |
| `ta.correlation(x, y, n)`, `ta.beta(y, x, n)` | `ta.correlation`; beta = `reg.slope` | | `rolling_corr`, `rolling_regression` |
| `ta.percentrank(x, n)` | previous `n` values ≤ the current one, in % | | `rolling_rank(x, n + 1, method="max")` |
| `ta.median(x, n)`, `ta.percentile_linear_interpolation`, `ta.percentile_nearest_rank` | Pine's | | `rolling_median`; `rolling_quantile` with the mode phase 3 confirms (D3); `interpolation="nearest_rank"` |

Each docstring has the same four lines: **Convention** (the reference and its version), **Warm-up** (the first non-NaN bar), **NaN** (what a NaN input does after the warm-up), **Reference test** (the fixture it is checked against).

### 3.7 Lookahead

Every new op reads the window that ends at the current tick, so it is causal by construction. The library only composes causal ops. Three indicator habits read the future, and the library refuses them or doesn't offer them:

- **Displaced plots.** Ichimoku's leading spans and any `plot(..., offset=k)` shift values for display. The library returns each value on the bar where it is known. A user who `lead`s it gets W0101, as today.
- **Pivots and ZigZag.** `ta.pivothigh(left, right)` is known only `right` bars later. If the library offers it in a later release, it returns the pivot on its confirmation bar, as Pine does, never on the pivot bar.
- **Full-sample normalisation** (`x.rank()`, `x.quantile()`, a z-score over the whole history) stays W0102. Its hints now name `rolling_rank`, `rolling_quantile` and `rolling_median`.

### 3.8 Mistakes and what happens

| Pattern | Result |
|---|---|
| `x.median()`, `x.rank()`, `x.quantile(0.9)` | W0102, as today; the hint names the rolling version |
| `x.rolling(20).median()`, `.quantile(0.9)`, `.rank()`, `.corr(y)`, `.cov(y)` | the new ops, pandas-style |
| `rolling_quantile(x, 20, 1.5)`, a series `q`, an unknown `interpolation=` | W0301 |
| `rolling_rank(cond, 20)` on a `Bool` | W0302, as for the other rolling ops |
| `rolling_meandev(x, "1h")`, `rolling_weighted(x, w, ...)` with a duration | W0301, "counts ticks", as `rolling_count` |
| `rolling_corr(price, volume, 20)` | fine: a `Ratio` |
| `rolling_cov(price, volume, 20) + price` | W0201: `Price·Volume` plus `Price` |
| `rolling_regression(close, "1h").slope` | `Price / Duration`; compare with `close / hours(1)`, not with a bare number (W0205; **amendment, §11, LUC-94, approved**) |
| `ta.rsi(close, 14, convention="talbi")` | W0301, listing the conventions |
| a call to a convention later found wrong (D10), by default or by name | **W0920** at compile time, naming the corrected convention; the output doesn't change |
| `rolling_std(x, 20)` where Pine's `ta.stdev` was meant | not an error: the docstring of `rolling_std` and of `ta.bb` both say which is which, and `ta.stdev` exists |

## 4. API sketch

```python
from weir import signal, strategy, Orders, Price, Ratio, Bool, Time, rolling_median, rolling_quantile, \
    rolling_rank, rolling_corr, rolling_regression, timeframe, where
from weir import ta

@signal
def mean_reversion(close: Price, volume: Ratio) -> {"z": Ratio, "entry": Bool}:
    mid = rolling_median(close, 50)                            # robust centre
    iqr = rolling_quantile(close, 50, 0.75) - rolling_quantile(close, 50, 0.25)
    z = (close - mid) / iqr
    hot = rolling_rank(volume, 100, pct=True) > 0.9            # top decile of the last 100 bars
    return {"z": z, "entry": (z < -1.5) & hot}

@signal
def tv_port(high: Price, low: Price, close: Price) -> {"rsi": Ratio, "atr": Price, "upper": Price}:
    rsi = ta.rsi(close, 14)                                    # TradingView's ta.rsi, as on the chart
    atr = ta.atr(high, low, close, 14)
    mid, upper, lower = ta.bb(close, 20, 2.0)                  # population std, as ta.bb
    return {"rsi": rsi, "atr": atr, "upper": upper}

@signal
def pair(t: Time, a: Price, b: Price) -> {"beta": Ratio, "corr": Ratio, "spread": Price}:
    reg = rolling_regression(a, 500, x=b)                      # a on b over 500 bars
    return {"beta": reg.slope, "corr": rolling_corr(a, b, 500), "spread": reg.residual}

@signal
def daily_rsi(t: Time, close: Price) -> Ratio:
    day = timeframe("1D", bar="15min")
    return ta.rsi(day.last(close), 14)                         # steps once per completed day (0018)

ta.rsi(close, 14, convention="talib")                           # TA-Lib's warm-up and flat-start rule
ta.rsi.__doc__                                                  # Convention / Warm-up / NaN / Reference test
```

- **Nothing changes in `backtest`, `live`, panels or Rust.** The new ops are ordinary stateful nodes. Panels keep their state per lane (0004 D2).
- **Exports:** the eight new functions in `weir` and `__all__`. `ta` is a submodule and isn't re-exported name by name, so `weir`'s namespace doesn't gain 40 names that shadow users' own `rsi`.
- **The case study** replaces its `rma`, `true_range` and inline RSI with `ta.rma`, `ta.tr` and `ta.rsi` (phase 4). Its results change in the warm-up and on flat stretches. The report says by how much.

## 5. Engine plan

### 5.1 Python (`expr.py`, `compiler.py`, `engine_py.py`, new `ta/`)

- `expr.py`: the eight functions, `@_takes_on`, argument checks (W0301, W0302), units (§3.1, §3.2), the `Regression` handle (a small class whose accessors build `rco` nodes, like `Timeframe`'s), the pandas-style methods on `Rolling`, and the new W0102 hints.
- `engine_py.py`: the kernels, line by line as Rust (the reference engine). `RollOrder` uses a `list` with `bisect` on the total-order key. `RollCo` mirrors `RollVar`. `RollMeanDev`, `RollWeighted`. Their column schedule is the same `step` in a loop. The sorted window gets no vectorised shortcut, so batch == live holds trivially.
- `python/weir/ta/__init__.py` (and one file per family: averages, oscillators, bands, trend, volume, statistics), with `__version__` and a `CONVENTIONS` table that the docs and W0301 read.
- `compiler.py`: nothing beyond the new op names, their params and their IR spelling.

### 5.2 IR

- **`rord <x> [<t>]`** params `kind` (0 median, 1 quantile, 2 rank), `n` or `w`, `q`, `interp` (0–5, `nearest_rank` being 5), `method` (0–2), `ascending`, `pct`. **`rco <y> <x|-> [<t>]`** params `kind` (0 cov, 1 corr, 2 slope, 3 intercept, 4 fitted, 5 residual, 6 r2), `n` or `w`, `has_x`. **`rmdev <x>`** `n`. **`rwsum <x>`** `n w0 … w(n−1)`, each weight in the IR's exact float spelling. Time-window forms are `trord` and `trco`, as `trmean` is to `rmean`.
- The parser checks ranges (`0 ≤ q ≤ 1`, known kinds, `n ≥ 1`, cov/corr/regression need `n ≥ 2`, weights finite) and names the line.
- **The version:** the next free one at merge, `vN_future` moving up one. Fingerprints of programs without the new ops are unchanged, checked by the compatibility fixture.

### 5.3 Rust (`kernels.rs`, `stream.rs`, `batch.rs`, `ir.rs`, `snapshot.rs`)

- **`RollOrder`:** `ring: Vec<f64>` (n) and `sorted: Vec<f64>` (capacity n, reserved in `new`), with `partition_point` using `f64::total_cmp`. `TimeOrder`: a `VecDeque<(f64, f64)>` and a sorted `Vec<f64>`, both reserved by `reserve_time_windows`, like `TimeSum`. No `unwrap`, `panic` or indexing that can fail under the module's lints: the selection index is computed from `k ≥ 1`.
- **`RollCo`** and **`TimeCo`:** `RollVar`'s structure with a second input. A `run` fast path for the steady state, as `RollVar::run` has, doing exactly what `step` does in the same order.
- **`RollMeanDev`**, **`RollWeighted`:** a ring and a loop.
- **Snapshots** (**amendment, §11, LUC-94, approved:** phase 1's tags and layouts are kept, or phase-1 snapshots fail to load): new kernel tags under the current snapshot version, since new kernels only add tags. `load` rebuilds sorted arrays and checks every count against its ring.
- The no-allocation test, the shared valid-program generator and the `from_ir`, `update`, `panel_update` and `restore` fuzz targets learn the new ops.

## 6. Testing

### 6.1 The primitives

- **The guarantees** (D12), on every random program: Rust == Python bit for bit, batch == live in both schedules and through `Stream`/`PanelStream`/`warmup`, snapshots at random ticks restored in either engine, future noise, prefix equality, no allocation, fuzzing. The generator gains data with many ties (prices on a coarse tick grid), runs of equal values, −0.0 and +0.0, ±inf, constant windows, and pairs where only one side is NaN.
- **Oracles:**
  - **order statistics:** pandas' `rolling(n).median()`, `.quantile(q, interpolation=)`, `.rank(method=, ascending=, pct=)` bit for bit with ±0 compared as equal (D3), count and time windows. `nearest_rank` against a selection computed in exact decimal arithmetic (`Decimal(repr(q)) · k`), on every `q` with two decimals and `k` from 1 to 1,000, and against Pine's fixture, which includes a `q` whose product lands on a whole number. Polars as a second oracle (its median and rank matched pandas exactly on the prototype's data; the test sets its arguments explicitly);
  - **co-moments and regression:** exact `fractions.Fraction` arithmetic on sampled windows, to 1e-12 relative. Against pandas' `rolling().cov/corr` to pandas' own drift (the prototype saw 1.5e-6, so the test reports pandas' error next to Weir's, as the README's benchmark does). Against `numpy.polyfit` per window for slope and intercept;
  - **`rolling_meandev`, `rolling_weighted`:** numpy per window, and `np.convolve` for weights.
- **Hand cases:** a window full of ties (rank `average`/`min`/`max`), an even window's median, `q = 0` and `q = 1`, −inf and +inf in one window, a constant window (corr, r² and slope NaN), a NaN entering and leaving, the first tick on which a time window holds two pairs.
- **Accuracy:** `rolling_corr` and `rolling_regression` on prices at 1e6 ± 1e-3 over 200k ticks against exact arithmetic, the companion of the README's `rolling_std` test.

### 6.2 The library

- **Each indicator and convention against its reference:** TradingView fixtures for `"tradingview"`, TA-Lib for `"talib"`, pandas for `"pandas"`, and the Pine transcription for both NaN behaviour and the warm-up, on the fixed series and on 40 random ones (as `ut_bot.py` does).
- **No lookahead:** future noise and prefix equality on every `ta` function with default and random arguments.
- **On adjusted prices (with design 0020):** a test shared with 0020 compiles every `ta.*` function, with every convention, on `adjusted(...)` inputs. Any of 0020's W0214–W0219 diagnostics raised there must point at the user's call to the `ta` function, not at a line inside the library, so the library's functions report errors at their caller's location, as `zscore` already does through `caller_loc()`.
- **Frozen definitions** (D10): `tests/golden/ta/<function>.<convention>.weir-ir` and `.golden` outputs, generated once by a script that refuses to overwrite.
- **The case study:** after phase 4, `strategies.py` and `ut_bot.py` use `ta.*`. `ut_bot.py`'s Pine transcription switches to Pine's SMA seeding, and the port must still match it bit for bit, so the docstring caveat about the first bars goes away.

### 6.3 The TradingView fixture

One Pine script, `tests/fixtures/ta/tradingview_reference.pine`, committed with its output:

1. A fixed series of 600 synthetic bars (a seeded random walk with a flat stretch, a gap up and down, and runs of equal closes) stored in the script as `array.from(...)` literals, with no market data.
2. On any chart with ≥ 600 bars, `o = array.get(opens, bar_index)` and so on turn the arrays into series. Every `ta.*` call then sees exactly our bars.
3. `plot()` of every indicator output in §3.6 at its default and one non-default setting. The chart's "Export chart data" CSV is committed as `tradingview_reference.csv`, with the TradingView and Pine versions written in the header.

The tolerance is 1e-9 relative, or what the export's number of digits allows if that is coarser (measured in phase 3: if the export rounds, the script also plots `(value − round(value, 4)) · 1e6` to recover the lost digits). Rows before the reference's warm-up must be NaN in both.

### 6.4 Planted bugs

Each one caught, then reverted (Rust behind `cfg(test)`, Python by patching):

- **order statistics:** removal by `<` instead of total order (a −0.0/+0.0 mix leaves the wrong zero; Rust == Python); the leaving value not removed when the window holds a duplicate of it (the oracle); a NaN inserted into the sorted array (the oracle); `pct` dividing by `n` instead of the count in a time window (the oracle); linear interpolation written `(1 − f)·a + f·b` instead of pandas' expression (bit-for-bit oracle);
- **co-moments:** no recompute (the 1e6 accuracy test); the pivot not moved at recompute (the accuracy test); a pair with only x NaN treated as complete (the oracle); the row counter not shifted by its pivot after 2^40 ticks (a long-run test with a counter restored from a snapshot); `ddof = 0` in `cov` (the oracle); `corr` not clamped (a constant-ratio case giving 1 + 1 ulp); **Amendment (§11, LUC-94, approved):** `r2` not clamped is a planted bug of its own, "no run counter" is added, and the row counter's is replaced by x not shifted on a time window.
- **snapshots:** the sorted array written and read instead of rebuilt, with a corrupted entry (the snapshot refusal test); the regression's counter not saved (the split-point test);
- **library:** `ta.rma` seeded with the first value (the TradingView fixture); `ta.bb` with `rolling_std` (the fixture: every row); RSI's `down == 0` and `up == 0` branches swapped (the flat stretch); `ta.atr` without the first bar's `high − low` (the fixture's first rows); `ta.percentrank` including the current bar (the fixture); a definition edited in place (the frozen golden).

### 6.5 Benchmarks (D14)

`bench/rolling_bench.py`, with the same rules as `bench.py`: single thread, best of 5, every result checked against the oracle before timing. Rows: each new op × count windows of 20, 200 and 2,000 and time windows holding as many points × 1M and 10M ticks, Weir's backtest against `pandas.Series.rolling` and Polars' `rolling_*` (and `pl.rolling_corr/cov`), live per-tick cost through Python and in the engine, and the library's `ta.rma` `scan` against a plain `ema` (D8's threshold). Results and their accuracy columns go into `bench/results.md`.

## 7. Phases

Each phase is a PR that leaves main green.

1. **Python primitives:** the four kernel families in `engine_py.py`, the API, diagnostics, oracles, hand cases, Python planted bugs. `engine="auto"` routes programs with the new ops to Python, as 0004 phase 2 and 0018 phase 1 did.
2. **Rust and the IR:** the kernels, IR 14 (D13), goldens, the compatibility fixture, Rust == Python and batch == live, no-allocation and fuzz generators, Rust planted bugs, `bench/rolling_bench.py` and its results. `engine="auto"` sends them to Rust.
3. **`weir.ta`, TradingView convention:** the averages and the indicators the issue names (RSI, ATR, MACD, Bollinger, Keltner, stochastics), plus `tr`, `stdev`, `cci`, `wma`, `dmi`. The TradingView fixture (§6.3), the Pine transcriptions, frozen goldens, the no-lookahead check. This phase settles the open questions of §3.5 and D3 against the exported values.
4. **The rest of §3.6, `convention="talib"` and `"pandas"`, and the case study:** TA-Lib in CI, the remaining indicators, `strategies.py` and `ut_bot.py` on `ta.*`, the report re-run with a note on what moved, and the README's operator table and a "Conventions" section.

## 8. Questions for the owner

**Answered on approval (8 December 2026):** (1) TradingView is the default convention. (2) The TradingView values stay out of the repository: only their hash is committed, and a maintainer fetches the CSV. (3) `rolling_meandev` and `rolling_weighted` are in scope. (4) TA-Lib is a test dependency in CI.

1. **Default convention:** TradingView (recommended), or TA-Lib?
2. **The TradingView fixture:** committing values exported from TradingView's chart, computed on our own synthetic series. TradingView's terms restrict redistributing its data. These numbers are outputs on data we made, but the owner may prefer to keep them out of the repository and record only their hash, with the CSV fetched by a maintainer.
3. **Scope of D1:** `rolling_meandev` and `rolling_weighted` are beyond the issue's list of candidates. Without them CCI, WMA, HMA and ALMA are out.
4. **TA-Lib as a CI test dependency** (BSD, wheels on PyPI), or optional and skipped in CI.

## 9. The prototype (not committed)

Three throwaway scripts, about 300 lines, outside the repository:

- **Conventions** (Python): Pine's reference-manual pseudo-code for `ta.sma`, `ta.ema`, `ta.rma`, `ta.rsi`, `ta.tr`, `ta.stdev` transcribed, against the TA-Lib Python package 0.8.4 and the case study's own `rma`, `true_range` and EWO RSI run through Weir's Python engine, on 3,000 synthetic bars. The results are in §1's table. RSI by the manual matched TA-Lib to 1.4e-15 on that series, but not on a flat start (100 against 50; the hand-built gives 0). Bollinger bands by the manual matched TA-Lib to 7e-14, and `rolling_std`'s version differed on all 2,981 defined rows.
- **Kernels** (Rust, `rustc -O`): `RollOrder` (sorted array, median by linear interpolation, average rank) and `RollCo` (bivariate Welford with pivots and a recompute every `n` ticks), on 1M prices on a cent grid (many ties) with 200 NaNs, against pandas 3.1.2 and Polars 2.2.0 on the same 4-core cloud container, single thread, best of 5. The prototype has no Python boundary or column dispatch, so the numbers are a lower bound for the engine:

  | Op | n | Prototype | pandas | Polars | Prototype vs pandas |
  |---|---:|---:|---:|---:|---|
  | median | 20 | 59 ms | 221 ms | 306 ms | bit for bit, NaN positions equal |
  | median | 200 | 68 ms | 272 ms | 380 ms | bit for bit |
  | median | 2,000 | 195 ms | 290 ms | 452 ms | bit for bit |
  | rank (average) | 20 | 66 ms | 245 ms | 286 ms | bit for bit |
  | rank (average) | 200 | 92 ms | 292 ms | 414 ms | bit for bit |
  | rank (average) | 2,000 | 197 ms | 360 ms | 447 ms | bit for bit |
  | corr | 20 | 14 ms | 48 ms | 23 ms | max relative error vs exact: **9e-14** (pandas **1.5e-6**) |
  | corr | 200 | 15 ms | 46 ms | 24 ms | 5e-14 (pandas 1.7e-8) |
  | corr | 2,000 | 14 ms | 40 ms | 21 ms | 2.5e-13 (pandas 5e-10) |

  The `memmove` shows at n = 2,000 (median 195 ms against 68 ms at n = 200): still faster than pandas and Polars, and the point where D2's alternative (c) would start to pay. The bit-for-bit median at even n is on this data; phase 1 adopts pandas' exact expressions (D3) so that it holds on any data.

## 10. Out of scope

- **Cross-sectional order statistics and correlation** (`cs_median`, `cs_quantile`, a correlation across instruments): 0004's family. They are a separate kernel over a lane array, and nobody has asked for them yet.
- **Rolling skew and kurtosis** (Polars has them), **exponentially weighted covariance and correlation** (`ewm().corr()`), and **rank methods `first` and `dense`** (D4).
- **Indicators that need the future or a drawing:** ZigZag, displaced plots, volume profile, anything defined on a chart's visible range.
- **Parabolic SAR, Ichimoku and pivots:** they are expressible with `scan` and the existing ops, and follow in a later release of the library under the same rules.
- **Heikin-Ashi and other synthetic bars as inputs:** a candle transform, not an indicator. It needs a design of its own about what the strategy's fills see.
- **A plug-in registry for third-party indicator packs:** a `ta`-style module anyone writes already works, since it only builds expressions.

## 11. Amendment: phase 1's findings (LUC-94, approved)

**Status: approved by the owner on 9 December 2026,** as listed in PR #124's description. Phase 1 (the Python kernels) found five points where this design was wrong or unclear; phase 2 builds the Rust kernels to the amended text.

1. **§3.2, r² clamp:** `r2 = min(Cxy² / (Cxx·Cyy), 1)`, NaN if either is ≤ 0. On exactly linear data the unclamped value is 1 + 1 ulp, as corr's is. The clamp lets NaN through (`r2 > 1` is false for NaN), and phase 2 must apply the same clamp the same way. In §6.4, "`corr` not clamped" becomes two planted bugs: `corr` not clamped and `r2` not clamped.
2. **D7 and §3.2, constant windows:** besides `Cxx ≤ 0`, a window is constant in x when the run of equal x among the latest complete, finite pairs reaches k. Cxx and Cxy are then exactly 0. The same holds for y. Runs skip incomplete and infinite pairs (they aren't in the moments), compare with `==` (so −0.0 equals +0.0), are capped at 2^62, and are saved with the latest pair. `load` checks them against the window. In §6.4 add the planted bug "no run counter", caught by a scan of every constant window, on count and time windows.
3. **Snapshot tags for phase 2:** the phase-1 kernels write tags 12 (`rord`), 13 (`rco`), 14 (`rmdev`), 15 (`rwsum`), 34 (`trord`) and 35 (`trco`). Phase 2 must either keep these tags and each kernel's state layout byte for byte, so phase-1 Python snapshots restore in both engines, or make phase-1 snapshots fail to load cleanly (another tag or snapshot version). It must not reuse a tag with another layout.
4. **§6.4, "row counter not shifted by its pivot":** replace it with "x not shifted by its pivot", caught by the exact oracle on a time window without `x=` (x is t ≈ 1.7e15 µs). The row counter can't show the bug below 2^52 (on consecutive integers Welford keeps every mean on a half-integer, which is exact below 2^52).
5. **§3.8:** a time-window slope compared with a bare number is W0205, not W0201.

*Note (not an amendment):* on platforms where pandas' compiled `roll_quantile` fuses `lo + (hi - lo) * f` into one multiply-add (aarch64, as CI's Linux and macOS wheels showed), its `linear` quantile can differ from Weir's by rounding, by more than one ulp where the subtraction cancels (4 ulps on CI's macOS arm64 row). Weir doesn't fuse, and phase 2 must not either: no `mul_add`, and no fast-math or contraction flags. The oracle checks `linear` bit for bit against an unfused reference and accepts a different pandas value only where it equals the fused value exactly.

## 12. As built: phase 3 (LUC-109)

**No TradingView export yet.** Exporting chart data needs a paid TradingView plan, so phase 3 merged without it, by the owner's choice. The Pine script (`tests/fixtures/ta/tradingview_reference.pine`), the CSV parser and the tests that read the export stay as built: they skip while the CSV is missing and run if anyone exports it later (steps in `tests/fixtures/ta/README.md`). Each function is checked against Pine's reference manual, transcribed, and, where the definitions agree, against TA-Lib.

**What the export would have settled follows the manual,** except for three choices `weir.ta` makes otherwise, each stated in the docstrings it affects and marked unverified against TradingView's built-ins:

- **`ta.ema`'s seed:** the manual's, its first value (§3.5). Unverified.
- **RSI's flat start:** 100, by the `down == 0 ? 100 : up == 0 ? 0` guard of TradingView's RSI indicator script. The manual's `pine_rsi` gives `na` (0 / 0). A departure.
- **CCI on a window of equal values:** NaN (0 / 0, Weir's mean being exact). The manual's pseudo-code gives ±66.67 there, from a mean an ulp off. A departure.
- **The NaN rule:** Weir's (§3.5): a NaN input gives NaN on its bar and the recursive averages carry on. The manual restarts them. A departure; for `ta.ema` and `ta.rma` it gives the same values as the "na values are ignored" rule Pine's documentation describes.
- **D3:** `ta.percentile_linear_interpolation` and `ta.median` are left out until a reference says which interpolation they use.

The owner approved keeping all three departures (10 December 2026): RSI's 100 is what TradingView's RSI indicator shows, CCI's NaN is the true 0 / 0 where the manual's ±66.67 comes from rounding, and the NaN rule is §3.5's, the same as Pine's documented "na values are ignored" for the recursive averages.

**D10, as built.** The goldens (`tests/golden/ta/`, with `signatures.golden` for the defaults) pin every definition on main, so any change is deliberate and reviewed. Until the first release that ships `weir.ta`, a definition may still be corrected by re-pinning its goldens, with the owner's approval. From that release on, D10 applies in full: the goldens are never regenerated (an IR-only diff with unchanged output digests may be re-pinned with the owner's approval), and a definition found wrong keeps its output, warns W0920 and has a new convention name for the correction.

## 13. Amendment: windows of equal values (25 December 2026, approved)

**The fault.** A sum of n equal values, divided by n, can be one unit in the last digit away from the value, and a variance updated tick by tick can keep a remainder when a moving series goes flat. The mean of a flat window was therefore not always its value. `x - rolling_mean(x, n)` wasn't 0 there while the standard deviation was, so `zscore` was infinite; `rolling_meandev` measured that same last digit, so `ta.cci` was ±66.67, the value §12 chose NaN over because "the mean is exact".

**The rule.** When every value in a window is one finite value, `rolling_mean` is that value, `rolling_var`, `rolling_std` and `rolling_meandev` are exactly 0, and `rolling_regression`'s `fitted` and `intercept` are the value of a flat `y`, with a `residual` of 0. Count and time windows alike. `zscore` and `ta.cci` are then 0 / 0, NaN.

- **How.** As the co-moments do (§11, amendment 2), a kernel counts the run of equal values among the latest it took. When the run covers the window, the output is the exact one. The running sums don't change, so every other window keeps its bits.
- **Snapshots.** The run isn't saved: `load` counts it again from the window's values, so the layout is the same and older states load. A state saved after a flat window keeps what was already computed from the old value: a higher timeframe's value until its next bar, and an `ema`, `cumsum` or `cummax` of a `zscore` for good. Replay the history with `warmup()` instead.
- **Zeros and infinities** stay as they were: the mean of a window of `-0.0` is `0.0`, and a count window of infinities is NaN.
- **Not covered,** because they are weighted or cross-sectional formulas, not the mean of a window: `ema`, `rolling_weighted` (so `ta.wma`), `rolling_vwap` and `cs_mean` can still be a last digit away from a value that never changes. So can `ta.rma` after its first value.
- **`ta`'s frozen definitions.** `ta.sma`, the lines of `ta.bb` and `ta.stoch_kd` can change in the last digit where a window repeats one value, `ta.stoch_kd` also where its %K repeats. `ta.stoch_kd`'s golden outputs moved on 16 values, by one last digit; the owner allowed that one exception to "never changes" (D10) on 25 December 2026.

It is an exception to 0042's D9, which lists what changed in the recorded files.
