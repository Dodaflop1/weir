# Design: everyday operators — crossovers, highest and lowest with bars ago, valuewhen, %, rounding, cumprod, skew and kurtosis, NaN-safe either and both (LUC-116)

Status: **Approved** (12 December 2026): the owner accepted every recommended answer, D1–D12, and the recommended answers to §10's questions (09:39 UTC), and approved refusing a positional `ewm` argument (LUC-127, 09:31 UTC), which joins this design as D13. Proposed in LUC-116 the same day. Numbers follow the coordinator's allocation: **IR 20** (IR 17 and 18 are reserved, IR 19 is PR #153's stop entries), compile codes **W0250–W0254** and runtime warnings **W0976–W0979** if any are needed (none are, §5.3). No broker flag bits: these are signal operators only. It builds on fixed-point prices ([0002](0002-fixed-point-prices.md)), the Rust engine and its compatibility rules ([0006](0006-rust-api.md)), timeframes ([0018](0018-timeframes.md)) and design 0019's rolling kernels ([0019](0019-indicators.md)), whose window rule, two-pass kernels and naming conventions it reuses.

## Plain-language summary

**The problem.** Traders use a handful of words every day that Weir doesn't have yet: "the fast average crossed over the slow one", "the highest high of the last 20 bars, and how many bars ago it was", "the price the last time the signal fired", remainders and rounding, compounding returns, and how lopsided or fat-tailed recent returns are. Today you can write some of these by hand, but it is easy to get them subtly wrong. One trap bit the bull-flag study: `a | b` ("a or b") gives "unknown" whenever one side is still unknown, even if the other side is plainly true, so a valid setup was missed while another indicator was still warming up.

What this design proposes:

1. **Shortcuts that add nothing new to the engine** (built now): `crossover`, `crossunder`, `highest`, `lowest`, `either` and `both`. They are written with operators Weir already has, so they run everywhere Weir already runs, and a saved program that uses only these can still be read by Weir 0.7.0.
2. **`either(a, b)` and `both(a, b)`: "or" and "and" that don't get stuck on unknowns.** `either` is true as soon as one side is true, `both` is false as soon as one side is false; the answer is "unknown" only when it really could go either way. `|` and `&` keep their current meaning, so no existing strategy changes.
3. **Crossovers** follow TradingView: `crossover(a, b)` is true on the bar where `a` goes from at-or-below `b` to above it. Touching and then going above counts. On the very first bar the answer is "unknown" only if it could be a cross; otherwise it is false.
4. **New operators that need a little new engine code** (wait for approval): `bars_since_highest` / `bars_since_lowest` (how many bars ago the window's high or low was; 0 means this bar, and when the high was hit twice the most recent one counts), `valuewhen` (the value of X the last time Y was true, or the time before that, …), `%` (remainder), `floor`, `ceil`, `round`, `cumprod` (compounding), and `rolling_skew` / `rolling_kurt`.
5. **They follow pandas where pandas has the word,** because Weir is written in Python: `-5 % 3` is `1` as in Python and pandas (TradingView says `-2`), and `round` sends halves to the even neighbour, `round(2.5) = 2`, as Python and pandas do (TradingView says `3`). Where Weir differs from pandas or TradingView, the docs say so next to the function.
6. **Nothing is invented while data is missing.** Each operator gives "unknown" (NaN) until it has seen enough bars, and a skew or kurtosis of a window of identical values is "unknown" rather than pandas' 0 and −3.
7. **Every usual promise holds**: Rust and Python give the same numbers bit for bit, a live run gives the same numbers as a backtest, nothing can peek at future bars, and prices on a tick grid behave like they do in the existing operators. Old programs keep exactly their saved form and results.

## 1. Problem

The operators traders reach for first are missing or easy to get wrong:

- **Crossovers.** `(fast > slow) & (lag(fast, 1) <= lag(slow, 1))` is the usual hand-written form. It is easy to write `<` instead of `<=` (missing a cross that starts from a touch), and with plain `&` it is NaN on the first bar even when `fast <= slow` already says it can't be a cross.
- **Highest/lowest and bars ago.** `rolling_max` exists under pandas' name, not Pine's. "How many bars ago" has no exact formula: `bars_since(x == rolling_max(x, n))` is wrong as soon as a higher value leaves the window (the bar of today's window maximum may not have been the maximum of its own window).
- **valuewhen.** `ffill(where(cond, x, nan))` is the usual workaround and is wrong in two ways: when `x` is NaN on the bar `cond` fires, it carries an *older* value forward instead of NaN, and it can't give the second- or third-last occurrence.
- **`%`, floor, ceil, round, cumprod.** None exist. `x - y * floor(x / y)` can't be written (no `floor`), and `exp(cumsum(log(x)))` is inexact and fails on zero or negative values.
- **Skew and kurtosis.** pandas' `rolling(n).skew()` / `.kurt()` have no Weir equivalent.
- **NaN in logic** (`case-studies/bull-flag/README.md`, "NaN in logic"). Weir's rule is that an operation on NaN is NaN, so `a | b` is NaN when `b` is NaN even if `a` is true. The study lost a valid setup of one flag length while another length was still warming up. The fix there was `fillna(cond, False)`, which is right for an entry but throws away the difference between "false" and "not known yet".

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | Sugar or kernel | **Sugar (no IR change):** `crossover`, `crossunder`, `highest`, `lowest`, `either`, `both`. **New kernels (IR 20):** `%`, `floor`, `ceil`, `round`, `cumprod`, `rolling_skew`, `rolling_kurt`, `bars_since_highest`, `bars_since_lowest`, `valuewhen`. A program that uses only sugar keeps its IR version and text, so 0.7.0 can still load it; one that uses any new kernel is written as IR 20. | (a) **Kernels for `either`/`both` too:** one node instead of three, but every program that uses them would need IR 20 and the newest engine for no gain in exactness. (b) **Sugar for the rest:** impossible exactly (§1). |
| D2 | NaN-safe logic | **`either(a, b, ...)` and `both(a, b, ...)` with Kleene's three-valued logic,** two or more conditions. `either`: true if any is true; false if all are false; NaN otherwise. `both`: false if any is false; true if all are true; NaN otherwise. This is pandas' rule for its nullable booleans (`pd.NA \| True` is `True`). **`\|`, `&` and `~` are unchanged.** | (a) **Change `\|` and `&`:** silently changes the outputs of existing programs, which design 0006 D2 forbids. (b) **Pine's rule (NaN counts as false):** loses "not known yet", which is what makes a warm-up visible. |
| D3 | Crossover semantics | **Pine's: `crossover(a, b)` is `a > b` now and `a <= b` on the previous bar; `crossunder(a, b)` is `a < b` now and `a >= b` before.** So equality on the current bar is never a cross, and a touch followed by a move through counts (from below *or* from above: `a` above, equal, above fires on the third bar, as in Pine). The two parts are combined with `both` (D2): NaN only when the answer could be true (for instance the first bar, if `a > b` there), false as soon as either part is false. `b` may be a number. | (a) **Plain `&`:** NaN whenever any of the four values is NaN, including on bars where the answer is already known to be false. (b) **Strict `<` before:** misses crosses that start from a touch, and differs from Pine. Pine itself gives false (not NaN) on its warm-up bars; Weir keeps NaN where the answer is unknown. |
| D4 | `highest`, `lowest` | **Pine's names for `rolling_max` and `rolling_min`, identical nodes** (same IR, same results). Window rule as for every Weir window: NaN for the first `n − 1` bars and while a NaN is inside the window. A ticked price stays ticked. | Pine's `ta.highest` may skip `na` values inside the window; Weir doesn't, as for all its windows (0019 D2). Documented next to the function. |
| D5 | Bars ago of the high or low | **`bars_since_highest(x, n)` and `bars_since_lowest(x, n)`: a count of bars, 0 when the extreme is on this bar, at most `n − 1`. Ties go to the most recent bar** (the smallest count: "how long since price was last at its high"). Same window rule as D4. | (a) **Pine's name `highestbars`:** Pine returns a *negative* offset (0 to −(n−1)); reusing its name with the opposite sign is a trap for anyone porting a script. The docs say Pine's counts the same way but negative, and may differ on ties and on `na`. (b) **The oldest bar on ties** (numpy's `argmax`): answers "when was the high first made", which is less useful for breakouts, and Pine's manual doesn't fix its own rule. |
| D6 | `valuewhen` | **`valuewhen(cond, x, occurrence=0)`, Pine's name and argument order:** the value `x` had on the bar where `cond` was true for the most recent time (0), the time before (1), and so on, **including this bar** if `cond` is true now. NaN until `cond` has been true `occurrence + 1` times. If `x` was NaN on that bar, the answer is NaN (it is never replaced by an older value). On a bar where `cond` is NaN the answer is NaN and nothing is recorded; that bar doesn't reset anything, as for `bars_since`. `occurrence` is a constant whole number from 0 to 65,535. `x` may be any numeric series, a ticked price (it stays ticked), a condition or a timestamp. | (a) **`ffill(where(cond, x))`:** see §1. (b) **A series `occurrence`** (Pine allows it): live state would have no fixed size. |
| D7 | `%` with negative numbers | **Python's and pandas' rule: the result has the sign of the divisor,** `-5 % 3 == 1`, `5 % -3 == -1`, computed exactly as CPython does (`fmod`, then one adjustment), so pandas' `s % y` gives the same bits. `x % 0` is NaN (Python raises, numpy gives NaN), as is `inf % y`. Both sides have the same unit (`close % 0.25` is a price); two ticked prices on the same grid stay on it, exactly. | **Pine's and C's rule** (sign of the dividend, `-5 % 3 == -2`). Weir is a Python library; a pandas user expects Python's answer. Documented as a difference from Pine. |
| D8 | Rounding mode | **`round(x, decimals=0)` sends halves to the even neighbour,** exactly as numpy and pandas (`x * 10**d`, round half to even, `/ 10**d`; negative `decimals` round to tens, hundreds, …, `|decimals| ≤ 15`). It is Python's builtin `round` on a series (Weir exports no `round` of its own, so nothing shadows the builtin), and pandas' `x.round(2)`; `weir.floor` and `weir.ceil` are also `math.floor(x)` and `math.ceil(x)`. `floor` and `ceil` round down and up. All keep the unit. A ticked price is converted to a plain price first (rounding onto a grid is `retick`'s job, and `retick(rounding="nearest")` keeps its own documented rule, ties up). A duration is refused (it is held in microseconds; divide by `seconds(1)` first). | (a) **Ties up, like `retick` and Pine's `math.round`:** consistent inside Weir, but a pandas user's `round(2.5)` would give 3 instead of pandas' 2. The two operators answer different questions (rounding a number vs. snapping to a price grid), so each keeps its users' convention. (b) **Ties away from zero** (C's `round`): neither pandas nor Pine. |
| D9 | `cumprod` | **pandas' rule: a NaN gives NaN on its bar and the product carries on past it;** NaN before the first value; multiplied in order from the first value, so it matches pandas bit for bit. Only for ratios (`cumprod(1 + r)` compounds returns); a price or volume is refused (W0203), as a product of prices has no unit. | **NaN for ever after a NaN:** pandas' `skipna=False`; one missing bar would end a compounded curve. |
| D10 | Skew and kurtosis | **`rolling_skew(x, n)` and `rolling_kurt(x, n)`, pandas' bias-corrected sample skewness and excess kurtosis** (`x.rolling(n).skew()` / `.kurt()` also work). `n ≥ 3` for skew, `n ≥ 4` for kurtosis (W0301 otherwise). Window rule as D4. Dimensionless (a ratio) whatever the unit of `x`. **A window of identical values gives NaN** (no spread, nothing to measure). Computed by compensated passes over the window, oldest first, like `rolling_meandev` (0019 §3.3), with the mean's own rounding removed from every deviation: O(n) per bar, and the same bits in Rust and Python. Tested within 1e-12 of exact rational arithmetic (absolute below 1, relative above), near-flat windows, prices near 1e6 and extreme scales included. | (a) **pandas' running sums of powers:** O(1) per bar but they lose digits on values far from zero (up to about 1e-4 relative in the tests, which compare with pandas to 1e-6, or 1e-2 when the spread is a millionth of the level). (b) **pandas' 0 and −3 for a flat window:** −3 is a number that means nothing; NaN says what is true. Documented as a difference from pandas. |
| D11 | Numbering and compatibility | **IR 20 for any program with a new kernel**, on top of #153's IR 19; snapshot tags 16 (`cumprod`), 17 (`rmom`: skew and kurtosis), 18 (`rargext`: bars since the high or low), 19 (`valuewhen`). **No new warning codes:** every new mistake is an existing kind (W0201 units, W0203 not a ratio, W0205 a duration, W0301 a window or constant, W0302 not a condition). No broker bits. Every existing program keeps its IR version, text, fingerprint, outputs and goldens. | A new code per operator: the existing codes already explain each mistake, and new ones would split the docs for no gain. |
| D12 | Out of scope | Time windows (`"5min"`) for the new rolling kernels (a whole number of bars for now; W0301 says so); a compile-time note on `x == x`; changing `\|` and `&`. | — |
| D13 | `x.ewm(10)` and `ignore_na` (LUC-127) | **A positional argument is refused** (W0301, as the other pandas settings Weir doesn't compute, LUC-115). In pandas `ewm(10)` means `com=10`; Weir read it as `span=10`, a different average, without a word. The message gives both readings: `ewm(span=10)` for Weir's old meaning, and `span=21` for pandas' (`span = 2·com + 1`; Weir has no `com=`). **`ignore_na`:** `ewm(span=)` steps over a NaN as if the tick weren't there, which is pandas' `ignore_na=True`, not its default (its own output on a NaN tick is NaN, where pandas repeats the average); `ewm(halflife=, times=)` decays over the time a NaN spans, pandas' default `ignore_na=False`. Writing the `ignore_na` each form computes compiles to the same program; the other is refused with that explanation. Programs already saved, and signals that compile today, are unaffected: only the Python front end changes. | (a) **Read `ewm(10)` as `com=10`, as pandas:** silently changes the average of every program that wrote it. (b) **Keep `span=10`:** a pandas user's `ewm(10)` silently gives a different average. |

## 3. Semantics

Throughout, "the window rule" is design 0019's: a window over the last `n` bars is NaN for the first `n − 1` bars and while any NaN is inside it. Booleans are 1.0, 0.0 or NaN.

### 3.1 `either`, `both` (sugar)

With `a` and `b` conditions:

- `either(a, b) = where(isnan(a), where(b, True, NaN), where(a, True, b))`
- `both(a, b) = where(isnan(a), where(b, NaN, False), where(a, b, False))`

More than two arguments fold left: `either(a, b, c) = either(either(a, b), c)`. A `True`/`False` literal is accepted as a constant. Anything that isn't a condition is W0302, as for `|`.

| `a` \ `b` | true | false | NaN |
|---|---|---|---|
| **either:** true | true | true | true |
| false | true | false | NaN |
| NaN | true | NaN | NaN |
| **both:** true | true | false | NaN |
| false | false | false | false |
| NaN | NaN | false | NaN |

### 3.2 `crossover`, `crossunder` (sugar)

`crossover(a, b) = both(a > b, lag(a, 1) <= lag(b, 1))` and `crossunder(a, b) = both(a < b, lag(a, 1) >= lag(b, 1))`. A number for `b` is not lagged (it is the same on every bar) and takes the unit of `a`, as in `a > 100`. Units and ticks follow the comparisons: a ticked `a` against a number on its grid is exact; against a plain price both sides become plain prices. `on=` passes to the lags (design 0018).

### 3.3 `highest`, `lowest` (sugar)

`highest(x, n)` builds exactly `rolling_max(x, n)`, `lowest(x, n)` exactly `rolling_min(x, n)`, including time windows (`highest(high, "1h")`) and `on=`.

### 3.4 `bars_since_highest`, `bars_since_lowest` (op `rargext`)

The monotonic deque `rolling_max` already keeps holds, at its front, the window's maximum at its most recent bar (a new value pops every older value `<=` it). `rargext` is that kernel with one more output step: `t − i_front`, where `i_front` is the front's bar counter. Params `(n, is_max)`. Window rule; output a ratio (a count). A ticked input compares tick counts, which is exact. State and snapshot layout: `rolling_max`'s exactly, under tag 18.

### 3.5 `valuewhen` (op `valuewhen`)

Args `(cond, x)`, param `(occurrence)`. State: a ring of the last `occurrence + 1` captured values and how many have been captured (capped at `occurrence + 1`).

1. `cond` NaN: output NaN; nothing captured.
2. `cond` true: capture `x` (NaN included).
3. Output the capture `occurrence` places back if there are `occurrence + 1`, else NaN.

The output has `x`'s type (a ticked price stays ticked, a condition stays a condition, a timestamp stays a timestamp). A category is refused, as for `ffill`.

The ring fills on captures, which may come at any bar, so unlike a window it can't finish growing within a known number of bars. It is reserved whole when the program loads, and `occurrence` is capped at 65,535 so that this is at most 512 KiB; a larger one is W0301 in Python and refused by the Rust parser. No bar ever allocates.

### 3.6 `%` (op `mod`)

`mod(x, y)`: NaN if either is NaN, `y == 0` or `x` is infinite; otherwise `r = fmod(x, y)`; if `r != 0` and `(r < 0) != (y < 0)`, `r += y`; if `r == 0`, `r = copysign(0, y)`. This is CPython's `float.__mod__` and numpy's `remainder`, step for step, so it is exact except for the one addition, which both engines do identically. `x % inf` is `x` for `x >= 0` and `inf` for `x < 0`, as in Python. Units as `+` (§D7); on two ticked prices of the same grid the tick counts are whole numbers, `fmod` of whole numbers is exact and the result is no larger than `|y|`, so no new checked-integer op is needed. It is spelled `x % y` (or `5 % x`); there is no `mod()` function.

### 3.7 `floor`, `ceil`, `round` (ops `floor`, `ceil`, `round`)

`floor` and `ceil` are IEEE `floor` and `ceil` (NaN and ±inf pass through). `round` has param `(decimals)`: with `f = 10^|decimals|` (exact for `|decimals| ≤ 15`), `decimals >= 0` computes `rint(x · f) / f` and `decimals < 0` computes `rint(x / f) · f`, `rint` rounding half to even. This is numpy's `around`, so pandas' `Series.round(d)` gives the same bits (and the same surprises: `round(0.125, 2)` is `0.12`, because `0.125 · 100` is exactly 12.5 and halves go to even; `round(2.675, 2)` is `2.68`, because `2.675 · 100` rounds to exactly 267.5. Python's own `round` of a float gives `2.67` there, since it rounds the decimal value of the stored 2.67499…; on a Weir series, builtin `round(x, 2)` gives numpy's answer, so the docs say so).

### 3.8 `cumprod` (op `cumprod`)

State `(p, has)`. A NaN input outputs NaN and leaves the state alone. Otherwise `p = x` on the first value and `p = p · x` after; output `p`. A product that reaches `inf · 0` is NaN from then on, as in pandas.

### 3.9 `rolling_skew`, `rolling_kurt` (op `rmom`)

Params `(n, kind)` with kind 0 skew, 1 kurtosis; state a ring, as `rolling_meandev`. When the window is full and NaN-free:

1. If every value in the window is equal: NaN.
2. `m = Σx / n` (Neumaier, oldest first); `top = max |xᵢ − m|` (NaN if 0); `e = Σ((x − m) / top) / n` (Neumaier), the mean's own rounding, which on a near-flat window is the whole spread; `dᵢ = (xᵢ − m) / top − e`. Scaling by `top` changes no ratio below, and keeps `d⁴` from overflowing and `d²` from underflowing (spreads of an ulp of 1e300, or of subnormals near 1e-300). `s2 = Σd²`, `s3 = Σd³`, `s4 = Σd⁴` (Neumaier each, oldest first, `d²` as `d·d`, `d³` as `d²·d`, `d⁴` as `d²·d²`).
3. `m2 = s2/n`, `m3 = s3/n`, `m4 = s4/n` (`s2 > 0`: one scaled deviation is about ±1).
4. Skew: `sqrt(n·(n−1)) / (n−2) · m3 / (m2 · sqrt(m2))`, clamped to `±sqrt(n)`.
5. Kurtosis: `((n² − 1) · m4 / (m2 · m2) − 3·(n−1)²) / ((n−2)·(n−3))`, clamped to `[−2(n−1)/(n−3), n]`.

The clamps are the exact bounds of the two statistics (`|G1| ≤ √n` and `G2 ≤ n` are reached by a window of `n − 1` equal values and one other, `G2 ≥ −2(n−1)/(n−3)` by two equal halves); rounding could pass them by a few ulps. Tested within 1e-12 of exact rational arithmetic (absolute below 1, relative above).

These are pandas' formulas (`roll_skew`, `roll_kurt`), from central moments instead of raw power sums. A ticked input is converted to a plain price first; the output is a ratio.

## 4. API

| Function | pandas | Pine | Notes |
|---|---|---|---|
| `either(a, b, ...)`, `both(a, b, ...)` | `\|`, `&` on nullable booleans | `or`, `and` | Kleene logic (D2). |
| `crossover(a, b)`, `crossunder(a, b)` | — | `ta.crossover`, `ta.crossunder` | NaN only while unknown (D3); Pine gives false. |
| `highest(x, n)`, `lowest(x, n)` | `rolling(n).max()`, `.min()` | `ta.highest`, `ta.lowest` | Pine may skip `na` in the window (D4). |
| `bars_since_highest(x, n)`, `bars_since_lowest(x, n)` | — | `ta.highestbars`, `ta.lowestbars` (negative) | Positive; ties to the most recent bar (D5); Pine's may differ on ties and on `na`. |
| `valuewhen(cond, x, occurrence=0)` | — | `ta.valuewhen` | Constant `occurrence` (D6). |
| `x % y` | `s % y` | `%` | Sign of the divisor; Pine: sign of the dividend (D7). |
| `floor(x)`, `ceil(x)`, builtin `round(x, decimals)`; `math.floor`, `math.ceil`, `x.round(d)` | `np.floor`, `np.ceil`, `s.round(d)` | `math.floor`, `math.ceil`, `math.round` | Half to even; Pine rounds halves up (D8). |
| `cumprod(x)` | `s.cumprod()` | — | Ratios only (D9). |
| `rolling_skew(x, n)`, `rolling_kurt(x, n)`; `x.rolling(n).skew()`, `.kurt()` | `rolling(n).skew()`, `.kurt()` | — | Flat window NaN; pandas gives 0 and −3 (D10). |

Every function that keeps state (all but `either`, `both`, `%`, `floor`, `ceil` and `round`, which read only the current bar) takes `on=` (design 0018); all work in panels, per instrument.

## 5. Engine plan

### 5.1 Python (`expr.py`, `compiler.py`, `engine_py.py`)

The sugar is plain functions in `expr.py` over existing builders. The kernels: `mod`, `floor`, `ceil`, `round` join the stateless tables; `cumprod`, `rmom`, `rargext`, `valuewhen` get kernel classes with `save`/`load`, snapshot tags (D11) and state sizes. A program with one of them is written as IR 20, with declaration lines, by `save()` and by `to_text()` alike, whatever else it has.

### 5.2 Rust (`ir.rs`, `kernels.rs`, `rolling.rs`)

The same ops, parsed only from IR 20 on (an older version naming one is refused, as for every op added before). `round` uses an exact half-to-even helper on stable `f64::round` (`f64::round_ties_even` is newer than the crate's MSRV, 1.66); `mod` uses `%` (C's `fmod`) and the same adjustment; `rmom` shares `RollMeanDev`'s ring and its compensated sums; `rargext` is `RollExt` with the bar-count output; snapshots follow the Python layouts byte for byte.

### 5.3 Checks and warnings

No new codes (D11). `%` with different units: W0201. `cumprod` of a non-ratio: W0203. `floor`/`ceil`/`round` of a duration: W0205. A non-constant or out-of-range window, `occurrence` or `decimals`, or a time window for the new rolling kernels: W0301. A non-condition passed to `either`, `both` or `valuewhen`'s `cond`: W0302.

## 6. Compatibility

Programs that don't use a new kernel keep their IR version, text, fingerprint, outputs and goldens; the sugar adds no node kind. A new golden program (`tests/golden/v20_operators.*`) pins the IR 20 text, outputs and a snapshot, and the "future version" golden moves to 21. Old snapshots restore unchanged (no existing tag or layout changes).

## 7. Testing

- **Rust == Python bit for bit:** random programs that use every new op, each asserted to fire, on both engines; goldens.
- **backtest == live:** `Stream` row by row, snapshot and restore mid-run, and `backtest(live.log)`.
- **No lookahead:** the causality test (outputs on a prefix equal the full run's on that prefix) for every op.
- **Fixed point:** ticked `%` exact and on grid; ticked `highest`, `bars_since_highest`, `valuewhen` keep ticks; `floor`/`round` of a ticked price give plain prices.
- **References:** `%` and `round` equal pandas bit for bit; `cumprod` equals pandas; skew and kurtosis within 1e-12 of exact rational arithmetic (absolute below 1, relative above), and of pandas to its own drift (1e-6, 1e-2 far from zero; flat windows excepted, D10); `crossover` and `valuewhen` against a straightforward loop of Pine's definitions.

## 8. Phases

1. Sugar (`either`, `both`, `crossover`, `crossunder`, `highest`, `lowest`): no IR change. Built with this design.
2. Kernels (IR 20), once D5–D10 are approved.

## 9. Out of scope

See D12.

## 10. Questions for the owner (decided: the recommended answer to each, 12 December 2026)

1. **Crossovers on the first bar (D3):** "unknown" when it could be a cross, false otherwise (recommended), or Pine's plain false?
2. **Rounding halves (D8):** half to even like pandas (recommended), or halves up like TradingView and Weir's `retick`?
3. **`%` with negatives (D7):** Python's sign-of-the-divisor rule (recommended) or TradingView's?
4. **Flat windows in skew and kurtosis (D10):** NaN (recommended) or pandas' 0 and −3?
5. **Ties in bars-since-high (D5):** the most recent bar (recommended) or the oldest?
