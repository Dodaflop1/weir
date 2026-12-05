# Design: higher timeframes inside a signal (LUC-59)

Status: **proposed**, for the owner to approve or change. Nothing here is built. A throwaway prototype (§9, not committed) checked the closing rule against pandas and measured the bias on real data.

## 1. Problem

Many strategies mix timeframes: a 15-minute entry filtered by the daily trend, a weekly volatility estimate sizing an hourly signal, the previous day's high as a breakout level. Mixing timeframes is also the classic way a backtest cheats, in two ways:

- **A higher bar is used before it has closed.** In pandas, `df.close.resample("1D").last()` labels each day by its start, 00:00. Reindexed onto 15-minute rows and forward-filled, day D's close then appears on the 00:00 row of day D, a whole day before it is known. Charting platforms have the live twin of this bug: a higher-timeframe request returns completed bars on historical bars and the developing bar on real-time bars, so the chart "repaints" and the backtest never matches live.
- **Labels are read as availability.** A daily bar labelled 00:00 holds the whole day. Treating the label as the moment the value is known is the same bug at the join.

Weir can't express either safely today:

- **No case study mixes timeframes.** The crypto studies run on daily klines throughout. The TradingView study runs ATR Trend and UT Bot on 15-minute BTC with no daily feature. TASC uses clock rules (`session_open`, `weekday`), not daily values.
- **Yesterday's close can be built by hand** (`ffill(where(local_date(t) != lag(local_date(t), 1), lag(close, 1), NAN))`), but anything with state on the daily series can't. `rolling_mean` over that column counts 15-minute rows, so `rolling_mean(…, 20 * 96)` is a time-weighted average, not a 20-day SMA, and it breaks on gaps, DST days and exchange hours.
- **The usual workaround is a column precomputed in pandas** and passed as an input, which is exactly where the 00:00 bug lives, outside every check Weir has.

**Goal:** a way to write higher-timeframe values inside a signal so that the mistake can't be written: a daily value becomes visible only once its bar has closed, on the same tick in the backtest as in live. Every guarantee holds and is tested: **backtest == live bit for bit**, **Rust == Python**, **no lookahead**, **no allocation or panic on the tick path** (0006 D6), and **old saved programs keep their exact outputs** (0006 D2).

### 1.1 Conventions this builds on

- **A row's timestamp is its bar's start** (0003): integer µs in an `f64`. Binance klines and Yahoo's intraday bars are labelled this way. `session_close(t, "16:00", tz, bar="1h")` already relies on it: a bar ends at `t + bar`.
- **A row's outputs are computed at its bar's close**, at `t + bar`, from that row and earlier ones. Orders decided then fill at the next bar's open (0014 §4), and market-on-close exits may read only the clock, the open and earlier bars (W0106).
- **Sessions come from the clock, never from the next row** (0003 D4, W0105). This design applies the same rule to higher bars.
- **Calendar logic is computed in Python** (0003 D3) and fed to the engines as hidden inputs. The engines stay timezone-free.
- **A panel lane steps only on its own rows** (0004 D2). Higher timeframes reuse that idea: a node steps only on the rows where its clock ticks.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | The model | **An operator that aggregates the base stream inside the program.** `day = timeframe("1D", bar="15min")` declares a timeframe. `day.last(close)`, `day.max(high)`, `day.first(open)`, `day.sum(volume)` return the last completed day's value, held on every base row until the next day completes. A new kernel steps once per base row with fixed-size state (an accumulator and the last completed value), so the tick path doesn't allocate. Live needs nothing new: the same bars go into `update`. The IR gains one op family and a gate (D9). | (a) **A second input stream at its own timeframe, joined as-of.** Live then needs two feeds and a rule for when the daily bar for D counts as arrived relative to the 15-minute bars of D+1: an Assembler-style completeness problem (0004 D6) whose answer depends on arrival times, which the engine never sees. The backtest needs the daily file's label convention, which is the bug itself. It also needs a second clock in the IR, the FFI and `live.log`. (b) **Both:** the joined stream is useful when the higher bar isn't an aggregate of the base bars (an official settlement price, a closing auction, a fundamentals series), but that is a different feature, "inputs at their own times", with its own design (§10). |
| D2 | Buckets and labels | **A base bar belongs to the bucket that contains its start. A bucket is labelled by its start, and `[start, end)` is closed on the left,** as pandas' `resample(label="left", closed="left")`. Fixed periods that divide a day (`"15min"`, `"1h"`, `"4h"`), `"1D"` and `"1W"` are aligned to UTC midnight (weeks start on Monday) and need no calendar. With `tz=`, buckets follow local wall-clock time: local days, weeks and `"month"`, and local hours. `"session"` with `session=("09:30", "16:00")` gives one bucket per local date, holding only the bars that start inside the session. The label is never the moment the value is known: that is D3. | (a) **Close labels** (`label="right"`): the day's bar would carry D+1 00:00, which reads like "known at midnight". That is right for a 24/7 market and wrong for a session, so no single label can answer "when is it known". D3 answers that directly. (b) **Time zones in the engine:** reverses 0003 D3. |
| D3 | When a higher bar counts as closed | **On the first base row whose end reaches the bucket's end: `t + bar >= end`.** With no gaps this is the bucket's last base bar, so the daily value is in the outputs of the 23:45 bar, computed at 00:00, and an order decided then fills at the 00:00 open. Live knows it from the bar's own timestamp, without waiting for the next row, as `session_close` does. If that bar is missing (a gap, an early close, a halt), the same inequality holds on the next row that arrives, and the bucket closes there, before that row is added to the new bucket. One rule covers both cases. `bar=` is required, because the bar length is a property of the data that neither the program nor live can infer without reading ahead. | (a) **On the first base bar after the bucket:** always one bar late. In the prototype this was 0.13% of rows (all at 23:45) and a Sharpe of +0.72 against +0.81, and the order fills a bar later than it could. (b) **On a clock time, by a timer:** the engine is driven by ticks. A timer `update` with no data would make outputs depend on when the timer fired, which the backtest can't replay. (c) **Inferring `bar` from the data:** the median spacing of a whole file is a full-sample statistic (W0102's family), and live doesn't have it at the first tick. |
| D4 | The first partial bucket, gaps, NaN | **The first bucket counts only if the stream's first row starts exactly at the bucket's start; otherwise it is dropped,** because a day seen from 13:00 has the wrong high. Live, `warmup` and a restored snapshot see the same first row, so they agree. **A bucket with no rows doesn't exist:** a weekend or an outage makes no daily bar, and a 20-day SMA counts 20 days that have bars, like a lane counting its own rows (0004 D2). **NaN values are skipped** as pandas does (`first`/`last` are the first/last non-NaN, `max`/`min`/`sum` ignore NaN); a bucket with rows but no non-NaN value closes with NaN. `sum` of nothing is NaN, not 0 (pandas' `min_count=1`). | (a) **Always drop the first bucket:** loses the first day of every aligned file for no benefit. (b) **Emit missing buckets as NaN:** a 20-day SMA would turn NaN for 20 days after every weekend on exchange data. (c) **`sum` of nothing = 0** (pandas' default): turns a missing day into a day of zero volume. |
| D5 | What the signal sees | **Completed bars only, by default and always the same way in backtest and live.** A developing bar is exposed only through a separate, explicitly named accessor, `day.partial.max(high)` ("today's high so far, including this bar"). It is a different op, never a mode that switches with the schedule, and it is causal by construction: each row's value is computed from rows up to it, so the causality test covers it. The compiler won't let a partial value feed a stateful op on the higher clock (W0213, D6), where "today's partial value" and "today's bar" would be confused. | (a) **No partial bars at all:** "today's open" and "today's high so far" are common, legitimate features (opening-range and breakout rules), and users would rebuild them with `scan` and `local_date`. (b) **Partial bars live, completed bars in backtests** (what repainting charts do): the bug this design exists to prevent. |
| D6 | Composition: indicators on a higher timeframe | **Every value has a clock, inferred.** `day.last(close)` ticks once per completed day. A stateful op (`lag`, `rolling_*`, `ema`, `scan`, `bars_since`, time windows) whose inputs all tick on `day` steps only when `day` ticks, so `rolling_mean(day.last(close), 20)` is a 20-day SMA and `lag(day.last(close), 1)` is the day before yesterday's close. Between ticks its value is held. Stateless ops keep their inputs' common clock. Combining clocks (`close > sma20`) gives the base clock, reading the held value. `on=` overrides the inference: `rolling_mean(x, 20, on=day)`, `on="bar"`. A stateful op whose inputs mix a timeframe with other clocks and has no `on=` is a compile error (**W0211**), because "20 of what?" has no safe default. | (a) **Everything steps on the base clock, with `day.rolling_mean(x, 20)` methods for daily indicators:** every indicator would need a second spelling, `scan` couldn't be used on daily values, and a plain `rolling_mean(day.last(close), 20)` would silently be a 20-row mean of a held value. (b) **No inference, `on=` always required:** safe but noisy, and the inferred clock is what users mean in every example we found. |
| D7 | Panels and `cs_*` | **Each lane has its own higher-timeframe state and steps on its own rows** (0004 D2). Bucket boundaries are absolute, so lanes present on the closing row close together. A lane missing that row closes at its next row (D3). `cs_*` ops run on the base clock over the held values. **`day.fresh`** is true where a lane's latest completed bucket is the latest one that has ended by the row's end, so `cs_rank(day.last(mom), among=day.fresh)` never ranks yesterday against the day before. | Close a lane's bucket on another lane's row: a lane's values would depend on other instruments' clocks, which 0004 D2 rejected for the same reason. |
| D8 | Strategies and brokers | **Nothing changes: orders still fill on the base timeframe.** A daily filter computed on the 23:45 bar gates an order that fills at the 00:00 open. `exit_on_close=` that reads a daily value is checked by W0106 as today: on the closing row `day.last(close)` depends on that row's close, so it is refused there, which is correct. A portfolio (0015) rebalances daily with `rebalance=day.closed`. | A broker on the higher timeframe: no use case needs fills on daily bars inside a 15-minute strategy, and it would be a second fill model. |
| D9 | IR and compatibility | **A new IR version, the next free one at merge: 11 if 0015's IR 9 (`portfolio`) and 0016's reserved IR 10 land first.** It is cumulative. It adds one op, `tf`, and one node modifier, `on <node>` (a gated stateful node). A program is written at this version only if it uses a timeframe; every other program keeps its version, text, fingerprint and outputs. No existing op changes. **UTC timeframes need no calendar and save for Rust.** That covers 24/7 crypto and every fixed period. Timeframes with `tz=` or `session=` read hidden calendar inputs (`derived` lines), which `save()` refuses with W0501 until calendar fields run in Rust (0006 D3, phase 6), as for `weekday(t, tz)` today. | (a) **No version bump** (an older engine refuses the unknown op anyway): the error would be a parse error naming `tf`, not 0006 D2's "upgrade" message. (b) **Bucket boundaries computed in Rust for every calendar:** a timezone database in the engine, which 0003 D3 and 0006 D3 rejected. |
| D10 | Snapshots and the tick path | **All state is fixed-size:** the current bucket's start and end, the accumulator and its Neumaier compensation (for `sum`), a count, the first-bucket flag, and the last completed value with its start and end. A gated node's held output is part of its state, so 0006's snapshots (LUC-42) write it. The gate is one comparison per row. No allocation, no panic: `fmod` and comparisons on exact integers in `f64`. | Keep a history of completed bars (a ring of daily values) to serve any later indicator: needs a capacity, and the gated stateful ops already hold exactly the history each indicator needs. |
| D11 | Validation | **A daily trend filter on the TradingView study's 15-minute BTC data**, correct against the naive pandas join, in the study's report and as a test on synthetic data (§7). The prototype's numbers: the naive version has a Sharpe of +4.59 and +8,635% over three years; the correct one +0.81 and +90%, below buy-and-hold (+1.43). | A synthetic-only example: it shows the mechanism but not how big the bias is on data people trade. |

## 3. Semantics

### 3.1 Declaring a timeframe

```python
timeframe(spec, *, bar, tz="UTC", session=None, t=None)
```

- **`spec`**: a duration that divides a day evenly (`"1min"` to `"12h"`), `"1D"`, `"1W"`, `"month"`, or `"session"`. Multi-day durations (`"3D"`) are refused in v1 (**W0212**): they need an origin that pandas, exchanges and charting tools all choose differently.
- **`bar`**: the base bar length, as in `session_close`. The spec must be longer than `bar`, and a fixed spec must be a whole multiple of it (W0212). `bar` is a declaration about the data. A row whose bar straddles a bucket boundary (`t < end < t + bar`, e.g. 1-hour bars on a half-hour time zone) belongs to the bucket of its start and closes it. Backtests warn about such rows once (**W0908**, runtime).
- **`tz`**: `"UTC"` is engine-only (no calendar input). Any other zone uses local wall-clock buckets from `clock.py`.
- **`session=("09:30", "16:00")`** with `"session"`: rows whose local start time is outside `[open, close)` belong to no bucket. They still advance the clock: a post-market row past 16:00 closes the day's session.
- **`t`**: the signal's `Time` input, optional when it has exactly one (W0207's rule, as for time windows).
- Two `timeframe` calls with equal arguments are the same clock.

### 3.2 Buckets exactly

| Spec | Bucket of a row starting at *t* | Start, end |
|---|---|---|
| fixed *p*, UTC | `start = t − r`, with `r = fmod(t − origin, p)`, plus *p* if `r < 0` (times before 1970) | `[start, start + p)` |
| `"1D"`, UTC | as fixed, *p* = 1 day, origin 0 | UTC midnight to midnight |
| `"1W"`, UTC | as fixed, *p* = 7 days, origin 1970-01-05 (a Monday) | Monday 00:00 UTC to the next |
| fixed *p*, `tz` | the local wall-clock key `(local date, floor(time of day / p))` | the first and last instants with that key |
| `"1D"` / `"1W"` / `"month"`, `tz` | the local date / ISO week / month | local midnight to local midnight |
| `"session"`, `tz` | the local date, if the local start time is in `[open, close)` | open to close on that date |

- **Exactness.** Every timestamp, origin and period is a whole number of µs below 2^53, so `t − origin`, `fmod` (exact in IEEE 754) and the comparisons are exact and identical in both engines. A division (`floor(t / p)`) is not used: it can round across a boundary.
- **DST.** Local days are 23, 24 or 25 hours long. A local 4-hour bucket that contains the repeated hour is 5 hours long, and one that contains the skipped hour is 3 hours long. A local 1-hour bucket for the skipped hour doesn't exist. A session time that doesn't exist on a date (02:30 on a spring-forward day) is the first instant after the gap, as `zoneinfo` resolves it (`fold=0`). The prototype checked New York days across both 2024 transitions.
- **Calendar inputs.** For a `tz` or session timeframe, `clock.py` computes two hidden inputs per row, the bucket's `start` and `end` in µs (NaN for a row outside the session), in the one function that serves backtests and live (0003 D3). `explain()` lists them, e.g. `input tf_end(1D, America/New_York, t)`.
- **No exchange calendar.** A holiday has no rows and so no bucket. An early close has no row reaching 16:00, so the session closes on the next row (D3): the day's bar is right but becomes visible one row later. Exchange calendars are §10.

### 3.3 One base row, exactly

For each `tf` node, on each row *t* (in both schedules):

1. **Bucket.** Compute `(start, end)` for *t* (§3.2). On the stream's first row, set `partial_first = (t != start)`.
2. **Finish a bucket whose last bar never came.** If a bucket is open and `t >= its end`, finish it (step 5) before anything else, so the new row doesn't count in it.
3. **Open.** If no bucket is open, open `(start, end)` with an empty accumulator. Rows outside a session skip steps 3 and 4.
4. **Accumulate** the row's value, skipping NaN (D4).
5. **The clock rule.** If `t + bar >= end`, finish the bucket. **Finish:** unless it is the partial first bucket, the completed value becomes the accumulator (NaN if it holds nothing), with its `start` and `end`; then close the bucket.
6. **Output** the completed value (NaN before the first). A partial accessor outputs the open bucket's accumulator instead (NaN if no bucket is open).

`day.closed` is true on rows where step 2 or step 5 finished a counted bucket. `day.start` and `day.end` are the completed bucket's label and end, as `Time` values.

The single condition behind steps 2 and 5 gives a rule that can be checked without the engine: **row *t* sees the latest counted bucket with `end <= t + bar`.** That is how the oracle in §6 is built (pandas `resample` then `merge_asof`), and the prototype's kernel matched it on 105,211 real bars.

### 3.4 Aggregations

| Accessor | Value | Unit |
|---|---|---|
| `first`, `last` | first / last non-NaN value | the input's |
| `max`, `min` | over non-NaN values; a ticked price stays ticked | the input's |
| `sum` | Neumaier sum in row order, as the count windows do; NaN if no value | the input's |
| `count` | number of non-NaN values | `Ratio` |
| `ohlc(open, high, low, close)` | the four above, as a dict | prices |
| `closed`, `fresh` | Bool (§3.3, D7) | `Bool` |
| `start`, `end` | the completed bucket's bounds | `Time` |

`mean`, `vwap` and the like are compositions (`day.sum(px * vol) / day.sum(vol)`), and they tick on `day`.

### 3.5 Clocks

- Each value has a clock: **`bar`** (the base rows) or a timeframe. Inputs, calendar fields, `day.closed`, `day.fresh` and partial accessors are on `bar`. Completed accessors, `day.start` and `day.end` are on `day`. Constants adopt any clock.
- **Stateless ops:** if every clocked argument is on `day`, the result is on `day`; otherwise on `bar`.
- **Stateful ops:** they step on `on=` if given, else on their arguments' common clock. Mixing a timeframe with `bar` or another timeframe without `on=` is W0211. On a timeframe they step on the rows where it ticks (`day.closed`), reading their arguments there, and hold their output between ticks. Their result is on that clock.
- **`scan`:** its clock is the common clock of its captures, by the same rule. Its body steps on it.
- **Time windows on a timeframe** (`rolling_mean(d, "30D")`) read `day.start` as their timestamps, so the window spans days by label, not by the irregular times of the closing rows.
- **A partial value into a stateful op on a timeframe** is W0213. On a closing row the partial value isn't always the completed one: after a gap it is already the new bucket's.
- `explain()` prints each node's clock, e.g. `rolling_mean[1D](…)`.

### 3.6 Why this can't look ahead

Every `tf` value at row *t* is a function of rows up to *t*, computed by stepping through them in order. The bucket bounds of row *t* come from *t* alone. A gated node reads values that are themselves causal. So the 00:00 bug can't be written: the 00:00 row has not seen the rest of day D, and no accessor can give it the day's close. What remains possible is *misdeclaring the data*: a `bar=` longer than the real bars makes the clock rule fire early, which is lookahead by up to one base bar. In a program with a timeframe, `backtest` therefore checks that no two consecutive rows are closer than `bar` and raises otherwise (live checks each update against the previous one). Bars labelled by their close instead of their start can't create lookahead (rows still arrive in order); they move one base bar into the wrong bucket, and the README says to shift them.

### 3.7 Mistakes and what happens

| Pattern | Result |
|---|---|
| `day.last(close)` used on any row | the last *completed* day; NaN before the first |
| `rolling_mean(day.last(close), 20)` | a 20-day SMA, stepping on daily closes |
| `rolling_mean(close, 20)` next to it | 20 base bars, as today |
| `rolling_mean(day.last(close) - close, 20)` | **W0211**: mixed clocks; the hint offers `on=day` and `on="bar"` |
| `day.partial.max(high)` | today's high so far, including this bar: causal, explicit |
| `rolling_mean(day.partial.last(close), 20, on=day)` | **W0213** |
| `lag(day.last(close), -1)` | W0101, as today |
| `timeframe("3D", bar="15min")`, `timeframe("1h", bar="45min")`, no `bar=` | **W0212** |
| rows closer together than `bar` | `ValueError` in `backtest` naming the row; live rejects the update |
| a base bar straddling a bucket boundary | **W0908** runtime warning, once |
| a daily column joined in pandas and passed as an input | outside Weir; the README shows the 00:00 bug and the `timeframe` version |

## 4. API sketch

```python
from weir import signal, strategy, Orders, Time, Price, Ratio, Bool, timeframe, rolling_mean, rolling_std, lag, log, where

@signal
def daily_trend(t: Time, close: Price) -> Bool:
    day = timeframe("1D", bar="15min")                 # UTC days: 24/7 crypto
    d_close = day.last(close)                          # last completed day's close
    return d_close > rolling_mean(d_close, 20)         # 20-day SMA, steps once per day

@strategy(...)
def atr_trend_filtered(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
    up = daily_trend(t, close)                          # a signal inlined, as today
    trend = atr_trend(high, low, close)                 # the case study's 15-minute rule, unchanged
    flip = (trend != lag(trend, 1)) & (trend > 0)
    return Orders(entry=where(flip & up, 1.0, 0.0), stop=..., target=...)   # fills at the next 15m open

@signal
def opening_range(t: Time, high: Price, close: Price) -> {"or_high": Price, "prev_high": Price, "wk_vol": Ratio}:
    ny = "America/New_York"
    rth = timeframe("session", tz=ny, session=("09:30", "16:00"), bar="5min")
    week = timeframe("1W", tz=ny, bar="5min")
    ret = log(week.last(close) / lag(week.last(close), 1))   # on the weekly clock
    return {
        "or_high": rth.partial.max(high),             # developing: today's high so far
        "prev_high": rth.max(high),                   # yesterday's session high
        "wk_vol": rolling_std(ret, 26),               # 26-week volatility
    }

daily_trend.backtest(df)                               # df indexed by bar start, as today
live = daily_trend.live(); live.update(t=ts, close=101.5)   # the 23:45 bar's update returns the new day
```

- **Nothing new in `backtest` or `live`.** The data is the base bars, as today. `backtest` adds the `bar=` spacing check (§3.6).
- **Results:** `day.closed` makes it easy to look at one row per day: `res[res.closed]`.
- **Panels:** the same code, per lane; `among=day.fresh` for cross-sections (D7).
- **Rust:** a UTC timeframe program saves and runs with no change to the API. A `tz`/session one is refused by `save()` (W0501), with a message naming the timeframe.

## 5. Engine plan

### 5.1 Python (`expr.py`, `compiler.py`, `clock.py`, `engine_py.py`)

- `timeframe()` returns a `Timeframe` handle (spec, `bar`, `tz`, session, the `Time` input). Its accessors build `tf` nodes. Each `Expr` gets a `clock` field, set by §3.5's rules when it is built. `on=` is a keyword on every stateful op. W0211, W0212 and W0213 come with `weir explain` texts.
- `clock.py`: `calendar_field` gains `tf_start` and `tf_end` for a spec, zone and session, vectorised for backtests and per tick for live, the single implementation (0003 D3).
- `engine_py.py`: a `Tf` kernel (§3.3), and gating in both schedules. **Row schedule:** a gated node steps only when its gate is true, else keeps its value. **Column schedule:** a gated node runs over the rows where its gate is true (gathered, run with the existing column code, scattered back and forward-filled), the gather/scatter that 0004's per-lane nodes use. Both call the same `step`.
- The `bar=` spacing check in `backtest` and `LiveSignal.update`, and the W0908 warning.

### 5.2 IR

- **`tf`**: args `(x, t, start, end)`; `start`/`end` are the hidden calendar inputs, or constant NaN for UTC timeframes, where the kernel computes them from *t*. Params: `kind` (first, last, max, min, sum, count, closed, fresh, start, end), `mode` (0 completed, 1 partial), `period` and `origin` in µs (0 for calendar timeframes), `bar` in µs, and `session` (0/1). A ticked input keeps its tick, as `rolling_max` does.
- **`on <node>`** at the end of a stateful node's line: the node steps only on rows where `<node>` is true (non-zero, not NaN). Scan bodies inherit their scan's gate. The parser checks that the gate is defined before the node and is a `tf … closed` node.
- `ohlc` is four `tf` nodes, not a multi-output node, so nothing else changes.
- The version: the next free one at merge (D9), with `vN_future` moving up one. `derived tf_start <spec> <tz> <session> <input>` / `tf_end` lines for calendar timeframes, refused by Rust's loader with `NeedsPython` (0006 D3).
- **Fingerprint:** unchanged for programs without `tf`. The `on` modifier is part of the node line, so it is fingerprinted.

### 5.3 Rust (`kernels.rs`, `stream.rs`, `batch.rs`, `panel.rs`, `ir.rs`)

- A `Tf` kernel in `kernels.rs`, line by line from Python, with fixed state (D10). Under the module's lints, it has no `unwrap` or `panic`.
- **Gating:** `Node` gets an `Option<usize>` gate. `stream::run_range` skips a gated node's `step` when the gate is false, leaving its value in `vals`. That is the hold, at the cost of a branch. `batch::eval_node` gathers the gated rows, runs the kernel and scatters with forward fill, reusing `panel.rs`'s per-lane gather. Panels need nothing more: each lane's gated nodes follow the lane's own rows.
- **Snapshots:** each `Tf` kernel writes its state, and a gated node's held value is written with the node's state. If LUC-42 lands first, this is a new kernel tag under the same snapshot version (new kernels only add tags).
- The no-allocation test, the shared valid-program generator and the fuzz targets learn `tf` and gates.

## 6. Testing

- **The guarantees, extended.** The random program generator draws timeframes (UTC fixed periods, days and weeks; local days, hours, weeks, months and sessions in random zones), accessors (completed and partial), stateful ops on timeframe clocks with and without `on=`, and mixes. The random data gains a `bar` length with regular timestamps, then random gaps (single bars, the last bar of a bucket, whole buckets, weekends), duplicated values, NaNs, a start in the middle of a bucket, and stretches around DST transitions. On every program:
  - **Rust == Python**, bit for bit;
  - **batch == live:** `Stream` and `PanelStream` fed one row or cross-section at a time, Python's row schedule, and `live.warmup` then `update`;
  - **causality:** changing any value after *t*, deleting or inserting rows after *t*, or moving later timestamps leaves every output at or before *t* unchanged; and **prefix equality:** the backtest of rows `[0, k]` equals the first `k + 1` outputs of the full backtest, for random *k*. The prefix test is the one that catches a batch path built the pandas way.
- **An independent oracle (pandas).** For each aggregation: group rows by bucket (computed by `pandas` and `zoneinfo`, not `clock.py`), aggregate (`first`, `last`, `max`, `min`, `sum(min_count=1)`, `count`), drop the first bucket if the data starts inside it, then `merge_asof` each row's end `t + bar` onto the buckets' ends. Bit for bit, except `sum` to 1e-12 relative (pandas adds in its own order), and bit for bit against a lane-order Neumaier oracle as 0004 §8 does. Stateful ops on a timeframe are checked against the same op run in pandas on the bucket series, then joined the same way.
- **Calendars:** local buckets against `DatetimeIndex.tz_convert(...).floor/normalize` in the 20 zones of 0003's tests, densely around both DST transitions (Lord Howe's 30-minute shift, southern-hemisphere zones), weeks across year ends, months of 28 to 31 days, sessions with early closes and with pre- and post-market rows. The vectorised and per-tick `tf_start` / `tf_end` agree bit for bit.
- **Hand cases:** the 23:45 bar closes the day and its order fills at 00:00; a missing 23:45 bar closes the day on the 00:00 row without counting it; a stream starting at 00:00 counts its first day and one starting at 00:15 doesn't; a weekend makes no daily bar for exchange data; an all-NaN day closes with NaN; straddling bars warn; `bar=` too long is rejected.
- **Compatibility:** every golden file runs unchanged; for random programs without timeframes, the saved text, fingerprint and outputs are identical before and after (a fixture saved with the old code). New goldens, generated once and never regenerated: `vN_timeframes.golden` (UTC days and weeks, gaps, a mid-day start, stateful ops on the daily clock, partial accessors, a ticked price) and `vN_timeframes.panel-golden` (lanes listing mid-day, a lane missing a closing row, `fresh`).
- **Diagnostics:** each row of §3.7.
- **Planted bugs,** each caught and then reverted (Rust behind `cfg(test)` as in 0004 §9, Python by patching). The prototype planted the first four in a reference kernel. All four are causal, and the prefix test can't see them; the oracle caught each:
  - **an off-by-one close** (`t + bar > end`, one bar late): the oracle;
  - **the developing bar emitted as the completed one:** the oracle;
  - **no gap rule** (a bucket whose last bar is missing is dropped): the oracle;
  - **the first partial bucket counted:** the oracle, on data starting mid-day;
  - **a batch path that resamples and forward-fills** (the 00:00 bug, in the column schedule only): prefix equality (198 of 200 random prefixes differed in the prototype) and batch == live;
  - **a gated node stepping on every row:** the oracle for stateful ops, and Rust == Python;
  - **DST with a fixed offset:** the calendar tests;
  - **a held value left out of a snapshot:** the snapshot split-point test (0006 §6).

## 7. Validation: a daily trend filter on 15-minute BTC

**In the TradingView study** (`case-studies/tradingview-strategies/`), a new section on the 15-minute BTC/USDT data:

1. **The filter alone:** long when the last completed day's close is above its 20-day SMA, from the next 15-minute open. Three versions: the correct one (`timeframe`), the same filter one bar late (pandas `shift(1)` before the join), and the naive join (pandas `resample("1D").last()` reindexed with `ffill`). Sharpe with its 95% interval, return, entries, exposure, with and without the study's 0.04% commission.
2. **ATR Trend and UT Bot with the daily filter** on long entries, correct against naive, with the random-entry control. This shows how much a published "trend-filtered" variant gains from the bias alone.

**The prototype's numbers** (BTC/USDT 15m from Binance's archive, 1 January 2023 to 31 December 2025, 105,211 bars; plain pandas and a reference kernel, open-to-open returns, Sharpe from daily equity):

| Version | Sharpe (95% CI) | Return | Sharpe at 0.04%/side | Entries | In market |
|---|---|---:|---:|---:|---:|
| Buy and hold | +1.43 (+0.30 to +2.56) | +431% | +1.43 | 1 | 100% |
| **Correct (this design)** | **+0.81** (−0.32 to +1.94) | **+90%** | +0.76 | 66 | 54% |
| Correct, one bar late | +0.72 (−0.41 to +1.86) | +74% | +0.67 | 66 | 54% |
| **Naive pandas join** | **+4.59** (+3.45 to +5.74) | **+8,635%** | +4.55 | 66 | 54% |

The naive filter differs from the correct one on only 12% of days, the days the trend flips, but on those days it acts at 00:00 on the close of the day just starting. That turns a filter that loses to buy-and-hold into a Sharpe of 4.6 with an interval far from zero. The correct and one-bar-late versions differ on 0.13% of rows, all at 23:45, which is D3's choice.

- **The case study's report** gets these rows from Weir's engines, with the naive version computed in pandas and labelled as the bug. Its README explains the 00:00 label.
- **A test** on synthetic data: the correct filter from `timeframe` equals the pandas oracle bit for bit; the naive join differs and fails the prefix test.
- **Real data:** the Binance archive is public, and the prototype fetched it from this environment. The study's existing fetch script covers it.

## 8. Phases

Each phase is a PR that leaves main green.

1. **Python reference, UTC timeframes:** `timeframe`, the accessors, clocks, `on=`, gating in both Python schedules, W0211–W0213, the spacing check, the oracle, causality and prefix tests, and Python's planted bugs. `engine="auto"` routes `tf` programs to Python, as 0004 phase 2 did with `cs_*`.
2. **Calendar timeframes:** `tz` buckets, weeks, months and sessions in `clock.py`, W0908, and the DST and calendar tests.
3. **Rust and the IR:** the `Tf` kernel, gates in `stream.rs` / `batch.rs` / `panel.rs`, the IR version (numbered at merge), goldens, the compatibility fixture, Rust == Python and batch == live, no-allocation and fuzz generators, Rust's planted bugs. `engine="auto"` sends them to Rust. UTC timeframe programs save for Rust.
4. **Panels and partial bars:** `fresh`, panel tests and goldens, `partial` accessors with W0213, strategy and portfolio examples, README.
5. **Validation:** §7 in the TradingView study, with the real-data run.

## 9. The prototype (not committed)

Two throwaway scripts, about 300 lines in all, kept outside the repository:

- **A reference kernel** of §3.3 in plain Python, for UTC fixed periods (computed with `fmod`) and for calendar buckets given as `start`/`end` inputs.
- **Against the pandas oracle** of §6 (group, aggregate, drop a partial first bucket, `merge_asof` on `t + bar`), it matched bit for bit, `sum` to 1e-12, on: Binance BTC/USDT 15m for 2023–2025 (105,211 bars) with 1% NaN values, for `first`, `last`, `max`, `min` and `sum`; the same with 3% of bars removed at random; the same starting at 09:15 on the first day; and synthetic hourly bars in New York days from March to November 2024 (23-, 24- and 25-hour days) with 5% of bars removed.
- **Causality:** 200 random prefixes and 50 runs with the future's values changed and 30% of its rows dropped. No output at or before the cut changed.
- **Planted bugs:** the four kernel bugs in §6 were each caught by the oracle and none by the causality test, which is why the test plan needs both. The pandas resample-and-ffill path failed 198 of 200 prefixes and differed from the stepped kernel on 99% of rows.
- **The bias study** of §7.

## 10. Out of scope

- **Inputs at their own times** (D1's alternative): a second stream joined as-of, for higher bars that aren't aggregates of the base bars (settlement prices, auctions, fundamentals, economic releases). It needs an availability time per value and an Assembler-style rule for live; a design of its own.
- **Instruments at different native timeframes in one panel** (an hourly and a daily instrument): each lane would need its own `bar`. With per-lane `bar` this design extends to it, but 0004 D3 still requires one clock per cross-section.
- **Exchange calendars** (holidays, early closes): a session closes on the next row after an early close (§3.2). An optional calendar of session ends, fed as data like `_delist`, is the natural extension.
- **Tick and order-book data:** `bar=` assumes bars. On ticks, D3's fallback (close on the first tick at or after the end) still works, but nothing here is tested on ticks.
- **Multi-day periods** (`"3D"`), **quarters and years**, and **custom origins** (W0212).
- **Partial bars combined with history** ("a 20-day SMA that includes today's developing close"). It is expressible by hand from `rolling_sum(d_close, 19)` and `day.partial.last(close)`, and could become a helper later.
- **A lint for daily columns joined in pandas:** Weir can't see how an input was built. The README documents the bug instead.
