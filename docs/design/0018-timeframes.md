# Design: higher timeframes inside a signal (LUC-59)

Status: **approved** (LUC-59, 5 December 2026), D1–D12 as proposed, with the straddling-bar warning numbered W0909 (W0908 is design 0017's). **Phase 1 is built** (LUC-63): `"24/7"` UTC timeframes in the Python reference engine; see §11 for what was decided while building it. **Phase 2 is built** (LUC-66): calendars (`"24/7"` in any zone, `"FX"`, exchange calendars, `Calendar` objects, months), still on the Python engine only; see §12. **Phase 3 is built** (LUC-72): the Rust engine and IR 12, calendar tables included; see §13. **Phase 4 is built** (LUC-74): `fresh` on panels, IR 13; see §14. **Phase 5 is built** (LUC-75): §7's validation in the TradingView study, on real data in three markets; see §15. Every phase is built. The owner's answers to three questions are folded in: every market is covered (24/7 crypto, stocks on exchange hours, futures and FX on near-24-hour sessions), a 24/7 market's daily bar closes at 00:00 UTC, and the developing bar is a separate, explicitly named operator. A throwaway prototype (§9, not committed) checked the closing rule against pandas on crypto, New York days and futures-style sessions, and measured the bias on real data.

## 1. Problem

Many strategies mix timeframes: a 15-minute entry filtered by the daily trend, a weekly volatility estimate sizing an hourly signal, the previous session's high as a breakout level. Mixing timeframes is also the classic way a backtest cheats, in two ways:

- **A higher bar is used before it has closed.** In pandas, `df.close.resample("1D").last()` labels each day by its start, 00:00. Reindexed onto 15-minute rows and forward-filled, day D's close then appears on the 00:00 row of day D, a whole day before it is known. Charting platforms have the live twin of this bug: a higher-timeframe request returns completed bars on historical bars and the developing bar on real-time bars, so the chart "repaints" and the backtest never matches live.
- **Labels are read as availability.** A daily bar labelled 00:00 holds the whole day. Treating the label as the moment the value is known is the same bug at the join. On exchange data the label is often worse: a futures session labelled Monday opened on Sunday evening.

Weir can't express either safely today:

- **No case study mixes timeframes.** The crypto studies run on daily klines throughout. The TradingView study runs ATR Trend and UT Bot on 15-minute BTC with no daily feature. TASC uses clock rules (`session_open`, `weekday`), not daily values.
- **Yesterday's close can be built by hand** (`ffill(where(local_date(t) != lag(local_date(t), 1), lag(close, 1), NAN))`), but anything with state on the daily series can't. `rolling_mean` over that column counts 15-minute rows, so `rolling_mean(…, 20 * 96)` is a time-weighted average, not a 20-day SMA, and it breaks on gaps, DST days, holidays and exchange hours.
- **The usual workaround is a column precomputed in pandas** and passed as an input, which is exactly where the 00:00 bug lives, outside every check Weir has.

**Goal:** a way to write higher-timeframe values inside a signal so that the mistake can't be written, in every market: 24/7 crypto, stocks with exchange hours (sessions, holidays, half days, overnight gaps), and futures and FX (near-24-hour sessions with a daily break and a weekly close). A higher bar becomes visible only once it has closed, on the same tick in the backtest as in live. Every guarantee holds and is tested: **backtest == live bit for bit**, **Rust == Python**, **no lookahead**, **no allocation or panic on the tick path** (0006 D6), and **old saved programs keep their exact outputs** (0006 D2).

### 1.1 Conventions this builds on

- **A row's timestamp is its bar's start** (0003): integer µs in an `f64`. Binance klines and Yahoo's intraday bars are labelled this way. `session_close(t, "16:00", tz, bar="1h")` already relies on it: a bar ends at `t + bar`.
- **A row's outputs are computed at its bar's close**, at `t + bar`, from that row and earlier ones. Orders decided then fill at the next bar's open (0014 §4), and market-on-close exits may read only the clock, the open and earlier bars (W0106).
- **Sessions come from the clock, never from the next row** (0003 D4, W0105). This design applies the same rule to higher bars.
- **The engines stay timezone-free** (0003 D3, 0006 D3). Time zones and calendars are resolved in Python.
- **A panel lane steps only on its own rows** (0004 D2). Higher timeframes reuse that idea: a node steps only on the rows where its clock ticks.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | The model | **An operator that aggregates the base stream inside the program.** `day = timeframe("1D", bar="15min")` declares a timeframe. `day.last(close)`, `day.max(high)`, `day.first(open)`, `day.sum(volume)` return the last completed day's value, held on every base row until the next day completes. A new kernel steps once per base row with fixed-size state (an accumulator and the last completed value), so the tick path doesn't allocate. Live needs nothing new: the same bars go into `update`. The IR gains one op family and a gate (D10). | (a) **A second input stream at its own timeframe, joined as-of.** Live then needs two feeds and a rule for when the daily bar for D counts as arrived relative to the 15-minute bars of D+1: an Assembler-style completeness problem (0004 D6) whose answer depends on arrival times, which the engine never sees. The backtest needs the daily file's label convention, which is the bug itself. It also needs a second clock in the IR, the FFI and `live.log`. (b) **Both:** the joined stream is useful when the higher bar isn't an aggregate of the base bars (an official settlement price, a closing auction, a fundamentals series), but that is a different feature, "inputs at their own times", with its own design (§10). |
| D2 | Buckets and labels | **A base bar belongs to the bucket that contains its start. A bucket is `[start, end)`, closed on the left,** as pandas' `resample(label="left", closed="left")`. Its label is its `start` instant, and for a calendar its **trading date** (`day.date`) too, which for futures and FX is the date the session ends, as the exchanges label it. Neither is the moment the value is known: that is D4. Bars outside every bucket (a daily break, a weekend, a holiday, pre-market hours when only regular hours are wanted) belong to no bar, but they still move the clock. | (a) **Close labels** (`label="right"`): the day's bar would carry D+1 00:00, which reads like "known at midnight". That is right for a 24/7 market and wrong for a session that ends at 16:00, so no single label can answer "when is it known". D4 answers that directly. (b) **Calendar-date labels for futures** (Sunday's evening session labelled Sunday): differs from the exchange's trade date, which the settlement data and every futures vendor use. |
| D3 | Markets and calendars | **Every timeframe has a calendar, which defines its buckets.** The default is **`"24/7"` in UTC**: days close at **00:00 UTC** (Binance's daily candle and the case-study data), weeks on Monday 00:00 UTC. Fixed periods and UTC days and weeks are computed in the engine (`fmod`), so they need no calendar data. Any other calendar is a `Calendar` object in Python, with a time zone, regular sessions per weekday (which may cross midnight, with breaks), holidays, early closes and late opens. Weir ships `"24/7"` (any `tz=`) and **`"FX"`** (Sunday 17:00 to Friday 17:00 New York time, rolling at 17:00). Exchange calendars come from the optional `exchange_calendars` package through an adapter: `"XNYS"` for NYSE (09:30–16:00, holidays, 13:00 half days), `"CMES"` for CME Globex (17:00 to 16:00 Chicago time, trade date = the day the session ends), and so on. `Calendar.session(tz, "09:30", "16:00")` is a quick one without holidays. **A calendar compiles into a table of bucket bounds in UTC µs** over a stated date range, stored in the program. Both engines look rows up in the same table, so they stay timezone-free and agree bit for bit, and Rust can run stocks and futures. | (a) **Hidden calendar inputs computed per row by `clock.py`** (how `weekday(t, tz)` works today): Rust would refuse every non-UTC timeframe (W0501, 0006 D3), so stocks, futures and FX couldn't run from Rust. (b) **A timezone and holiday database in the engine:** reverses 0003 D3, and holiday rules change every year. (c) **Weir maintains its own holiday tables:** a maintenance burden `exchange_calendars` already carries for about 50 exchanges, and the core package stays dependency-free (`pip install weir-signals[calendars]`). (d) **Sessions without holidays only** (the earlier draft): a half day then closes on the next morning's first bar, and a week with a Friday holiday closes on Sunday evening. Correct, but late, and the owner wants exchange calendars. |
| D4 | When a higher bar counts as closed | **On the first base row whose end reaches the bucket's end: `t + bar >= end`.** With no gaps this is the bucket's last base bar. A UTC daily value is in the outputs of the 23:45 bar, computed at 00:00, so an order decided then fills at the 00:00 open. An NYSE half day closes on the bar ending at 13:00, because the calendar says the session ends then. A CME day closes on the bar ending at 16:00 Chicago time, and its week on Friday's. Live knows it from the bar's own timestamp and the calendar, without waiting for the next row, as `session_close` does. If that bar is missing (a gap, a halt, an unscheduled early close), the same inequality holds on the next row that arrives, and the bucket closes there, before that row is added to the new bucket. One rule covers both cases. `bar=` is required, because the bar length is a property of the data that neither the program nor live can infer without reading ahead. | (a) **On the first base bar after the bucket:** always one bar late, and for a session it is the next morning. On 24/7 data in the prototype this was 0.13% of rows (all at 23:45) and a Sharpe of +0.72 against +0.81. *(Note added in phase 5: the prototype's figures were computed one bar early. Timed as orders fill, this rule gives +0.72 and one bar late +0.73; see §15.)* (b) **On a clock time, by a timer:** the engine is driven by ticks. A timer `update` with no data would make outputs depend on when the timer fired, which the backtest can't replay. (c) **Inferring `bar` from the data:** the median spacing of a whole file is a full-sample statistic (W0102's family), and live doesn't have it at the first tick. |
| D5 | The first partial bucket, gaps, NaN | **The first bucket counts only if the stream's first row starts exactly at the bucket's start; otherwise it is dropped,** because a day seen from 13:00 has the wrong high. Live, `warmup` and a restored snapshot see the same first row, so they agree. **A bucket with no rows makes no bar:** a holiday the calendar doesn't know, or an outage, simply has no daily bar, and a 20-day SMA counts 20 days that have bars, like a lane counting its own rows (0004 D2). **NaN values are skipped** as pandas does (`first`/`last` are the first/last non-NaN, `max`/`min`/`sum` ignore NaN); a bucket with rows but no non-NaN value closes with NaN. `sum` of nothing is NaN, not 0 (pandas' `min_count=1`). | (a) **Always drop the first bucket:** loses the first day of every aligned file for no benefit. (b) **Emit missing buckets as NaN:** a 20-day SMA would turn NaN for 20 days after every outage. (c) **`sum` of nothing = 0** (pandas' default): turns a missing day into a day of zero volume. |
| D6 | What the signal sees: completed bars, and "so far" | **Completed bars only, by default, the same way in backtest and live.** The developing bar has its own, explicitly named operator: **`day.so_far`**, with the same accessors (`day.so_far.max(high)` is "today's high so far, including this bar"). It is a separate op with its own IR mode, never a switch that depends on the schedule, so it is identical in backtest and live, and causal by construction: each row's value is computed from rows up to it. It is marked wherever it can be confused with a completed bar: `explain()` prints `so_far[1D]`, it runs on the base clock, and the compiler refuses it where a completed bar is meant, as the input of a stateful op on the higher clock (**W0213**). Its value is NaN in the partial first bucket and outside every bucket. On a row that closes the bucket it equals the completed value. | (a) **No developing bars at all:** "today's open" and "today's high so far" are common, legitimate features (opening ranges, breakouts, the gap from yesterday's close), and users would rebuild them with `scan` and `local_date`. (b) **A `developing=True` flag on the normal accessors:** one keyword away from the completed bar, which makes the mix-up easy to write and hard to see in review. (c) **Developing bars live, completed bars in backtests** (what repainting charts do): the bug this design exists to prevent. |
| D7 | Composition: indicators on a higher timeframe | **Every value has a clock, inferred.** `day.last(close)` ticks once per completed day. A stateful op (`lag`, `rolling_*`, `ema`, `scan`, `bars_since`, time windows) whose inputs all tick on `day` steps only when `day` ticks, so `rolling_mean(day.last(close), 20)` is a 20-day SMA and `lag(day.last(close), 1)` is the day before yesterday's close. Between ticks its value is held. Stateless ops keep their inputs' common clock. Combining clocks (`close > sma20`) gives the base clock, reading the held value. `on=` overrides the inference: `rolling_mean(x, 20, on=day)`, `on="bar"`. A stateful op whose inputs mix a timeframe with other clocks and has no `on=` is a compile error (**W0211**), because "20 of what?" has no safe default. | (a) **Everything steps on the base clock, with `day.rolling_mean(x, 20)` methods for daily indicators:** every indicator would need a second spelling, `scan` couldn't be used on daily values, and a plain `rolling_mean(day.last(close), 20)` would silently be a 20-row mean of a held value. (b) **No inference, `on=` always required:** safe but noisy, and the inferred clock is what users mean in every example we found. |
| D8 | Panels and `cs_*` | **Each lane has its own higher-timeframe state and steps on its own rows** (0004 D2). Bucket bounds are absolute, so lanes present on the closing row close together. A lane missing that row closes at its next row (D4). `cs_*` ops run on the base clock over the held values. **`day.fresh`** is true where a lane's latest completed bucket is the latest one that has ended by the row's end, so `cs_rank(day.last(mom), among=day.fresh)` never ranks yesterday against the day before. A panel shares one calendar per timeframe; instruments on different exchanges each need their own timeframe. | Close a lane's bucket on another lane's row: a lane's values would depend on other instruments' clocks, which 0004 D2 rejected for the same reason. |
| D9 | Strategies and brokers | **Nothing changes: orders still fill on the base timeframe.** A daily filter computed on the 23:45 bar gates an order that fills at the 00:00 open. On a stock, one computed on the 15:00–16:00 bar gates an order that fills at the next session's open. `exit_on_close=` that reads a daily value is checked by W0106 as today: on the closing row `day.last(close)` depends on that row's close, so it is refused there, which is correct. A portfolio (0015) rebalances daily with `rebalance=day.closed`. | A broker on the higher timeframe: no use case needs fills on daily bars inside a 15-minute strategy, and it would be a second fill model. |
| D10 | IR and compatibility | **A new IR version, the next free one at merge: 11 if 0015's IR 9 (`portfolio`) and 0016's reserved IR 10 land first.** It is cumulative. It adds one op, `tf`, one node modifier, `on <node>` (a gated stateful node), and `calendar` tables (D3). A program is written at this version only if it uses a timeframe; every other program keeps its version, text, fingerprint and outputs. No existing op changes. **Every timeframe saves for Rust**, because calendars arrive as tables, not as derived inputs. The table is part of the fingerprint, so a program with a revised calendar is a different program. A row outside the table's date range is an error in both engines (a backtest raises naming the row; live returns a `TickError` before touching state), never a silent fallback. | (a) **No version bump** (an older engine refuses the unknown op anyway): the error would be a parse error naming `tf`, not 0006 D2's "upgrade" message. (b) **Calendar rules in the IR** (weekly session times plus exceptions) instead of tables: smaller files, but the engine would have to expand local times into instants, which needs the timezone database D3 keeps out. |
| D11 | Snapshots and the tick path | **All state is fixed-size:** the current bucket's start and end, the table cursor, the accumulator and its Neumaier compensation (for `sum`), a count, the first-bucket flag, and the last completed value with its bounds and date. A gated node's held output is part of its state, so 0006's snapshots (LUC-42) write it. The table is part of the program, not the state, and it is built at load time. The tick path finds a row's bucket with a cursor that only moves forward (amortised O(1)); the first row of a stream uses a binary search. The gate is one comparison per row. No allocation, no panic: `fmod`, comparisons on exact integers in `f64`, and bounds-checked indexing. | Keep a history of completed bars (a ring of daily values) to serve any later indicator: needs a capacity, and the gated stateful ops already hold exactly the history each indicator needs. |
| D12 | Validation | **A daily trend filter in every market family:** on the TradingView study's 15-minute BTC (24/7), its SPY 1-hour data (NYSE) and its NQ 1-hour data (CME). Each is compared against the naive pandas join, in the study's report and as a test on synthetic data (§7). The prototype's BTC numbers: the naive version has a Sharpe of +4.59 and +8,635% over three years; the correct one +0.81 and +90%, below buy-and-hold (+1.43). *(Note added in phase 5: these were computed one bar early. Timed as orders fill, the naive version is +4.54 and +8,362%, and the correct one +0.72 and +73.9%; see §15.)* | Crypto only: it shows the size of the bias but never exercises holidays, half days or sessions crossing midnight, where the label and close times differ most. |

## 3. Semantics

### 3.1 Declaring a timeframe

```python
timeframe(spec, *, bar, calendar="24/7", tz="UTC", hours="regular", t=None)
```

- **`spec`**: a duration that divides a day evenly (`"1min"` to `"12h"`), `"1D"`, `"1W"` or `"month"`. Multi-day durations (`"3D"`) are refused in v1 (**W0212**): they need an origin that pandas, exchanges and charting tools all choose differently.
- **`bar`**: the base bar length, as in `session_close`. The spec must be longer than `bar`, and on `"24/7"` a fixed spec must be a whole multiple of it (W0212). `bar` is a declaration about the data. A row whose bar straddles a bucket boundary (`t < end < t + bar`, e.g. 1-hour bars on a half-hour time zone, or hourly bars at :00 on a 09:30 session) belongs to the bucket of its start and closes it. Backtests warn about such rows once (**W0909**, runtime).
- **`calendar`**: `"24/7"` (the default), `"FX"`, an exchange code resolved through `exchange_calendars` (`"XNYS"`, `"CMES"`, `"XLON"`, …), or a `Calendar` object. **`tz`** applies to `"24/7"` only, e.g. days at New York midnight. Exchange calendars carry their own zone.
- **`hours`**: `"regular"` (the default) or `"extended"`, for calendars that define both. Bars outside the chosen hours belong to no bucket.
- **`t`**: the signal's `Time` input, optional when it has exactly one (W0207's rule, as for time windows).
- **The table's range** is the calendar's own (an `exchange_calendars` calendar has a start and an end), or `Calendar(..., start=, end=)`. Live past the end needs a program saved with a newer calendar (D10).
- Two `timeframe` calls with equal arguments are the same clock.

### 3.2 Buckets exactly

| Calendar and spec | Buckets | Where computed |
|---|---|---|
| `"24/7"` UTC, fixed *p* | `[t − r, t − r + p)`, with `r = fmod(t, p)`, plus *p* if `r < 0` (times before 1970) | engine |
| `"24/7"` UTC, `"1D"` | 00:00 to 00:00 UTC (Binance's daily candle) | engine |
| `"24/7"` UTC, `"1W"` | Monday 00:00 UTC to the next (origin 1970-01-05, a Monday) | engine |
| `"24/7"` with `tz`, `"month"` | local wall-clock buckets: local hours, days, ISO weeks, months | table |
| exchange or FX, `"1D"` | one bucket per session: `[open, close)` from the calendar, with its trading date. A session with a break is one bucket, and its break has no rows | table |
| exchange or FX, fixed *p* | sub-buckets of each session aligned to the open (09:30, 10:30, …), the last one cut at the close (15:30–16:00, or 12:30–13:00 on a half day) | table |
| exchange or FX, `"1W"` / `"month"` | the sessions whose trading dates fall in one ISO week / month: from the first session's open to the last session's close | table |

Examples:

- **NYSE:** `"1D"` is 09:30 to 16:00 New York time, or 09:30 to 13:00 on a half day. A holiday has no bucket, and 16:00 to 09:30 has no rows in regular hours. With `hours="extended"`, the calendar's pre- and post-market are inside.
- **CME Globex:** the trading date Monday is Sunday 17:00 to Monday 16:00 Chicago time, and 16:00 to 17:00 is the daily break. The week runs from Sunday 17:00 to Friday 16:00 (Thursday's close if Friday is a holiday). A holiday session that the exchange folds into the next trading date is one bucket, because that is what the calendar says.
- **FX:** a day is 17:00 to 17:00 New York time, labelled by the date it ends. The week runs from Sunday 17:00 to Friday 17:00.
- **Crypto:** 00:00 to 00:00 UTC; with `tz="America/New_York"`, New York midnight to midnight (23-, 24- or 25-hour days).

Details:

- **Exactness.** Every timestamp, period and table entry is a whole number of µs below 2^53, so `fmod` (exact in IEEE 754), the subtraction and the comparisons are exact and identical in both engines. A division (`floor(t / p)`) is not used: it can round across a boundary.
- **DST** is resolved when the table is built, with `zoneinfo` (0003 D3). Local days are 23, 24 or 25 hours long. A local 4-hour bucket that contains the repeated hour is 5 hours long, and one that contains the skipped hour is 3 hours long. A local 1-hour bucket for the skipped hour doesn't exist. A session time that doesn't exist on a date is the first instant after the gap (`fold=0`).
- **Calendars are data, and revisions matter.** A table built today includes unscheduled closures announced after the fact (a storm, a national day of mourning). Where the market simply didn't trade, nothing changes: there are no rows. An unscheduled early close is different. Live closes that day on the next morning's first bar (D4's fallback), but a backtest with the revised table closes it on the halt's last bar. That is a small piece of hindsight. It is documented, and `backtest(live.log)` always uses the program that ran live, whose fingerprint includes its table, so replays stay exact.
- **Vendor daily bars differ.** A session's `last(close)` is the last base bar's close, not the exchange's official close or settlement price. Those are "inputs at their own times" (§10).

### 3.3 One base row, exactly

For each `tf` node, on each row *t* (in both schedules):

1. **Bucket.** Find the bucket containing *t*: by `fmod`, or by moving the table cursor forward past buckets with `end <= t`. A row in no bucket (a break, a weekend, out of hours) has none. On the stream's first row, set `partial_first = (t != start)`.
2. **Finish a bucket whose last bar never came.** If a bucket is open and `t >= its end`, finish it (step 5) before anything else, so the new row doesn't count in it.
3. **Open.** If no bucket is open and the row has one, open it with an empty accumulator. Rows in no bucket skip steps 3 and 4.
4. **Accumulate** the row's value, skipping NaN (D5).
5. **The clock rule.** If a bucket is open and `t + bar >= its end`, finish it. **Finish:** unless it is the partial first bucket, the completed value becomes the accumulator (NaN if it holds nothing), with its `start`, `end` and `date`; then close the bucket.
6. **Output.** A completed accessor outputs the completed value (NaN before the first). A `so_far` accessor outputs the accumulator of the bucket this row belongs to: the open bucket's, or the one this row just finished at step 5 (equal to the completed value). It outputs NaN in the partial first bucket and for a row in no bucket.

`day.closed` is true on rows where step 2 or step 5 finished a counted bucket. `day.start`, `day.end` and `day.date` describe the last completed bucket.

The single condition behind steps 2 and 5 gives a rule that can be checked without the engine: **row *t* sees the latest counted bucket with `end <= t + bar`.** That is how the oracle in §6 is built (group by bucket, then `merge_asof` on `t + bar`). The prototype's kernel matched it on 105,211 real BTC bars, on New York days across DST, and on CME-style sessions with a holiday and a half day.

### 3.4 Aggregations

| Accessor | Value | Unit |
|---|---|---|
| `first`, `last` | first / last non-NaN value | the input's |
| `max`, `min` | over non-NaN values; a ticked price stays ticked | the input's |
| `sum` | Neumaier sum in row order, as the count windows do; NaN if no value | the input's |
| `count` | number of non-NaN values | `Ratio` |
| `ohlc(open, high, low, close)` | the four above, as a dict | prices |
| `closed`, `fresh` | Bool (§3.3, D8) | `Bool` |
| `start`, `end` | the completed bucket's bounds | `Time` |
| `date` | its trading date (days since the epoch, like `local_date`) | `Ratio` |

`day.so_far` has the same value accessors (`first` to `ohlc`). `mean`, `vwap` and the like are compositions (`day.sum(px * vol) / day.sum(vol)`), and they tick on `day`. Where `px` can be missing on a bar that has a volume, write `day.sum(where(isnan(px), float("nan"), vol))` in the denominator, or that volume is counted without its price.

### 3.5 Clocks

- Each value has a clock: **`bar`** (the base rows) or a timeframe. Inputs, calendar fields, `day.closed`, `day.fresh` and every `so_far` accessor are on `bar`. Completed accessors, `day.start`, `day.end` and `day.date` are on `day`. Constants adopt any clock.
- **Stateless ops:** if every clocked argument is on `day`, the result is on `day`; otherwise on `bar`.
- **Stateful ops:** they step on `on=` if given, else on their arguments' common clock. Mixing a timeframe with `bar` or another timeframe without `on=` is W0211. On a timeframe they step on the rows where it ticks (`day.closed`), reading their arguments there, and hold their output between ticks. Their result is on that clock.
- **`scan`:** its clock is the common clock of its captures, by the same rule. Its body steps on it.
- **Time windows on a timeframe** (`rolling_mean(d, "30D")`) read `day.start` as their timestamps, so the window spans days by label, not by the irregular times of the closing rows.
- **A `so_far` value into a stateful op on a timeframe** (with `on=day`, or mixed into one that is) is W0213. On a closing row the `so_far` value equals the completed one, but after a gap it is already the new bucket's, so the op would read the wrong bar.
- `explain()` prints each node's clock, e.g. `rolling_mean[1D](…)` and `so_far[1D].max(high)`.

### 3.6 Why this can't look ahead

Every `tf` value at row *t* is a function of rows up to *t*, computed by stepping through them in order. The bucket of row *t* depends on *t* and the calendar, which is fixed before the data starts. A gated node reads values that are themselves causal. So the 00:00 bug can't be written: the 00:00 row has not seen the rest of day D, and no accessor can give it the day's close. The `so_far` accessors are causal by the same argument; what they can't do is pass for a completed bar (D6).

Two ways to look ahead remain, both about declaring the data:

- **A `bar=` longer than the real bars** makes the clock rule fire early, by up to one base bar. In a program with a timeframe, `backtest` therefore checks that no two consecutive rows are closer than `bar` and raises otherwise; live checks each update against the previous one.
- **A calendar revised after the fact** (§3.2): bounded to unscheduled early closes, and documented.

Bars labelled by their close instead of their start can't create lookahead (rows still arrive in order); they move one base bar into the wrong bucket, and the README says to shift them.

### 3.7 Mistakes and what happens

| Pattern | Result |
|---|---|
| `day.last(close)` used on any row | the last *completed* day; NaN before the first |
| `rolling_mean(day.last(close), 20)` | a 20-day SMA, stepping on daily closes |
| `rolling_mean(close, 20)` next to it | 20 base bars, as today |
| `rolling_mean(day.last(close) - close, 20)` | **W0211**: mixed clocks; the hint offers `on=day` and `on="bar"` |
| `day.so_far.max(high)` | today's high so far, including this bar: causal, explicit |
| `rolling_mean(day.so_far.last(close), 20, on=day)` | **W0213**, with a hint naming `day.last(close)` |
| `lag(day.last(close), -1)` | W0101, as today |
| `timeframe("3D", bar="15min")`, `timeframe("1h", bar="45min")`, no `bar=` | **W0212** |
| an unknown exchange code, or `exchange_calendars` not installed | **W0212**, naming the code or the extra to install |
| rows closer together than `bar` | `ValueError` in `backtest` naming the row; live rejects the update |
| a row outside the calendar table's range | `ValueError` in `backtest` naming the row; `TickError` live |
| a base bar straddling a bucket boundary | **W0909** runtime warning, once |
| a daily column joined in pandas and passed as an input | outside Weir; the README shows the 00:00 bug and the `timeframe` version |

## 4. API sketch

```python
from weir import signal, strategy, Orders, Time, Price, Ratio, Bool, timeframe, rolling_mean, rolling_std, lag, log, where

@signal
def daily_trend(t: Time, close: Price) -> Bool:
    day = timeframe("1D", bar="15min")                 # 24/7, days close at 00:00 UTC
    d_close = day.last(close)                          # last completed day's close
    return d_close > rolling_mean(d_close, 20)         # 20-day SMA, steps once per day

@strategy(...)
def atr_trend_filtered(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
    up = daily_trend(t, close)                          # a signal inlined, as today
    trend = atr_trend(high, low, close)                 # the case study's 15-minute rule, unchanged
    flip = (trend != lag(trend, 1)) & (trend > 0)
    return Orders(entry=where(flip & up, 1.0, 0.0), stop=..., target=...)   # fills at the next 15m open

@signal
def stock_levels(t: Time, high: Price, close: Price) -> {"or_high": Price, "prev_high": Price, "wk_vol": Ratio}:
    rth = timeframe("1D", calendar="XNYS", bar="5min")         # NYSE sessions: holidays, 13:00 half days
    week = timeframe("1W", calendar="XNYS", bar="5min")        # Monday open to the week's last close
    ret = log(week.last(close) / lag(week.last(close), 1))    # on the weekly clock
    return {
        "or_high": rth.so_far.max(high),              # today's high so far: explicit
        "prev_high": rth.max(high),                   # the last completed session's high
        "wk_vol": rolling_std(ret, 26),               # 26-week volatility
    }

@signal
def nq_gap(t: Time, open: Price, close: Price) -> Ratio:
    day = timeframe("1D", calendar="CMES", bar="1h")         # 17:00-16:00 Chicago, trade-date labels
    return day.so_far.first(open) / day.last(close) - 1       # this session's open vs the last completed session's close

daily_trend.backtest(df)                               # df indexed by bar start, as today
live = daily_trend.live(); live.update(t=ts, close=101.5)   # the 23:45 bar's update returns the new day
```

- **Nothing new in `backtest` or `live`.** The data is the base bars, as today. `backtest` adds the `bar=` spacing check (§3.6).
- **Results:** `day.closed` makes it easy to look at one row per day: `res[res.closed]`.
- **Panels:** the same code, per lane; `among=day.fresh` for cross-sections (D8).
- **Rust:** every timeframe program saves and runs, calendars included (D10). Nothing in the Rust API changes.

## 5. Engine plan

### 5.1 Python (`expr.py`, `compiler.py`, `calendars.py`, `engine_py.py`)

- `timeframe()` returns a `Timeframe` handle (spec, `bar`, calendar, the `Time` input). Its accessors and its `so_far` accessors build `tf` nodes. Each `Expr` gets a `clock` field, set by §3.5's rules when it is built. `on=` is a keyword on every stateful op. W0211, W0212 and W0213 come with `weir explain` texts.
- **A new module, `calendars.py`:**
  - The `Calendar` class (tz, weekly sessions with breaks, holidays, early closes, late opens, `start`/`end`, `hours`).
  - The built-ins `"24/7"` and `"FX"`.
  - `Calendar.session(...)`.
  - The `exchange_calendars` adapter, imported only when used.
  - `table(spec)`: the sorted, non-overlapping `[start, end)` instants and trading dates, built with `zoneinfo`.

  It is the single implementation for both engines, as `clock.py` is for calendar fields.
- `engine_py.py`: a `Tf` kernel (§3.3), and gating in both schedules. **Row schedule:** a gated node steps only when its gate is true, else keeps its value. **Column schedule:** a gated node runs over the rows where its gate is true (gathered, run with the existing column code, scattered back and forward-filled), the gather/scatter that 0004's per-lane nodes use. Both call the same `step`.
- The `bar=` spacing check in `backtest` and `LiveSignal.update`, the range check, and the W0909 warning.

### 5.2 IR

- **`calendar <id> <shapes> <entries>`**: one table per distinct calendar and spec the program reads, after `inputs` (and `lanes 1`) and before `nodes`, numbered from 0 in order of first use (as built in phase 3, §13). A table covers its calendar's **stated range** (an exchange's `exchange_calendars` range, `Calendar.exchange(code, start=, end=)`, or `Calendar`'s, 1970–2099 by default), **compressed losslessly** into runs of evenly spaced buckets (owner's decision, 6 December):
  - `shape <n> <off> <len> ...`: a bucket's in-session parts (§12, "a bucket is a union of in-session parts"), as offsets and lengths in µs from the bucket's start. The first part starts at 0 and the bucket ends where the last part ends; a `"1D"` bucket with a lunch break has two parts, a `"1W"` bucket one per session part. Shapes are numbered in order of first use.
  - `run <n> <start> <step> <date> <dstep> <shape>`: *n* buckets of one shape, bucket *k* from `start + k·step` to that plus the shape's length, with the trading date `date + k·dstep`. A run of one bucket has `step` and `dstep` 0. Exceptions (a holiday week, a half day, the week of a DST change) are short runs of their own.
  - `group <count> <period> <dperiod> <r>`, followed by *r* `run` lines: the block of runs repeated `count` (≥ 2) times, repetition *j* shifted by `j·period` µs and `j·dperiod` days. A week of sessions repeated until the next holiday or offset change is one group.

  The encoder (`calendars.encode`) is greedy and deterministic: maximal runs from the left (a run carried across the yearly pieces, so the result is the same as in one pass), then at each run the group of a block of up to 64 runs that covers the most runs per line, the shortest block on a tie, or the run alone. The same table always gives the same text, and so the same fingerprint, whatever order its pieces were built in or which process built it. Decoding gives `Table.arrays()` and `part_arrays()` bit for bit. One-minute `"FX"` buckets for 1970–2099 (48.8 million) take 1,575 lines (65 kB); 20 years of NYSE sessions 647 lines (26 kB) and of NYSE hours 2,595 lines (96 kB).

  The engine keeps the runs as they are (`Arc<[Run]>` with their shapes and groups, built in O(lines) at load time and shared by every stream and lane) and the `Tf` kernel's cursor walks them: forward only, jumping over whole repetitions and buckets that a gap skips (exact comparisons correct the estimate), with no allocation on the tick path. The parser checks every table. For the cursor: sorted and non-overlapping buckets (within a run, a block, across repetitions and between entries), parts sorted inside their bucket, every instant and date a whole number below 2^53 in magnitude, at every corner of every run and group. For the spelling, the form the encoder writes: shapes distinct, all used and numbered in order of first use, with a gap between two parts (touching parts are one part); every run as long as it goes (no run continues the run before it, in a block, across a repetition or after a group; a run of one bucket is followed by a bucket of another shape); a run of one bucket with steps of 0; a group of at least 2 repetitions that saves lines, is not followed by one more repetition of its block, and whose block is not itself a shorter block repeated at the group's pace (a block of two weeks repeated every two weeks). What it doesn't check is the encoder's choice of block length at each run: a file grouped otherwise describes the same buckets and has another fingerprint, so the guarantee is one text per table *from the encoder*, and one table per text. A malformed table is a parse error naming its line.
- **`tf`**: args `(x, t)`. Params: `kind` (first, last, max, min, sum, count, closed, fresh, start, end, date), `mode` (0 completed, 1 so far), `period` and `origin` in µs (0 with a table), `bar` in µs, and `table` (the id, or −1). A ticked input keeps its tick, as `rolling_max` does.
- **`on <node>`** at the end of a stateful node's line: the node steps only on rows where `<node>` is true (non-zero, not NaN). Scan bodies inherit their scan's gate. The parser checks that the gate is defined before the node and is a `tf … closed` node, and that tables are sorted, non-overlapping and within 2^53.
- `ohlc` is four `tf` nodes, not a multi-output node, so nothing else changes.
- The version: the next free one at merge (D10), with `vN_future` moving up one.
- **Fingerprint:** unchanged for programs without `tf`. Tables and the `on` modifier are fingerprinted.

### 5.3 Rust (`kernels.rs`, `stream.rs`, `batch.rs`, `panel.rs`, `ir.rs`)

- A `Tf` kernel in `kernels.rs`, line by line from Python, with fixed state (D11). Tables are `Arc<[Bucket]>` in the `Program`, shared by every stream and lane, and built at load time; the kernel holds a cursor. Under the module's lints, it has no `unwrap` or `panic`. A row past the table is `TickError::CalendarRange`, checked before any kernel steps, as the timestamp check is (0006 D5).
- **Gating:** `Node` gets an `Option<usize>` gate. `stream::run_range` skips a gated node's `step` when the gate is false, leaving its value in `vals`. That is the hold, at the cost of a branch. `batch::eval_node` gathers the gated rows, runs the kernel and scatters with forward fill, reusing `panel.rs`'s per-lane gather. Panels need nothing more: each lane's gated nodes follow the lane's own rows.
- **Snapshots:** each `Tf` kernel writes its state (the cursor included), and a gated node's held value is written with the node's state. If LUC-42 lands first, this is a new kernel tag under the same snapshot version (new kernels only add tags).
- The no-allocation test, the shared valid-program generator and the fuzz targets learn `tf`, tables and gates. The `from_ir` fuzz target covers malformed tables.

## 6. Testing

- **The guarantees, extended.** The random program generator draws timeframes on random calendars: `"24/7"` in UTC and random zones, `"FX"`, `Calendar.session`, random synthetic exchange calendars (sessions crossing midnight, breaks, holidays, early closes, late opens), and in a slower job the real `XNYS`, `CMES` and `XLON`. It draws accessors (completed and `so_far`), stateful ops on timeframe clocks with and without `on=`, and mixes. The random data gains a `bar` length with regular timestamps inside the calendar's hours, then random gaps (single bars, the last bar of a bucket, whole buckets), out-of-hours rows, duplicated values, NaNs, a start in the middle of a bucket, and stretches around DST transitions. On every program:
  - **Rust == Python**, bit for bit;
  - **batch == live:** `Stream` and `PanelStream` fed one row or cross-section at a time, Python's row schedule, and `live.warmup` then `update`;
  - **causality:** changing any value after *t*, deleting or inserting rows after *t*, or moving later timestamps leaves every output at or before *t* unchanged; and **prefix equality:** the backtest of rows `[0, k]` equals the first `k + 1` outputs of the full backtest, for random *k*. The prefix test is the one that catches a batch path built the pandas way.
- **An independent oracle (pandas).** For each aggregation:
  1. Group rows by bucket, computed by pandas and `zoneinfo` (and `exchange_calendars`' own schedule for real exchanges), not by `calendars.py`.
  2. Aggregate (`first`, `last`, `max`, `min`, `sum(min_count=1)`, `count`).
  3. Drop the first bucket if the data starts inside it.
  4. `merge_asof` each row's end `t + bar` onto the buckets' ends.

  Results match bit for bit, except `sum`, which matches to 1e-12 relative (pandas adds in its own order) and bit for bit against a lane-order Neumaier oracle, as 0004 §8 does. Stateful ops on a timeframe are checked against the same op run in pandas on the bucket series, then joined the same way.
- **`so_far` has its own oracle:** pandas' cumulative group ops within each bucket (`cummax`, `cummin`, `cumsum`, `cumcount`, the first and last non-NaN so far, forward-filled within the bucket over NaN rows), NaN for the partial first bucket and for rows in no bucket. The prototype matched `so_far.max` against `groupby(...).cummax()` on BTC with gaps and NaNs. On every random program, `so_far` and completed accessors also go through batch == live, so a schedule-dependent switch between them (repainting) can't pass.
- **Calendars:** `calendars.py`'s tables against `exchange_calendars`' schedules (open, close, break, trading date) for every session of `XNYS`, `CMES` and `XLON` in their range, and the built-ins against hand-written expectations. Local buckets against `DatetimeIndex.tz_convert(...).floor/normalize` in the 20 zones of 0003's tests, densely around both DST transitions (Lord Howe's 30-minute shift, southern-hemisphere zones). Weeks across year ends and across Friday holidays, months of 28 to 31 days.
- **Hand cases, one per market:**
  - **Crypto:** the 23:45 bar closes the day and its order fills at 00:00; a missing 23:45 bar closes the day on the 00:00 row without counting it; a stream starting at 00:00 counts its first day and one starting at 00:15 doesn't.
  - **NYSE:** a half day closes on the 12:00–13:00 bar; a holiday makes no bar; pre-market rows are outside in regular hours and inside in extended; a week with a Friday holiday closes on Thursday's last bar.
  - **CME:** Sunday 17:00 rows belong to Monday's trading date; the 16:00–17:00 break has no rows and doesn't close anything early; the week closes on Friday at 16:00.
  - **FX:** the 17:00 New York roll; Sunday's open.
  - **Everywhere:** an all-NaN day closes with NaN; straddling bars warn; `bar=` too long is rejected; a row past the table's range is rejected in both engines.
- **Compatibility:** every golden file runs unchanged; for random programs without timeframes, the saved text, fingerprint and outputs are identical before and after (a fixture saved with the old code). New goldens, generated once and never regenerated:
  - `vN_timeframes.golden`: UTC days and weeks, gaps, a mid-day start, stateful ops on the daily clock, `so_far` accessors, a ticked price.
  - `vN_sessions.golden`: an NYSE-style and a CME-style table with a holiday, a half day and a DST change.
  - `vN_timeframes.panel-golden`: lanes listing mid-day, a lane missing a closing row, `fresh`.
- **Diagnostics:** each row of §3.7.
- **Planted bugs,** each caught and then reverted (Rust behind `cfg(test)` as in 0004 §9, Python by patching). The prototype planted the first five in a reference kernel. All five are causal, so the prefix test can't see them, and the oracle caught each:
  - **`so_far` used where a completed bar was meant:** `day.last` compiled with the `so_far` mode. The oracle catches it (the values differ on 99% of rows in the prototype). The user-facing twin, `so_far` passed to an `on=day` op, must give W0213;
  - **an off-by-one close** (`t + bar > end`, one bar late): the oracle;
  - **the developing value emitted as the completed one inside the kernel:** the oracle;
  - **no gap rule** (a bucket whose last bar is missing is dropped): the oracle;
  - **the first partial bucket counted:** the oracle, on data starting mid-day;
  - **a repainting schedule** (the row schedule emits `so_far` on the bar that is still open, the column schedule the completed value): batch == live;
  - **a batch path that resamples and forward-fills** (the 00:00 bug, in the column schedule only): prefix equality (198 of 200 random prefixes differed in the prototype) and batch == live;
  - **a gated node stepping on every row:** the oracle for stateful ops, and Rust == Python;
  - **a futures session assigned to its calendar date** (Sunday evening counted as Sunday, not Monday): the calendar tests and the CME hand case;
  - **a half day closed at the regular 16:00:** the oracle on calendars with early closes;
  - **DST with a fixed offset:** the calendar tests;
  - **the table cursor not restored from a snapshot:** the snapshot split-point test (0006 §6);
  - **a held value left out of a snapshot:** the same test.

## 7. Validation: a daily trend filter in each market

**In the TradingView study** (`case-studies/tradingview-strategies/`), a new section, one row group per market, all on data the study already fetches:

| Market | Data | Calendar | Daily bar |
|---|---|---|---|
| Crypto, 24/7 | BTC/USDT 15m | `"24/7"` | 00:00–00:00 UTC |
| Stocks, exchange hours | SPY 1h | `"XNYS"` | 09:30–16:00 New York time, half days to 13:00 |
| Futures, near 24h | NQ 1h | `"CMES"` | 17:00–16:00 Chicago time, trade-date labels |

For each:

1. **The filter alone:** long when the last completed day's close is above its 20-day SMA, from the next base-bar open. Three versions: the correct one (`timeframe`), the same filter one bar late (closing on the first bar after the day), and the naive join (pandas `resample("1D").last()` reindexed with `ffill`, which on SPY and NQ also gets the day boundaries wrong). Sharpe with its 95% interval, return, entries, exposure, with and without the study's costs.
2. **On BTC, ATR Trend and UT Bot with the daily filter** on long entries, correct against naive, with the random-entry control. This shows how much a published "trend-filtered" variant gains from the bias alone.

**The prototype's BTC numbers** (BTC/USDT 15m from Binance's archive, 1 January 2023 to 31 December 2025, 105,211 bars; plain pandas and a reference kernel, open-to-open returns, Sharpe from daily equity):

| Version | Sharpe (95% CI) | Return | Sharpe at 0.04%/side | Entries | In market |
|---|---|---:|---:|---:|---:|
| Buy and hold | +1.43 (+0.30 to +2.56) | +431% | +1.43 | 1 | 100% |
| **Correct (this design)** | **+0.81** (−0.32 to +1.94) | **+90%** | +0.76 | 66 | 54% |
| Correct, one bar late | +0.72 (−0.41 to +1.86) | +74% | +0.67 | 66 | 54% |
| **Naive pandas join** | **+4.59** (+3.45 to +5.74) | **+8,635%** | +4.55 | 66 | 54% |

> **Note added in phase 5:** this table was computed one bar early. Each bar's position was applied to that same bar's open-to-next-open return. Timed as orders fill, on the same data, the correct filter is +0.72 (−0.41 to +1.85) and +73.9%, and the naive join +4.54 (+3.39 to +5.68) and +8,362%. The "one bar late" row above was the correctly timed one. See §15.

The naive filter differs from the correct one on only 12% of days, the days the trend flips, but on those days it acts at 00:00 on the close of the day just starting. That turns a filter that loses to buy-and-hold into a Sharpe of 4.6 with an interval far from zero. The correct and one-bar-late versions differ on 0.13% of rows, all at 23:45, which is D4's choice. The SPY and NQ rows aren't prototyped: they need the calendar adapter, and they come with phase 5.

- **The case study's report** gets these rows from Weir's engines, with the naive version computed in pandas and labelled as the bug. Its README explains the 00:00 label and, for NQ, why Sunday evening belongs to Monday.
- **A test** on synthetic data in each market: the correct filter from `timeframe` equals the pandas oracle bit for bit; the naive join differs and fails the prefix test.
- **Real data:** the Binance archive is public, and the prototype fetched it from this environment. The study's fetch script already gets the Yahoo data for SPY and NQ.

## 8. Phases

Each phase is a PR that leaves main green.

1. **Python reference, `"24/7"` UTC timeframes:** `timeframe`, completed and `so_far` accessors, clocks, `on=`, gating in both Python schedules, W0211–W0213, the spacing check, both oracles, causality and prefix tests, and Python's planted bugs. `engine="auto"` routes `tf` programs to Python, as 0004 phase 2 did with `cs_*`.
2. **Calendars:** `calendars.py`, tables, `"24/7"` with `tz`, `"FX"`, `Calendar.session`, the `exchange_calendars` adapter (an optional extra), the range check, W0909, and the calendar and DST tests.
3. **Rust and the IR:** the `Tf` kernel with tables, gates in `stream.rs` / `batch.rs` / `panel.rs`, the IR version (numbered at merge), goldens, the compatibility fixture, Rust == Python and batch == live, no-allocation and fuzz generators, Rust's planted bugs. `engine="auto"` sends them to Rust.
4. **Panels:** `fresh`, panel tests and goldens, strategy and portfolio examples, README.
5. **Validation:** §7 in the TradingView study, with the real-data runs.

## 9. The prototype (not committed)

Four throwaway scripts, about 350 lines in all, kept outside the repository:

- **A reference kernel** of §3.3 in plain Python, for UTC fixed periods (computed with `fmod`) and for buckets given as `start`/`end` per row (a table lookup).
- **Against the pandas oracle** of §6 (group, aggregate, drop a partial first bucket, `merge_asof` on `t + bar`), it matched bit for bit, `sum` to 1e-12, on:
  - Binance BTC/USDT 15m for 2023–2025 (105,211 bars) with 1% NaN values, for `first`, `last`, `max`, `min` and `sum`;
  - the same with 3% of bars removed at random;
  - the same starting at 09:15 on the first day;
  - synthetic hourly bars in New York days from March to November 2024 (23-, 24- and 25-hour days) with 5% of bars removed;
  - CME-style sessions for 2024: 17:00 to 16:00 Chicago time with trade-date labels (Monday's session opens on Sunday evening), a holiday with no session, a half day ending at 12:00, both DST changes, 3% of bars removed, with buckets from a table found by a forward cursor.
- **`so_far`:** `so_far.max` matched pandas' `groupby(...).cummax()` (forward-filled within the bucket) on BTC with gaps, NaNs and a mid-day start, and passed the prefix test. Compiling `day.max` as `so_far` was caught by the completed oracle.
- **Causality:** 200 random prefixes and 50 runs with the future's values changed and 30% of its rows dropped. No output at or before the cut changed.
- **Planted bugs:** the kernel bugs in §6 were each caught by the oracle and none by the causality test, which is why the test plan needs both. The pandas resample-and-ffill path failed 198 of 200 prefixes and differed from the stepped kernel on 99% of rows.
- **The bias study** of §7, for BTC.

## 10. Out of scope

- **Inputs at their own times** (D1's alternative): a second stream joined as-of, for higher bars that aren't aggregates of the base bars (official closes, settlement prices, auctions, fundamentals, economic releases). It needs an availability time per value and an Assembler-style rule for live; a design of its own.
- **Instruments at different native timeframes in one panel** (an hourly and a daily instrument): each lane would need its own `bar`. With per-lane `bar` this design extends to it, but 0004 D3 still requires one clock per cross-section.
- **Maintaining holiday data:** Weir reads calendars, it doesn't curate them. Unscheduled closures are only as good as the calendar's revision (§3.2).
- **Tick and order-book data:** `bar=` assumes bars. On ticks, D4's fallback (close on the first tick at or after the end) still works, but nothing here is tested on ticks.
- **Multi-day periods** (`"3D"`), **quarters and years**, and **custom origins** (W0212).
- **Developing bars combined with history** ("a 20-day SMA that includes today's developing close"). It is expressible by hand from `rolling_sum(d_close, 19)` and `day.so_far.last(close)`, and could become a helper later.
- **A compact table encoding** (run-length rules plus exceptions) for very long calendars (§5.2).
- **A lint for daily columns joined in pandas:** Weir can't see how an input was built. The README documents the bug instead.

## 11. Phase 1 as built

LUC-63 built §8's phase 1: `timeframe`, the completed and `so_far` accessors, `closed` / `start` / `end` / `date`, inferred clocks with `on=`, gating in both Python schedules (and per lane in Python panels), W0211–W0213, the `bar=` spacing check and W0909, for the `"24/7"` calendar in UTC. `engine="auto"` sends a program with a timeframe to the Python engine; `engine="rust"` raises a `RuntimeError`, `save()` / `saved_ir()` raise **W0503** (new: "can't be saved yet: it uses a timeframe"), and `IR.to_text()` raises, so there is no IR text and no IR version in this phase. For the same reason `Signal.program_text()` is None for such a program (as for 0016's two-exit brokers), and a snapshot (`state_bytes` / `save_state`, 0006 phase 5) raises a `ValueError` that names snapshots: its fingerprint comes from the IR text. Restart by replaying history with `warmup`. Programs without a timeframe are unchanged: no gate, same IR text.

Code:

- **`timeframes.py`** (new): `timeframe()`, the `Timeframe` handle, `so_far`, and `Clock`, the clock key (period, origin, `bar`, timestamp input). `Clock.node` builds a `tf` node with args `(x, t)` and §5.2's params `(kind, mode, period, origin, bar, table)`, with `table` always −1. `"1D"` is the period 86,400,000,000 µs from origin 0, and `"1W"` a 7-day period from 1970-01-05.
- **`expr.py`:** every `Expr` gets its clocks (the set it reads), a developing flag and, for a stateful node on a timeframe, a gate, all inferred in the constructor (`_infer_clock`), so every existing operator follows §3.5 without changes. `on=` is a keyword on `lag`, `diff`, `pct_change`, `log_return`, the `rolling_*` functions, `rolling_count`, `bars_since`, `zscore`, `ema`, `cumsum`, `cummax`, `cummin`, `expanding_mean`, `expanding_std`, `ffill`, `vwap`, `rolling_vwap` and `scan`.
- **`compiler.py`:** `Node.gate` (the index of the `tf … closed` node), part of the CSE key; `explain()` prints `tf[1D].last(%0)`, `so_far[1D].max(%0)` and `rmean[1D](%2, 20)`.
- **`engine_py.py`:** the `Tf` kernel, line by line from §3.3 with the bucket from `fmod`. Row schedule: a gated node is skipped when its gate is false and keeps its value. Column schedule: a gated node steps the same kernel on the gate's rows and holds its output in between (a loop over the column rather than a gather and a scatter; the two are equivalent, and this one has no code path the row schedule lacks).

Decisions made while building, each one where the design left a choice:

- **A row that finishes two buckets ticks once.** After a gap, a row can finish the open bucket (step 2) and then its own (step 5), when it is the only row of its bucket and that bucket's last bar. `day.closed` is true once, and the completed value is the later bucket's, so a gated op steps once and never sees the earlier bucket. This agrees with §3.3's rule ("the latest counted bucket with `end <= t + bar`"), which never shows the earlier one on any row. The oracle for stateful ops runs pandas on the buckets some row sees.
- **A stateless mix of clocks is "mixed".** `day.last(close) - close` runs on the base rows, but it still reads the daily clock, so a stateful op on it without `on=` is W0211, as §3.7's table says. The developing flag (W0213) propagates through every op on the base clock, so `rolling_mean(2 * day.so_far.last(close), 20, on=day)` is refused too.
- **A timeframe aggregates base values only.** `week.last(day.last(close))`, and a timeframe accessor on a `scan`'s state inside its step, are W0211: a `tf` node must step on every base row, and those inputs don't.
- **`day.date`** is the UTC date of the bucket's start (days since 1970-01-01), also for hourly and weekly buckets. Exchange trading dates come with calendars.
- **`count`** of a bucket with rows but no value is 0, not NaN (pandas' `count`); every other accessor is NaN there. **`sum`** of a ticked price converts to a plain `Price` first, as `cs_sum` does; `first`, `last`, `max` and `min` keep the tick, and `first` / `last` also take a `Bool`.
- **W0212 also refuses** `tz=` other than UTC, `"month"`, `hours="extended"` and any calendar other than `"24/7"`, with a hint naming phase 2.
- **W0909 is built now.** On `"24/7"` data a bar straddles a boundary when the bars aren't aligned with the buckets (15-minute bars stamped at :07), so the warning is needed already. It is a `WeirWarning` from `backtest`, single-instrument or panel, once per call, naming the first row.
- **The spacing check** (§3.6) treats an equal timestamp as too close. When several timeframes read one timestamp input with different `bar=`, the longest is checked. Live rejects the update before any state changes, `warmup` checks the whole history first, and panels check each lane's own rows.
- **`day.fresh`** raises `NotImplementedError` until phase 4.

Tests (`tests/test_timeframes.py`): the completed-bar oracle (`resample(label="left", closed="left")`, the partial first bucket dropped, `merge_asof` on `t + bar`) and the `so_far` oracle (cumulative group ops, forward-filled within the bucket), bit for bit (`sum` to 1e-12, and bit for bit against a row-order Neumaier sum), on UTC days, hours, 4-hour buckets and weeks with gaps (single bars, last bars, whole buckets), NaNs, ties, mid-bucket starts and times before 1970; §6's crypto hand cases; composition on the daily clock (`rolling_mean`, `lag`, `ema`, `rolling_max`, `rolling_std`, a `scan`, a time window, `on=day`, `on="bar"`, `bars_since(day.closed)`) against pandas on the bucket series; a strategy whose daily filter, decided on the 23:45 bar, fills at the 00:00 open; W0106 on `exit_on_close` reading a daily value; each row of §3.7's table. On 60 random programs (`WEIR_TF_N`): backtest == live (`update` and `warmup`), prefix equality and causality (later values changed, later rows dropped, later timestamps moved); and a live panel equals `backtest(live.log)` and each lane run alone.

Planted bugs, each caught by the test named, then reverted (kept as `PlantedBugs`, which patch the engine and assert that the check fails):

| Planted bug | Caught by |
|---|---|
| the developing bar used as the completed one (`day.last` computed as `so_far`) | the completed-bar oracle |
| an off-by-one close (`t + bar > end`, one bar late) | the completed-bar oracle |
| no gap rule (a bucket whose last bar is missing stays open) | the completed-bar oracle |
| the first partial bucket counted | the completed-bar oracle |
| a repainting schedule (live emits the developing bar, the backtest the completed one) | backtest == live |
| a batch path that resamples and forward-fills (the 00:00 bug, column schedule only) | prefix equality, and backtest == live |
| a gated node stepping on every row | the stateful-op oracle (`rolling_mean` of the daily close) |
| `so_far` passed to an `on=day` op | W0213 |

## 12. Phase 2 as built

LUC-66 built §8's phase 2: `calendars.py`, tables, `"24/7"` with `tz=`, `"FX"`, `Calendar` and `Calendar.session`, the `exchange_calendars` adapter as the optional extra `weir-signals[calendars]`, `"month"`, the range check, W0909 and the spacing check on calendar buckets, and the calendar and DST tests. Programs with a timeframe still have no IR text (W0503) and run on the Python engine only; nothing in the Rust engine, the C API or the IR changed.

Code:

- **`calendars.py`** (new): `Calendar` (a zone; weekly sessions with breaks; holidays, early closes and late opens; extended hours; a range of trading dates), `Calendar.session(...)`, `Calendar.exchange(code)`, the built-ins `"24/7"` (`continuous(tz)`) and `"FX"` (`fx()`), and `Table`: the sorted, non-overlapping `[start, end)` instants in UTC µs with trading dates, built with `zoneinfo`. `resolve(calendar, tz)` turns `timeframe`'s arguments into a `Calendar`; `table(spec, calendar, tz=, hours=)` gives its table.
- **`timeframes.py`:** `timeframe()` resolves the calendar and builds the table; a `Clock` carries the table's id, and a `tf` node's `table` parameter is that id (with `period` and `origin` 0, as §5.2 says). `"24/7"` in UTC with a fixed spec, `"1D"` or `"1W"` still uses `fmod` with no table, so phase 1's programs build the same nodes with the same parameters. `explain()` names the calendar: `tf[1D XNYS].last(%0)`, `rmean[1D FX](…)`, `so_far[4h Asia/Tokyo].max(…)`.
- **`engine_py.py`:** the `Tf` kernel looks a row up in the table with a cursor that only moves forward (a binary search on the first row), §3.3 otherwise unchanged. The range check (`check_tf_range`, and the same test in both live streams before any state changes), and W0909 for calendar buckets.

Decisions made while building, each one where the design left a choice:

- **Sessions are keyed by the weekday of their trading date.** `Calendar(tz, {"Mon": ("17:00", "16:00"), ...})`: a session whose open is not before its close opens the day before, and its trading date is the day it ends (D2). `("17:00", "17:00")` is a 24-hour rolling day (FX). Breaks are a 4-tuple, `(open, close, break_start, break_end)`. `early_closes` and `late_opens` are `{date: "13:00"}`, or a pair `("13:00", "17:00")` that also moves the extended session's close (open). A late open or an early close that takes the break away removes it.
- **Extended hours** are `Calendar(..., extended={...})` (or `Calendar.session(..., extended=("04:00", "20:00"))`): their own weekly sessions, with the regular holidays, and no breaks. §5.1's "`hours`" on the class is this argument; `hours=` stays on `timeframe`. `exchange_calendars` has no extended hours, so `hours="extended"` on an exchange code is W0212.
- **Times that occur twice or not at all.** A repeated local time is its first occurrence. A skipped local time is the first instant after the gap, as §3.2 says, also for a time inside the gap (zoneinfo's `fold=0` would put Lord Howe's 02:15 at 02:45, past the gap's end at 02:30). A local bucket's bounds are its wall-clock bounds resolved this way, so New York's 4-hour bucket holding the repeated hour is 5 hours long, the one holding the skipped hour 3 hours, and the 1-hour bucket for the skipped hour doesn't exist; a 30-minute bucket from 01:30 on the day clocks go back runs to 02:00 standard time (90 minutes).
- **Sub-buckets of a session** start at its open and step in absolute time, the last one cut at the close; after a break a new run starts at the break's end (Tokyo's hours are 09:00, 10:00, 11:00–11:30, 12:30, 13:30, 14:30).
- **A bucket is a union of in-session parts.** A `"1D"` bucket's bounds are its session's open and close, but its parts leave the break out; a `"1W"` or `"month"` bucket's bounds run from its first open to its last close, and its parts are its sessions' parts. A row counts in a bucket only inside a part, so a row in a break, overnight or at the weekend belongs to no bar on every timeframe (D2): a week's max is the max of its days' maxes, and a row counts in a day exactly when it counts in one of the day's hours. The bounds still drive the clock rule and the gap rule (a row between two parts finishes nothing early, and outputs NaN for `so_far`). The table carries the parts next to the buckets, each naming its bucket, and the cursor walks the parts. (The first version of this PR treated a week as one span from first open to last close, which counted post-market and overnight rows in weeks and months, and lunch breaks in days; review caught it.)
- **Trading dates.** A session's date is its trading date (an exchange code: the exchange's label from `exchange_calendars`). A fixed sub-bucket has its session's date. A `"1W"` or `"month"` bucket has the trading date of its first session (on `"24/7"`, the Monday or the first of the month). On `"24/7"` with a zone, a bucket's date is the local date of its start. On `"24/7"` UTC without a table, `day.date` stays §11's UTC date of the start.
- **Weeks and months** group sessions by the ISO week or month of their trading dates, and only whole weeks and months inside the calendar's range are buckets, so a table never starts with a week that is missing its Monday.
- **The range** is `[first bucket's start, last bucket's end)`. A row before it is rejected too, since a session before the range could have covered it. `Calendar` defaults to trading dates from 1970-01-01 to 2099-12-31; an exchange code used `exchange_calendars`' own default range (about 20 years back to one year ahead; since phase 3 a fixed 2000–2035, see §13), and `Calendar.exchange(code, start=, end=)` changes it. A backtest raises a `ValueError` naming the row, live and `warmup` reject the update before any state changes, and a panel names the lane's row.
- **Table ids are process-global.** A `tf` node's `table` parameter is an index into this process's registry, so it means nothing in another process: phase 3 must write the table itself (or a stable description of it) into the IR and the fingerprint, never the id.
- **Tables are built lazily, one calendar year at a time, and cached.** Piece *k* holds the buckets whose trading dates (for weeks, whose Mondays) fall in year *k*; pieces are in time order, so the cursor is `(year, index)` and only moves forward. `Table.arrays()` returns the eager table, which the lazy pieces equal (tested). A one-minute `"FX"` table for 1970–2099 is about 49 million buckets; built eagerly it would cost gigabytes, and a backtest needs only the years it reads. Tables are interned per (calendar, spec, hours) in a process-wide registry, and a `tf` node names its table by its index there. Equal calendars (same rules, or the same exchange schedule) share a table, so two `timeframe` calls with equal arguments are one clock (§3.1).
- **The partial first bucket** is judged against the bucket of the first part that hasn't ended at the stream's first row: it counts if the row is at or before the bucket's start (`t <= start`). A stream whose first row is out of hours before a session (pre-market, a weekend) saw the bucket open, so a missing opening bar is a gap like any other; one whose first row is between two sessions of a week that already began starts that week partway, and the week doesn't count. Only that bucket is left out, also when no later row falls in it: a stream that starts in Monday's lunch break and goes on on Tuesday counts Tuesday. (Until 0.9.0 the verdict stayed with whichever bucket opened first, so the next, whole one was left out.) The kernel tells it by the last row's time, which it keeps for its cursor: a bucket is seen from its start when an earlier row was before it. On `fmod` buckets this is D5's `t == start`.
- **A row in no bucket** (out of hours, a break, a holiday) can still finish the open bucket (step 2), and then outputs the held completed values; its `so_far` values are NaN.
- **`bar=` and sessions.** On `"24/7"` (any zone) a fixed spec must still be a whole number of bars (W0212). On a calendar with sessions it needn't be: `timeframe("1h", calendar="XNYS", bar="25min")` compiles, and misaligned bars warn W0909 at run time.
- **W0909 on calendars** fires when a bar's next boundary lies strictly inside it: the end of its bucket, or, for a row in no bucket, the start of the next one (hourly bars at :00 on a 09:30 open). A bar that ends exactly at the open or the close doesn't warn.
- **The spacing check** is unchanged: it applies to every calendar, rows in no bucket included.
- **`"1M"` is W0212** with a hint to write `"month"` (it reads as minutes in some libraries). `tz=` with anything but `"24/7"` is W0212: other calendars carry their zone. An unknown zone or exchange code, a missing `exchange_calendars` (the hint names `pip install weir-signals[calendars]`) and sessions that overlap are W0212 too. Overlaps are found when a year's piece is built: `timeframe` builds the first and last years, so an overlap only in a middle year (an unusual early close, say) raises a `CalendarError` when a row reaches it.
- **`"FX"`** has no holidays. **`"24/7"` UTC `"month"`** uses a table, as months aren't a fixed period.

Phase 1's test of W0212 listed `calendar="XNYS"`, `tz="America/New_York"` and `"month"` as refused; they are valid now and were replaced there by an unknown exchange code, an unknown zone and `"1M"`. Phase 1's random program generator takes an optional calendar draw; its own programs are unchanged.

Tests (`tests/test_calendars.py`):

- **Tables against `exchange_calendars`' schedules**, every session in range: XNYS, CMES and XLON for `"1D"` (open, close, trading date), and with XHKG (lunch breaks) for `"1W"`, `"month"`, `"1h"` and `"30min"`, against pandas on the schedule. CME days end on their label's date and open the evening before, at 17:00. These tests skip when the package isn't installed; the CI test job installs it, and the wheels workflow tests without it.
- **Local buckets against pandas** in 0003's 20 zones, every 15 minutes for 30 hours on each side of every offset change from 2000 to 2030, for `"30min"`, `"1h"`, `"4h"`, `"1D"`, `"1W"` and `"month"`: bounds and dates against a wall-clock grid localized by pandas, and starts against `tz_convert(...).floor(...)` wherever floor's bucket contains the row. Two pandas quirks shaped the oracle: `nonexistent="shift_forward"` moves Lord Howe's 02:00 to 03:00, half an hour past its gap (the oracle finds the first minute after the gap itself), and `floor()` is not a partition of time in a repeated span that isn't aligned with the buckets (St John's old 00:01 changes), where the grid oracle covers the rows. Hand checks: 23-, 24- and 25-hour days, the 5- and 3-hour buckets, no bucket for the skipped hour, Lord Howe's 30- and 90-minute hours, weeks across year ends, months of 28 to 31 days, lazy pieces equal to the eager table.
- **Completed and `so_far` bars against the phase-1 oracles** with buckets from an independent session builder (pandas' `tz_localize`, not `calendars.py`): on random calendars (day sessions, breaks, sessions across midnight with or without a break, 24-hour rolling days; streams starting at an open, partway through a session, or out of hours; Sunday-to-Thursday and six-day weeks; holidays, early closes, late opens; ten zones; data with gaps, out-of-hours bars, NaNs, mid-session starts and DST changes) for `"1D"`, `"1W"` and `"2h"`; on local days, hours, weeks and months in seven zones; and on XNYS, CMES and XLON for `"1D"`, `"1W"` and `"month"`. The table also matches the session builder on 40 random calendars over 400 days.
- **Hand cases:** NYSE (a hand-written 2024 calendar and `"XNYS"`): a half day closes on the 12:30–13:00 bar, a holiday makes no bar, a week with a Friday holiday closes on Thursday's last bar, pre-market rows are outside in regular hours and inside in extended ones. CME (a hand-written calendar and `"CMES"`): Sunday 17:00 rows belong to Monday's trading date, the 16:00–17:00 break has no rows and closes nothing early, the week closes on Friday at 16:00, an early close. A rejected update, before the range or after it, changes no kernel state. FX: the 17:00 New York roll across a DST change, Sunday's open, the week. Everywhere: an all-NaN session closes with NaN, straddling bars warn, `bar=` too long is rejected, a row outside the table is rejected in backtests (single and panel), live updates, `warmup` and live panels, and W0212 for each invalid argument.
- **Unions:** on random calendars (with breaks, overnight sessions, holidays and half days) and on XNYS, CMES and XHKG, with rows between sessions set to 999, a week's and a month's completed max equal the max of their days' completed maxes, and a row counts in a day exactly when it counts in one of its hours. Hand cases: a post-market row and a lunch-break row count in no day, week or month, nor in an hour.
- **The guarantees** on 60 random programs (`WEIR_CAL_N`) drawing `"24/7"` in random zones (hours, days, weeks, months), `"FX"`, `Calendar.session`, random calendars as above, and XNYS, CMES and XLON when installed: backtest == live (`update` and `warmup`), prefix equality and causality, with phase 1's checks. 300 programs were run while building.

Planted bugs, each caught by the test named, then reverted (kept as `PlantedBugs`, which patch `calendars.py`, rebuild the tables and assert that the check fails):

| Planted bug | Caught by |
|---|---|
| a futures session assigned to its calendar date (`trading_date` returns the day it opens) | the FX table test (`test_fx_sessions_are_labelled_by_the_day_they_end`), and the CME hand cases (Sunday evening belongs to Monday; the week closes on Friday) |
| a half day closed at the regular close (`Calendar.early_close` ignored) | the completed-bar oracle on random calendars with early closes |
| DST as a fixed offset (each year's 1 January offset) | the local-bucket tests against pandas around DST changes |
| weeks and months as one continuous span from first open to last close (`group_parts`) | the union invariant (`Unions`) |
| a stream starting out of hours treats the next bucket as partial | the completed-bar oracle on random calendars whose streams start out of hours |

Open for phase 3: how the IR writes a table. The lazy tables cover a calendar's whole range, which is too big to write out for short periods (§10's compact encoding); writing only the years a program needs would make the fingerprint depend on the data, so phase 3 has to choose between a stated range, the compact encoding, or both.

## 13. Phase 3 as built

LUC-72 built §8's phase 3: the `Tf` kernel and gated nodes in the Rust engine, IR 12 with the calendar tables, and `engine="auto"` sending timeframe programs to Rust. `save()`, `saved_ir()`, `program_text()` and snapshots (`state_bytes`, `save_state`) work for them, and W0503 is retired (its `weir explain` text says so). Programs without a timeframe are unchanged: same version, IR text, saved text, fingerprint and outputs, checked against digests recorded on main before the change (`tests/fixtures/timeframes_compat.json`: 305 programs, signals plain, ticked and with time windows, and every strategy of design 0016's compatibility check).

Code:

- **`calendars.py`**: `encode(table)` and `Table.encoding()` (cached), the encoding of §5.2; `decode(encoding)` for the tests. Pieces are built a year at a time and not kept while encoding (a one-minute `"FX"` table would be gigabytes), and the run still open at the end of a piece carries into the next.
- **`compiler.py`**: IR 12 (`TIMEFRAMES_IR_VERSION`), written with declaration lines by `save()` and `to_text()` alike; the `calendar` sections before `nodes`; a `tf` node's `table` parameter is the file's table number, not the process's; `on <gate>` after a gated node's params. `v12_future` became `v13_future`.
- **`engine/src/calendar.rs`** (new): the table (`Arc<[Run]>`, its shapes, parts and groups), the parser's builder and its checks, and the cursor: `locate` (a binary search over the groups on a stream's first row) and `seek` (forward only; a repetition or bucket that ends before the row is skipped arithmetically, then exact comparisons settle it).
- **`kernels.rs`**: `Tf`, line by line from Python's, and `gate_open`. **`ir.rs`**: `Op::Tf` and `Op::Gated` (the gated node, its gate and its held outputs), the `calendar`, `tf` and `on` parsing, `TfCheck` (per timestamp input, the longest bar and the tables). **`stream.rs`**: a gated node steps where its gate is open and otherwise writes its held outputs back. **`batch.rs`**: a gated node gathers the open rows into contiguous columns, runs its own `eval_node` on them and scatters the outputs back, held in between and from one block to the next. **`panel.rs`** needed nothing: both panel schedules call `eval_node` / `run_range` per lane, on the lane's own rows, so each lane gates on its own rows.
- **`lib.rs`**: `TickError::CalendarRange` and `TickError::TooClose`, checked before any kernel steps in `update`, `warmup`, `backtest` and the panel calls. The C ABI gains `WEIR_TICK_CALENDAR_RANGE` (10) and `WEIR_TICK_TOO_CLOSE` (11); nothing else changed there.
- **`engine_rust.py`**: a backtest's checks (spacing, range, W0909) run in Python for either engine, with the same messages; a live stream rejected by Rust gets the Python engine's exception.

Decisions made while building, each one where the design or the issue left a choice:

- **Runs, and groups of runs.** Runs alone (the issue's example) leave one run per week for daily sessions and one per day for intraday buckets (a one-minute `"FX"` table would be 34,000 lines). A group repeats a block of runs with a fixed shift, so a week of sessions repeated until the next holiday, half day or change of offset is two lines plus one per run in the week. Exceptions stay explicit: they are the runs between groups. The greedy rule picks, at each run, the group that covers the most runs per line written; the first version picked the one saving the most lines, which on a session calendar chose a ten-week block repeated twice across a DST change over two one-week blocks repeated ten times each (11 lines against 4).
- **A shape is the bucket's parts.** Parts are encoded with their bucket, as offsets from its start, so a `"1D"` bucket with a lunch break and a `"1W"` bucket with its sessions are one shape each; the bucket's bounds are its first part's start and its last part's end (true of every table `calendars.py` builds; the encoder refuses one that isn't).
- **The form the encoder writes is checked** (made stricter after review, see the end of this section). A hand-edited file that spells the same buckets another way (two runs that are one, a group of single buckets, an unused, repeated or misnumbered shape, touching parts, a group that stops one repetition short) is refused rather than given another fingerprint. The block length the encoder picks at each run is the one rule the parser can't check locally, so another grouping of the same buckets still parses; the encoder never writes one.
- **The stated range.** A table is written over its whole range, never only the years the data needs (which would make the fingerprint depend on the data, §12). The cost is the first save, snapshot or Rust run of a program in a process, which builds every piece once: about 10 s for one-minute `"FX"` buckets over 1970–2099, under a second for an exchange's default range. The Python engine runs without it: it computes the text only when a snapshot needs its fingerprint.
- **The spacing check in Rust too.** The issue names `TickError::CalendarRange`; a Rust process with no Python in front also needs §3.6's spacing check, or a `bar=` longer than the real bars would close bars early there. `TickError::TooClose` is it, with the same rule as Python's (an equal timestamp is too close).
- **Snapshots.** A `Tf` node writes its cursor as the last timestamp it looked up: the cursor is the first part that ends after it, a function of that timestamp, so both engines write the same bytes whatever their cursors look like inside (Python's is a year and an index, Rust's a group, repetition, run, bucket and part). A gated node writes its held outputs after its kernel's state. Tag 44 is `tf`.
- **The parser.** A `tf` node is refused in a scan body, and its timestamp must be an input declared `time` (§5.2 said "an input"; the declaration is what the range and spacing checks read). `fresh` (kind 7) is refused until phase 4. An IR 12 line may end with `on <node>` and nothing else; files of IR 11 and earlier still ignore trailing tokens, as they always did.
- **Goldens use stated ranges of two years** (2024–2025), so each file is under 20 kB; the encoding of whole default ranges is tested in Python against the tables, and its sizes are below.

Sizes (lines and bytes of the `calendar` section; buckets in brackets):

| Table | Range | Lines | Bytes |
|---|---|---:|---:|
| XNYS `"1D"` (5,033) | 2005–2024 | 647 | 25,727 |
| XNYS `"1h"` (35,105) | 2005–2024 | 2,595 | 95,777 |
| CMES `"1D"` (5,158) | 2005–2024 | 705 | 27,877 |
| `"FX"` `"1min"` (48,839,040) | 1970–2099 | 1,575 | 65,098 |

Monthly tables compress least: every month is a shape of its own (XHKG's 251 months, lunch breaks included, are 150 kB).

Tests (`tests/test_timeframes_rust.py`, `engine/src/tf_tests.rs`, and the shared generator in `engine/tests/common`):

- **The encoding:** decoding equals `Table.arrays()` and `part_arrays()` bit for bit on XNYS, CMES, XLON and XHKG for `"1D"`, `"1W"`, `"month"`, `"1h"`, `"30min"` and `"1min"`, on `"FX"` for the same specs (one-minute buckets compared piece by piece), on local calendars in four zones (Lord Howe's half-hour shift included), and on 40 random calendars for six specs; determinism (a table rebuilt in another order gives the same lines; a fresh process that built other tables first gives the same saved text); the table and its range in the fingerprint.
- **Rust == Python**, bit for bit, on phase 1's and phase 2's random programs (120 by default): the backtests, both engines' tick-by-tick schedules and warm-ups; panels of two lanes, the second missing rows, against the lane run alone; snapshots after random rows (mid-bucket ones included) are the same bytes from both engines, and each engine's restores the other's. Phases 1 and 2's own suites (oracles, hand cases, backtest == live, prefixes, causality) now run on the Rust engine through `engine="auto"`.
- **Goldens** (`tests/golden/v12_*`, written once by the Python engine, which Rust agreed with): `"24/7"` UTC days, weeks and 4-hour buckets with gaps, a day with no rows, an all-NaN day, a partial first day, a ticked price, `so_far` accessors and gated stateful ops (`rolling_mean`, `lag`, `ema`, `rolling_std`, a `scan`, a time window, `cumsum`); New York local days and 4-hour buckets across both DST changes; XNYS with Thanksgiving, the 13:00 half day and rows out of hours; CMES across Sunday evening, the 16:00–17:00 break and Chicago's DST change; XHKG's lunch breaks. In Rust each runs in batch blocks of 1, 7 and 1,024 rows, tick by tick, restored from a snapshot at every row, and on panels (per-lane gating, dense and long layouts, the live panel).
- **The no-allocation test, robustness, snapshot and fuzz targets** draw programs with `tf` nodes on `fmod` buckets and on random calendar tables (lunch breaks, sub-buckets, a holiday week, an hour's shift) with gated windows, cumulative ops, time windows on the bucket starts, `icumsum` and scans, on one instrument and on panels; the goldens join the fixed programs of the `update`, `panel_update` and `restore` targets, and `from_ir` also splices its bytes into a program as its calendar table, so it reaches the table checks directly.
- **Rejections:** a row outside the table or closer than `bar` is refused by both engines, with the same message, before anything changes (the snapshot before and after is the same bytes).

Rust's planted bugs, each caught by the test named, then reverted (`engine/src/tf_tests.rs`, behind `cfg(test)` as in 0004 §9):

| Planted bug | Caught by |
|---|---|
| the cursor not advancing past a gap (one bucket per row) | the goldens |
| a gated node stepping on rows where its gate is false | the goldens |
| the last bucket of every run decoded one period late | the goldens, and the cursor's walk over a hand-expanded table |
| `so_far` (the accumulators) reset after a bucket's opening row instead of before it | the goldens |

After review (the owner's reviewer, 6 December):

- **An exchange code's default range is fixed.** Phase 2 (§12) used `exchange_calendars`' own default, about 20 years back to one year ahead of *today*. A saved program carries its table, range included, in its fingerprint, so `calendar="XNYS"` got a new fingerprint every day, and a snapshot saved one day was refused the next (`WrongProgramError`). This supersedes §12: the default is now trading dates from 2000-01-01 to 2035-12-31, clipped to what `exchange_calendars` supports for the exchange (its class's `bound_min` / `bound_max`: XDFM's data starts on 2022-01-03 and ends with 2026, so its default is 2022-01-03 to 2026-12-31; every one of the package's 72 codes resolves), independent of the clock; `Calendar.exchange(code, start=, end=)` still picks another range. `Calendar`'s own default, 1970–2099, was already fixed. Tested by saving with the clock moved by days and years (the same text and fingerprint) and restoring a snapshot saved "today" on "tomorrow", on both engines. XNYS over the new default: `"1D"` 9,049 buckets in 1,184 lines (47 kB), `"1h"` 63,106 in 4,743 lines (175 kB), `"1min"` 3,514,890 in 2,775 lines (107 kB); the first build of each takes 0.3 to 0.7 s, calendar included.
- **The parser checks the encoder's form** (above), and every date corner: a group's dates are checked at the first and last bucket of its first and last repetitions, so a negative date step under a positive date period can't escape 2^53. Weeks and months now merge parts that touch (FX's days, each opening at the last one's close) into one part: the same instants, so every lookup and output is unchanged, and the `"FX"` week is one part per week.
- **A panel's range error names the earliest row**, in time order with the lowest lane on a tie, in Rust as in Python; the spacing error stays lane by lane, as in Python.
- **`on=` inside a `scan` step is W0211.** Phase 1 compiled `scan(0.0, lambda p: lag(p, 1, on=day) + x)` with the `on=` silently dropped (the lag stepped with the scan, in both engines). A step runs when its scan steps, so an op in it can't have another clock: the message says to give the scan `on=day` or move the op out of the step.

## 14. Phase 4 as built

LUC-74 built §8's phase 4: `day.fresh` on both engines, the panel tests of §6 with a panel golden, a strategy example and a portfolio example, and the README. Every other timeframe program is unchanged: same version (IR 12), IR text, saved text, fingerprint and outputs, on one instrument and on a panel, checked against digests recorded on main before the change (`tests/fixtures/fresh_compat.json`: phase 1's 60 and phase 2's 60 random programs; for those on an exchange code, whose texts carry the installed `exchange_calendars`' whole table, only the outputs). Programs without a timeframe keep phase 3's check (`tests/fixtures/timeframes_compat.json`).

Code:

- **`engine_py.py` and `kernels.rs`**: the `Tf` kernel's `fresh` accessor (kind 7). When a bucket completes, the kernel finds `next_end`, the end of the calendar's bucket after the completed one: `done_end + period` on `fmod` buckets, and on a table a second cursor that only moves forward (as `done_end` does) to the first part ending after `done_end`, which is the next bucket's first part (infinite past the table). A row is fresh when `t + bar < next_end`. Fixed-size state (a `Cursor` and two `f64`s), no allocation, nothing on the tick path for the other accessors.
- **`ir.rs`**: IR 13 (`FRESH_VERSION`, `MAX_VERSION` 13); `tf` kind 7 is accepted from IR 13 and refused in an IR 12 file with a message naming IR 13. **`compiler.py`**: `FRESH_IR_VERSION`; `IR.timeframes_version` is 13 for a program with a kind-7 node, 12 for every other timeframe program, in `save()` and `to_text()` alike. **`timeframes.py`**: `Timeframe.fresh` builds the node (a `Bool` on the base clock, §3.5), where phase 1 raised `NotImplementedError`.
- **`v13_future` became `v14_future`**; nothing else in the C ABI, the snapshot format or the panel code changed.

Decisions made while building, each one where the design or the issue left a choice:

- **A new IR version, 13.** Phase 3 reserved kind 7 and its parser refuses it, so an IR 12 engine handed a program with `fresh` would fail with a parse error about `tf`'s kind, not 0006 D2's "upgrade" message; D10 rejected exactly that for `tf` itself (its alternative (a)). Writing `fresh` programs as IR 12 would also give two meanings to one version: an IR 12 file that phase 3's engine, already on main and in users' builds, can't load. IR 13 is IR 12 plus kind 7, nothing else; only a program that reads `fresh` is written at 13, so every other program keeps its version, text and fingerprint (D10, 0006 D2).
- **"The latest one that has ended" is the calendar's bucket** (D8), whether or not this or any other lane had a row in it. That is what makes `fresh` independent of other lanes (0004 D2): it reads the lane's own completed bucket and the calendar, and nothing else. A bucket in which the lane had no row (an outage, a listing after it, a holiday the calendar doesn't know) makes it stale from that bucket's end until the lane completes a later one; a holiday or weekend the calendar knows isn't a bucket, so it doesn't.
- **As a comparison, not a lookup.** "No bucket of the calendar ends in `(done_end, t + bar]`" is `t + bar < next_end`, because buckets are sorted and don't overlap. Looking up the latest bucket ended by `t + bar` on every row would need the bucket before a cursor position, which the runs-and-groups cursor of §13 can't step back to; the bucket after the completed one only needs a second forward cursor, moved once per completed bucket.
- **No new snapshot bytes.** `next_end` is a function of `done_end` (already in the snapshot, §13), so a restore finds it again; tag 44 and the snapshot format are unchanged, and both engines write the same bytes as before for every program. A `fresh` kernel's restore refuses a `done_end` outside its table (`a completed bucket outside its calendar table`), as the cursor's restore does for its timestamp.
- **False before the first completed bucket,** and so in a partial first bucket (D5): a lane that lists mid-day is fresh only once its first whole day completes.
- **On one instrument too.** Nothing about `fresh` needs a panel: on a single stream it is the same function of the stream's rows and the calendar (an instrument whose data has a hole is stale until it catches up).
- **The examples rank `among=day.fresh`, and a stale instrument holds.** The strategy (`examples/daily_filter.py`, sleeves) decides its entries and exits only on the row that completes a coin's day (`day.closed`) and holds in between, so a coin with an outage keeps its position until its data catches up, and a leader missing one hourly bar doesn't rotate the book (re-ranking every hour among the coins present that hour did: 84 of 114 trades were held two hours or less; once a day, 31 trades); the portfolio (`examples/daily_portfolio.py`) gives a stale coin no weight. With `rebalance=day.closed` (D9) a portfolio also rebalances on the row where a late lane completes its day (`rebalance` is true in any instrument, design 0015), now with that lane ranked; the example counts those fills.

Where the design is ambiguous or incomplete (the approved sections are unchanged):

- **D8 doesn't say whether "the latest bucket that has ended" is the calendar's or the latest any lane completed.** Only the calendar's reading keeps 0004 D2, and the issue asked for it; the other reading is the first planted bug below.
- **A bucket shorter than `bar`.** On a session calendar the last sub-bucket of a session is cut at the close and can be shorter than the bar (`timeframe("1h", calendar="XNYS", bar="45min")`: 15:30-16:00). A row whose bar contains that whole bucket (15:15-16:00) closes the bucket before it, and the cut bucket has ended with no row of the lane in it, so the row isn't fresh, and the lane stays stale overnight until its first row of the next session completes a bucket. With the same bars on every lane, `among=fresh` is then empty from the 15:15 row until the next morning. That follows from D8 as written, and those bars straddle a boundary, so the backtest warns W0909; §3.3 and D8 don't discuss it. It is pinned by a test in each engine (`ShortBuckets`, on `Calendar.session` and on XNYS; Rust's `fresh_with_a_bucket_shorter_than_the_bar`), which is also the case that tells `t + bar` from `t` in `fresh`: where a row's bar ends inside a bucket it can close, the two give the same answer.
- **D9's `rebalance=day.closed` on a panel** rebalances once per lane that closes late, as above. The design reads as one rebalance per day; it is one per row on which any lane completes a day.

Tests (`tests/test_timeframes_panels.py`, `engine/src/tf_tests.rs`, the shared generator in `engine/tests/common`):

- **An independent oracle for `fresh`,** per lane: the lane's counted buckets (its rows grouped by bucket, a partial first bucket dropped), the latest with `end <= t + bar`, against the calendar's latest with `end <= t + bar`; `fmod` buckets in integer arithmetic, calendar buckets from the table's arrays (checked against pandas and `exchange_calendars` in phase 2). On 30 random programs (`WEIR_TF_PANEL_N`) for each of "24/7" UTC (phase 1's specs) and phase 2's random calendars (`"24/7"` in random zones, `"FX"`, `Calendar.session`, random calendars, XNYS, CMES and XLON), each with 2 to 4 lanes that list late, miss random rows (closing rows included) and, now and then, every row for a bucket's length. The programs rank, average, z-score, count and pick (`cs_top`) daily values `among=fresh`, with indicators on the daily clock and a base-clock op reading `fresh`. 160 programs were run while building.
- **The guarantees on those panels:** Rust == Python bit for bit on the dense and the long layout and through `backtest`; batch == live (`live(universe=...)` fed one cross-section at a time, and `warmup` of a prefix then `update`); each lane's per-lane outputs equal to the lane run alone; prefix equality at random rows; causality (later values changed, later rows dropped, later timestamps moved); snapshots after random rows, the same bytes from both engines, each restoring the other's.
- **Hand cases:** hourly UTC days with four lanes (every row; missing the 23:00 rows, fresh on its 00:00 row; listing at 13:00, fresh only after its first whole day; no row on Tuesday, stale all Wednesday and left out of `cs_rank(..., among=day.fresh)`, which `cs_rank` without `among` still ranks); one instrument; a New York session calendar across Thanksgiving and a weekend (fresh) and a weekday closure it doesn't know (stale until the next session completes).
- **The golden** `tests/golden/v13_timeframes` (`.weir-ir`, `.panel-golden`, and `.golden` for lane 0 alone), written once by the Python engine from `tests/fresh_golden_program.py`; Rust agreed on the first run. Five lanes on 30-minute bars, 25 November to 3 December 2024, UTC days and New York sessions (Thanksgiving, the 13:00 half day): lanes listing mid-day and mid-session, a lane missing a day's and a session's closing row, a lane with no row on a whole UTC day and none in a session, NaN values; momentum ranked among `fresh` and without it. In Rust it runs in the dense and long layouts, in the live panel restarted from a snapshot at every row, and lane by lane alone; the single-instrument file joins phase 3's goldens (batch blocks, tick by tick, restarts at every row). A Python test checks that the program and data still give the files.
- **IR 13:** `fresh` programs save and print as IR 13, others as IR 12; an IR 12 file with kind 7 and a `so_far` `fresh` are refused; `weir-run --version` reads IR 1 to 13.
- **No allocation, robustness, snapshots, fuzzing:** the shared valid-program generator draws `fresh` among the accessors and as a `cs_*` op's `among` (IR 13 then), so the no-allocation test (which now also requires at least 5 of its random programs to read `fresh`), the robustness test and the snapshot tests run it on one instrument and on panels; the golden joins the fixed programs of the fuzz targets, and `from_ir`'s template reads `fresh` on the fuzzer's table.

Planted bugs, each caught by the test named, then reverted (Rust behind `cfg(test)` in `engine/src/tf_tests.rs`; Python patched in `tests/test_timeframes_panels.py`, `PlantedBugs`):

| Planted bug | Engine | Caught by |
|---|---|---|
| `fresh` computed from another lane's rows (against the newest bucket any lane has completed, state shared across lanes) | Rust | the panel golden (Rust == Python), and each lane alone |
| | Python | each lane alone (0004 D2), and the oracle |
| `fresh` true only on the lane that had the closing row (a bucket finished by the gap rule is never fresh) | Rust | the panel golden (lane 1 misses its closing rows) |
| | Python | the oracle, and the hand case (a lane missing its 23:00 row is fresh on its 00:00 row) |
| `fresh` left out of a snapshot (a restored kernel doesn't find `next_end` again) | Rust | the panel golden's live panel restarted from snapshots |
| | Python | a live panel restored after random rows |
| `fresh` held for one bucket length after the completed bucket's end, instead of until the calendar's next bucket ends (the same on `fmod` buckets; wrong across nights, weekends and holidays) | Rust | the panel golden (its session calendar) |
| | Python | the oracle on calendar panels, and the session hand case |
| `fresh` compared at the row's start `t` instead of its end `t + bar` (`row_end = t`) | Python and Rust | the bucket-shorter-than-bar tests: `ShortBuckets` in Python, on both its calendars, and `fresh_with_a_bucket_shorter_than_the_bar` in Rust (on `tests/fixtures/fresh_short_buckets.weir-ir`, batch, live and restored); every other test passes with it |

Not changed: §7's validation in the TradingView study, which is phase 5 (§15).

## 15. Phase 5 as built

LUC-75 built §8's phase 5: §7's validation in the TradingView study (`case-studies/tradingview-strategies/`), on real data in all three markets, and a test on synthetic data in each. Nothing in the engines or the `weir` package changed.

What was run (section 6 of `strategies.py`; the output is in the study's `results.txt`, from a run on 6 December 2026):

- **Data.** BTC/USDT 15m from Binance's public archive, the study's window (December 2024 to October 2026, 67,200 bars) and the prototype's (2023 to 2025, 105,211 bars, the same count as §7's); SPY 1h (January 2024 to December 2026, 5,065 bars) and NQ=F 1h (July 2024 to December 2026, 13,681 bars) from Yahoo, with the study's fetch script. Every source was reachable from this environment.
- **The filter alone:** long while `day.last(close) > rolling_mean(day.last(close), 20)`, on `timeframe("1D", calendar=..., bar=...)` with `"24/7"` and `bar="15min"`, `"XNYS"` and `"1h"`, `"CMES"` and `"1h"`; orders at the next bar's open, 100% of equity, without costs and with the study's (BTC: ATR Trend's 0.04% and $2; SPY: one cent per fill; NQ: Momentum's $2.50 per contract and one 0.25 tick). The same filter lagged one base bar, and the naive join computed in pandas and passed in as a column.
- **On BTC:** ATR Trend and UT Bot with the filter on their long entries, correct against naive, each with the study's 300-run random-entry control.
- **`filter_timing.py`:** the prototype's figures reproduced (below), how often one bar late differs from correct, NQ's bars outside the CMES sessions, and SPY with `bar="30min"`.
- **Checks:** on the real data in each market, the filter from `timeframe` equals a pandas oracle bit for bit (§6's construction: days as UTC days or as `exchange_calendars`' own sessions, the partial first day dropped, the SMA over the days some bar sees, `merge_asof` on `t + bar`), and its live output equals its backtest.

The filter alone (Sharpe with its 95% interval, from daily equity; return; with costs; entries; time in the market):

| Market | Version | Sharpe (95% CI) | Return | With costs | Entries | In market |
|---|---|---|---:|---|---:|---:|
| BTC, Dec 2024 – Oct 2026 | Buy and hold | −0.06 (−1.48 to +1.36) | −19.7% | | 1 | 100% |
| | Correct | +0.28 (−1.14 to +1.70) | +7.8% | +0.22, +4.4% | 38 | 46% |
| | One bar late | +0.28 (−1.13 to +1.70) | +8.0% | +0.22, +4.6% | 38 | 46% |
| | Naive join | +3.99 (+2.56 to +5.43) | +616.6% | +3.94, +594.4% | 38 | 46% |
| BTC, 2023 – 2025 | Buy and hold | +1.42 (+0.29 to +2.55) | +430.5% | | 1 | 100% |
| | Correct | +0.72 (−0.41 to +1.85) | +73.9% | +0.66, +64.0% | 66 | 54% |
| | One bar late | +0.73 (−0.40 to +1.87) | +76.7% | +0.68, +66.7% | 66 | 54% |
| | Naive join | +4.54 (+3.39 to +5.68) | +8,362% | +4.49, +7,893% | 66 | 54% |
| SPY on XNYS | Buy and hold | +0.99 (−0.14 to +2.13) | +53.4% | | 1 | 100% |
| | Correct | +0.60 (−0.53 to +1.73) | +16.4% | +0.59, +16.2% | 42 | 66% |
| | One bar late | +0.68 (−0.45 to +1.81) | +19.3% | +0.67, +19.2% | 42 | 66% |
| | Naive join | +2.18 (+1.04 to +3.31) | +70.1% | +2.17, +69.8% | 42 | 66% |
| NQ on CMES | Buy and hold | +0.62 (−0.63 to +1.86) | +31.2% | | 1 | 100% |
| | Correct | +0.14 (−1.10 to +1.39) | +2.6% | +0.14, +2.5% | 42 | 60% |
| | One bar late | +0.11 (−1.14 to +1.36) | +1.5% | +0.11, +1.3% | 42 | 60% |
| | Naive join | +4.12 (+2.86 to +5.39) | +331.8% | +4.12, +331.2% | 49 | 60% |

The naive filter differs from the correct one on 11.1% (BTC), 12.0% (BTC, 2023–2025), 10.1% (SPY) and 16.3% (NQ) of the bars where the correct filter is defined (`strategies.py`). One bar late differs from correct on 76 of BTC's 67,200 bars (0.11%) and 131 of the 105,211 bars of 2023–2025 (0.12%), all at 23:45 as in §7, on 83 of SPY's 5,065 (1.64%) and 83 of NQ's 13,681 (0.61%) (`filter_timing.py`).

On BTC (December 2024 to October 2026), with the filter on long entries:

| Strategy | Version | Sharpe (95% CI) | Return | Trades | Beats random entries |
|---|---|---|---:|---:|---:|
| ATR Trend, script's costs | Correct | −1.13 (−2.54 to +0.29) | −5.1% | 201 | 11% |
| | Naive join | −0.62 (−2.03 to +0.80) | −3.1% | 214 | 24% |
| UT Bot, no costs | Correct | −0.47 (−1.88 to +0.95) | −36.9% | 4,120 | 22% |
| | Naive join | +1.87 (+0.45 to +3.29) | +221.7% | 4,126 | 100% |

Unfiltered, ATR Trend has −1.41 and UT Bot −1.02 (the study's sections 1 and 5).

Where the real data differ from the prototype and from §7, D4 and D12:

- **The prototype's figures in D4, D12 and §7 were computed one bar early.** It applied each bar's position to that same bar's open-to-next-open return. The position is decided at the bar's close, so this counts the move of the bar that decides it (the 23:45 bar's, for the daily filter): one bar of lookahead in the backtest, not in the filter. `case-studies/tradingview-strategies/filter_timing.py` reproduces it in plain pandas on the same 105,211 bars, next to the same calculation held from the next open, as the order layer fills it (output in `filter_timing.txt`):

  | Version | §7 (prototype) | One bar early (reproduced) | As filled (this phase) |
  |---|---|---|---|
  | Correct | +0.81 (−0.32 to +1.94), +90% | +0.81 (−0.32 to +1.94), +89.5% | **+0.72 (−0.41 to +1.85), +73.9%** |
  | Naive join | +4.59 (+3.45 to +5.74), +8,635% | +4.56 (+3.41 to +5.70), +8,634.6% | **+4.54 (+3.39 to +5.68), +8,362%** |

  The correct row is reproduced exactly, and the naive join's return too. Its Sharpe is +4.56 with the study's daily Sharpe (from daily closing equity) and +4.55 to +4.61 with other daily conventions, so the prototype's +4.59 is within the convention. The as-filled figures are the order layer's in section 6, to the digit. **The correct figures are this phase's.** So §7's "one bar late" row (+0.72, +74%) was the correctly timed one, and its "correct" row was one bar early.
- **The conclusion stands.** The naive join's bias, about +3.8 of Sharpe here, dwarfs the one-bar timing (+0.09 on the correct filter, +0.02 on the naive one). Correct against one bar late is within noise everywhere: +0.72 against +0.73 on 2023–2025, +0.28 against +0.28 on the study's window, +0.60 against +0.68 on SPY, +0.14 against +0.11 on NQ. D4's rule stands on correctness: it is the first bar at which the day's value is known. The data show no performance difference between it and one bar late. At the owner's request, D4, D12 and §7 each carry a short note pointing here; their text is otherwise unchanged.
- **D12's "below buy-and-hold" is window-dependent.** It holds on 2023–2025, SPY and NQ. On the study's BTC window, where buy-and-hold lost 19.7%, the correct filter (+0.28) is above it. What holds in every market is the size of the bias: the correct filter's intervals all span zero, and the naive join's are all above +1.

Decisions made while building:

- **100% of equity in every market**, so the three markets and buy-and-hold read alike. NQ's costs are the Momentum script's, per index unit: a contract is 20 units, so $2.50 per contract is $0.125 per unit, with a 0.25 slippage per fill. The study's NQ section trades one contract on $50,000 instead.
- **The naive join runs on the frames as the study loads them, in UTC.** Days with no bars are dropped before the SMA; with them, every 20-day window that contains a weekend would be NaN on SPY and NQ. On SPY the UTC day contains the whole session, so only the 00:00 label is wrong there; on NQ the UTC day also cuts each session at 18:00 Chicago time (19:00 in summer).
- **One bar late** is `lag(up, 1, on="bar")`: the first base bar after the day closes. That is the 00:00 bar on BTC, the next session's 09:30 bar on SPY, and the 17:00 bar (or a stray bar in the break) on NQ.
- **`bar="1h"` on SPY and NQ.** Yahoo's last SPY bar, 15:30 to 16:00, is a half bar stamped like the others, and NQ's last bar on a half day runs from 11:30 to the 12:00 close (`exchange_calendars`' CMES closes those sessions at 12:00 Chicago time). Each straddles its session's close and raises W0909 (721 SPY bars, 5 NQ bars), and each closes its day, as D4 says. On SPY `bar="30min"` gives the same outputs without the warning. On NQ it would not: the 15:00 bar would no longer reach 16:00, and every day would close one bar late. The study suppresses W0909 in its runs and reports the counts in its checks.
- **30 of Yahoo's NQ bars fall outside the CMES sessions** (`filter_timing.py`): 8 at 16:00 Chicago time, inside the daily break, with almost no volume; 16 from 17:00 on 8 January 2025 to 08:00 on 9 January, the national day of mourning, a CMES holiday on which Yahoo has bars; and 6 from 17:00 to 22:00 on 2 April 2026, the evening before Good Friday. They belong to no day, as D2 says, so Weir and the oracle leave them out; the naive join, grouping by UTC day, keeps them. The study's half days have bars at :30 (08:30 to 11:30), which fall into their sessions.
- **The filter on long entries only.** ATR Trend's and UT Bot's short entries are unchanged, and ATR Trend's take-profit and stop percentiles are still computed from the unfiltered trends.
- **`results.txt` keeps sections 1 to 5 from 3 December.** A re-run reproduced sections 1 and 5 (BTC, a fixed archive) exactly. Sections 2 to 4 moved with Yahoo's window, and leaving them unchanged keeps the study's existing numbers and text consistent. Section 6 and its check lines are from 6 December, on that day's Yahoo data, and a marker line in the file says so. SPY's and NQ's figures move with Yahoo's window: on data two days earlier, NQ's correct filter has +0.33, +8.9% and 43 entries, and SPY's +0.66 (the reviewer's run). The conclusions are the same.
- **The fetch script** gets a second BTC file for the prototype's window. Each file now reads only its own months' archives: the old code concatenated every zip in its download folder, which would have mixed the windows.

Tests (`tests/test_timeframes_validation.py`): in each market, on synthetic bars that follow the calendar (BTC every 15 minutes; SPY- and NQ-style hourly bars from each session's open in `exchange_calendars`' XNYS and CMES schedules for 2023–2024, with holidays, half days and DST changes; 3% of bars removed and a start partway through a day), the filter from `timeframe` equals the study's pandas oracle bit for bit on both engines and passes the prefix test, and the naive join differs from it and fails the prefix test. A CME hand case checks that Sunday evening's bars still show Friday's close and Monday's close shows from the bar ending at 16:00 on Monday. The exchange cases skip when `exchange_calendars` isn't installed, as phase 2's do.
