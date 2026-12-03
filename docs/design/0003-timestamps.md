# Design: timestamps, time windows and calendar rules (#3)

Status: **implemented**. Phase 1 (the `Time` type, validation and calendar fields), phase 2 (time windows and `ema(halflife=)`) and phase 3 (sessions, with #14 phase 5) are on `main`.

Implementation notes from phase 3:
- `session_open(t, at, tz)` and `session_close(t, at, tz, bar=)` are compositions of existing nodes, so the engines needed no new kernel: a new hidden calendar field, `time_of_day` (wall-clock microseconds since local midnight), plus `local_date`, `lag`, comparisons and logic. Each is true on the first bar of the local day that reaches the time (the bar's start for the open, its start plus `bar` for the close).
- On regular-hours data, `session_close` equals "the next row starts a new day" except on early-close days, where no bar reaches the close time and nothing fires (no exchange calendar, section 7).
- W0105 fires for a negative lag, `shift(-k)`, `lead` or `x[+k]` on an expression built only from the timestamp and calendar fields. Mixed with price data, the same is still W0101.
- Market-on-close exits added a second lookahead check, W0106: `exit_on_close` may read the clock, the bar's open and earlier bars, but not the bar's high, low, close or other inputs.

## 1. Problem

Weir counts bars, not time. `rolling_mean(x, 20)` means 20 rows, whether they span 20 minutes or a weekend gap. That blocks two kinds of strategy:

- **Time windows on irregular data** (the issue's original goal): `rolling_mean(x, "5min")` and `ema(x, halflife="30s")` on ticks.
- **Session and calendar rules**, which is what the case study keeps hitting. TASC trades on "the first bar of Monday" and "flat at Friday's close". Opening-range breakouts need "the high of the first 30 minutes". Gold Breakout needs the session open. TASC still runs on a hand-written loop, and #14 phase 5 (resting limit entries and market-on-close exits) waits on this.

The guarantees must keep holding: backtest == live bit for bit, no lookahead, and Rust == Python.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative |
|---|---|---|---|
| D1 | How do timestamps travel through the engines, which only hold `f64`? | **Integer microseconds since the Unix epoch, stored in an `f64`.** Every integer up to 2^53 is exact, which covers 1970–2255 at µs resolution, so timestamps compare and subtract exactly in both engines. Nanosecond data is rounded to µs on input (documented). | Native `i64` columns in both engines. Exact to the ns, but it touches every kernel signature and the FFI for no practical gain at bar or tick resolution. |
| D2 | How are instants and durations typed? | **A `Time` kind for instants and a third base dimension, `time`, for durations.** `t - lag(t, 1)` is a `Duration`, `t + Duration` is a `Time`, and `t + t` is a compile error (W0201-style). `Price / Duration` is a speed, and the unit algebra already supports it. | Treat timestamps as plain ratios. Simpler, but adding two timestamps or comparing one with a price would compile silently. |
| D3 | Where do time zones and calendars live? | **In Python, as derived inputs.** `hour(t, tz="America/New_York")`, `weekday(t, tz)`, `day(t, tz)` and similar compile into *hidden input columns*. A single function computes them from the timestamp using `zoneinfo`'s rules: vectorised over the transition table for backtests, and per tick for live. The engines stay timezone-free, dependency-free and bit-identical. | A timezone database in the Rust engine. It adds a dependency (or embeds tzdata) and a second implementation of DST rules to keep in sync. |
| D4 | Which bar is "the last of the session"? | **Defined by the clock, never by the next row.** "Last bar of the day" means the next row starts a new day, which is lookahead in live trading. Weir instead asks for the session: `session_close(t, "16:00", tz, bar="1h")` is true when the bar ends at or after the close. The data-peeking version is compile error **W0105**, whose hint names the clock-based one. | Allow "the next row is a new day". It's what TASC's hand-written loop did, and it isn't available live. |
| D5 | Time-window semantics | **pandas' `rolling("5min")`:** a window over `(t - 5min, t]`, closed on the right, with `min_periods=1`. `ema(halflife=)` decays by elapsed time, `alpha = 1 - exp(-ln2 · Δt / halflife)`, matching pandas' `ewm(halflife=, times=)`. | Left-closed windows. Different from pandas, and it would surprise anyone checking against it. |

## 3. API sketch

```python
from weir import signal, strategy, Orders, Price, Time, Bool, rolling_max, weekday, session_open, session_close, where

@signal
def opening_range_high(t: Time, high: Price) -> Price:
    first_30m = minutes_since(session_open(t, "09:30", tz="America/New_York"), t) < 30
    return ffill(where(first_30m, rolling_max(high, "30min", t=t), NAN))

@strategy(...)
def one_percent_a_week(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
    monday_open = session_open(t, "09:30", tz="America/New_York") & (weekday(t, tz="America/New_York") == 0)
    return Orders(entry=where(monday_open, 1.0, 0.0), entry_type=limit(open * 0.99),
                  exit_on_close=session_close(t, "16:00", tz="America/New_York", bar="1h")
                                & (weekday(t, tz="America/New_York") == 4))
```

- A signal opts in by taking a `t: Time` input. When given a DataFrame with a `DatetimeIndex` and no `t` column, `backtest` fills `t` from the index. `live().update(t=..., ...)` takes a `datetime`, a `pd.Timestamp` or integer µs.
- **Validation.** Timestamps must be non-decreasing (equal values are allowed: several ticks in one µs). A backtest with a decreasing timestamp raises with the row number. A live update older than the last one raises and leaves the state untouched.
- **Time windows** (`rolling_*(x, "5min", t=t)`, `ema(x, halflife="30s", t=t)`) need the timestamp series. `t=` may be left out when the signal has exactly one `Time` input; a time window in a signal without one, or with several and no `t=`, is compile error W0207 (the issue's acceptance criterion). As implemented, NaN values are skipped in both (pandas' `min_periods=1` and `ewm` behaviour), and the EMA computes `0.5^(dt/h)` with `+ - * /` only so the engines agree bit for bit on every platform.
- Count-based operators (`lag`, `rolling_mean(x, 20)`) are unchanged.

## 4. Engine design

- **Time windows** are new two-argument stateful kernels, `(x, t)`, holding a deque of `(t, x)` pairs. Each step evicts pairs with `t' <= t - window`, then pushes `(t, x)`. They use the same Neumaier summation as the count windows, so `trolling_mean` gets the same accuracy. O(1) amortised per tick.
- **Calendar fields** are hidden inputs computed in Python (D3), so no engine change is needed for them. `explain()` lists them, e.g. `input weekday(t, America/New_York)`.
- **Sessions:** `session_open(t, "09:30", tz)` is true on the first bar at or after 09:30 local time each day. It is causal, a `scan` over the derived local day and minute.
- **IR:** new ops `trsum`, `trmean`, `trvar`, `trstd`, `trmin`, `trmax`, `tema`, with the window in µs as a parameter. No version bump is needed (unknown ops are already rejected), but the header goes to `weir-ir 3` to make the change visible.

## 5. Testing

- **The three guarantees, extended.** The random program generator gains a `t` input with irregular gaps (exponential, plus duplicates and weekend jumps), and draws time windows and calendar fields. Backtest == live, causality and Rust == Python must all hold.
- **pandas parity:** every time window against `Series.rolling("5min")` / `.ewm(halflife=, times=)` on random irregular data, with NaNs.
- **Calendar parity:** derived fields against `DatetimeIndex.tz_convert(tz)` for random instants in about 20 zones. Densely sampled around DST transitions in both directions, including Lord Howe's 30-minute shift and southern-hemisphere zones. The vectorised and per-tick paths must agree bit for bit.
- **Lookahead:** "the next row is a new day" (shift −1 on the day) is W0105, and the causality test covers the clock-based session close.
- **Planted bugs,** as for `scan` and the broker: an off-by-one window boundary (closed vs open), DST handled with a fixed offset, and an evicted pair kept in the sum.

## 6. Phases

1. **`Time` type, timestamp input, validation, calendar fields** (D1–D3). Ports TASC's day and weekday logic into Weir, though its orders stay in the loop.
2. **Time windows and `ema(halflife=)`** in both engines, with pandas parity (the issue's original goal).
3. **Sessions and #14 phase 5:** `session_open` / `session_close`, resting limit entries and market-on-close exits. Port TASC to `@strategy`; the case-study report must again be unchanged on synthetic data.

## 7. Out of scope

- Exchange holiday calendars. A session rule fires on whatever days the data contains, so a missing holiday just has no bars.
- Resampling (bars from ticks). It's a data-preparation step, not a signal.
- Nanosecond precision (D1).
