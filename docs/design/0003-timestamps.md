# Design: timestamps, time windows and calendar rules (#3)

Status: **implemented**. Phase 1 (the `Time` type, validation and calendar fields), phase 2 (time windows and `ema(halflife=)`) and phase 3 (sessions, with #14 phase 5) are on `main`. §8 (LUC-119, approved by the owner on 13 Dec 2026) extends D3 so that saved programs with calendar fields run in the Rust engine and through the C API.

Implementation notes from phase 3:
- `session_open(t, at, tz)` and `session_close(t, at, tz, bar=)` are compositions of existing nodes, so the engines needed no new kernel: a new hidden calendar field, `time_of_day` (wall-clock microseconds since local midnight), plus `local_date`, `lag`, comparisons and logic. Each is true on the first bar of the local day that reaches the time (the bar's start for the open, its end for the close). *Since 0.9.0* the close reads the local time at `t + bar`, a clock change inside the bar included, and both fire once a day also when an hour repeats, wherever a clock change can alter the answer (design 0042, after D9).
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

## 8. Amendment: calendar fields in saved files (LUC-119)

D3 put time zones in Python: calendar fields are hidden input columns that Python computes and feeds to either engine. That kept the engines bit-identical, but a saved file couldn't carry them, so `save()` refused such programs (W0501) and nobody running Weir from Rust or C could use `hour(t, tz)`, `weekday`, `local_date`, `session_open` or `session_close`. This section **extends D3**. The engine still has no time-zone database, and Python's `zoneinfo` stays the one source of DST rules. What changes is that Python writes the rules a program needs into its saved file, as design 0039 D5 already does for cost timetables. Nothing in D3 is overridden: in-process runs (backtests, live, sweeps, on either engine) still feed Python's columns, exactly as before.

| | Decision | Rejected |
|---|---|---|
| D1 | **Zone offsets and session tables in the saved file, IR 24, no broker bit.** For each zone a field reads, `save()` writes the zone's UTC offset at the start of its range and at each change after it, the same table timetables use (`calendars._zone_offsets`, found with `zoneinfo`). For each `session_close(..., calendar=)` calendar, it writes that calendar's `"1D"` table as an 0018 `calendar` section. One `derived` line per hidden column names the field, its timestamp input and its table. The engine computes `local = trunc(t) + offset(t)` with a binary search, then each field with whole-number arithmetic: days to a Gregorian date, the weekday counted from a Thursday, and hour, minute, minute of day and time of day from the remainder. `session_end` is the end of the session table's bucket holding `t`, read with 0018's cursor (NaN between sessions), and `to_session_end` is that end minus `t`. Every value is a whole number, or for the session fields an f64 difference Python computes the same way, so Rust equals Python bit for bit. A field is a stateless node: a function of its row's own timestamp, the same in both schedules, so backtest == live, and it reads nothing after its row. | **A time-zone database in Rust** (`chrono-tz` or embedded tzdata): the second set of DST rules D3 rejected. It could silently disagree with Python's, and it adds a dependency to a crate that has none. |
| D2 | **The range: 1970-01-01 to 2099-12-31, in the zone's local time**, a `"24/7"` calendar's default range and a `tz=` timetable's. A session calendar keeps its own stated range. **The Rust engine refuses a row outside the range** (`TickError::CalendarRange`, before anything runs, in a backtest and live). **The Python engine keeps no limit**, as before, so no existing program changes. Inside the range the two agree bit for bit; outside it Rust refuses and never gives a different value. | Refusing out-of-range rows in Python too. It would change existing programs (pre-1970 or post-2099 data), and it adds no safety, since Python's own values are right there. |
| D3 | **The in-process text and fingerprint stay as they are, and only `save()` writes IR 24.** The file's `input` and `output` lines are `to_text()`'s own: each field's column is declared as an input named for the field, and outputs are named `out<j>`. The new lines (`label <j> <name>` for the outputs' real names, `zone`, `sessions`, `derived`) sit among the declarations. The fingerprint, in both engines, now leaves out every line before `inputs` except `input` and `output`. No earlier file had other lines there, so no fingerprint moves, and a saved file has the fingerprint of the program as Python runs it. Existing calendar programs keep their text, fingerprint and snapshots, and a live snapshot moves between Python and a Rust process in either direction. Rust checks each `derived` line against its input's name, so the field, the zone and the calendar key are in the fingerprint, and it refuses a second section for one zone or one calendar key, so the name a field reads can't be paired with other offsets in the same file. **The cost:** a saved file freezes the tzdata it was saved with. If a later tzdata changes a future offset, Python and that file can disagree on those dates, and the fingerprint won't show it. Saving the program again with the newer tzdata fixes it. The same holds for a file edited by hand: the offsets under a zone's name aren't checked against any tzdata, so a file whose one `New_York` section carries another zone's offsets loads with the program's fingerprint. A file is trusted as Python wrote it, as with every other table it carries. | Putting the offsets in the text and the fingerprint, with Python reading the same table, as 0039 does for timetables. It catches tzdata drift, but every existing calendar program would get a new fingerprint and its snapshots would be refused. |
| D4 | **Both session fields are in scope.** `session_close(..., calendar=)` reads `session_end` and `to_session_end`, so a program using it saves like any other. | Leaving them out: the fields the issue asked for are all of Python's. |

**As built.** `label` lines are checked whether or not the file has calendar fields (each output once, each name once, only an output declared `out<j>`, refused at their own line). `IR 24` is `CALENDAR_IR_VERSION` (Python) and `CALENDAR_VERSION` (Rust). It is the version of any saved program with a calendar field, whatever else the program has; every other program keeps its version and text. In the engine, `apply_derived` (`engine/src/ir.rs`) turns each main-program `input` node that reads a field's column into a `Cal` node (`engine/src/calendar.rs`), moves the event reads that follow down, drops the columns from `Program::inputs()`, and adds each table's range to the timestamp checks. The column schedule, the panel schedule and the row schedule each compute a `Cal` node from its timestamp input in place. The node has no state, so a snapshot of the program as Python runs it, where the column is an `input` node, has the same nodes and restores into the saved file's program. The C API gains no function.

**Tests.** `tests/test_calendar_fields_rust.py` covers the following.
- The compatibility fixture (`tests/calendar_fields_compat.py`, recorded on main at `471cfc4` before any change): 634 programs, unchanged except that the 79 with calendar fields now save as IR 24. The older fixtures' calendar strategies show the same, and only that.
- Every engine call of every calendar case (backtests, live streams, live panels, snapshot restores) made on the saved file's program too, bit for bit, snapshots crossing between the two and between engines.
- Every field from the saved file, through both schedules, against `calendar_field` on both sides of every offset change from 1970 to 2099 in ten zones, among them Lord Howe's 30-minute changes, Chatham's 45-minute offset, Tehran, Casablanca and São Paulo.
- The session fields with early closes, causality, the range on both engines, and files edited by hand.

`tests/test_saved.py` runs random time programs from their saved files in `weir-run`. The goldens `v24_calendar_fields` and `v24_calendar_fields_panel` were written once by the Python engine, and `cargo test` and the C smoke test reproduce them from the file alone. `v24_future` became `v25_future`.

