# Design: event inputs, joined as of the time they became known (LUC-84)

Status: **proposed**. Nothing here is built. The owner approves or changes D1–D14 before any phase starts. A throwaway prototype (§10, not committed) checked the visibility rule against a pandas oracle, ran the causality test against three planted leaks, and measured the leak on real Binance funding rates and on synthetic earnings. Warning codes below are provisional: designs 0019 to 0022 are being written at the same time, so codes and the IR version are numbered when each phase merges, as 0018 did.

## 1. Problem

Most research data beyond price bars arrives as **events**: an earnings report and its surprise, a quarter's fundamentals, a news item, an analyst's revision, a perpetual future's funding rate. Each has two times:

- **the period it describes** (the quarter ending 30 September, the eight hours before a funding settlement), and
- **the time it became known** (the press release at 16:05 on 24 October, the settlement at 08:00).

The second is often weeks after the first, and the data is often revised later still. The usual pandas join gets this wrong in three ways:

- **Joined on the period.** `merge_asof(bars, fundamentals, left_on="date", right_on="period_end")` puts Q3's earnings on 30 September, weeks before anyone knew them. On funding rates, labelling a settlement by the interval it covers puts the 08:00 rate on the 00:00 bar, eight hours early, and that rate is computed from the premium *during* those eight hours.
- **Joined on a date.** Many free datasets stamp a report with its date only. A report after the close on 24 October, read as 00:00 that day, is visible all day before it came out, and a market-on-close order on that day trades on it.
- **Joined on revised values.** A vendor's "latest" table holds restated figures, stamped with the date of the first print. The backtest trades on numbers that didn't exist yet.

Weir can't express events today. The workaround is a column built in pandas and passed as an input, which is where all three bugs live, outside every check Weir has. 0018 §10 left "inputs at their own times" as its own design; this is it.

**Goal:** event inputs that carry a "known at" time and join to bars causally by construction, so a value can't appear before it was public, in a backtest or live. Every guarantee holds and is tested: **backtest == live bit for bit**, **Rust == Python**, **no lookahead**, **no allocation or panic on the tick path** (0006 D6), and **old saved programs keep their exact outputs** (0006 D2).

### 1.1 Conventions this builds on

- **A row's timestamp is its bar's start, and its outputs are computed at its end, `t + bar`** (0003, 0018 §1.1). Orders decided then fill at the next bar's open (0014 §4). A market-on-close exit may read only the clock, the bar's open and earlier bars (W0106).
- **A higher bar becomes visible on the first row whose end reaches the bar's end: `t + bar >= end`** (0018 D4). Events use the same inequality with `known_at` in place of `end` (D3).
- **Every value has a clock, inferred** (0018 D7). A stateful op steps on its inputs' clock and holds its value in between; mixing clocks without `on=` is W0211. Events add one kind of clock: the event clock, which ticks once per event.
- **A lane steps only on its own rows** (0004 D2), and **live completeness is the caller's explicit, logged rule** (0004 D6): the engine never sees arrival times, and `backtest(live.log)` reproduces live.
- **The engines stay timezone-free** (0003 D3). Dates and time zones are resolved in Python, by `clock.py`.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | The input model | **An event input is a typed table, declared in the signal's signature: `eps: Events(actual=Price, estimate=Price, bar="1D", period=True)`.** Each row is one event: a required `known_at` (a timestamp), one column per declared field, and the optional `period` (the end of the period it describes) and `revision` columns. On a panel the table also has an `instrument` column (or a (known_at, instrument) index); a table without one, declared `scope="global"`, applies to every instrument (macro releases). `backtest(df, eps=table)` takes it as a keyword; live, `live.event("eps", known_at=..., actual=..., ...)` pushes one event between updates (D10). The engine receives the table as its own columns and keeps a cursor into it, never a column joined onto the bars. | (a) **A column precomputed in pandas** (today's workaround): the join, its key and its timing are outside Weir, which is the bug. (b) **Hidden derived columns computed in Python**, as calendar fields are (0003 D3): Rust couldn't run them (W0501), and live would need Python to join each event. (c) **Events as extra bar rows**, interleaved by time: rows would stop being bars, every rolling window would count events, and 0018's `bar=` spacing check would fail. |
| D2 | `known_at` that is a date | **A date is not a time. A `known_at` column of dates (`datetime.date`, `datetime64[D]`) is refused unless the declaration says what a date means: `dates="end", tz="America/New_York"` reads a date as the end of that local day, so it is visible from the first row whose end reaches the next local midnight.** A datetime column whose values are all at midnight (a date in disguise) warns **W0912** at runtime. Anything finer (before the open / after the close) the user builds as real timestamps in pandas. | (a) **Read a date as 00:00** (what `pd.to_datetime` does): a report after the close is visible all day before it came out (§7.2: Sharpe +5.09 against +2.62 for market-on-close orders). (b) **Infer timing from the data:** the time of day isn't in the data. |
| D3 | When an event becomes visible | **On the first row whose end reaches it: `t + bar >= known_at + delay`.** That row's outputs are computed at `t + bar`, when the event is public, and an order decided there fills at the next open, never before `known_at`. It is 0018's closing rule with `known_at` for `end`, so an event at 08:00 and a timeframe bucket ending at 08:00 appear on the same row. `delay=` (default 0) adds a publication or processing lag. A second, stricter visibility, **`eps.at_open`**, uses `t >= known_at + delay` (known when the bar opened), and only it may be read by `exit_on_close` (W0106, D9). `bar=` is required, as in 0018. | (a) **The next bar's open (`t >= known_at`) for everything:** one bar late for every event; on daily bars a day late. Kept as `at_open`, where it is needed. (b) **The arrival time, live:** not replayable from data, so backtest and live could never agree. (c) **Without `bar`, `t >= known_at` on the row's start but read at its close:** a different rule in each schedule. |
| D4 | The event clock | **Each event input has its own clock, which ticks once per event, in order of `known_at` (ties in table order).** Fields are values on it. Stateless ops on fields stay on it; stateful ops whose inputs are all on it step once per event: `lag(eps.actual, 4)` is four reports ago and `rolling_mean(eps.actual, 4)` the mean of the last four. When a row reads an event-clock value (`close / eps.book`), it sees the value after the last event visible at that row, held. Several events visible on one row all step, in order, before the row's own nodes run. It is 0018's clock inference with one difference: a timeframe ticks on rows, the event clock ticks on events, so two reports landing in one bar are two steps. An event-clock op that reads a bar-clock value (a price) is **W0214**: "the price when?" has no answer the engine can replay. | (a) **Step event-clock ops once per row on which events arrived** (0018's gate): two events in one bar would be one step, so `lag(x, 1)` would skip an event, and on daily bars three funding settlements would count as one. (b) **No composition, a fixed menu of event operators:** every indicator would need an event spelling, and `scan` couldn't run on events. |
| D5 | The operators | **The issue's list, mostly by composition:** **last value:** read a field (the last event's value as is, NaN if that event lacks it); `ffill(eps.estimate)` on the event clock skips NaN. **Time since the last event:** `eps.age`, a `Duration`: `t + bar - known_at` of the last visible event (never negative). **Count in a window:** `eps.count("90D")`, the visible events with `known_at` in `(t + bar - 90D, t + bar]`; `eps.count()` counts all. **N events ago:** `lag(eps.actual, n)` on the event clock. **What arrived on this row:** `eps.arrived` (Bool), `eps.new_count`, `eps.new_sum(x)` (the sum over events that became visible on this row, in event order; it is what funding needs, §8). Also `eps.known_at` and `eps.period` (`Time`, on the event clock). | (a) **Hold the last non-NaN value by default**, as 0018's accessors skip NaN: it would pair this quarter's actual with last quarter's estimate without saying so. (b) **`count` over the last N bars** only: `rolling_sum(eps.new_count, 20)` already says that; the time window is the one that needs the event times. |
| D6 | Revisions and restatements | **A table with a `period` column must say what it is: `vintage="pit"` (point in time: every row was known at its `known_at`; a revision is a later row for the same period) or `vintage="restated"` (final values stamped with the first print's time: a vendor's "latest").** There is no default (W0214). On a `"pit"` table, two per-period accessors make the choice explicit: `eps.first(x)` (the newest period's first print) and `eps.latest(x)` (the newest period, its latest revision known now), and `eps.period_ago(x, n, revisions="first" \| "latest")` for earlier periods. Values from a `"restated"` table have the type **`Restated[...]`**, and any value computed from one is too. A `Restated` value reaching a signal's output or a strategy's orders is **W0108** (lookahead along the revision axis) unless the signal opts in with `@signal(restated="allow")`, for research only: the results are marked, `explain()` says so, and `save()` refuses it (W0504), because live never sees restated values. | (a) **Trust the table** (pandas): the leak is invisible. (b) **Detect restatements from the data:** a restated value looks like any other number. (c) **Refuse restated tables outright:** some research only has them; marking every result is more useful than forbidding the study. |
| D7 | Panels | **Each instrument's events step its own lane** (0004 D2): its event-clock state, its visibility at its own rows. Events before an instrument's first row are all visible on that row (in order), so a listing starts with its history; events after its last row are never visible. Events for an instrument with no rows warn **W0914**. **A `scope="global"` input has one shared state**, not one per lane: its event-clock nodes read only event fields (D4), so they don't depend on the lane, and every lane present at a row has the same horizon `t + bar`, so it sees the same events. Each lane keeps only what it needs to say what arrived since its own last row. `cs_*` ops run on the bar clock over held values; `among=eps.age < days(120)` leaves out instruments whose data is stale. | (a) **A global table copied into every lane:** N copies of the same state and N times the work, for the same bits. (b) **Drop the history of an instrument listing mid-panel:** its `lag(eps.actual, 4)` would be NaN for a year, and a backtest would differ from the same instrument run alone. |
| D8 | Missing data | **NaN fields are data; missing rows are gaps.** An event with a NaN field still counts (`arrived`, `count`, `lag` steps) and its field reads NaN. Before an instrument's first event: fields, `age`, `known_at` and `period` are NaN, `count` and `new_count` 0, `arrived` false. A gap in the bars delays visibility to the lane's next row; `age` still measures from `known_at`, so staleness is visible. A `known_at` that is NaN or NaT is an error naming the row; a `known_at` before its `period` (known before the period ended) warns **W0913**, since it is usually a vendor error. Events are sorted by `known_at`, stably, so the table's order breaks ties. | Fill missing fields from the previous event (see D5 (a)); or drop events with a NaN field, which would change `count` and `lag` depending on which field is read. |
| D9 | Can events trigger orders? | **Yes, on the bar clock, with no new fill model.** `entry=where(eps.arrived & (surprise > 0.05), 1, 0)` decides at the row's end and fills at the next open, at or after `known_at + delay`. A market-on-close exit may only read `eps.at_open` values: a plain event value on a row may have become known after the bar opened (W0106, extended). With `delay=0` a fill can coincide with `known_at` (an event at 16:00 and a fill at the 16:00 open); `delay=` models the latency a real system has, and the README says to set it. | (a) **Events as their own tick in live:** an `update` with no bar would produce outputs at times the backtest has no row for. (b) **Fill at `known_at`:** a second fill model inside the bar, with a price that doesn't exist in bar data. |
| D10 | Live | **Events are pushed between ticks and take effect at the next `update` whose row reaches them.** `live.event(name, [instrument,] known_at=..., **fields)` validates and queues the event; it produces no output. `update(t, ...)` first makes visible, in order, every queued event with `known_at + delay <= t + bar`. An event pushed after its row was processed is **late**: it becomes visible on the next row, is reported (`live.late_events`, **W0911**), and is written to the event log with its effective time (the end of the row it was applied at), so `backtest(live.log, eps=live.event_log["eps"])` reproduces live bit for bit, and `reported_known_at` keeps the vendor's time. `known_at` must not go back within one input and instrument (rejected, state untouched). Events don't pass through the Assembler: they aren't part of a cross-section. | (a) **Drop late events** (the Assembler drops late ticks): an earnings report would be lost for good. (b) **Revise outputs already sent:** what was sent was sent; Weir doesn't repaint (0018 D6). (c) **The engine waits for events:** completeness of events is the caller's latency policy, like the Assembler's deadline; see §11. |
| D11 | The tick path and snapshots | **A fixed-capacity queue per event input (per lane), sized at start-up.** `Stream::push_event` never allocates: a full queue is `TickError::EventQueueFull`, and the event is rejected with the state untouched. The default capacity is 64; `reserve_events(input, n)` changes it at start-up. An update that consumes events steps the event-clock nodes in place, with no allocation. `eps.count("90D")` keeps the times in its window, the same documented exception as time windows (0006 D6), reserved by `reserve_time_windows`. **Snapshots** write the queue, the last `known_at` pushed, each event-clock kernel and the per-lane arrival counters, as new kernel tags under snapshot format 1 (new kernels only add tags). | (a) **A growable queue:** allocates on the tick path. (b) **Leave pending events out of snapshots,** as the Assembler's open timestamp is (0006 §11): the engine has accepted them, so they are state, and a restart would lose them silently. |
| D12 | Rust API and IR | **Saved programs carry their event inputs; Rust runs them with no Python.** IR: the next free version at merge (14 if no other design takes it first). It adds `event` declaration lines (name, fields with units, `bar`, `delay`, scope, whether `period` / `revision` are present), an event subprogram block per input (the event-clock nodes, run once per event, like a `scan` body), and one read op, `ev`, for base-clock reads (held value, age, count, arrived, new count, new sum, first / latest / period ago). Every other program keeps its version, text, fingerprint and outputs. Rust: `Program::event_inputs()`, `Program::backtest_events(inputs, events, out)`, `Stream::push_event(input, known_at, fields)`, the same on `PanelStream` with a lane. | (a) **Events computed in Python and fed to Rust as columns:** a Rust live process would need Python to join each event. (b) **No version bump:** an older engine would fail with a parse error, not 0006 D2's "upgrade" message. |
| D13 | Testing | **Causality is tested directly on events:** changing any event's value, or moving it later, never changes an output at a row whose end is before its `known_at`. Plus an independent pandas oracle (`merge_asof` on `t + bar`), prefix equality, Rust == Python, batch == live, snapshots, and planted leaks: the period join, a date read as 00:00, visibility one bar early (§6). | The causality test alone: it can't see a rule that is one bar *late*, which only the oracle catches (§10). |
| D14 | Validation | **Two examples, each with the naive join beside the correct one: funding rates on Binance perpetuals (real, free data) and post-earnings drift (synthetic).** The prototype's numbers are in §7: on ETH, a funding filter has a Sharpe of +0.31 joined correctly and +2.20 joined on the period. | Earnings on real data: free point-in-time earnings with announcement times are hard to find and their licences don't allow redistribution, so the case study would rest on data nobody can re-fetch. |

## 3. Semantics

### 3.1 Declaring an event input

```python
Events(*, bar, delay="0s", scope="instrument", period=False, revision=False, vintage=None,
       dates=None, tz=None, t=None, **fields)
```

- **`fields`**: name → unit, as input annotations take them: `actual=Price`, `rate=Ratio`, `sector=Category`, `flag=Bool`. A ticked price keeps its tick. At least one field.
- **`bar`**: the base bar length, as in `timeframe` and `session_close`. If the signal also has a `timeframe`, both must give the same `bar` (W0214). `backtest` checks that no two rows of an instrument are closer than `bar`, and live rejects such an update (0018 §3.6), because a `bar` longer than the real bars makes events visible early.
- **`delay`**: a duration added to every `known_at`.
- **`scope`**: `"instrument"` (one table per instrument on panels; on a single instrument, the table) or `"global"` (one table for all instruments).
- **`period`, `revision`**: whether the table has these columns. `period` is a `Time` (the period's end). `revision` is a whole number that must not decrease within a period, in `known_at` order (a `ValueError` naming the row otherwise); it is only checked, since a period's first print is its first event by `known_at`.
- **`vintage`**: required when `period=True` (D6).
- **`dates`, `tz`**: how to read a `known_at` of dates (D2). `dates="end"` is the only value.
- **`t`**: the signal's `Time` input, optional when it has exactly one (W0207's rule). A signal with an event input must have a `Time` input.

The declaration is an annotation, so the signature says what the signal reads:

```python
@signal
def pead(t: Time, close: Price,
         eps: Events(actual=Price, estimate=Price, bar="1D", period=True, vintage="pit")) -> Ratio:
    ...
```

### 3.2 Visibility, exactly

For an event `e` and a row at `t` with bar length `bar`:

| Accessor family | `e` is visible on the row when | Who may read it |
|---|---|---|
| plain (`eps.actual`, `eps.age`, ...) | `t + bar >= known_at + delay` | everything except `exit_on_close` |
| `eps.at_open.*` | `t >= known_at + delay` | everything, `exit_on_close` included |

- Equality is visible, as in 0018 D4: a settlement at 08:00 is visible on the 07:00–08:00 bar, computed at 08:00.
- **Exactness.** `known_at`, `delay`, `t` and `bar` are whole microseconds below 2^53, so the sum and the comparison are exact and identical in both engines.
- **Vendor timestamps are taken as they are.** About a third of Binance's funding `calc_time`s are a few milliseconds after the hour (up to 29 ms, §7.1), so those settlements become visible one hourly bar later than the round ones. That is correct for a time the vendor says the value was computed, and the README says so. Weir doesn't round.
- **Daily bars labelled by date** (`t` = the date at 00:00, `bar="1D"`) work: a report at 16:05 New York on day D is visible on row D (end: midnight UTC, after 16:05 New York), and the order fills at D+1's open. A market-on-close order on day D can't read it, because `at_open` needs `t >= known_at`.

### 3.3 One row, exactly

For each event input, on each row of a lane (both schedules):

1. **Horizon.** `h = t + bar` (and `h_open = t` for `at_open`, which has its own cursor and state).
2. **Make visible.** Take, in order, every queued event with `known_at + delay <= h`. For each one: run the event-clock nodes on its fields (the event subprogram, D4), update the period state (§3.5), push its `known_at` into the count windows, and count it.
3. **Expire.** Drop from each count window the times `<= h - window`.
4. **Read.** Base-clock reads see the state after step 2: held event-clock values, `age = h - known_at` of the last event, `count`, `arrived` (an event was taken at step 2), `new_count` and `new_sum` (over the events taken at step 2; `new_sum` adds in event order with Neumaier compensation, NaN if no event or only NaNs).
5. The row's own nodes run.

**The rule behind it, which can be checked without the engine:** row *t* sees exactly the events with `known_at + delay <= t + bar`. The oracle (§6) builds every accessor from the event table with pandas and joins it with `merge_asof` on `t + bar`. The prototype's row schedule matched it on 200 random cases (§10).

In a backtest the event table is known in advance, so step 2 is a forward cursor. Live, it is the queue: the events pushed before the `update` call. The only difference is a late event (D10), which the event log records with the time it took effect.

### 3.4 Accessors

| Accessor | Clock | Value | Unit |
|---|---|---|---|
| a field (`eps.actual`) | event | the event's value | declared |
| `eps.known_at`, `eps.period` | event | the event's times (`known_at` after `delay`) | `Time` |
| `eps.age` | bar | `t + bar - known_at` of the last visible event; NaN before any | `Duration` |
| `eps.count()`, `eps.count("90D")` | bar | visible events, in all or with `known_at` in `(t + bar - w, t + bar]` | `Ratio` |
| `eps.arrived` | bar | at least one event became visible on this row | `Bool` |
| `eps.new_count`, `eps.new_sum(x)` | bar | count / sum over the events that became visible on this row; `x` on the event clock | `Ratio` / `x`'s |
| `eps.first(x)`, `eps.latest(x)` | event | the newest period's first print / latest revision (§3.5) | `x`'s |
| `eps.period_ago(x, n, revisions=)` | event | the period `n` before the newest, as first printed or as known now | `x`'s |
| `eps.at_open.<any of the above>` | — | the same, with `t >= known_at + delay` | — |

Event-clock values read on the bar clock are held: the value after the last visible event. On the event clock, everything composes as in 0018 §3.5: `lag`, `rolling_*`, `ema`, `scan`, `ffill`, `diff`, `bars_since` (here "events since") step once per event.

### 3.5 Revisions

On a `vintage="pit"` table with `period`, each row is one event, revisions included. The event clock ticks on every one, so `eps.actual` read on a row is the latest event's value, which may be a revision of an *older* period. Most strategies want the newest period instead, so the per-period accessors keep, per instrument:

- the newest period seen and, for it, the first value and the latest value of each field they read;
- for `period_ago(x, n, ...)`, a ring of the last `n + 1` periods with both values, fixed size, set at compile time. A revision for a period in the ring updates its latest value; one for a period older than the ring is ignored (documented); a first print for a period between two in the ring is inserted in order.

`first` and `latest` tick when their value changes. `explain()` prints the choice: `eps.first(actual)`, `eps.latest(actual)`. Both are causal; they answer different questions ("what was reported", "what is believed now"). Mixing them is allowed and sometimes the point: `eps.latest(actual) - eps.first(actual)` is the revision so far.

On a `vintage="restated"` table there is no first print to recover, and every field is `Restated`. The taint propagates through every op, stateless and stateful, as 0018's developing flag does (W0213). A `Restated` value may be computed with, plotted and inspected, but reaching an output or `Orders` is W0108 unless `@signal(restated="allow")`; then `Result.restated` is true, `stats()` prints "not point in time" above its numbers, and `save()` / `saved_ir()` raise W0504.

### 3.6 Why this can't look ahead

Every event value on row *t* comes from events with `known_at + delay <= t + bar`, the instant the row's outputs are computed, and is computed by stepping through those events in order. Which events those are depends on *t*, `bar`, `delay` and each event's own `known_at`, never on another row, a period, or a later event. An order decided on the row fills at `t + bar` or later. So the period join can't be written: there is no way to make an event visible by its `period`, which is only a value. Nor can the date join: a date is refused unless its meaning is declared.

Ways to look ahead that remain, all about declaring the data:

- **A wrong `known_at`** (a vendor's time that is too early, or a "first print" table that is really restated). Weir can't see it; W0912 and W0913 catch the common shapes, and the README lists them.
- **A `bar=` longer than the bars,** caught by the spacing check (§3.1).
- **A `restated` table declared `pit`.** Only the declaration distinguishes them.

### 3.7 Mistakes and what happens

| Pattern | Result |
|---|---|
| `eps.actual` on any row | the last report visible at that row's end; NaN before the first |
| `lag(eps.actual, 4)` | four reports ago, stepping per event |
| `rolling_mean(eps.actual - close, 4)` | **W0211**: mixed clocks; the hint offers `on=eps` and `on="bar"` |
| `rolling_mean(eps.actual / close, 4, on=eps)` | **W0214**: an event-clock op reading a price |
| `exit_on_close=eps.arrived` | **W0106**; the hint names `eps.at_open.arrived` |
| `Events(...)` with `period=True` and no `vintage=` | **W0214** |
| a `known_at` column of dates without `dates=` | `ValueError` naming the column |
| `known_at` all at midnight | **W0912** runtime warning |
| a `Restated` value in an output or `Orders` | **W0108** |
| `known_at` before `period` | **W0913** runtime warning |
| events for an instrument with no rows | **W0914** runtime warning |
| `known_at` going back in a live push | rejected, state untouched |
| an event pushed after its row was processed | late: applied on the next row, **W0911**, logged with its effective time |
| a full event queue | `TickError::EventQueueFull`, rejected, state untouched |

## 4. API sketch

```python
from weir import signal, strategy, Orders, Events, Time, Price, Ratio, Bool, where, days, cs_rank, rolling_mean, rolling_std

@signal
def pead(t: Time, close: Price,
         eps: Events(actual=Price, estimate=Price, bar="1D", delay="5min",
                     period=True, vintage="pit")) -> {"surprise": Ratio, "fresh": Bool}:
    reported = eps.first(eps.actual)                       # the newest quarter, as first reported
    surprise = (reported - eps.first(eps.estimate)) / close
    return {"surprise": surprise, "fresh": eps.age < days(40)}

pead.backtest(bars, eps=eps_table)          # eps_table: known_at, actual, estimate, period (and instrument on a panel)

@signal
def momentum_of_surprises(t: Time, eps: Events(actual=Price, estimate=Price, bar="1D")) -> Ratio:
    s = eps.actual - eps.estimate                  # on the event clock
    return rolling_mean(s, 4) / rolling_std(s, 4)  # the last four reports, stepping per event

@strategy(...)
def funding_filter(t: Time, open: Price, high: Price, low: Price, close: Price,
                   funding: Events(rate=Ratio, bar="1h")) -> Orders:
    hot = funding.rate >= 0.0001                   # the last settled rate, from its settlement
    return Orders(entry=where(hot, 1.0, 0.0), exit=where(hot, 0.0, 1.0))

# panels: one table, an instrument column; ranks over instruments with recent reports
@signal
def surprise_rank(t: Time, close: Price, eps: Events(actual=Price, estimate=Price, bar="1D")) -> Ratio:
    return cs_rank((eps.actual - eps.estimate) / close, among=eps.age < days(60))

# live
live = pead.live()
live.warmup(history, eps=eps_history)
live.event("eps", known_at=ts, actual=1.32, estimate=1.20, period=q_end)   # no output
out = live.update(t=bar_t, close=101.5)                                     # sees it if bar_t + 1D >= ts + 5min
assert pead.backtest(live.log, eps=live.event_log["eps"]).equals(recorded)

panel = surprise_rank.live(universe=["AAPL", "MSFT"])
panel.event("eps", "AAPL", known_at=ts, actual=1.32, estimate=1.20)
```

- **`backtest`** takes event tables as keywords named after the inputs: a DataFrame (pandas, Polars or Arrow, as bar input) with a `known_at` column or a `DatetimeIndex` named `known_at`. `known_at` and `period` go through `clock.to_us` (time-zone aware, naive = UTC), and dates through `dates=` (D2).
- **Results:** `res.events["eps"]` lists, per event, the row it became visible on, which is what a user checks first when a backtest looks too good.
- **`warmup(history, eps=...)`** feeds the bars through `update` with the events pushed in `known_at` order between them, exactly as the backtest's cursor would see them.
- **Rust:**

  ```rust
  let eps = program.event_input("eps").unwrap();          // fields, units, scope, bar, delay
  let mut stream = program.stream();
  stream.reserve_events(eps, 256);
  stream.push_event(eps, known_at, &[1.32, 1.20, q_end])?; // fields in declared order, then period
  stream.update_into(&row, &mut outs)?;                    // makes it visible if its time has come
  program.backtest_events(&cols, &[EventColumns { known_at: &k, fields: &[&a, &e], period: Some(&p),
                                                  revision: None, lane: None }], &mut out)?;
  ```

  `PanelStream::push_event(input, lane, known_at, fields)`; a global input takes no lane. C: `weir_stream_push_event` and `weir_panel_stream_push_event`, with `WeirTickError` kinds for a full queue, a time going back, a wrong field count.

## 5. Engine plan

### 5.1 Python (`expr.py`, `compiler.py`, `events.py`, `engine_py.py`, `clock.py`, `panel.py`, `live.py`)

- **A new module, `events.py`:** the `Events` declaration and its handle; accessors that build event-clock and `ev` read nodes; the per-period state; table validation (sorting, `known_at` and `period` through `clock.to_us`, the revision check, W0912 to W0914). `clock.py` gains `dates_to_us(dates, tz, at="end")`, the single implementation of D2 for both schedules.
- **`expr.py`:** the event clock joins 0018's clock inference: fields are on `eps`; the rules of 0018 §3.5 then hold unchanged, plus W0214 for an event-clock op with a bar-clock input. The `Restated` taint is a flag on `Expr`, inferred in the constructor like the developing flag.
- **`compiler.py`:** an event subprogram per input (its nodes, in order), and `ev` read nodes in the main program. `explain()` prints `ev[eps].actual`, `lag[eps](…, 4)`, `ev[eps].age`.
- **`engine_py.py`:** the `EventSource` kernel (§3.3: the queue or cursor, the subprogram, the period state, count windows, arrival counters) with `save` / `load`. **Row schedule:** step 2 runs the subprogram per event. **Column schedule:** the subprogram runs column-wise over the event table (it is an ordinary program over event rows), then one forward pass maps each row to its last visible event, and reads gather from the event-level columns. Both call the same `step`.
- **`panel.py`:** event tables in the long layout: each event's lane from the bar panel's lane order (`Grid`), W0914 for instruments without a lane, events ordered within each lane by `known_at`.
- **`live.py`:** `event()`, the queue, late events and their restamping, `event_log`, `late_events`, and `warmup(..., eps=)`; the same on `LivePanel` and live strategies.

### 5.2 IR (the next free version)

- `event <id> <name> scope <instrument|global> bar <us> delay <us> period <0|1> revision <0|1> fields <n>` and `field <id> <j> <name> <unit>` lines, after `inputs` (and `lanes 1`, and calendar tables) and before `nodes`.
- `evprog <id> <n>` followed by `n` nodes: the event subprogram, run once per event. Its sources are `evf <id> <j>` (field *j*), `evk <id>` (`known_at`) and `evp <id>` (`period`); stateful nodes inside step once per event; the parser refuses a reference to a main-program node (W0214 in the compiler).
- `ev <id> <kind> [<evprog node>] [n] [mode]` in the main program: kinds `held`, `age`, `count` (with the window in µs, 0 for all), `arrived`, `newcount`, `newsum`, `first`, `latest`, `ago`; `mode` 0 for the plain visibility, 1 for `at_open`.
- A program is written at this version only if it has an event input. **Fingerprint:** the declarations and the subprograms are fingerprinted; unchanged for programs without events.

### 5.3 Rust (`kernels.rs`, `stream.rs`, `batch.rs`, `panel.rs`, `ir.rs`, `snapshot.rs`, `lib.rs`)

- **`EventSource`** in `kernels.rs`, line by line from Python, with a fixed-capacity ring as the queue (allocated when the stream is built, resized only by `reserve_events`), the subprogram's node values and kernels, the period ring, and the count windows (`VecDeque`, the time-window exception). Under the module's lints: no `unwrap`, no `panic`.
- **`push_event`** checks the input index, the field count, `known_at` (not NaN, whole µs below 2^53, not before the last pushed) and the queue's room, in that order, before touching anything. The checks are numbers only; `TickError` holds no heap data.
- **`stream::run_range`:** before the row's nodes, each `EventSource` takes its visible events (§3.3). **`batch.rs`:** the subprogram over the event columns with the existing column code, then the forward map. **`panel.rs`:** per-lane sources stepped on each lane's rows; a global source stepped once per row, read by every present lane, with one arrival counter per lane.
- **Snapshots:** `EventSource` writes its queue (count, then each event's time and fields as `f64` bits), its last pushed time, the subprogram's kernel states, the period ring, the count windows and the arrival counters. `load` checks the queue against its capacity, the times sorted, the counts consistent (0006 §10's rule).
- **C:** the push functions, `weir_stream_reserve_events`, and the new `WeirTickError` kinds; `header.rs` and `smoke.c` pin the prototypes.

## 6. Testing

- **The guarantees, extended.** The random program generator draws event inputs (1–3 fields, `period` and revisions sometimes, `delay`, global or per instrument) and accessors of every kind, stateful ops on the event clock, `scan` on it, and mixes with bar-clock values. Random event tables have ties, events exactly on bar ends and on bar starts, bursts of many events in one bar, events before the first row and after the last, NaN fields, revisions out of `period` order. On every program:
  - **Rust == Python**, bit for bit, on single instruments and on dense and long panels;
  - **batch == live:** `Stream` / `PanelStream` with events pushed between rows, Python's row schedule, `warmup`, and `backtest(live.log, events=live.event_log)` with random late pushes;
  - **causality, on events:** for a random event, changing its value or moving its `known_at` later leaves every output at a row with `t + bar < known_at + delay` unchanged (and `t < known_at + delay` for `at_open`); deleting a later event too;
  - **prefix equality:** the backtest of rows `[0, k]` with the events published by row *k*'s end equals the first `k + 1` outputs of the full backtest;
  - **causality on bars** (0004 / 0018's tests) still holds.
- **An independent oracle (pandas):** event-level columns built from the table with pandas (`shift` for `lag`, `rolling` for windows, `groupby("period")` for first and latest prints, cumulative counts), then `merge_asof(rows, events, left_on=t + bar, right_on=known_at + delay, direction="backward")`, and `new_sum` / `new_count` from the events between two rows' matches. Bit for bit, sums against an event-order Neumaier oracle.
- **Hand cases:** an event exactly at a bar's end (visible) and one µs after (the next bar); three funding settlements in one daily bar (`new_count` 3, `lag` three steps); a report after the close on a date-labelled daily bar (fills next open; `at_open` can't see it); a date-only `known_at` with `dates="end"` across a DST change; a revision of the previous quarter after the new one is out (`latest` unchanged, `period_ago(…, 1, "latest")` changed); a listing that starts with four past reports; a global CPI table on a panel with gaps; a late live event; a full queue.
- **Diagnostics:** each row of §3.7.
- **Planted bugs,** each caught and then reverted (Rust behind `cfg(test)`, Python with `PlantedBugs`):
  - **the period join** (visibility on `period` instead of `known_at`): the causality test (188 of 200 random cases in the prototype);
  - **a date read as 00:00** (`dates="end"` ignored): the DST hand case and the causality test on date tables;
  - **visibility one bar early** (`t + 2·bar >= known_at`): the causality test (117 of 200);
  - **visibility one bar late** (`t >= known_at` for plain accessors): the oracle (every case); the causality test can't see it;
  - **two events in one bar stepped once:** the oracle for `lag` and `new_count`;
  - **`new_sum` summed in another order:** the event-order oracle, on planted order-sensitive sums;
  - **a late event dropped, or applied without restamping:** `backtest(live.log, ...)` == live;
  - **the queue left out of a snapshot:** the split-point test with events pending at the split;
  - **a global source stepped once per lane:** Rust == Python and the global hand case;
  - **the `Restated` taint lost through an op** (one op per test): W0108 tests over every op;
  - **`exit_on_close` allowed to read plain event values:** the W0106 test.
- **No allocation:** pushes and updates over 10,000 ticks with events of every kind, after `reserve_events`; a full queue rejected without allocating. **Fuzz:** `push_event` interleaved with `update` (any bits, any order), and `from_ir` / `restore` learn the new lines and tags.
- **Compatibility:** every golden file unchanged; new goldens `vN_events.golden` (fields, `lag`, windows, `new_sum`, ties, revisions) and `vN_events.panel-golden` (per-instrument and global inputs, listings, gaps), generated once.

## 7. Validation

### 7.1 Funding rates on Binance perpetuals (real data)

BTCUSDT and ETHUSDT USD-M perpetuals, 1 January 2023 to 31 December 2025, from Binance's public archive (`data.binance.vision`, `futures/um/monthly/klines/…/1h` and `…/fundingRate`): 26,304 hourly bars and 3,288 funding settlements per symbol, all eight-hourly. The file's `calc_time` is the settlement time, when the rate is fixed and known; `last_funding_rate` is the rate. The rule: **long the perpetual from the next open while the last settled funding rate is at or above the 0.01% base rate**, flat otherwise. Open-to-open returns, 0.04% per side, and the funding a long pays at each settlement on the position held then. Sharpe from daily returns with its 95% interval.

| Symbol | Join | Sharpe (95% CI) | Return |
|---|---|---|---:|
| BTC | buy and hold, paying funding | +1.26 | +317% |
| BTC | **this design** (`t + bar >= known_at`) | **+0.08** (−1.05 to +1.21) | −7% |
| BTC | `at_open` (`t >= known_at`, one bar later) | +0.05 | −10% |
| BTC | **naive: labelled by the period it covers** | **+1.09** (−0.05 to +2.22) | +147% |
| ETH | buy and hold, paying funding | +0.65 | +90% |
| ETH | **this design** | **+0.31** (−0.82 to +1.45) | +15% |
| ETH | `at_open` | +0.39 | +25% |
| ETH | **naive: labelled by the period it covers** | **+2.20** (+1.07 to +3.34) | +1,104% |

Both filters are in the market about 41% of the time with about 190 entries. The naive join labels the 08:00 settlement with 00:00, the start of the interval it covers, the way a resampled table is labelled. The rate is the average premium of the perpetual over that interval, so at 00:00 the naive filter "knows" whether the next eight hours will rally. Correctly timed, the filter is worth nothing on BTC and loses to buy-and-hold on both; joined on the period, ETH's interval is far from zero. About a third of the `calc_time`s are a few milliseconds after the hour (§3.2), which is why this design and `at_open` differ only slightly.

### 7.2 Post-earnings drift (synthetic)

200 stocks over 2,520 sessions. Each quarter a stock reports 25–45 sessions after the quarter's end, before the open (08:00) or after the close (16:05), at random. The surprise moves the next open by 2% per unit and then drifts 0.04% per unit per session for 40 sessions. The rule: long the stocks whose latest surprise is above +1 and short those below −1, for 40 sessions after it becomes visible, equal weight. The correct Sharpe is high because the data plants a drift; the point is the gap.

| Join | Orders | Sharpe (95% CI) |
|---|---|---|
| **this design** | next open | **+2.47** (+1.85 to +3.09) |
| naive: joined on the period's end | next open | +3.93 (+3.30 to +4.56) |
| naive: a date read as 00:00 | next open | +3.00 (+2.38 to +3.63) |
| this design, `at_open` | market on close | +2.62 (+2.00 to +3.25) |
| naive: a date read as 00:00 | market on close | **+5.09** (+4.46 to +5.73) |

The period join trades on the surprise before the jump. A date read as 00:00 gains one session of drift with next-open fills, and the whole overnight jump with market-on-close fills, which is why D9 lets `exit_on_close` read only `at_open` values and D2 refuses bare dates.

### 7.3 In the repository

- **A test** on synthetic data for each example: Weir's version equals the pandas oracle bit for bit; the naive versions differ and fail the causality test.
- **The funding filter in a case study:** a new section of `case-studies/crypto-intraday/`, whose fetch script gains the archive's perpetual klines and funding files (it fetches spot data today), with the naive join computed in pandas and labelled as the bug, and the README section on event inputs quoting it.
- **The PEAD example** as `examples/earnings_drift.py`, on its synthetic generator.

## 8. Funding rates and design 0022 (margin and financing)

0022 needs funding as a cash flow: at each settlement, a position pays or receives `position × mark × rate`. Events give it that without a new mechanism:

- **The table:** `funding: Events(rate=Ratio, mark=Price, bar=...)`, one per instrument, `known_at` = the settlement time. Binance's archive has the rate; the mark price at settlement comes from its mark-price klines or the REST history. An interval that changes (some symbols moved from 8 to 4 or 1 hour) needs nothing: events have no schedule.
- **The charge on a row** is `funding.new_sum(funding.rate * funding.mark)` per unit of position: the settlements that became visible on this row. With 1-hour bars that is at most one; with daily bars, three. Because a bar's settlement at `T` is visible on the row whose end reaches `T`, the position charged is the one held during that bar, which is the position held at `T`: a fill at `T`'s open comes after. In a gap the broker doesn't trade, so the position over the gap is the one charged at the next row. This is exactly what 0022's broker should read as its per-row financing input.
- **Order of work.** If 0022 ships first, its broker can take that per-row input as a plain column, defined as "the sum over settlements with `T` in (the previous row's end, this row's end]", precomputed in pandas. When events land, the same column comes from `new_sum` with the same bits, and the README's pandas recipe is retired.
- **Signals on funding** (the carry rule in §7.1) and **borrow rates** for margin (a posted daily rate, `scope="global"` or per asset) are ordinary event inputs.
- **Predicted funding** (the rate shown before settlement) is a different series with its own `known_at`s, and is a separate event input, never a substitute for the settled one.

## 9. Phases

Each phase is a PR that leaves main green.

1. **Python reference, backtests:** `Events`, the event clock and every accessor, `at_open`, revisions and `Restated`, W0108 / W0214 / W0912–W0914 and the W0106 extension, `dates=`, the oracle, causality and prefix tests, single instruments and panels (per-instrument and global). `engine="auto"` sends event programs to Python; `save()` refuses them (W0503's pattern).
2. **Live in Python:** `event()`, the queue, late events and the event log, `warmup`, live panels and strategies, snapshots in the reference engine, batch == live.
3. **Rust and the IR:** `EventSource`, `push_event`, `reserve_events`, both schedules, panels, snapshots, the C ABI, goldens, no-allocation and fuzz targets, Rust == Python. `engine="auto"` sends them to Rust.
4. **Validation:** §7 in the case study and the example, README section; the financing input of 0022 switched to `new_sum` if 0022 has shipped.

## 10. The prototype (not committed)

Three throwaway scripts, about 400 lines, kept outside the repository:

- **A reference kernel** of §3.3 for one event input (`last`, `lag` by one event, `age`, a count window, `arrived`, `new_sum`; plain and `at_open`; `delay`), stepped row by row with events pushed as live would push them, against an **independent batch path** built with pandas (`merge_asof` on `t + bar` over event-level columns). On 200 random cases (hourly rows with gaps, 60 events each, ties, events exactly on bar ends, events before the first row, NaN values) they matched bit for bit, and on 100 random prefixes the prefix test held.
- **Causality** (change one event's value, or move it later; check every row before its `known_at`): 0 violations in 200 cases for this design. Planted bugs: the **period join** failed 188 of 200, **visibility one bar early** 117 of 200, and **one bar late** passed causality, as it must, and failed the oracle in all 200. The test plan needs both checks.
- **The funding study** of §7.1 on the downloaded archive, and **the synthetic drift study** of §7.2.

## 11. Out of scope

- **Event-driven updates:** an event between bars produces no output until the next row (D9, D10). Strategies that must react inside a bar need ticks as bars.
- **Waiting for events live:** a deadline that holds a row until its events have arrived is the caller's latency policy (like the Assembler's), not the engine's. A later option, logged like the Assembler's closes.
- **Event-time prices:** "the price when the report came out" needs the bars at the event's time inside the event subprogram (W0214 in v1). `where(eps.arrived, close, NAN)` forward-filled on the bar clock is the row-level version.
- **Text:** news enters as numbers or `Category` codes computed outside Weir, with their own `known_at`.
- **Curating data:** Weir checks the shapes it can (W0912, W0913) but doesn't know whether a vendor's `known_at` is honest, or whether a table declared `pit` really is.
- **Labels for machine learning** (LUC-90, which this design blocks): labels are future values by nature; their own design will define them on top of events and `known_at`.
- **Scheduled events known in advance** ("earnings in three days"): the schedule is itself an event (the date was announced at some `known_at`), with the date as a field. No special support.
