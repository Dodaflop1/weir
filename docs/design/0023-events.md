# Design: event inputs, joined as of the time they became known (LUC-84)

Status: **Approved** by the owner (8 December 2026), with every decision as recommended. **Phase 1 built** (the Python reference, for backtests, LUC-112, §12). **Phase 2 built** (live in the Python reference, LUC-123, §13). **Phase 4 built** (validation, `res.events`, the README section and the VIX guide, LUC-136, §14). A throwaway prototype (§10, not committed) checked the visibility rule against a pandas oracle, ran the causality test against three planted leaks, and measured the leak on real Binance funding rates and on synthetic earnings. Warning codes and the IR version follow the wave 1 coordinator's allocation for designs 0019 to 0023 (compile errors W0220–W0225, runtime warnings W0917–W0919, IR 17); they stay provisional until each phase merges, as 0018's did. Revised after review: late events, the live timing contract, the codes and the funding charge (§8).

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

- **A row's timestamp is its bar's start, and its outputs are computed at its end, `t + bar`** (0003, 0018 §1.1). Orders decided then fill at the next bar's open (0014 §4). A market-on-close exit may read only the clock, the bar's open and earlier bars (W0106). This design makes the second half a contract for live: **`update(t)` is called once the row has ended**, at or after its end (D3); for a session market that end is the session's close, not `t + 1D` (§3.2).
- **A higher bar becomes visible on the first row whose end reaches the bar's end: `t + bar >= end`** (0018 D4). Events use the same inequality with `known_at` in place of `end` (D3).
- **Every value has a clock, inferred** (0018 D7). A stateful op steps on its inputs' clock and holds its value in between; mixing clocks without `on=` is W0211. Events add one kind of clock: the event clock, which ticks once per event.
- **A lane steps only on its own rows** (0004 D2), and **live completeness is the caller's explicit, logged rule** (0004 D6): the engine never sees arrival times, and `backtest(live.log)` reproduces live.
- **The engines stay timezone-free** (0003 D3). Dates and time zones are resolved in Python, by `clock.py`.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | The input model | **An event input is a typed table, declared in the signal's signature: `eps: Events(actual=Price, estimate=Price, bar="1D", period=True)`.** Each row is one event: a required `known_at` (a timestamp), one column per declared field, and the optional `period` (the end of the period it describes) and `revision` columns. On a panel the table also has an `instrument` column (or a (known_at, instrument) index); a table without one, declared `scope="global"`, applies to every instrument (macro releases). `backtest(df, eps=table)` takes it as a keyword; live, `live.event("eps", known_at=..., actual=..., ...)` pushes one event between updates (D10). The engine receives the table as its own columns and keeps a cursor into it, never a column joined onto the bars. | (a) **A column precomputed in pandas** (today's workaround): the join, its key and its timing are outside Weir, which is the bug. (b) **Hidden derived columns computed in Python**, as calendar fields are (0003 D3): Rust couldn't run them (W0501), and live would need Python to join each event. (c) **Events as extra bar rows**, interleaved by time: rows would stop being bars, every rolling window would count events, and 0018's `bar=` spacing check would fail. |
| D2 | `known_at` that is a date | **A date is not a time. A `known_at` column of dates (`datetime.date`, `datetime64[D]`) is refused unless the declaration says what a date means: `dates="end", tz="America/New_York"` reads a date as the end of that local day, so it is visible from the first row whose end reaches the next local midnight.** A datetime column whose values are all at midnight (a date in disguise) warns **W0918** at runtime. Anything finer (before the open / after the close) the user builds as real timestamps in pandas. | (a) **Read a date as 00:00** (what `pd.to_datetime` does): a report after the close is visible all day before it came out (§7.2: Sharpe +5.09 against +2.62 for market-on-close orders). (b) **Infer timing from the data:** the time of day isn't in the data. |
| D3 | When an event becomes visible | **On the first row whose end reaches it: `end(t) >= known_at + delay`, where `end(t) = t + bar`, or the close of the session containing `t` with `bar="session", calendar=...` (§3.2).** That row's outputs are computed at its end, when the event is public, and an order decided there fills at the next open, never before `known_at`. **Live, `update(t)` must be called at or after `end(t)`**: events published by then and pushed before the call are on time; the Python live wrapper warns (**W0919**) when its clock says an update came early. It is 0018's closing rule with `known_at` for `end`, so an event at 08:00 and a timeframe bucket ending at 08:00 appear on the same row. `delay=` (default 0) adds a publication or processing lag. A second, stricter visibility, **`eps.at_open`**, uses `t >= known_at + delay` (known when the bar opened), and only it may be read by `exit_on_close` (W0106, D9). `bar=` is required, as in 0018. | (a) **The next bar's open (`t >= known_at`) for everything:** one bar late for every event; on daily bars a day late. Kept as `at_open`, where it is needed. (b) **The arrival time, live:** not replayable from data, so backtest and live could never agree. (c) **Without `bar`, `t >= known_at` on the row's start but read at its close:** a different rule in each schedule. (d) **`t + 1D` for date-labelled daily stock bars:** the row would end at midnight while live updates at the 16:00 close, so every report between the close and midnight would be visible in the backtest and late live. |
| D4 | The event clock | **Each event input has its own clock, which ticks once per event, in order of effective time `e` and then sequence (D10; in a backtest `e = known_at + delay` and the sequence is the table's order).** Fields are values on it. Stateless ops on fields stay on it; stateful ops whose inputs are all on it step once per event: `lag(eps.actual, 4)` is four reports ago and `rolling_mean(eps.actual, 4)` the mean of the last four. When a row reads an event-clock value (`close / eps.book`), it sees the value after the last event visible at that row, held. Several events visible on one row all step, in order, before the row's own nodes run. It is 0018's clock inference with one difference: a timeframe ticks on rows, the event clock ticks on events, so two reports landing in one bar are two steps. An event-clock op that reads a bar-clock value (a price) is **W0224**: "the price when?" has no answer the engine can replay. | (a) **Step event-clock ops once per row on which events arrived** (0018's gate): two events in one bar would be one step, so `lag(x, 1)` would skip an event, and on daily bars three funding settlements would count as one. (b) **No composition, a fixed menu of event operators:** every indicator would need an event spelling, and `scan` couldn't run on events. |
| D5 | The operators | **The issue's list, mostly by composition:** **last value:** read a field (the last event's value as is, NaN if that event lacks it); `ffill(eps.estimate)` on the event clock skips NaN. **Time since the last event:** `eps.age`, a `Duration`: `end(t) - e` of the last visible event (never negative). **Count in a window:** `eps.count("90D")`, the visible events with `e` in `(end(t) - 90D, end(t)]`; `eps.count()` counts all. **N events ago:** `lag(eps.actual, n)` on the event clock. **What arrived on this row:** `eps.arrived` (Bool), `eps.new_count`, `eps.new_sum(x)` (the sum over events that became visible on this row, in event order; it is what funding needs, §8). Also `eps.known_at` (the effective time `e`, so `delay` included) and `eps.period` (`Time`, on the event clock). One time is used everywhere, so `age`, `count`, `at_open` and `eps.known_at` always agree. | (a) **Hold the last non-NaN value by default**, as 0018's accessors skip NaN: it would pair this quarter's actual with last quarter's estimate without saying so. (b) **`count` over the last N bars** only: `rolling_sum(eps.new_count, 20)` already says that; the time window is the one that needs the event times. |
| D6 | Revisions and restatements | **A table with a `period` column must say what it is: `vintage="pit"` (point in time: every row was known at its `known_at`; a revision is a later row for the same period) or `vintage="restated"` (final values stamped with the first print's time: a vendor's "latest").** There is no default (**W0223**). On a `"pit"` table, two per-period accessors make the choice explicit: `eps.first(x)` (the newest period's first print) and `eps.latest(x)` (the newest period, its latest revision known now), and `eps.period_ago(x, n, revisions="first" \| "latest")` for earlier periods. Values from a `"restated"` table have the type **`Restated[...]`**, and any value computed from one is too. A `Restated` value reaching a signal's output or a strategy's orders is **W0220** (lookahead along the revision axis) unless the signal opts in with `@signal(restated="allow")`, for research only: the results are marked, `explain()` says so, and `save()` refuses it (**W0221**), because live never sees restated values. | (a) **Trust the table** (pandas): the leak is invisible. (b) **Detect restatements from the data:** a restated value looks like any other number. (c) **Refuse restated tables outright:** some research only has them; marking every result is more useful than forbidding the study. |
| D7 | Panels | **Each instrument's events step its own lane** (0004 D2): its event-clock state, its visibility at its own rows. Events before an instrument's first row are all visible on that row (in order), so a listing starts with its history; events after its last row are never visible. Events for an instrument with no rows warn **W0918**. **A `scope="global"` input has one shared state**, not one per lane: its event-clock nodes read only event fields (D4), so they don't depend on the lane, and every lane present at a row has the same horizon `t + bar`, so it sees the same events. Each lane keeps only what it needs to say what arrived since its own last row. `cs_*` ops run on the bar clock over held values; `among=eps.age < days(120)` leaves out instruments whose data is stale. | (a) **A global table copied into every lane:** N copies of the same state and N times the work, for the same bits. (b) **Drop the history of an instrument listing mid-panel:** its `lag(eps.actual, 4)` would be NaN for a year, and a backtest would differ from the same instrument run alone. |
| D8 | Missing data | **NaN fields are data; missing rows are gaps.** An event with a NaN field still counts (`arrived`, `count`, `lag` steps) and its field reads NaN. Before an instrument's first event: fields, `age`, `known_at` and `period` are NaN, `count` and `new_count` 0, `arrived` false. A gap in the bars delays visibility to the lane's next row; `age` still measures from `e`, so staleness is visible. A `known_at` that is NaN or NaT is an error naming the row; a `known_at` before its `period` (known before the period ended) warns **W0918**, since it is usually a vendor error. Events are sorted by `known_at + delay`, stably, so the table's order breaks ties (or a `seq` column, which an event log carries, D10). | Fill missing fields from the previous event (see D5 (a)); or drop events with a NaN field, which would change `count` and `lag` depending on which field is read. |
| D9 | Can events trigger orders? | **Yes, on the bar clock, with no new fill model.** `entry=where(eps.arrived & (surprise > 0.05), 1, 0)` decides at the row's end and fills at the next open, at or after `known_at + delay`. A market-on-close exit may only read `eps.at_open` values: a plain event value on a row may have become known after the bar opened (W0106, extended). With `delay=0` a fill can coincide with `known_at` (an event at 16:00 and a fill at the 16:00 open); `delay=` models the latency a real system has, and the README says to set it. | (a) **Events as their own tick in live:** an `update` with no bar would produce outputs at times the backtest has no row for. (b) **Fill at `known_at`:** a second fill model inside the bar, with a price that doesn't exist in bar data. |
| D10 | Live | **Events are pushed between ticks and take effect at the next `update` whose row reaches them; a late event is restamped, and the restamped time is the event's time everywhere.** `live.event(name, [instrument,] known_at=..., **fields)` validates and queues the event with a sequence number; it produces no output. Each event has an **effective time `e`**: `known_at + delay`, unless it is **late** (pushed after a row whose end it had already reached), in which case `e` is the end of the row it is applied at, set at that update. `update(t)` takes every queued event with `e <= end(t)` **in order of (`e`, sequence)**, so a late event goes after an on-time event with an earlier `e` on the same row. Live then uses `e` for everything: the event clock's order, `age`, `count` windows, `eps.known_at` and `at_open` (a late event is visible to `at_open` from the row after). The event log records each event's `e` (as `known_at` less `delay`), its sequence and `reported_known_at` (the vendor's time), and a backtest sorts by (`e`, sequence), so `backtest(live.log, eps=live.event_log["eps"])` reproduces live bit for bit. Late events are reported (`live.late_events`, **W0917**). `known_at` must not go back within one input and instrument (rejected, state untouched). Events don't pass through the Assembler: they aren't part of a cross-section. | (a) **Drop late events** (the Assembler drops late ticks): an earnings report would be lost for good. (b) **Restamp but keep push order live:** the replay sorts by time, so a late event and a later on-time event swap places (§6's planted bug: 296 of 300 random cases differ). (c) **Revise outputs already sent:** what was sent was sent; Weir doesn't repaint (0018 D6). (d) **The engine waits for events:** completeness of events is the caller's latency policy, like the Assembler's deadline; see §11. |
| D11 | The tick path and snapshots | **A fixed-capacity queue per event input (per lane), sized at start-up.** `Stream::push_event` never allocates: a full queue is `TickError::EventQueueFull`, and the event is rejected with the state untouched. The default capacity is 64; `reserve_events(input, n)` changes it at start-up. An update that consumes events steps the event-clock nodes in place, with no allocation. `eps.count("90D")` keeps the times in its window, the same documented exception as time windows (0006 D6), reserved by `reserve_time_windows`. **Snapshots** write the queue (each event's `e`, sequence and fields), the next sequence number, the last `known_at` pushed, each event-clock kernel and the per-lane arrival counters, as new kernel tags under snapshot format 1 (new kernels only add tags). | (a) **A growable queue:** allocates on the tick path. (b) **Leave pending events out of snapshots,** as the Assembler's open timestamp is (0006 §11): the engine has accepted them, so they are state, and a restart would lose them silently. |
| D12 | Rust API and IR | **Saved programs carry their event inputs; Rust runs them with no Python.** IR: **17** in the coordinator's order (0019, 0021, 0022, then this; 0020 after), or the next free version at merge. It adds `event` declaration lines (name, fields with units, `bar`, `delay`, scope, whether `period` / `revision` are present), an event subprogram block per input (the event-clock nodes, run once per event, like a `scan` body), and one read op, `ev`, for base-clock reads (held value, age, count, arrived, new count, new sum, first / latest / period ago). Every other program keeps its version, text, fingerprint and outputs. Rust: `Program::event_inputs()`, `Program::backtest_events(inputs, events, out)`, `Stream::push_event(input, known_at, fields)`, the same on `PanelStream` with a lane. | (a) **Events computed in Python and fed to Rust as columns:** a Rust live process would need Python to join each event. (b) **No version bump:** an older engine would fail with a parse error, not 0006 D2's "upgrade" message. |
| D13 | Testing | **Causality is tested directly on events:** changing any event's value, or moving it later, never changes an output at a row whose end is before its effective time `e`. Plus an independent pandas oracle (`merge_asof` on the row's end), prefix equality, Rust == Python, batch == live, snapshots, and planted bugs: the period join, a date read as 00:00, visibility one bar early, and late events replayed in another order (§6). | The causality test alone: it can't see a rule that is one bar *late*, which only the oracle catches (§10). |
| D14 | Validation | **Two examples, each with the naive join beside the correct one: funding rates on Binance perpetuals (real, free data) and post-earnings drift (synthetic).** The prototype's numbers are in §7: on ETH, a funding filter has a Sharpe of +0.31 joined correctly and +2.20 joined on the period (data: Binance Vision, CC BY-NC-SA 4.0). | Earnings on real data: free point-in-time earnings with announcement times are hard to find and their licences don't allow redistribution, so the case study would rest on data nobody can re-fetch. |

## 3. Semantics

### 3.1 Declaring an event input

```python
Events(*, bar, calendar=None, delay="0s", scope="instrument", period=False, revision=False,
       vintage=None, dates=None, tz=None, t=None, **fields)
```

- **`fields`**: name → unit, as input annotations take them: `actual=Price`, `rate=Ratio`, `sector=Category`, `flag=Bool`. A ticked price keeps its tick. At least one field.
- **`bar`**: the base bar length, as in `timeframe` and `session_close`. If the signal also has a `timeframe`, both must give the same `bar` (**W0222**). `bar="session"` with `calendar=` (an 0018 calendar: `"XNYS"`, a `Calendar`) makes a row's end the close of the calendar session containing `t`, half days included; rows must start inside their session (a row outside every session is an error, as in 0018). `backtest` checks that no two rows of an instrument are closer than `bar`, and live rejects such an update (0018 §3.6), because a `bar` longer than the real bars makes events visible early.
- **`delay`**: a duration added to every `known_at`.
- **`scope`**: `"instrument"` (one table per instrument on panels; on a single instrument, the table) or `"global"` (one table for all instruments).
- **`period`, `revision`**: whether the table has these columns. `period` is a `Time` (the period's end). `revision` is a whole number that must not decrease within a period, in `known_at` order (a `ValueError` naming the row otherwise); it is only checked, since a period's first print is its first event by `known_at`.
- **`vintage`**: required when `period=True` (D6, W0223). The per-period accessors on a table without `period` are **W0225**.
- **`dates`, `tz`**: how to read a `known_at` of dates (D2). `dates="end"` is the only value.
- **`t`**: the signal's `Time` input, optional when it has exactly one (W0207's rule). A signal with an event input must have a `Time` input (W0222).

The declaration is an annotation, so the signature says what the signal reads:

```python
@signal
def pead(t: Time, close: Price,
         eps: Events(actual=Price, estimate=Price, bar="1D", period=True, vintage="pit")) -> Ratio:
    ...
```

### 3.2 Visibility, exactly

For an event with effective time `e` (`known_at + delay`, or its restamped time if it was late live, D10) and a row at `t` ending at `end(t)` (`t + bar`, or the session's close):

| Accessor family | `e` is visible on the row when | Who may read it |
|---|---|---|
| plain (`eps.actual`, `eps.age`, ...) | `end(t) >= e` | everything except `exit_on_close` |
| `eps.at_open.*` | `t >= e` | everything, `exit_on_close` included |

- Equality is visible, as in 0018 D4: a settlement at 08:00 is visible on the 07:00–08:00 bar, computed at 08:00.
- **Exactness.** `known_at`, `delay`, `t`, `bar` and calendar closes are whole microseconds below 2^53, so the sum and the comparison are exact and identical in both engines.
- **Vendor timestamps are taken as they are.** About a third of Binance's funding `calc_time`s are a few milliseconds after the hour (up to 29 ms, §7.1), so those settlements become visible one hourly bar later than the round ones. That is correct for a time the vendor says the value was computed, and the README says so. Weir doesn't round.
- **Daily bars of a session market.** Live calls `update(D)` when the session closes. With bars labelled by date (`t` = D at 00:00) and `bar="1D"`, the row would end at midnight, so a report at 16:05 New York would be visible on row D in a backtest but late live (it arrives after the 16:00 update). So such bars are declared `bar="session", calendar="XNYS"`, with rows stamped at the session's open: the row ends at 16:00 (13:00 on a half day), the 16:05 report is visible on row D+1, which is what live sees, and the order fills at D+2's open. `calendars.restamp_daily(df, "XNYS")` moves date labels to session opens. `bar="1D"` stays right for 24/7 markets, whose day really ends at midnight UTC.
- **The live contract.** Both rules assume `update(t)` runs at or after `end(t)`; the backtest can't know when live really called it. Python's live objects take `clock=` (default the wall clock, as the Assembler's `clock=`), and an `update` whose clock reads before `end(t)` warns **W0919** once per live object. Rust doesn't check: the caller owns the clock.

### 3.3 One row, exactly

For each event input, on each row of a lane (both schedules):

1. **Horizon.** `h = end(t)` (and `h_open = t` for `at_open`, which has its own cursor and state). Live, a queued event that is late (D10) gets `e = h` now.
2. **Make visible.** Take every queued event with `e <= h`, in order of (`e`, sequence). For each one: run the event-clock nodes on its fields (the event subprogram, D4), update the period state (§3.5), push `e` into the count windows, and count it. The queue holds on-time events in push order, already sorted by `e` (pushes don't go back), and late ones with `e = h`, so the order is a merge of two sorted runs, with no sort and no allocation.
3. **Expire.** Drop from each count window the times `<= h - window`.
4. **Read.** Base-clock reads see the state after step 2: held event-clock values, `age = h - e` of the last event, `count`, `arrived` (an event was taken at step 2), `new_count` and `new_sum` (over the events taken at step 2; `new_sum` adds in event order with Neumaier compensation, NaN if no event or only NaNs).
5. The row's own nodes run.

**The rule behind it, which can be checked without the engine:** row *t* sees exactly the events with `e <= end(t)`, in (`e`, sequence) order. The oracle (§6) builds every accessor from the event table with pandas and joins it with `merge_asof` on `end(t)`. The prototype's row schedule matched it on 200 random cases (§10).

In a backtest the event table is known in advance, so step 2 is a forward cursor. Live, it is the queue: the events pushed before the `update` call. The only difference is a late event (D10), whose restamped `e` and sequence the event log records, so the same rule replays it.

### 3.4 Accessors

| Accessor | Clock | Value | Unit |
|---|---|---|---|
| a field (`eps.actual`) | event | the event's value | declared |
| `eps.known_at`, `eps.period` | event | the event's effective time `e` (`delay` included; restamped if late live) and its period | `Time` |
| `eps.age` | bar | `end(t) - e` of the last visible event; NaN before any | `Duration` |
| `eps.count()`, `eps.count("90D")` | bar | visible events, in all or with `e` in `(end(t) - w, end(t)]` | `Ratio` |
| `eps.arrived` | bar | at least one event became visible on this row | `Bool` |
| `eps.new_count`, `eps.new_sum(x)` | bar | count / sum over the events that became visible on this row; `x` on the event clock | `Ratio` / `x`'s |
| `eps.first(x)`, `eps.latest(x)` | event | the newest period's first print / latest revision (§3.5) | `x`'s |
| `eps.period_ago(x, n, revisions=)` | event | the period `n` before the newest, as first printed or as known now | `x`'s |
| `eps.at_open.<any of the above>` | — | the same, with `t >= e` | — |

Event-clock values read on the bar clock are held: the value after the last visible event. On the event clock, everything composes as in 0018 §3.5: `lag`, `rolling_*`, `ema`, `scan`, `ffill`, `diff`, `bars_since` (here "events since") step once per event.

### 3.5 Revisions

On a `vintage="pit"` table with `period`, each row is one event, revisions included. The event clock ticks on every one, so `eps.actual` read on a row is the latest event's value, which may be a revision of an *older* period. Most strategies want the newest period instead, so the per-period accessors keep, per instrument:

- the newest period seen and, for it, the first value and the latest value of each field they read;
- for `period_ago(x, n, ...)`, a ring of the last `n + 1` periods with both values, fixed size, set at compile time. A revision for a period in the ring updates its latest value; one for a period older than the ring is ignored (documented); a first print for a period between two in the ring is inserted in order.

`first` and `latest` tick when their value changes. `explain()` prints the choice: `eps.first(actual)`, `eps.latest(actual)`. Both are causal; they answer different questions ("what was reported", "what is believed now"). Mixing them is allowed and sometimes the point: `eps.latest(actual) - eps.first(actual)` is the revision so far.

On a `vintage="restated"` table there is no first print to recover, and every field is `Restated`. The taint propagates through every op, stateless and stateful, as 0018's developing flag does (W0213). A `Restated` value may be computed with, plotted and inspected, but reaching an output or `Orders` is W0220 unless `@signal(restated="allow")`; then `Result.restated` is true, `stats()` prints "not point in time" above its numbers, and `save()` / `saved_ir()` raise W0221.

### 3.6 Why this can't look ahead

Every event value on row *t* comes from events with `e <= end(t)`, the instant the row's outputs are computed, and is computed by stepping through those events in order. Which events those are depends on *t*, `bar`, `delay` and each event's own `known_at`, never on another row, a period, or a later event. An order decided on the row fills at `end(t)` or later. A late event only moves later (`e` is the end of a row it had already passed), never earlier. So the period join can't be written: there is no way to make an event visible by its `period`, which is only a value. Nor can the date join: a date is refused unless its meaning is declared.

Ways to look ahead that remain, all about declaring the data:

- **A wrong `known_at`** (a vendor's time that is too early, or a "first print" table that is really restated). Weir can't see it; W0918 catches the common shapes, and the README lists them.
- **A `bar=` longer than the bars,** caught by the spacing check (§3.1), or a row end later than live's real update (a date-labelled session bar with `bar="1D"`), which W0919 reports live.
- **A `restated` table declared `pit`.** Only the declaration distinguishes them.

### 3.7 Mistakes and what happens

| Pattern | Result |
|---|---|
| `eps.actual` on any row | the last report visible at that row's end; NaN before the first |
| `lag(eps.actual, 4)` | four reports ago, stepping per event |
| `rolling_mean(eps.actual - close, 4)` | **W0211**: mixed clocks; the hint offers `on=eps` and `on="bar"` |
| `rolling_mean(eps.actual / close, 4, on=eps)` | **W0224**: an event-clock op reading a price |
| `exit_on_close=eps.arrived` | **W0106**; the hint names `eps.at_open.arrived` |
| `Events(...)` with `period=True` and no `vintage=` | **W0223** |
| `Events(...)` without `bar=`, with a `bar` other than the timeframe's, or in a signal with no `Time` input | **W0222** |
| `eps.first(x)` on a table without `period` | **W0225** |
| a `Restated` signal saved | **W0221** |
| a `known_at` column of dates without `dates=` | `ValueError` naming the column |
| `known_at` all at midnight | **W0918** runtime warning |
| a `Restated` value in an output or `Orders` | **W0220** |
| `known_at` before `period` | **W0918** runtime warning |
| events for an instrument with no rows | **W0918** runtime warning |
| a live `update(t)` whose clock reads before `end(t)` | **W0919** runtime warning, once |
| `known_at` going back in a live push | rejected, state untouched |
| an event pushed after its row was processed | late: `e` = the end of the next row, applied there after that row's on-time events with an earlier `e`, **W0917**, logged with `e` and its sequence |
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

- **A new module, `events.py`:** the `Events` declaration and its handle; accessors that build event-clock and `ev` read nodes; the per-period state; table validation (sorting, `known_at` and `period` through `clock.to_us`, the revision check, W0918). `calendars.py` gains the session ends for `bar="session"` (the `"1D"` table 0018 already builds) and `restamp_daily`. `clock.py` gains `dates_to_us(dates, tz, at="end")`, the single implementation of D2 for both schedules.
- **`expr.py`:** the event clock joins 0018's clock inference: fields are on `eps`; the rules of 0018 §3.5 then hold unchanged, plus W0224 for an event-clock op with a bar-clock input. The `Restated` taint is a flag on `Expr`, inferred in the constructor like the developing flag.
- **`compiler.py`:** an event subprogram per input (its nodes, in order), and `ev` read nodes in the main program. `explain()` prints `ev[eps].actual`, `lag[eps](…, 4)`, `ev[eps].age`.
- **`engine_py.py`:** the `EventSource` kernel (§3.3: the queue or cursor, the subprogram, the period state, count windows, arrival counters) with `save` / `load`. **Row schedule:** step 2 runs the subprogram per event. **Column schedule:** the subprogram runs column-wise over the event table (it is an ordinary program over event rows), then one forward pass maps each row to its last visible event, and reads gather from the event-level columns. Both call the same `step`.
- **`panel.py`:** event tables in the long layout: each event's lane from the bar panel's lane order (`Grid`), W0918 for instruments without a lane, events ordered within each lane by (`e`, sequence).
- **`live.py`:** `event()`, the queue, sequence numbers, late events and their restamping, `event_log`, `late_events`, `clock=` and W0919, and `warmup(..., eps=)`; the same on `LivePanel` and live strategies.

### 5.2 IR (IR 17)

- `event <id> <name> scope <instrument|global> bar <us|session> delay <us> period <0|1> revision <0|1> fields <n>` (with `session`, the calendar table it reads, 0018 §5.2) and `field <id> <j> <name> <unit>` lines, after `inputs` (and `lanes 1`, and calendar tables) and before `nodes`.
- `evprog <id> <n>` followed by `n` nodes: the event subprogram, run once per event. Its sources are `evf <id> <j>` (field *j*), `evk <id>` (the effective time `e`) and `evp <id>` (`period`); stateful nodes inside step once per event; the parser refuses a reference to a main-program node (W0224 in the compiler).
- `ev <id> <kind> [<evprog node>] [n] [mode]` in the main program: kinds `held`, `age`, `count` (with the window in µs, 0 for all), `arrived`, `newcount`, `newsum`, `first`, `latest`, `ago`; `mode` 0 for the plain visibility, 1 for `at_open`.
- A program is written at this version only if it has an event input. **Fingerprint:** the declarations and the subprograms are fingerprinted; unchanged for programs without events.

### 5.3 Rust (`kernels.rs`, `stream.rs`, `batch.rs`, `panel.rs`, `ir.rs`, `snapshot.rs`, `lib.rs`)

- **`EventSource`** in `kernels.rs`, line by line from Python, with a fixed-capacity ring as the queue (allocated when the stream is built, resized only by `reserve_events`), the subprogram's node values and kernels, the period ring, and the count windows (`VecDeque`, the time-window exception). Under the module's lints: no `unwrap`, no `panic`.
- **`push_event`** checks the input index, the field count, `known_at` (not NaN, whole µs below 2^53, not before the last pushed) and the queue's room, in that order, before touching anything. The checks are numbers only; `TickError` holds no heap data.
- **`stream::run_range`:** before the row's nodes, each `EventSource` takes its visible events (§3.3). **`batch.rs`:** the subprogram over the event columns with the existing column code, then the forward map. **`panel.rs`:** per-lane sources stepped on each lane's rows; a global source stepped once per row, read by every present lane, with one arrival counter per lane.
- **Snapshots:** `EventSource` writes its queue (count, then each event's `e` (or NaN while a late event awaits its restamp), sequence and fields as `f64` bits), its next sequence number and last pushed time, the subprogram's kernel states, the period ring, the count windows and the arrival counters. `load` checks the queue against its capacity, the times sorted, the counts consistent (0006 §10's rule).
- **C:** the push functions, `weir_stream_reserve_events`, and the new `WeirTickError` kinds; `header.rs` and `smoke.c` pin the prototypes.

## 6. Testing

- **The guarantees, extended.** The random program generator draws event inputs (1–3 fields, `period` and revisions sometimes, `delay`, global or per instrument) and accessors of every kind, stateful ops on the event clock, `scan` on it, and mixes with bar-clock values. Random event tables have ties, events exactly on bar ends and on bar starts, bursts of many events in one bar, events before the first row and after the last, NaN fields, revisions out of `period` order. On every program:
  - **Rust == Python**, bit for bit, on single instruments and on dense and long panels;
  - **batch == live:** `Stream` / `PanelStream` with events pushed between rows, Python's row schedule, `warmup`, and `backtest(live.log, events=live.event_log)` with random late pushes (live, on-time and late events mixed on one row);
  - **causality, on events:** for a random event, changing its value or moving its `known_at` later leaves every output at a row with `end(t) < e` unchanged (and `t < e` for `at_open`); deleting a later event too;
  - **prefix equality:** the backtest of rows `[0, k]` with the events published by row *k*'s end equals the first `k + 1` outputs of the full backtest;
  - **causality on bars** (0004 / 0018's tests) still holds.
- **An independent oracle (pandas):** event-level columns built from the table with pandas (`shift` for `lag`, `rolling` for windows, `groupby("period")` for first and latest prints, cumulative counts), then `merge_asof(rows, events, left_on=end(t), right_on=e, direction="backward")` with events sorted by (`e`, sequence), and `new_sum` / `new_count` from the events between two rows' matches. Bit for bit, sums against an event-order Neumaier oracle.
- **Hand cases:** an event exactly at a bar's end (visible) and one µs after (the next bar); three funding settlements in one daily bar (`new_count` 3, `lag` three steps); a report after the close on a date-labelled daily bar (fills next open; `at_open` can't see it); a date-only `known_at` with `dates="end"` across a DST change; a revision of the previous quarter after the new one is out (`latest` unchanged, `period_ago(…, 1, "latest")` changed); a listing that starts with four past reports; a global CPI table on a panel with gaps; a late live event; **the reviewer's case:** event A (known 07:30) pushed after the 07:00 row and B (known 08:30) on time, both taken on the 08:00 row as B then A (A's `e` is 09:00), with `lag`, `scan`, `new_sum` and `age` equal in live and in the replay of its log; a session bar on a half day; an `update` before `end(t)` (W0919); a full queue.
- **Diagnostics:** each row of §3.7.
- **Planted bugs,** each caught and then reverted (Rust behind `cfg(test)`, Python with `PlantedBugs`):
  - **the period join** (visibility on `period` instead of `known_at`): the causality test (188 of 200 random cases in the prototype);
  - **a date read as 00:00** (`dates="end"` ignored): the DST hand case and the causality test on date tables;
  - **visibility one bar early** (`t + 2·bar >= known_at`): the causality test (117 of 200);
  - **visibility one bar late** (`t >= known_at` for plain accessors): the oracle (every case); the causality test can't see it;
  - **two events in one bar stepped once:** the oracle for `lag` and `new_count`;
  - **`new_sum` summed in another order:** the event-order oracle, on planted order-sensitive sums;
  - **a late event dropped, or applied without restamping:** `backtest(live.log, ...)` == live;
  - **late events applied in push order live** (restamped, but not ordered by (`e`, sequence)): `backtest(live.log, ...)` == live and the reviewer's hand case (296 of 300 random cases differ in the prototype);
  - **a late event's original `known_at` used for `age` or `at_open`:** the same;
  - **a session bar ended at `t + 1D`:** the half-day and date-labelled hand cases;
  - **the queue left out of a snapshot:** the split-point test with events pending at the split;
  - **a global source stepped once per lane:** Rust == Python and the global hand case;
  - **the `Restated` taint lost through an op** (one op per test): W0220 tests over every op;
  - **`exit_on_close` allowed to read plain event values:** the W0106 test.
- **No allocation:** pushes and updates over 10,000 ticks with events of every kind, after `reserve_events`; a full queue rejected without allocating. **Fuzz:** `push_event` interleaved with `update` (any bits, any order), and `from_ir` / `restore` learn the new lines and tags.
- **Compatibility:** every golden file unchanged; new goldens `vN_events.golden` (fields, `lag`, windows, `new_sum`, ties, revisions) and `vN_events.panel-golden` (per-instrument and global inputs, listings, gaps), generated once.

## 7. Validation

### 7.1 Funding rates on Binance perpetuals (real data)

BTCUSDT and ETHUSDT USD-M perpetuals, 1 January 2023 to 31 December 2025, from Binance's public archive (`data.binance.vision`, `futures/um/monthly/klines/…/1h` and `…/fundingRate`): 26,304 hourly bars and 3,288 funding settlements per symbol, all eight-hourly. The file's `calc_time` is the settlement time, when the rate is fixed and known; `last_funding_rate` is the rate. The rule: **long the perpetual from the next open while the last settled funding rate is at or above the 0.01% base rate**, flat otherwise. Open-to-open returns, 0.04% per side, and the funding a long pays at each settlement on the position held then. Sharpe from daily returns with its 95% interval. Data: Binance Vision (data.binance.vision), CC BY-NC-SA 4.0; the numbers below are derived from it.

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

## 8. What designs 0022 and 0020 take from this

The coordinator's cross-document decision: **this design's known-at rule is the only one.** An item is visible when `end(t) >= e`; a late one is accepted, applied at the next row and logged (D10). 0022 and 0020 use it rather than define their own.

### 8.1 Funding rates (0022 defines the charge; this design supplies the events)

0022's rule, which this design must match: **for each funding event, the charge is `rate × units × mark` at the event, on the position held across it; for an event inside a bar, that is the position after the bar's open fills. A NaN rate means 0. Timestamps aren't rounded.**

- **The table:** `funding: Events(rate=Ratio, mark=Price, bar=...)`, one per instrument, `known_at` = the settlement time as the vendor gives it (Binance's `calc_time`). The archive has the rate; the mark price at settlement comes from Binance's mark-price klines or its REST history. An interval that changes (some symbols moved from 8 to 4 or 1 hour) needs nothing: events have no schedule.
- **The per-row charge** is `units × fillna(funding.new_sum(funding.rate * funding.mark), 0.0)`, where `units` is the position after the row's open fills. `new_sum` adds `rate × mark` over the settlements that became visible on the row, in event order, skipping NaN products, so a NaN rate (or mark) counts as 0, and `fillna` turns a row whose only settlements were NaN into 0. With 1-hour bars a row has at most one settlement; with daily bars, three.
- **Which position.** A settlement at `T` with `t < T < end(t)` is visible on row *t*, whose position after its open fills is held across `T`: exactly 0022's rule. **A settlement exactly on a boundary, `T = end(t)`,** is visible on row *t* too (equality is visible), so it is charged on row *t*'s position, the one held up to `T`; a fill at the next bar's open, also at `T`, comes after it. That is how exchanges settle (the position held at the settlement instant), and it is what "uses your visibility rule" gives; 0022 should say the same for the boundary. In a gap the broker doesn't trade, so the position held across `T` is the one charged at the lane's next row. Live, a late settlement is charged on the row it is applied at, as the event log records, so `backtest(live.log, ...)` reproduces the charge.
- **Not rounded.** The third of Binance's `calc_time`s that are a few ms after the hour fall *inside* the next hourly bar, so they are charged on that bar's position, after its open fills. That differs from a settlement exactly at the hour by one bar's fills, which is the honest reading of the vendor's time.
- **The §7.1 prototype is a signal-side estimate, not the broker's charge.** It works in return space: each settlement costs `rate × weight` of the position held across it (found by the same rule: the first bar whose end reaches `T`, its position after the open), with the weight's notional valued at the bar's open, not at the mark. The broker's charge differs by `units × (mark − open)` per settlement, and by compounding. The timing is identical, which is what the leak comparison depends on.
- **Order of work.** 0022 is built before this design (IR 16, before 17). Until then its broker can take the per-row charge as a plain input column, defined as "the sum of `rate × mark` (NaN as 0) over settlements with `T` in (the previous row's end, this row's end]", which is exactly `fillna(new_sum(rate * mark), 0)` on an on-time table. When events land, the same column comes from `new_sum` with the same bits.
- **Signals on funding** (the filter in §7.1) and **borrow rates** for margin (a posted rate, `scope="global"` or per asset) are ordinary event inputs. **Predicted funding** (the rate shown before settlement) is a different series with its own `known_at`s and a separate input, never a substitute for the settled one.

### 8.2 Corporate actions (0020, adjusted prices)

0020 builds after this design and adopts its rule for corporate actions, ideally as an event input:

```python
actions: Events(ex_at=Time, ratio=Ratio, cash=Price, bar="session", calendar="XNYS",
                period=True, vintage="pit")
```

- **`known_at`** is when the action was announced (a declaration date with its time; a bare date through `dates="end"`). **`ex_at`** (the ex-date's open) and the split `ratio` or the dividend `cash` are fields: values known at `known_at` about a later time. `period` is the ex-date, so a vendor's correction of an announced action is a revision on a `"pit"` table, and `actions.latest(...)` gives the current terms.
- A table that only has ex-dates (no announcement time) is declared with `known_at` = `ex_at`, the latest time the action could have been known, which is conservative.
- How the factors apply to prices (forward from each ex-date, never back-adjusting history with factors not yet known) is 0020's design. What it gets from here is that an action can't affect a row before `end(t) >= e`, in the backtest and live.

## 9. Phases

Each phase is a PR that leaves main green.

1. **Python reference, backtests:** `Events`, the event clock and every accessor, `at_open`, revisions and `Restated`, W0220–W0225, W0918 and the W0106 extension, `dates=`, `bar="session"`, the oracle, causality and prefix tests, single instruments and panels (per-instrument and global). `engine="auto"` sends event programs to Python; `save()` refuses them (W0503's pattern).
2. **Live in Python:** `event()`, the queue, late events (W0917) and the event log, the live contract (W0919), `warmup`, live panels and strategies, snapshots in the reference engine, batch == live.
3. **Rust and the IR:** `EventSource`, `push_event`, `reserve_events`, both schedules, panels, snapshots, the C ABI, goldens, no-allocation and fuzz targets, Rust == Python. `engine="auto"` sends them to Rust.
4. **Validation:** §7 in the case study and the example, README section; the financing input of 0022 switched to `new_sum` if 0022 has shipped.

## 10. The prototype (not committed)

Four throwaway scripts, about 470 lines, kept outside the repository:

- **A reference kernel** of §3.3 for one event input (`last`, `lag` by one event, `age`, a count window, `arrived`, `new_sum`; plain and `at_open`; `delay`), stepped row by row with events pushed as live would push them, against an **independent batch path** built with pandas (`merge_asof` on `t + bar` over event-level columns). On 200 random cases (hourly rows with gaps, 60 events each, ties, events exactly on bar ends, events before the first row, NaN values) they matched bit for bit, and on 100 random prefixes the prefix test held.
- **Causality** (change one event's value, or move it later; check every row before its `known_at`): 0 violations in 200 cases for this design. Planted bugs: the **period join** failed 188 of 200, **visibility one bar early** 117 of 200, and **one bar late** passed causality, as it must, and failed the oracle in all 200. The test plan needs both checks.
- **Late events** (written after review): a live queue with 20% of events pushed late, restamped and taken in (`e`, sequence) order, against the replay of its log: 0 mismatches in 300 random cases; the same live queue taking a row's events in push order differs from its replay in 296.
- **The funding study** of §7.1 on the downloaded archive, and **the synthetic drift study** of §7.2.

## 11. Out of scope

- **Event-driven updates:** an event between bars produces no output until the next row (D9, D10). Strategies that must react inside a bar need ticks as bars.
- **Waiting for events live:** a deadline that holds a row until its events have arrived is the caller's latency policy (like the Assembler's), not the engine's. A later option, logged like the Assembler's closes.
- **Event-time prices:** "the price when the report came out" needs the bars at the event's time inside the event subprogram (W0224 in v1). `where(eps.arrived, close, NAN)` forward-filled on the bar clock is the row-level version.
- **Text:** news enters as numbers or `Category` codes computed outside Weir, with their own `known_at`.
- **Curating data:** Weir checks the shapes it can (W0918) but doesn't know whether a vendor's `known_at` is honest, or whether a table declared `pit` really is.
- **Labels for machine learning** (LUC-90, which this design blocks): labels are future values by nature; their own design will define them on top of events and `known_at`.
- **Scheduled events known in advance** ("earnings in three days"): the schedule is itself an event (the date was announced at some `known_at`), with the date as a field. No special support.

## 12. Phase 1 as built

LUC-112 built §9's phase 1 in the Python reference engine, for backtests, on single instruments and panels. What it had to decide, and what it found:

- **Compatibility first.** `tests/events_compat.py` was written and run on main (`6d83745`) before any change; `tests/fixtures/events_compat.json` holds the saved text (without its `writer` line), `to_text()`, the fingerprint and both engines' outputs of 432 programs without event inputs: `timeframes_compat`'s random signals (plain, with time windows, ticked), 30 random timeframe programs (whose clock inference this phase extends), 24 random cross-sectional panels, and `margin_compat`'s strategies (with their trades and live snapshots: 0016's, two exit slots, market-on-close rules, capacity, margin and financing). They are unchanged.
- **The event program.** Each event input's event-clock values lower into one program per input, an ordinary program over the event rows whose inputs are the fields, then `e`, then `period` (the front end's `evf`, `evk` and `evp` sources become those inputs). The column schedule runs it with the existing column code over the sorted table; the row schedule steps it with the existing row code once per event. The main program reads it through one op, `ev`, with params (input, kind, event-program node, window or n, mode), the kinds of §5.2 less the per-period ones: `held`, `age`, `count`, `arrived`, `new_count`, `new_sum`. A main-program node reading an event-clock value gets a `held` read where it reads it, so `close / eps.book` is a bar-clock division of the close by the held value.
- **`at_open` is its own clock in the front end, the same program in the engine.** `eps.at_open.actual` and `eps.actual` are different clocks (so `rolling_mean(eps.actual - eps.at_open.actual, 4)` is W0211), but they lower to the same event-program node; only the read's mode differs. The column schedule maps each row with `t >= e` instead of `end(t) >= e`; the row schedule runs a second cursor with its own copy of the program, "its own cursor and state" (§3.3).
- **`first` and `latest` step per event.** §3.5 says they "tick when their value changes". Phase 1 builds them, and `period_ago`, as values on the event clock like every other: a stateful op on them steps once per event, so `lag(eps.first(eps.actual), 1)` is the value one event ago, not one change ago. `period_ago` is the way to earlier periods. Ticking on changes would need a second gate inside the event program; nothing in §6 or §7 needs it.
- **The period ring is per node**, not per input: each `first`, `latest` or `period_ago(…, n)` node keeps its own ring of `n + 1` periods (`first` and `latest` are `period_ago(x, 0, …)`). The tests show the ring's rule (a revision of a period older than the ring ignored, a late first print inserted in order) gives exactly "the `n + 1` newest periods seen so far, each with its first and its latest print", which is what the oracle computes from the whole history.
- **A NaN `period` is a `ValueError` naming the row**, like a NaN `known_at` (D8 names only `known_at`).
- **Dates.** With `dates="end"`, `known_at` may hold `datetime64[D]`, `datetime.date` objects, or naive datetimes at exactly midnight (pandas stores a date column as `datetime64[s]`); a time of day or a time zone is a `ValueError`. Without `dates=`, a column of dates (`datetime64[D]`, `datetime.date`) is the `ValueError` of §3.7, and a pandas datetime column whose values are all at midnight warns W0918, from two events up (one event at midnight is as likely a real time). Integer microseconds aren't checked. `clock.dates_to_us(dates, tz, at="end")` is the one implementation; a midnight that doesn't exist is the first instant after the gap (0018's rule).
- **Codes.** Every invalid declaration §3.7 doesn't list (no fields, a reserved field name, an unknown scope, a `delay=` that isn't a duration (a number, as for `bar=`), `dates=` without `tz=`, `calendar=` without `bar="session"`, `revision=True` without `period=True`) is W0222, as an invalid timeframe is W0212; an unknown `vintage=` is W0223; several `Time` inputs without `t=` is W0207 (§3.1). W0225 also covers `first` / `latest` / `period_ago` / `period` on a `"restated"` table (no first print to recover). W0224 also covers an event-clock op that reads another event input or `at_open`'s clock, and a `new_sum` / `first` / `latest` / `period_ago` argument that isn't on the input's own clock. `new_sum` of a `Bool`, `Category` or `Time` is W0302 (count with `new_count`); a ticked `x` is summed as a price.
- **Routing**, as 0022's phase 1: `engine="auto"` runs event programs on Python; `engine="rust"` raises; `save()` and `saved_ir()` raise W0501 (a restated program W0221 first) and `ir.to_text()` a `ValueError`, all naming phases 2 and 3; `live()` raises, naming phase 2. A signal with an event input can't be called inside another signal (W0404). `weir.sweep` refuses a program with an event input up front with W0501, whatever `errors=` says: a sweep doesn't pass event tables to its settings yet.
- **The taint.** `Expr.restated` is inferred in the constructor from the arguments, like the developing flag, so it passes through every op (the test runs the random program generator over a restated table: every program is W0220). Only field values are `Restated`: `known_at`, `period`, `age`, `count`, `arrived` and `new_count` are timing, not values. With `restated="allow"` (on `@signal`, `@strategy` and `@portfolio`; W0220's help names the decorator): a pandas result has `attrs["restated"]`, `Result.restated` and `PanelResult.restated` are true, `stats()` starts with a `note` ("not point in time"), and `explain()` says so.
- **W0106.** A plain event value (a field, any op on the event clock including `lag`, a plain `ev` read) is "late" for `exit_on_close`; `at_open` values are fine, and so is a bar-clock `lag(eps.actual, 1, on="bar")` (the previous row's value). The hint names `eps.at_open.arrived`.
- **Tables.** Sorted by (`e`, `seq` if the table has one, the table's order); `known_at` a datetime column (aware or naive UTC), integer microseconds, or a `DatetimeIndex` named `known_at`; pandas, Polars, Arrow or a dict. A per-instrument table on one instrument may carry an `instrument` column with one label (more is a `ValueError`); a global table may not have one; a per-instrument table on a panel must. `Category` fields are coded from the event table's own labels, not shared with a `Category` bar input's codes. Labels are numbered in order of first appearance among the sorted events, so a prefix of the events keeps its codes and a `Category` output passes the prefix test. (A `Category` bar input numbers its labels in sorted order over the whole column, as on main: a later label that sorts earlier renumbers earlier rows, so a `Category` output of a bar input can fail a prefix comparison. That is unchanged here.) A `period` column may hold `datetime.date` objects, read as `datetime64[D]` is (the date's midnight, UTC). `Time` fields may be missing (NaN). The revision check runs per (instrument, period) in event order.
- **Session bars.** A row must start inside a session of the calendar's `"1D"` table (between its open and close, a break included); its end is that session's close. Two rows of one lane in the same session are a `ValueError`, the session form of the spacing check. `calendars.restamp_daily(df, calendar)` moves date labels to session opens.
- **Schedules.** The row schedule (`PyProgram.feed_events`) runs one instrument; a panel's row schedule is its live panel, phase 2's. On a panel, a global table's event program runs once, shared by every lane; each lane maps its own rows, so `arrived`, `new_count` and `new_sum` count what arrived since that lane's last row.
- **Not built:** `res.events` (§4: the row each event became visible on) comes with phase 2's event log; `weir.sweep` doesn't take event inputs (W0501, above); `scan` whose step reads only its state ticks on the bars even when written among event values (0018's rule for a scan with no captures).
- **Tests** (`tests/test_events.py`). The pandas oracle of §6 for every accessor (fields, `lag`, `ffill`, a rolling mean run by the engine as an ordinary program over the sorted event rows, `age`, both counts, `arrived`, `new_count`, `new_sum` against an event-order Neumaier sum, `known_at`, `at_open`, `first`, `latest`, `period_ago` with both revision modes) on 150 random tables over 15-minute, hourly and daily bars with delays, which cover ties, events exactly on bar ends and starts, bursts, events before the first row and after the last, NaN fields and out-of-order revisions; on 150 random programs (stateful ops, scans and time windows on the event clock, `at_open`, per-period accessors, bar-clock mixes): the row schedule equals the column schedule bit for bit, causality on events (a changed value, a later `known_at`, a deleted event and every event after it), prefix equality; panels equal each instrument alone, with per-instrument and global tables; the hand cases of §6 phase 1 can hold (an event on a bar's end and 1 µs after, three settlements in a daily bar, a report after the close on a session bar, a half day, `dates="end"` across both DST changes, a revision of the previous quarter after the new one, a listing with four past reports, a global CPI table on a panel with gaps); `new_sum(rate * mark)` equal to `weir.margin.funding_per_bar` bit for bit (0022 §7.2); the diagnostics of §3.7; routing. **Planted bugs**, each caught: visibility one bar early (causality), one bar late (the oracle, while causality passes), two events in one bar counted as one arrival (the oracle), `new_sum` in reverse order (the event-order oracle, on an order-sensitive sum: Neumaier's compensated sum is order-independent on almost every input, so the case overflows in one order), and the period join (causality).

## 13. Phase 2 as built

LUC-123 built §9's phase 2 in the Python reference engine: event inputs live, on single instruments and panels, for signals, strategies and portfolios. Rust and the IR are untouched: `engine="rust"` and `save()` still refuse event programs, as in phase 1. What it had to decide, and what it found (revised after the review of PR #150):

- **One code path.** The live stream owns the queues (`engine_py.EventSource`: one per input, per lane for a per-instrument input on a panel, one shared for a global input). Phase 1's row schedule for backtests (`PyProgram.feed_events`) is now that live stream fed every row, with each event pushed just before the first row whose end reaches it, which is what `warmup` does: the row schedule and live are the same code, and the column schedule is checked against both.
- **The engine's interface**, which phase 3 mirrors: `push_event(input, [lane,] known_at, values)` (a panel's global input takes no lane), `push_listing(listing, input, known_at, values)` and `drop_listing(listing)` for an instrument with no lane yet, `update(..., listings={lane: listing})`, `drain_events()` (the events taken and the late events since the last call) and `event_end` (the last update's latest row end). `values` are the fields, then `period`, `revision`, the time pushed and the live clock when pushed (NaN for history); the last three only travel to the event log and the lateness rule. The live objects read nothing else.
- **The queue and its order.** A push is checked (the field count, `known_at` whole µs below 2^53 with the delay, not before the last `known_at` pushed to the same queue, the revision) and gets the input's next sequence number. A row takes every queued event with `e` at or before its end, in order of (`e`, sequence). An event is late, and its `e` is the end of the row that takes it, in two cases:
  - pushed after a row whose end it had already reached (`e` is NaN in the queue until then): D10's rule;
  - for a program that reads `at_open`, pushed after the row's open (by the live clock) although known before it. The plain reads would see it on that row in either case, but `at_open` (and so `exit_on_close`) would see at the open an event that arrived during the bar. It warns W0917 when the row takes it. A program that doesn't read `at_open` keeps such an event's time: nothing it reads depends on the open.
- **Sequence numbers** are per input, across lanes. Only their order within a queue matters: a backtest sorts by (`e`, `seq`) and then splits a table by instrument, keeping the order.
- **The event log is written as events are applied, not as they are pushed.** `live.event_log[name]` holds one row per event some row has taken: `known_at` (the time it was used at less the delay, as UTC datetimes), its fields, `period`, `revision`, `seq`, `reported_known_at` (the time pushed) and, on a panel, `instrument` for a per-instrument input. Events still queued are not in it, late ones included (their time isn't known yet), so an event a live object dropped could not be seen by `backtest(live.log, ...)`; the tests count instead that every event pushed before the last row was applied. A table with a `reported_known_at` column is read as an event log: its `known_at` are resolved times, so `dates=` isn't applied to them and midnights don't warn (W0918). Field values are logged as the engine took them: `Category` codes, `Time` as UTC datetimes, a ticked price as the price of its tick count (the correctly rounded float of the grid point, which maps back to the same count).
- **Revisions are checked in the order published** (D6): live, the order pushed, against the highest revision pushed for the period, which the queue keeps and snapshots (one number per period: it grows with the periods, as the backtest's check does); in a backtest, `known_at` order, and for an event log `reported_known_at` order, the same order. The check can't use the order applied: a late event's place depends on the next row's end, unknown when it is pushed, and an on-time print pushed after it may be applied before it. `first`, `latest` and `period_ago` follow the order applied, in live and in the replay alike, so a late revision 1 applied after an on-time revision 2 is the `latest` until the next print. `warmup` skips the check for its tables, which the backtest's validation has checked in their own order.
- **Logs grow.** A single live signal keeps `live.log` only with an event input (a column per input, timestamps in µs): a live panel always had one, but adding one to every live signal would grow the memory of long-running ones that don't need it. `log` and `event_log` grow with every update and event because the replay needs all of them; a long-running process snapshots, restarts, and keeps the logs it wants.
- **Restarts.** A snapshot holds the queues, the events waiting for `at_open`, the revisions, the cursors and the next sequence numbers; a restored object continues bit for bit as the one that saved it, including the late and on-time events pending at the snapshot, which it applies and logs (and lists in `late_events` when they were late). Its logs start empty, so the logs of the two objects, concatenated, replay the whole run.
- **Listings.** An instrument in a live panel's universe that hasn't reported has no lane yet, and its lane number depends on the cross-section it first appears in. The engine keeps its events as a *listing*, numbered in order of first push, and its first cross-section makes them its lane's, so they are all visible there, in order (D7). Snapshots hold the listings; as `instruments` names the lanes, `live.listing` names the listings, and `load_state(..., listing=...)` takes it. `remove()` of an instrument that never reported drops its listing, with W0918 (it never listed, so a backtest never shows those events either).
- **Global inputs live.** A global input is one state for every lane (D7), so live requires what that sharing assumes, and rejects a cross-section before anything changes otherwise:
  - its lanes end their rows at the same time;
  - each cross-section ends its rows after the previous one's. Two cross-sections ending together would let an event pushed between them (late, so restamped to that end) be visible to the first in a backtest;
  - if the program reads the input's `at_open`, its lanes start their rows at the same time too (with session bars, a lane that started its row earlier in the session would otherwise read events published after its own open, up to the latest lane's open).
  A backtest allows lanes whose `Time` columns differ; the live panel doesn't. Each lane keeps the count at its own last row and, per `new_sum`, a compensated sum since then; the shared cursor adds each event to every lane's sum, and a lane listing later starts from a copy of the sums since the first event, which gives the column schedule's bits (its first row sums every visible event).
- **Pushes.** `live.event(name, [instrument,] known_at=..., **fields)`: every declared field is required (None for a missing value); `period` and `revision` exactly when declared. `known_at` is a datetime or whole µs, or with `dates="end"` a date (the same `_dates_end` as a backtest); a date without `dates=` is refused (D2). A `Category` field takes whole-number codes, as live bar inputs do; a ticked price must be on its grid. A `known_at` before `period` warns W0918.
- **Late events** warn W0917 when found (at the push, or at the row for an event pushed after its open) and are listed in `live.late_events` (`LateEvent`: input, instrument, sequence, the time pushed and `e`, NaN until applied).
- **The clock (W0919).** `live(clock=...)`, and `load_state(..., clock=...)`, take a function returning the time now, as seconds since the epoch (`time.time`, the default, as the Assembler's clock returns seconds) or an aware datetime; a naive datetime is refused (`TypeError`), since it can't be compared with the rows' times. Each push records it (the `at_open` rule above). `update` reads it before the update and, once the update is accepted, warns once per live object if it read before the row's end. Only programs with an event input read the clock; `warmup` doesn't (its rows are history, never late).
- **`warmup(history, **tables)`** takes a table for each event input, validated as a backtest's. Each event is pushed before the first row (on a panel, cross-section) whose end reaches it, so none is late; the events after the last row are pushed too and stay queued. On a panel, events for instruments neither in the data nor in the universe are dropped with W0918, as a backtest never shows them.
- **Snapshots** (format 1, new tags only). After a single stream's nodes: each input's next sequence number (u64), then each input's state. On a panel: each lane's per-instrument inputs' state after that lane's nodes; then the listings (a count, then each listing's per-instrument inputs' state), each input's next sequence number and each global input's state; the portfolios stay last, where `portfolio.snapshot_state` reads them. An input's state is tag 45, the end of the last row taken, the last `known_at` pushed, the queue and the events waiting for `at_open` (each a count, then per event `e` (NaN while late), `seq` (u64), `known_at`, the fields, `period`, `revision`, the time pushed and the clock when pushed, as f64), the revisions (a count, then each period and its highest revision, in period order), then the plain cursor and `at_open`'s, if the program reads them: the event program's nodes (tags and kernels, as a stream's), every node's value, the last `e`, the count (u64), the row's end, each count window (by width) as a buffer, and the arrivals (for a global input, the sums since the first event, then each lane): the count at the lane's last row (u64) and per `new_sum` its sum, compensation and whether it has seen a value. **Phase 1 didn't snapshot `first`, `latest` and `period_ago`** (they had no live use): they get tag 46, the ring's length, then each period with its first and latest print. Loading checks the queue's order (late events first, then times in order, `known_at` in order), the revisions' order, the window times in order and within the count, and the arrival counts within the count.
- **The fingerprint.** A snapshot names its program by the fingerprint of the program's text, and an event program has no IR text until phase 3. Phase 2 fingerprints `IR.events_text()`: §5.2's lines under a placeholder header, which the fingerprint skips: the declarations, `inputs` (and `lanes 1`), the calendar tables (a session bar's table too, named by its `event` line as `bar session calendar <id>`), then per input `event <id> <name> scope <scope> bar <µs | session calendar <id>> delay <µs> period <0|1> revision <0|1> fields <n>`, a `field <id> <j> <name> <unit>` line per field (with `time` or `tick=p/q` as an input line has), and `evprog <id> <n>` followed by the event program's nodes (whose sources are inputs: the fields, then `e`, then `period`), then `nodes` and the output line. If phase 3's IR 17 writes exactly these lines, phase 2's snapshots restore in Rust; if it changes them, both engines refuse them (`WrongProgramError`), as for a calendar-field program in 0019's phase 2.
- **Not built:** `res.events` (§4, the row each event became visible on), which phase 1 deferred to the event log. A signal's backtest returns a pandas Series or DataFrame with no place for it, and the event log answers the same question for live runs; it is left for phase 4 with the README section. Planted bugs left for phase 3: a global source stepped once per lane gives the same bits in Python (the design's D7 (a)), so only Rust == Python can catch it there.
- **Tests** (`tests/test_events_live.py`). On `test_events.py`'s random programs and random event tables (ties, bursts, events exactly on bar ends and starts, before the first row and after the last, NaN fields, revisions out of order; every other program with periods also numbers its prints with `revision=True`), pushed live as they would arrive with a clock that moves with the rows: before the first row whose end reaches them or, with probability 0.3, one or two rows later (late, as is every event pushed after one in order), and with probability 0.15 just after the row opened (late for `at_open`). With every event on time, live equals the backtest of the original table (batch == live) and `warmup` does too; with late events, live equals `backtest(live.log, ev=live.event_log["ev"])` bit for bit, every event pushed before the last row is applied, and the runs cover a late event taken after an on-time one pushed after it, events late for `at_open` only, and prints applied out of their order; restarting from a snapshot at a random row continues exactly as the run without one, and the two objects' logs replay it. The same on panels with per-instrument and global inputs, instruments listing late, gaps, and snapshots holding listings, against the backtest keyed by (time, instrument). Hand cases: the reviewer's case (`lag`, `scan`, `new_sum`, `age`, `known_at` and `at_open`, B then A, A's time 09:00), rejected pushes leaving the state's bytes unchanged, a row closer than `bar` refused, W0919 once (seconds and datetime clocks) and a naive clock refused, a session bar on a half day with rows outside a session or two in one refused, warmup then live, every field kind through the log, `dates="end"` and revisions live, late prints out of order replayed and the revision state kept across a restart, a listing with four past events (snapshotted and restored with `listing=`, and `remove` dropping one), a global input's rules (rows ending together, starts differing with `at_open`), an event pushed after the open, a late event pending at a snapshot reported when the restored object applies it, a live strategy with late settlements, and live panel strategies and portfolios against their backtests, restored from snapshots. Planted bugs, each caught: late events taken in push order (the reviewer's case), a late event dropped (the applied count), a late event applied without restamping and one whose time pushed is used for `age` and `at_open` (the replay), and the queue left out of a snapshot (a restored run against the run without a restart).

## 14. Phase 4 as built

LUC-136 built §9's phase 4: the validation of §7 with the naive join beside Weir's, `res.events`, funding charged from an event input, the README section on event inputs, and design 0041's phase 0 (the VIX as a signal: a guide section and a worked example). Python only: the IR, the Rust engine and the C API are untouched. (Written in parallel with phase 3's section, so the numbering of §14 and §15 is settled at merge.) What it had to decide, and what it found:

- **The numbers.** Through Weir itself, with the broker charging funding:

  | Validation | Join | Sharpe (95% CI) |
  |---|---|---|
  | BTCUSDT perpetual, 2023–2025 (real) | buy and hold, paying funding | +1.20 (+0.07 to +2.34) |
  | | **Weir** (`t + bar >= known_at`) | **+0.08** (−1.06 to +1.21) |
  | | `at_open` | +0.05 (−1.09 to +1.18) |
  | | **naive: labelled by the period it covers** | **+1.15** (+0.02 to +2.28) |
  | ETHUSDT perpetual, 2023–2025 (real) | buy and hold, paying funding | +0.65 (−0.48 to +1.78) |
  | | **Weir** | **+0.30** (−0.83 to +1.43) |
  | | `at_open` | +0.38 (−0.76 to +1.51) |
  | | **naive: labelled by the period it covers** | **+2.31** (+1.17 to +3.44) |
  | Post-earnings drift (synthetic, 100 stocks, 2,520 sessions) | **Weir** | **+3.64** (+3.01 to +4.27) |
  | | naive: joined on the period's end | +4.59 (+3.96 to +5.23) |
  | | naive: a date read as 00:00 | +3.71 (+3.08 to +4.34) |

  Funding data: Binance Vision (data.binance.vision), CC BY-NC-SA 4.0; the numbers are derived from it. The funding numbers are within 0.11 of the prototype's (§7.1: BTC +0.08, +0.05, +1.09; ETH +0.31, +0.39, +2.20). The prototype worked in return space with each settlement's notional at the bar's open; the broker charges `rate × units × mark` and compounds (§8.1's last-but-one bullet).
- **The funding study is its own script in the case study,** `case-studies/crypto-intraday/funding.py` (`fetch`, then the study), not a new mode of the spot study's `fetch_data.py` (§7.3): it needs three other kinds of file (USD-M 1-hour klines, funding rates and 1-hour mark-price klines, 216 files, 5 MB) and none of the spot study's membership logic. The study itself is `examples/funding_filter.py`, which the case study runs with `--data` on both symbols, so the example and the case study can't drift apart. **No Binance data is committed:** Binance licenses its archive under CC BY-NC-SA 4.0 and its dataset terms forbid hosting the files (§4.3), so the files are git-ignored, the example's default is synthetic data with the same structure (a rate computed from the premium over the interval it covers, a third of the settlements stamped a few milliseconds after the hour), and a test writes the synthetic data in Binance's file format to check the reader offline.
- **The mark.** Binance's monthly funding files have no mark price. The study takes each settlement's mark from the 1-hour mark-price kline that opens at the settlement's hour (its first mark price), so the charge is `new_sum(rate * mark)` as 0022 D10 states it, rather than the bar-close fallback of `funding_per_bar` without marks.
- **Funding from events (the 0022 switch).** A strategy charges `Orders(funding=fillna(funding.new_sum(funding.rate * funding.mark), 0.0))`; tests check its bars equal, bit for bit, the same strategy charged with the column `weir.margin.funding_per_bar` builds, on one instrument and on sleeves, with settlements before the first row, after the last, on bar ends, a few ms after, NaN rates and gaps; the study checks it on every bar of both symbols. **No existing output changed:** `funding_per_bar` is unchanged (it stays as the check, and as the way to give funding to a strategy on the Rust engine until phase 3), no program in the repository charged funding from a column outside the tests, and the switch is the documented spelling (README, `Orders` and `weir.margin` docstrings).
- **Earnings: the synthetic market differs from the prototype's.** 100 stocks rather than 200 (the example runs in the test suite in about 4 seconds), and the drift is front-loaded (0.15% per unit on the first session, 8% less on each of 40, about 1.8% per unit in all) with a 3% jump per unit, where the prototype drifted 0.04% per unit per session. With a flat drift and a 2% jump, a period join that holds 40 sessions from the quarter's end catches the jump only when the report comes within 40 sessions, and its gain was within the noise. **The two market-on-close rows of §7.2 are not reproduced:** a Weir entry fills at the next open, and `exit_on_close` closes positions, never opens them, so the strategy in §7.2 that buys on the close can't be written; that is D9's point. With next-open fills a date read as 00:00 gains one session of drift on the reports published after the close (+0.07 here), as §7.2's rows with next-open orders show.
- **The checks in the examples** (§7.3's "a test on synthetic data"): the earnings example builds Weir's join in pandas (each report on the first row whose 16:00 close is at or after its time) and checks it equals Weir's column bit for bit; the funding example checks the charge against `funding_per_bar`; `tests/test_examples.py` checks each naive join beats Weir's by a margin. The naive joins failing the causality test is phase 1's planted-bug tests (the period join, a date read as 00:00), not repeated here.
- **`res.events`.** `Result.events`, `PanelResult.events` and `PortfolioResult.events` (on `weir.relative.Tables`): `{name: DataFrame}`, one row per event in event order (`e`, then sequence), with `row` (the event's row in the table passed), `instrument` (a per-instrument input on a panel), `known_at` (a date already read with `dates="end"`), `effective_at` (`known_at + delay`), `visible_on` (the start of the first row whose end reaches `effective_at`), `row_end` (that row's end), `at_open_on` (the first row starting at or after it) and, on one instrument, `bar` (the position of `visible_on`, −1 for none). NaT where no row reaches the event. **A signal's backtest returns a pandas Series or DataFrame,** so a signal has `signal.event_rows(data, **tables)` instead, with the same arguments as `backtest`: putting the frames in `attrs` would copy them on every pandas operation (pandas deep-copies `attrs`). **On a panel there is one row per event and instrument**, global inputs included: each instrument sees an event on its own rows, so an instrument with no bar at the panel's first timestamp that reaches it sees it at its own next row, and instruments whose bars start at different times (on the hour, on the half hour) each get their own row. **`res.events` is computed when first read,** from the event tables, the rows' times and (on a panel) each row's lane and the grid, kept with the result, so nothing in it can fail a backtest (a first version computed it inside `backtest` and ran the bar-spacing check on every instrument's timestamps merged, which failed such a panel; found in review). **Event logs** (live) are read as any table: `effective_at` is the time the event was applied at. It is computed from the rows' ends with the visibility rule, separately from the engine; the tests check it against a loop over the rows and against the engine's `new_count` and `at_open.new_count` on every row (single instruments, per-instrument and global inputs on panels with gaps, session bars), and that strategies, portfolios and `event_rows` give the same frame.
- **The VIX (0041 phase 0).** `examples/vix_regime.py`: the declaration `Events(vix=Price, bar="session", calendar=..., dates="end", tz="America/New_York")` on bars restamped with `calendars.restamp_daily`, beside 16:15 stamps (the same trades for this strategy, checked; a signal reading `vol.age` or `vol.known_at` would differ), a 16:00 stamp and pandas midnights (both leak one session), and two pandas backtests: close-to-close returns with `signal.shift(1)` (day D's 16:15 value trades at D's 16:00 close) and the same-day join (a full day of lookahead). `res.events` shows the lag: a Wednesday's VIX is visible on Thursday's row and fills at Friday's open; a Friday's on Monday's row, filled Tuesday. The synthetic market trades on weekdays with no holidays and uses a plain `Calendar` with New York's regular hours, since `exchange_calendars` is optional; `--csv` (a Cboe file the user downloads, with `--bars`) uses `calendar="XNYS"`. **Found on the XNYS calendar:** on a half day, which closes at 13:00, a 16:00 stamp is after the close and so happens to be read correctly, while a pandas midnight still leaks; the guide says so. Cboe's site isn't reachable from the build session and its terms weren't checked, so no Cboe data is committed or was downloaded.
- **Midnights (LUC-134, decided by the owner on 13 December 2026: refuse).** A `known_at` whose times, two or more, are all at midnight (local midnight for aware times) is now refused with a `ValueError`, like a column of dates, instead of warning W0918 (D2 and §3.7 said warn). The message names both ways out: `dates="end", tz=...` for dates, and the new declaration argument `Events(..., real_midnights=True)` for data really published at midnight, which keeps phase 1's behaviour without the warning. `real_midnights` that isn't a bool, or together with `dates=`, is W0222. Unchanged: a single midnight (as likely a real time), a column with any other time, an event log (its times are resolved, as for `dates=`), live pushes one at a time. `warmup` validates its tables as a backtest does, so it refuses them too. The argument is validation only: it isn't in the IR or the fingerprint. W0918 keeps its two other cases (known before the period ended, events for an instrument with no rows). The README's trap line says so; `vix_regime.py` shows the refusal and measures the leak with `real_midnights=True`, and `earnings_drift.py` prints the refusal.
- **The docs site** shows the README section as the "Event inputs" guide (`docs/guides/events.md`).
- **Tests:** `tests/test_events_validation.py` (`res.events` on 60 random single-instrument cases over 15-minute, hourly and daily bars with delays, 30 random panels with per-instrument and global inputs, the VIX hand case on session bars, strategies and portfolios; funding from events on 10 single-instrument cases and sleeves) and `tests/test_examples.py` (the three examples, the funding example's `--data` reader on Binance-format files, and the VIX example's `--csv` path when `exchange_calendars` is installed).
