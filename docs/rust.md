# Running signals from Rust

Weir compiles signals in Python, where the unit, type and lookahead checks live, and runs them on a Rust engine. The engine is also a Rust crate, [`weir-signals`](https://crates.io/crates/weir-signals) ([source](../engine/), imported as `weir_signals`), so a production process can load a compiled signal and run it with no Python at all. The design is [0006](design/0006-rust-api.md).

The workflow has two steps:

1. **In Python**, compile the signal as usual and save it: `signal.save("name.weir-ir")`.
2. **In Rust**, load the file with `Program::load` and feed it ticks through a `Stream`.

The results are the same bits as `backtest()` and `live()` in Python.

The crate is [on crates.io](https://crates.io/crates/weir-signals) with the same version as the Python package, from 0.4.0:

```toml
[dependencies]
weir-signals = "0.9"
```

Its API documentation is on [docs.rs](https://docs.rs/weir-signals).

## Saving a program (Python)

```python
from weir import signal, Price, Time, Ratio, rolling_mean, rolling_std

@signal
def mean_rev(close: Price, t: Time) -> Ratio:
    return (close - rolling_mean(close, 20)) / rolling_std(close, "10min", t=t)

mean_rev.save("mean_rev.weir-ir")   # writes the file
text = mean_rev.saved_ir()          # the same text, as a string
```

`@strategy` objects save the same way. From Rust they produce the broker's named per-bar outputs: 15 for a plain strategy (`position`, `avg_price`, `cash`, `equity`, `entry_price`, `exit_price`, `exit_reason`, `trade_pnl`, `next_entry`, `next_exit`, `stop`, `target`, `entry_qty`, `entry_limit`, `on_close`), 18 with two exit slots, 22 with capacity, and 5 more for margin, 4 more for financing and 3 more for entry orders, as the paragraphs below describe. The trade list, intents and `stats()` are derived from those in Python and aren't available from Rust yet.

A stop-and-reverse strategy with a market-on-close argument (`when_in_position="reverse"` with `exit_on_close=`, or with sleeves, whose delisting is a market-on-close exit) can exit twice in one bar: a reversal at the open, then a market-on-close of the new position at the close ([design 0016](design/0016-two-exits-per-bar.md)). Its broker has 18 outputs: the 15 above, then the second exit, `exit2_price`, `exit2_reason` (5, `close`) and `exit2_pnl`. A bar's first exit is always in `exit_price`, `exit_reason` and `trade_pnl`, a second in `exit2_*`; on every other bar `exit2_price` and `exit2_pnl` are NaN and `exit2_reason` is 0. A bar's fills, in time order, are: the first exit unless its reason is `close` (5), the entry, the first exit if its reason is `close`, then the second exit. Such a program saves as IR 10; every other strategy keeps 15 outputs and its IR version.

A strategy with `capacity=Capacity(...)` ([design 0021](design/0021-capacity.md)) caps each bar's fills by its volume, carries an exit's unfilled rest to the next open (with margin, the rest keeps its liquidation level and can be liquidated in full on the same bar) and charges price impact. It saves as IR 15 (IR 16 with margin or financing, IR 27 with funding and a stop, target or breakeven), and runs from Rust and C like any other program: the volume is an input (`volume`, and the open reference, by default the decision bar's volume, is computed inside the program). Its broker has 22 outputs: the 18 of a two-exit broker (a carried rest and a market-on-close are two exits in one bar even without reversals), then `entry_req` (the entry's requested quantity, signed, on a bar where one was due), `exit_qty` and `exit2_qty` (each exit slot's signed quantity: an exit may be partial, and an exit due that filled nothing has quantity 0 and its reason), and `impact` (the money the bar's fills paid in impact). Exit reason 6, `rest`, is a carried rest filled at an open. After the broker's columns the program outputs `volume` and `open_volume` (the reference read at this close, which caps the next open's fills); a panel strategy's account totals follow those. The entry quantity is in `entry_qty` (NaN when nothing filled), and a trade's P&L is the sum of its exit slots' P&L, the entry commission in the slot of the fill that brings the position to 0.

A strategy with `margin=Margin(...)` or financing (`borrow_pct=`, `cash_pct=`, `funding_pct=`, `Orders(funding=...)`; [design 0022](design/0022-margin.md)) saves as IR 16 (IR 27 with capacity, funding and a stop, target or breakeven), and runs from Rust and C like any other program. Its broker cuts each entry to what the equity supports at the initial rate, liquidates a position in full when its equity reaches the maintenance requirement, on the bar's adverse extreme at the exact level or at the open on a gap (exit reason 7, `liquidation`, with the liquidation fee), and charges funding, borrow and carry at each close, in the trade's P&L. A reversing broker with margin has the two exit slots of 0016 even without a market-on-close. After the 15, 18 or 22 broker outputs come margin's 5, `liq_price` (the level for the next bar, NaN for none), `maintenance` (the requirement at the close), `margin_capped` (1 on a bar whose entry was cut), `margin_clamped` (1 on a bar whose margin series value was out of range, so the constant applied) and `forgiven` (the deficit floored with `deficit="forgive"`), then financing's 4: the cumulative `funding`, `borrow` and `carry` (costs positive) and `borrow_refused` (1 on a bar whose short entry was refused because its borrow rate was NaN). The margin, borrow and funding series and the clock are inputs like any other.

A strategy with stop or stop-limit entries, `expire=` or `cancel=` ([design 0036](design/0036-order-layer-v2.md), phase 1) saves as IR 19, whatever else it has, and runs from Rust and C like any other program. A buy stop fills at the open if the bar opens at or above its level, else at the level when the high reaches it; a buy stop-limit that opens above its limit rests as a limit at that limit; a resting entry is cancelled after `expire` bars with prices, or at a close where `cancel` is true (sells are the mirror image). After every other block's outputs come entry orders' 3: `entry_stop` (the resting entry's stop level, NaN for a limit or a stop-limit that has triggered), `entry_bars_left` (the bars it may still fill on, NaN without `expire`) and `stop_limit_refused` (1 on a bar whose stop-limit request had its limit on the wrong side of its stop, and placed nothing). The stop level and `cancel` are args like any other.

A signal, strategy or portfolio with an event input (`funding: Events(rate=Ratio, bar="1h")`, [design 0023](design/0023-events.md)) saves as IR 17, unless it has a feature of IR 19 to 22 (then that version). It runs from Rust and C with no Python: see [Event inputs](#event-inputs-ir-17) below.

A strategy with `Costs(slippage_pct=, half_spread_pct=)` ([design 0039](design/0039-costs-over-time.md), phase 1) saves as IR 21, whatever else it has, and runs from Rust and C like any other program. Every fill's adverse move adds the percents of its price before costs (the open, the level inside the bar, the close of a market-on-close, a liquidation's level), in absolute value; on a tick grid each fill's float part (the percents, an off-grid constant slippage or half spread, and capacity's impact) is rounded up once to whole ticks. After every other block's outputs come one per slot: `entry_adverse`, `exit_adverse`, and `exit2_adverse` on a broker with two exit slots, each the fill's adverse move per unit as charged (impact included), in price units, NaN when the slot is empty; with capacity too, three more, `entry_impact`, `exit_impact` and `exit2_impact`, each the fill's impact per unit before the round-up (a price). There is no new arg and no new state.

A strategy with `exits_on_fill_bar=True`, `stop=trail(...)` or `breakeven=Breakeven(..., moves="stop")` ([design 0036](design/0036-order-layer-v2.md), phase 2) saves as IR 22, whatever else it has, and runs from Rust and C like any other program. With fill-bar brackets the stop, the target and the breakeven act from the entry's fill on, along TradingView's intrabar path (open, the extreme nearer the open, the other extreme, close); a trailing stop is the best price since the fill less the distance, recomputed at each close and never loosened; a breakeven that moves the stop floors it at the entry price (plus an offset) once a bar trades beyond the trigger. A trailing or breakeven stop exits with reason 1, `stop`, like any stop. After every other block's outputs but cost series' come trade management's 2: `best_price` (the most favourable price since the fill, NaN while flat) and `stop_floor` (the breakeven floor once it is set, else NaN). The activation level and the offset are args like any other.

A strategy whose `slippage`, `half_spread`, `slippage_pct` or `half_spread_pct` is a series or a `by_time` timetable ([design 0039](design/0039-costs-over-time.md), phase 2) saves as IR 23, whatever else it has, and runs from Rust and C like any other program. A series is read at each close with prices and used by every fill of the next bar with prices; an invalid value (NaN, negative, infinite, or a percent of 100 or more) keeps the last valid one, no entry is placed before every series has had a valid value, and with `max_age` none while a value is older than that many bars (a resting entry placed earlier waits, its expiry still counting, until the value is fresh again; exits always fill). `next_entry` still shows that waiting entry, so a program in Rust or C that sends orders from these outputs must hold it back itself. For each cost column, count the closes with prices since its last valid value; while one count is above `max_age`, don't keep a limit, stop or stop-limit entry at the exchange. The count at a close decides for the next bar with prices, whatever cost that bar brings. A timetable is looked up at each fill's bar start (a market-on-close with `bar=` at its bar's end). The broker has the per-slot adverse columns above, then the value each such field gives the bar's fills (`cost_slippage`, `cost_half_spread`, `cost_slippage_pct`, `cost_half_spread_pct`, only those given so), then `cost_held` (the series held at this close), `cost_unseen` and `cost_stale` (1 on a bar whose entry was refused for want of a valid value, or refused or held back by `max_age`). Each series and the clock are args like any other, and each series' latch is broker state in snapshots.

A signal or strategy with calendar fields (`year`, `month`, `day_of_month`, `weekday`, `hour`, `minute`, `minute_of_day`, `local_date`, `session_open`, `session_close` in both forms) saves as IR 24, whatever else it has (LUC-119, [design 0003 §8](design/0003-timestamps.md)). Python still resolves time zones: the file carries each zone's UTC offset changes over 1970 to 2099 (in that zone's local time) and each `session_close(..., calendar=)` calendar's sessions over its stated range, and the engine computes each field from the timestamp input it reads, bit for bit as Python's `calendar_field` does. The fields are not inputs: `Program::inputs()` lists only yours, and you feed the timestamps. A row outside a zone's or a session calendar's range is a `TickError::CalendarRange`, before anything runs (the Python engine has no such limit). The file has the fingerprint of the program as Python runs it, so live snapshots move between Python and Rust either way.

A strategy with a size series (`Orders(size=risk(x))`), `size_at="decision"` or `lot=` ([design 0036](design/0036-order-layer-v2.md), phase 3) saves as IR 29, whatever else it has, and runs from Rust and C like any other program. A size series is read at the close that decides the entry; a value that is NaN, 0, negative or infinite places no order. With `size_at="decision"` the quantity is fixed at that close, priced at the close for a market entry and at its own level for a resting one. A lot rounds it toward zero. After every other block's outputs come sizing's 4: `entry_size` (the signed quantity decided for the entry waiting or resting now, the one to send; NaN without one, or with sizes worked out at the fill), and three that are 1 on their bar, `size_invalid` (an entry not placed because it had no valid size), `size_zero` (a size of 0 lots) and `cash_short` (a decided buy that cost more than the cash). The size series and a lot input are inputs like any other.

A strategy whose rules read their own trade (a `Trade` parameter, [design 0036](design/0036-order-layer-v2.md), phase 4) saves as IR 30, whatever else it has, and runs from Rust and C like any other program: it has no extra inputs or outputs. The file's `trade` node runs the bar's fills, and its broker places the orders the rules return; a backtest runs the nodes between the two row by row, in blocks like every other node, and a stream runs them in order as always.

A strategy that adds to its position or closes it in parts (`pyramiding=`, `part()`, several `leg()` targets; [design 0036](design/0036-order-layer-v2.md), phase 5) saves as IR 31, whatever else it has, and runs from Rust and C like any other program. Its broker appends its own outputs after every other block's: the units the first two exit slots closed (`exit_qty`, `exit2_qty`), another slot for each target after the first (`exit3_price`, `exit3_reason`, `exit3_pnl`, `exit3_qty`, and `exit3_adverse` with percent costs or cost series; then `exit4_*`), `entries`, `entry_after` (how many of the bar's exits came before its entry), `exit_size` (the units a pending part closes), `leg_merged`, with several targets the units each would close when reached, the nearest first (`target_qty`, `target2_qty`, `target3_qty`), the later ones' levels (`target2`, `target3`) and the target that filled each slot (`exit_leg`, ...), and on a futures chain `roll_qty`. `avg_price` is a price even on a tick grid.

A strategy with `account_rules=` ([design 0037](design/0037-account-rules.md), phase 2) saves as IR 25, whatever else it has, and runs from Rust and C like any other program, bit for bit as Python. The rules read the bar's time (an input like any other) against the calendar's `"1D"` table, which the file carries as a `calendar` section; with `flat_by="HH:MM"` a `flatby` section gives each trading day's flat-by instant (see the file format), so the engine does no time-zone arithmetic. After every other block's outputs come the evaluation's 16: `eval_state` (0 not started, 1 active, 2 paused, 3 failed, 4 passed), `eval_day`, `day_pnl`, `daily_floor`, `dd_threshold`, `rule_level` (the price at which the account reaches a limit on the next bar), `rule_refused`, `rule_cut`, `rule_ambiguous`, `flat_gap`, `eval_event` (1 daily loss, 2 drawdown, 3 the profit target), `eval_low`, `rule_fill`, `entry_blocked`, `flat_at` and `trades_left`. Exit reason 8 is `account` (a rule's forced flatten) and 9 `flat_time` (the flat-by flatten); a reversing broker with account rules has two exit slots. The evaluation's state is broker state in snapshots, the same bytes as Python's. A row whose time is outside the calendar table is a `TickError::CalendarRange`, before anything runs, as on the Python engine.

A strategy under the fragility report's delay (`rep.program("delay_1")`, [design 0026](design/0026-fragility.md), phase 2) saves as IR 33, whatever else it has, and runs from Rust and C like any other program, with the outputs it has without the delay. The broker reads the order args (entry, exit, stop, target, limit and breakeven levels, the entry's stop level, `cancel`, and a trail's or breakeven's levels) that the rules gave that many bars before, counting only the bars with prices; everything else is the bar's own. The report's worst fill is never saved: it is for backtests only. (Proposed wording)

**Futures are provisional:** the Rust items and C functions that run a futures chain (`Program::run_chain`, `Stream::update_chain`, `weir_chain_run` and the others marked so in their docs) may change in a 1.x feature release, with a changelog entry. Saved futures programs and their snapshots keep working, with the same outputs.

A futures program ([design 0038](design/0038-futures-rolls.md), phase 3) saves as IR 26, whatever else it has, with its contract table: `signal.save(path, contracts=table)`, or the spec's listing from 2000 to 2035 on its calendar. The file's `chain` section (see the file format) carries the roll rule, the bar, the calendar's `"1D"` table of sessions and, per contract, its last trade, first notice, backstop cutoff and roll instant, all worked out by Python, so the engine does no time-zone arithmetic. The program's inputs are the chain stage's outputs (`open`, `high`, `low`, `close`, `volume`, `chain_volume`, `_roll`, `_roll_old_open`, `_expire`, `_margin_close`, a timestamp, and `_split`, always 1), and a strategy's broker has the roll block: bit 12 of its flag word, nine params, the args `_roll`, `_roll_old_open` and `_expire`, and four outputs after every other block's (`roll_old_price`, `roll_new_price`, `roll_cost`, `zero_size`). Exit reason 11 is `expiry`.

- **`Program::run_chain(&bars, oi)`** runs the chain stage alone over a chain's contract bars in long format (`ChainBars`: `t`, `contract`, an index into `Program::contracts()`, and the five columns, sorted by `t`), and the open interest with its `known_at` times for `Roll.open_interest` (`ChainOpenInterest`, or `None`). It returns a `ChainRun`: the rows that reach the program, the stage's 13 columns (`STAGE_COLUMNS`), every roll filled (`ChainRoll`: the contracts, the factor, the decision and its `known_at`, forced or not and why, the bars carried, the fill), a roll still pending, and the warnings' counts. The bars are checked first: each contract in the table, no bar at or after its last trade, prices on the tick grid, each contract's bars at least `bar` apart (one per session for daily bars), rows in order; a contract the chain must hold with no bars at all is a gap. A refusal is `TickError::Chain` with the bar's index and a `ChainRefusal`.
- **`Program::backtest_chain(&bars, oi, &mut out)`** is the stage, then the program on its rows, its rolls fed to the adjust kernel as design 0020's actions: output `j` at row `i` is `out[j * rows + i]` (`bars.t.len() * outputs` always suffices).
- **`Stream::update_chain(t, &[(contract, [open, high, low, close, volume])], &mut out)`** is one live row: it returns whether the row reached the program (a row where neither the held nor the next contract has a bar doesn't). It allocates nothing, and a refused row changes nothing. A row may hold 4 contract bars unless `Stream::reserve_chain(bars, open_interest)` says otherwise; `Stream::open_interest(contract, known_at, value)` gives a value with its publication time (64 may wait; `reserve_chain` takes at most 64 bars and 2^20 values), and `Stream::retract_open_interest(n)` takes back values pushed since the last row accepted, such as a row's own pushed before a refused `update_chain`. `Stream::pending_roll()`, `last_roll()`, `held_contract()`, `chain_row()` (the last row's stage columns) and `chain_counts()` say what the stage did. A row must come after the last row accepted, whether or not it reached the program. A stream's snapshot carries the stage (tag 49, after the splits memo), each contract's last bar, the open interest not yet known, the last row accepted and a strategy's position, the same bytes as Python's, so a snapshot taken between a roll's decision and its fill restores with the roll pending.

`save()` refuses one kind of program, with a compile-style error that points at your source:

| Code | What | Why |
|---|---|---|
| W0501 | A strategy with `Capacity(open_from="fill_bar")` | It caps fills at the open by the fill bar's own volume, a lookahead only a backtest may measure (0021, D1); a saved file would run live. Save it with the default `open_from="decision"`. (W0501 named calendar fields until IR 24.) |

Cross-sectional (panel) programs, with `cs_*` operators and `Category` inputs, save like any other (W0502, which refused them before phase 3 of [design 0004](design/0004-cross-sectional.md), is no longer raised). See [Panels](#panels-many-instruments) for running them over many instruments.

## Loading and running (Rust)

```rust
use weir_signals::{LoadError, Program, TickError};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let program = Program::load("mean_rev.weir-ir")?;
    // or bake the file into the binary:
    // let program = Program::from_ir(include_str!("mean_rev.weir-ir"))?;

    assert_eq!(program.inputs()[0].name(), "close");
    let (close, t) = (program.input_index("close").unwrap(), program.input_index("t").unwrap());
    assert_eq!((close, t), (0, 1));

    let mut stream = program.stream();
    let z = stream.update(&[101.5, 1.7e15])?;          // first output
    let mut outs = vec![0.0; program.outputs().len()];
    stream.update_into(&[101.7, 1.7e15 + 1e6], &mut outs)?;  // every output
    Ok(())
}
```

- **Inputs** are positional `f64` slices, in the order `program.inputs()` lists them. Resolve names to positions once, at start-up; the tick path does no string work.
- **Timestamps** are integer microseconds since the Unix epoch, held in an `f64`. Inputs declared as timestamps (`InputSpec::is_time()`) are checked on every tick: a NaN or a time older than the last accepted one is a `TickError`, and the stream is left exactly as it was.
- **Fixed-point prices** (`Price(tick=0.01)` in Python) take whole **tick counts**, not prices: `InputSpec::tick()` gives the tick as a fraction `(p, q)`, so a price `x` is fed as `x * q / p`, rounded to the nearest integer. Outputs are always plain `f64` prices.
- **A NaN value** is data, not an error, and flows through the kernels as in Python.
- `Program::backtest(&columns, &mut out)` runs whole columns (the backtest schedule) and gives the same bits as feeding the rows one by one; `Stream::warmup` feeds history at start-up.
- `Program::batch_run()` gives a `BatchRun`, a backtest that takes its rows in chunks: `run.run(&columns, &mut out)` runs the next rows from where the last call stopped, so a history larger than memory can be read and run piece by piece. However it is cut, the outputs are the bits of one `backtest` call. `Program::panel_batch_run(lanes)` is the same for a panel (a `PanelBatchRun`, with the arguments of `backtest_panel_long`): give all the cells of a timestamp in one call, and number the lanes once, before the first ([design 0032](design/0032-chunked-input.md)). In C: `weir_batch_run_*` and `weir_panel_batch_run_*`. (Proposed wording)
- `Program` is immutable, `Send + Sync` and cheap to clone; `Stream` is `Send`, and `Clone` makes an independent copy.
- `Stream::snapshot()` and `Stream::restore(&program, &bytes)` save and restore the exact state, so a restart needn't replay history (see [Snapshots](#snapshots-restarting-without-a-replay)).

### Order ids

`order_id(fingerprint, t_us, instrument, reason, n, &mut out)` writes the client order id of an order into a 21-byte buffer and returns its length. It gives the same bytes as Python's `weir.reconcile.order_id`, so a Rust process that sends orders under it can have its fills [reconciled](guides/reconciliation.md) in Python. The arguments are the program's `fingerprint()`, the start of the bar the order was decided on (for a stop or a target, the bar its entry was decided on), the instrument, the order's reason, and how many bars later it is sent again.

```rust
let mut out = [0u8; 21];
let len = weir_signals::order_id(program.fingerprint(), t_us, "AAPL", "entry", 0, &mut out);
```

It doesn't allocate or panic. A count of a million or more doesn't fit: the length is then 0. The Rust API has no list of a strategy's orders, so finding the bar an order was decided on is up to your code; the rules are in [design 0034, §13](design/0034-paper-trading-and-connectors.md).

### Errors

`Program::load`, `Program::from_ir` and `Program::from_bytes` never panic: any file gives either a program or a `LoadError`.

| `LoadError` | When |
|---|---|
| `Io` | The file can't be read. |
| `UnsupportedVersion { found, min, max, writer }` | The file's IR version is one this engine doesn't read: outside IR 1 to 33. The message names the Weir that wrote the file, and for a newer file says to upgrade `weir-signals`. |
| `Parse { line, message }` | Malformed text: a bad token, a missing declaration, an argument used before it is defined, bytes that aren't UTF-8, ... |
| `Unsupported { line, op }` | A feature this engine doesn't run. No file gives it today (panel programs ran into it until design 0004's phase 3); it is kept for features added later. |
| `NeedsPython { line, feature }` | A `derived` line in a file older than IR 24, written by hand: a calendar field no `save()` wrote. IR 24's `derived` lines load (see the file format). |

`Display` gives a one-line message. A `SnapshotError` (see [Snapshots](#snapshots-restarting-without-a-replay)) means a snapshot was refused. A `TickError` (`InputCount`, `OutputCount`, `ColumnLength`, `TimeWentBack`, `TimeIsNan`, and for panels `PresenceLength`, `LaneCount`, `LaneTimeWentBack`, `LaneTimeIsNan`, and `backtest_panel_long`'s `CellsLength`, `CellOutOfRange`, `CellsOutOfOrder`, `DuplicateCell`, `backtest_panel_long_outputs`'s `OutputIndex`, and for higher timeframes `CalendarRange` and `TooClose`) means the call was rejected and nothing changed.

A program with a higher timeframe (IR 12, [design 0018](design/0018-timeframes.md)) checks two more things before any kernel steps, in `update`, `warmup`, `backtest` and the panel calls alike: `TooClose { input, lane, row, last, got, bar }` when a timestamp comes closer to the previous one than the timeframe's `bar` (a shorter bar than declared would close higher-timeframe bars early, §3.6), and `CalendarRange { input, lane, row, got, lo, hi }` when it is outside a calendar table's range `[lo, hi)` (§3.7): a row there can't be put in a bucket, so it is refused rather than guessed. Save the program with a calendar whose range covers the data (`Calendar.exchange(code, start=, end=)` in Python). The C ABI reports them as `WEIR_TICK_CALENDAR_RANGE` (10) and `WEIR_TICK_TOO_CLOSE` (11).

### Event inputs (IR 17)

An event input is a table of events, each with the time it became known (`known_at`, µs since the epoch), its fields, and, if declared, the end of the `period` it describes and its `revision`. An event's effective time is `e = known_at + delay`. It becomes visible on the first row whose **end** reaches it: `t + bar >= e`, where `bar` is the input's (`EventInput::bar`), or, for `bar="session"`, the close of the calendar session containing `t` (the calendar table is in the file). Its fields step the input's *event program* once per event, in order of (`e`, sequence): `lag(funding.rate, 3)` is three events ago. Reads of `at_open` values see the events with `t >= e`.

```rust
use weir_signals::{EventColumns, Program};

let program = Program::load("funding_filter.weir-ir")?;
let funding = program.event_input("funding").unwrap();        // its index: Option<usize>
let spec = &program.event_inputs()[funding];                  // EventInput: fields, bar, delay, scope
// a backtest: one table per event input, in `program.event_inputs()` order
let (known_at, rate) = (vec![/* µs */], vec![/* rates */]);
let table = EventColumns { known_at: &known_at, fields: &[&rate], period: None, revision: None, lane: None };
program.backtest_events(&[&t, &close], &[table], &mut out)?;
// live: push each event as it arrives; the first update whose row ends at or after `known_at` sees it
let mut stream = program.stream();
stream.reserve_events(funding, 256)?;                         // the queue holds 64 until then
stream.push_event(funding, known_at_us, &[0.0001])?;          // the fields, then period and revision if declared
stream.update_into(&row, &mut outs)?;
for ev in stream.taken_events(funding) { /* log ev.e, ev.seq, ev.values */ }
```

- **Backtests.** `Program::backtest_events(inputs, events, out)` for one instrument, `Program::backtest_panel_long_events` (and `_outputs`) for a panel: a per-instrument input's table gives each event's lane (`EventColumns::lane`), a global input's (`EventInput::is_global`) applies to every lane. The events are sorted by `e`, stably: the table's order breaks ties. `known_at` must be whole microseconds below 2^53 with the delay, `period` never NaN; with `revision` given, revisions must not go down within a period in `known_at` order (pass `None` to skip the check: no output depends on it). `Program::backtest` and the other backtests refuse a program with event inputs (`TickError::EventTables`). Each input's rows (its `EventInput::time_input`) must be no closer than its `bar`, or, for a session bar, start inside a session, one row per session (`TickError::EventRow`, with an `EventRowReason`).
- **Live.** `Stream::push_event(input, known_at, values)` queues an event; `push_event_at(..., clock)` also records the live clock (µs) when it arrived. A push is checked, in order: the input, the number of values (`EventInput::values`), a NaN period, `known_at` (whole µs below 2^53 with the delay, not before the last one pushed to the input), a revision lower than one pushed for its period, and the queue's room; a rejected push changes nothing. An event pushed after a row whose end it had already reached is **late** (`EventPush::late`): the next row applies it, and its time becomes that row's end. In a program that reads `at_open`, an event pushed after a row's open (by the clock given), though known before it, is late for that row too (`TakenEvent::late_for_open`). Each update takes every queued event with `e` at or before its row's end, in order of (`e`, sequence), so a late event goes after an on-time one with an earlier time. `Stream::taken_events(input)` lists the events the last update took, in that order, with the times they were applied at: log them, and a backtest of the rows with those events (their `e` less the delay as `known_at`) reproduces the stream bit for bit. `Stream::event_end` is the last update's row end: `update(t)` must be called once the row has ended (design 0023, D3); Rust doesn't check the clock.
- **Panels.** `PanelStream::push_event(input, lane, known_at, values)` (`lane` `None` for a global input). An instrument with no lane yet pushes to a *listing*, `PanelStream::push_listing(listing, input, ...)` (numbered in order of first push; `listings()` starts a new one), and `PanelStream::update_listings(values, presence, &[(new lane, listing)], out)` gives a lane the cross-section adds that listing's events, all visible on its first row; `drop_listing` forgets one. A global input is one state for every lane, so its lanes must end their rows together, each cross-section after the previous one, and, if the program reads its `at_open` values, start them together (`TickError::GlobalEventRows`). A backtest allows lanes whose rows end at different times.
- **Allocation.** `push_event` and `update` don't allocate while the queue has room: 64 events per input (per lane, per listing) until `reserve_events(input, n)` reserves `n`, which also reserves room for `n` periods' revisions (an input declared with revisions keeps the highest revision pushed for each period). A push to a full queue is `TickError::EventQueueFull`, and changes nothing. `eps.count("90D")` keeps the times in its window, which `reserve_time_windows` reserves, as for time windows. A panel's new lane or listing allocates its sources. From Python, the queue grows as needed.
- **C.** `weir_program_event_inputs`, `weir_program_event_input_name`, `weir_program_event_info` (`WeirEventInfo`), `weir_batch_events` and `weir_panel_batch_long_events` (`WeirEventTable`), `weir_stream_push_event`, `weir_stream_reserve_events`, `weir_stream_events_taken` (`WeirTakenEvent`), `weir_stream_event_end`, and the same on panels with `weir_panel_stream_push_listing`, `weir_panel_stream_update_listings` and `weir_panel_stream_drop_listing`; rejected calls report `WEIR_TICK_EVENT_*` kinds. The `*_raw` pushes are private to Weir's Python package.

### Adjusted prices

A program built with `adjusted()` or `as_traded()` ([design 0020](design/0020-adjusted-prices.md), §12) has one more event input, `actions`, per instrument, with the fields `effective` (µs), `split` (new shares per old), `cash` (the dividend per share; 0 for none) and `roll` (the new contract's price over the old's). Push each action when it is announced, with `known_at` the announcement: it is visible from the first row starting at or after `known_at` (the input's `bar` is 0), and due on the first row starting at or after `effective`. The program reads the *adjust kernel* of each instrument, which folds the due actions into the products of the splits and of the rolls, and gives the row's cash and step; an action effective at or before the instrument's first row is absorbed (its data already trades in the new shares). A program with `adjusted(..., method="difference")` (§15) has a fifth field, `gap`, a roll's new price minus the old one (any finite number, 0 for none), and reads the sum of the gaps; Python's front end gives it 1 for `split` and `roll` and 0 for `cash`.

```rust
let actions = program.event_input("actions").unwrap();
let mut stream = program.stream();
stream.reserve_actions(32)?;                                        // 8 pending actions until then
// a 2-for-1 split effective on 2026-10-26, announced on the 20th
stream.push_event(actions, announced_us, &[effective_us, 2.0, 0.0, 1.0])?;
stream.update_into(&row, &mut outs)?;
```

- **Pending actions.** An instrument's adjust kernel holds the actions it has taken but that aren't effective yet: 8 until `Stream::reserve_actions(n)` (`PanelStream::reserve_actions(n)` for every lane, including lanes and listings added later). An update that would leave more after its row is refused before anything changes (`TickError::ActionsFull`, with the lane on a panel); `Program::backtest_events` refuses the same row with the same capacity (`TickError::ActionsFull` with the row), and `Program::backtest_events_with_actions(inputs, events, n, out)` (`backtest_panel_long_events_with_actions` on a panel) gives a backtest the room a stream reserved. `warmup` checks its history the same way. An action announced on its own effective row never takes a slot. A restored stream holds 8 again: reserve after restoring.
- **An action's fields** are checked when pushed and in a backtest's table: `effective` whole microseconds of at most 2^53 in magnitude (as Python requires of a time), `split` and `roll` finite and positive, `cash` finite and at least 0 (`TickError::ActionValue`, naming the field, and the row for a table).
- **Snapshots** carry each kernel's state (tag 47, after its event input's): its first row's start, the products, the last row's cash and step, the pending actions, and the memory of the live checks Weir's Python package makes (W0217, W0218). Snapshots move between the engines both ways.
- **Allocation.** With the queue and the kernel reserved, `push_event` and `update` allocate nothing (`engine/tests/no_alloc.rs` checks 10,000 rows of actions).
- **C.** `weir_stream_reserve_actions`, `weir_panel_stream_reserve_actions`, `weir_batch_events_actions` and `weir_panel_batch_long_events_actions`; `WEIR_TICK_ACTIONS_FULL`, `WEIR_TICK_ACTION_VALUE` and `WEIR_TICK_ACTION_CAPACITY` (a capacity of 0, which `reserve_actions` and the backtests refuse, as Python does: `TickError::ActionCapacity`). `weir_stream_adjust_state` and `weir_stream_set_adjust_memo` (and their panel forms) are private to Weir's Python package, for its live checks.

## Guarantees on the tick path

Once a stream exists, `Stream::update`, `Stream::update_into` and `PanelStream::update` **never allocate and never panic**, for any input values (NaN, ±inf, ±0, subnormals, `f64::MAX`, any bit pattern) on any program that loaded ([0006](design/0006-rust-api.md), D6). That includes rejected calls: a `TickError` holds numbers only, and its message is built when you format it (`Display`), not on the tick path.

**Long count windows** (more than 4,096 steps, such as `rolling_mean(x, 100_000)`) are the first exception. A program file can declare a window of up to 1e9 steps, so loading one doesn't reserve the window up front: its ring starts with 4,096 slots and doubles, while it warms up, until it holds exactly `n` slots. That happens during the window's own first `n` steps. After that it never allocates, and neither does a stream restored from a snapshot of a full window. Windows of 4,096 steps or fewer are reserved whole at load and never allocate.

A window's steps are not always the stream's ticks. A gated window (`on` a completed timeframe) steps once per completed bar, and each lane of a `PanelStream` steps only on the cross-sections where it is present. So a 5,000-bar window on a daily gate grows over its first 5,000 daily bars, and a lane that lists late grows over its own first `n` rows. Warming up on history, as you would to fill the windows anyway, moves all of that growth to start-up.

The other exception is **time windows** (`rolling_mean(x, "5min", t=t)` and the other duration-based `rolling_*`): such a window keeps the points inside it, so it allocates on a tick where it holds more points than it ever has before. Move that to start-up:

```rust
let mut stream = program.stream();
stream.reserve_time_windows(4096);   // room for 4,096 points in every time window
stream.warmup(&[&history_close, &history_t])?;   // or warm up on representative history
```

`reserve_time_windows(n)` reserves `n` points in every `TimeSum`, `TimeVar` and `TimeExt` window (sums, means, variances, standard deviations, minima and maxima over a duration) and every `TimeOrder` and `TimeCo` window (medians, quantiles, ranks, covariances, correlations and regressions over a duration: an order statistic's sorted values too), scan bodies included. A window over `w` microseconds holds at most as many points as ticks arrive within `w`, so reserve for your busiest stretch. Growth past `n` stays correct, just not allocation-free. Time-weighted EMAs (`ema(x, halflife="5min")`) keep no points and need nothing. A clone of a stream keeps the room reserved.

A `PanelStream` also allocates when it **adds a lane** (the new instrument's kernel state). `reserve_lanes(n)` reserves the shared scratch space; `PanelStream::reserve_time_windows(n)` reserves the time windows of every lane, including lanes added later. Steady-state cross-sections allocate nothing.

How it is checked:

- `engine/tests/no_alloc.rs` installs a counting global allocator and runs random programs of every kind (scans, time windows, fixed point, brokers with one exit slot or two, strategies, `cs_*` ops, panel strategies, higher timeframes on `fmod` buckets and calendar tables with gated nodes, on one instrument and on panels) and every golden program for 10,000 ticks of awkward data each: zero allocations, through `update`, `update_into` and `PanelStream::update`, and for rejected calls (wrong input or output counts, a backwards or NaN timestamp, too few lanes), whose state must equal an untouched clone's afterwards. A second test checks the time-window exception: an unreserved time window allocates only when it grows past its largest size. A third checks long count windows, for every count-window kernel at windows of 4,095, 4,096 and 4,097 (the edge of what is reserved at load, and of `rmin`/`rmax`'s deque, which holds one point more than the window) and 10,000. Windows of up to 4,096 never allocate, warm-up included. Longer ones allocate during their first `n` steps only. None allocates after its warm-up: not the stream, not a clone, not a stream restored from a snapshot of a full window, and not a stream restored from a snapshot taken halfway through the warm-up, once its windows have filled (the allocations it makes finishing its warm-up are allowed, and counted for the windows of up to 4,096: none).
- The tick-path modules deny `unwrap`, `expect`, `panic!` and `unreachable!` in clippy; indexing is in range by the parser's checks. Integer arithmetic on tick counts is done in `i128`, so no input bits can overflow it.
- The `cargo fuzz` targets below search for panics, and check backtest == live, on any bytes.

Snapshots keep these promises: `snapshot_len` and `snapshot_into` a big-enough buffer allocate nothing (the no-allocation test takes snapshots between ticks), and a restored stream has the same tick path. `snapshot()` and `restore` allocate.

## Panels: many instruments

A signal runs over many instruments at once ([design 0004](design/0004-cross-sectional.md)). Each instrument is a *lane* with its own kernel state, which steps only on the rows where that instrument is present, so `lag(close, 1)` is its own previous bar. The `cs_*` operators (`cs_rank`, `cs_zscore`, `cs_demean`, `cs_mean`, `cs_sum`, `cs_count`, `cs_top`, `cs_bottom`, with `by=` and `among=`) compare the lanes present at the same row. Any program runs on a panel; one without `cs_*` ops gives each lane exactly what `backtest` gives on that instrument alone. `Program::is_panel()` says whether a program has `cs_*` ops. Run on a single instrument (`backtest`, `Stream`), such a program sees a cross-section of one lane, always present.

```rust
use weir_signals::Program;

let program = Program::load("momentum.weir-ir")?;     // e.g. cs_zscore(close / lag(close, 20) - 1)
assert!(program.is_panel());

// Backtest: `lanes` instruments on a grid of `rows` timestamps, everything lane-major.
let (lanes, rows) = (500, 2520);
let close: Vec<f64> = load_closes();                  // close of lane l at row r: close[l * rows + r]
let presence: Vec<bool> = load_presence();            // whether lane l has row r: presence[l * rows + r]
let mut out = vec![0.0; program.outputs().len() * lanes * rows];
program.backtest_panel(&[&close], &presence, lanes, rows, &mut out)?;
// output j of lane l at row r is out[(j * lanes + l) * rows + r]; NaN where the lane is absent

// Live: one cross-section per call.
let mut live = program.panel_stream();
let mut z = vec![0.0; 3];
live.update(&[101.5, 87.2, 12.9], &[true, true, false], &mut z)?;   // 3 lanes; lane 2 absent (NaN)
let mut z = vec![0.0; 4];
live.update(&[101.7, 87.0, 13.1, 40.0], &[true, true, true, true], &mut z)?;   // a 4th lane lists
```

- **Lane order matters, and is yours to keep.** Sums run over the lanes in lane order, and `cs_top` / `cs_bottom` and ranks break ties by lane, so a backtest and a live process must number instruments the same way. Weir's Python package numbers them by first timestamp, then by name, which is also the order in which a live process first sees them.
- **`PanelStream::update`** takes `presence` with one entry per lane, `values` with one row of inputs per lane (input c of lane l at `values[l * inputs + c]`) and fills `out` with one row of outputs per lane (output j of lane l at `out[l * outputs + j]`). Giving more lanes than the stream has adds lanes with fresh state, the state a backtest gives an instrument before its first row (`add_lane()` does it explicitly); a delisted instrument simply stays absent, and fewer lanes than before is a `TickError::LaneCount`. Lanes are never removed: a delisted instrument's lane keeps its state (and its place in a snapshot), and each update loops over every lane, so a long-running stream whose universe turns over should be restarted now and then from a fresh warm-up. Absent lanes' values are ignored, and their outputs are NaN.
- **Timestamps** are checked per lane: a present lane's timestamp must not be NaN or older than that lane's previous one (`LaneTimeWentBack`, `LaneTimeIsNan`). Absent cells are not checked.
- **Bits.** `backtest_panel` gives the same bits as feeding the rows one by one to a fresh `PanelStream`, adding each lane at its first row, and both give the Python engines' bits.
- **Sparse panels: `backtest_panel_long`.** The dense grid holds `lanes * rows` cells whether or not they are present. For instruments that list and delist over a long history (15-minute bars of 200 coins over six years: 240,000 rows, 15% present), give only the present cells, *timestamp-major*: cell i at grid row `row[i]` of lane `lane[i]`, `row` never decreasing, each lane at most once per row (in any order within it). Input c of cell i is `inputs[c][i]`, output j goes to `out[j * cells + i]`, and every cell gets the bits `backtest_panel` gives it; memory follows the cells, not the grid. Rows with no cell are allowed (a portfolio still runs there, as on the grid). Bad cells are a `TickError` (`CellsLength`, `CellOutOfRange`, `CellsOutOfOrder`, `DuplicateCell`). Python's backtests use this layout (LUC-57, [design 0004 §12](design/0004-cross-sectional.md#12-sparse-panels-as-built-luc-57)).

```rust
// cs_demean(close) on 2 lanes and 2 rows, from its 3 present cells
let (row, lane) = ([0, 0, 1], [1, 0, 0]);   // row 0: lanes 1 and 0; row 1: lane 0 alone
let close = [20.0, 10.0, 11.0];
let mut out = [0.0; 3];
program.backtest_panel_long(&[&close], &row, &lane, 2, 2, &mut out)?;
assert_eq!(out, [5.0, -5.0, 0.0]);           // output j of cell i at out[j * cells + i]
```
- **Storing only some outputs: `backtest_panel_long_outputs`.** A parameter sweep reads a few columns of each run (design 0017, phase 5: `weir.sweep` keeps a panel strategy's `account_equity` and trade columns: 5 of a strategy's 17 outputs, or 7 of 20 for a reversing one), and on a sparse intraday panel each output column is as long as the cells. `program.backtest_panel_long_outputs(inputs, row, lane, lanes, rows, outputs, out)` takes a list of output indices (into `outputs()`, in the order they are written; an index may repeat) and writes output `outputs[m]` of cell i to `out[m * cells + i]`, so `out` holds `outputs.len() * cells` values. The other outputs are computed but not stored: every node still runs, in the same order on the same values, so each stored column has exactly the bits `backtest_panel_long` gives it, and the overflow report is the same. It saves the output buffer only: the run's own working memory is the same (one column per live node, a broker's or a portfolio's outputs all at once). An index that is not an output is `TickError::OutputIndex`; the other errors are `backtest_panel_long`'s. `backtest_panel_long` itself is unchanged.
- **Allocation.** Adding a lane allocates (its kernel state; `reserve_lanes(n)` reserves the shared scratch space ahead of time). Otherwise `update` allocates nothing, but for time windows growing past their reserve (see [Guarantees](#guarantees-on-the-tick-path)).
- **Fixed-point overflows** in a panel backtest are reported as `PanelOverflows { count, first: Some((row, lane)) }`.
- **Panel strategies** ([design 0004](design/0004-cross-sectional.md), phase 5) save as IR 8 and run the same way. Each lane has its own broker (the #14 kernel), and its own sleeve of `capital / sleeves` as starting cash. The last input is `_delist`, which is 1 on an instrument's last bar when it delists: its position is closed at that bar's close (a market-on-close exit). The outputs are the broker's 15 columns per lane (18 for a reversing strategy, IR 10: a delisting can close a position reversed into at that bar's open, design 0016), then `account_equity` and `account_cash`. These are the same on every present lane of a row: each lane's latest equity (or cash), held while the lane is absent, summed in lane order, plus a sleeve of cash for each sleeve no lane has used yet.
- **Portfolios** ([design 0015](design/0015-portfolio-broker.md)) save as IR 9, or IR 27 with `absent="hold"`, and run the same way: one `portfolio` node trades target weights from one shared cash account across the lanes. Its inputs are the portfolio's own (at least `open` and `close`), then `_delist` (as for panel strategies), then `_t` if it charges borrow and has no timestamp input of its own. Its 25 outputs per lane are the lane's `units`, `mark`, `weight` (drifted), `target`, `order` (the rebalance order waiting for the next open; a bust account's liquidation orders are not in it, see below), the fill of this row (`fill_qty`, `fill_price`, `fill_cost`, `fill_reason`: 1 rebalance, 2 liquidation), a delisting's close (`delist_qty`, `delist_price`, `delist_cost`) and `missed`, then the account's, the same on every present lane: `equity`, `cash`, `gross`, `net`, `turnover`, `costs`, `borrow`, `rebalanced`, and the counters `scaled`, `clipped`, `shortfalls` (W0904 to W0906) and `stopped`. The node's state is the panel's, not a lane's: a row with no lane present still runs (a pending order misses its fill). On one instrument it is a portfolio of one lane, always present. Phase 3 (D8): the `lot` arg (the node's sixth) rounds every target position toward zero to a whole number of lots, the lot read as an exact decimal with design 0002's float-noise snap (NaN or 0: fractional; a lot that isn't a positive decimal with at most 15 places gives that lane no order), and the `min_notional` param keeps back an order whose notional at the decision's close is below it; a buy scaled for a cash shortfall is rounded to its lot again and kept back below the minimum. A portfolio on a tick grid saves as IR 11: its `portfolio` line has two more params, the tick's numerator and denominator; `open` and `close` arrive as tick counts, the adverse move is whole ticks, money is design 0002's `(units * (ticks * p)) / q`, and `mark`, `fill_price` and `delist_price` leave through the program's `t2p` outputs as prices. So the `order` column (and `portfolio_orders`) holds whole lots above the minimum. A lot the node can't apply (not such a decimal, or more than 2^53 lots) gives that lane no order and is counted with the fixed-point overflows (`overflowed()`, and the C ABI's overflow counts), as a tick overflow is.
- **Live portfolios** ([design 0015](design/0015-portfolio-broker.md), phase 4). After each `PanelStream::update`, **`PanelStream::portfolio_orders(&mut orders)`** writes every order to send for the next open, one signed quantity per lane (0 for none): the `order` output of each lane after a rebalance, and, once the account has gone bust (`stopped` is 1), `-units` for every lane still holding units, an absent lane included, until each has filled (a lane that can't trade at that open is sent again). It returns `Ok(false)` for a program without a portfolio, and `TickError::OutputCount` unless `orders` has one entry per lane; it never allocates. The next update's `fill_qty`, `fill_price` and `fill_cost` are what the backtest filled for them, and `delist_*` the delisting closes (send `_delist = 1` on an instrument's last bar). On a single `Stream` of a portfolio program, the liquidation orders are `-units` while `stopped` is 1 and `units` is not 0.
- **The C ABI** has the same calls with no variable-length data: `weir_panel_batch(program, columns, n_columns, presence, lanes, rows, out, err, err_len, overflow)` with lane-major arrays (presence as bytes, nonzero where present), `weir_panel_batch_long(program, columns, n_columns, row, lane, cells, lanes, rows, out, err, err_len, overflow)` with the present cells (`row` and `lane` as `size_t` arrays), `weir_panel_batch_long_outputs(program, columns, n_columns, row, lane, cells, lanes, rows, outputs, n_outputs, out, err, err_len, overflow)` storing only the `n_outputs` outputs listed in `outputs` (a `size_t` array), and `weir_stream_update_panel(stream, values, n_values, presence, lanes, out, n_out)` on a handle from `weir_panel_stream_new(program)`.

## Snapshots: restarting without a replay

A live process can save a stream's exact state and restore it after a restart, so it doesn't replay its history through `warmup` ([0006](design/0006-rust-api.md), D7). A restored stream continues **bit for bit** as if it had never stopped: a stream that snapshots at tick *k* and restores gives, from *k* on, the same outputs as one that ran straight through.

```rust
use weir_signals::{Program, SnapshotError, Stream};

let program = Program::load("mean_rev.weir-ir")?;
let mut stream = program.stream();
stream.warmup(&[&history_close, &history_t])?;

// before shutting down (or every so often):
std::fs::write("mean_rev.weir-state", stream.snapshot())?;

// after the restart:
let bytes = std::fs::read("mean_rev.weir-state")?;
let mut stream = match Stream::restore(&program, &bytes) {
    Ok(s) => s,
    Err(SnapshotError::WrongProgram { .. }) => {
        // the signal changed since the snapshot: start fresh and replay instead
        let mut s = program.stream();
        s.warmup(&[&history_close, &history_t])?;
        s
    }
    Err(e) => return Err(e.into()),
};
stream.reserve_time_windows(4096);      // reservations aren't part of the state
let z = stream.update(&[101.5, 1.8e15])?;
```

- **`snapshot()`** returns the bytes in a new `Vec<u8>`. To take snapshots on a hot path without allocating, ask `snapshot_len()` once and call `snapshot_into(&mut buf)` with a buffer of yours: it returns the length written, or `SnapshotError::BufferTooSmall { needed, got }`. The length changes as the windows that keep a varying number of points (time windows, rolling minima and maxima) gain or lose them, 16 bytes a point, so leave some room. Neither allocates.
- **`Stream::restore(&program, &bytes)`** builds a fresh stream and loads the state into it, so a failed restore never leaves a half-loaded stream. It allocates, and doesn't keep a `reserve_time_windows` reservation: reserve again after restoring. The restored stream remembers the timestamps it last accepted, its tick count and its overflow count.
- **Panels** work the same way: `PanelStream::snapshot()`, `snapshot_into`, `snapshot_len` and `PanelStream::restore`. The snapshot holds every lane so far (each instrument that has listed, present or not) with its kernels' state, held `cs_account` value and last timestamps, so lanes listing after the restore get the numbers they would have had, and then a portfolio's state (its lane count, each lane's units, mark and pending order, and the account), which spans the lanes. Reserve lanes and time windows again after restoring.
- **From Python.** `live.save_state("mean_rev.weir-state")` in Python writes these bytes (from either of Python's engines), and `weir.load_state(mean_rev, path)` reads the ones `snapshot()` writes here, so a stream warmed up in a research process can be shipped to a Rust process and back. Python's snapshots name the fingerprint of the program as `save()` writes it, which is what `Program::load` of the saved file gives. A Python live panel also needs its instruments' names when it restores (`instruments=`): the snapshot numbers lanes, as `PanelStream` does.
- **Same program only.** A snapshot names its program by fingerprint, and `restore` refuses one of another program, including one that differs only in a parameter (`ema(x, 20)` and `ema(x, 30)` keep the same state, so only the fingerprint tells them apart). Because the fingerprint ignores comments and the `writer` line, re-saving the same signal from a newer Weir keeps old snapshots valid.
- **Never a panic.** Any bytes give a stream or a `SnapshotError`:

| `SnapshotError` | When |
|---|---|
| `WrongProgram { expected, found }` | The snapshot is of another program (the fingerprints). With equal fingerprints, the programs differ in which inputs are timestamps (`Program::with_time_inputs`, for IR 1 to 6). |
| `UnsupportedVersion { found, min, max }` | A snapshot format version this engine doesn't read (it reads version 1). |
| `Corrupt { offset, reason }` | Not a snapshot, any changed byte (the checksum catches every single-byte change), or state no stream can be in (a ring position outside its buffer, counts that don't match a window's contents, ...). |
| `Truncated { needed, got }` | The bytes end before the snapshot does. |
| `WrongKind { panel }` | A `PanelStream`'s snapshot given to `Stream::restore`, or the reverse. |
| `BufferTooSmall { needed, got }` | `snapshot_into` was given a buffer shorter than the snapshot. |

### The snapshot format

Binary, little-endian, the same on every platform. Floats are written as their bits (`f64::to_bits`), so NaN payloads and `-0.0` survive. Only mutable state is written; window lengths and other parameters come from the program, and a buffer whose length differs from the program's is `Corrupt`.

```text
offset 0   "weir-state"         magic, 10 bytes
       10  version     u32      1, separate from the IR version
       14  length      u64      the whole snapshot's length, checksum included
       22  kind        u8       1: a Stream, 2: a PanelStream
       23  fingerprint u64      Program::fingerprint()
       31  time inputs u32      how many, then each one's index as u32
           ticks       u64      calls accepted
           overflows   u64 u64  fixed-point overflows so far: the count, the first row
   a Stream:
           the last timestamp of each time input, f64
           for each node in order: a tag (u8), then that kernel's state
   a PanelStream:
           lanes       u64      lanes so far
           for each lane, in lane order: its last timestamps, then its nodes as above
           checksum    u64      FNV-1a 64 over every byte before it
```

Python's reference engine writes and reads the same format (`python/weir/snapshot.py`, with each kernel's `save` / `load` in `engine_py.py`), and a test requires both engines to give the same bytes for the same state.

A node's tag says which kernel's state follows (0 for a node without state); a tag that differs from the program's node is `Corrupt`. The tags: 1 `lag`, 2 `rsum` / `rmean`, 3 `rvar` / `rstd`, 4 `rmin` / `rmax`, 5 `ema`, 6 `cumsum`, 7 `cummax` / `cummin`, 8 `expmean` / `expstd`, 9 `ffill`, 10 `barssince`, 11 `rcount`, 12 `rord`, 13 `rco`, 14 `rmdev`, 15 `rwsum`, 16 `cumprod`, 17 `rmom`, 18 `rargext`, 19 `valuewhen`, 20 `icumsum`, 21 `irsum`, 29 `trsum` / `trmean`, 30 `trvar` / `trstd`, 31 `trmin` / `trmax`, 32 `tema`, 34 `trord`, 35 `trco`, 40 `scan`, 41 `broker`, 42 `cs_account`, 43 `portfolio`, 44 `tf`, 46 `evper`. Each kernel writes what its `step` changes: a ring buffer with its position and counts, a Neumaier sum with its compensation term, a deque's points, an EMA's value, a scan's state variables followed by its body's nodes, a broker's position, cash, pending orders and brackets (the same 12 values with one exit slot or two: the slots are per-bar outputs; a capacity broker, IR 15, writes a 13th, `exiting`, a `u8` that is 1 while an exit's rest is pending; then a broker with margin, IR 16, writes its four rates read at the last close, `f64`s in the order long initial, short initial, long maintenance, short maintenance, and one with financing its six values: the open trade's financing so far, the last stepped bar's time, the funding of bars skipped since, and the cumulative funding, borrow and carry; then a broker with entry orders, IR 19, writes the resting entry's stop level and its age, two `f64`s, the age a whole number from 0 to `expire`; then a broker with trade management, IR 22, writes the best price since the fill (`f64`), whether the trail is on (a `u8`, 1 only for a broker with a trail), the trail's distance decided with the entry and the breakeven floor (`f64`s); one with sizing, IR 29, ends with the waiting entry's size, its lot and its decided quantity (`f64`s), and one with trade state, IR 30, after those, with the best price since the fill (only without trade management, which wrote it), the bars since the fill, the worst price since it, R per unit, the stop and the target last shown and the side of the entry the last bar began with (`f64`s), and one with scaling, IR 31, last, with its entries so far, the pending part's units and lot, the legs' lot, and the stop value and three target values fixed with the first entry (`f64`s), then for each leg but the last whether it filled (a `u8`), its units, the next leg's level, and the fraction and level decided with the pending entry (`f64`s)), a `cs_account` lane's held value. Node values aren't written: every tick computes each node before any node reads it.

**Rolling order statistics, co-moments, mean deviations and weighted sums** (IR 14, [design 0019](design/0019-indicators.md)): `rord` (12), `rmdev` (14) and `rwsum` (15) write their ring (a buffer: `u64` count, then the `f64`s), its head, the values seen and the NaNs among them (`u64` each); an order statistic's sorted window is never written, `restore` rebuilds it from the ring. `trord` (34) writes its deque's points (`u64` count, then `t`, `x`). `rco` (13) writes its ring of `(x, y)` pairs (`n` pairs, no count), its head, the values seen, the incomplete pairs, the pairs with an infinity, the complete finite pairs `k` and the row counter (`u64` each), then the moments: the pivots `px`, `py`, the means, `Cxx`, `Cyy`, `Cxy`, the latest pair (`f64` each) and the runs of equal x and of equal y (`u64`). `trco` (35) writes its points (`u64` count, then `t`, `x`, `y`), the pairs with an infinity, the recompute counter and `k` (`u64`), then the same moments. These are the layouts the Python engine wrote in design 0019's phase 1, which ran these ops in Python only, so its snapshots restore in both engines. `restore` checks every count, run and row counter against the window.

**Everyday operators** (IR 20, [design 0040](design/0040-everyday-operators.md)): `cumprod` (16) writes its product (`f64`) and whether it has started (`u8`). `rmom` (17), skew and kurtosis, writes its ring exactly as `rmdev` does. `rargext` (18), bars since the window's high or low, writes the deque of `rmin` / `rmax` exactly. `valuewhen` (19) writes its ring of the last `occurrence + 1` captures (a buffer: `u64` count, then the `f64`s, NaN in a slot not yet written), its head and the captures so far (`u64` each); `restore` checks both against the ring. `mod`, `floor`, `ceil` and `round` keep no state.

**Event inputs** (IR 17, [design 0023](design/0023-events.md)): after a stream's nodes come each event input's next sequence number (`u64`), then each input's state, tag 45: the end of the last row taken, the last `known_at` pushed (`f64`s), the queue and the events waiting for `at_open` (each a count, then per event `e` (NaN while it is late and not yet applied), the sequence number (`u64`), `known_at`, and its values: the fields, `period`, `revision`, the time the vendor gave and the clock when pushed, `f64`s), the revisions (a count, then each period and its highest revision, in period order), then the plain visibility's cursor and `at_open`'s, if the program reads them: the event program's nodes (tags and kernels, as a stream's), every node's value (a buffer), the last `e`, the count (`u64`), the row's end, each count window (by width) as a count and its times, and the arrivals (for a global input on a panel, the sums since the first event, then each lane's): the count at the lane's last row (`u64`) and per `new_sum` its sum, compensation and whether it has seen a value. A panel writes each lane's per-instrument inputs after that lane's nodes; then the listings (a count, then each listing's per-instrument inputs), each input's next sequence number and each global input's state; the portfolios last. `evper` (46), the ring of `first`, `latest` and `period_ago`, writes its length (`u64`) and each period with its first and latest print. `restore` checks the queue's order (late events first, then times in order, `known_at` in order), the revisions' order, the window times and the counts.

**Higher timeframes** (IR 12, [design 0018](design/0018-timeframes.md)): a `tf` node (tag 44) writes its table cursor as the last timestamp it looked up (`f64`, NaN before the first; the cursor is the first part of the table that ends after it, so `restore` finds it again), the flags `started`, `counting`, `open`, `closed` (`u8` each), the open bucket's start, end and date (`f64`), its value count (`u64`), its first, last, max and min (`f64`), its Neumaier sum and compensation, and the last completed bucket's value, start, end and date (`f64`). A gated node (`on <node>`) holds its outputs between the rows its gate is true: after its kernel's state come its outputs, as a buffer (`u64` count, then the `f64`s). A snapshot taken in the middle of a bucket restores to the same bits; the cursor and the held values are what makes that so. A `fresh` node (IR 13) writes the same fields: what else it uses, the end of the calendar's bucket after the last completed one, is a function of that bucket's end, so `restore` finds it again.

**The portfolio node** (tag 43) is cross-lane: one state for every lane, laid out byte by byte in [design 0015](design/0015-portfolio-broker.md#12-phase-2-as-built) (the lane count, five `f64`s per lane, then the account). In a `Stream` it follows the node's tag, with one lane. In a `PanelStream` each lane's copy of the node writes an empty state (no lanes, a fresh account) after its tag, and the portfolio's state across the lanes follows the last lane (one per portfolio node, in node order), before the checksum; its lane count must equal the stream's. Python's engine writes the same bytes.

## The `weir-run` example binary

`weir-run` loads a saved file and runs it on columns of data, which is handy for checking a file before wiring it into a Rust program. Build it from a checkout with `cargo build --release --example weir-run`; it lands in `target/release/examples/`.

```text
weir-run PROGRAM DATA              run tick by tick (Stream::update_into)
weir-run --backtest PROGRAM DATA   run over whole columns (Program::backtest)
weir-run --panel PROGRAM PANEL     run a panel, one cross-section at a time (PanelStream::update)
weir-run --panel --backtest PROGRAM PANEL   run a whole panel (Program::backtest_panel)
weir-run --describe PROGRAM        print the IR version, fingerprint, inputs and outputs
weir-run --version                 print the IR versions this engine reads
```

`DATA` is a binary file: the 8 bytes `weircols`, the number of columns and the number of rows as little-endian `u64`s, then each column in turn as little-endian `f64`s, in input order, with timestamps in microseconds and fixed-point prices in ticks. From numpy:

```python
import struct, numpy as np
t_us = timestamps.astype("datetime64[us]").astype(np.int64).astype(np.float64)
arrays = [close, t_us]
with open("data.cols", "wb") as f:
    f.write(b"weircols" + struct.pack("<QQ", len(arrays), len(arrays[0])))
    for a in arrays:
        f.write(np.ascontiguousarray(a, dtype="<f8").tobytes())
```

The output is one line per tick: each output's `f64` bits as 16 hex digits, so results compare bit for bit.

`PANEL` is the same idea for many instruments: the 8 bytes `weirpanl`, the number of input columns, lanes and rows as little-endian `u64`s, then the presence mask (`lanes * rows` `f64`s, nonzero where lane l has row r, at `l * rows + r`), then each input column laid out the same way. The output is one line per present cell, by row and then lane: the row, the lane, then each output's bits. Run live, a lane is added at the first row where it is present. The exit status is 0 on success, 1 for a usage error, 2 if the program doesn't load, 3 if the engine rejects the data (e.g. a timestamp goes backwards) and 4 for a malformed data file.

## From C: `weir.h`

[`engine-capi/include/weir.h`](../engine-capi/include/weir.h) declares the C interface of the `weir-capi` shared library (`libweir_engine.so`, `libweir_engine.dylib`, `weir_engine.dll`), which is what Weir's Python package loads. It is hand-written to mirror [`engine-capi/src/lib.rs`](../engine-capi/src/lib.rs) one to one, with a comment per function on ownership and status codes. A test reads both files and compares every prototype, and CI compiles and runs [`engine-capi/tests/c/smoke.c`](../engine-capi/tests/c/smoke.c) against them on Linux, macOS and Windows (MSVC).

```c
#include "weir.h"

WeirProgram *p = weir_program_load("mean_rev.weir-ir");
if (!p) { fprintf(stderr, "%s\n", weir_last_error()); return 1; }
WeirStream *s = weir_stream_new(p);
weir_stream_reserve_time_windows(s, 4096);
double tick[2] = {101.5, 1.7e15}, z;
if (weir_stream_update_checked(s, tick, 2, &z) != WEIR_OK) {
    fprintf(stderr, "rejected: %s\n", weir_last_error());   /* nothing changed */
}
weir_stream_free(s);
weir_program_free(p);
```

- Build the library with `cargo build --release -p weir-capi`; it lands in `target/release/` (on Windows, link against the import library `weir_engine.dll.lib`).
- **Status codes:** `WEIR_OK` (0), `WEIR_REJECTED` (1: nothing changed; `weir_stream_last_error` fills a `WeirTickError` with the kind, `WEIR_TICK_INPUT_COUNT` to `WEIR_TICK_LANE_TIME_IS_NAN`), `WEIR_PANIC` (2: a panic caught at the boundary, which the engine promises never to raise).
- **`weir_last_error()`** returns the last failure on the calling thread as text (`""` if none), for every function that can fail, loading included. A rejected tick records the error itself and the message is built only when you ask, so the tick path stays allocation-free.
- **Ownership:** every handle a function returns is the caller's, freed once with the matching `*_free`. Streams keep their own reference to the program, so the program can be freed first.
- **`weir_version()`** returns the version of the library loaded, such as `"0.9.0"`: static text, never null.
- **The "futures chains" section is provisional.** Its 10 functions may change in a 1.x feature release, with a changelog entry. Saved futures programs keep working.
- **The last section of the header is private.** Its 14 functions serve Weir's own Python package and may change or go in any release; don't call them. Use `weir_program_from_ir` instead of `weir_compile`, and `weir_stream_update_checked` instead of `weir_stream_update`.
- **Snapshots** take two calls: `weir_stream_snapshot(s, NULL, 0, &len)` gives the size, then `weir_stream_snapshot(s, buf, cap, &len)` fills your buffer (`WEIR_REJECTED` with the size needed in `len` if it is too small; it never allocates). `weir_stream_restore(program, bytes, len, &err)` returns a new stream or NULL, with the reason in a `WeirSnapshotError` (`kind` is one of `WEIR_SNAPSHOT_WRONG_PROGRAM`, `_UNSUPPORTED_VERSION`, `_CORRUPT`, `_TRUNCATED`, `_WRONG_KIND`, with the fingerprints, offset or lengths) and the message in `weir_last_error()`. `weir_panel_stream_snapshot` and `weir_panel_stream_restore` do the same for panels.

```c
size_t len;
weir_stream_snapshot(s, NULL, 0, &len);            /* the size */
uint8_t *buf = malloc(len);
weir_stream_snapshot(s, buf, len, &len);           /* the bytes: save them */
/* ... after the restart ... */
WeirSnapshotError err;
WeirStream *r = weir_stream_restore(p, buf, len, &err);
if (!r) fprintf(stderr, "refused (%u): %s\n", err.kind, weir_last_error());
```

## Benchmark

`engine/benches/tick.rs` times single `update` calls on four saved programs (a z-score, ATR Trend, a time-window EMA and the ATR Trend strategy, in `engine/benches/programs/`, written by `make.py` there) and prints p50 / p99 / max per program:

```text
cargo bench --bench tick
```

It needs no dependencies. Results on one machine are in the [README](../README.md#running-a-signal-from-rust). It is not a CI gate: shared runners are too noisy.

## Fuzzing

`engine/fuzz/` is a [`cargo fuzz`](https://rust-fuzz.github.io/book/cargo-fuzz.html) crate, outside the workspace so that `cargo test` and the wheels don't need nightly Rust:

```text
cargo install cargo-fuzz
cd engine
cargo +nightly fuzz run from_ir        # any bytes, UTF-8 or not: a program or a LoadError
cargo +nightly fuzz run update         # golden programs, any f64 bits and timestamps; live == backtest
cargo +nightly fuzz run panel_update   # the same as panels of 1 to 8 lanes
cargo +nightly fuzz run restore        # any bytes as a snapshot: a stream or a SnapshotError
```

`update` and `panel_update` also check that the ticks a stream accepted give the same bits as a backtest over them. `restore` feeds `Stream::restore` and `PanelStream::restore` raw bytes, bytes with a valid checksum written over them (so they reach the kernels' checks), and real snapshots with bytes edited and the checksum recomputed; a stream that restores must tick without panicking, and its snapshot must be the bytes it came from. The [fuzz workflow](../.github/workflows/fuzz.yml) runs each target for five minutes every week and on demand, and uploads any crash as an artifact; reproduce one with `cargo +nightly fuzz run <target> <file>`.

## The file format (IR 7 to 33)

A saved file is text, so it reads well in review and diffs:

```text
weir-ir 7
writer weir-signals 0.9.0
signal mean_rev
input 0 close Price
input 1 t Time time
output 0 value Ratio
inputs 2
nodes 6
input 0 1 0.0
rmean 1 0 1 20.0
sub 2 0 1 0
input 0 1 1.0
trstd 2 0 3 1 600000000.0
div 2 2 4 0
output 5
```

- `weir-ir <version>` comes first. Blank lines and lines starting with `#` are ignored anywhere.
- The declaration lines come before `inputs`:
  - `writer <name> <version>`: what wrote the file. For error messages only; it never changes behaviour.
  - `signal <name>`: the signal's name.
  - `input <i> <name> <unit> [time] [tick=p/q]`, one per input, in order. `time` marks a timestamp input; `tick=p/q` a fixed-point price input that takes tick counts.
  - `output <j> <name> <unit>`, one per output, in order. A signal with one output names it `value`.
  - IR 24, a program with calendar fields (LUC-119): the `input` lines also declare each field's hidden column, last, named as the field reads (`hour(t,_America/New_York) Ratio`), and the `output` lines name the outputs `out0`, `out1`, ..., as the program's in-process text does. Then come `label <j> <name>` (output j's name), `zone <id> <name> <lo> <hi> <n>` with n `offset <from µs> <offset µs>` lines (the zone's UTC offset from each change on, the first at `lo`), `sessions <id> <key>` followed by that calendar's `"1D"` table as a `calendar <id> ...` section, and one `derived <input> <field> <src> zone|sessions <id>` line per hidden column. The engine checks each `derived` line against its input's name, computes the column from timestamp input `src`, and drops it from the program's inputs. A `derived` line in an older file is refused (`NeedsPython`).
- The rest is the same node format as IR 1 to 6 (`signal.ir.to_text()`), with one node per line: `<op> <nargs> <args...> <nparams> <params...>`, and the output line last. A panel program has IR 6's `lanes 1` line after `inputs`, and its `cs_*` nodes take three args, `x`, `by` and `among`, where an empty slot is a constant NaN.
- Units are the annotation's name (`Price`, `Volume`, `Notional`, `Ratio`, `Bool`, `Time`, `Duration`) or, for a derived unit, its algebraic name (`price/volume`). The engine doesn't interpret them; `InputSpec::unit()` and `OutputSpec::unit()` return them as text.
- **Fingerprint:** `Program::fingerprint()` is FNV-1a 64 over the normalised lines, leaving out the header, comments, `writer` and `signal`, and before `inputs` every line but `input` and `output` (IR 24's `label`, `zone`, `sessions` and `derived` lines; no earlier version has others there). Saving the same signal again, even from a newer Weir, gives the same fingerprint.

### Higher timeframes (IR 12)

A signal with a higher timeframe ([design 0018](design/0018-timeframes.md)) saves as IR 12. Here, a daily close above its 20-day mean on a session calendar for 2024 (09:30 to 16:00 New York time, 4 July a holiday). Three things are new: the `calendar` table, the `tf` nodes, and the gate `on 3`.

```text
weir-ir 12
writer weir-signals 0.9.0
signal daily_trend
input 0 t Time time
input 1 close Price
output 0 value Bool
inputs 2
calendar 0 1 8
shape 1 0 23400000000
group 10 604800000000 7 1
run 5 1704119400000000 86400000000 19723 1 0
group 16 604800000000 7 1
run 5 1710163800000000 86400000000 19793 1 0
run 3 1719840600000000 86400000000 19905 1 0
run 2 1720186200000000 259200000000 19909 3 0
run 4 1720531800000000 86400000000 19913 1 0
group 16 604800000000 7 1
run 5 1721050200000000 86400000000 19919 1 0
group 8 604800000000 7 1
run 5 1730730600000000 86400000000 20031 1 0
run 2 1735569000000000 86400000000 20087 1 0
nodes 6
input 0 1 1.0
input 0 1 0.0
tf 2 0 1 6 1.0 0.0 0.0 0.0 1800000000.0 0.0
tf 2 1 1 6 6.0 0.0 0.0 0.0 1800000000.0 0.0
rmean 1 2 1 20.0 on 3
gt 2 2 4 0
output 5
```

- **`calendar <id> <shapes> <entries>`**, after `inputs` (and `lanes 1`) and before `nodes`, one per calendar table the program reads, numbered from 0 in order of first use. A table is the calendar's whole stated range (an exchange's `exchange_calendars` range, `Calendar(start=, end=)`, or 1970 to 2099), compressed losslessly into runs of evenly spaced buckets:
- **`timetable <id> <lo> <hi> <bar> <nvalues> <noffsets> <nparts>`** (IR 23, design 0039 phase 2), after the calendar tables, one per cost timetable the brokers read, numbered from 0 in order of first use: a cost by time of day over the range `[lo, hi)` (µs). It is followed by `values <v0> ... ` (`nvalues` of them, at most 257; `v0` is the default, `vk` the k-th window's), `noffsets` lines `offset <from> <offset>` (the zone's UTC offset in µs from instant `from` on, the first at `lo`, sorted; at most 4,096) and `nparts` lines `part <start> <end> <index>` (a window's piece as `[start, end)` µs into a local week from Monday 00:00, sorted and non-overlapping; at most 3,584). An instant `t` reads the offset in force at `t`, its week position `(t + offset + 3 days) mod 1 week`, and the value of the part holding it, or the default. Counts, order, bounds and every index are checked at load, before anything is allocated. A fill is priced at its bar's start; with `bar` (in µs, 0 for none) a market-on-close is priced at its bar's last instant. A row whose clock is outside `[lo, hi)` is refused before anything runs (`TickError::CalendarRange`), as for a timeframe.
- **`flatby <id> <calendar> <time of day> <n>`** (IR 25, design 0037 phase 2), after the timetables, one per calendar and `flat_by="HH:MM"` time the brokers read, numbered from 0 in order of first use: the flat-by instants of calendar table `<calendar>` at that local time of day (µs since midnight, which the broker's `flat_value` param names). It is followed by `n` lines `from <start> <before>` (whole µs; at most 131,072): the session `[start, end)` of the calendar table flattens at `end - before`, `before` being the entry of the last line whose `from` is at most `start`, one line per change (a half day, a change of the local time inside a session). Lines are sorted by `from`, the first at the table's start, each inside its range, each `before` at least 0 and different from the line before. They are checked at load.
- **`chain <kind> <bar> <calendar> <confirm> <exit_before> <published> <p> <q> <n>`** (IR 26, design 0038 phase 3), after the flat-by tables, at most one: a futures program's chain. `kind` is the roll rule (0 `before_expiry`, 1 `volume`, 2 `open_interest`), `bar` the bar's length in µs (a day or more: daily bars, each ending at its session's close), `calendar` the calendar table of its sessions (a `"1D"` table), `confirm` and `exit_before` the rule's counts, `published` the open interest's publication time of day (µs), and `p q` the spec's tick. It is followed by `n` lines `contract <k> <name> <last_trade> <first_notice> <cutoff> <instant>`, in order of `last_trade` (whole µs, each after the one before; the others whole µs or `nan`): the backstop's cutoff and `before_expiry`'s roll instant, which Python works out in the calendar's time zone (the stage uses the contract's deadline instead of a later cutoff: `exit_before` 0); a `nan` one is a refusal if the stage ever needs it. They are checked at load.
  - `shape <n> <off> <len> ...`: a bucket's in-session parts (a session less its lunch break; a week's sessions), offsets and lengths in µs from the bucket's start; the first part starts at 0 and the bucket ends where the last one does. Shapes are numbered in order.
  - `run <n> <start> <step> <date> <dstep> <shape>`: `n` buckets of one shape; bucket `k` starts at `start + k * step` µs and has the trading date `date + k * dstep` (days since 1970-01-01). A run of one bucket has steps of 0.
  - `group <count> <period> <dperiod> <runs>`, followed by that many `run` lines: the block of runs repeated `count` times (at least 2), repetition `r` shifted by `r * period` µs and `r * dperiod` days.

  The parser checks that the buckets are sorted and don't overlap, that every part lies inside its bucket, and that every instant and date, at every corner of every run and group, is a whole number below 2^53. It also checks the form Python's encoder writes, so the same buckets can't be spelled several ways: shapes distinct, all used, numbered in order of first use, with a gap between two parts; every run as long as it goes (no run continues the one before it); a run of one bucket with steps of 0; a group of at least two repetitions that saves lines, isn't followed by one more repetition of its block, and whose block isn't itself a shorter block repeated at the group's own pace. (The block length the encoder groups by isn't checked: a file grouped otherwise has the same buckets and another fingerprint.) A malformed table is `Parse`. Nothing is expanded: the engine keeps the runs (in `Arc`s, shared by every stream and lane) and its cursor walks them, jumping over gaps. The table's range is from its first bucket's start to its last bucket's end; a row outside it is `TickError::CalendarRange`. One-minute `"FX"` buckets for 1970 to 2099 (49 million) take 1,575 lines (65 kB), 20 years of NYSE sessions 647 lines and of NYSE hours 2,595 (96 kB).
- **`tf`**: a higher timeframe's accessor, args `(x, t)` with `t` a `time` input, params `(kind, mode, period, origin, bar, table)`: `kind` 0 to 10 (`first`, `last`, `max`, `min`, `sum`, `count`, `closed`, `fresh`, `start`, `end`, `date`; `fresh`, kind 7, needs IR 13 and is refused in an IR 12 file), `mode` 0 for the completed bar or 1 for the developing one (`so_far`, value kinds only), `period` and `origin` in µs for `"24/7"` UTC buckets computed with `fmod` (0 with a table), the base `bar` in µs, and `table`, the `calendar` id or -1.
- **`on <node>`** at the end of a stateful node's line (a scan's line, before its `{`): the node steps only on rows where `<node>`, a completed `tf ... closed` node defined before it, is true, and holds its outputs in between. Scan bodies take their scan's gate and have none of their own.
- **`rord <x>`** and **`trord <x> <t>`** (IR 14, design 0019): an order statistic of the window, params `(kind, n, q, interp, method, ascending, pct)`: `kind` 0 median, 1 quantile, 2 rank; `n` a count (at least 1) or, for `trord`, the window in µs; `q` in [0, 1]; `interp` 0 `linear`, 1 `lower`, 2 `higher`, 3 `nearest`, 4 `midpoint`, 5 `nearest_rank`; `method` 0 `average`, 1 `min`, 2 `max`; `ascending` and `pct` 0 or 1.
- **`broker`** with design 0022's flag word (IR 15, design 0021): a broker line normally has 15 params, or 17 on a tick grid (the tick's numerator and denominator). A capacity broker has 21: the 15, the tick pair (`0 0` off a grid), the flag word `1`, then `max_participation` (in (0, 1], or `inf` for no cap), `k` (finite, at least 0) and the open reference (0 the decision bar, 1 the backtest-only `fill_bar`); and 14 args: the 11, then the open reference volume (its value at the decision bar), `volume` and the delisting flag. The parser reads the flag word first and takes every count from its bits. It is a whole number below 2^53, in any decimal spelling (`1`, `1.0`, `+1` and `1e0` are all 1), whose bit 0 is capacity (IR 15), bit 2 margin and bit 3 financing (IR 16, design 0022); bit 7 entry orders (IR 19, design 0036); bit 8 percent costs (IR 21, design 0039); bit 9 trade management (IR 22, design 0036); bit 10 cost series (IR 23, design 0039 phase 2); bit 11 account rules (IR 25, design 0037 phase 2), bit 12 the futures roll block (IR 26, design 0038 phase 3); bit 1 splits (IR 18, design 0020 phase 3) and bit 4 cash dividends (IR 28, design 0020 phase 4), each with no params and one arg, the bar's `_split` and `_cash`; bit 5 the worst fill and bit 6 the delay (IR 33, design 0026), refused with sizing, trade state and scaling; so a file with a bit its IR can't have is refused, naming the IR it needs, bit 14 sizing (IR 29, design 0036 phase 3), bit 15 trade state (IR 30, design 0036 phase 4), bit 16 scaling (IR 31, design 0036 phase 5), and bits 17 to 52 are reserved (`Parse`). Each set bit's params follow the word in bit order, and its args follow the 11 in the same order. Margin has 6 params, `initial` (finite, above 0), `maintenance` (at least 0, below 1, at most `initial`), `initial_short` and `maintenance_short` (NaN: the same as long; the same ranges otherwise), the liquidation fee (a fraction of the notional, at least 0) and the deficit rule (0 owe, 1 forgive), and 2 args, the initial and maintenance series. Financing has 5 params, `borrow` and `carry` (fractions a year, at least 0), `funding` (a fraction per settlement, finite), the funding interval and the bar length (whole microseconds below 2^53, both positive when constant funding is on), and 3 args: the clock (`t`), the borrow series (percent a year; NaN: not borrowable) and the funding series (per unit held). Entry orders have 2 params, the stop type (0 none, 1 an absolute stop level, 2 a stop level in ticks, on a tick grid only; with a limit too, the entry is a stop-limit) and `expire` (0 for none, else a whole number from 1 to 65536), and 2 args, the stop level and `cancel`. Percent costs have 4 params and no arg: the slippage and half-spread percents as fractions (at least 0, below 1), then, on a tick grid only, the off-grid constant slippage and half spread (prices, finite, at least 0) that each fill's cost rounds with; outside a grid they are 0. Trade management has 5 params, fill-bar brackets (0 or 1), the trail flag (1: the `stop` arg is a trailing distance, in the form the stop mode gives: a price, a fraction of the fill price, or ticks), the activation level's mode (0 none, else as a bracket's), breakeven-moves-the-stop (0 or 1) and the offset's mode (0 none, else as a bracket's), and 2 args, the activation level and the offset; a mode in ticks needs a tick grid, a trail a stop mode, a breakeven that moves the stop a trigger mode, and fill-bar brackets with the "reverse" policy are refused with capacity. Cost series have 10 params: the scale of the series and timetables (finite, at least 0; 1 unless a stress sets it), `max_age` (0 for none, else a whole number of bars from 1 to 2^32; only with a series), then for each of slippage, half spread, slippage percent and half-spread percent its kind (0 a constant, not in the block; 1 a series, in price units or in percent; 2 a series in tick counts, the absolute fields on a tick grid only; 3 a timetable) and its timetable's id (-1 for none); and one arg per series, in that order, then the clock (`t`, a `time` input) when a timetable is used. Account rules have 18 params (`engine_py.ACCOUNT_PARAMS`): `start` (µs, `-inf` for none), the `calendar` id of its `"1D"` table, the flat-by kind (0 none, 1 a time of day, with a `flatby` section of that calendar and time, 2 `before_close`) and value (µs: the time of day below one day, or the duration), the daily loss (an amount, NaN for none), its basis (0 equity, 1 realized) and whether it fails (0 or 1), the drawdown (an amount, NaN for none), its trail (0 none, 1 end of day, 2 intraday) and lock (`inf` for none, else at least the capital less the drawdown), the path (0 TradingView's, 1 the worst), the target (an amount, NaN for none), `min_days`, `max_day_share` (in (0, 1], NaN for none), `max_trades_per_day` (0 for none), `max_contracts` (above 0, `inf` for none), `on_pass` (0 stop, 1 continue) and the bar length (whole µs, at least 1); and one arg, the bar's time (a `time` input). Capacity is refused with them. Bit 13 (IR 27, LUC-178) adds no params, args or outputs: what is left of a stop or target part-filled at the open pays that bar's funding. It needs bits 0 and 3. The delay has 1 param, its bars (a whole number from 1 to 64), and no arg; the worst fill has neither. Sizing (bit 14) has 2 params, each 0 or 1: whether the size is a series (then the size param is 0 and never read) and whether the quantity is fixed at the decision; and 2 args, the size series and the lot (each a constant NaN when not given). Trade state (bit 15) has no params and 1 arg, the program's `trade` node. Scaling (bit 16) has 5 params, the most entries a position takes (a whole number from 1 to 16), whether the exit arg is `part()`'s fraction (0 or 1), the number of target legs (1 to 3; 1 is the plain target), and the second and third leg's level modes (0 none, else as a bracket's); and 4 args, the first and second leg's fractions and the second and third leg's levels (each a constant NaN when not given). Capacity and margin are refused with it. Every param is checked at load. A program with no optional block writes no flag word, so its line is unchanged.
- **`trade <args>`** (IR 30, design 0036 phase 4), no params, at most one, in the main program only: the trade at the bar's close, 17 outputs (`position`, `side`, `in_position`, `entry_price`, `bars`, `entries`, `filled`, `exited`, `exit_reason`, `open_profit`, `open_pnl`, `open_r`, `best`, `worst`, `stop`, `target`, `pending`; prices in ticks on a tick grid, but `open_profit`). Exactly one broker has bit 15 set and names it as the bit's one arg. Its args are the ones that broker reads during the bar's fills, the same nodes in this order: open, high, low, close, the market-on-close flag, then in bit order capacity's three, the split, financing's three, the cost timetables' clock, the account rules' clock and the roll's three. No `cs_*` node or `portfolio` may read it and be read by its broker. Anything else is refused (`Parse`).
- **`rco <y> <x>`** and **`trco <y> <x> <t>`**: one output of the co-moments of `(x, y)`, params `(kind, n, has_x)`: `kind` 0 `cov`, 1 `corr`, 2 `slope`, 3 `intercept`, 4 `fitted`, 5 `residual`, 6 `r2`; `n` at least 2, or the window in µs; `has_x` 0 or 1 (0: `x` is a constant NaN and the kernel regresses on the row counter, or on the timestamp in a time window).
- **`rmdev <x>`**, param `n`: the mean absolute deviation around the window's mean. **`rwsum <x>`**, params `n w0 ... w(n-1)`: the weighted sum of the last `n` values, the weights oldest first and finite, in the exact float spelling.
- **Event inputs** (IR 17, design 0023), after the calendar tables and before `nodes`, per input: `event <k> <name> scope <instrument|global> bar <µs | session calendar <id>> delay <µs> period <0|1> revision <0|1> fields <n> [t <input>]` (`t` names the timestamp input the rows are read from when the program has more than one `time` input), then `n` lines `field <k> <j> <name> <unit> [time] [tick=p/q]`, then `evprog <k> <m>` and its `m` nodes: the event program, run once per event, whose inputs are the fields, then `e`, then `period` (NaN when not declared). It holds no `cs_*`, broker, portfolio, `tf`, `ev` or gate; **`evper <x> <period>`**, params `(n, which)`, is `period_ago(x, n)` (0 to 10,000; `first` and `latest` are `n = 0`) as first printed (0) or as revised (1). The main program reads an input through **`ev`**, no args, params `(input, kind, node, n, mode)`: kind 0 `held` (the value of event-program node `node` after the last visible event), 1 `age` (`end(t) - e` of the last one), 2 `count` (all visible events, `n` 0, or those with `e` in `(end(t) - n, end(t)]`), 3 `arrived`, 4 `new_count`, 5 `new_sum` (node `node` summed, with compensation, over the events this row took); `node` -1 and `n` 0 where unused; `mode` 0 for `end(t) >= e`, 1 for `at_open`'s `t >= e`. The fingerprint covers these lines.
- **Design 0040's operators** (IR 20): **`mod <x> <y>`**, Python's remainder (the divisor's sign; NaN for `y = 0` or an infinite `x`); **`floor <x>`** and **`ceil <x>`**; **`round <x>`**, param `decimals` from -15 to 15, numpy's `around` (half to even); **`cumprod <x>`**; **`rmom <x>`**, params `(n, kind)`, kind 0 skew (`n` at least 3), 1 excess kurtosis (`n` at least 4), NaN on a window of equal values; **`rargext <x>`**, params `(n, is_max)`, ticks since the window's maximum (1) or minimum (0), the most recent on a tie; **`valuewhen <cond> <x>`**, param `occurrence`, 0 to 65,535: `x` on the tick `cond` was true for that many times before the latest. Its ring of `occurrence + 1` values is reserved when the program loads (it fills on the condition's ticks, which may come at any time), so no tick allocates.
- **Design 0024's cross-sectional ops** (IR 32, in a panel program). Four take the args of every `cs_*` op, `x`, `by` and `among`: **`cs_quantile`**, params `(q, interp)` as `rord`'s; **`cs_std`**, param `ddof`, always 1; **`cs_winsorize`**, params `(lower, upper)`, each tail at least 0 and below 0.5; **`cs_bucket`**, param `k`, 2 to 1,000. **`cs_reg <y> <by> <among> <absorb> <x1> ... <xp>`** is one output of a regression across the lanes, params `(kind, i, p, min)`: `kind` 0 slope of exposure `i` (from 0), 1 intercept, 2 fitted, 3 residual, 4 r², 5 status (1 fitted, 0 collinear, NaN too few members); `p` from 1 to 16; `min` the least number of members, at least `p + 1`. An empty `by`, `among` or `absorb` is a constant NaN. A program that Python saved with `min_count=` or one of these ops has outputs named `_cs_check0`, `_cs_check1`, ... after its own: the group sizes and regressions' status a Python backtest reads for its warnings W0921 and W0922. Rust gives them like any other output (proposed wording).

Programs without a timeframe keep their version, text and fingerprint. The table is in the fingerprint like any other line, so a program saved with a revised calendar is a different program; the process-global table id Python uses at run time is never written.

### Versions

The engine reads IR 1 to 33 and refuses any other version with a message naming the range (`Program::reads_ir_version` says whether a version is read; `weir-run --version` names the range). `save()` writes IR 7, IR 8 for a panel strategy, IR 9 for a portfolio, IR 10 for a broker with two exit slots, IR 11 for a portfolio on a tick grid, IR 12 for a program with a higher timeframe (IR 11 plus `calendar` tables, `tf` and `on`, design 0018; a file older than IR 12 with them is refused, `Parse`), IR 13 for one that reads `fresh` (IR 12 plus `tf` kind 7, design 0018 phase 4; an IR 12 file with it is refused, `Parse`), IR 14 for one with a rolling operator of design 0019 (IR 13 plus `rord`, `trord`, `rco`, `trco`, `rmdev` and `rwsum`, whatever else the program has; an older file with one is refused, `Parse`), IR 15 for a strategy with `capacity=` (IR 14 plus capacity brokers, design 0021, whatever else the program has), IR 16 for a strategy with `margin=` or financing (IR 15 plus margin and financing brokers, design 0022, whatever else the program has), IR 17 for one with an event input (IR 16 plus `event`, `field` and `evprog` lines, `ev` and `evper`, design 0023, whatever else the program has; an older file with them is refused, `Parse`), IR 18 for one with adjusted prices (IR 17 plus the `adjust` op and the `actions` event input with `bar 0.0`, design 0020, whatever else the program has; an older file with them is refused, `Parse`), IR 19 for a strategy with stop entries, `expire=` or `cancel=` (IR 19 adds entry-orders brokers, design 0036, whatever else the program has; a file older than IR 19 with one is refused, `Parse`), IR 20 for one with an everyday operator of design 0040 (IR 19 plus `mod`, `floor`, `ceil`, `round`, `cumprod`, `rmom`, `rargext` and `valuewhen`, whatever else the program has; an older file with one is refused, `Parse`), IR 21 for a strategy with `slippage_pct=` or `half_spread_pct=` (IR 21 adds percent-costs brokers, design 0039, whatever else the program has; a file older than IR 21 with one is refused, `Parse`), IR 22 for a strategy with fill-bar brackets, a trailing stop or a breakeven that moves the stop (IR 22 adds trade-management brokers, design 0036 phase 2, whatever else the program has; a file older than IR 22 with one is refused, `Parse`), IR 23 for a strategy with a cost given as a series or a timetable (IR 23 adds cost-series brokers and `timetable` sections, design 0039 phase 2, whatever else the program has; a file older than IR 23 with either is refused, `Parse`), IR 24 for one with calendar fields (IR 24 adds the `label`, `zone`, `sessions` and `derived` declaration lines, LUC-119, whatever else the program has; only `save()` writes it, `signal.ir.to_text()` is unchanged), IR 25 for a strategy with account rules (IR 25 adds brokers with account rules and `flatby` sections, design 0037 phase 2, whatever else the program has; a file older than IR 25 with either is refused, `Parse`), IR 26 for a program that trades a futures chain (IR 26 adds the `chain` section and brokers with the roll block, design 0038 phase 3, whatever else the program has; a file older than IR 26 with either is refused, `Parse`), IR 27 for a portfolio with `absent="hold"` and a strategy with capacity, funding and a stop, target or breakeven (IR 27 marks two corrections, so that a file saved before keeps its results: absent rule 2 on the `portfolio` line, LUC-176, and bit 13 of the broker's flag word, LUC-178, whatever else the program has; a file older than IR 27 with either is refused, `Parse`), IR 28 for a strategy or portfolio with `dividends="cash"` or a program with back-adjusted prices (IR 28 adds bit 4 of the flag word, design 0020 phase 4, and the `actions` input's fifth field `gap` with the `adjust` channel 4 that sums it, its phase 5, whatever else the program has; a file older than IR 28 with either is refused, `Parse`), IR 29 for a strategy with a size series, `size_at="decision"` or `lot=` (IR 29 adds sizing brokers, design 0036 phase 3, whatever else the program has; an older file with one is refused, `Parse`), IR 30 for a strategy whose rules read their `Trade` (IR 30 adds the `trade` op and brokers with trade state, design 0036 phase 4, whatever else the program has; an older file with either is refused, `Parse`), or IR 31 for one with `pyramiding=`, `part()` or several targets (IR 31 adds scaling brokers, design 0036 phase 5, whatever else the program has; an older file with one is refused, `Parse`), IR 32 for a program with a cross-sectional operator of design 0024 (IR 27 plus `cs_quantile`, `cs_std`, `cs_winsorize`, `cs_bucket` and `cs_reg`, whatever else it has; an older file with one is refused, `Parse`), or IR 33 for a strategy whose orders are delayed (IR 33 adds bits 5 and 6 of the broker's flag word, the stresses of design 0026, whatever else the program has; a file older than IR 33 with either is refused, `Parse`): IR 8 is IR 7 plus the `cs_account` op (the account total of a strategy with sleeves, design 0004 phase 5), IR 9 is IR 8 plus the `portfolio` op (design 0015), and IR 10 is IR 9 plus brokers with two exit slots, 18 outputs (the "reverse" policy with a market-on-close argument, design 0016), and IR 11 is IR 10 plus portfolios on a tick grid, whose `portfolio` line has 15 params, the last two the tick's numerator and denominator (design 0015, phase 3; lots and a minimum notional are values IR 9 already carries). A file older than IR 10 with such a broker, or older than IR 11 with such a portfolio, is refused (`Parse`). Every program's fingerprint is unchanged: it covers the node lines, and only a ticked portfolio, which no earlier version could write, has the new line. A program with `cs_account` is always written with IR 8's declaration lines, one with `portfolio` with IR 9's, one with a two-exit broker with IR 10's, one with a ticked portfolio with IR 11's, and one with a timeframe with IR 12's, even as `signal.ir.to_text()`. Files of IR 1 to 6 (the text Python's ctypes binding sends the engine) still load, but they carry no names, units or timestamp declarations: their inputs are called `x0`, `x1`, ..., their outputs `y0`, `y1`, ..., and timestamps are only checked if you mark them with `Program::with_time_inputs`. Prefer IR 7 files.

Any change to the bits an existing op produces gets a new op name, so an old file keeps its results. The few exceptions, and what is promised from 1.0, are in [Upgrading Weir](explanation/compatibility.md). The golden files in [`tests/golden/`](../tests/golden/), saved programs of every version with their expected output bits, are written once and never regenerated; `cargo test` checks them, so a silent change fails CI. The exceptions made before 1.0, with the owner's approval, and the golden files they changed are listed in [design 0042](design/0042-stability.md), after D9.
