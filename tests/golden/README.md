# Golden files

Saved Weir programs of every IR version the Rust engine reads, with the output
bits they must produce (design 0006, §5.2). `cargo test` checks them
(`engine/tests/golden.rs`), and `engine/tests/robustness.rs` corrupts and
truncates them to check loading never panics.

- `NAME.weir-ir` with `NAME.golden`: the program must load, and both the
  backtest and the tick-by-tick schedule must reproduce every row of
  `NAME.golden`. A row is each input's `f64` bits, `->`, each output's `f64`
  bits (16 hex digits). Outputs match bit for bit, NaNs included: every
  output NaN is `7ff8000000000000` (LUC-137). The expected bits were
  written by Weir's Python reference engine, and the Rust engine agreed.
- `NAME.weir-ir` with `NAME.panel-golden`: a panel program (design 0004)
  and a panel of data, `lanes N rows T` and then one line per present cell,
  by row then lane: `row lane: input bits -> output bits`. Both panel
  schedules (`Program::backtest_panel`, and `PanelStream::update` adding each
  lane at its first row) must reproduce every cell. The unit tests in
  `engine/src/panel_tests.rs` also plant bugs in the panel kernels and
  require these files to catch them.
- `NAME.weir-ir` with `NAME.error`: the program must be refused with that
  error (`Unsupported <op>`, `NeedsPython <field>`, `UnsupportedVersion <n>`
  or `Parse`).

`v6_panel` was refused (`Unsupported cs_rank`) until design 0004's phase 3;
since then it runs, so its `.error` file became a `.golden` file written by
the Python engine (the program file is unchanged but for a comment).

`v8_panel_strategy` is a panel strategy (design 0004, phase 5): IR 8, whose
`cs_account` op sums the sleeves into the account. It has a `.panel-golden`
(five instruments that list, delist with a position open and miss bars) and a
`.golden` (the same program on one instrument, a lane of one). `v8_future`
became `v9_future` when IR 8 was added, as `v6_panel` did before it: it pins
the refusal of a version this engine does not read yet.

`v9_portfolio` is a portfolio (design 0015, phase 2): IR 9, whose `portfolio`
op trades target weights from one shared cash account. It has a
`.panel-golden` (six instruments that list, delist with positions open, miss
a rebalance and a fill, a NaN open, cash shortfalls, weights scaled and
clipped, borrow) and a `.golden` (the same program on one instrument, a lane
of one, delisting on its last bar). `v9_future` became `v10_future` when IR 9
was added.

`v10_reverse_on_close` and `v10_panel_reverse` are brokers with two exit
slots (design 0016, phase 2): IR 10, whose stop-and-reverse brokers with a
market-on-close argument have 18 outputs, a bar's second exit in outputs 15
to 17. `v10_reverse_on_close` is one instrument on a quarter-tick grid, sized
by notional: reversals at the open closed again at the close, a NaN bar with a
reversal pending, and a reversal whose close overflows 2^53 ticks (its entry
is dropped and the market-on-close fills slot 1). `v10_panel_reverse` is a
`.panel-golden`: four instruments sized by a percentage of equity, a late
listing, gaps (one with a reversal pending across it) and reversals due on two
delisting bars, each closed again at that bar's close. The planted bugs in
`engine/src/broker.rs` must be caught by these files. `v10_future` became
`v11_future` when IR 10 was added.

`v9_portfolio_lots` and `v11_portfolio_ticks` are portfolios with lots and a
minimum notional (design 0015, phase 3), each a `.panel-golden` (six
instruments, three listing late, two delisting with positions open, gaps, a
NaN open, a lot that gets finer)
and a `.golden` (lane 0 alone, delisting on its last bar).
`v9_portfolio_lots` is IR 9 (lots and `min_notional` are values IR 9 already
carries): a long/short book with per-instrument lots of 0.01 to 5, NaN and
zero lots on some rows (fractional units), a minimum of 250, weights scaled to
`max_gross` and borrow. `v11_portfolio_ticks` is IR 11, whose `portfolio`
line has the tick's numerator and denominator: a cash account with no buffer
on a 0.01 grid, one tick of slippage and a commission per order, a minimum of
300, six cash shortfalls whose scaled buys are rounded to lots, one of them
dropped below the minimum, and lots that round targets to zero. The planted
bugs "lots rounded to the nearest" and "a scaled buy not checked against the
minimum again" (`engine/src/portfolio.rs`) must be caught by them.
`v11_future` became `v12_future` when IR 11 was added.

`v12_utc`, `v12_dst`, `v12_xnys`, `v12_cmes` and `v12_xhkg` are higher
timeframes (design 0018, phase 3): IR 12, whose `calendar` tables (each
calendar over its stated range, compressed into runs of evenly spaced
buckets), `tf` nodes and `on` gates are new. `v12_utc` is `"24/7"` UTC
(`fmod` buckets, no table): days, weeks and 4-hour buckets of hourly bars
from a Monday 13:00 (a partial first day), with gaps, a day with no rows, a
missing 23:00 bar, an all-NaN day, a ticked price, every accessor completed
and `so_far`, and gated stateful ops (`rolling_mean`, `lag`, `ema`,
`rolling_std`, a `scan`, a time window, `cumsum`) on the daily clock.
`v12_dst` is local days and 4-hour buckets in New York across both DST
changes of 2024; `v12_xnys` NYSE sessions, hours and weeks around
Thanksgiving and the 13:00 half day, with pre-market and after-hours rows;
`v12_cmes` CME sessions across a weekend (Monday's session opens on Sunday at
17:00 Chicago time), the daily 16:00-17:00 break and Chicago's DST change;
`v12_xhkg` Hong Kong sessions with their lunch breaks. Their calendars are
stated for 2024 and 2025. The planted bugs of `engine/src/tf_tests.rs` (a
cursor that doesn't get past a gap, a gate stepping on false, a run decoded
one period late, `so_far` reset on the wrong row) must be caught by them.
Their panel golden came with `fresh`, in phase 4 (`v13_timeframes`, below).
`v12_future` became `v13_future` when IR 12 was added.

`v13_timeframes` is `fresh` on a panel (design 0018, phase 4): IR 13, whose
`tf` kind 7 IR 12 reserved and refused. Its `.panel-golden` has five
instruments on 30-minute bars from 25 November to 3 December 2024, with UTC
days and New York sessions (Thanksgiving a holiday, the next day a 13:00 half
day): lanes listing mid-day and mid-session, a lane missing a day's and a
session's closing row (closed on its next row by the gap rule), a lane with
no row on a whole day (stale until the next day completes) and NaN values;
momentum is ranked `among=day.fresh` and without it. Its `.golden` is lane 0
alone. Program and data are `tests/fresh_golden_program.py`, which
`tests/test_timeframes_panels.py` checks still describes these files. The
planted bugs of phase 4 in `engine/src/tf_tests.rs` (`fresh` from another
lane's rows, true only on the lane that had the closing row, not restored
from a snapshot, held for one bucket length) must be caught by it.
`v13_future` became `v14_future` when IR 13 was added.

`v14_rolling` is design 0019's rolling operators (phase 2): IR 14, whose
`rord`, `trord`, `rco`, `trco`, `rmdev` and `rwsum` ops are new. One program
(`tests/rolling_golden_program.py`, which `tests/test_rolling_stats.py` checks
still describes these files) with every order statistic (a median of an odd
and an even window, each interpolation, each rank method), covariance,
correlation and every regression output with and without `x=`, the mean
deviation and weighted sums, on count and time windows, three of them on a
one-minute timeframe (`on=`), and a cross-sectional rank of each lane's
correlation. Its `.golden` is 400 rows of ties, -0.0 and +0.0, NaN in one
input or both, infinities, a window constant by sliding, exactly linear pairs
and prices near 1e6 moving by 1e-3; its `.panel-golden` three such lanes, one
listing late. The planted bugs of `engine/src/rolling_tests.rs` must be caught
by them. `v14_future` became `v15_future` when IR 14 was added.

`v15_capacity` and `v15_capacity_panel` are design 0021's capacity broker
(phase 2): IR 15, whose `broker` line carries design 0022's flag word with bit
0 set, three more args and params, and 22 outputs. One program and data
(`tests/capacity_golden_program.py`, which `tests/test_capacity_rust.py`
checks still describes these files and holds what design 0021 §6 asks of
them). `v15_capacity` is one instrument on a cent grid: a stop-and-reverse
strategy with a market-on-close argument, a 10% cap and `k = 0.02`, with
capped entries, rests over three bars and more, partial reversals (the new
entry cancelled), a rest finished by a market-on-close, bars with volume 0,
NaN, negative and `+inf`, and bars without prices. `v15_capacity_panel` is a
`.panel-golden` of the same rules with sleeves on five instruments, the open
reference a rolling mean of the volume: two lanes listing late, three
delisting with positions open (forced closes over the cap, one on a bar with
volume 0), rests across gaps in a lane's rows. The planted bugs of design
0021 in `engine/src/broker.rs` must be caught by them or by that file's hand
cases. `v15_future` became `v16_future` when IR 15 was added.

`v16_margin` and `v16_margin_panel` are design 0022's margin and financing
broker (phase 2): IR 16, whose `broker` line carries the flag word with bits
2 (margin: six params and two args) and 3 (financing: five params and three
args) set, with their outputs after the broker's others. One program and data
(`tests/margin_golden_program.py`, which `tests/test_margin_rust.py` checks
still describes these files and holds design 0022 §8.1's cases).
`v16_margin` is one instrument on a quarter grid: stop-and-reverse at 300% of
equity with a market-on-close argument and a stop, `Margin(0.25, 0.15, 1%)`
with its own short rates, initial and maintenance series (NaN and
out-of-range values among them), a borrow series with NaN (refused shorts),
a funding series and constant funding every 8 hours, carry, and spiky bars:
liquidations intrabar, on a fill bar and at a gapped open past the bankruptcy
price (owed), entries cut by initial margin, bars without prices.
`v16_margin_panel` is a `.panel-golden` of the same rules with sleeves on
five instruments, a fixed notional per entry, capacity (a 20% cap and
impact) and `deficit="forgive"`: liquidations after reversals (two exits) and
forced over the cap, a deficit forgiven, a lane listing late, lanes delisting,
gaps in each lane's rows. The planted bugs of design 0022 in
`engine/src/broker.rs` must be caught by them (`v16_margin` is also split by
snapshots every seven rows) or by that file's hand cases. `v16_future` became
`v17_future` when IR 16 was added.

`v19_entry_orders` and `v19_entry_orders_panel` are design 0036's entry
orders (phase 1): IR 19, whose `broker` line carries the flag word with bit 7
set (two params, the stop type and `expire`, and two args, the stop level and
`cancel`), with its three outputs (`entry_stop`, `entry_bars_left`,
`stop_limit_refused`) after the broker's others. One program and data each
(`tests/entry_orders_golden_program.py`, which `tests/test_entry_orders.py`
checks still describes these files and holds the cases below).
`v19_entry_orders` is one instrument on a quarter grid: a stop-limit entry of
either side with off-grid levels, limits on the wrong side of their stop
(W0955) and limits that cross their stop only by rounding, caps far away (a
plain stop's fills), `expire=3`, a `cancel` series, brackets from the fill,
persistent gaps through both levels (stop-limits triggered past their cap,
resting as limits and filled bars later), and bars without prices while an
entry rests. `v19_entry_orders_panel` is a `.panel-golden`: a buy stop good
for the next bar (`expire=1`) on five instruments, sized by risk, with a
lane listing late, lanes delisting and gaps. The planted bugs of design 0036
in `engine/src/broker.rs` must be caught by them (`v19_entry_orders` is also
split by snapshots every seven rows). IR 17 and 18 were reserved for other
designs: `v17_reserved` pinned their refusal, and `v17_future` became
`v20_future`. Since design 0023's phase 3 reads IR 17, IR 18 alone was
reserved, and `v18_reserved` pinned its refusal until design 0020's phase 2
took IR 18 (`v18_adjusted` below); no version in the range is reserved now.

`v18_adjusted` and `v18_adjusted_panel` are design 0020's adjusted prices
(phase 2): IR 18, whose `adjust` op reads a channel of the adjust kernel of
the `actions` event input (`bar 0.0`; fields `effective`, `split`, `cash`,
`roll`). One program and data (`tests/adjusted_golden_program.py`, which
`tests/test_adjusted_rust.py` checks still describes these files). The
actions are in `v18_adjusted.events` and `v18_adjusted_panel.events`, in the
event form, one line per action in the order of `known_at`: `0 lane:` (`-`
for none), then `known_at`, `effective`, `split`, `cash` and `roll`, as f64
bits. `v18_adjusted` is one instrument (`.golden`): returns of adjusted
closes, an adjusted volume ratio and range, and levels put back in traded
prices with `as_traded` (a rolling low, a rolling high, a variance), over
splits from 1-for-200 to 10-for-1, rolls and dividends, two actions on one
row, a split and a dividend on one row, actions effective on a row's start,
between rows and in a gap, one effective before the first row and announced
after it (absorbed), one after the last row, and announcements before, at
and after the effective time. `v18_adjusted_panel` is a `.panel-golden`: the
same program on four instruments, one listing late with two actions
announced before its first row (pushed to a listing until its lane appears),
one delisting early, and each instrument's own actions, some due on rows
where it is absent. `engine/src/adjust_tests.rs` plants design 0020's Rust
bugs (the pending actions left out of a snapshot, an action applied when it
becomes visible) and requires them to catch them. `v17_adjust_too_early` is
the same program as IR 17, refused (`Parse`).

`v18_splits`, `v18_splits_panel` and `v18_portfolio_splits` are design
0020's broker and portfolio across splits (phase 3): IR 18, whose `broker`
and `portfolio` lines set bit 1 of design 0022's flag word (one more arg per
lane, the bar's `_split`: q new shares per old, 1 elsewhere; a `portfolio`
line with a flag word writes the tick pair, `0 0` off a grid, before it).
Programs and data in `tests/splits_golden_program.py`, which
`tests/test_broker_splits.py` checks still describes these files; the data
are integer draws. `v18_splits` (`.golden`) is one instrument on a cent grid,
with capacity: frozen stops from the data, targets `from_entry`, resting
limits and market-on-close exits across splits of 2-for-1, 1-for-4, 3-for-1,
1-for-20, 10-for-1 and 1-for-3 (levels re-rounded by direction, averages a
fraction of a cent, one split on a bar without prices). `v18_splits_panel`
(`.panel-golden`) is the same rules with sleeves on four instruments, one
listing late and one delisting. `v18_portfolio_splits` (`.golden`, lane `P0`
alone, and `.panel-golden`, five instruments) is a long/short portfolio on a
cent grid with lots of 1, 5 and 0.5 and fractional units, a minimum notional,
and splits on held lanes and on lanes with an order waiting (rounded toward
zero to lots, the remainder paid in cash at the open). The C smoke test streams
`v18_splits` through a snapshot, and `engine/src/split_tests.rs` plants the
broker's split bugs and requires `v18_splits` to catch them.

`v20_operators` is design 0040's everyday operators: IR 20, with every op
that has a kernel of its own (`mod`, `floor`, `ceil`, `round`, `cumprod`,
`rmom`, `rargext`, `valuewhen`), the sugar that builds older ops
(`crossover`, `crossunder`, `either`, `both`, `highest`), skew, `valuewhen`
and bars since the high on a one-minute timeframe, and a cross-sectional rank,
so it runs on one instrument (`.golden`, 400 rows) and on three lanes
(`.panel-golden`, the third listing late). One program and data
(`tests/operators_golden_program.py`, which `tests/test_operators.py` checks
still describes these files). `v20_future` became `v21_future`.

`v17_events` and `v17_events_panel` are design 0023's event inputs (phase
3): IR 17, whose `event`, `field` and `evprog` lines declare each event input
and its event program, read through `ev` (and `evper` for the per-period
accessors). Their tables are in `v17_events.events` and
`v17_events_panel.events`: one line per event in its table's order, `input
lane:` (`-` for none), then `known_at`, each field, and the period and
revision when declared, as f64 bits (a ticked field in whole ticks).
`v17_events` is one instrument (`.golden`): a point-in-time table with
periods, revisions and a 5-minute delay, read through every accessor (a held
field, `lag` and `rolling_mean` on the event clock, a `scan`, `ffill`, `age`,
both counts, `arrived`, `new_count`, `new_sum`, `known_at`, `period`,
`first`, `latest`, `period_ago` both ways, `at_open`), and a funding table
with a mark on a quarter tick; ties, events on bar ends and starts, a burst
in one bar, events before the first row and after the last, NaN fields, and
a revision of the previous quarter after the next one is out.
`v17_events_panel` is a `.panel-golden`: a per-instrument input and a global
one on four instruments, one listing late with four past reports (pushed to a
listing until its lane appears), one delisting early, gaps, and a
cross-sectional rank among the instruments with recent reports. One program
file and data (`tests/events_golden_program.py`, which
`tests/test_events_rust.py` checks still describes these files). Both
backtests (`Program::backtest_events`, `Program::backtest_panel_long_events`)
and both streams (every event pushed before the first row) must reproduce
them; `engine/src/events_tests.rs` plants design 0023's Rust bugs (a global
input stepped once per lane, the queue left out of a snapshot) and requires
them to catch them.

`v21_percent_costs` and `v21_percent_costs_panel` are design 0039's percent
costs (phase 1): IR 21, whose `broker` line carries the flag word with bit 8
set (four params: the slippage and half-spread fractions, then the off-grid
constant slippage and half spread a tick grid rounds with them; no arg), with
one output per slot (`entry_adverse`, `exit_adverse`, `exit2_adverse` with two
exit slots, and with capacity `entry_impact`, `exit_impact`, `exit2_impact`)
after the broker's others. One program and data each
(`tests/percent_costs_golden_program.py`, which `tests/test_percent_costs.py`
checks still describes these files and holds the cases below).
`v21_percent_costs` is one instrument on a quarter grid: stop-and-reverse with
a market-on-close argument (all three adverse columns), percent slippage and
half spread on top of a whole tick of slippage and an off-grid half spread,
capacity with impact (which joins the one round-up per fill), brackets from
the fill, gaps through them and bars without prices.
`v21_percent_costs_panel` is a `.panel-golden`: sleeves on five instruments
off a grid, a resting limit entry, slippage plus a percent, and margin with
liquidations (a percent of the liquidation level), with a lane listing late,
lanes delisting and gaps. The planted bugs of design 0039 in
`engine/src/broker.rs` must be caught by them (`v21_percent_costs` is also
split by snapshots every seven rows) or by that file's hand cases.
`v21_future` became `v22_future`.

`v22_trade_management` and `v22_trade_management_panel` are design 0036's
trade management (phase 2): IR 22, whose `broker` line carries the flag word
with bit 9 set (five params: fill-bar brackets, the trail flag, the
activation level's mode, breakeven-moves-the-stop, the offset's mode; two
args, the activation level and the offset), with two outputs (`best_price`,
`stop_floor`) after the broker's others. One program and data each
(`tests/trade_management_golden_program.py`, which
`tests/test_trade_management.py` checks still describes these files).
`v22_trade_management` is one instrument on a quarter grid: stop-limits good
for two bars (some gapped past their cap and filled later as limits), fill-bar
brackets (stops filled after an intrabar fill, and stops already passed at the
fill), a stop and a target re-read at each close, a breakeven that moves the
stop with an offset, and bars without prices. `v22_trade_management_panel` is
a `.panel-golden`: sleeves on five instruments off a grid, stop-and-reverse
with fill-bar brackets (two exit slots), a trailing stop re-read at each close
with an activation level, margin with liquidations on fill bars, a lane
listing late, lanes delisting and gaps. The planted bugs of design 0036's
phase 2 in `engine/src/broker.rs` must be caught by them
(`v22_trade_management` is also split by snapshots every seven rows) and by
that file's hand cases. `v22_future` became `v23_future`.

`v23_cost_series` and `v23_cost_series_panel` are design 0039's cost series
(phase 2, IR 23): bit 10 of the broker
flag word set (ten params: the scale, `max_age`, and each of slippage, half
spread and their percents' kind and timetable; one arg per series field, then
`t` with a timetable), with the per-slot adverse columns, the value each field
gives the bar's fills and three counts as outputs, and each series field's
latch in snapshots. A timetable is a `timetable` section after the calendar
tables: its values, the zone's UTC offset changes over its range, and its
windows as parts of a local week. One program and data each
(`tests/cost_series_golden_program.py`, which `tests/test_cost_series.py`
checks still describes these files and holds the cases below).
`v23_cost_series` is one instrument on a quarter grid, 15-minute bars across
New York's spring DST change: stop-and-reverse with a market-on-close argument,
capacity with impact, a New York timetable on slippage whose windows end inside
a bar (with `bar=`, a market-on-close reads the bar's end), a ticked half-spread
series with invalid runs, a percent series with `max_age=3`, and bars without
prices. `v23_cost_series_panel` is a `.panel-golden`: sleeves on four
instruments off a grid, a slippage series per instrument with a warm-up, a
London timetable crossing midnight on weekdays on the half-spread percent, a
resting limit entry and margin with liquidations; it isn't run on the random
panels the other panel goldens are, whose rows fall outside its calendar's
2000-2040. The planted bugs of design 0039's phase 2 in `engine/src/broker.rs`
must be caught by them (`v23_cost_series` is also split by snapshots every
seven rows) or by that file's hand cases. `v23_future` became `v24_future`.

`v24_calendar_fields` and `v24_calendar_fields_panel` are programs with
calendar fields (LUC-119, design 0003 §8): IR 24, whose files carry each time
zone's UTC offsets over 1970-2099 and each session calendar's table, from
which the engine computes the fields. The Python engine wrote their bits with
the fields computed by `clock.calendar_field` and fed in as columns; the rows
hold only the user's inputs. `v24_calendar_fields` is one instrument on hourly
New York bars, 07:00 to 20:00 on weekdays, across both of 2024's DST changes
and two half days, whose rules read every field in New York, `session_open`
and both forms of `session_close`, early closes included (one zone, so the
robustness tests' byte-by-byte corruption stays quick; the panel file has
two). `v24_calendar_fields_panel` is a `.panel-golden`: sleeves on three
instruments around the clock across Sydney's and Lord Howe's April and
October 2024 changes, with a late listing, a delisting and gaps.
`v24_future` became `v25_future`.

`v25_account_rules`, `v25_account_eod`, `v25_account_worst` and
`v25_account_cases` are design 0037's account rules (phase 2): IR 25, bit 11
of the broker flag word, the rules' calendar table in a `calendar` section and,
for `flat_by="HH:MM"`, its `flatby` table. `tests/account_rules_golden_program.py`
holds their programs and data and wrote them once with the Python engine (the
Rust engine agreed); `tests/test_account_rules_rust.py` checks that the files
still describe them and that every rule fires in them. `v25_account_rules` is
stop-and-reverse on a quarter grid on a CME-like calendar (a holiday, an early
close at 12:15, days whose last row is missing), a daily loss, an intraday
trailing drawdown locked at the start, `flat_by="14:45"`, the trade and
contract limits before margin, borrow and a target that continues.
`v25_account_eod` is resting limit entries on New York's 24/7 days across the
spring DST change, a realized daily loss, an end-of-day trail, `before_close`,
`start=` and a target that stops (its 31 outputs fit the C smoke test).
`v25_account_worst` is stop entries with fill-bar brackets on wide bars under
`path="worst"`, a tight daily loss and an intraday trail (ambiguous bars of
both kinds). `v25_account_cases` stages, on UTC days, an intraday peak past the
lock, a target met with a position open, a reversal's closing leg breaching
at a gap, and a borrow breach at a day's last close flattened after the roll.
Every planted bug of `engine/src/broker/account.rs` (§8.3) must be caught by
them; each is also split by snapshots every seven rows. Their calendars cover
2024 and 2025, where the robustness tests' rows run. `v25_future` became
`v26_future`.

`v26_futures_legs` and `v26_futures_spread` are futures programs (design
0038, phase 3): IR 26, with a `chain` section (NQZ26 and NQH27 on a CME-like
session calendar, Z26's default roll, its fill carried a bar) and the
broker's roll block (flag bit 12), written by `tests/futures_golden_program.py`.
Each has a `.golden` (the program's inputs, the chain stage's outputs, with
the rolls in `.events`) and a `.chain-golden`: the contract bars (`bar t
contract open high low close volume`), then each row that reaches the program
(`row`, the stage's 13 columns `->` the outputs). `Program::run_chain`,
`Program::backtest_chain` and `Stream::update_chain` (restored from a
snapshot every seventh row) must reproduce every bit from the bars alone.
`v26_futures_calendar` is one more, with calendar fields that the engine
computes, so its `.golden` holds the other inputs alone.
`v26_future` became `v27_future`.

`v27_portfolio_missing` and `v27_rest_funding` hold IR 27's two corrections
(LUC-176, LUC-178), written by `tests/corrections_golden_program.py`. The first
is a long/short portfolio of six instruments with a fifth of their rows
missing, so that rebalances often find a held instrument without a row
(`.panel-golden`), and the same program on one instrument (`.golden`). The
second is a strategy with capacity and a funding series whose stops and targets
gap at the open on thin bars, so that a part of the position stays and pays.
The portfolio and capacity files of earlier versions keep the results they had.
`v27_future` became `v28_future`.

`v28_dividends`, `v28_dividends_panel` and `v28_portfolio_dividends` are
design 0020's cash dividends (phase 4): IR 28, whose `broker` and `portfolio`
lines set bit 4 of design 0022's flag word beside bit 1 (one more arg per lane
after the split's, the bar's `_cash`: the dividend per share on its ex-date's
bar, 0 elsewhere). Programs and data in `tests/dividends_golden_program.py`:
the rules and bars of the `v18_splits` files with dividends on a quarter of the
bars, on splits' bars and on bars without prices. `v28_dividends` (`.golden`)
adds margin and financing to the capacity broker; `v28_dividends_panel`
(`.panel-golden`) has sleeves; `v28_portfolio_dividends` (`.golden` and
`.panel-golden`) is the long/short portfolio with lots.
`engine/src/dividend_tests.rs` plants the broker's dividend bugs and requires
`v28_dividends` to catch them. `v28_future` became `v29_future`.

`v28_back_adjusted` (`.golden`) and `v28_back_adjusted_panel`
(`.panel-golden`) are design 0020's back-adjusted futures prices (phase 5):
IR 28, whose `actions` input has a fifth field, `gap` (a roll's new price
minus the old one), and whose `adjust` op reads channel 4, the sum of the
gaps. Program and data in `tests/back_adjusted_golden_program.py`; their
`.events` lines have five fields after `known_at`.

`v29_sizing` and `v29_sizing_panel` hold design 0036's sizing (phase 3): IR 29,
bit 14 of the flag word, two params, two args and four outputs. Both
goldens were written once by the Python engine from
`tests/sizing_golden_program.py`, and `tests/test_sizing.py` checks that the
programs and data still describe them. `v29_sizing` is buy and sell stops good
for three bars on a quarter grid, sized by `risk()` of a series at the
decision, in lots of 5: sizes that round to 0, that are NaN, 0, negative or
infinite, and buys that cost more than the cash. `v29_sizing_panel` is sleeves
on five instruments, stop-and-reverse sized by a percent of equity series at
the decision, a lot per instrument from an input (one has none), and margin
cutting some at the fill.
Before their release, `v29_sizing_panel`'s outputs were written again: an entry
that margin cuts is whole lots now (design 0036, §18).

`v30_trade_state` and `v30_trade_state_panel` hold design 0036's trade state
(phase 4): IR 30, the `trade` op and bit 15 of the flag word. Both were written
once by the Python engine from `tests/trade_state_golden_program.py`, and
`tests/test_trade_state.py` checks that the programs and data still describe
them. `v30_trade_state` is buy and sell stops with brackets on the fill bar on
a quarter grid, whose exit, stop and size read the trade through a rolling
mean, a lag and a scan, with bars without prices and splits inside trades.
`v30_trade_state_panel` is sleeves on five instruments, stop-and-reverse
entries whose exits read R and the bars in the trade, with margin.

`v31_scaling` and `v31_scaling_panel` hold design 0036's scaling (phase 5): IR
31, bit 16 of the flag word. Both were written once by the Python engine from
`tests/scaling_golden_program.py`, and `tests/test_scaling.py` checks that the
programs and data still describe them. `v31_scaling` is up to four stop entries
a position on a quarter grid with three target legs, parts closed when the
trade fades, lots of 5 and account rules on the bar's worst path, with bars
without prices and splits inside trades. `v31_scaling_panel` is sleeves on five
instruments, stop-and-reverse entries that add once, with two legs and percent
costs. `v32_future` is the version past the newest.

Before their release, five values of `v31_scaling.golden` changed when main was
merged: `rule_level` on a trading day's last bar, with a position held, is now
the next day's (design 0042, "the account stop after a day's last bar").

`v32_panel_cs_research` holds every op of IR 32 (design 0024): `cs_quantile`,
`cs_std`, `cs_winsorize`, `cs_bucket` and `cs_reg`, on twelve instruments that
list, delist and miss bars, written by `tests/cs_research_golden_program.py`
(`.panel-golden`), and on the first of them alone (`.golden`). Its last outputs, `_cs_check0` and so on, are the group sizes
and the regressions' status that a Python backtest reads for W0921 and W0922.
Every planted bug of `engine/src/cs_tests.rs` must be caught by it or by a hand
case there. `v32_future` became `v33_future`.

`v33_delay`, `v33_delay_panel` and `v33_worst_fill` are design 0026's stresses
of the broker (phase 2): IR 33, bits 6 (the delay) and 5 (the worst fill) of
the flag word. `tests/stressed_golden_program.py` holds their programs and data
and wrote them once with the Python engine (the Rust engine agreed);
`tests/test_stressed_broker.py` checks that the files still describe them.
`v33_delay` has every order three bars late: stop-limit entries that expire or
are cancelled, a trail with an activation level, a breakeven that moves the
stop, brackets on the entry's bar, and orders waiting across six splits.
`v33_delay_panel` is stop-and-reverse with sleeves, two bars late, one
instrument delisting. `v33_worst_fill` has stop entries, brackets on the
entry's bar and rests carried by capacity; `save()` refuses such a program, so
its file was written without it. `v33_future` became `v34_future`.

`snapshots/rolling_phase1.weir-state` was written by the Python engine of
design 0019's phase 1 (main before LUC-103, when only Python ran these ops)
after 230 rows of `v14_rolling`'s data; `rolling_phase1.ticks` holds the rows
after it with the outputs phase 1 gave. Both engines must restore it and
continue with those bits (design 0019, §11 amendment 3).

`snapshots/capacity_phase1.weir-state` was written the same way by the Python
engine of design 0021's phase 1 (main before LUC-108, when only Python ran
capacity programs): `capacity_golden_program.strategy()` after 230 bars of its
`frame()` (the data of `v15_capacity`), with rests pending in its history;
`capacity_phase1.bars` holds each later bar's outputs as phase 1 gave them.
Both engines must restore it and continue with those bits (design 0021, §12).

`snapshots/margin_phase1.weir-state` was written the same way by the Python
engine of design 0022's phase 1 (main before LUC-110, when only Python ran
margin and financing programs): `margin_golden_program.strategy()` after 230
bars of its `frame()` (the data of `v16_margin`), with liquidations and
financing in its history; `margin_phase1.bars` holds each later bar's outputs as phase 1 gave
them. Both engines must restore it and continue with those bits (design 0022,
§13).

`ta/` freezes the definitions of `weir.ta` (design 0019, D10): for each function
and convention, `NAME.CONVENTION.weir-ir` (the saved program at canonical
arguments, without its `writer` line) and `NAME.CONVENTION.golden` (digests of
its outputs on `tests/fixtures/ta/series.csv`, with and without missing bars).
`tests/ta_golden_programs.py` holds the programs and writes missing files only;
`tests/test_ta.py` checks them on both engines. `ta/signatures.golden` freezes every
function's signature and default arguments, and each program also calls its function
with its required arguments only. The Rust golden tests don't read this directory.
A definition found wrong is never regenerated: the corrected one gets a new
convention name and files of its own, and W0920 warns on the old one.

That full freeze starts with the first release that ships `weir.ta`. Until then the
goldens pin the definitions on main, so any change to one is deliberate and
reviewed, and a definition may still be corrected by re-pinning its goldens, with
the owner's approval (design 0019, §12). After that release, only a diff in a
`.weir-ir` file alone, with every output digest unchanged (a change in how the
compiler lowers or numbers nodes), may be re-pinned with the owner's approval. A
changed output never may.

**One exception, on 25 December 2026,** allowed by the owner for this case alone; the
rule stands for everything else. The two output digests of
`stoch_kd.tradingview.golden` changed. In each series, 8 of the 2,400 values moved by
one unit in the last digit, to the exact value correctly rounded. Five are averages of
equal values, which are now that value (design 0019, §13); the other three are %D,
averaging a %K that moved. The definition and its program (`.weir-ir`) are as they were.

`v1_` to `v6_` files are the node format of IR 1 to 6 (what
`signal.ir.to_text()` writes, with the header set to the version); `v7_`,
`v8_`, `v9_`, `v10_`, `v11_`, `v12_`, `v13_`, `v14_` and `v15_` files were written by `signal.save()` (after a
comment line).

**Never regenerate these files.** They pin what existing programs compute: if
a change makes one fail, the change alters the output of a saved program,
which needs a new op name or a higher minimum IR version instead (0006, D2).
Add new files for new ops or versions.

`snapshots/` pins the snapshot format (design 0006, D7) across languages:
`golden_state.weir-ir` (saved by `signal.save()`), `golden_state.ticks` (its
input and output bits, tick by tick, with a `snapshot` line where the snapshot
was taken) and `golden_state.weir-state`, the snapshot Python's reference
engine wrote there (the Rust engine wrote the same bytes). The Rust test
`a_snapshot_written_by_python_restores_and_continues` (`engine/tests/snapshot.rs`)
and `tests/test_snapshots.py` restore it and require the recorded bits after
it, and that the same ticks still give the same bytes.
