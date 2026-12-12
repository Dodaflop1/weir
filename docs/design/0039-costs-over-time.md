# Design: costs that change over time — slippage and spreads as series, percent slippage, stop and limit fills (LUC-117)

Status: **Proposed** (LUC-117, 12 December 2026), for the owner's review. Docs only: nothing is built. It extends the order layer's `Costs` ([0014](0014-order-layer.md)) and fixed-point prices ([0002](0002-fixed-point-prices.md)), sits beside 0021's price impact ([0021](0021-capacity.md)) and 0022's liquidation fill ([0022](0022-margin.md)), and lifts two items that other designs left for a design of their own: 0031 §10's "a proportional slippage field (`Costs(slippage_pct=)`)" and "per-instrument or per-hour `Costs` in the engine" ([0031](0031-fill-reconciliation.md)). It is checked against the approved order layer v2 ([0036](0036-order-layer-v2.md): stop and stop-limit entries, §3.6's sizing at the decision), paper trading ([0034](0034-paper-trading-and-connectors.md)), fragility ([0026](0026-fragility.md)), account rules (0037) and futures rolls (0038) in §6. Numbers follow the coordinator's allocation: compile warnings **W0245–W0249**, runtime warnings **W0970–W0975**; the IR version and the broker flag-word bit are **the next free ones at build** (IR 17 and 18 are reserved, 0036's phase 1 takes 19; bits from 7 up).

## Plain-language summary

**The problem.** Every trade costs a little more than the price on the chart: the broker's fee, the gap between the buying and selling price (the "spread"), and "slippage", the extra you lose because the price moves while your order travels. Today a Weir backtest charges one fixed amount for the spread and slippage on every trade, for the whole test: say one cent a share, at 9:31 in the morning and at 2 p.m. alike, on a $2 stock and on a $20 stock alike. Real markets aren't like that. Slippage is much worse in the first minutes after the market opens and when prices move fast. Currency spreads widen several times over around 5 p.m. New York time, overnight and around big news. And one cent is 0.5% of a $2 stock but only 0.05% of a $20 one. A fixed cost therefore makes a backtest look better than live trading, most of all for strategies that trade at the open or in fast markets, which is exactly where the bull-flag strategy trades. The project's promise is that a backtest behaves like live trading, so costs have to be as realistic as fills already are.

What this design proposes, decision by decision:

1. **Slippage as a percentage (D1, D2).** You can say "slippage is 0.1% of the price" instead of "one cent". The percentage is taken of the price the order actually fills at before costs: the opening price, or the stop or limit price, or the opening price when the market jumps past the stop overnight.
2. **Costs that change over time (D3).** You can give slippage and the spread as a column of numbers that changes bar by bar, for example "twice the recent average bar size" or "the spread the broker quoted". To make sure Weir never peeks into the future, a trade on a given bar always uses the number that was known at the previous bar's close, the moment the decision was made. The number for the bar being traded is never used for that bar's own trades.
3. **Missing numbers (D4).** If the cost column has a gap, Weir keeps the last good number and tells you how often it did. It never treats a missing cost as zero, which would make trades look free.
4. **Costs by time of day (D5).** You can write a simple timetable: "between 9:30 and 9:45 New York time slippage is 3 cents, until 10:30 it is 2 cents, the rest of the day 1 cent", or "currency spreads are 4 times wider from 4:55 to 6:00 p.m.". Weir knows the time of every bar in advance, so it can use the timetable for the very bar it is trading on without any peeking. Daylight-saving changes are handled.
5. **Stops cost more (D6).** A stop-loss usually fires when the price is running against you, so it often fills worse than an ordinary order. You can add an extra slippage that applies only to orders triggered by a stop (stop-losses, breakout "buy stop" entries, and forced liquidations), and not to limit orders or targets.
6. **Limit orders and the spread (D7).** Today Weir fills a limit order slightly worse than its own price, by the spread and slippage, which no real limit order does. As an option you can switch on a more realistic rule: a limit order fills at exactly its price, but only once the price you would actually trade at (the buying price for a buy, the selling price for a sell) reaches it, so it fills a little less often. A stop is triggered the same way, so it fires slightly sooner. This matters most for currencies and for strategies that use limit orders or profit targets. It is off unless you ask for it, so existing results don't change.
7. **The broker's fee stays fixed (D8).** Fees are written in your broker contract, so they stay one fixed number (or a percentage), as today.
8. **Prices in whole ticks (D9).** On markets where prices move in fixed steps (a cent, a quarter point), every cost is rounded up to a whole step, against you, never down.
9. **The stress test and the cost report keep working (D10).** The "what if costs were twice as high" check doubles changing costs too. The report that measures real trading costs from your live trades (design 0031) will be able to suggest a percentage and a time-of-day timetable from what it measured, instead of only one fixed number.
10. **Portfolios and sweeps later (D11).** Single strategies (and strategies run on many stocks at once) get this first. The portfolio engine follows in a later phase.
11. **Old programs (D12).** Every existing strategy gives exactly the same results as before. Nothing changes unless a strategy uses one of the new options.
12. **Live trading (D13).** The live paper mirror charges exactly the same changing costs as the backtest, so a live run can still be replayed bit for bit. Nothing is sent to a real broker because of this: costs are something the market charges, not an order.
13. **Checking it (D14).** On the bull-flag study (on your machine, with the free Yahoo data it already uses; nothing to buy), I'll compare one cent a share, a percentage, and a time-of-day timetable, and report how many trades fall in the expensive first minutes and what that does to the result. The first currency check uses the spreads measured on the OANDA practice account once design 0031's validation has them.

## 1. Problem

`Costs` (0014, `python/weir/orders.py`) has five numbers: `commission_pct`, `commission_per_unit`, `commission_per_order`, `slippage` and `half_spread` (plus `slippage_ticks`, `half_spread_ticks` on a grid). The broker folds the last two into one constant, `adv = slippage + half_spread` (param 5 of the `broker` node; `_adverse_cost` in `orders.py`), and every fill moves `adv` against the trader: a buy at `raw + adv`, a sell at `raw − adv`, where `raw` is the open, a level, or the close (`Broker._fill_price`, `_request`, `_close` in `engine_py.py`; `fill_price` in `engine/src/broker.rs`). The portfolio broker (0015) and the sweep's holdings shortcut (`sweep._cost_spec`) read the same constant. 0021 adds an impact term on top, `raw ± (adv + impact)`, whose size depends on the price (`price(raw) · k · sqrt(u/W)`). Nothing else varies.

Three things are wrong with one constant:

- **It ignores time.** Slippage at a US stock's open (09:30–09:45 New York) is several times the midday figure; FX spreads widen around the 17:00 New York rollover, overnight in Asia for European pairs, and around scheduled news; crypto spreads widen in liquidations. A constant calibrated on the average undercharges exactly the trades a breakout or open-drive strategy makes. The bull flag (case study `case-studies/bull-flag/`) trades gappers in their first hours, and its README already says "a fast small cap can slip more than 0.2%". The forex bot that started Weir lost its backtest edge to "a spread the backtest ignored" (0031 §1).
- **It ignores price level.** One cent a share is 0.5% of a $2 stock and 0.05% of a $20 stock; across the bull flag's $2–$20 universe a per-share constant misprices both ends. The study had to use `commission_pct=0.2` as a stand-in for a percentage slippage, which charges it as a fee instead of moving the fill price, so the price levels, R and `from_entry` brackets don't see it. 0031 §10 measured this: the reconciliation report fits both a per-unit and a bps model and found nowhere to put the bps one.
- **It treats every fill alike.** A stop fills in a market running through it; a limit can never fill worse than its own price. Today both get `adv`: a buy limit at 10.00 fills at `10.00 + adv`, above its own limit, and a stop at the same cost as a calm open. 0014 phase 5 chose "slippage applies to limit fills too, as it already did to targets" to be conservative; it is conservative, but it isn't what a broker does, and 0031's report would measure it as negative slippage on every limit.

**Goal:** costs that can depend on price, on time and on the kind of fill, with every guarantee kept and tested: **no lookahead** (a cost used on bar *t* is known before bar *t* opens), **backtest == live bit for bit**, **Rust == Python bit for bit**, **no allocation or panic on the tick path** (0006 D6), and **old programs keep their IR text, fingerprint, outputs and goldens** (0006 D2, 0022 D14). Every feature is opt-in.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | Percent slippage and spread | **`Costs(slippage_pct=, half_spread_pct=)`, in percent like `commission_pct`** (0.1 is 0.1%), each a fraction of the fill's raw price (D2) per unit, per fill, **added to** the absolute `slippage` and `half_spread`. Both may be given at once (a fixed tick plus a percentage is a common broker model). Constants must be finite, ≥ 0 and < 100 (W0245). | (a) **Basis points** (`slippage_bps=`): what 0031's report prints, but `Costs` already speaks percent (`commission_pct`, `liquidation_fee_pct`), and two units in one dataclass invite a 100× mistake. The docs give the conversion. (b) **A fraction** like 0021's `k`: the same objection, inside `Costs`. (c) **Replace the absolute fields:** a tick-based spread (FX pips, futures ticks) is genuinely absolute. |
| D2 | Which price a percentage applies to | **The fill's raw price, before any cost or impact, in absolute value:** the open for a market fill (and the open on a gap through a stop or limit), the level for a stop or limit filled inside the bar, the close for a market-on-close, 0026's worst price under `worst_fill`, 0022's level `L` for a liquidation. `|price(raw)|` (a price can be negative: WTI in April 2020), so a percentage is always a cost. The same price 0021's impact already uses (`price(raw)`), so the two are computed from one number. | (a) **The decision close:** known when the order is decided, so an intent could carry an exact cost, but wrong on a gap (a stock that opens 30% higher costs 30% more to trade) and for a resting order decided bars ago. (b) **The fill price after costs:** circular (`a = f · (raw + a)`), and its solution differs from (D2) only in the second order. (c) **The signed price:** pays the trader to trade a negative-priced contract. |
| D3 | Costs as series, and when they are read | **`slippage`, `half_spread`, `slippage_pct`, `half_spread_pct` (and D6's two fields) each accept a series as well as a constant. The broker reads each series at every close it steps (a bar with prices) and latches it; every fill on the next bar with prices uses the latched value**, whatever kind of fill it is (a market fill at the open, a resting limit or stop, a bracket, a market-on-close, a reversal's two legs, 0021's carried rest, 0022's liquidation). So a fill on bar *t* uses only what was known at *t − 1*'s close, which is 0014's decision time. A constant stays a param, so a strategy with constant costs doesn't change (D12). A series is per lane, so a panel strategy has per-instrument costs for free. Types: an absolute field takes a `Price` series (in the strategy's price units; on a grid D9 rounds it), a percent field a `Ratio` series in percent (W0245 otherwise). | (a) **The fill bar's own value:** a cost built from bar *t*'s range or a spread column summarising bar *t* would be read before bar *t* happened: lookahead. Offered only as a later backtest-only bound, as 0021's `open_from="fill_bar"` is (§11). (b) **Freeze the value with the order at its decision** (as `pend_stop` is): a limit resting for 20 bars would fill at a 20-bar-old spread, and brackets have no single decision. The latest known value is both causal and current. (c) **Read a cost from a known-at-open column** (a user's promise that the column is known at the bar's open): a promise the compiler can't check. Clock-known costs get D5 instead, which the compiler can check. |
| D4 | NaN and invalid values | **A series value that is NaN, negative, infinite, or (percent fields) ≥ 100 is invalid: the latch keeps its last valid value, and the bar is counted (W0970, once per backtest with the count and the first bar).** **Until a field has had a valid value, no entry is placed** (counted, W0971): there is no honest cost to charge yet. Exits always fill (a position exists only after an entry, which needed a valid value). | (a) **Treat invalid as 0:** a gap in a spread feed would make trades free, the most flattering possible error. (b) **Refuse every fill while invalid:** a position could be trapped by a data gap with its stop disarmed. (c) **Fall back to a constant the user gives:** a second number to calibrate; the last valid value is the best estimate available and is what a live trader would assume. |
| D5 | Costs by time of day | **`by_time(windows, default, *, tz=None, calendar=None)` is a value any cost field accepts:** `windows` is a list of `("HH:MM", "HH:MM", value)` in the instrument's local time (a calendar's zone, 0018 D3, or `tz=`), optionally by weekday, may cross midnight, may not overlap (W0246). **Looked up at the fill bar's start time**, because a bar's start time is known before the bar opens (0003: a row's timestamp is its bar's start), so a timetable can price bar *t*'s own fills without lookahead. **Compiled like 0018's calendar tables:** Python resolves time zones and DST into a table of UTC bounds over the data's date range, stored in the program and covered by the fingerprint, so both engines stay timezone-free (0003 D3) and Rust runs it. A row outside the table's range is an error, as 0018 D10 makes it. A field holds one of a constant, a series or a timetable; different fields can mix (a timetable `slippage` plus a series `half_spread_pct`). | (a) **Only series (D3):** a user would have to compute "the *next* bar is the open" at the previous close, which needs the next bar's time; across weekends and holidays that is a calendar lookup they would rebuild by hand. (b) **Multipliers on the base cost** (`by_time` × `slippage`): the same expressive power once a field takes a timetable, with one more rule to explain. (c) **The bar's end time:** a 1-hour bar starting 09:00 contains the open; its start is outside the open window. The start is the only time known for every fill type and is what 0018 uses for straddling bars (a row belongs to the bucket of its start). Short bars make the difference small; the docs say so. |
| D6 | Stop fills | **Opt-in `Costs(stop_slippage=, stop_slippage_pct=)` (constants, series or timetables), charged in addition on fills triggered by a stop level:** bracket stops (whatever moved them: `trail`, `Breakeven(moves="stop")`, 0036), stop entries and stop-limits filling as stops (0036 D1, D2; a triggered stop-limit filling as a limit is a limit), and 0022's liquidations. On a gap the fill is at the open, plus this. Not charged on market fills at the open, limits, targets, market-on-close, or 0038's roll legs. Default 0. | (a) **One slippage for all fills** (today): a stop in a fast market costs the same as a calm open. (b) **A multiplier on slippage for stops:** cannot express a fixed tick of extra slippage, and multiplies a timetable that may already be wide. (c) **Charge it on 0037's forced flatten too:** that is a market order at the next opportunity, not a stop; 0037 decides its own fill. |
| D7 | The spread on resting orders: quote-side triggers | **Opt-in `Costs(quote_triggers=True)`: the bars are mid prices, a buy order trades at the ask `mid + h` and a sell at the bid `mid − h`, with `h` the fill bar's half spread (D3/D5, absolute and percent).** A limit fills when the side's quote reaches it, **at its level, with no spread or slippage** (a limit never fills worse than its price); a stop triggers when the side's quote reaches it and fills at its level plus slippage (and D6); a market fill is the open's quote plus slippage, as today. Exact rules in §3.5. Default off: today's rule, where every fill moves by `adv` and triggers on the mid. | (a) **On by default:** changes every limit and target fill of every existing strategy. (b) **Bid and ask bars as inputs** (two OHLC sets): the most faithful, and what OANDA offers, but it doubles the broker's price args and the replay matcher; `h` per bar from D3/D5 captures the same effect for most data (§11). (c) **Keep today's rule only:** a limit filling above its own price is a fill no broker gives, and for an FX scalper with targets inside a few pips it is the whole result. |
| D8 | Commission | **Unchanged: constants only** (0014's three rates). Commission is contractual, not a market condition; 0031 D8 keeps it out of the measured estimates for the same reason. | (a) **Commission as a series:** no use case that isn't better served by a constant per instrument; tiered schedules (volume tiers, minimums, caps) are a different model (§11). |
| D9 | Rounding on a tick grid | **All of the float part of a fill's adverse move is added, then rounded up once to whole ticks, after 0002 §4.4's snap**, as 0021 rounds impact: `n = level_to_ticks(x, p, q, up=True)`. Today's constant `slippage_ticks`/`half_spread_ticks` stay whole ticks in `adv` and are added after. A ticked strategy's constant `stop_slippage` must be whole ticks (or `stop_slippage_ticks=`), as today's fields (W0405's existing rule, extended). Under D7 the trigger offset `h` is rounded the same way, up: a buy limit then needs the mid one more tick down, a stop triggers a tick sooner, both against the trader. | (a) **Round each component separately:** four round-ups per fill on a coarse grid (a quarter-point future) charge up to three extra ticks for nothing. (b) **Round to nearest:** half of all costs rounded in the trader's favour; 0002 D7 and 0021 already round against the trader. (c) **Require series to be ticked:** a percentage of a ticked price is rarely on the grid; the user would have to round it themselves, in a way the engine can't check. |
| D10 | Fragility stresses and the cost report | **0026's `costs_x2`/`costs_x3` multiply series and timetables too, through one param, `scale`, in the cost block**, since 0026 D3 forbids touching rule nodes: the stressed program's rule nodes stay the baseline's and only the broker line differs (constants are scaled as today, by rebuilding `Costs`). **0031's `rec.costs()` gains `form="pct"` and `by="time_of_day"`,** returning a `ProposedCosts` with `slippage_pct=` or a `by_time(...)` timetable, under its own rules (D7's session bootstrap per window, D8's minimums per window, rounding up, never written into a strategy silently). | (a) **A multiplier node on each series in the compiler:** breaks 0026 D3's "rule nodes node for node". (b) **Leave 0031 alone:** its report already measures by instrument and by time of day; without a field to carry the answer, the user can't act on it. |
| D11 | Scope: which brokers | **`@strategy`, single instrument and panels with sleeves, in phases 1–3. `@portfolio` in phase 4:** 0015's rebalance fills take the same latched costs, and its cost solve (0015 D5) prices a percentage at the decision close (the fill's open isn't known; 0015 D15's buffer and its shortfall rule absorb the difference, as 0021 D11 does for impact). Until then a portfolio with a new cost field is refused (W0247). **The sweep's holdings shortcut** (`sweep._cost_spec`, which reads `adv` as one constant) refuses a program with the cost bit, naming it, and such sweeps run through the ordinary backtest. | (a) **Portfolios now:** the cost solve is specified to the bit (0015 §5.3), and putting a price-dependent cost in it needs its own proof that the iteration still contracts. (b) **Silently ignore the new fields in the shortcut:** a sweep would rank strategies on costs they don't pay. |
| D12 | IR and compatibility | **One broker flag bit, "costs" (next free at build, bit 7+), with its params, args and outputs in bit order (0022 §5.1).** It is set only when a strategy uses a percent field, a series, a timetable, D6 or D7. Today's constant `slippage`/`half_spread` stay in `adv` (param 5) and never set the bit. Each phase takes the next free IR version when it merges, written only for programs that use it. Old programs keep their IR text, fingerprint, outputs, goldens and snapshots; a compatibility fixture proves it (0036 §7's method). | **A new cost node feeding the broker:** the cost of a fill depends on its raw price and kind, which only the broker knows, so the node would compute half of it. |
| D13 | Live | **The paper mirror stays a mirror** (0014 D2): the live broker reads the same series and timetable, so `backtest(live.log)` reproduces every expected fill bit for bit, and the latched values are broker state in the snapshot. Intents are unchanged (a cost is not an order); `expected_fills` gain the fill's adverse move per unit, `adverse`, so 0031 reads the modelled cost per fill directly. **A real-broker run (0034) sends nothing new;** with D7 on, the runner's start-up check (0034 §3.6) needs nothing either: real limits already fill at their price. | Read the live spread from the venue into the model: the model would follow the venue and replay would break (0031 D1, 0034 D8). The user can record quotes and feed them as a series on the *next* run. |
| D14 | Validation | **The bull flag, in a new folder reading the study read-only (as 0021 §7 and 0036 §9 do), on the owner's machine with the study's Yahoo bars** (§9): the headline variants with today's 1c/share commission, `slippage=0.01`, `slippage_pct=0.2` against the study's `commission_pct=0.2` stand-in, and an open-heavy `by_time` timetable, reporting how many trades fall in each window and what each row does to the average R and the Sharpe with its interval. **A synthetic case with known answers in CI.** The FX check uses 0031 phase 5's measured spreads by hour when they exist. Nothing is bought. | Change the bull-flag study or its shadow run: its files are hashed and its pre-registered rules can't change mid-run (0036 §7). |

## 3. Semantics

### 3.1 Terms

For one fill: `side` is +1 for a buy, −1 for a sell; `raw` the price before costs (D2); `kind` one of market, limit, stop, close (market-on-close), liquidation, roll. On a grid, `raw` is in ticks and `price(raw) = raw · p / q` (0002). The cost fields after latching (D3) or lookup (D5), each 0 when absent:

| Symbol | Field | Units |
|---|---|---|
| `adv` | today's constant `slippage + half_spread` (param 5), whole ticks on a grid | price or ticks |
| `S`, `H` | `slippage`, `half_spread` when given as a series or timetable | price |
| `fs`, `fh` | `slippage_pct`, `half_spread_pct`, divided by 100 (a constant's division is done in Python and stored, as `commission_pct / 100` is today; a series' or timetable's value is divided in the broker, `v / 100.0`, the same correctly rounded operation) | fraction |
| `X`, `fx` | `stop_slippage` (series/timetable or a non-ticked constant), `stop_slippage_pct / 100`; only on stop and liquidation fills | price, fraction |
| `Xc` | a ticked strategy's constant `stop_slippage`, whole ticks | ticks |
| `k` | the block's `scale` (D10), 1 unless a fragility stress sets it; multiplies `S`, `H`, `X`, and the series/timetable parts of `fs`, `fh`, `fx` | — |

### 3.2 The adverse move of one fill

The broker computes `a`, the adverse move per unit, before 0021's impact. Without a grid, in exactly this order:

```
r   = abs(raw)
f   = fs + fh                               # constant parts first, then k · series parts: f = (fs_c + fh_c) + k · (fs_s + fh_s)
a   = adv + k · (S + H)                     # absolute parts
a   = a + r · f                             # percent parts
if kind in (stop, liquidation):
    a = a + k · X + r · fx                  # D6
fill = raw + side · (a + impact)            # 0021 unchanged; impact = 0 without capacity
```

With the parenthesisation written out, so both engines evaluate the same operations: `fsum = (fs_c + fh_c) + k · (fs_s + fh_s)`, `a = ((adv + k · (S + H)) + r · fsum)`, then for stops `a = (a + k · X) + r · fx` where `fx = fx_c + k · fx_s`. Every operation is `+ − · /` and `abs` on `f64`, correctly rounded, identical in Rust and Python.

**On a grid** (D9): the float part is everything except the constant whole ticks:

```
x   = k · (S + H) + |price(raw)| · fsum               (+ k · X + |price(raw)| · fx for stops)
n   = level_to_ticks(x, p, q, up=True)   if x > 0 else 0
a   = adv + Xc·[stop] + n                              # integers, checked against ±2^53 (the existing fill_price check)
fill = raw + side · (a + impact)                       # in ticks, as 0021's _impact_price
```

`a ≥ 0` always (every term is ≥ 0 by D1, D4). **A constant series equals the constant:** a series that holds `c` everywhere gives the same bits as `slippage=c`. Off a grid the constant gives `a = c` and the series `a = (0 + 1 · (c + 0)) + r · 0 = c`, every step exact; on a grid an on-grid `c` snaps to the same whole ticks. That is a test (§8), and it lets a user moving from a constant to a series check that nothing else moved.

**Sizing** reads the same `a`: 0014's `_request` prices an entry at `raw ± a` with `raw` the fill's raw price (today's rule, D10 of 0021), and 0036 §3.6's decision sizing prices it at `P ± a(P)`, with `P` the close or the order's level, the latched values just read at this close, and a timetable's value at the decision bar's start (the next bar's start isn't known at the close; this only sizes, and the fill pays its own cost).

**Commission** is unchanged: 0014's rates on the fill price after `a` and impact.

### 3.3 Latching (D3, D4)

The broker keeps, per series field, `latched` (initially NaN) and a flag `seen`. On each bar with prices, **after all of the bar's fills** (0036 §3.1 step 4, before its placement half):

```
v = this close's series value
if v is finite and v >= 0 and (field is absolute or v < 100):
    latched = v; seen = true
else:
    count W0970 (once per backtest: the count and the first bar)
```

Every fill on the next bar with prices reads `latched`. An entry request at a close where any series field has `seen = false` places nothing and is counted (W0971). A bar without prices is skipped as today: no fills, and the latch doesn't move (the value at a row the instrument didn't trade describes a market the strategy couldn't trade either; the same rule as 0036 D3's expiry counter). Under 0026's `delay` (bit 6), cost series are **not** put in the delay ring: they describe the market, not an order, so a delayed order fills at the latest known cost.

The latch is written in the broker's state (one `f64` and one flag per series field, at most six), saved in snapshots and checked on load (flags 0 or 1).

### 3.4 Timetables (D5)

`by_time(windows, default, tz=, calendar=)` compiles to a table of rows `(start_utc, end_utc, value)` covering the program's date range, sorted, non-overlapping, with `default` filling the gaps, as 0018 compiles a calendar into bucket bounds. The broker looks up the fill bar's start `t` (the `t` argument, which the broker already takes under 0022's financing bit, added under the cost bit when a timetable is used) with a cursor that moves forward, as 0018's lookups do; a row before the table's first bound or after its last is the error 0018 D10 defines (a backtest raises naming the row; live returns a `TickError` before touching state). Windows are `[start, end)` in local time; a window that doesn't exist on a DST day (02:30 on the spring-forward night) is shortened to the instants that exist, and a repeated hour belongs to the window its local time names on both passes. Weekday filters use the local date of the window's start. A timetable value is valid by construction (W0246 checks it at compile time), so it never latches and never warns.

For an intrabar fill the exact time inside the bar isn't known; the bar's start is used, and the docs say plainly that a 1-hour bar starting at 09:00 is priced at 09:00's window. On 1- and 5-minute bars, which the bull flag uses, the difference is at most one bar.

### 3.5 Quote-side triggers (D7)

With `quote_triggers=True`, for a fill bar with OHLC `o, h_b, l` (mid prices), let `h` be the half spread for that bar: `adv_h + k · H + |price(level)| · fh_total` for a limit or stop at `level`, and with `price(o)` for a market fill (`adv_h` is the constant `half_spread` part, which under D7 the block stores on its own while `adv` keeps only the constant slippage; on a grid `h` is rounded up to whole ticks, D9). `s` is the slippage part of `a` (everything in §3.2 except the half spread terms). For a buy (a sell is the mirror image: bid `mid − h`, comparisons reversed):

| Order | Condition on the bar | Fill |
|---|---|---|
| market at the open | — | `o + h + s` (today's price) |
| buy limit `L` | `o + h ≤ L` | `o + h` (a gap through: the ask at the open, better than `L`) |
| | `l + h ≤ L < o + h` | `L`, no slippage |
| | `l + h > L` | nothing |
| buy stop `S` (an entry, or a short's bracket stop) | `o + h ≥ S` | `o + h + s` (+ D6) |
| | `h_b + h ≥ S > o + h` | `S + s` (+ D6) |
| | `h_b + h < S` | nothing |
| market-on-close | — | `c + h + s` |

A long's target is a sell limit: it needs the bid `h_b − h ≥ T` and fills at `T` exactly; a long's stop is a sell stop: it triggers when `l − h ≤ S`, fills at `S − s`. The path order (0036 §3.4's polyline open → E1 → E2 → close) is the mid's; shifting a whole bar by the constant `h` doesn't change which extreme comes first, so the polyline rule and `tv_exit_fill`'s tie rule carry over unchanged. A stop-limit (0036 D2) triggers as the stop and, once triggered, works as the limit. 0022's liquidation level keeps its own rule (checked on the mid's adverse extreme, filled with `a` as today), because it models the venue's mark price, not the trader's quote. 0021's volume cap is unchanged.

Compared with today: a buy limit that the mid touches but the ask doesn't (`l ≤ L < l + h`) no longer fills; one that fills, fills at `L` instead of `L + adv`. A stop fires when the mid is `h` away from it, at `S + s` instead of `S + adv`. On average a limit-heavy strategy fills less often and better, a stop-heavy one a little sooner.

### 3.6 Causality

Every value a fill on bar *t* reads is one of: a latched series value from a close at or before *t − 1* (§3.3); a timetable value at bar *t*'s start time, a function of the clock only, compiled before the run (§3.4); constants. W0106 and 0036 D12 are untouched: cost series are read in the broker's placement half, after the fills, so a cost series may read `trade` (0036 D9) without forming a loop (it reaches the fills of *t + 1*, never of *t*). The existing causality test (change any input after *t*: nothing at or before *t* changes) covers it, and a stronger hand case pins the one point that matters here: changing a cost series at row *t* changes no fill on rows ≤ *t*.

### 3.7 Invariants

On every run: `side · (fill − raw) ≥ 0` for every fill without D7, and with D7 for every non-limit fill; with D7 a buy limit never fills above its level, a sell limit never below; a latched value is always one the series held at an earlier close with prices; no entry before every series field has a valid value; `a` with every field at 0 is today's `adv` bit for bit.

## 4. API

```python
from weir import strategy, Orders, Costs, Price, Ratio, Volume, by_time, rolling_mean, lag

open_heavy = by_time([("09:30", "09:45", 0.03),          # dollars a share, New York time
                      ("09:45", "10:30", 0.02)],
                     default=0.01, calendar="XNYS")

@strategy(size=percent_of_equity(100),
          costs=Costs(commission_per_unit=0.005,
                      slippage=open_heavy,               # D5: a timetable, priced at the fill bar's start
                      half_spread_pct=0.05,              # D1: 0.05% of the raw fill price
                      stop_slippage_pct=0.1))            # D6: stops pay 0.1% more
def flag(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
    ...

# FX: a measured spread column, read at each close for the next bar's fills (D3), and the rollover widening
fx_costs = Costs(half_spread=spread_col / 2,                               # a Price series, the latest known
                 slippage=by_time([("16:55", "18:05", 0.0004)], default=0.00005, calendar="FX"),
                 quote_triggers=True)                                       # D7: limits fill at their price

# Volatility-scaled slippage: a fifth of the recent average bar range, known at the decision close
vol_costs = Costs(slippage=0.2 * rolling_mean(high - low, 20))
```

| Field | Accepts | Meaning |
|---|---|---|
| `slippage`, `half_spread` | constant, `Price` series, `by_time` | D3, D5; a constant stays in `adv` (today) |
| `slippage_ticks`, `half_spread_ticks` | integer constant | today's, unchanged |
| `slippage_pct`, `half_spread_pct` | constant, `Ratio` series (percent), `by_time` | D1 |
| `stop_slippage`, `stop_slippage_pct` | as above; `stop_slippage_ticks` an integer | D6 |
| `quote_triggers` | bool, default False | D7 |
| `commission_*` | constants | unchanged (D8) |

`by_time(windows, default, *, tz=None, calendar=None, weekdays=None)`: `windows` a list of `(start, end, value)` with `"HH:MM"` local times (`end < start` crosses midnight) or `(start, end, value, weekdays)`; one of `tz` (a 24/7 market) or `calendar` (an 0018 calendar, whose zone it uses). Values are in the field's units. `Costs.describe()` prints every field with its kind (constant, series, timetable) for `weir explain`.

**Results.** `res.bars` gains, under the cost bit, `cost_slip` (the adverse move per unit of the bar's first fill, price units) and `cost_slip2` (the second exit slot's, with 0016's slots), filled NaN on bars with no fill; `res.trades` gains `entry_adverse` and `exit_adverse`. `res.costs()` (new, Python, derived from those columns and the quantities) breaks the money paid into commission, slippage and spread, stop extra, and impact, by trade and in total, so a user sees what the timetable cost. `step.expected_fills` gain `adverse` (D13).

**Warnings.** Compile: **W0245** a cost field's value is invalid (a constant negative, non-finite or, for a percent field, ≥ 100; a series of the wrong type; a series or timetable together with the same field's `_ticks`); **W0246** a timetable is invalid (overlapping windows, an unknown zone or calendar, a value that W0245 would refuse, a date range that doesn't cover the data); **W0247** a combination refused for now (a new cost field on a `@portfolio` before phase 4, `quote_triggers` with 0026's `worst_fill`, which already prices at the bar's worst point and would add the spread twice). W0248 and W0249 are kept. Runtime: **W0970** invalid series values held at the last valid one; **W0971** entries not placed because a cost series had no valid value yet. W0972–W0975 are kept. W0215 (0020) gains the absolute cost fields: an absolute slippage computed from an adjusted price is on the wrong scale (a percent field is a ratio and is fine).

## 5. Engine plan

### 5.1 Python reference (`orders.py`, `engine_py.py`, `ticks.py`, `clock.py`)

- `orders.py`: `Costs` gains the fields (§4), each holding a constant, an `Expr` or a `TimeTable`; `_adverse_cost` keeps building `adv` from the constant absolute fields exactly as today, so a strategy using none of the new fields builds today's broker line. `Strategy._broker` sets the cost bit when any new field is present and appends its block: params (`scale`, the constant fractions `fs_c`, `fh_c`, `fx_c`, `Xc` or `X_c`, `quote_triggers` and, when it is on, the constant half spread split out of `adv` (§3.5), a field mask saying which fields are series and which are timetables, the timetable ids), args (one per series field, in the fixed order `S, H, fs, fh, X, fx`, then `t` when a timetable is used and financing hasn't already added it), and outputs (`cost_slip`, `cost_slip2` when the broker has a second slot). W0245–W0247; `res.costs()`; `fills()` and `trades_from_bars` read the new columns.
- `by_time` and `TimeTable` in `clock.py`, compiled with 0018's calendar machinery into the table of §3.4.
- `engine_py.Broker`: one method, `_adverse(raw, kind)`, replaces every read of `self.adv` (in `_request`, `_open`, `_close`, the limit and stop paths, `_impact_price`, liquidation). Without the bit it returns `self.adv`, so the unflagged broker is literally today's arithmetic. `_latch()` runs at the start of the placement half (0036 §3.1 step 5; in an unsplit broker the same point of `step`). With `quote_triggers`, the limit and stop trigger tests take `h` (§3.5). `_STATE` gains the latches and flags under the bit.
- `sweep._cost_spec` refuses a program with the cost bit (D11), naming the field.
- `diagnostics.py`: the five codes with `weir explain` texts.

### 5.2 Rust (`broker.rs`, `calendar.rs`, `ir.rs`)

- `Broker`: the block's params as fixed fields; `latched: [f64; 6]`, `seen: [bool; 6]`; `fn adverse(&self, raw, kind) -> f64` with §3.2's arithmetic; the tick path through the existing `TickScale::level_to_ticks(x, up=true)` and `fill_price`'s ±2^53 check. Timetables reuse `calendar.rs`'s table type and forward cursor. No allocation on the tick path (the tables are built at load), no new panic; the module's lints stay. `load` checks the latches (finite and ≥ 0, or NaN with `seen = false`) and the flags.
- `ir.rs`: the cost bit at its IR version (next free at merge); `check_version` refuses it below; the broker's argument count follows the mask, checked against the line; the refused-version golden moves up.
- **C ABI:** nothing new beyond the output columns, which `weir.h` and `docs/rust.md` list.

### 5.3 Panels and sleeves

Each lane is its own broker with its own series values, so per-instrument costs need nothing new. A timetable is per program (one zone); a panel spanning zones uses one strategy per zone, as 0018 already requires for calendars.

## 6. Where this meets other designs

- **0002 (fixed point).** D9's one round-up per fill uses §4.4's snap and directional rounding, against the trader, as 0021's impact does. Constant tick fields stay whole ticks.
- **0014 (order layer).** Phase 5's "slippage applies to limit fills too" stays the default; D7 is the opt-in alternative. The replay matcher (0014 §6) learns `quote_triggers` (the trigger offset `h`) and reads `cost_slip` so it can reproduce fills from the logged columns.
- **0015 (portfolio).** Phase 4 (D11): rebalance fills at `open ± a(open)` with the latched values; the cost solve prices percentages at the decision close.
- **0016 (two exits).** The second slot gets `cost_slip2`; a reversal's two legs at the same open use the same latched values and differ only by their kinds (both market).
- **0020 (adjusted prices).** W0215 gains the absolute cost fields (§4).
- **0021 (capacity).** Impact is added after `a`, from the same `price(raw)`; `a` replaces `adv` in `raw ± (adv + impact)` and in the sizing price. 0021 D9's "`k` as a series" would use this design's latch unchanged (§11).
- **0022 (margin).** A liquidation is a stop-kind fill: D6 applies; the fee is unchanged. D3's initial-margin cut prices the entry at `raw ± a`, as it prices it at `raw ± adv` today.
- **0026 (fragility).** D10's `scale` param multiplies the series and timetable parts; constants are scaled as today. `worst_fill` changes `raw` (so a percentage is of the worst price); with `quote_triggers` it is refused (W0247). `delay` doesn't delay cost series (§3.3).
- **0031 (reconciliation).** Its measured adverse move against `raw` (0031 D5) is exactly §3.2's `a` plus impact, now per fill from `adverse` instead of a constant. D10's new forms. Under `quote_triggers` a limit's modelled `a` is 0, so 0031 reports limit fills against their level and doesn't fit a spread from them; the spread comes from market and stop fills (or recorded quotes, 0031 D7).
- **0034 (paper trading).** Nothing new is sent (D13). A run's start-up check doesn't change; a timetable's date range must cover the run (the runner rebuilds it as it rebuilds 0018's calendar tables).
- **0036 (order layer v2).** Stop and stop-limit entries are stop-kind fills (D6) with raw at the level, or the open on a gap (D2); §3.6's decision sizing uses `a(P)` with the latched values (§3.2); the split broker latches in its placement half, so a cost series may read `trade`; `trail` and `Breakeven(moves="stop")` stops are stop-kind. With D7 and 0036 D6 (fill-bar brackets), the brackets' trigger offset uses the same `h` on the rest of the path.
- **0037 (account rules).** Costs are costs: daily loss and drawdown include them as they include today's. A forced flatten is a market fill (not D6).
- **0038 (futures rolls).** Roll legs are market fills at the next open with the latched values, or `roll_costs=`'s own fields, which accept the same kinds. A timetable keyed on CME's zone prices a roll at the session's open window if that is when it fills.

## 7. Compatibility

- **Old programs** (no new field): no new param, arg, output, state or op; `adv` is computed exactly as today; same IR version, text, fingerprint, outputs, goldens and snapshots. The compatibility fixture (written on `main` before phase 1, 0016 §10's method: saved text and `to_text()` of a random corpus, outputs and trades on both engines, integer random-walk prices) is checked unchanged after every phase.
- **New programs** are written at the IR version of the newest feature they use; an older engine says "upgrade" (0006 D2).
- **Python:** `Costs(...)` with only today's fields behaves exactly as today, including W0405's messages for tick costs. `Costs` stays a frozen dataclass; fields that hold an `Expr` make it unhashable only where it already holds one.
- **The bull-flag shadow run** isn't touched: its pre-registered `Costs(commission_per_unit=0.01)` builds today's program. Each phase changes the engine library's hash in `days.csv` (recorded by design there), not the rules fingerprint.

## 8. Testing

- **The guarantees on random programs** (0014 phase 3's, 0016's and 0036's generators, extended): random cost fields of every kind (constants, series laced with NaN, zeros, negatives and runs of invalid values, timetables with windows crossing midnight and DST changes in New York, London and Sydney), on and off coarse grids, with and without D6, D7, 0021, 0022, sleeves. Each corpus **asserts its features fire often**: fills whose `a` has a non-zero percent part, fills where the latched value changed between an order's decision and its fill, invalid values held (W0970), entries refused before the first valid value (W0971), fills inside a timetable window and at its edges, stop-kind fills with D6's extra, gap fills priced at the open, and under D7 limits the mid touched that didn't fill, limits that filled without the mid reaching them, and stops triggered before the mid reached them. Then, bit for bit on every output: **Rust == Python**; **batch == live** (`Stream`, the Python row schedule, `backtest(live.log)`, a snapshot taken and restored mid-run); **causality** (any input after *t*, and specifically the cost series at *t*, changes nothing at or before *t*).
- **Equalities:** a constant series equals the constant field (§3.2), on and off a grid; a timetable with one window covering everything equals its value as a constant; every new field at 0 equals today's broker; `scale = 1` equals no scale, `scale = 2` equals hand-doubled series.
- **Invariants** (§3.7) on every run, plus `final equity = capital + Σ trade P&L + open mark` and `res.costs()`'s parts summing to the account's total costs exactly (in `Fraction`).
- **Hand cases,** values written out, both engines: a percent slippage on a gap open; on a negative price; on a grid where `x` sits a few ulps over a tick (snapped, not a tick more); a series invalid for three bars then valid; an entry at the first bar with no valid value yet; a resting limit placed with one spread value and filled ten bars later with another; a bar without prices between decision and fill (the latch doesn't move); a timetable at 09:30 on the day after a DST change, and at a window crossing midnight on a Sunday FX open; D6 on a trailing stop, a stop entry gapped through, a liquidation, and not on a target; §3.5's table row by row for a buy and a sell, on and off a grid, including a limit the mid touches and the ask doesn't; 0026's `delay` with a cost series that changes during the delay.
- **Replay** (0014 §6): the naive matcher learns D7's offset and reproduces the trade list from intents, bars and the cost columns.
- **Planted bugs,** each caught and reverted, in both engines: the series read at the fill bar (lookahead); the latch updated on a bar without prices; an invalid value latched as 0; the percent of the fill price after costs; the percent of the signed price; per-component tick rounding; rounding down; the snap skipped; the timetable looked up in UTC instead of local time; DST off by an hour; the bar's end used instead of its start; D6 charged on a target; D6 not charged on a gap; under D7 a limit charged slippage; `h` added for a sell instead of subtracted; the scale not applied to series; cost series put in 0026's delay ring; `stop_slippage` charged twice on a stop-limit that filled as a stop.
- **Compatibility** (§7) and **new goldens** per phase, never regenerated, named at merge.
- **Benchmarks:** a bracketed strategy with all fields as series against constants, 1M and 10M bars, both engines, reported in `bench/results.md` (expected small: a few multiplications per fill, not per bar).

## 9. Validation

- **Synthetic, in CI:** a strategy with known fills on hand-built bars, where each row of §3.2 and §3.5 contributes a known amount; a random-walk market with a planted time-of-day spread, where a backtest with the true timetable reproduces the planted costs exactly and a constant at the planted average misstates them by a known amount per window.
- **The bull flag** (phase 2, on the owner's machine with the study's Yahoo bars; nothing is bought). A new folder, `case-studies/costs-over-time/`, imports `case-studies/bull-flag/`'s pattern and study code read-only and reruns the headline pattern on both timeframes with these cost rows: (1) the study's `commission_per_unit=0.01`; (2) `slippage=0.01`, the same cent moving the fill price, so stops, targets and R see it; (3) `slippage_pct=0.2` against the study's `commission_pct=0.2` stand-in; (4) an open-heavy timetable on top of row 2 (09:30–09:45 three cents, 09:45–10:30 two, then one; illustrative numbers, stated as such, until 0031 measures real ones). It reports, per row, the trades and how many fall in each window, the average and median R after costs, the Sharpe with both of the study's intervals, and the change against row 1. The study's median entry is $3.93 with a 4-cent stop (1.0% of price), so a cent is 0.25 R per side there, and a third cent in the opening window would be another 0.25 R on the trades in it: whether that matters depends on how many trades fall there, which this run measures rather than assumes.
- **FX** (when 0031 phase 5 has measured fills on the OANDA practice account): the measured spread by hour becomes a `by_time` timetable through D10's `rec.costs(by="time_of_day")`, and the forex rule is rerun with it and with `quote_triggers=True`, against the constant. This step needs the owner's practice account and happens on the owner's machine, under 0031's rules; nothing here needs a key.

## 10. Phases

Each phase is a PR (or a Python PR then a Rust PR) that leaves main green, takes the next free IR version and the cost bit (phase 1) when it merges, and can ship alone.

1. **Percent costs** (D1, D2, D9; the cost bit with constant fractions only): `slippage_pct`, `half_spread_pct`, both engines, goldens, `res.costs()`. Small, and it lets 0031's bps fit (0031 §10) be fed back.
2. **Series and timetables** (D3, D4, D5, D10): the latch, W0970/W0971, `by_time`, the 0026 scale, 0031's new forms, the bull-flag validation.
3. **Stop and limit fills** (D6, D7): `stop_slippage`, `quote_triggers`, the replay matcher.
4. **Portfolios** (D11): 0015's fills and cost solve; the sweep shortcut taught the bit if sweeps of such programs prove slow.

## 11. Out of scope

- **Bid and ask bars as separate inputs** (D7b), and trading from bid-only or ask-only bars: give mid bars and a spread.
- **A cost from the fill bar's own data** (its range, its spread column), as a backtest-only bound like 0021's `open_from="fill_bar"`: possible later; this design is about causal costs.
- **Tiered commissions** (volume tiers, per-order minimums and caps, exchange and regulatory fees) and commission as a series (D8).
- **Spread as a function of order size** (an order book model; 0021 §10), and 0021's `k` as a series (0021 D9; it would reuse §3.3's latch).
- **Costs per fill inside a bar by exact time** (needs intrabar data).
- **A timetable per instrument across time zones in one panel** (§5.3).
- **Feeding measured costs back automatically:** 0031 D8's rule stands; a person writes the new `Costs`.

## 12. Questions for the owner

1. **Limit orders and the spread (D7): keep today's rule as the default, with the realistic rule as an option?** Recommended: **yes, off by default.** Turning it on for everyone would change the results of every strategy that uses limits or targets. I'd recommend turning it on for currency strategies and for any new strategy that uses limit orders.
2. **Percent or basis points (D1)?** Recommended: **percent** (`slippage_pct=0.1` means 0.1%), because the fee field already uses percent and mixing the two invites a hundredfold mistake. The docs will show the conversion (1 basis point = 0.01%).
3. **When a cost column has a gap (D4): keep the last good number, or stop opening new trades until the column has a number again?** Recommended: **keep the last good number and report how often**, because that is what a trader would assume, and stopping trades would make a data gap look like a strategy decision. Costs are never treated as zero either way.
4. **The order of the work (§10): percentages first, then changing costs and timetables, then stop and limit fills, then portfolios?** Recommended: **yes.** Percentages are small and immediately useful; timetables are what the bull flag needs most; the portfolio engine needs its own careful work.
5. **The bull-flag check (§9): run it on your machine with the free Yahoo data the study already uses, with illustrative opening-window costs until real ones are measured?** Recommended: **yes, and nothing is bought.** The numbers in the timetable will be labelled as illustrative in the report.
