# Design: costs that change over time — slippage and spreads as series, percent slippage, stop and limit fills (LUC-117)

Status: **Approved** (12 December 2026): the owner accepted every recommended answer, D1–D14, and the recommended answers to §12's questions. Proposed in LUC-117 (12 December 2026) and revised after two rounds of review the same day. **Phase 1 built** (percent slippage and half spread; LUC-133, §13: IR 21, flag bit 8). **Phase 2 built** (series and timetables; LUC-139, §14: IR 23, flag bit 10). It extends the order layer's `Costs` ([0014](0014-order-layer.md)) and fixed-point prices ([0002](0002-fixed-point-prices.md)). It sits beside 0021's price impact ([0021](0021-capacity.md)) and 0022's liquidation fill ([0022](0022-margin.md)). It takes up two items that [0031](0031-fill-reconciliation.md) §10 left for a design of their own: "a proportional slippage field (`Costs(slippage_pct=)`)" and "per-instrument or per-hour `Costs` in the engine". §6 checks it against the approved order layer v2 ([0036](0036-order-layer-v2.md): stop and stop-limit entries, its slots, §3.6's sizing at the decision), paper trading ([0034](0034-paper-trading-and-connectors.md)), sweeps ([0017](0017-parameter-sweeps.md)), timeframes and calendars ([0018](0018-timeframes.md)), fragility ([0026](0026-fragility.md)), account rules ([0037](0037-account-rules.md)) and futures rolls ([0038](0038-futures-rolls.md)). Numbers follow the coordinator's allocation: compile codes **W0245–W0249** and runtime warnings **W0970–W0975**. **IR versions and broker flag-word bits are the next free ones at build**, one bit per feature group (D12).

## Plain-language summary

**The problem.** Every trade costs a little more than the price on the chart. There is the broker's fee. There is the gap between the buying and selling price (the "spread"). And there is "slippage", what you lose because the price moves while your order travels. Today a Weir backtest charges one fixed amount for spread and slippage on every trade, for the whole test: say one cent a share, at 9:31 in the morning and at 2 p.m. alike, on a $2 stock and on a $20 stock alike.

Real markets aren't like that:

- Slippage is much worse in the first minutes after the market opens, and when prices move fast.
- Currency spreads widen several times over around 5 p.m. New York time, overnight, and around big news.
- One cent is 0.5% of a $2 stock but only 0.05% of a $20 one.

So a fixed cost makes a backtest look better than live trading. It flatters most the strategies that trade at the open or in fast markets, which is exactly where the bull-flag strategy trades. The project promises that a backtest behaves like live trading, so costs have to be as realistic as fills already are.

What this design proposes, decision by decision:

1. **Slippage as a percentage (D1, D2).** You can say "slippage is 0.1% of the price" instead of "one cent". The percentage is taken of the price the order fills at before costs: the opening price, or the stop or limit price. When the market jumps past a stop overnight, it is taken of the opening price.
2. **Costs that change over time (D3).** Slippage and the spread can be a column of numbers that changes bar by bar. Examples: "a fifth of the recent average bar size", or "the spread the broker quoted". To make sure Weir never peeks into the future, a trade on a bar always uses the number known at the previous bar's close, which is when the decision was made.
3. **Missing numbers (D4).** If the cost column has a gap, Weir keeps the last good number and reports how often it did, and the longest stretch. You can also set a limit: if the number is older than N bars, no new trades open. A missing cost is never treated as zero, which would make trades look free.
4. **Costs by time of day (D5).** You can write a simple timetable: "between 9:30 and 9:45 New York time slippage is 3 cents, until 10:30 it is 2 cents, the rest of the day 1 cent". Weir knows every bar's start time in advance, so it can use the timetable for the very bar it trades on without peeking. Daylight saving is handled. The timetable is built once for the calendar's whole date range, so a live run never needs to rebuild it.
5. **Stops cost more (D6).** A stop-loss usually fires when the price is running against you, so it often fills worse than an ordinary order. You can add an extra slippage that applies only to orders triggered by a stop: stop-losses, breakout "buy stop" entries and forced liquidations. It doesn't apply to limit orders or profit targets.
6. **Limit orders and stops against the real buying and selling prices (D7).** These are two separate options, both off unless you ask.
   - **Limit orders:** today Weir fills a limit order slightly worse than its own price, which no real limit order does. With this option a limit fills at exactly its price, but only once the price you would actually trade at reaches it, so it fills a little less often.
   - **Stops:** a stop is triggered by the buying or selling price instead of the chart's middle price. It then fires a little sooner and fills without paying the spread a second time.
   - **When to use them:** both are realistic for currencies and crypto, whose charts show the middle price. On stock charts, which show the last traded price, the stop option would make results look too good, so I don't recommend it there.
7. **The broker's fee stays fixed (D8).** Fees are written in your broker contract, so they stay one fixed number (or a percentage), as today.
8. **Prices in whole ticks (D9).** Some markets move in fixed steps (a cent, a quarter point). There the total cost of each fill is rounded up to a whole step once, against you. On a market whose spread is a single step, half the spread rounds up to a whole step on each side. The docs will say so.
9. **The stress test, walk-forward and the cost report keep working (D10, D11).**
   - The "what if costs were twice as high" check doubles changing costs too.
   - Walk-forward testing charges switches between settings with the cost known at that moment.
   - The report that measures real costs from your live trades (design 0031) can suggest a percentage, a time-of-day timetable or an extra stop cost, instead of only one fixed number.
10. **Portfolios later (D11).** Single strategies, and strategies run on many stocks at once, get this first. The portfolio engine follows in a later phase.
11. **Old programs (D12).** Every existing strategy gives exactly the same results as before. Nothing changes unless a strategy uses one of the new options.
12. **Live trading (D13).** The live paper mirror charges exactly the same changing costs as the backtest, so a live run can still be replayed bit for bit. Nothing new is sent to a real broker. If you use the stop option from item 6, Weir first checks that your broker triggers stops the same way, and refuses to start if it doesn't.
13. **Checking it (D14).** On the bull-flag study I'll compare one cent a share, a percentage and a time-of-day timetable. This runs on your machine with the free Yahoo data the study already uses; nothing needs to be bought. The report will say how many trades fall in the expensive first minutes and what that does to the result. The first currency check will use the spreads measured on the OANDA practice account, once design 0031's validation has them.

## 1. Problem

`Costs` (0014, `python/weir/orders.py`) holds five numbers: `commission_pct`, `commission_per_unit`, `commission_per_order`, `slippage` and `half_spread`, plus `slippage_ticks` and `half_spread_ticks` for a tick grid.

- **Where the cost is applied.** The broker folds the last two into one constant, `adv = slippage + half_spread` (param 5 of the `broker` node; `_adverse_cost` in `orders.py`). Every fill moves `adv` against the trader: a buy fills at `raw + adv`, a sell at `raw − adv`. Here `raw` is the open, a level, or the close (`Broker._fill_price`, `_request` and `_close` in `engine_py.py`; `fill_price` in `engine/src/broker.rs`).
- **What else reads it.** The portfolio broker (0015) uses the same constant, and so does walk-forward's default switching cost (`sweep._cost_spec`, 0017 §4.5).
- **0021's impact.** It is added on top, `raw ± (adv + impact)`, and its size depends on the price: `price(raw) · k · sqrt(u/W)`.

Nothing else varies, and a single constant gets three things wrong:

- **It ignores time.**
  - Slippage in a US stock's first minutes (09:30–09:45 New York) is several times the midday figure.
  - FX spreads widen around the 17:00 New York rollover, overnight in Asia for European pairs, and around scheduled news. Crypto spreads widen during liquidation cascades.
  - A constant set at the average undercharges exactly the trades a breakout or open-drive strategy makes. The bull flag (`case-studies/bull-flag/`) trades gappers in their first hours, and its README already warns that "a fast small cap can slip more than 0.2%".
  - The forex bot that started Weir lost its backtest edge to "a spread the backtest ignored" (0031 §1).
- **It ignores price level.**
  - One cent a share is 0.5% of a $2 stock and 0.05% of a $20 stock. Across the bull flag's $2–$20 universe, a per-share constant misprices both ends.
  - The study had to use `commission_pct=0.2` as a stand-in for percentage slippage. That charges the cost as a fee instead of moving the fill price, so the price levels, R and `from_entry` brackets never see it.
  - 0031 §10 fits both a per-unit and a basis-points model to measured fills, and has no field to carry the second one back into a backtest.
- **It treats every fill alike.**
  - A stop fills in a market running through it, while a limit can never fill worse than its own price. Today both pay `adv`: a buy limit at 10.00 fills at `10.00 + adv`, above its own limit, and a stop pays the same cost as a calm open.
  - 0014 phase 5 chose "slippage applies to limit fills too, as it already did to targets" to be conservative. It is conservative, but it isn't what a broker does, and 0031's report would measure it as negative slippage on every limit.

**Goal:** costs that can depend on price, on time and on the kind of fill, with every guarantee kept and tested:

- **no lookahead:** a cost used on bar *t* is known before bar *t* opens;
- **backtest == live bit for bit;**
- **Rust == Python bit for bit;**
- **no allocation or panic on the tick path** (0006 D6);
- **old programs keep their IR text, fingerprint, outputs and goldens** (0006 D2, 0022 D14).

Every feature is opt-in.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | Percent slippage and spread | **`Costs(slippage_pct=, half_spread_pct=)`, in percent like `commission_pct`** (0.1 means 0.1%). Each is a fraction of the fill's raw price (D2), per unit, per fill, **added to** the absolute `slippage` and `half_spread`. Both may be given at once (a fixed tick plus a percentage is a common broker model). A constant must be finite, ≥ 0 and < 100 (W0245). A value that looks like a fraction typed as a percent is flagged: a positive constant below 0.001 (a tenth of a basis point) warns W0248 at compile time, and a series all of whose valid values are positive and below it warns W0974 at runtime. | (a) **Basis points** (`slippage_bps=`): this is what 0031's report prints. But `Costs` already speaks percent (`commission_pct`, `liquidation_fee_pct`), and two units in one dataclass invite a 100× mistake. The docs give the conversion. (b) **A fraction**, like 0021's `k` and 0022's rates: the same objection, inside `Costs`. (c) **Replace the absolute fields:** a tick-based spread (FX pips, futures ticks) really is absolute. |
| D2 | Which price a percentage applies to | **The fill's raw price, before any cost or impact, in absolute value.** That is: the open for a market fill, and for a gap through a stop or limit; the level for a stop or limit filled inside the bar; the close for a market-on-close; 0026's worst price under `worst_fill`; 0022's level `L` for a liquidation. It is `|price(raw)|` because a price can be negative (WTI in April 2020), and the absolute value keeps a percentage a cost. 0021's impact already uses `price(raw)`, so both are computed from one number. | (a) **The decision close:** known when the order is decided, so an intent could carry an exact cost. But it is wrong on a gap (a stock that opens 30% higher costs 30% more to trade), and for a resting order decided bars ago. (b) **The fill price after costs:** circular (`a = f · (raw + a)`), and its solution differs from D2 only in the second order. (c) **The signed price:** it pays the trader to trade a negative-priced contract. |
| D3 | Costs as series, and when they are read | **`slippage`, `half_spread`, `slippage_pct`, `half_spread_pct` and D6's two fields each accept a series as well as a constant.**<br><br>The broker reads each series at every close it steps (a bar with prices) and latches it. Every fill on the next bar with prices uses the latched value, whatever its kind: a market fill at the open, a resting limit or stop, a bracket, a market-on-close, a reversal's two legs, 0021's carried rest, 0022's liquidation, 0038's roll legs. So a fill on bar *t* uses only what was known at *t − 1*'s close, which is 0014's decision time.<br><br>A constant stays a param, so a strategy with constant costs doesn't change (D12). A series is per lane, so a panel strategy gets per-instrument costs for free.<br><br>**Types:** an absolute field takes a `Price` series, and a percent field a `Ratio` series in percent (W0245 otherwise). A ticked `Price` series arrives in tick counts and is converted as §3.2 states. | (a) **The fill bar's own value:** a cost built from bar *t*'s range, or from a spread column summarising bar *t*, would be read before bar *t* happened. That is lookahead. It could come later as a backtest-only bound, as 0021's `open_from="fill_bar"` is (§11). (b) **Freeze the value with the order at its decision** (as `pend_stop` is): a limit resting for 20 bars would fill at a 20-bar-old spread, and brackets have no single decision. The latest known value is both causal and current. (c) **A column the user promises is known at the bar's open:** the compiler can't check that promise. Costs known from the clock get D5 instead, which the compiler can check. |
| D4 | NaN and invalid values | **The last valid value, plus a staleness report and an optional age limit.**<br><br>A series value that is NaN, negative or infinite is invalid, and so is a percent value ≥ 100. When one arrives, the latch keeps its last valid value. **W0970** reports, once per backtest, the number of bars held, the first one and the longest run held. **Warm-up NaNs before a field's first valid value don't count as held:** W0971 covers them. Without this, every `rolling_*` cost would warn on every backtest.<br><br>**No entry is placed until every series field has had a valid value** (W0971). Exits always fill: a position only exists after an entry, and the entry needed a valid value.<br><br>**`Costs(max_age=n)`** (bars, optional, no default) refuses new entries while any latched value is older than `n` bars, counted as **W0972**. Exits still fill, at the held value. | (a) **Treat invalid as 0:** a gap in a spread feed would make trades free, the most flattering possible error. (b) **Refuse every fill while invalid:** a data gap could trap a position with its stop disarmed. (c) **Fall back to a constant the user gives:** a second number to calibrate. The last valid value is the best estimate available, and it is what a live trader would assume. |
| D5 | Costs by time of day | **`by_time(windows, default, *, tz=None, calendar=None, bar=None)` is a value any cost field accepts.**<br><br>**Windows.** `windows` is a list of `("HH:MM", "HH:MM", value)` in the instrument's local time: a calendar's zone (0018 D3), or `tz=`. A window can be limited to some weekdays, can cross midnight, and may not overlap another (W0246).<br><br>**Lookup.** Every fill is looked up at **its bar's start time**, which is known before the bar opens: a row's timestamp is its bar's start (0003). That lets a timetable price bar *t*'s own fills without lookahead. The one exception is a market-on-close when `bar=` is given: it is looked up at the bar's end (§3.4).<br><br>**Compiled like 0018's calendar tables, over the calendar's stated range.** That is an exchange calendar's own range, or `Calendar`'s 1970–2099. A `tz=`-only timetable gets the same fixed default range, 1970–2099. Python resolves time zones and DST into a table of UTC bounds, stored in the program and covered by the fingerprint. Both engines stay timezone-free (0003 D3), Rust runs it, and nothing depends on the data. Live never rebuilds the table, so `backtest(live.log)` and 0034 §3.6's fingerprint check hold. A row outside the range is the error 0018 D10 defines: past the end, the program must be saved again with a newer calendar, which is a new program.<br><br>**Mixing.** A field holds one of a constant, a series or a timetable. Different fields can mix, for example a timetable `slippage` with a series `half_spread_pct`.<br><br>**W0973** warns once at runtime when no row's start falls in any window. That catches daily bars stamped at midnight (the same check W0244 makes for `session_close`). Close-stamped intraday bars still match a window, one bar late, so no warning can catch them; the docs point to 0018 §3.6, which says to shift them to their start. | (a) **Only series (D3):** to price the open, a user would have to compute "the *next* bar is the open" at the previous close. That needs the next bar's time, and across weekends and holidays it is a calendar lookup they would rebuild by hand. (b) **Multipliers on the base cost** (`by_time` × `slippage`): once a field takes a timetable, this adds no expressive power, only one more rule to explain. (c) **The bar's end time for every fill:** on a 24-hour market, a 1-hour bar starting at 09:00 would be priced as 10:00. The start is the only time known before the bar for every fill type, and 0018 uses it for straddling bars (a row belongs to the bucket of its start). On short bars the difference is small, and the docs say so. |
| D6 | Stop fills | **Opt-in `Costs(stop_slippage=, stop_slippage_pct=, stop_slippage_ticks=)`**, charged in addition on fills triggered by a stop level. `stop_slippage` and `stop_slippage_pct` take a constant, a series or a timetable; `stop_slippage_ticks` an integer constant. That covers: bracket stops, whatever moved them (`trail`, `Breakeven(moves="stop")`, 0036); stop entries, and stop-limits filling as stops (0036 D1, D2; a triggered stop-limit filling as a limit is a limit); and 0022's liquidations. On a gap the fill is at the open, plus this extra. Default 0.<br><br>Not charged on: market fills (0021's carried rest included), limits, targets, market-on-close, 0037's forced flatten, or 0038's roll legs. Under 0026's `worst_fill` it is not charged either, because the worst price is already the bound on a fast market's stop. | (a) **One slippage for all fills** (today): a stop in a fast market costs the same as a calm open. (b) **A multiplier on slippage for stops:** it can't express a fixed tick of extra slippage, and it would multiply a timetable that may already be wide. (c) **Charge it on 0037's forced flatten too:** that is a market order at the next opportunity, not a stop, and 0037 decides its own fill. |
| D7 | Quote-side fills, in two separate options | **(a) `Costs(limit_fills="quote")`:** a buy limit fills when the ask (`mid + h`) reaches it, and a sell limit when the bid (`mid − h`) does. **It fills at its level, with no spread or slippage**, since a limit never fills worse than its price. A gap through it fills at the open's quote.<br><br>**(b) `Costs(stop_triggers="quote")`:** a buy stop triggers when the ask reaches it, a sell stop when the bid does. It fills at its level plus slippage (and D6), without the half spread, because the trigger already used it. A gap through it fills at the open's quote plus slippage.<br><br>Here `h` is the fill bar's half spread from D3 and D5. Exact rules are in §3.5.<br><br>**Both default to `"mid"`, today's rule.** **The bars are assumed to be mid prices.** Both options are recommended **only for FX and crypto mid bars**:<br>- On stock bars of last trades, (b) is optimistic per fill. A US stock stop usually triggers on the last trade and then fills at the ask, so (b) saves a half spread a real stop pays.<br>- Bid bars (MT4 and many FX feeds) aren't mid bars. They need a conversion first (`bid + h`), which the docs show (§11).<br><br>Under 0021's capacity, (a) is refused for now (W0247): impact would push a limit fill past its level, and queue position for limits is 0021 §10's open question. | (a) **One switch for both:** the stop rule is right only on quote-based bars, while the limit rule is a fair improvement more widely. Separate switches let a user take one without the other. (b) **On by default:** it changes every limit and target fill of every existing strategy. (c) **Bid and ask bars as inputs** (two OHLC sets): the most faithful, and what OANDA offers, but it doubles the broker's price args and the replay matcher. A per-bar `h` from D3 or D5 captures most of the effect (§11). (d) **Keep today's rule only:** a limit filling above its own price is a fill no broker gives, and for an FX scalper with targets a few pips away it is the whole result. |
| D8 | Commission | **Unchanged: constants only** (0014's three rates). Commission is contractual, not a market condition, and 0031 D8 keeps it out of the measured estimates for the same reason. | **Commission as a series:** no use case that isn't better served by a constant per instrument. Tiered schedules (volume tiers, minimums, caps) are a different model (§11). |
| D9 | Rounding on a tick grid | **Under any cost bit, a fill's whole float part is summed and rounded up once to whole ticks, after 0002 §4.4's snap:** `n = level_to_ticks(x, p, q, up=True)`. The float part means the series, the timetables, the percentages, off-grid constants and 0021's impact. Constant whole ticks (`slippage_ticks`, `half_spread_ticks`, `stop_slippage_ticks`, and on-grid constants) are added as integers.<br><br>**The precedent for rounding a cost against the trader is 0021's impact.** 0002 D7 is about levels: it rounds them in the direction the price must move to reach them, and it says fills need no rounding. Costs are a new thing to round, and they round as impact does.<br><br>**W0405 is relaxed for absolute constants under the cost bits.** `half_spread=0.005` on a 0.01 grid is accepted and joins the float part, so it is treated like a constant series of 0.005. Today it is refused, and no program that compiles today changes.<br><br>Two consequences are documented:<br>- A half-tick spread costs a full tick per side, unless it shares a round-up with slippage. On a one-tick market such as ES, half a tick of spread plus half a tick of slippage is one tick; the spread alone is also one tick.<br>- Under D7 the trigger offset `h` is not a cost. It is rounded up on its own when the trigger is tested (§3.5).<br><br>`res.costs()` reports the round-up as its own line, `rounding`, so the unrounded parts and the rounding add up exactly. | (a) **Round each component separately:** four round-ups per fill on a coarse grid (a quarter-point future) charge up to three extra ticks for nothing. (b) **Round to nearest:** half of all costs would round in the trader's favour, against 0021's precedent. (c) **Require series to be ticked:** a percentage of a ticked price is rarely on the grid. The user would have to round it, in a way the engine can't check. |
| D10 | Fragility stresses and the cost report | **Fragility (0026).**<br>- **D5's list is amended:** `costs_x2` and `costs_x3` also multiply the **constant values** of `slippage_pct`, `half_spread_pct`, `stop_slippage`, `stop_slippage_pct` and `stop_slippage_ticks`, by rebuilding `Costs` as today. A field holding a series or a timetable is not rebuilt (multiplying a series on rebuild would add rule nodes, which 0026 D3 forbids); the next point scales it. Under D7, `h` grows with the half-spread fields, so the stress also changes which limits fill and which stops trigger, and the report says so.<br>- **Series and timetables are scaled by one param, `scale`,** in the series block. 0026 D3 forbids touching rule nodes, so the stressed program's rule nodes stay the baseline's and only the broker line differs. `scale` multiplies series and timetable values only, never constants, so no field is scaled twice.<br>- A stress that would scale a constant percent to ≥ 100 isn't run (W0923). Scaled series values aren't checked again.<br>- With D7(b), 0026's automatic `worst_fill` row becomes "not run" (W0923), because both change how stops fill.<br><br>**The cost report (0031).** `rec.costs()` gains `form="pct"`, `by="time_of_day"` and `by="kind"` (stop against market fills, to calibrate D6). They return a `ProposedCosts` with `slippage_pct=`, a `by_time(...)` timetable or `stop_slippage=`, under 0031's own rules: D7's session bootstrap per group, D8's minimums per group, rounding up, and never written into a strategy silently. | (a) **A multiplier node on each series in the compiler:** it breaks 0026 D3's "rule nodes node for node". (b) **Leave 0031 alone:** its report already measures by instrument and by time of day. Without a field to carry the answer, the user can't act on it. |
| D11 | Scope: which brokers, and walk-forward | **`@strategy`, single instrument and panels with sleeves, come in phases 1–3. `@portfolio` comes in phase 4.** There, 0015's rebalance fills take the same latched costs. Its cost solve (0015 D5) prices a percentage at the decision close, since the fill's open isn't known yet. 0015 D15's buffer and its shortfall rule absorb the difference, as 0021 D11 does for impact. Until then, a portfolio with a new cost field is refused (W0247).<br><br>**Walk-forward's default switching cost** (`switch_cost="holdings"`, `sweep._cost_spec` and `_Holdings`, 0017 §4.5) **prices the switch with the cost known at the boundary close.** Under the series bit the broker outputs the latched values (§4), and `_Holdings` reads them, and the timetable, on the next period's first row: the value latched there is the one read at the boundary close, and that bar is when the switch would trade. A percentage is of the boundary close, the price 0017 already uses. A switch is a market fill, so D6 and D7 don't apply. | (a) **Portfolios now:** the cost solve is specified to the bit (0015 §5.3). A price-dependent cost in it needs its own proof that the iteration still contracts. (b) **Refuse the holdings switch cost for these programs** (this document's first draft): `walk_forward()` would fail by default for every program with the bit. (c) **Ignore the new fields in the switch:** walk-forward would charge switches at costs the strategy doesn't pay. |
| D12 | IR and compatibility | **One broker flag bit per feature group, each the next free at build, with its params, args and outputs in bit order** (0022 §5.1), as 0036 does:<br>- **percent costs** (phase 1: D1's constants);<br>- **cost series** (phase 2: D3–D5's series, timetables and `max_age`, and the `scale` param);<br>- **fill-kind costs** (phase 3: D6, D7).<br><br>A bit is set only when a strategy uses its group. Today's constant `slippage` and `half_spread` stay in `adv` (param 5) and set no bit.<br><br>Some changes happen only behind a bit, which no old program sets: D7 splits the constant half spread out of `adv`; D9 moves off-grid constants into the float part; `expected_fills` gain `adverse`.<br><br>Each phase takes the next free IR version when it merges, written only for programs that use it. Old programs keep their IR text, fingerprint, outputs, goldens and snapshots, and a compatibility fixture proves it (0036 §7's method). **W0245–W0247 judge only the new fields.** Today's `Costs(slippage=-x)` is accepted and keeps meaning what it means. | (a) **One bit that grows across phases:** a program written at phase 2 would carry the same bit as one written at phase 1 with a different layout, so a reader couldn't tell which block it has. (b) **A new cost node feeding the broker:** a fill's cost depends on its raw price and its kind, which only the broker knows, so the node could compute only half of it. |
| D13 | Live | **The paper mirror stays a mirror** (0014 D2). The live broker reads the same series and timetable, so `backtest(live.log)` reproduces every expected fill bit for bit, and the latched values are broker state in the snapshot. Intents are unchanged, because a cost is not an order. Under any cost bit, `expected_fills` gain `adverse`, the fill's adverse move per unit, so 0031 reads the modelled cost per fill directly.<br><br>**A real-broker run (0034) sends nothing new, with one start-up check:** with `stop_triggers="quote"`, the connector must declare a stop-trigger basis of `"quote"` (0034 §3.6's capabilities list gains `stop_trigger_basis`: quote, last or mid). A run is refused at the start if the venue triggers otherwise. IBKR's US stocks trigger on the last trade; OANDA's basis is set per order, and the connector sets it. `limit_fills="quote"` needs no check, because real limits fill at their price. | (a) **No check:** a live account would trigger stops on another basis than the model, and 0031 would show the difference as unexplained slippage on every stop. (b) **Read the live spread from the venue into the model:** the model would follow the venue, and replay would break (0031 D1, 0034 D8). The user can record quotes and feed them in as a series on the *next* run. |
| D14 | Validation | **The bull flag, in a new folder that reads the study read-only** (as 0021 §7 and 0036 §9 do), **on the owner's machine with the study's Yahoo bars** (§9). It runs the headline variants with four cost rows: today's 1c/share commission; `slippage=0.01`; `slippage_pct=0.2` against the study's `commission_pct=0.2` stand-in; and an open-heavy `by_time` timetable. It reports how many trades fall in each window, and what each row does to the average R and to the Sharpe with its interval.<br><br>**A synthetic case with known answers runs in CI.** The FX check uses 0031 phase 5's measured spreads by hour, when they exist. Nothing is bought. | **Change the bull-flag study or its shadow run:** its files are hashed, and its pre-registered rules can't change mid-run (0036 §7). |

## 3. Semantics

### 3.1 Terms

For one fill:

- `side` is +1 for a buy and −1 for a sell.
- `raw` is the price before costs (D2).
- `kind` is one of market, limit, stop, close (market-on-close), liquidation, roll.
- On a grid, `raw` is in ticks and `price(raw) = raw · p / q` (0002).

The cost terms, after latching (D3) or lookup (D5). Each is 0 when absent:

| Symbol | Field | Units |
|---|---|---|
| `adv` | param 5: today's constant `slippage + half_spread`, whole ticks on a grid. It can be negative today, and stays as it is. **Under the fill-kind bit it holds only the constant slippage.** | price or ticks |
| `adv_h` | under the fill-kind bit, the constant half spread split out of `adv` (a param of that block); 0 otherwise. So `adv + adv_h` is always today's constant total. | price or ticks |
| `A_s`, `A_h` | under a cost bit, on a grid: the off-grid constant slippage and constant half spread that D9 moves out of `adv` and `adv_h` (kept apart, so D7 can tell them apart). As built (§13), they are the percent block's last two params, and that block is set whenever they are present, under any cost bit | price |
| `S`, `H` | `slippage`, `half_spread` given as a series or timetable | price |
| `fs_c`, `fh_c`, `fx_c` | the constant `slippage_pct`, `half_spread_pct`, `stop_slippage_pct`, divided by 100 in Python and stored (as `commission_pct / 100` is today) | fraction |
| `fs_s`, `fh_s`, `fx_s` | the same fields as a series or timetable, divided by 100 in the broker (`v / 100.0`, the same correctly rounded operation) | fraction |
| `X_c`, `Xt` | a constant `stop_slippage` as a price (off a grid, or off-grid on one), and as whole ticks (`stop_slippage_ticks`, or an on-grid constant) | price, ticks |
| `X_s` | `stop_slippage` given as a series or timetable | price |
| `k` | the series block's `scale` (D10): 1 unless a fragility stress sets it. It multiplies **only** `S`, `H`, `X_s`, `fs_s`, `fh_s` and `fx_s`. | — |

### 3.2 The adverse move of one fill

The broker computes `a`, the adverse move per unit. Off a grid, in exactly this order:

```
r    = abs(price(raw))
fsum = (fs_c + fh_c) + k · (fs_s + fh_s)
a    = ((adv + adv_h) + k · (S + H)) + r · fsum
if kind in (stop, liquidation) and not worst_fill:          # D6
    fx = fx_c + k · fx_s
    a  = (a + (X_c + k · X_s)) + r · fx
fill = raw + side · (a + impact)                            # 0021 unchanged off a grid
```

Every operation is `+ − · /` or `abs` on `f64`, correctly rounded, so Rust and Python give the same result. Without the fill-kind bit `adv_h = 0`, and `adv + 0` is `adv` exactly, so the formula is today's. With it, `adv + adv_h` puts the constant half spread back for every fill that isn't a D7 quote-side fill (markets, closes, stops in mid mode, D6-only programs), so splitting it out changes no fill price.

**On a grid** (D9), everything that isn't whole ticks is summed as a float, and the sum is rounded up once:

```
x  = ((A_s + A_h) + k · (S + H)) + |price(raw)| · fsum
x  = (x + (X_c + k · X_s)) + |price(raw)| · fx              # stop and liquidation fills (D6)
x  = x + impact_price                                        # with 0021's capacity: impact joins the float part
n  = level_to_ticks(x, p, q, up=True)  if x > 0 else 0
a  = (adv + adv_h) + Xt·[stop] + n                           # integers, checked against ±2^53 (fill_price's check)
fill = raw + side · a
```

Here `impact_price = price(raw) · (k_impact · sqrt(u/W))` is 0021's impact before rounding. Without any cost bit, 0021 keeps its own round-up, so an old program doesn't change. With a cost bit the rounding is truly once per fill, and `res.costs()` reports it as one line (D9).

**Ticked series.** A `Price` series with a tick type reaches the broker in tick counts (0002 §4.3; the broker's level mode 1, against mode 3 for float prices). A param per series field, `unit` (0 for price, 1 for ticks), set by the compiler from the series' type, tells the broker which it has. A tick-count value `v` joins `x` as `price(v)`. An integral count therefore snaps back to exactly itself, and a fractional one, such as `0.2 * rolling_mean(high - low, 20)` on ticked OHLC, rounds up with everything else. A float `Price` series joins `x` as it is.

**Signs.** Every new term is ≥ 0 (D1, D4), so `a ≥ adv + adv_h`. Today's `adv` itself may be negative and is left alone (D12).

**A constant series equals the constant.** A series that holds `c` everywhere gives the same bits as `slippage=c`:

- Off a grid, the constant gives `a = c`, and the series gives `a = (0 + 1 · (c + 0)) + r · 0 = c`, with every step exact.
- On a grid, an on-grid `c` snaps to the same whole ticks.

That is a test (§8). It lets a user moving from a constant to a series check that nothing else moved.

**Sizing** reads the same `a` for the order's own kind:

- 0014's `_request` prices an entry at `raw ± a`.
- 0036 §3.6's decision sizing prices it at `P ± a(P, kind)`, with `P` the close or the order's level, and the latched values just read at this close.
  - A stop entry includes D6's extra.
  - A D7(a) limit entry has `a = 0`.
  - A timetable is read at the decision bar's start. The next bar's start isn't known at the close, and this value is used only for sizing: the fill pays its own cost.
- `risk(x)` still sizes from the entry's distance to the stop, **excluding the exit's costs**, including D6's extra. A stop-out therefore loses more than `x` by the exit's slippage, as it does today by `adv`, and the docs say so.

**Commission** is unchanged: 0014's rates on the fill price after `a`.

### 3.3 Latching (D3, D4)

The broker keeps three things per series field (at most six fields): `latched` (initially NaN), a flag `seen`, and `age` (bars since the last valid value). On each bar with prices, after all of the bar's fills, at the start of the placement half (0036 §3.1 step 5; the same point in an unsplit broker's `step`):

```
v = this close's series value
if v is finite and v >= 0 and (field is absolute or v < 100):
    latched = v; seen = true; age = 0
elif seen:
    age += 1; count W0970 (bars held, first bar, longest run)
else:
    pass                      # warm-up: W0971 counts the entries it blocks, W0970 doesn't count it
```

- Every fill on the next bar with prices reads `latched`.
- An entry request is refused when any series field has `seen = false` (W0971), or has `age > max_age` (W0972). Exits always fill.
- A resting entry placed earlier, while every value was fresh, doesn't fill on a bar whose latched value is older than `max_age`: it keeps resting, its expiry keeps counting, and the bar counts in W0972. It can fill again once a valid value has latched. This is how the owner's answer to §12 Q3 ("no new trades if the cost is more than N bars old") is read: a resting entry is a trade that hasn't happened yet.
- A bar without prices is skipped as today: no fills, and neither the latch nor `age` moves. The value at a row the instrument didn't trade describes a market the strategy couldn't trade either; it is the same rule as 0036 D3's expiry counter.
- **Market-on-close.** It fills at bar *t*'s close and uses the value latched at *t − 1*, like every fill on bar *t*. Bar *t*'s own value is read at that close, after the fill.
- **Delay.** Under 0026's `delay` (bit 6), cost series are **not** put in the delay ring. They describe the market, not an order, so a delayed order fills at the latest known cost.
- **The split broker** (0036 phase 4): the series args belong to the `broker` node, whose placement half latches them. A cost series may therefore read `trade`; it reaches the fills of *t + 1*, never of *t*. A timetable's `t` belongs to the `trade` node, whose fill half looks it up. It is a fill-phase argument that depends on nothing decided at *t*'s close.

The latches, flags and ages are written in the broker's state, saved in snapshots and checked on load: a latch is finite and ≥ 0, or NaN with `seen = false`; flags are 0 or 1; ages are in range.

### 3.4 Timetables (D5)

**Compilation.** `by_time(windows, default, tz=, calendar=, bar=)` compiles to a weekly pattern and the zone's offsets: the windows as parts of one week in local time, sorted and non-overlapping, with `default` filling the gaps, and the zone's UTC offset over the calendar's stated range (1970–2099 for `tz=` alone), one line per change. Identical inputs give identical text and fingerprint. (As built; the first draft said 0018's calendar table, see §14.)

**Lookup.** The broker looks up the fill bar's start `t`: the offset in force at `t`, then the local position in the week, then the part that holds it, each by binary search. `t` is the timestamp argument, which the broker already takes under 0022's financing bit and gains under the series bit when a timetable is used. A row outside the range is 0018 D10's error: a backtest raises naming the row, and live returns a `TickError` before touching state.

**Market-on-close.** With `bar=` given, a market-on-close is looked up at the last instant of its bar, `t + bar − 1 µs`. It fills at the end of the bar, and the bar's end is fixed by its start, so this is still known in advance. Without `bar=` it uses the start, as every other fill does, and the docs say so.

**Local-time rules.**

- Windows are `[start, end)` in local time.
- A window that doesn't exist on a DST day (02:30 on the spring-forward night) shrinks to the instants that do exist.
- A repeated hour belongs to the window its local time names, on both passes.
- Weekday filters use the local date of the window's start.

A timetable value is valid by construction (W0246 checks it at compile time), so it never latches and never warns.

**What real timestamps do to it.**

- An intrabar fill's exact time isn't known, so the bar's start is used. On the 1- and 5-minute bars the bull flag uses, that is off by at most one bar.
- Bars stamped at their close are one bar late against every window. 0018 §3.6 says to shift them to their start.
- Irregular bars (range or volume bars) stamped at their close carry information in their end time, which is lookahead. They must be stamped at their start.
- Daily bars stamped at midnight always get the window that contains midnight, usually `default`. W0973 catches a timetable that never matches any row.

### 3.5 Quote-side fills (D7)

Take a fill bar with OHLC `o, hb, l, c` (mid prices). Under D7 the half spread splits into two roles:

- **The trigger offset** at a price `y`: off a grid `h(y) = (adv_h + k · H) + |price(y)| · (fh_c + k · fh_s)`; on a grid `h(y) = level_to_ticks(((price(adv_h) + A_h) + k · H) + |price(y)| · (fh_c + k · fh_s), p, q, up=True)`, rounded up once, on its own, as a trigger offset rather than a cost (D9). `adv_h` and `A_h` are the constant half spread (§3.1).
- **The fill's adverse move:** as in §3.2, with the half-spread terms counted only where the table below says so.

`s` is the slippage part of §3.2: the same formula with the half-spread terms (`adv_h`, `A_h`, `H`, `fh_c`, `fh_s`) set to 0, including D6 for stops. A row that charges `h(o) + s` sums both as floats and rounds once. For a buy:

| Order | Condition on the bar | Fill (one round-up of the adverse move per fill on a grid) |
|---|---|---|
| market at the open | — | `o + a`: today's price, half spread and slippage at the open |
| buy limit `L`, D7(a) | `o + h(o) ≤ L` | `o + h(o)`: the ask at the open, a gap through the limit, at or better than `L` |
| | `l + h(L) ≤ L < o + h(o)` | `L` exactly, with no spread, slippage or impact (capacity is refused, W0247) |
| | `l + h(L) > L` | nothing |
| buy stop `S`, D7(b): an entry, or a short's bracket stop | `o + h(o) ≥ S` | `o + [h(o) + s]`: a gap, at the open's ask plus slippage, rounded once |
| | `hb + h(S) ≥ S > o + h(o)` | `S + s`, no spread |
| | `hb + h(S) < S` | nothing |
| buy stop-limit `S ≤ L` (0036 D2), with (b) | `o + h(o) > L` | triggered: becomes the limit at `L`, filled by (a)'s rows if (a) is on, else by 0036's |
| | `S ≤ o + h(o) ≤ L` | `min(o + [h(o) + s], L)`: **capped at `L`**, so a stop-limit never pays more than its limit |
| | `hb + h(S) ≥ S > o + h(o)` | `min(S + s, L)` |
| market-on-close | — | `c + a` |

- **A sell is the mirror image:** bid `mid − h`, comparisons reversed, the cap a floor.
- **A long's brackets.** Its target is a sell limit: it needs the bid `hb − h(T) ≥ T` and fills at `T` exactly. Its stop is a sell stop: it triggers when `l − h(S) ≤ S` and fills at `S − s`.
- **The path order.** 0036 §3.4's polyline (open → E1 → E2 → close) follows the mid. Shifting a whole bar by a constant doesn't change which extreme comes first, and `h` differs between levels only through its percentage part, so the order of the polyline's points is the mid's. `tv_exit_fill`'s tie rule carries over.
- **Liquidation.** 0022's level keeps its own rule: it is checked on the mid's adverse extreme and filled with `a` as today, because it models the venue's mark price, not the trader's quote.
- **Changes against today.** A buy limit that the mid touches but the ask doesn't (`l ≤ L < l + h`) no longer fills, and one that does fill fills at `L` instead of `L + adv`. A stop triggers when the mid is `h` away from it, and fills at `S + s` instead of `S + adv`. Overall, a limit-heavy strategy fills less often and better, and a stop-heavy one a little sooner and slightly cheaper. The cheaper stop fill is right only where stops really trigger on the quote (D7, D13).

### 3.6 Causality

Every value a fill on bar *t* reads is one of:

- a latched series value from a close at or before *t − 1* (§3.3);
- a timetable value at bar *t*'s start (or its end, for a market-on-close with `bar=`), a function of the clock alone, compiled before the run (§3.4);
- constants.

W0106 and 0036 D12 are untouched. The existing causality test covers it: change any input after *t*, and nothing at or before *t* changes. A stronger hand case pins the point that matters here: changing a cost series at row *t* changes no fill on rows ≤ *t*.

### 3.7 Invariants

On every run, with today's `adv ≥ 0`:

- `side · (fill − raw) ≥ 0` for every fill (a D7(a) limit's fill is its raw level, and the open's quote on a gap).
- With D7(a), a buy limit never fills above its level and a sell limit never below it.
- A stop-limit's raw price never passes its limit. With both D7 options on, its fill doesn't either. With D7(a) off, a stop-limit that has become a limit fills by 0036's rule, at `L` plus its adverse move, as limits do today.
- A latched value is always one the series held at an earlier close with prices.
- No entry is placed before every series field has a valid value, or while a value is older than `max_age`.
- `a` with every new field at 0 is today's `adv`, bit for bit.

## 4. API

```python
from weir import strategy, Orders, Costs, Price, Ratio, Volume, by_time, rolling_mean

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

# FX on mid bars: a recorded spread column, read at each close for the next bar's fills (D3),
# the rollover widening (D5), and both quote-side options (D7)
fx_costs = Costs(half_spread=spread_col / 2,
                 slippage=by_time([("16:55", "18:05", 0.0004)], default=0.00005, calendar="FX"),
                 limit_fills="quote", stop_triggers="quote", max_age=12)

# Volatility-scaled slippage: a fifth of the recent average bar range, known at the decision close
# (on ticked OHLC this series is in ticks; §3.2 converts it)
vol_costs = Costs(slippage=0.2 * rolling_mean(high - low, 20))
```

| Field | Accepts | Meaning |
|---|---|---|
| `slippage`, `half_spread` | constant, `Price` series, `by_time` | D3, D5. A constant on the grid (or off a grid) stays in `adv`, as today. |
| `slippage_ticks`, `half_spread_ticks` | integer constant | today's, unchanged |
| `slippage_pct`, `half_spread_pct` | constant, `Ratio` series (percent), `by_time` | D1 |
| `stop_slippage`, `stop_slippage_pct`, `stop_slippage_ticks` | as above; `_ticks` an integer | D6 |
| `limit_fills`, `stop_triggers` | `"mid"` (default) or `"quote"` | D7 (a), (b) |
| `max_age` | positive integer, bars, or None | D4 |
| `commission_*` | constants | unchanged (D8) |

**`by_time`.** `by_time(windows, default, *, tz=None, calendar=None, bar=None)`:

- `windows` is a list of `(start, end, value)` with `"HH:MM"` local times (`end < start` crosses midnight), or `(start, end, value, weekdays)`.
- Give one of `tz` (a 24/7 market, range 1970–2099) or `calendar` (an 0018 calendar, whose zone and range it uses).
- `bar` prices a market-on-close at its bar's end.
- Values are in the field's units.

`Costs.describe()` prints every field with its kind (constant, series or timetable) for `weir explain`.

**Equality.** `Costs` becomes `@dataclass(frozen=True, eq=False)` with its own `__eq__` and `__hash__` over a canonical key: constants by value, series by their node's fingerprint, timetables by their table text. No `Expr.__eq__` is called, which would return an `Expr` whose truth value raises W0304. A `Costs` of constants compares and hashes exactly as today.

**Results.**

- Under a cost bit, `res.bars` gains one adverse column per broker slot: `entry_adverse`, and one per exit slot following 0036 D15's count (`exit_adverse`, `exit2_adverse`, `exit3_adverse`, …). Each is the adverse move per unit as charged, in price units, and NaN when its slot is empty.
- Under the series bit, `res.bars` also gains one column per series field with the value latched for this bar's fills (`cost_slippage`, `cost_half_spread`, `cost_slippage_pct`, …). Walk-forward and the replay matcher read these.
- `res.trades` keeps one row per position. The adverse moves per fill go in its fill legs (0036 D14's legs, one per fill), so pyramids and partial exits are covered.
- `res.costs()` (new, in Python) breaks the money paid into commission, slippage, spread, stop extra, impact and `rounding`, by trade and in total. It recomputes §3.2's parts for each fill from the latched-value columns, the timetables, the fill's raw price (by the replay matcher's rules) and its quantity, and takes the slot column as the total. **`rounding` is defined as the exact remainder, the slot's `a` minus the sum of the parts, computed in `Fraction`**, so the parts sum to the account's total costs exactly. *Since 25 December 2026, a futures strategy has one more part, `roll`: what the trade paid to roll (0038's `roll_cost`, both legs together). It was missing from the parts and from `total`.*
- `step.expected_fills` gain `adverse` under a cost bit (D13).

**Codes.** Compile codes W0245–W0247 are errors; W0248 is a warning.

- **W0245:** a new cost field's value is invalid. That is a constant that is negative or non-finite (or ≥ 100 for a percent field), a series of the wrong type, a series or timetable together with the same field's `_ticks`, an unknown `limit_fills` or `stop_triggers` value, or a `max_age` that isn't a positive integer. Today's fields are not judged by it.
- **W0246:** a timetable is invalid: overlapping windows, an unknown zone or calendar, or a value W0245 would refuse.
- **W0247:** a combination refused for now: a new cost field on a `@portfolio` before phase 4, or `limit_fills="quote"` with `capacity=`.
- **W0248:** a constant percent that is positive and below 0.001, which looks like a fraction.
- W0249 is kept.

Runtime warnings:

- **W0970:** invalid series values held at the last valid one: the count, the first bar, and the longest run.
- **W0971:** entries refused because a cost series had no valid value yet.
- **W0972:** entries refused by `max_age`.
- **W0973:** a timetable none of whose windows contains any row's start.
- **W0974:** a percent series all of whose valid values are positive and below 0.001.
- W0975 is kept.

**0020's W0215** gains the absolute cost fields, because an absolute slippage computed from an adjusted price is on the wrong scale (a percent field is a ratio, and is fine). That lands when 0020's W0215 is built; 0020 is approved but not built.

## 5. Engine plan

### 5.1 Python reference (`orders.py`, `engine_py.py`, `ticks.py`, `calendars.py`, `sweep.py`)

- **`orders.py`.**
  - `Costs` gains the fields (§4) and its canonical-key equality. `_adverse_cost` keeps building `adv` from the constant absolute fields exactly as today, so a strategy using none of the new fields builds today's broker line.
  - `Strategy._broker` sets each group's bit and appends its block in bit order:
    - **percent:** params `fs_c`, `fh_c`;
    - **series:** params `scale`, a field mask (series or timetable), a `unit` per series field, the timetable ids, `max_age`; args one per series field in the fixed order `S, H, fs, fh, X, fx`, then `t` when a timetable is used and financing hasn't already added it; outputs the latched-value columns;
    - **fill-kind:** params `fx_c`, `X_c`, `Xt`, `adv_h` (the constant half spread, split out of param 5, which then holds only the constant slippage), `limit_fills`, `stop_triggers`.
  - Under any bit, the per-slot adverse outputs and the params `A_s` and `A_h` (D9's off-grid constants on a grid, slippage and half spread apart). W0245–W0248, `res.costs()`, and `fills()` and `trades_from_bars` reading the new columns.
- **`by_time` and `TimeTable`** in `calendars.py`, compiled with 0018's machinery and run encoding into §3.4's table.
- **`engine_py.Broker`.**
  - One method, `_adverse(raw, kind)`, replaces every read of `self.adv`: in `_request`, `_open`, `_close`, the limit and stop paths, `_impact_price`, and liquidation. Without a bit it returns `self.adv` and leaves 0021's rounding alone, so the unflagged broker is literally today's arithmetic.
  - `_latch()` runs at the start of the placement half.
  - D7 changes the limit and stop trigger tests (§3.5).
  - `_STATE` gains the latches, flags and ages under the series bit.
- **`sweep._Holdings` and `_cost_spec`** read the latched-value columns and the timetable on the next period's first row: that row's latched value is the one read at the boundary close (D11).
- **`diagnostics.py`:** the new codes, with `weir explain` texts.

### 5.2 Rust (`broker.rs`, `calendar.rs`, `ir.rs`, `stream.rs`)

- **`Broker`.**
  - The blocks' params as fixed fields; `latched: [f64; 6]`, `seen: [bool; 6]`, `age: [u32; 6]`.
  - `fn adverse(&self, raw, kind) -> f64` with §3.2's arithmetic, on the tick path through the existing `TickScale::level_to_ticks(x, up=true)` and `fill_price`'s ±2^53 check.
  - Timetables reuse `calendar.rs`'s table type, decoder and forward cursor.
  - No allocation on the tick path (tables are built at load) and no new panic; the module's lints stay.
  - `load` checks the latches, flags and ages.
- **`ir.rs`:** each bit at its IR version (the next free at build). `check_version` refuses a bit below its version. The broker's argument count follows the mask and is checked against the line. The refused-version golden moves up.
- **The split broker** (0036 phase 4): the series args are `broker`'s and `t` is `trade`'s (§3.3). The parser checks it.
- **C ABI:** nothing new beyond the output columns, which `weir.h` and `docs/rust.md` list.

### 5.3 Panels and sleeves

Each lane is its own broker with its own series values, so per-instrument costs need nothing new. A timetable is per program, with one zone; a panel spanning zones uses one strategy per zone, as 0018 already requires for calendars.

## 6. Where this meets other designs

- **0002 (fixed point).** D9 uses §4.4's snap and an upward rounding of costs. That follows 0021's impact, not 0002 D7, which rounds levels by the direction the price must move and leaves fills unrounded. Constant tick fields stay whole ticks.
- **0014 (order layer).** Phase 5's "slippage applies to limit fills too" stays the default, and D7(a) is the opt-in alternative. The replay matcher (0014 §6) learns D7's offsets, and reads the latched-value and slot columns so it can reproduce fills from the log.
- **0015 (portfolio).** Phase 4 (D11): rebalance fills at `open ± a(open)` with the latched values, and the cost solve prices percentages at the decision close.
- **0016 (two exits).** Each slot has its adverse column. A reversal's two legs at the same open use the same latched values and are both market fills.
- **0017 (sweeps).** Walk-forward's holdings switch cost is priced with the latched values at the boundary (D11).
- **0018 (timeframes).** Timetables are calendar tables over the calendar's range (D5). W0973 is W0244's counterpart. Close-stamped bars are shifted, as §3.6 there says.
- **0020 (adjusted prices).** W0215 gains the absolute cost fields when it is built (§4).
- **0021 (capacity).** Without a cost bit, nothing changes. With one, impact joins D9's single round-up on a grid. `a` replaces `adv` in the fill and the sizing price. D7(a) with capacity is refused (W0247). 0021 D9's "`k` as a series" could reuse §3.3's latch unchanged (§11). The carried rest is a market fill.
- **0022 (margin).** A liquidation is a stop-kind fill, so D6 applies, outside `worst_fill`. The fee is unchanged. D3's initial-margin cut prices the entry at `raw ± a`.
- **0026 (fragility).** D10 amends D5's list of multiplied fields. `scale` multiplies series and timetables only. `worst_fill` changes `raw`, so a percentage is of the worst price, and D6 is not charged on top. With D7(b) the `worst_fill` row is "not run" (W0923). `delay` doesn't delay cost series (§3.3).
- **0031 (reconciliation).** Its measured adverse move against `raw` (0031 D5) is exactly §3.2's `a`, now per fill from `adverse` instead of a constant. D10 adds its new forms. Under D7(a) a limit's modelled `a` is 0, so 0031 reports limit fills against their level and fits no spread from them. The spread comes from market and stop fills, or from recorded quotes (0031 D7).
- **0034 (paper trading).** The capability `stop_trigger_basis` and the start-up check for D7(b) (D13). Timetables need no rebuild, because their range is the calendar's (D5).
- **0036 (order layer v2).**
  - Stop and stop-limit entries are stop-kind fills (D6), with `raw` at the level, or the open on a gap (D2). §3.5 caps a stop-limit at its limit under D7(b).
  - §3.6's decision sizing uses `a(P, kind)`.
  - The split broker latches in `broker` and looks timetables up in `trade` (§3.3).
  - `trail` and `Breakeven(moves="stop")` stops are stop-kind.
  - With D7 and 0036 D6 (fill-bar brackets), the brackets' trigger offset uses the same `h` on the rest of the path.
  - Adverse columns follow D15's slot count.
- **0037 (account rules).** Costs are costs: daily loss and drawdown include them as they include today's. A forced flatten is a market fill, not D6.
- **0038 (futures rolls).** Roll legs are market fills at the next open. Under 0038 D5 they pay the strategy's `Costs`, which now includes its latched values and timetables. `roll_costs=` stays as 0038 approved it (constants), and this design doesn't extend it. A timetable on CME's calendar prices a roll by its fill bar's start.

## 7. Compatibility

- **Old programs** (no new field) get no new param, arg, output, state or op. `adv` is computed exactly as today, negative values included, and 0021's rounding is unchanged. They keep the same IR version, text, fingerprint, outputs, goldens and snapshots. The compatibility fixture is written on `main` before phase 1, by 0016 §10's method: saved text and `to_text()` of a random corpus, outputs and trades on both engines, integer random-walk prices. It is checked unchanged after every phase.
- **New programs** are written at the IR version of the newest bit they use. An older engine says "upgrade" (0006 D2).
- **Python.** `Costs(...)` with only today's fields behaves exactly as today, including W0405 for off-grid tick costs (relaxed only under a cost bit, D9), and including equality and hashing.
- **The bull-flag shadow run** isn't touched. Its pre-registered `Costs(commission_per_unit=0.01)` builds today's program. Each phase changes the engine library's hash in `days.csv` (recorded by design there), not the rules fingerprint.

## 8. Testing

- **The guarantees on random programs.** The generators are 0014 phase 3's, 0016's and 0036's, extended with:
  - random cost fields of every kind: constants; series laced with NaN, zeros, negatives and runs of invalid values; ticked and float series; timetables with windows crossing midnight and DST changes in New York, London and Sydney;
  - coarse grids and no grid, `max_age`, each D7 option alone and both, with and without D6, 0021, 0022 and sleeves.

  **Each corpus asserts that its features fire often:**
  - fills whose `a` has a non-zero percent part;
  - fills where the latched value changed between an order's decision and its fill;
  - values held (W0970), entries refused in warm-up (W0971) and by age (W0972);
  - fills inside a timetable window and at its edges;
  - stop-kind fills with D6's extra, and gap fills priced at the open;
  - bars with three or more fills (each slot's adverse column used);
  - under D7: limits the mid touched that didn't fill, limits that filled without the mid reaching them, stops triggered before the mid reached them, and stop-limits capped at their limit.

  Then, bit for bit on every output: **Rust == Python**; **batch == live** (`Stream`, the Python row schedule, `backtest(live.log)`, and a snapshot taken and restored mid-run); **causality** (any input after *t*, and specifically the cost series at *t*, changes nothing at or before *t*).
- **Equalities:**
  - a constant series equals the constant field (§3.2), on and off a grid;
  - a timetable with one window covering everything equals its value as a constant;
  - every new field at 0 equals today's broker;
  - `scale = 1` equals no scale, and `scale = 2` equals hand-doubled series;
  - `costs_x2` scales each field exactly once (a non-ticked constant `stop_slippage` doubles, not quadruples);
  - walk-forward's switch cost with a constant series equals today's.
- **Invariants** (§3.7) on every run, plus `final equity = capital + Σ trade P&L + open mark`, and `res.costs()`'s parts, `rounding` included, summing to the account's costs exactly (in `Fraction`).
- **Hand cases,** values written out, on both engines:
  - percent slippage on a gap open, on a negative price, and on a grid where `x` sits a few ulps over a tick (snapped, not a tick more);
  - a half-tick spread on a one-tick grid, alone and with half a tick of slippage;
  - a ticked series with a fractional tick mean;
  - a series invalid for three bars and then valid; warm-up NaNs (W0971, no W0970); `max_age` blocking an entry and not an exit;
  - a resting limit placed with one spread value and filled ten bars later with another;
  - a bar without prices between decision and fill (the latch doesn't move);
  - a market-on-close using *t − 1*'s value, and a timetable with `bar=` pricing it at the bar's end;
  - a timetable at 09:30 the day after a DST change, at a window crossing midnight on a Sunday FX open, and on midnight-stamped daily bars (W0973);
  - D6 on a trailing stop, a stop entry gapped through, a liquidation, and not on a target, a carried rest or a `worst_fill` stop;
  - §3.5's table row by row for a buy and a sell, on and off a grid, including a limit the mid touches but the ask doesn't, and a stop-limit whose `o + h + s` exceeds `L`;
  - 0026's `delay` with a cost series that changes during the delay;
  - 0021's impact with a cost bit (one round-up) and without one (today's);
  - `Costs` equality and hashing with a series field.
- **Replay** (0014 §6): the naive matcher learns D7's offsets and reproduces the trade list from the intents, the bars and the cost columns.
- **Planted bugs,** each caught and reverted, in both engines:
  - lookahead and latching: the series read at the fill bar; the latch updated on a bar without prices; an invalid value latched as 0; warm-up counted as held;
  - percentages: of the fill price after costs; of the signed price;
  - rounding: per-component tick rounding; rounding down; the snap skipped; a tick-count series read as a price;
  - timetables: looked up in UTC instead of local time; DST off by an hour; the bar's end used for an ordinary fill;
  - D6: charged on a target; not charged on a gap; charged on top of `worst_fill`;
  - D7: a limit charged slippage; `h` added for a sell instead of subtracted; a stop-limit not capped; a gapped stop's `h` taken at the level;
  - scaling: `scale` applied to a constant; the scale missing from series;
  - other: cost series put in 0026's delay ring; the walk-forward switch priced with today's constant.
- **Compatibility** (§7) and **new goldens** per phase, never regenerated, named at merge.
- **Benchmarks:** a bracketed strategy with all fields as series against constants, on 1M and 10M bars, both engines, reported in `bench/results.md`. The cost is expected to be small: a few multiplications per fill, not per bar.

## 9. Validation

- **Synthetic, in CI.**
  - A strategy with known fills on hand-built bars, where each row of §3.2 and §3.5 contributes a known amount.
  - A random-walk market with a planted time-of-day spread. A backtest with the true timetable reproduces the planted costs exactly, and a constant at the planted average misstates them by a known amount per window.
- **The bull flag** (phase 2, on the owner's machine with the study's Yahoo bars; nothing is bought). A new folder, `case-studies/costs-over-time/`, imports `case-studies/bull-flag/`'s pattern and study code read-only, and reruns the headline pattern on both timeframes with four cost rows:
  1. the study's `commission_per_unit=0.01`;
  2. `slippage=0.01`: the same cent, now moving the fill price, so stops, targets and R see it;
  3. `slippage_pct=0.2`, against the study's `commission_pct=0.2` stand-in;
  4. an open-heavy timetable on top of row 2: three cents for 09:30–09:45, two until 10:30, then one. These numbers are illustrative, and labelled as such, until 0031 measures real ones.

  For each row the report gives the trades and how many fall in each window, the average and median R after costs, the Sharpe with both of the study's intervals, and the change against row 1. On the 1-minute study's median trade, a $3.93 entry with a 4-cent stop (1.0% of price), one cent is 0.25 R per side, so a third cent in the opening window would cost another 0.25 R on the trades in it. Whether that matters depends on how many trades fall there, which this run measures rather than assumes.
- **FX,** when 0031 phase 5 has measured fills on the OANDA practice account. The measured spread by hour becomes a `by_time` timetable through D10's `rec.costs(by="time_of_day")`, and the measured stop extra comes from `by="kind"`. The forex rule is rerun with them on mid bars, with and without both D7 options, against the constant. This needs the owner's practice account and runs on the owner's machine, under 0031's rules. Nothing here needs a key.

## 10. Phases

Each phase is a PR, or a Python PR then a Rust PR. It leaves main green, takes its IR version and its own flag bit (each the next free at build), and can ship alone.

1. **Percent costs** (D1, D2, D9; the percent bit): `slippage_pct` and `half_spread_pct` on both engines, the per-slot adverse columns, `res.costs()`, walk-forward's holdings switch cost charging the constant percentages (D11), goldens. It is small, and it lets 0031's basis-points fit (0031 §10) be fed back.
2. **Series and timetables** (D3, D4, D5, D10, D11's walk-forward for series and timetables; the series bit): the latch, `max_age`, W0970–W0974, `by_time`, 0026's scale, 0031's new forms, and the bull-flag validation.
3. **Stop and limit fills** (D6, D7, D13's capability; the fill-kind bit): `stop_slippage`, `limit_fills`, `stop_triggers`, the replay matcher, and 0034's start-up check.
4. **Portfolios** (D11): 0015's fills and cost solve.

## 11. Out of scope

- **Bid and ask bars as separate inputs** (D7(c)), and trading on bid-only or ask-only bars. Give mid bars and a spread. The docs show how to convert bid bars (`bid + h`, with `h` the half spread series).
- **A cost read from the fill bar's own data** (its range, its spread column), as a backtest-only bound like 0021's `open_from="fill_bar"`. Possible later; this design is about causal costs.
- **Tiered commissions** (volume tiers, per-order minimums and caps, exchange and regulatory fees) and commission as a series (D8).
- **Spread as a function of order size** (an order book model; 0021 §10), 0021's `k` as a series (0021 D9; it would reuse §3.3's latch), and limits with capacity under D7(a).
- **Costs per fill by exact time inside a bar,** which needs intrabar data.
- **A timetable per instrument across time zones in one panel** (§5.3).
- **Extending `roll_costs=`** (0038) to series or timetables.
- **Feeding measured costs back automatically.** 0031 D8's rule stands: a person writes the new `Costs`.

## 12. Questions for the owner (decided)

The owner accepted every recommended answer below on 12 December 2026.

1. **The two "real buying and selling price" options (D7): off by default?** Recommended: **yes, both off.**
   - **The limit-order option:** a limit fills at exactly its price, but only once the real buy or sell price reaches it.
   - **The stop option:** stops are triggered by the real buy or sell price.
   - I recommend turning both on **only for currency and crypto strategies whose charts show the middle price**. On stock charts, which show last trades, the stop option would make results look too good. Many currency charts (MT4, for example) show the selling price rather than the middle, and need a simple conversion first.
2. **Percent or basis points (D1)?** Recommended: **percent** (`slippage_pct=0.1` means 0.1%). The fee field already uses percent, and mixing the two invites a hundredfold mistake. Weir will also warn when a number looks like it was typed in the wrong unit, and the docs will show the conversion (1 basis point = 0.01%).
3. **When a cost column has a gap (D4): keep the last good number, or pause new trades?** Recommended: **keep the last good number and report how often and for how long.** You can add an optional limit, "no new trades if the cost is more than N bars old", for data feeds you don't fully trust. A missing cost is never treated as zero.
   - *As built (§3.3, §14):* the limit also holds back a resting entry placed earlier. It waits until the cost is fresh again. Exits always fill.
4. **The order of the work (§10): percentages first, then changing costs and timetables, then stop and limit fills, then portfolios?** Recommended: **yes.** Percentages are small and immediately useful. Timetables are what the bull flag needs most. The portfolio engine needs its own careful work.
5. **The bull-flag check (§9): run it on your machine with the free Yahoo data the study already uses, with illustrative opening-window costs until real ones are measured?** Recommended: **yes, and nothing is bought.** The timetable's numbers will be labelled as illustrative in the report.

## 13. Phase 1 as built (LUC-133)

- **IR 21 and flag bit 8, the percent-costs bit.** IR 20 is design 0040's everyday operators, which merged first; a program with both is IR 21 (`to_text` and `saved_ir` pick percent costs first, then operators, then entry orders), and `v21_future` became `v22_future`. The block has four params and no arg: `fs` and `fh` (the constant `slippage_pct` and `half_spread_pct` divided by 100 in Python, each at least 0 and below 1), then `A_s` and `A_h` (§3.1: on a tick grid, a positive `slippage` or `half_spread` that isn't whole ticks; 0 off a grid, which the broker checks). It adds one output per slot, after every other block's: `entry_adverse`, `exit_adverse`, and `exit2_adverse` on a broker with two exit slots; and with capacity (whose broker always has two exit slots) three more, `entry_impact`, `exit_impact` and `exit2_impact`, each fill's impact per unit before the round-up, already a price (so not converted from ticks at the outputs). There is no new state. Only a strategy with the bit has these columns in `res.bars` and `Step.values`; every other strategy's columns are what they were. The bit is set only when a percent is above 0, so `Costs(slippage_pct=0)` is `Costs()`: the same program, IR, text and fingerprint. Every other program keeps its version, text, fingerprint, outputs, snapshots and walk-forward switch costs: `tests/fixtures/percent_costs_compat.json`, recorded on main (`f54ee5f`) before any change, holds 392 programs (`entry_orders_compat`'s, and every fifth of them again under seven of today's cost forms, a negative slippage among them) and three walk-forward runs, and is unchanged on both engines.
- **§3.2 as built.** Off a grid `a = adv + |raw| * (fs + fh)`; on one `n = level_to_ticks(((A_s + A_h) + |price(raw)| * (fs + fh)) + impact, up)` when that sum is above 0, and `a = adv + n` in whole ticks, checked against ±2^53 (a fill whose cost overflows fills nothing, and is counted). The series and fill-kind terms of §3.2 are later phases' and are left out rather than written as zeros; phase 2 must add them so that a program without them keeps these bits (adding an exact 0 changes no result). `a` replaces `adv` in the fill price, in the entry's price before impact (so `risk()`, `notional()` and `percent_of_equity()` size from it, and 0022's initial-margin cut reads it), and in a liquidation's fill at its level. 0036 §3.6's decision sizing isn't built, so sizing reads the fill's raw price, as it does today.
- **Choices the design left open.**
  - **The adverse columns hold the whole move as charged, impact included**, in price units: on a grid impact is inside the single round-up, so it can't be told apart from the rest of the fill there. NaN when the slot is empty (also for an exit that was due and filled nothing under 0021's cap).
  - **0021's `impact` column under the bit** is the money of the impact before the grid's round-up (a price per unit times the units); without the bit it is unchanged (whole ticks on a grid).
  - **Only positive off-grid amounts move into the float part.** A negative off-grid `slippage` on a grid is still refused (W0405), since the round-up treats a sum at or below 0 as no tick, and a count plus an amount for one field (`slippage_ticks=1, slippage=0.1`) is refused as before.
  - **Impact under the bit is of `|price(raw)|`**, an amendment to 0021's D8 for programs with the bit only: 0021 takes `price(raw) * k * sqrt(u / W)` of the signed price, so at a negative price it would lower the shared float part and could save the trader a tick (a short at −13.94 charged one tick where its costs were two), and off a grid make `side * (fill − raw)` negative, against §3.7. With the bit, impact is of the absolute value, as a percent is (D2), so it is always a cost. Without the bit, 0021 is unchanged (old programs keep their bits); 0021's §12 notes it. Since LUC-175, programs without the bit take `|price(raw)|` too.
  - **W0248 is a Python warning when the strategy compiles**, pointing at the user's line; W0245 and W0247 are compile errors with their codes. W0246 and W0249 (timetables), and the runtime W0970 to W0975 (series), are the later phases'.
- **`res.costs()`.** On `Result` and `PanelResult` (with an `instrument` column), for every strategy, with or without the bit, from `res.bars` alone (no rerun, so live results have it too, a live panel's warmup included): a row per trade (closed trades in exit order, then the open one, marked `open`), with `commission`, `slippage`, `spread`, `impact`, `rounding` and `total`. Each fill's commission is the broker's own float, recomputed from its price and units.
  - **With the bit**, a fill's price before costs is its price less its adverse move (exact in ticks on a grid; off a grid a float subtraction, whose residue joins `rounding`), and its impact is its slot's impact column. Slippage and spread are the strategy's constants plus its percents of `|raw|`, and `rounding` is the exact remainder of the money the adverse move cost: a grid's round-up, or off a grid float rounding of a few ulps.
  - **Without the bit and without capacity**, every fill's adverse move is `adv`, so the bars are enough.
  - **Without the bit, with capacity** (0021 on main, whose bars hold only each bar's total impact): the Result keeps copies of the instrument's open and close, made when the backtest or the live warmup ran (the engine's units; for a panel from its long frame, in its rows' order), and each fill's impact is the broker's own rule (`Broker._impact`) at its price before costs.
    - That price comes from the fill's reason and the levels in force, by the broker's rules: the open for a market fill, a reversal or a carried rest; the close for a market-on-close; the level, or the open on a gap, for a stop, target or resting entry. A liquidation's level is `liq_price` at the last close when it is the bar's first fill; after an earlier fill on the same bar (an entry, a partial rest), it is rebuilt from the position, average and cash after replaying those fills, and its path starts where a resting entry filled inside the bar.
    - The reference volume is chosen by the fill's reason, as the broker chooses it: the bar's own volume for a market-on-close (even on a bar that closes at its open), the open reference for a fill at the open, the bar's volume for a level reached inside the bar.
    - With a margin *series* (`Orders(initial_margin=)` or `Orders(maintenance_margin=)` not a constant), the Result also keeps the broker's two margin args as it read them, bar by bar, and whether it stepped each bar (all four prices given, a bool per bar). A constant or an input column is copied; an expression runs the part of the program it reads (`_sub_ir`) on the engine the run used, on the same layout, so its values are the ones the broker read (the Rust engine for a Rust backtest; the Python engine with event inputs). A live warmup lays its data out again for this. Strategies with constant rates keep nothing more.
    - **A live warmup that continues another** (or follows `load_state`) starts from the live broker's state, not from nothing. The Result keeps a snapshot of the live stream taken when the warmup starts (the same bytes from either engine), and `res.costs()` reads it on the Python engine when it needs it: the position, average price, cash and resting levels at the last close, the liquidation level there, the open reference latched there and the margin rates read there. Its first bar is rebuilt from them, as every later bar is from the bar before. A position the warmup starts with has no row (its entry is before these bars), but its exits are replayed, since they share their bars' `impact`. A margin series computed with an operator with memory (`lag`, `ewm`, `cumsum`, `ffill`, a rolling window, a timeframe gate) can't be computed from the warmup's rows alone: its values there depend on the rows before. When a liquidation after an earlier fill on its bar needs those rates, `res.costs()` replays the warmup from the same snapshot on the Python engine (the whole program restored, fed the warmup's rows through the live object's own path, a live panel's lanes in its order) and reads the broker's two margin args after each row (`_Seed.replay`). It replays copies of the warmup's inputs made when the warmup ran (one instrument's prepared columns, a panel's long frame and event tables), made only for such a warmup, so the caller's data is never kept or read later. It does this once per result, and only when needed. One case is refused by name instead: a live warmup on the Rust engine whose margin series uses `exp`, `log` or `pow` together with an operator with memory, since the Python replay can't be guaranteed to reproduce Rust's libm bit for bit.
    - A rebuilt level uses the broker's own `_liq_level` at the rates it read at its last stepped close before the bar: the constants, or the broker's `_rates` of the kept args at that close (its range rules, NaN and out-of-range values included).
    - Each impact is checked by reproducing the fill's price bit for bit, and each bar's impacts, summed in the broker's order, must equal its `impact` column. Any failing fill or mismatched bar raises (the rules here no longer follow the broker's); there is no remainder path.
    - Tests compare every fill's impact with the Python broker's own, bit for bit, fill by fill, over random capacity strategies with and without margin and liquidations: constant rates, a constant `maintenance_margin=`, and a maintenance series that changes bar by bar (NaN and out-of-range values among it), given as an input or as an expression, with entries and liquidations on the same bar, on and off a grid, single and panel, from both engines' bars and live warmups, and two and three live warmups in a row and one after `load_state` (single and panel, capacity, constant margin, an input series, and a series computed with a lag, an ema or a rolling window), whose trades have a backtest's costs row by row; the exp-and-log refusal is tested on Rust. A reconstruction whose impact rule is changed after the backtest (by 1e-7 off a grid, by half on one, where impact is charged in whole ticks) raises.
  - **Speed.** The float table is built with numpy (fills by `_cost_events`, sums per trade by `bincount`). On one machine, at 1M bars, it took about half as long as the Rust backtest for a strategy without capacity, and about as long as it for capacity without percents, whose per-bar check is Python. `exact=True` uses `Fraction`s and is far slower (around 100 times on that run), so it is for checks, not long runs. A margin series given as an expression costs its run the sub-program, even when `res.costs()` is never called: on that machine at 1M bars, 0.02 s for `lag` or `ewm` and 0.12 s for a 500-bar rolling median on the Rust engine (0.5 s and 2.1 s on the Python engine), against about 1.4 s for the backtest itself.
  - `exact=True` returns `Fraction`s, which sum exactly. Each trade's total is its P&L's shortfall against a zero-cost twin run (tested, single and panel). The liquidation fee (0022) is not a line: it is reported by `res.margin`. There is no `stop extra` line until D6 (phase 3).
- **Walk-forward (D11).** `_cost_spec` reads the percent block; a switch's adverse move per unit is §3.2's rule at the boundary close (`adv + |close| * (fs + fh)` off a grid, the round-up of D9 on one), from the close 0017 already uses. A program without the bit computes its switch cost exactly as before (the fixture's walk-forward digests).
- **Deviations, with their reasons.**
  - **`Costs` keeps the two percents beside its dataclass fields** (`InitVar`s stored by `__post_init__`), with its own `__eq__`, `__hash__` and `__repr__` that include them when either is set. As plain dataclass fields they would change `dataclasses.asdict` of every `Costs`, which `case-studies/bull-flag/shadow.py` hashes into its pinned rules fingerprint; §7 says that fingerprint isn't touched, and that folder can't change. A `Costs` without them compares, hashes, prints and converts exactly as before. `dataclasses.replace`, `copy` and `pickle` carry them (tested). `fields()`, `asdict()` and `astuple()` don't, and `__match_args__` lists them though `fields()` doesn't: every rebuild of a `Costs` (0026's stressed copy among them) must start from `Costs._values()`, which has every field.
  - **The ×2 stress (0026 D5, amended by D10)** isn't built: design 0026 is approved but not built, so there is nothing to amend yet. When it is, the constant `slippage_pct` and `half_spread_pct` are rebuilt with the other `Costs` fields (they are constants in this phase), once each.
  - **`A_s` and `A_h` live in the percent block**, the only cost bit this phase has, and phase 2's layout is decided now: bit 8 is set whenever off-grid constants are present under any cost bit (with `fs = fh = 0` when only series are given), so the series block never carries them. §3.1 says so.
- **Tests.** `tests/test_percent_costs.py`: an independent reference of §3.2 and D9 in exact arithmetic (the round-up with 0002's snap) on a random corpus of 60 single-instrument and 12 panel strategies (no grid, 0.01, 0.25 and whole-unit grids; every entry type with both policies, market-on-close, two exit slots, capacity, margin, sizing by units, percent and risk), checking every fill's adverse move against its price before costs and that price against the bar (each rule asserted to fire often; over the corpus: 9,344 fills with a percent part, 7,047 at the open, 1,451 at a level inside the bar, 846 at the close, 80 in the second exit slot, 4,488 rounded on a grid, 24 liquidations and 2,175 capacity fills); `res.costs()` adding up exactly on every trade; Rust == Python on every output, single and panel; batch == live (both streams, the live panel and `backtest(live.log)`, the independent row schedule); causality; snapshots split at random bars; hand cases with exact values (a gap, a level, a market-on-close, a negative price, one round-up on a grid, a cost a few ulps over a tick, a half-tick spread on a one-tick market, impact inside the round-up, sizing and a liquidation's percent of its level, `res.costs()` of a round trip, `expected_fills`' `adverse`); `res.costs()` on a reversal at the open and on a reversal then a market-on-close, under capacity, off and on a grid, with and without the bit, against the impact formula fill by fill and against a zero-cost twin run; the impact `res.costs()` finds for each fill of the corpus's capacity strategies without percents adding up to the bars' impact, single and panel; the same table from a live `warmup()`, and unchanged after the caller's input arrays change (also a continued warmup's frame, which is freed once the caller drops it); impact at a negative price under the bit (a cost) and without it (0021's, unchanged); `dataclasses.replace`, `copy`, `pickle` and `_values()` carrying the percents; the walk-forward switch cost against a hand computation off and on a grid, and a zero percent equal to today's; the codes and IR 21; the compatibility fixture; the goldens `v21_percent_costs` (a quarter grid, stop-and-reverse with a market-on-close, capacity) and `v21_percent_costs_panel` (sleeves, a resting limit, margin with liquidations), written once by the Python engine. Planted bugs, each caught then reverted: in Python a percent of the price after the constant costs, of the signed price, a cost rounded down, the snap skipped, impact rounded apart, and the switch priced with today's constant; in Rust (`engine/src/broker.rs`) the first five, by the hand cases and the goldens (split by snapshots too). The Rust generator draws percent-costs programs for the allocation, snapshot and robustness tests.

## 14. Phase 2 as built (LUC-139)

- **IR 23 and flag bit 10, the cost-series bit.** IR 22 and bit 9 are design 0036 phase 2's trade management, built at the same time and merged first, so its block comes before this one in a broker's params, args, outputs and state (bit order), and a broker can have both (tested: a trail, fill-bar brackets and a breakeven that moves the stop with a series, a timetable and capacity). IR 18 stays reserved (design 0020), so the engines read IR 1 to 23 except 18. A program with the bit is IR 23 whatever else it has (`to_text` and `saved_ir` pick cost series first, before IR 21, 20, 19 and the events' 17), so an event program with cost series is IR 23 with its event lines; `v22_future` became `v24_future`. The block has ten params: `scale` (§3.1's `k`), `max_age` (0 for none), then for each of slippage, half spread, slippage percent and half-spread percent its kind (0 a constant, not in the block; 1 a series in price units, or in percent; 2 a series in tick counts, the absolute fields on a grid only; 3 a timetable) and its timetable's id (-1 for none). Its args are one per series field, in that order, then `t` whenever a timetable is used (its own arg, even when financing has one: the same node, read twice). Its outputs, after the per-slot adverse columns (which come after entry orders' under either cost bit, and with capacity the impact columns), are the value each field given over time gives the bar's fills (`cost_slippage`, `cost_half_spread` as prices, `cost_slippage_pct`, `cost_half_spread_pct` in percent, unscaled; only the fields given so), then three counts: `cost_held` (the series held at this close), `cost_unseen` and `cost_stale` (1 on a bar whose entry was refused, W0971 or W0972). Each series field's latch, its age and whether it was ever valid are broker state, saved after every other block's and checked on load. Every other program keeps its version, text, fingerprint, outputs, snapshots and walk-forward switch costs: `tests/fixtures/cost_series_compat.json`, recorded on main (`35cc093`) before any change, holds 555 programs (`percent_costs_compat`'s 392, 136 more from every fifth of `entry_orders_compat`'s under four of phase 1's percent forms, and 27 of `test_percent_costs`' random corpus) and five walk-forward runs, two with a percent, and is unchanged on both engines. Bit 8 keeps §13's layout: under the series bit a positive off-grid constant on a grid sets bit 8 with `fs = fh = 0`.
- **§3.2 as built.** Without the series bit the broker's arithmetic is phase 1's, untouched. With it, off a grid `a = (adv + k * (S + H)) + |raw| * ((fs_c + fh_c) + k * (fs_s + fh_s))`, and on a grid the float part `((A_s + A_h) + k * (S + H)) + |price(raw)| * fsum`, plus impact, is rounded up once; a constant field is 0 in the series terms (its value is a param), and a percent series' value `v` is `v / 100`. A ticked series' value is a tick count, joined as `(v * p) / q`. A series latches at each close with prices, after the bar's fills and before its requests (§3.3); a market-on-close uses the value latched the close before, and a timetable with `bar=` its bar's last instant. Sizing reads the fill bar's own costs, as phase 1's does (0036 §3.6's decision sizing isn't built).
- **Choices the design left open.**
  - **A series is given in `Orders(costs=)`.** A series exists only inside the rules, so a `Costs` holding one is returned by them; it replaces the strategy's `costs=` whole, so giving both is refused (W0249, which also refuses an `Orders(costs=)` that isn't a `Costs`). Timetables and `max_age` work in either place. `Strategy.costs` stays the decorator's argument; `Strategy.costs_used` is the `Costs` the broker charges. A timetable in the rules' `Costs` compiles the strategy a second time with the clock, as `bar=` does the other way round.
  - **A timetable is a weekly pattern and the zone's offsets**, not a calendar table. A first build reused 0018's calendar table (a bucket per occurrence of a window), which grew with every weekday filter: 24 hourly Monday-to-Friday windows were 339,000 lines. As built, the IR has one section after the calendar tables:
    ```
    timetable <id> <lo> <hi> <bar µs> <values> <offsets> <parts>
    values <default> <window 1> ...
    offset <from µs> <offset µs>        one per change of the zone's UTC offset in [lo, hi)
    part <start> <end> <index>          one per window piece, as µs into a local week from Monday 00:00
    ```
    An instant `t` reads the offset in force (binary search), its local week position `w = (t + offset + 3 days) mod 1 week` (the epoch is a Thursday), and the part holding `w` (binary search; none is the default). A window crossing midnight or the week's end is two parts; touching parts of one window are merged. A window that doesn't exist on a DST day shrinks, and a repeated hour belongs to the window its local time names, both because the lookup is by local time. The calendar gives only the zone and the range: windows apply on every day their weekdays allow, holidays included (a holiday has no rows to price).
    - **Sizes.** Over `tz=`'s range, 1970 to 2099: New York with one to three windows (§9's opening windows) is 270 to 284 lines, almost all offsets; London 268; 24 hourly Monday-to-Friday windows in New York 383; any timetable in UTC 4 plus its parts. A narrower `Calendar(..., start=, end=)` has fewer offsets.
    - **Limits.** At most 256 windows (W0246), so at most 7 × 2 × 256 parts. The range must lie within 1970-01-01 to 2100-12-31 (the zone data's offsets are exact there), else W0246. Rust checks the header's counts against fixed caps (257 values, 4,096 offsets), that offsets and parts are sorted, inside their bounds and non-overlapping, and that every index is below the number of values, before it allocates.
    - A row outside the range is refused before anything runs, with the timetable named, on either engine, in backtests and live; an instant at or past the range's end reads as one just before it (only a market-on-close with `bar=` on the range's last bar can).
  - **Phase 3's series.** `stop_slippage` and `stop_slippage_pct` given as series will be args of the fill-kind block, after the series block's (the same order as §5.1's `S, H, fs, fh, X, fx`), read by the series bit's latch and `max_age`; a program with them sets both bits.
  - **Refusals.** An entry is refused (W0971, W0972) only when it would be placed: a market entry while flat, a reversal (the position is kept), or a resting entry; an entry ignored while in a position isn't counted. A resting entry placed while every value was fresh doesn't fill on a bar whose value is older than `max_age` (§3.3, the reading of §12 Q3): it keeps resting, its expiry counts, and each such bar sets `cost_stale` and counts in W0972; it can fill once the value is fresh again. Exits, stops and targets always fill.
  - **Live orders and `max_age`.** (Since 0.9.0; proposed wording.) The ages change only at a close with prices, after that bar's fills, so whether a resting entry can fill on the next bar with prices is decided at the close before: that bar's own cost comes too late, valid or not. `step.intents` therefore leaves the entry out while a value is too old (it listed it before). No output has the ages. `cost_held` says at each close whether any series was held; if one was, or the row has no prices, live reads the ages from the broker's state, which snapshots have had since phase 2. So no output, state or file format changes. A paper run's record (`steps.csv`) still lists the entry while it waits: `weir replay` rebuilds the record from the backtest's columns, which don't say how old a cost is.
  - **W0970** gives the bars on which any series was held (over every instrument of a panel), the first, and the longest run of consecutive rows with one held (a bar without prices ends a run). **W0973** is checked per timetable against the result's timestamps; **W0974** against the values a percent series latched.
  - **`scale`** is the only knob 0026 will need; until 0026 is built it is set only by `Strategy(..., _cost_scale=)`, which the tests use. The ×2 stress itself isn't built (§13).
  - **Walk-forward (D11)** reads each instrument's `cost_*` columns on the next period's first row (its last row if it has none after the boundary): a series' value latched at the boundary close, a timetable's at that row's start; the switch is a market fill at the boundary close. Each side of a switch pays its own pick's costs, instrument by instrument: the units the old pick closes at the old pick's values, commission rate, per-unit fee and point value, and one order at its per-order fee; those the new pick opens at the new pick's (a reversal is two orders, one each). A series with no value there (a warm-up) takes its last valid one before, as D4 holds it; a side that has never had one can't be priced and raises. Where both sides cost the same per unit, the switch is priced as one trade, exactly as without series.
  - **`res.costs()`** takes each fill's series and timetable values from its bar's `cost_*` columns, scaled; a market-on-close priced at its bar's end by a timetable with `bar=` reads the timetable at the result's timestamps. So does the flat-by close of `account_rules=` ([0037](0037-account-rules.md) §13), except the one at an open after a gap. (Proposed wording: the first build split that close by the timetable at the bar's start, though the broker charged it at the end.) A live warmup's result, continued or not, has the columns, so its table needs nothing kept (its trades' costs equal a backtest's, row by row; tested).
  - **Equality** compares a series by its expression's structure (ops, params, units, args), not by a compiled fingerprint, and a timetable by its inputs after normalising (the same table).
- **Deviations, with their reasons.**
  - **0031's new forms** (`rec.costs(form="pct", by="time_of_day", by="kind")`) aren't built: design 0031 is approved but not built, so there is nothing to extend.
  - **0026's delay ring and 0036's split broker** aren't built, so §3.3's rules for them have nothing to act on.
  - **The Rust generator's timetables** (allocation, snapshot and robustness tests) are one hand-written daily table: the generator has no time zones. Timetables in real zones run in Rust through the goldens and every test that compares the engines.
- **Tests.** `tests/test_cost_series.py`: an independent reference (`Ref`) of the latch, warm-up, `max_age`, and timetables evaluated from the windows with `zoneinfo` at each row's start (never through the compiled table), then §3.2 in exact arithmetic on a grid, over a random corpus of 48 single-instrument and 10 panel strategies (series with NaN, zeros, negatives, infinities, percents of 100 or more and runs of invalid values; ticked and float series; timetables with windows crossing midnight, weekday filters and `bar=`, in New York, London and Sydney around their DST changes and in UTC; no grid, 0.01, 0.25 and whole-unit grids; every entry type, two exit slots, market-on-close, capacity, margin, a scale of 2), checking every fill's adverse move, every `cost_*` column, every count and every market entry's decision (each rule asserted to fire often: over the corpus about 6,400 fills with a series part, 1,100 inside a window, 2,800 values held, 270 entries refused in warm-up and 110 by age); `res.costs()` adding up exactly (fill-bar exits under capacity included: with a cost bit their adverse moves and impacts are in the bars, so 0036's refusal for capacity without one doesn't apply); Rust == Python on every output, single and panel; batch == live (both streams, the live panel, `backtest(live.log)`, the row schedule); causality, and a cost series changed at row t moving no fill at or before t; snapshots split at random bars and just after a value was held; hand cases with exact values (the next bar's fill, warm-up and held values with W0970's numbers, `max_age` refusing a reversal and not a stop, a resting limit filled ten bars later at the newer value, a resting entry placed while fresh that waits while stale and fills once fresh again, and one held back until it expires, a bar without prices, a market-on-close at the value before and at a timetable's bar end, 09:30 New York either side of a DST change, a Sunday window crossing midnight on FX, midnight-stamped daily bars (W0973), a ticked series and a fractional tick mean rounded once, percent series and timetables at a negative price, the rules' commission); the equalities (a constant series equals the constant on and off a grid, a whole-day timetable its value, a zero series today's broker, a scale of 1 none and of 2 the doubled series with the constant percent once); `Costs` equality, hashing and `describe()`; the codes; walk-forward (a constant series is today's switch, a timetable's switch priced at the next bar's start against a hand computation, each side of a switch at its own pick's costs with a pick still warming up, and on a three-instrument panel with different commissions per pick, an instrument held by both at different sizes, reversals and cash, against hand computations); an event strategy with a series and a timetable saved as IR 23, run in Rust from the saved file and matching Python, its snapshots restored on either engine; timetable sizes, caps, ranges and `repr`; the compatibility fixture and the shadow run's fingerprint; the goldens `v23_cost_series` (a quarter grid across New York's DST change, stop-and-reverse with a market-on-close and capacity, a timetable whose windows end inside a bar, a ticked series, a percent series with `max_age`) and `v23_cost_series_panel` (sleeves, a series per instrument with a warm-up, a London timetable crossing midnight, a resting limit, margin with liquidations), written once by the Python engine. Planted bugs, each caught then reverted: in Python the series read at the fill bar, the latch moved on a bar without prices, an invalid value latched as 0, warm-up counted as held, a tick count read as a price, the scale on a constant, the scale missing from series, timetables in UTC, DST off by an hour, the bar's end for an ordinary fill, a resting entry filled while stale, and the switch priced with today's constant; in Rust (`engine/src/broker.rs`) the series read at the fill bar, an invalid value latched as 0, warm-up counted as held, the scale on a constant, the bar's end for every fill, a resting entry filled while stale and the latch left out of snapshots, by the hand cases and the goldens (split by snapshots too). The Rust generator draws cost-series programs for the allocation, snapshot and robustness tests. `tests/test_costs_over_time.py` runs §9's bull-flag script on synthetic stock-days and the planted time-of-day spread (the true timetable reproduces it exactly; a constant at its average undercharges the opening windows and overcharges the rest by a known amount).
