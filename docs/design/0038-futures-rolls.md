# Design: futures as a chain of contracts, with causal rolls (LUC-100)

Status: **Proposed**, for the owner's approval. Nothing here is built. It extends design [0020](0020-adjusted-prices.md) (adjusted prices: approved, not built), whose types, `roll` actions and W0214/W0215 rules it reuses, and it fills the item 0020 §10 left out of scope: "rolling a futures position (trading the roll)". It also builds on [0022](0022-margin.md) (margin), [0018](0018-timeframes.md) (the `"CMES"` calendar), [0002](0002-fixed-point-prices.md) (ticks) and [0014](0014-order-layer.md) (the order layer), and it meets two designs written at the same time: 0036 (order layer v2) and 0037 (prop-firm account rules), checked against both in §9. Numbers follow the coordinator's allocation: compile errors **W0240–W0243**, runtime warnings **W0964–W0969**; the exit-reason code for `roll` is **10**; the IR version, the broker flag-word bit and the code for `expiry` are **the next free ones at build**.

## Plain-language summary

**The problem.** A futures contract, like the Nasdaq-100 contract NQ or its one-tenth-size version MNQ, stops trading on a fixed date four times a year (March, June, September and December). To stay in the market a trader has to "roll": sell the contract that is about to stop and buy the next one. The next one usually trades at a slightly different price, about 1% higher for NQ at the moment. Charts that glue the contracts into one long line handle that price difference badly. Some show a fake jump on the day they switch, and a backtest happily trades that jump as if it were real. Others shift all the old prices to hide the jump, but they shift them using switches that hadn't happened yet, so on any past day they show prices nobody could trade at. Yahoo's NQ series, which our NQ case study used, jumps 1% to 3% on expiry days when it switches contracts. In a rough re-run of that study's strategy, two trades were held across those jumps and only hit their profit targets after them. Together they made about two thirds of the profit (§8).

What this design proposes, decision by decision:

1. **What data you give Weir.** You give the prices of each real contract separately (March 2025, June 2025, and so on), with the date each one stops trading. Weir glues them together itself, so it always knows which contract a price came from.
2. **When to switch contracts.** By default, on the date the exchange itself recommends, about a week before the old contract stops. You can choose instead to switch when the new contract starts trading more than the old one, or when more people hold it. Weir only ever uses numbers that were public at the moment of the switch.
3. **The smooth line used for signals.** For indicators (averages, trends, patterns), Weir builds one smooth line with no fake jumps. It only adjusts for switches that have already happened, so it never peeks at the future. You can't place orders at prices from that line. Weir converts it back to the real price first, or refuses to run and tells you how to fix it.
4. **Using a real price from an earlier bar.** If a rule compares today's real price with a real price from earlier bars, the two can come from different contracts. Weir refuses that and points you to the smooth line.
5. **Trading the switch.** When it's time to switch, Weir sells the old contract and buys the new one at the next bar's opening price. It charges commission and slippage on both trades, as a broker would. Your stop and target move with the position, so they stay where you meant them to be.
6. **NQ versus MNQ.** Both follow the same index at the same price. One point of movement is worth $20 on NQ and $2 on MNQ. Weir ships both definitions, so trading one MNQ instead of one NQ means changing a single word.
7. **Margin.** Brokers ask for a fixed dollar amount per futures contract rather than a percentage. Weir accepts margin in dollars per contract and uses the account rules it already has.
8. **Whole contracts only.** You can't buy half a contract, so every position size is rounded down to whole contracts.
9. **Checking it on our NQ study.** I re-ran the study's strategy on Yahoo's glued data and found the fake jumps (§8). The real check needs the separate prices of each NQ contract since mid-2024. Yahoo has only the contracts still trading, so that data has to come from a data seller or your broker, and that's your call. I haven't bought or signed up for anything.
10. **Old programs.** Every existing program, including the NQ case study, gives exactly the same results as before. Nothing changes unless a strategy says it trades a futures chain.

## 1. Problem

A futures contract has an expiry. NQ and MNQ, CME's E-mini and Micro E-mini Nasdaq-100, list quarterly contracts (March H, June M, September U, December Z) that stop trading at 09:30 New York time on the third Friday of their month. To hold exposure for longer than one quarter a trader **rolls**: sells the expiring contract and buys the next. The two trade at different prices. The gap is the carry, mostly interest minus dividends, and today it is about 1% a quarter. On 1–10 December 2026, NQH27 traded 273.5 to 299.75 points above NQZ26 at each daily close (Yahoo, §8.2).

A backtest on one "continuous" series gets this wrong in three ways:

- **Stitched without adjustment** (Yahoo's `NQ=F`, which the [TradingView case study](../../case-studies/tradingview-strategies/) uses): the series jumps by the carry when the vendor switches contracts. The jump isn't a price move anyone could trade. A long held across it books it as profit, and a pattern rule reads it as a strong bar. §8.2 finds the jumps in the study's own data, and two trades that reached their targets only because of them.
- **Back-adjusted by the vendor**: every price before a roll is shifted so the series is smooth. That is 0020's problem in futures form. The shift for day *s* uses rolls after *s*, so a rule against a fixed level (`close > 20000`), a stop, or a share count computed on it uses a price that never traded on *s* (0020 §1, §2).
- **The roll itself is free.** Neither kind of series makes the strategy pay the two commissions and the slippage of rolling, or carry a stop from one contract to the next.

0020 already gives the signal side its answer: a roll is an action with factor `new / old`, and Weir's anchored adjusted value `A(s) = raw(s) / M(s)` is causal (0020 §2, D5). What 0020 leaves open, and this design settles:

- where the factor comes from: which contracts, which rule decides the roll, and which prices at which time;
- what the **raw** price of a futures program is, now that it changes contract at each roll;
- how the broker trades the roll, at what cost, and what happens to the stop, the target and the margin;
- what data the user supplies, and how the result is checked against the NQ study.

The guarantees hold and are tested as everywhere else: **backtest == live bit for bit**, **Rust == Python**, **no lookahead**, **no allocation or panic on the tick path**, and **old programs keep their outputs, IR text and fingerprint**.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | The input model | **A chain: each contract's own bars plus a contract table with expiries** (§3.1, §5.2). Weir builds the held contract's series, the next contract's prices and the roll actions itself, causally, in a **chain stage** before the program (§3.2). The stage is part of the program: its rule and its contract table are written into the IR and covered by the fingerprint, as 0018's calendar tables are, so Rust runs it with no Python and `backtest(live.log)` replays it. | (a) **A continuous series as given, typed.** A vendor back-adjusted series annotated `AdjustedPrice` is still accepted for signals (0020 D4), but it can't trade: there's no real price to fill at, no roll and no roll cost. An unadjusted stitched series (`NQ=F`) has the fake jumps of §8.2 and doesn't say where they are. (b) **A continuous series plus a roll table** (times, old and new prices at each roll). That is enough for the signal's factor and the roll's fill, but not for a volume or open-interest rule (D2), nor for a stop on the new contract on the roll bar, nor for live, where the next contract's prices arrive as bars anyway. |
| D2 | Roll rules | **Three rules, each using only what is known when it fires** (§3.3). **`Roll.before_expiry(days=8, at="08:30")`, the default for NQ and MNQ**: on the calendar date `days` before expiry, at the first bar whose end reaches `at` (Chicago time), from the contract table alone. Eight days matches what CME publishes as the equity index roll date, the Thursday of the week before expiry, and it needs no volume or open-interest data. **`Roll.volume(confirm=1)`**: when the next contract's volume over the last completed CME session is above the held one's, for `confirm` sessions in a row. **`Roll.open_interest(confirm=1)`**: the same with open interest, read **only once it was published** (0023's known-at rule; a vendor's OI stamped on its trade date is visible from the next session, W0965). Every rule decides at a bar's close and trades at the next open (0014 §4), never rolls back, and has a backstop: a held contract is rolled on its last bar before `last_trade − exit_before` (default one session) if the rule hasn't fired (W0964). | (a) **Rolling at expiry** (what `NQ=F` appears to do, §8.2): the last days of a contract are thin and its final price is a special settlement, so a strategy would trade at prices few traders use. (b) **Volume or OI as the default**: §8.2 shows Yahoo's per-contract volume reporting H27 at 14,361 on the CME roll date against Z26's 740,938, and repeating the same values on two days. A default that depends on the least reliable column in free data is a poor default. (c) **A user expression as the rule** (`roll=expr`): the chain stage runs before the program (D1), so a rule computed by the program would feed back into its own inputs. Later, if needed (§11). |
| D3 | The adjusted series: its type and what it may be used for | **0020's types and rules, unchanged.** `adjusted(close)` on a futures program is `price · adj_roll` (0020 §4.1), with each roll an 0020 `roll` action whose value is `r = next close / held close` at the roll's decision bar, known at that bar's end (§3.4). It may feed every degree-0 use 0020 D2 allows (returns, ratios, crossovers, indicators, `scan` state, comparisons between adjusted values). A fixed level, a raw price or another instrument next to it is **W0214**. A broker level or a size is **W0215**. `as_traded(x)` turns it into the held contract's price at the current bar. **Ratio** adjustment is the only method until 0020's phase 5 builds `BackAdjustedPrice` (0020 §4.6). Then `adjust="difference"` uses it, and nothing else in this design changes. | (a) **A new `ContinuousPrice` type.** Same algebra and same lookahead as 0020's, so a second type would duplicate W0214/W0215 for no gain. (b) **Difference adjustment by default**: points are what futures P&L is counted in, but 0020 D5 shows that ratios of difference-adjusted prices aren't causal and can go negative, and its type isn't built. |
| D4 | The raw price of a futures program | **The raw `open`, `high`, `low`, `close` and `volume` are the held contract's. Carrying them across rows is W0240** (§3.5). On one row they are real tradeable prices, so `close > 20000`, `close - open` and `target = close + (close - stop) * 1.5` all compile. `lag`, `diff`, every rolling and EMA indicator, `scan` state, `ffill` and a timeframe accessor (`day.last(close)`) on a raw futures price can mix two contracts, so they are refused, with `adjusted(x)` or `as_traded(lag(adjusted(x), k))` as the fix. **`chain_volume`**, the sum of the held and next contracts' volume, is an optional input with no such jump. | (a) **Allow it, and warn at runtime when a window spans a roll.** Momentum's `stop = lag(low, 5)` would then silently put a stop at a price of the *old* contract after every roll. (b) **Make the raw input the adjusted one.** Then `close > 20000` would compare an adjusted level, which is exactly 0020's lookahead. |
| D5 | The roll's fill and its cost | **Two legs at the next bar's open: the held contract is sold (a long; bought, a short) at its open, and the same number of the next contract bought at its open. Each leg is a fill with the strategy's `Costs`: commission per contract, slippage and half spread against the trader** (§4.1). `roll_costs=Costs(...)` overrides them for the roll (a calendar-spread order, which CME quotes as one instrument, is usually tighter than two legs). The position keeps its **side and contract count**. **Price levels move with it**: active and pending stops, targets and limits held as prices are multiplied by `r` and re-rounded by direction (0002 D7), so they sit at the same adjusted level, which is what the signal computes on the next close. A `from_entry` ratio is unchanged. **The trade's entry price is rescaled too** (`entry_ref · r`), so `from_entry` levels, R and 0036's `trade.entry_price` stay the same trade's, while the money basis becomes the new leg's fill (§4.1). The roll is not a new trade: it doesn't reset 0036's `trade.bars`, `entries` or `best`/`worst` (which are rescaled). Fill reason **`roll`** (exit-reason code 10). The legs are written to the roll block's own columns, not to an exit slot. The trade table keeps one trade per position, with its roll legs and costs inside its P&L and a `rolls` count. | (a) **Roll at the close of the decision bar.** The decision reads that close, so filling there is 0014's "fill at the signal's own close", the optimistic model Weir doesn't use. (b) **Free rolls** (what every continuous-series backtest does): two commissions and two slippages every quarter, and more on a short-horizon strategy that holds across rolls. (c) **Close the position and let the strategy re-enter.** That isn't what a trader does, a fresh entry would be re-sized, and the stop computed from the old fill would be lost. (d) **Move the levels by the price difference.** That would disagree with the signal's ratio adjustment by `level · (r − 1) − (new − old)`, a fraction of a tick on NQ but not zero. One rule for both is simpler to test. |
| D6 | Multipliers and tick values (NQ vs MNQ) | **A contract spec carries them, and Weir ships the specs** (§3.1): NQ is $20 a point, tick 0.25 ($5 a tick); MNQ is $2 a point, tick 0.25 ($0.50 a tick). Both have the same months, expiry rule and price. `futures=wf.Futures(wf.MNQ)` sets `point_value` for every size and every P&L, and the tick for the inputs (0002), so the same program trades either. A size or an annotation that disagrees with the spec is **W0241**. | `contracts(n, point_value=)` as today, by hand. One wrong number multiplies every P&L by 10, and nothing checks it against the contract traded. |
| D7 | Margin and size | **Margin in dollars per contract, lowered onto 0022's existing fraction-of-notional series**: `Margin.per_contract(initial=, maintenance=, liquidation_fee_pct=)` becomes `initial_margin = initial / (close · point_value)` at each decision close (0022 D1 already takes series), so 0022's broker is unchanged (§4.3). Futures have no borrow or funding. **Sizes are whole contracts, rounded toward zero**: `contracts(n)` as given, and `percent_of_equity`, `notional` and `risk` turned into a count of contracts (0022 §3.3's cut is rounded the same way). | (a) **A per-contract margin block in the broker**: a second margin model to build twice and test, for a value that is a one-line expression of the first. (b) **Fractional contracts**, as the strategy broker allows today: a backtest holding 0.37 NQ can't be traded. |
| D8 | What the user supplies | **Bars per contract in long format, plus a contract table** (§5.2): columns `t`, `contract`, `open`, `high`, `low`, `close`, `volume`, and `open_interest` only for D2's OI rule. The table (`contract`, `last_trade`, optional `first_notice`) comes from `wf.NQ.listing(start, end)` for the built-in specs and is checked against the data. Only the held contract and the next one are needed at each bar: for the default rule, the next contract's bars from a few days before the roll date. **Data that isn't freely reachable is the owner's call**: §8.3 lists what the NQ validation needs, and where it is sold. | A dict of one DataFrame per contract. The same data, but harder to check for overlaps and duplicates. `wf.Chain.from_frames(dict)` accepts it and converts. |
| D9 | Validation against the case study | **Two steps.** **Now, on free data (§8.2):** the throwaway prototype found Yahoo's contract switches in `NQ=F` and the Momentum trades that crossed them. **At phase 5, on a real chain (§8.3):** the Momentum Sequence strategy is re-run through Weir on NQ's contracts from September 2024 to March 2027, with D2's default roll, against the study's `NQ=F` run. The report shows the trades that differ, the Sharpe with its interval, the roll costs, and MNQ against NQ (the same trades and one tenth of the P&L, up to their small price differences). | Re-running the study on `NQ=F` with `adjusted()`. That fixes nothing: the vendor's switches stay where they are, and nothing tells Weir where they are. |
| D10 | Order layer v2 and prop-firm rules | **The roll is an order the broker generates, so it goes through whatever 0036 builds for orders and 0037 builds for account limits, with three rules this design asks of them** (§9): a roll is one indivisible event (no rule may fill one leg and refuse the other); it changes no position size, so a contract limit is checked on the position after it, not on both legs added up; and its costs are ordinary costs for loss limits. | Rolls outside the order layer. A prop firm's daily loss limit would then miss the roll's commissions. |
| D11 | Existing programs | **Opt-in, as 0002 D9 and 0020 D10 did it.** A program without `futures=` compiles to the same IR text, fingerprint and outputs as today, the NQ case study included. W0240 is checked only on futures programs. | Checking every program for stitched data. A plain `Price` has no expiry to check against. `wf.check_continuous` (W0968) is offered as an explicit check on a series the user says is stitched futures data. |

## 3. Semantics

### 3.1 Contract specs and the chain

```python
wf.NQ   = wf.Spec(root="NQ",  point_value=20.0, tick=0.25, months="HMUZ", expiry=wf.cme_equity_index_expiry)
wf.MNQ  = wf.Spec(root="MNQ", point_value=2.0,  tick=0.25, months="HMUZ", expiry=wf.cme_equity_index_expiry)
```

- **`cme_equity_index_expiry(year, month)`**: the third Friday of the month at 09:30 New York time. If that Friday is not a CME trading date, the trading date before it, from 0018's `"CMES"` calendar. The time is the end of trading, not of the bar: the last bar that can trade is the one whose end is at or before it.
- **`Spec.listing(start, end)`** gives the contract table: `contract` (`"NQH25"`), `last_trade` (UTC µs, 0003), and `first_notice` (NaN for cash-settled contracts such as NQ and MNQ; set for physically delivered ones, where it replaces `last_trade` as the deadline in D2's backstop). The table is ordered by `last_trade`, and the chain is that order: each contract's **next** is the one after it.
- **A user's own spec** (another root, another exchange) is a `Spec` with its own fields and expiry function, or a contract table given directly. Weir ships NQ and MNQ, and ES and MES with the same expiry rule since the code is the same. Others are the user's.
- **The table goes into the program** (D1). It is written as an IR table of `(last_trade, first_notice)` per contract, like 0018's calendar tables. The fingerprint covers it, and a row outside its range is an error in both engines (a backtest raises naming the row; live returns a `TickError` before touching state). `listing` defaults to 2000 to 2035, the same fixed range as 0018's exchange calendars (0018 §13).

### 3.2 The chain stage

The chain stage runs per row, before the program, in both engines. Its state is fixed-size: the index of the held contract in the table, the roll rule's counters (sessions confirmed, the last completed session's volumes or OI), and a pending roll. Per row *t* it reads the bars given for the **held** contract and the **next** one. Bars of any other contract are validated and ignored. It writes the program's inputs:

| Output | Meaning |
|---|---|
| `open`, `high`, `low`, `close`, `volume` | the held contract's bar (NaN if it has none at *t*: the bar is skipped, as 0014's broker skips a NaN bar) |
| `chain_volume` | held volume + next volume, NaN treated as 0, NaN if both are NaN |
| `_roll_old_open` | on the roll's fill bar, the old contract's open (the first leg's price); NaN on every other bar |
| `_roll` | on the roll's fill bar, the factor `r` (§3.4); 1.0 on every other bar |
| `_contract` | the held contract's index in the table (for the trade table and the live intents; not readable by rules) |

and pushes each roll into 0020's `adjust` kernel as an `actions` event (kind `roll`, value `r`, `effective` = the fill bar's start, `known_at` = the decision bar's end).

On a roll, the order is:

1. **Decision at the close of bar *t*** (D2's rule fires, or its backstop). It needs a close for both the held and the next contract at *t*. If the next has none, the decision waits for the next bar where both have a close (W0966). The backstop never waits past the held contract's last bar: there, a missing next close uses the next contract's last close at or before *t*, and W0966 names the bar.
2. **The fill bar *t′*,** the next row. From *t′* on, the held contract is the next one: `open`…`volume` are its bar, `_roll = r`, and the broker rolls at the open (§4.1). The signal's *M* includes `r` from *t′* (0020's rule: due on the first row with `t ≥ effective` and `t + bar ≥ known_at`).
3. If the new held contract has no bar at *t′* (no open to fill at), the roll is carried to its first bar with an open. Until then the bars are skipped (NaN), and the old contract isn't traded either. W0966 counts the bars carried.

**Live.** `live.update(t, bars={"NQZ26": {...}, "NQH27": {...}})` gives the row's contract bars. A contract missing from the dict has no bar. `step.roll` says when a roll was decided this bar, with the two legs to send. Live never refuses a row for lacking the next contract. It does what the backtest does, through the same stage.

**The log.** The stage's outputs (including `_roll` and `_contract`) are written to `live.log` as input columns, as 0020 D7 logs `_split`. `backtest(live.log)` takes them as given, and they equal what the stage computes from the logged contract bars, which a test checks (§7).

### 3.3 Roll rules, each known at its time

- **`before_expiry(days=8, at="08:30")`.** The roll date is the calendar date `days` before `last_trade` (in the contract's time zone, Chicago for CME), moved to the CMES trading date before it if it isn't one. The decision is on the first bar whose end reaches `at` on that date (0018 D4's inequality, `t + bar >= instant`), and if that bar is missing, on the next row that arrives. Inputs: the table and the clock only. With the defaults on Z26, whose last trade is 18 December 2026 at 09:30 New York, the decision is on 10 December 2026, on the bar ending at or after 08:30 Chicago, and the fill is at the next bar's open.
- **`volume(confirm=1)`.** At the close of each completed CMES session (0018 D4: the bar whose end reaches the session's end), compare the session volume of the next contract with the held one's, both summed over that session's rows. The decision is on that closing bar after `confirm` consecutive sessions with next > held. A session's volume is complete only at its close, so an intraday comparison of "volume so far" isn't offered: it would roll on whichever contract opened busier.
- **`open_interest(confirm=1)`.** OI is an 0023 event input: each value has a `known_at`. CME publishes the open interest for a trade date on the next morning, so a vendor's column stamped with the trade date is **not** known at that date's close. A per-day OI column given without `known_at` is read as known at the start of the next CMES trading date's regular hours, 08:30 Chicago (W0965, once per backtest, says so). The exact publication time should be checked against CME's current page at build time. The rule compares the latest visible values for held and next at each session close.
- **Backstop for every rule.** If the held contract reaches its last bar whose end is at or before `deadline − exit_before` (deadline = `first_notice` if set, else `last_trade`; `exit_before` defaults to one CMES session), the roll is decided at that bar's close (W0964 counts forced rolls). If there is no next contract in the table, the position is closed at that bar's close instead (reason **`expiry`**, W0967), and the strategy can't enter again until a table with a next contract is given.
- **Never back.** Once rolled, the chain never returns to an earlier contract, whatever the volumes do later.

### 3.4 The roll factor

`r = next close / held close` at the decision bar *t*: two closes at the same instant, both known at *t*'s end, one division in both engines. It is the 0020 `roll` action's value. *M_roll* multiplies by `r` from the fill bar on, so `adjusted(close) = raw / M` stays continuous across the roll up to the move between the two closes, which is a real move of the market.

- **Why the decision bar's closes and not the fills.** Fills include slippage and depend on the cost settings, so the signal would change with the broker's costs. The closes depend on the data only. They are also what a chart's "roll on close" back-adjustment uses.
- **A non-positive close** (a spread contract, an oil contract in April 2020) makes `r` undefined. The roll still trades, *M* is not updated, and the program's adjusted outputs are NaN from that bar on, with W0966 naming the bar. Ratio adjustment can't represent it; `adjust="difference"` (0020 phase 5) will.

### 3.5 W0240: raw futures prices across rows

In a program declared with `futures=`, the raw `open`, `high`, `low`, `close` and `volume` carry a compile-time mark, **contract-local**. It survives same-row arithmetic (`close - open`, `close * 1.5`, `(high + low) / 2`) and is dropped by `as_traded(...)`, whose result is a price of the contract held now. Any stateful operator on a contract-local value is **W0240**: `lag`, `diff`, `rolling_*`, `ema`, `cumsum` and the `cum*` family, `ffill`/`fillna` with a carried value, `scan` state, a timeframe accessor, and every `ta.*` function, since each one holds a window. `chain_volume`, `t` and data columns other than the five are not marked.

```text
error[W0240]: `lag(low, 5)` mixes contracts: after a roll, the low 5 bars ago is the old contract's
 --> strategies/momentum_nq.py:14:12
   |
14 |     stop = lag(low, N_SEQ)
   |            ^^^^^^^^^^^^^^^ a raw futures price carried across rows
   |
   = help: carry the adjusted price and convert at the end: `as_traded(lag(adjusted(low), N_SEQ))`
           this is the same level when no roll happened in the window, and that level in today's contract when one did

error[W0241]: `contracts(1, point_value=20.0)` but the chain trades MNQ, $2.0 a point
 = help: leave `point_value` out: the contract spec sets it
```

## 4. The broker

### 4.1 One roll bar

The broker gains a **roll block** under a bit of 0022's flag word (§6.2). Its args: `_roll`, `_roll_old_open`. On a bar with `_roll ≠ 1` the broker does this first, at the open, before 0014 §4's step 1:

1. **Old leg.** If a position is open, it is closed at the **old** contract's open. That price isn't the row's `open` input, which is now the new contract's, so the chain stage passes it as `_roll_old_open`. If the old contract has no open on that bar, it is closed at its last close instead, and W0966 counts it. Slippage and half spread go against the trader, commission per contract (or `roll_costs`). The P&L is realised into cash. The fill's reason is **`roll`** (code 10). It is written to the roll block's columns (`roll_old_price`, `roll_new_price`, `roll_cost`, §6.2), **not to an exit slot**: the position doesn't close, so 0016's slots and 0036 §3.8's bound on exits per bar don't count it.
2. **Levels.** Every price-valued field is multiplied by `r` and re-rounded by direction on a tick grid (0002 D7): the active stop and target; the pending stop, target and limit when held as prices (0020 §6.3's modes 1 and 3; a mode-2 `from_entry` ratio is unchanged); a pending limit entry; and 0036's price-valued state, listed with each feature in §9.1 (resting stop and stop-limit entries, the trailing level, `best` and `worst`, scale-out legs, the trade's entry price). The trade's **entry price** `entry_ref`, the price `from_entry` levels, R and `trade.entry_price` are measured from, becomes `entry_ref · r`. It is not re-rounded: after a roll it is a float price, as 0036 D13's average is after an add. This is 0020 §6.3's split rescale with `1 / q` replaced by `r`, and the same field-list test applies (§7).
3. **New leg.** The same side and count are bought (sold) at the new contract's open (`open`), with costs. The **money basis** `avg` becomes this fill. Without a roll `avg` and `entry_ref` are the same number, computed by the same formula (0036 §3.7's for adds, applied to each), so programs without rolls keep their bits. The entry commission of the new leg is added to the trade's running costs, so the trade's P&L carries both legs.
4. **Then the bar as usual.** Brackets on the new leg are active on this bar, because they were active before the roll: a roll doesn't make a position new. A liquidation level (0022 D4) is recomputed after the new leg's fill, from the new average.

**A pending exit or reversal replaces the roll.** Rolling a position and closing it at the same open would pay two legs for nothing, and no trader would do it. So when a market exit or an opposite entry is pending on the fill bar, the old contract is closed at its open with that order's reason (`exit` or `reverse`), no roll leg is traded, and a reversal's new position opens in the **new** contract at its open. A pending entry while flat also fills in the new contract. The bar then holds one exit at the open (slot 1) and at most one intrabar exit (slot 2, a stop, a target or a liquidation), so 0016's two slots and 0022 D14's arity rule are enough. Levels placed at the decision close for the new position (prices in the old contract) are rescaled by step 2.

When flat, a roll bar changes nothing in the broker but the contract. A pending limit's price is still multiplied by `r` (step 2).

### 4.2 Accounting

- **Two prices for one position.** `avg` is what the account paid for the contract held now, and it drives cash, the mark and 0022's liquidation level. `entry_ref` is the trade's entry expressed in the contract held now, and it drives `from_entry`, R and everything 0036's `Trade` reports. They differ only by what rolls did: `avg − entry_ref` is the new leg's fill against the old entry carried by `r`.
- **Equity across a roll** changes by the roll's costs only, at the marks: just before, `cash + q · pv · (old_open − avg)`; just after both legs, `cash' + q · pv · (new_open − new_avg)`, where `new_avg` is the new open moved by slippage. The invariant `equity_after = equity_before − roll_costs` is checked on every roll (§7).
- **The trade table.** A trade spans its rolls: one row, entered in the first contract and exited in the last. New columns: `rolls` (count), `roll_costs` (sum), `entry_contract`, `exit_contract`. P&L is the sum of each leg's realised P&L minus all commissions, so 0014's identity `final equity = capital + Σ trade P&L + open trade` holds. **Fills** list every leg, with its contract.
- **Live intents.** On the decision bar, `step.intents` holds two orders, `("sell", "NQZ26", q, "roll")` and `("buy", "NQH27", q, "roll")`, or one spread order when `roll_fill="spread"` (§4.4). `expected_fills` on the fill bar lists both legs at their expected prices. A venue's real roll fills can be compared with them, as 0014 D2 compares every fill.

### 4.3 Margin and size (D7)

- `Margin.per_contract(initial=..., maintenance=..., liquidation_fee_pct=...)` is Python-only sugar. It compiles to 0022's `initial_margin` and `maintenance_margin` series, `dollars / (close · point_value)`, read at the decision close as 0022 reads every rate. The liquidation level and the entry cut are 0022's, unchanged. Brokers change futures margins by announcement: a per-bar series of dollars (`Margin.per_contract(initial=col_initial, ...)`) carries those changes as data.
- **A roll and margin.** The new leg is not an entry for 0022 D3: the position's size doesn't change, so it is not cut. Its liquidation level is recomputed from the new average (step 4 above). A position that a roll's costs take below maintenance is liquidated by 0022's ordinary rule on that bar.
- **Whole contracts.** In a futures program every computed size is rounded toward zero to a whole number of contracts: `percent_of_equity(p)` gives `floor(E · p / (price · pv))`, `notional(x)` gives `floor(x / (price · pv))`, and `risk(...)` floors its count. A size that rounds to 0 places nothing, and the count is reported in `res.futures.zero_size`. 0022 §3.3's cut already rounds toward zero on lotted instruments.

### 4.4 `roll_fill`

`roll_fill="legs"` is the default, as §4.1 describes. `roll_fill="spread"` fills both legs at the bar's opens but charges one `roll_costs` for the pair, as a calendar-spread order does. It needs `roll_costs=`, because Weir can't know the spread market's width (W0241 otherwise). Both modes fill at the two opens. A spread order's real price differs from the difference of the two opens by the spread market's own bid and ask, which bar data doesn't carry (§11).

## 5. API sketch

### 5.1 A strategy

```python
from weir import strategy, Orders, Costs, Price, adjusted, as_traded, lag, contracts
import weir.futures as wf

P = Price(tick=0.25)

@strategy(futures=wf.Futures(wf.NQ, roll=wf.Roll.before_expiry(days=8, at="08:30")),
          size=contracts(1),                                   # point_value from the spec
          costs=Costs(commission_per_unit=2.50, slippage_ticks=1),
          margin=wf.Margin.per_contract(initial=40_000, maintenance=36_000, liquidation_fee_pct=0.0),  # dollar figures are examples only
          capital=50_000)
def momentum_nq(open: P, high: P, low: P, close: P) -> Orders:
    o, l, c = adjusted(open), adjusted(low), adjusted(close)
    setup = momentum_sequence_rule(o, l, c)                     # comparisons between adjusted values: degree 0
    stop = as_traded(lag(l, 5))                                 # the main candle's low, in today's contract
    return Orders(entry=setup, stop=stop,
                  target=close + (close - stop) * 1.5,          # raw close, same row: allowed
                  frozen=True)

chain = wf.Chain(bars, wf.NQ.listing("2024-06", "2027-06"))     # bars: long format (§5.2)
res = momentum_nq.backtest(chain)
res.trades[["entry_contract", "exit_contract", "rolls", "roll_costs", "pnl"]]
res.futures            # rolls, forced rolls (W0964), carried rolls (W0966), zero sizes, the roll schedule

mnq = momentum_nq.with_futures(wf.Futures(wf.MNQ))              # the same rules on MNQ: $2 a point
live = momentum_nq.live()
step = live.update(t, bars={"NQZ26": {...}, "NQH27": {...}})
step.roll              # None, or the decision: contracts, factor, the two legs
```

`with_futures` recompiles with another spec and keeps the rules. `size=contracts(10)` on MNQ is the same exposure as `contracts(1)` on NQ.

### 5.2 Data shape

```text
t (bar start, UTC)          contract  open      high      low       close     volume   open_interest (optional)
2026-12-09 14:00:00+00:00   NQZ26     26901.25  26950.00  26880.50  26920.75  41210    NaN
2026-12-09 14:00:00+00:00   NQH27     27190.00  27238.25  27168.75  27209.00  12034    NaN
...
```

- One row per contract and bar, on a shared bar grid (`bar=` as 0018). Prices on the spec's tick grid (0002 D8 rejects off-grid prices). The user only supplies the contracts the chain needs: the held one, and the next one around its roll.
- **Open interest**, if used, is either a column (read per D2 and W0965) or an 0023 event table (`contract`, `known_at`, `open_interest`) with real publication times.
- **Checks at load** (all errors name the contract and row): duplicate `(t, contract)`; a contract absent from the table; a bar after its contract's `last_trade`; a gap in the chain (a contract that should be held, at some row, has no bars at all); an off-grid price. These raise, as 0020 §4.2's validation does.
- `wf.Chain.from_frames({"NQZ26": df1, "NQH27": df2, ...})` and `wf.Chain.from_csv(paths)` convert the shapes vendors usually give.
- **A stitched series is not a chain.** `wf.check_continuous(series, wf.NQ)` checks a series the user says is stitched front-month data for jumps at known expiries and roll dates (W0968, with the bars it found). It's a heuristic, offered because the expiries are known. It isn't a type rule, and nothing calls it automatically (D11).

## 6. Engine plan

### 6.1 Python (`weir/futures.py` new, `orders.py`, `engine_py.py`, `expr.py`)

- **`weir/futures.py`**: `Spec`, the built-in specs, `cme_equity_index_expiry` (on 0018's `calendars.py`), `listing`, `Chain` and its loaders and checks, `Roll` and its three rules, `Futures`, `Margin.per_contract`, `check_continuous`, and `ChainStage`, the per-row state machine of §3.2–§3.3 (the Python reference, mirrored in Rust). Not in `weir.research`, which the bull-flag shadow run hashes.
- **`expr.py`**: the contract-local mark (§3.5), as a flag on the input's type that every stateful operator checks (W0240), and W0241's checks against the spec. These touch the code paths 0020's W0214/W0215 add, so this design builds after 0020's phase 1.
- **`orders.py` / `engine_py.py`**: `futures=`, `with_futures`, whole-contract sizing, the roll block of §4.1, the trade table's new columns, `step.roll`, `res.futures`, and the warnings.

### 6.2 IR and Rust (`engine/src/chain.rs` new, `broker.rs`, `ir.rs`)

- **The chain stage in the IR.** A `chain` declaration with the rule's params (kind, `days`, `at` in µs from midnight, `confirm`, `exit_before`) and the contract table (§3.1), written once per program, in the same encoded-table form as 0018's calendars. The program's raw inputs are the stage's outputs. **IR version: the next free one at build.** It sits on 0020's IR (the `adjust` kernel and the `actions` event input) and 0023's.
- **The broker's roll block**: **one bit of 0022's flag word, the next free one at build** (bits 1 and 4 are 0020's; 0026 has asked for 5 and 6). Params: the `roll_costs` triple and `roll_fill` (0 legs, 1 spread). Args: `_roll`, `_roll_old_open`. Outputs: `roll_old_price`, `roll_new_price`, `roll_cost` per bar. Reason codes: **`roll` = 10** (the coordinator's allocation: 7 is 0022's `liquidation`, 8 and 9 are 0037's `account` and `flat_time`); `expiry`, an exit, takes **the next free code at build**. Below the IR version, the bit is refused with 0006's version message, as 0022 §5.1 refuses bits below their IR.
- **Rust** mirrors Python method for method, in the same arithmetic order: one division for `r`, one multiplication per level, then 0002's `level_to_ticks` by direction. The stage's state is fixed-size (held index, next index, the rule's counters, the pending roll), set up when the program loads, so the tick path allocates nothing. The contract table is allocated at load, like a calendar table. Every division is guarded: a zero or NaN close gives §3.4's NaN path, never a panic.
- **Snapshots** carry the stage's state and the broker's roll fields as new tags in snapshot format 1, as 0020 §6.4 and 0022 §5.2 do. A snapshot taken between a roll's decision and its fill restores with the roll pending.
- **C ABI.** A Rust-only live process feeds contract bars to the stage with a new `Stream::update_chain(t, &[(contract_index, bar)])`, allocation-free, with a fixed maximum of contract bars per row (default 4, set at load; more is a `TickError` before state changes).

## 7. Testing

- **Compile errors.** W0240 for each stateful operator on each of the five raw inputs, through same-row arithmetic (`lag(close - open, 1)`), inside a helper function and inside `ta.*`, with the span on the user's call (0020 §7's rule). Not raised on `as_traded(lag(adjusted(low), 5))`, on same-row expressions, on `chain_volume` or on non-futures programs. W0241 for a `point_value` or tick that disagrees with the spec, and for `roll_fill="spread"` without `roll_costs`. 0020's W0214/W0215 cases rerun with `adj_roll` from a chain.
- **Roll rules, hand cases (both engines).** The default rule on Z26: decision on 10 December 2026 at the first bar ending at or after 08:30 Chicago, with 1-hour, 15-minute and daily bars. A roll date on a holiday. A missing decision bar. The volume rule with `confirm=2` and a session that flips back. The OI rule with OI stamped on its trade date (rolls a session later than a naive read), and with real `known_at` events. The backstop (W0964). The last contract with no next (W0967, reason `expiry`). A missing next close (W0966). A non-positive close (§3.4).
- **The broker, hand cases.** A long and a short rolled with stops and targets on a 0.25 grid, levels landing between ticks on both sides of a tie; a `from_entry` stop left alone; a pending limit rescaled; a roll bar with a pending exit; with a stop hit after the roll on the same bar; with margin, where the roll's costs breach maintenance; `roll_fill="spread"`; MNQ against NQ on the same bars (P&L exactly one tenth on identical prices).
- **Invariants on every random run.** `equity_after = equity_before − roll_costs` at each roll; side and count unchanged by a roll; no position held in a contract at a bar whose end is past `deadline − exit_before`; the P&L identity with rolls; every fill inside its own contract's bar, or at its open.
- **The three guarantees.** The random program generator draws futures programs on random chains: 2 to 12 contracts, carry positive, negative and zero, missing bars around rolls, bars only for held and next or for every listed contract, each rule and its backstop. **Rust == Python** and **batch == live** bit for bit (per-tick live with contract bars, `backtest(live.log)`, snapshots split at random rows including between a decision and its fill). **The stage's logged columns equal a recomputation from the logged contract bars.** **Causality on the chain axis**: changing any contract's bars, OI or `known_at` after *t* leaves every output at or before *t* unchanged, and so does adding a far-deferred contract's bars at any time.
- **Invariance (0020 §7).** Degree-0 outputs on a chain equal, within 1e-12, the same program on a chain whose every price is multiplied by a constant, and on one whose carry is changed after *t* (outputs before *t*).
- **A planted stitch.** A synthetic chain with 2% carry and its stitched-at-expiry continuous series: the Momentum rules on the stitched series take trades that cross the stitch, and on the chain they don't. `check_continuous` finds every stitch and no false one on the chain's own front series.
- **Planted bugs**, each caught, then reverted: the factor from the fill prices; from the next bar's closes (lookahead); the volume rule reading the session so far; OI read on its stamp date; levels not rescaled; rescaled by the difference; a `from_entry` level rescaled; the count re-sized at the roll; `entry_ref` set to the new leg's fill (moves `from_entry` levels and `trade.entry_price`); `trade.bars` or `entries` reset by a roll; `best`/`worst` or a trailing level not rescaled; a stop-limit's limit rounded past its stop; a roll leg written to an exit slot; roll costs on one leg only; the old leg filled at the new contract's open; a roll back to the old contract; a position held past the deadline; W0240 not raised through a helper; the stage's columns taken from the program instead of the log on replay.
- **Compatibility.** A fixture written on main before phase 1, as 0022's `margin_compat.json`: saved text, `to_text()`, fingerprints, outputs, trades and snapshots of random non-futures programs and of the case study's Momentum strategy on synthetic data. It must be unchanged on both engines after every phase.

## 8. Validation

### 8.1 What it must show

That on NQ the design changes the results where it should and nowhere else: trades near a contract switch differ, all others are the same trades at prices that differ only by which contract was held, and the roll's costs are paid.

### 8.2 Prototype on free data (throwaway, not committed)

A numpy script in the session's scratchpad, with no Weir in it, read Yahoo's public chart data on 11 December 2026: `NQ=F` hourly from 22 July 2024 to 11 December 2026 (13,721 bars), and daily bars for the contracts Yahoo still lists (`NQZ26.CME`, `NQH27.CME`, `MNQZ26.CME`, `MNQH27.CME`). Expired contracts (`NQH25.CME`, `NQZ24.CME`) return 404.

**The carry.** NQH27 minus NQZ26 at each daily close from 1 to 10 December 2026: 273.5 to 299.75 points, 1.0% to 1.1%. MNQ's daily closes equal NQ's on every one of those days.

**Yahoo's `NQ=F` switches contracts at expiry, and its stitching has artefacts.** The hourly bars show:

- On the expiry Fridays 20 September 2024 and 21 March 2025, the series stops at 13:00 UTC and resumes at 20:00 UTC on the new contract, with jumps of **+1.02% (+201.5 points)** and **+2.67% (+519.5 points)**. On 20 December 2024 it stops at 14:00 UTC and resumes on Sunday evening, up 2.96%. Those gaps hold seven hours of real market as well as the switch, so the switch alone can't be separated from the move.
- On 16–17 December 2025, the week of that contract's roll, six consecutive moves of ±0.92% to ±0.97% alternate in sign (12:00, 00:00, 03:00, 06:00, 13:00, 15:00 UTC), and on 16 September 2025 two consecutive hours move +0.96% and −0.97%. The size is the carry, so the series appears to switch between the two contracts from bar to bar.
- On 9 and 10 December 2026, around this quarter's CME roll date, `NQ=F` still equals NQZ26 at the daily close.
- Yahoo's per-contract daily volume for 9 and 10 December 2026 is identical on both days (Z26 740,938, H27 14,361), which can't be right on the roll date. That is part of why D2 doesn't default to the volume rule.

**The Momentum trades that cross a switch.** The script re-implements the study's Momentum Sequence rules (five bullish candles after a bearish one; stop at the bearish candle's low; target 1.5 R; one NQ contract; $2.50 and one tick per fill; fills as 0014 §4) on that `NQ=F` window. It takes 87 trades and makes **$47,130**. Two of them are open across one of the expiry switches above:

| Signal | Exit | Stop / target | Highest high before the switch | Switch jump | Result |
|---|---|---|---|---|---|
| 11 Sep 2024 19:00 | 26 Sep 2024, target | 18,547.00 / 20,316.375 | 19,966.25 | +201.5 points | +$21,208 |
| 11 Mar 2025 05:00 | 23 Mar 2025 22:00, target | 19,139.25 / 19,985.50 | 19,959.25 | +519.5 points | +$11,480 |

Both reached their targets only after the jump, and together they make **$32,688, 69% of the run's P&L**. On a chain with D2's default roll, each would have been rolled about a week before expiry at a cost, with its stop and target moved by the carry, and nobody can say from this data whether it would still have hit its target.

**Limits.** This is not Weir and not the study's run. results.txt's Momentum row (85 trades, Sharpe +0.88) is from an earlier Yahoo window, so the trade counts differ. The jumps include market moves during Yahoo's gaps. The numbers show that the problem is present in the study's own data and large enough to matter. They don't estimate the corrected result.

### 8.3 The real check (phase 5)

The phase reruns the study's Momentum Sequence through Weir on a real NQ chain, in a **new script** beside the study. `strategies.py` and results.txt stay as published. The script reports:

- the trades on the chain against the `NQ=F` run's, listed where they differ (expected: the trades near the switches of §8.2, and any setup whose five-candle window holds a switch);
- the Sharpe with its interval, the return and the drawdown, against the published +0.88 (−0.37 to +2.13) on the same window;
- the number of rolls, their total cost, and any forced roll (W0964);
- the same run on the MNQ chain: the same trades, with P&L about one tenth.

**Data needed (not bought, per this thread's rules).** Hourly OHLCV (and, for D2's other rules, daily open interest) for each contract from NQU24 to NQH27, and the same for MNQ: eleven contracts per root, each from about two weeks before it becomes the held contract to its roll. Yahoo has only the contracts still trading. Places that sell or provide per-contract history include CME's own DataMine, Databento (CME Globex), and the owner's futures broker or charting platform (many chart expired contracts). Which one, if any, is the owner's decision. Until then, the free check is §8.2's plus a run on the one roll Yahoo does cover, Z26 into H27 in December 2026, once H27 has enough bars after the roll for the strategy's setup to form.

## 9. Interactions with the designs being written now

### 9.1 Order layer v2 (0036)

Checked against 0036 on `luc-113-order-layer-v2-design` at `4173e81` (PR #144). 0036 says a roll "is a reversal-like pair of fills" whose fills §3.8's bound must count, and that D13's average price and D5's lots apply to the new contract. It leaves rolls to this design. Each 0036 feature on a roll bar:

- **Where the roll sits in 0036's bar.** The roll is the first thing in `trade`'s half (0036 §3.1, before step 1), because the contract changes at that open. Its args (`_roll`, `_roll_old_open`) come from the chain stage, not from the rules, so they are fill-phase inputs that can't form 0036 D12's cycle. A roll rule computed from `trade` would; it stays out of scope (D2 alternative c, §11).
- **The bound on exits per bar (0036 D15, §3.8).** Not changed. A roll doesn't close the position, and its legs go to the roll block's own columns, not to an exit slot (§4.1 step 1). A pending whole exit or reversal replaces the roll (§4.1), so the bar's exits are 0036's: at most one at the open, the path's, and a market-on-close.
- **Resting stop and stop-limit entries (D1, D2).** They rest only while flat, or while a position they can't fill against is held. Their levels are prices of the held contract, so each is multiplied by `r` and re-rounded in its own direction: a buy stop up, a sell stop down, a stop-limit's limit the other way (0036 D2 and 0002 D7). A buy stop-limit with `limit = stop` before the roll keeps `limit = stop` after it: both take the stop's rounding, so the rounding can't put the limit on the wrong side of the stop (W0955). A stop-limit already **triggered** (a resting limit) keeps that state, with its limit rescaled.
- **`expire=` and `cancel=` (D3).** A roll doesn't touch the counter. The fill bar is a bar the order could fill on (in the new contract), so it counts like any other. A `cancel` at the decision close applies before the roll, as on any bar.
- **Size at the decision and lots (D4, D5).** A quantity decided at a close (`pend_qty`) is a contract count, so a roll leaves it unchanged. It was priced on the old contract, about 1% away, and is not re-sized: 0036 §3.6 never re-sizes at the fill either. Lots are in contracts (D7 here: one contract).
- **Brackets on the fill bar (D6).** The roll's new leg isn't an entry fill, so D6 doesn't apply to it. The position existed before the bar, so its brackets act on the whole bar's path in the new contract, as they would on any later bar.
- **Trailing stop (D7).** `best` and `worst` are prices of the held contract, so both are multiplied by `r`, and so is the trail level in force. At the next close the trail is recomputed as `best − distance` with the rescaled `best`. A `distance` from the rules is read as given. A `from_entry(r)` distance is relative to `entry_ref`, which is rescaled. "Never loosened" compares against the rescaled level. For a long with `r > 1`, `best · r − d` is tighter than `(best − d) · r` by `d · (r − 1)`, about a tick per 25 points of distance on NQ's current carry, and the ratchet keeps the tighter level. That is the price of measuring the distance in the new contract's points, which is what the trader set it in.
- **Breakeven (D8).** `Breakeven(moves="stop")`: a trigger not yet reached is a level (rescaled) or a `from_entry` (relative to `entry_ref`). Once reached, the floor `entry ± offset` uses `entry_ref`, so it stays at the trade's entry after the roll, and the triggered flag carries over. `moves="target"` (TASC's pin): the pinned target is held in `target`, so it is rescaled with it, as 0020 §6.3 says.
- **Pyramiding (D13).** After a roll, `avg` is the new leg's single fill for the whole position. `entry_ref` is the old average times `r`. A later add updates both with D13's formula: `avg` with the add's fill, for the money, and `entry_ref` with the same fill, for the trade's levels. `entries` counts entry fills, which a roll doesn't make, so `pyramiding=n` still allows the same adds. The roll's new leg is one fill of the whole quantity. Rolling per entry, as FIFO lots would, is what D13 already declines.
- **Partial exits (D14).** Scale-out legs held as prices are rescaled. `from_entry` legs are relative to `entry_ref`. Their quantities were fixed when the position opened or added, and a roll doesn't change the count, so they stay. Legs already filled stay filled. The roll moves what is held now, after earlier partial exits. A pending `exit=part(x)` on the fill bar is not a whole exit, so it doesn't replace the roll: the fraction `x` of the **old** contract is closed at its open (slot 1, reason `exit`, as 0036's `A = 1`), and the rest is rolled. Both old-contract sells are at the same price, so a venue would see one order for the whole quantity and one buy of the rest.
- **What the rules can read (D9), the coordinator's check.** On the fill bar and after it, a roll leaves `position`, `side`, `in_position`, `entries` and `bars` unchanged (`bars` counts from the first entry fill, which the roll doesn't move). `filled` and `exited` stay false (the roll isn't an entry or exit fill), and `exit_reason` is unchanged. `entry_price` is `entry_ref`: the trade's entry carried into the new contract by `r`, not the roll leg's fill, so `open_profit = side · (close − entry_price)` stays the trade's profit in the new contract's prices. `best`, `worst`, `stop` and `target` are rescaled. `open_r` keeps its R: R is fixed at the end of the fill bar as a distance, and both of its ends move by `r`, so R becomes `R · r` and `open_r` is unchanged up to rounding. `open_pnl` is money: the realised P&L of the roll legs, the mark on the new leg, less all commissions so far, the roll's included. So it changes on a roll bar by exactly the roll's costs plus the market move. `pending` is unchanged.
- **Intents (D18).** A roll's intents name the two contracts (§4.2). 0036 gives intents no instrument field, so the chain adds a `contract` key to each intent of a futures program, and the roll's two intents carry reason `roll`.
- **Refusals (D16).** 0036 refuses pyramiding and partial exits with `margin=`. A futures program with `Margin.per_contract` (D7) inherits that refusal. Nothing more is refused for rolls.

### 9.2 Prop-firm account rules (0037)

0037 was pushed to `luc-114-account-rules-design` while this design was being finished, and this section is checked against that draft (§12). It adds a daily loss limit, a trailing drawdown, a contract limit, trades per day and a flat-by time, on 0018's `"CMES"` day (17:00 to 16:00 Chicago), behind its own flag bit. The two designs agree as follows:

- **A roll is two fills and no new trade.** Both legs count for P&L and costs, and neither counts toward `max_trades_per_day`. 0037 §9 states this and asks 0038 to confirm: confirmed.
- **The contract limit is not applied to a roll.** 0037 D6 bounds `|position|` after every fill and cuts entries. A roll keeps the count (D5), and its new leg is not an entry, so it is never cut and never refused. The two legs are never added up.
- **Mini-equivalents.** 0037 counts `max_contracts` in the strategy's own contracts and leaves a firm's "10 MNQ = 1 NQ" to the user. The spec can state it (`wf.MNQ.point_value / wf.NQ.point_value` is 0.1), so 0037's MNQ example can write `max_contracts=5 * 10` from the specs instead of by hand. That is a convenience, not a change to 0037.
- **A roll's costs are ordinary costs.** They come out of the day's P&L and the drawdown's equity like any commission. A roll is an open fill, so 0037 §3.2 step 1's check after the open's fills sees them: if a roll's costs reach a limit, 0037 flattens the **new** leg at the same open, which is that design's rule for any open fill.
- **A forced close at the open replaces the roll,** as a pending exit does (§4.1). When 0037 flattens before the open (its step 0: a row that starts at or after the flat-by instant with a position open), the old contract is closed with 0037's reason (`flat_time`) and no new leg is opened. An account that isn't `active` holds no position, so it has nothing to roll. Only the contract changes.
- **Flat-by accounts rarely roll.** An account that must be flat every afternoon holds nothing across the roll's decision and fill bars, so it pays no roll costs, and the machinery is idle. No special case is needed.
- **Numbers.** 0037 takes the next free flag bit after 0026's (bit 7+), the next free IR version (IR 19+) and two exit-reason codes (8+). This design takes the next free of each after whichever of the two lands first.

## 10. Phases

Each phase is a PR that leaves main green. This design builds after 0020's phases 1–3 (its type, its `adjust` kernel in both engines, and the broker's split rescale, whose machinery the roll rescale reuses) and after 0023 (events, for the `actions` input and OI's `known_at`).

1. **Chain and signals, Python** (D1–D4, D6, D8, D11): `weir.futures` (specs, `listing`, `Chain`, the three rules and the backstop, `ChainStage`), the stage's roll actions into 0020's `adjust`, W0240, W0241, W0964–W0966, W0968, the compatibility fixture (written first) and the compile-error, roll-rule and causality tests.
2. **Trading the roll, Python** (D5, D7): the broker's roll block, `roll_costs`, `roll_fill`, level rescale, whole contracts, `Margin.per_contract`, the trade table, live intents and `step.roll`, W0967, the broker's hand cases, invariants, replay and planted bugs.
3. **Rust and the IR**: `chain.rs`, the broker block, the IR version and flag bit (the next free ones), snapshots, `Stream::update_chain`, goldens, Rust == Python, batch == live, no-allocation and fuzz generators.
4. **Order layer v2 and account rules** (§9): the follow-ups that 0036 and 0037 decide, such as new resting order kinds in the rescale list and contract limits in mini-equivalents.
5. **Validation** (D9, §8.3): the Momentum Sequence rerun on real NQ and MNQ chains in a new script. It needs the data of §8.3.
6. **Difference adjustment**, after 0020's phase 5 builds `BackAdjustedPrice`: `adjust="difference"`, with the level rule of D5 switched to differences under it.

## 11. Out of scope

- **A rule computed by the program** to decide the roll (D2, alternative c), and **rolling in pieces** over several bars.
- **Calendar-spread prices.** `roll_fill="spread"` charges a cost, but the spread market's own quotes aren't modelled.
- **Holding to expiry** and cash settlement at the final settlement price; **physical delivery**. A physically delivered contract's `first_notice` is respected as a deadline (§3.3), and that is all.
- **Daily settlement prices.** Equity is marked at each bar's close, not at CME's daily settlement (which variation margin uses). The difference is a few ticks a day and never changes a fill.
- **Several roots in one program**, spreads between them, and futures in `@portfolio` (0015). Each needs a chain per lane. This design's stage is per instrument, so it extends naturally, but nothing here specifies it.
- **Signals on one chain, fills on another** (NQ's signal trading MNQ). `with_futures` runs the whole program on MNQ instead, which on equal prices gives the same trades.
- **Contract specs Weir doesn't ship** (energy, rates, grains, other exchanges), beyond the `Spec` class the user fills in.
- **Diagnostic numbering.** This design owns W0240–W0243 and W0964–W0969. It uses W0240, W0241 and W0964–W0968. W0242, W0243 and W0969 are free for phase 6 or for 0036/0037's follow-ups.

## 12. Notes for the reviewer

- 0036 was read on `luc-113-order-layer-v2-design` at `4173e81` (PR #144), and §9.1 is checked against that draft. 0037 was read on `luc-114-account-rules-design` at `2e58da5`, and §9.2 matches that draft.
- The CME roll-date convention (eight days before expiry, the Thursday of the week before) and CME's open-interest publication time are stated from general knowledge of CME's practice and should be checked against CME's pages when phase 1 is built. Both are parameters, so a correction changes a default, not the design.
