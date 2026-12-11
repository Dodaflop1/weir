# Design: order layer v2 — stop entries, trade-aware rules, scaling in and out (LUC-113)

Status: **Proposed** (LUC-113, 11 December 2026). Docs only: nothing is built, and nothing should be built before the owner approves the decisions in §2. It extends the order layer ([0014](0014-order-layer.md)), the two exit slots ([0016](0016-two-exits-per-bar.md)) and fixed-point prices ([0002](0002-fixed-point-prices.md)), and it lifts three items of their "out of scope" lists: 0014 D1 (rules that read their own position), 0014 D4 / §9 and 0016 §9 (pyramiding and partial exits), and 0016 §9's "stop entries". IR versions and broker flag bits are written as "next free at build (IR 19+, bit 7+)": each phase takes the next ones when it merges. Warning codes come from the coordinator's allocation, W0230–W0235 (compile) and W0952–W0957 (runtime).

## Plain-language summary

Today a Weir strategy can only say "buy at tomorrow's open" or "buy if the price comes **down** to X". Most breakout traders say "buy if the price breaks **up** through X", and Weir can't express that. The bull-flag study had to buy at the next candle's open instead, which cost a typical trade about a tenth to a fifth of the amount risked on it. This document proposes the next version of the part of Weir that turns a strategy's decisions into trades, so that the trade in the backtest is the trade a trader would actually place. Every new feature is switched off unless a strategy asks for it, so every existing strategy keeps exactly the results it has today.

**Entries and stops**

1. **Breakout entries (D1).** A strategy can place a "buy stop": an order that waits and buys the moment the price rises to a chosen level (a "sell stop" for shorts, mirrored). If the market opens above the level, it buys at the open, as a real broker would.
2. **Breakout entries with a price cap (D2).** A "stop-limit" works like a buy stop but refuses to pay more than a second, higher price. If the market jumps straight past that cap, the order waits for the price to come back down to it.
3. **Orders that expire (D3).** A waiting order can be told to stay alive for a set number of bars and then cancel itself, and a strategy can cancel a waiting order on purpose. The bull flag's buy stop, for example, is only good for the next candle.
4. **Position size that changes (D4).** The size of each trade can be worked out bar by bar (for example "risk less when the market is wild") instead of being one fixed number for the whole test.
5. **Knowing the size before sending the order, in whole shares (D5).** A strategy can choose to fix its order size when it decides, from that bar's closing price, rounded down to whole shares or lots. That is what a real broker needs (you have to tell it how many shares to buy), and it is the missing piece for trading stocks through a real broker account.
6. **Stops that work on the entry bar (D6).** A strategy can choose to let its stop-loss and profit target act on the same bar that bought. Today they only start on the next bar, so a breakout candle that reverses straight through the stop is only stopped one bar later. It stays off by default, to keep today's results and TradingView's behaviour.
7. **Trailing stops that follow the trade (D7).** A trailing stop can follow the best price reached *since the purchase*, a set distance behind it, and never move backwards.
8. **Move the stop to the entry price (D8).** Once a trade has gone far enough in the trader's favour, the stop-loss can jump to the entry price ("breakeven"), so the trade can no longer lose. Today's breakeven option does something else (it moves the profit target), and it keeps doing that for strategies that already use it.

**Rules that know about the open trade**

9. **The strategy can see its own trade (D9).** A strategy's rules can ask: am I in a trade? Long or short? At what price did I buy? How many bars ago? How much am I up or down, in money and in multiples of what I risked? This makes rules like "get out if the trade hasn't worked after 10 bars" possible.
10. **Without peeking ahead (D10–D12).** A rule deciding at a bar's close sees the trade as it stands at that close, and any order it places can only fill on the next bar or later, so no rule can use information from the future. Weir checks this automatically and refuses a strategy that would go around in a circle. Strategies that use this run somewhat slower in backtests, and strategies that don't, run exactly as fast as today.

**Scaling in and out**

11. **Adding to a winning position (D13).** A strategy can buy more of something it already holds, up to a set number of times. Profit and loss are worked out from the average price paid, the way brokers report it.
12. **Taking profits in pieces (D14, D15).** A strategy can sell part of a position: for example half at a first target and the rest at a second one, or "sell a third at tomorrow's open".

**How it ships (D16–D19)**

13. **One piece at a time, most valuable first.** Breakout entries come first, tested on the bull-flag data; then the trade-management stops; then sizing; then the trade-aware rules; then adding and taking partial profits. Each piece is an opt-in that leaves older strategies untouched, and each is checked against the existing guarantees: the backtest equals live trading to the last digit, the two engines agree, and no rule can see the future.

## 1. Problem

The order layer (0014) can enter at the next open or with a resting limit, exit at the next open, at a stop or target bracket, or at the close, and reverse. Three gaps keep its trades from being the trades a trader would place:

- **No stop entries.** The bull-flag study (case study `case-studies/bull-flag/`, "Gaps in Weir found by this study") enters at the next open after the breakout candle instead of with the video's buy-stop at the previous candle's high, and measured the cost: a median **0.21 R per trade on 1-minute bars and 0.08 R on 5-minute bars** (0.18% of price on 1-minute bars). The mean is about zero, because a buy-stop would also have filled the breakouts that fell back. 0002 already says how a buy stop's level rounds on a tick grid (up), and the broker has no order that uses it.
- **Rules can't see the trade.** 0014 D1 kept the broker's state out of the rules ("revisit later"). Position-dependent behaviour exists only as broker policies (`when_in_position=`), brackets relative to the fill (`from_entry`), and the break-even trigger. Rules such as "exit after 10 bars in the trade", "trail from the highest high since the fill" or "move the stop to breakeven at +1 R" can't be written: a `scan` doesn't know when the fill happened or at what price. The Pine importer (0033 D9) refuses every variable computed from the position (P0301) for this reason, including TASC's fill detector.
- **One entry, one exit, fixed sizing.** No pyramiding or partial exits (0014 D4, 0016 §9; 0033 refuses them as P0302, P0303). Sizing takes constants only, and the quantity is computed at the fill, so a real-broker run can't send a `percent_of_equity`, `notional` or `risk` entry: its quantity isn't known when the order has to go out (0034 §3.6, which asks for "sizing at the decision, with lots" as its own engine design: §11 there, and the owner's decision 4 in its §12). 0021 D10 notes the broker has no lots.

Smaller gaps, same root: orders don't expire and can't be cancelled (a limit rests until replaced; 0033 refuses `strategy.cancel`, P0305); brackets never act on their fill bar (bull-flag README; 0016 D4 kept it); `breakeven=` pins the target, which is TASC's rule but not what most traders mean by breakeven.

**Goal:** close these gaps with every guarantee kept and tested: **backtest == live bit for bit**, **Rust == Python**, **no lookahead**, **no allocation or panic on the tick path** (0006 D6), and **old saved programs keep their outputs, IR text and fingerprint** (0006 D2). Every feature is opt-in and shippable alone; stop entries ship first.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | Stop entries | **`Orders(entry_type=stop(price))`, mirroring `limit()`.** The order rests from the next bar until it fills, expires (D3), is cancelled, or a new request replaces it. A buy stop fills **at the open if the bar opens at or above the level, else at the level if the high reaches it**; a sell stop is the mirror image. Slippage and spread apply as to every fill. On a tick grid the level rounds **up for a buy stop, down for a sell stop** (0002 §4.4's rule, already written for this case). Like a limit, it is placed even while in a position and fills only while flat, from the bar after the position closes. With `when_in_position="reverse"` it is refused (W0405), for 0016 §3.4's reason: a reversing stop would put the old position's bracket and the new entry on one intrabar path. | (a) **"Market if touched": a close beyond the level buys at the next open.** That is the bull-flag workaround; it is the thing being fixed. (b) **Allow reversing stop entries now:** needs 0016 §3.4's path rule for two intrabar levels on two positions; D6's path rule makes it possible later, but no strategy at hand needs it. |
| D2 | Stop-limit entries | **`entry_type=stop_limit(stop, limit)`.** A buy stop-limit (limit ≥ stop) is a buy stop at `stop` that won't pay more than `limit`: on its trigger bar, if the bar opens above `limit` (a gap past the cap), it becomes a resting limit at `limit` and fills at `limit` if the low comes back to it, on this bar or a later one; otherwise it fills exactly as D1's stop would (at the open if it opens between `stop` and `limit`, else at `stop`). Once triggered it stays a limit (state `triggered`) until it fills, expires or is replaced. A limit on the wrong side of the stop places nothing and is counted (W0955). | (a) **Refuse stop-limits:** Pine's `strategy.entry(stop=, limit=)` is one (0033 needs it), and it is the order a cautious breakout trader uses on a gapping small cap. (b) **Fill-or-kill on the trigger bar only:** not what brokers do (a triggered stop-limit works as a limit until it is cancelled). |
| D3 | Expiry and cancel | **`Orders(expire=n)` (a constant, 1 ≤ n ≤ 2^16): a resting entry is cancelled at the close of the n-th bar it could fill on, if unfilled; `Orders(cancel=...)` (a Bool series): cancel the resting entry at this close.** Bars are counted as the broker steps them with prices (a skipped NaN bar is not a chance to fill). `expire=1` is "good for the next bar only". The default (no `expire`) is today's: rest until filled or replaced. A cancel and a new entry request at the same close: the cancel applies to the old order, then the new one is placed. | (a) **Time in force in wall-clock time (GTD):** the model's only clock is the bars' (0034 D9); a runner enforces a bar count by cancelling, which 0034's order comparison already does when the model drops an order. (b) **Expiry as a series:** no use case, and it would need its own argument; the constant is a param. |
| D4 | Size as a series | **The sizing rules take series: `units(x)`, `contracts(x, point_value=)`, `notional(x)`, `percent_of_equity(x)`, `risk(x)`**, read at the decision close and kept with the order (as `stop` and `target` values are today, `pend_stop`). A NaN, zero, negative or infinite size at the decision places no order and is counted (W0952). A constant stays a param, so a strategy with constant sizing doesn't change. | **An `Orders(qty=)` field beside the decorator's rule:** two vocabularies for one thing, and `risk` sizing still needs the stop. Pine's per-order `qty=` maps to `units(x)`. |
| D5 | Sizing at the decision close, and lots | **Opt-in: `@strategy(size=..., size_at="decision", lot=...)`.** The quantity is computed at the decision close and fixed there: a market entry is priced at the close, a stop or limit entry at its own level (both ± the adverse costs, as today); `percent_of_equity` reads the equity at that close. **`lot=` (a constant, or a `Volume` input per instrument) rounds toward zero to a multiple of the lot**, read as an exact fraction with 0002's snap, as 0015 D8 does for portfolios; it applies with either `size_at`. A quantity that rounds to 0 places nothing (W0953). The fill never re-sizes, so the intent carries the quantity the model will fill (0034 §3.6). Without margin, a fill at an open above the decision price can spend more cash than there is: the cash goes below 0 and it is counted (W0954); with `margin=` 0022 D3's cut applies as today. Default `size_at="fill"` (today's rule). | (a) **Decision sizing for everyone:** changes the numbers of every `notional`/`percent_of_equity`/`risk` strategy. (b) **Price every decision-sized entry at the close:** wrong for a stop entry, whose `risk` size must come from the distance between its level and its stop. (c) **A cash buffer** (0015 D15): the single-instrument case can choose `percent_of_equity(99)`; one more knob for a counted rare event. |
| D6 | Brackets on the fill bar | **Opt-in: `Orders(exits_on_fill_bar=True)`.** The stop, the target and D8's breakeven then act from the fill on, along **TradingView's intrabar path**: open → the extreme nearer the open → the other extreme → close (`tv_exit_fill`'s tie rule, the replay matcher's polyline). An entry at the open checks the whole bar, exactly as a bracket does on later bars today; an entry filled inside the bar (a limit or stop) checks only the path after its fill point. Default off: today's rule (active from the next bar), which keeps the bits of every bracketed strategy and the TradingView parity of the ports (0016 D4). With `"reverse"` it needs the second exit slot (a reversal at the open, then a stop on the new position), so such a broker has 0016's 18 outputs. | (a) **On by default:** changes the bits of every bracketed strategy. (b) **0022's liquidation rule** (from the fill, both extremes count): it counts a low that came *before* a breakout's fill, so a stop-entry trade would be stopped on lows it never saw. It is right for a liquidation level (pessimistic on purpose) and stays there; §3.4 shows the difference. |
| D7 | Trailing stop measured from the fill | **`stop=trail(distance, activate=None)`**: the level is the best price since the fill minus `distance` (plus for a short), recomputed at each close, **never loosened**, active from the next bar (or on the fill bar's remaining path with D6, from `fill − distance`). `distance` is a `Price` series or `from_entry(r)` (a fraction of the fill price); `activate=` a level the price must trade beyond before the trail starts (TradingView's `trail_price`). "Best since the fill" counts only what the intrabar path places after the fill (§3.5). | (a) **Intrabar ratcheting** (Pine's `trail_offset`: the stop moves inside the bar): a second path assumption inside one bar, and TradingView's own result depends on its bar magnifier; out of scope (§11). (b) **Leave it to D9's trade state:** `trade.best - k * atr` works once D9 exists, but the built-in ships two phases earlier, works with `frozen=True`, and is one intent per bar live. |
| D8 | Breakeven that moves the stop | **`breakeven=Breakeven(trigger, moves="stop", offset=0)`:** once the price trades through `trigger` **in the trade's favour** (the high for a long; checked at each close from the fill bar, on the path after the fill), the stop is floored at `entry ± offset` for the rest of the trade: a later, looser stop from the rules can't undo it. `trigger` and `offset` take a price or `from_entry(r)`. **`breakeven=level` keeps today's meaning** (an adverse trigger that pins the target at the entry price, TASC's rule), and `Breakeven(trigger, moves="target")` names it. | (a) **Change `breakeven=`'s meaning:** breaks TASC and every saved program's bits. (b) **Leave it to D9:** as D7(b). |
| D9 | What the rules can read about the trade | **A strategy may declare one parameter of type `Trade`: `def s(open: Price, ..., trade: Trade) -> Orders`.** Its fields are series, as of the bar's close, after every fill of that bar: `position` (signed quantity), `side` (+1, −1, 0), `in_position`, `entry_price` (the average fill price), `bars` (bars since the first entry fill: 0 on the fill bar), `entries` (entry fills in this position), `filled` (an entry filled on this bar), `exited` and `exit_reason` (this bar's last exit), `open_profit` (`side · (close − entry_price)`, a price), `open_pnl` (money: the mark to market less the trade's entry commissions and financing so far), `open_r` (`open_profit / R`, with `R = |entry_price − stop|` at the end of the fill bar, NaN without a stop), `best` and `worst` (the most favourable and adverse prices since the fill, §3.5), `stop` and `target` (the levels in force on this bar), `pending` (the side of a resting or pending entry). All are NaN or 0 while flat, as stated per field in §4.3. | (a) **The broker's existing outputs, lagged one bar:** causal and free, but one bar late: a rule can't react to a fill at the bar it happened, and TASC's "filled now" is exactly that. (b) **A function call `position()`** instead of a parameter: the same thing, but a parameter is visible in the signature, so `weir explain`, `live()` and the Pine importer see that a strategy reads its trade. |
| D10 | How it fits the dataflow | **The broker becomes two nodes over one state: `trade` (the fills of bar t and the mark at its close) before the rules, `broker` (read this close's orders, place them for t+1) after.** Rules read `trade`'s outputs; `broker` reads the rules. Within a bar the graph stays acyclic; the loop from one bar to the next goes through the broker's state, as every stateful kernel's does. The split is the seam that `Broker.step` already has between "the open and the close" (§1.1 of 0016) and "the close: levels, orders, mark" (§3.1 there). | (a) **A feedback edge** (the strategy as a `scan` over broker state; 0014 D1's alternative): every rule becomes part of one recurrence, so the compiler's checks, the column schedule and `with_entries()` all see one opaque node. (b) **A restricted form only** (built-ins such as D7 and D8, no general reads): no cycle at all, and D7/D8 are exactly that, but "exit after 10 bars unless up 1 R" and TASC's fill flag can't be written. The two are layered: built-ins first (phase 2), the general form later (phase 4). |
| D11 | What it costs in the Rust engine | **The nodes on a path from `trade` to `broker` (the feedback region) run row by row; everything else stays in the column schedule.** At load, the parser finds the region (nodes reachable from `trade` that reach `broker`), checks it is closed (D12), and orders the program so the region is contiguous. The column schedule runs the nodes before the region over the block, then the region one row at a time (each node's `step`, as the row schedule does), then the rest over the block. The row schedule (live) is unchanged but for calling the broker's two halves at the two nodes' positions. Programs without `trade` take exactly today's path. Cost: the region runs at row-schedule speed (`bench/results.md`: 43–195 ns a tick for whole signals in the row schedule against 14–63 in the column schedule); the broker is already sequential, so the slowdown is bounded by the region's size and is measured in phase 4. No allocation on the tick path (the region's order is built at load), no new panic. | (a) **Row schedule for the whole program when `trade` is used:** simpler, but every indicator pays 2–4×. (b) **Block size 1 for the region via the existing loop:** the same result, with a dispatch per node per row that the dedicated loop avoids. |
| D12 | What may not read the trade | **Arguments the broker consumes before the trade state exists may not depend on this bar's `trade`: `exit_on_close`, `funding`, `borrow`, and with sleeves `_delist`.** Each is read during bar t's fills (a market-on-close fills at the close, before the mark; financing is charged at the close). Reading `trade` there is a cycle: **W0230**, with the hint `lag(trade.x, 1)`. Everything else (`entry`, `exit`, levels, sizes, `cancel`, margin rates, `open_volume`) is read after the fills and may read `trade`. | Allow them and let the broker see last bar's state: silently one bar late, which is the confusion W0230 exists to prevent. |
| D13 | Pyramiding | **`Orders(pyramiding=n)` (1 ≤ n ≤ 16, default 1 = today): a same-side entry while in a position adds to it, up to n entry fills per position.** `when_in_position` keeps its meaning for the *opposite* side ("ignore" or "reverse"). An add is sized by the size rule (D4, D5) and uses every entry type. **Accounting is by average price** (what brokers report): `entry_price` becomes the quantity-weighted average; `from_entry` levels are relative to it and re-placed at the close after an add; brackets already in force keep acting on the add's bar. At most one entry fill per bar, as today. On a tick grid the average is kept as an exact price only while the position has one entry fill (today's case); after an add it is a float price, with the arithmetic order specified (§3.7). | **FIFO lots per entry** (TradingView's trade list, `close_entries_rule="FIFO"`): per-entry prices, quantities and brackets are state that grows with n, and per-entry P&L differs from average-price P&L in the last bits even though the cash and equity are the same. A per-entry view of the trade list can be derived in Python from the fills, for comparison with TradingView (0033 D13), without changing the broker. |
| D14 | Partial exits | **Two forms.** **(a) `exit=part(x)`:** close the fraction `x` (a `Ratio` series in (0, 1]) of the position at the next open; `exit=True` stays "everything". **(b) Scale-out targets: `target=[leg(level, x), ...]`, up to 3 legs,** each a level (price or `from_entry`) with a fraction of the position; the last leg closes the rest. A leg fills once per position; legs' quantities are fixed when the position opens or adds (fraction × position, toward zero to the lot); a leg that rounds to 0 merges into the next (W0956). The stop always closes everything left. Each fill's realised P&L goes in its exit slot; the entry commissions and financing are subtracted in the slot of the fill that brings the position to 0 (0021 §3.3's rule, already built for capacity rests). | (a) **Partial stops** (several stop legs): rare, and the bound on exits per bar (D15) grows with them. (b) **Fractions of the original position** for `part(x)`: after a scale-out, "half" would mean different things on different bars; a fraction of what is held now is what a trader says. |
| D15 | Exits per bar, and the columns | **The number of exit slots is fixed by the params: 2 with 0016's conditions or D6 with "reverse", and 1 + K with K scale-out legs.** §3.8 proves the bound: a bar has at most one entry; at the open one exit (a reversal's close or a market partial exit); along the path at most K exits, the last of which leaves the position flat (the stop, or the last leg); a market-on-close only if the path didn't flatten it. Slots are filled by time, as 0016 D2. Each slot beyond 0016's two adds three columns (`exit3_price`, `exit3_reason`, `exit3_pnl`, ...), only for brokers that can use them; every other broker keeps exactly its 15, 18 or 22+ outputs. | **An event stream:** 0016 D1(a)'s reasons stand: the bound is known and small. |
| D16 | Combinations refused at first | **W0405, as 0016 did, each with its reason:** stop and stop-limit entries with "reverse" (D1); pyramiding or partial exits with `capacity=` (0021's carried rest would need a rule for a partly filled leg) or `margin=` (0022 D3's initial margin assumes a flat account at the entry); `Trade` with `@portfolio` (0015's node has no per-lane trade, §11). Sleeves are supported (each lane its own `trade`). Each refusal is lifted by its own later change, not in this design's phases. | Specify every combination now: each needs its own path or accounting rule, and nothing at hand uses them. |
| D17 | IR and compatibility | **Opt-in and invisible when off, per 0022 D14.** Each feature group sets its own broker flag bit (next free at build, bit 7+: entry orders, sizing, management, split, scaling), whose params, args and outputs follow in bit order (0022 §5.1); `trade` is a new op, present only when a strategy declares `Trade`. Each phase takes the next free IR version when it merges (IR 19+), written only for programs that use it. Constants stay params (D3, D4). Old programs keep their IR text, fingerprint, outputs, goldens and snapshots; a compatibility fixture proves it (0016 §10's method). Exit reasons gain no code: a trailing or breakeven stop is `stop`, a leg is `target`, a partial `exit` is `exit`. | A single "v2 broker" op: two kernels to keep equal for one state machine, and every saved program would have to choose. |
| D18 | Live | **The paper mirror stays a mirror** (0014 D2). Intents gain the new order types (`stop`, `stop_limit` with both levels, the bars left before expiry, a cancel), the decided quantity (D5), and the legs (D14); `expected_fills` lists every fill of a bar in time order (§3.3 of 0016, extended). Trade state is computed by the model, never from the venue (0031 D1, 0034 D8). | Read the trade state from the real account: the model would follow the venue, and `backtest(live.log)` would no longer reproduce a run (0031 D1). |
| D19 | Validation | **The bull flag with its buy-stop**, in a new folder that reads the study read-only (as 0021 §7 does): the same setups, the video's buy-stop at the previous candle's high with `expire=1`, with and without D6, against the next-open baseline. The study measured a median 0.08–0.21 R between the two prices; the new run should reproduce that difference trade by trade, and report what D6 changes. **TASC through `Trade`**, replacing its `breakeven` workaround and checking that 0033's P0301 example translates. | Change the bull-flag study itself: its files are hashed by the live shadow run (README "Pre-registration"), and its pre-registered rules can't change mid-run. |

## 3. Semantics

### 3.1 One bar, in order

0014 §4 and 0016 §3.1, with the new steps marked **new**. For each bar *t* with prices (a NaN bar is skipped as today: no fills, no decisions, the expiry counter doesn't move):

**`trade`'s half (the fills):**

1. **At the open, one of** (as today): a pending market entry (closing an opposite position first, reason `reverse`), **new:** or a same-side add (D13); a resting entry while flat — a limit, **new:** a stop, or a stop-limit (§3.2); a pending market exit, **new:** whole or a part (D14a); or the brackets of the position held.
   - **new:** with `exits_on_fill_bar` (D6), after an entry fill the brackets act on the rest of the bar's path (§3.4).
   - **new:** an add at the open, or a market *part* exit at the open, leaves the brackets in force acting on the rest of the position for the rest of the bar (the position existed before the bar). A whole exit or a reversal at the open skips them, as today.
2. **At the close:** a market-on-close, if a position is left (unchanged).
3. Financing, as 0022 §3.2 step 4 (unchanged).
4. **new:** the trade's running values: `bars`, `best`, `worst` (§3.5), and the mark. `trade`'s outputs are written here.

**`broker`'s half (the orders), reading this close's rules:**

5. Capacity's rest, margin rates (unchanged).
6. Level updates for the next bar: non-frozen stop and target re-read (unchanged); **new:** a trailing level ratchets (D7); **new:** `Breakeven(moves="stop")` is checked on the path after the fill (on the fill bar) or the whole bar (later bars), and floors the stop (D8); the old break-even pin (unchanged).
7. **new:** expiry: a resting entry placed at an earlier close whose counter reaches `expire` is cancelled; then `cancel` cancels a resting entry.
8. This close's entry request: placed or ignored by the policy and, **new,** `pyramiding`; a resting type keeps its level(s) and **new:** its expiry counter (0) and, with `size_at="decision"`, its quantity (§3.6).
9. A market exit request (whole, **new:** or a part).
10. The broker's per-bar outputs (unchanged columns, plus each set bit's).

Without the split (no `Trade`), the broker node runs 1–10 in one `step`, as today; the order of operations is identical, so the outputs are the same whether or not a strategy declares `Trade` (a test, §8).

### 3.2 Stop and stop-limit entries

For a buy (a sell is the mirror image, with high and low swapped and the comparisons reversed). `S` is the stop level, `L` the stop-limit's limit, both in ticks on a grid; `o, h, l` the bar's.

| Order | Bar | Fills at |
|---|---|---|
| stop `S` | `o ≥ S` | `o` (a gap through the level) |
| | `o < S ≤ h` | `S` |
| | `h < S` | nothing; it keeps resting |
| stop-limit `S, L` (`S ≤ L`), not yet triggered | `S ≤ o ≤ L` | `o` |
| | `o > L` | triggered; fills at `L` if `l ≤ L`, else rests as a limit at `L` |
| | `o < S ≤ h` | `S` (the path reaches `S` before any price above it, and `S ≤ L`) |
| | `h < S` | nothing |
| triggered stop-limit | | as a limit at `L` (0014 phase 5's rule) |

Prices then move by slippage and half spread against the trader; with capacity (0021), a fill at the open is capped by the open reference volume and one inside the bar by the bar's volume (0021 D1, unchanged). Rounding when placed: a buy stop rounds up (it is reached by a rise), a sell stop down; a buy stop-limit's limit rounds down (reached by a fall, as a buy limit), a sell's up. A placement with `L < S` (buy) or `L > S` (sell) after rounding places nothing and is counted (W0955). A ticked level is used as it is (0002).

### 3.3 Expiry and cancel

A resting entry (limit, stop, stop-limit, triggered or not) carries a counter `age`, set to 0 when placed. At step 7 of each later bar with prices, `age` goes up by 1, and if `age = expire` the order is cancelled. So with `expire=n` the order can fill on the first n bars after its decision, and on no other. A market entry has no expiry. `cancel` cancels whatever entry is resting at that close, before step 8 places this close's request. A new request still replaces a resting order (today's rule), and resets `age`.

A resting entry blocked by a position (placed while in a position, waiting until flat) ages like any other. A resting order fills only from the bar after the position closes (0014 phase 5), so an `expire=1` entry placed while in a position can never fill: it expires at the next close. This is stated, and tested, so nobody expects otherwise.

### 3.4 The intrabar path, and brackets on the fill bar

D6 uses the polyline that the replay matcher already models and `tv_exit_fill` already implies: **open → E1 → E2 → close**, with E1 the high if `h − o < o − l` (strictly; on a grid in ticks), else the low, and E2 the other extreme. An entry inside the bar fills at the first point of the polyline that reaches its level; the brackets then scan the polyline from that point, and the first level reached fills at the level (no gap is possible inside the bar). An entry at the open starts the scan at the open, which is exactly `tv_exit_fill` on the whole bar.

Example, a buy stop at 10.00 with a stop at 9.90, bar `o = 9.95, h = 10.20, l = 9.85, c = 10.10`. `h − o = 0.25 > o − l = 0.10`, so the path is 9.95 → 9.85 → 10.20 → 10.10. The entry fills at 10.00 on the second segment, after the low; the rest of the path never comes back to 9.90, so **the trade survives the bar**. 0022's liquidation rule (from the fill, both extremes) would stop it at 9.90 on a low that came before the fill. With `o = 9.95, h = 10.05, l = 9.80` instead, the path is 9.95 → 10.05 → 9.80 → close: the entry fills on the first segment and the stop at 9.90 on the second, in the same bar (two fills, one entry and one exit, which the existing slots hold).

0022's liquidation level keeps its own rule on the fill bar (pessimistic on purpose; changing it would change 0022's bits). Where a stop and the liquidation level are both live on a fill bar, the stop is checked on the path as above and the liquidation as 0022 does, and the earlier on the path wins; where they disagree it is because the liquidation rule counted an extreme from before the fill, and the liquidation wins, which is the conservative reading. Phase 2's tests include this case.

### 3.5 Best and worst since the fill

For a long, `best` is the highest price the path reaches after the first entry fill, and `worst` the lowest; for a short, the reverse. On the fill bar it is the extremes of the polyline from the fill point on (for an entry at the open, the bar's high and low; for a stop entry, which fills on a rising segment, at least the high); on later bars, the bar's high and low. NaN bars don't move them. An add doesn't reset them (they are the position's, not the add's). D7's trail reads `best`; `trade.best` and `trade.worst` expose them (the trade's maximum favourable and adverse excursion, as prices).

### 3.6 Sizing at the decision

With `size_at="decision"`, step 8 computes the quantity when it places the order:

- the price `P`: the close for a market entry, the level for a stop or limit, the stop level for a stop-limit (the price it fills at unless it gaps), each moved by `adv` against the trader as `_request` does today;
- `units(x)` / `contracts(x)`: `x`; `notional(x)`: `x / (price(P) · pv)`; `percent_of_equity(x)`: `(x/100) · equity_close / (price(P) · pv)`, with `equity_close` the equity just marked at step 4 (so cash plus the open position's mark: an add sized by equity sees it); `risk(x)`: `x / (|P − stop| · pv)`, the stop computed from `P` as `_request` computes it from the fill;
- then toward zero to the lot (0015 D8's rule, including its snap); 0 places nothing (W0953).

The quantity is stored with the order (`pend_qty`) and output in a new column, `entry_size`, so intents carry it. At the fill it is used as is: 0021's cap and 0022's initial margin can still cut it (each counted as today); nothing re-sizes it up. `size_at="fill"` keeps today's formula, with the lot applied after it.

### 3.7 Pyramiding

A same-side entry request while in a position, with `entries < pyramiding`, places an add (any entry type; with "ignore" an opposite-side request is ignored as today, with "reverse" it reverses). The add's fill:

```
q_new   = q + dq
basis   = (q · pv) · price(avg) + (dq · pv) · price(fill)     # in this order
avg     = basis / (q_new · pv)                                 # a float price from here on
cash   -= comm(dq, fill)
entry_comm += comm(dq, fill)
```

On a tick grid, `avg` is in ticks while the position has one entry fill (today), and a float price after the first add; `money_move` uses `(weight · (px − avg))` in prices once `avg` is a float. The formulas are specified here so the two engines agree bit for bit (0014 §5). `from_entry(r)` levels become `avg · (1 + side · r)`, re-placed at the close after the add (the add's bar keeps the old ones, step 1). `risk()` sizes the add alone, from its own price and the stop then in force. `trade.bars`, `best`, `worst` and R count from the first entry.

### 3.8 Partial exits, and the bound on exits per bar

A partial exit of `dq` units at `px` (before costs): `pnl = money_move(dq, px) − comm(dq, px)`; the position becomes `q − dq` at the same `avg`; the slot holds `px`, the reason and `pnl` (and, with entry commissions and financing, `pnl − entry_comm − fin` in the slot of the fill that brings the position to 0, as 0021 §3.3 does). `trades_from_bars` keeps one trade per position (flat to flat) with its fills as legs; `res.trades` gains `exit_qty`-style leg columns only for strategies that scale (0021 already has `exit_qty`).

**The bound** (D15). Fix a bar, and let K be the number of target legs (1 without D14b).

- (i) **At most one entry fill:** the open phase is one of its alternatives, and a market entry, an add and a resting entry are alternatives of it.
- (ii) **At most one market exit at the open,** `A ∈ {0, 1}`: a reversal's close, or a market exit (whole or a part). A bracket that fills at the open on a gap counts under (iii), not here.
- (iii) **The path:** let `p` be the exits of brackets on the bar (stop or legs, at the open on a gap or inside the bar). Each leg fills at most once per position and the stop closes everything, so either the path leaves the position flat (its last exit is the stop or the K-th leg) or it filled only partial legs, so `p ≤ K − 1`. Hence `p ≤ K`.
- (iv) **The close:** a market-on-close `c ∈ {0, 1}` fills only if a position is left, so `p + c ≤ K` (if `c = 1` the path didn't flatten, so `p ≤ K − 1`).

So a bar has at most `A + p + c ≤ 1 + K` exits, and **K + 1 slots** suffice. With K = 1 that is 0016's two slots. Today's broker is the case with no brackets after a fill at the open (`p = 0` when `A = 1` or an entry filled), which gives 0016's own bound. After a market *part* exit at the open the brackets keep acting on the rest of the position, on the rest of the bar (step 1), which is why `A` and `p` add. 0021's carried rest and 0022's liquidation are left out of the count because D16 refuses them with scaling; lifting that refusal means redoing this count with them.

### 3.9 Trade state, exactly

`trade` at bar *t* outputs the state after steps 1–4 of §3.1. While flat: `position = 0`, `side = 0`, `in_position = false`, `entries = 0`; `entry_price`, `bars`, `open_profit`, `open_pnl`, `open_r`, `best`, `worst`, `stop`, `target` are NaN; `filled`, `exited` and `exit_reason` describe the bar (a round trip within the bar shows `filled` and `exited` with the position flat). `pending` is the side of the entry pending or resting from the previous close (it may have filled on this bar: then `filled` says so). On a NaN bar every field keeps its value from the last bar with prices, except `filled`, `exited` (false) and `open_*` (NaN: no mark).

**Causality.** Every field is a function of the broker's state after bar *t−1*'s close and bar *t*'s fill-phase arguments (OHLC, `exit_on_close`, volume, financing), which W0106 and D12 keep free of anything decided at *t*'s close. The orders read at *t*'s close fill from *t+1*. The existing causality test (change any input after *t*; nothing at or before *t* changes) covers it unchanged, and a new hand case pins the one subtle point: a rule at *t* that reads `trade.filled` reacts to a fill at *t*'s open, and its order fills at *t+1*.

## 4. API

### 4.1 Orders

```python
from weir import (strategy, Orders, Trade, Price, Volume, stop, stop_limit, trail, Breakeven, leg, part,
                  from_entry, risk, percent_of_equity, lag)

@strategy(size=risk(100.0), size_at="decision", lot=1.0, costs=Costs(commission_per_unit=0.01))
def bull_flag(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
    setup = flag_ready(open, high, low, close, volume)          # the flag is complete at this close
    return Orders(entry=where(setup, 1.0, 0.0),
                  entry_type=stop(high),                         # buy stop at this candle's high
                  expire=1,                                       # good for the next candle only
                  stop=flag_low(low), target=day_high(high), frozen=True,
                  exits_on_fill_bar=True)
```

| Field / helper | Meaning |
|---|---|
| `entry_type=stop(price)` | D1. `price` a `Price` series (ticked or float), read at the decision close. |
| `entry_type=stop_limit(stop, limit)` | D2. |
| `expire=n` | D3, a constant. |
| `cancel=` | D3, a `Bool` series. |
| `exits_on_fill_bar=True` | D6. |
| `stop=trail(distance, activate=None)` | D7. `distance`: a `Price` series or `from_entry(r)`. |
| `breakeven=Breakeven(trigger, moves="stop", offset=0.0)` | D8. `breakeven=level` is `Breakeven(level, moves="target")`. |
| `pyramiding=n` | D13, a constant. |
| `exit=part(x)` | D14a, `x` a `Ratio` series in (0, 1]. |
| `target=[leg(level, x), ...]` | D14b, up to 3 legs; the last leg's `x` is ignored (it closes the rest). |

### 4.2 Sizing

`units`, `contracts`, `notional`, `percent_of_equity` and `risk` accept a series (D4). The decorator gains `size_at="fill" | "decision"` and `lot=` (a positive exact decimal constant, or the name of a `Volume` input with one lot per instrument, as 0015 D8). W0233 refuses a `lot` that isn't a positive exact decimal.

### 4.3 Trade

`Trade` is an annotation, like `Price`: a strategy declares at most one parameter of that type, which isn't an input column (W0231 otherwise, and also for `Trade` in a `@signal` or a `@portfolio`). Its fields:

| Field | Type | Flat |
|---|---|---|
| `position` | `Volume` | 0 |
| `side` | `Ratio` | 0 |
| `in_position`, `filled`, `exited` | `Bool` | false (`filled`/`exited`: this bar's) |
| `entries` | `Ratio` (a count) | 0 |
| `bars` | `Ratio` (a count) | NaN |
| `entry_price`, `best`, `worst`, `stop`, `target` | the strategy's price type | NaN |
| `open_profit` | `Price` (a float price difference) | NaN |
| `open_pnl` | `Notional` | NaN |
| `open_r` | `Ratio` | NaN (also with no stop) |
| `exit_reason` | `Category` (0014's codes) | this bar's |
| `pending` | `Ratio` | the side, or 0 |

Reading `open_r` in a strategy with no `stop=` is W0231 ("`open_r` needs a stop: R is the distance from the entry to the stop").

### 4.4 Results and live

- `res.bars` gains each set bit's columns; `res.trades` one row per position with leg columns when scaling (D14), else as today; `res.orders()` (new, derived in Python from the columns) lists each resting entry with its outcome: filled, expired, cancelled, replaced.
- `step.intents`: an entry intent is `{"kind": "entry", "type": "market" | "limit" | "stop" | "stop_limit", "side", "level", "limit", "qty", "expires_after"}` (fields that don't apply are absent); a cancel is `{"kind": "cancel"}`; legs are target intents with a `qty`; a trailing stop is a stop intent whose level moves bar to bar (the runner amends it, 0034 §3.1 step 5).

## 5. Engine plan

### 5.1 Python reference (`engine_py.py`, `orders.py`, `compiler.py`, `units.py`)

- `Broker`: the new bits' params and state, read through `broker_blocks` (0022 §5.1's scheme). New state, each saved only under its bit: `pend_type` (market, limit, stop, stop-limit) and `pend_stop` (the trigger level) and `triggered`; `age`; `pend_qty`; `trail` and `best`, `worst`, `bars`, `r_unit`; `entries`; `legs_done`, `leg_qty[3]`; `be_floor`. `step` is split into `fill(args)` (§3.1 steps 1–4) and `place(args)` (5–10); `step` calls both, so the unsplit broker is literally today's code path plus the bits' branches.
- `tv_path(o, h, l, ticked)` returns the polyline's four points; `tv_exit_fill` stays (it is the path from the open), and D6 and §3.5 use `tv_path` from a fill point. One function in each engine, tested against the replay matcher's polyline.
- `orders.py`: `stop`, `stop_limit`, `trail`, `Breakeven`, `leg`, `part`; `Orders` fields; the decorator's `size_at` and `lot`; the series path of the sizing rules; W0230–W0233, W0405's new messages; `fills()`, `intents()`, `trades_from_bars` and `res.orders()` for the new columns.
- `compiler.py`: the `Trade` annotation makes a `trade` node from the OHLC and the fill-phase args, and the `broker` node gets it as its first arg under the split bit; the feedback region and W0230 (§5.3); `engine="auto"` routes programs with an unbuilt Rust phase to Python, `engine="rust"` refuses them by name (0016 §10's pattern).

### 5.2 Rust (`broker.rs`, `ir.rs`, `batch.rs`, `stream.rs`, `panel.rs`)

- `Broker`: the same state as fixed fields (`leg_qty: [f64; 3]`), `fill` and `place` methods, the bits' params, args and outputs in bit order. `out` grows to the largest layout (fixed); `n_out()` from the params, as today. The module's lints (no `unwrap`, `expect`, `panic`, `unreachable`) stay. Every new state field is checked on `load` (counters in range, flags 0 or 1).
- `Op::Trade`: holds no kernel state; its outputs are written by `Broker::fill`. The parser checks that a `trade` node's only consumer that is a broker is exactly one `broker` line naming it, under the split bit, and that the broker's fill-phase args are the `trade` node's (so they can't differ).
- **The feedback region** (D11). At load: mark nodes reachable from `trade` and nodes that reach `broker`; their intersection, with `trade` and `broker`, is the region. A fill-phase arg of the broker inside it is a parse error (W0230's condition, for files written by hand). Reorder stably so the region is contiguous (legal, because nothing in the region depends on anything after it, and nothing before it depends on the region). `batch.rs`: per block, nodes before the region over the block; the region row by row (each node's existing `step` on one row, `trade` calling `broker.fill`, `broker` calling `place`), then the rest over the block. `stream.rs`: in node order, `trade` calls `fill` and `broker` calls `place`. Panels: per lane, the same. Nothing allocates per tick: the region bounds are two indices computed at load.
- `ir.rs`: one IR version per phase, next free at merge; `check_version` refuses a bit or the `trade` op below its version; the refused-version golden moves up.
- **C ABI:** nothing new. Outputs are counted per program; `trade`'s outputs cross only if the program lists them as outputs. `weir.h` and `docs/rust.md` list the new columns.

### 5.3 The compiler's checks

- **W0230** (D12): a fill-phase argument depends on the `trade` parameter at the same bar. Found by walking the argument's expression back to `trade` through nodes that don't delay (a `lag(·, k ≥ 1)` cuts the path, as do `scan`'s previous-state reads). The message names the argument and the field, and suggests `lag`.
- **W0231**: `Trade` misplaced or misused (§4.3).
- **W0232**: an order option out of range at compile time: `expire` outside 1..2^16, `pyramiding` outside 1..16, more than 3 legs, a constant fraction outside (0, 1], a constant negative trail distance, a constant stop-limit with its limit on the wrong side.
- **W0233**: `lot=` (§4.2).
- W0234 and W0235 are kept for phase 4 and 5 findings.
- Runtime, once per backtest each (counted per bar in a column where it matters to intents): **W0952** an entry not placed because its size was NaN, ≤ 0 or infinite; **W0953** an entry rounded to zero lots; **W0954** a decision-sized entry that took the cash below 0 (no margin); **W0955** a stop-limit with its limit on the wrong side; **W0956** a scale-out leg rounded to zero lots, merged into the next. W0957 is kept.

## 6. Where this meets other designs

- **0002 (fixed point).** Its rounding rule for a buy stop is used as written (§3.2). After a pyramid add, the average is no longer on the grid (§3.7); every fill price still is.
- **0016 (two exits).** D6 with "reverse" needs the second slot; D15 generalises the slot rule by time. 0016 §3.4's refusal stands for reversing stop entries (D1).
- **0020 (adjusted prices).** W0215's list of broker arguments that need a traded price gains `stop()`'s and `stop_limit()`'s levels, `trail`'s distance when a price, `Breakeven`'s trigger and offset, the legs' levels, and sizes in money or units (an adjusted price there sizes on the wrong scale).
- **0021 (capacity).** Stop entries are capped like limit entries (at the open by the open reference, inside the bar by the bar's volume); D5's decision quantity is the request that 0021 D10 caps. Scaling with capacity is refused for now (D16).
- **0022 (margin).** Decision sizing doesn't change D3's cut at the fill. Liquidation keeps its own fill-bar rule (§3.4). Pyramiding with margin is refused for now (D16).
- **0023 (events).** An event can drive a stop entry like any entry (0023 D9: on the bar clock, no new fill model).
- **0026 (fragility).** `worst_fill` (bit 5) prices every fill at a stop level at the bar's worst price: that includes stop entries (a buy stop at the high) and stop-limits before they become limits; a triggered limit keeps its level. `delay` (bit 6) delays the order args; its ring holds this design's placement-phase args too (sizes, entry levels, `cancel`, legs), so its width is the broker's placement-arg count, not 7. Trade state is never delayed: it is the broker's own state. The stressed programs keep their rule nodes, so a strategy with `Trade` is stressed the same way.
- **0031 (fill reconciliation).** A stop entry's raw price is its level, or the open on a gap (the matcher's existing rule for stops). Each leg and each add is its own model order, so the base id's `reason` includes the leg's index or the add's count, keeping ids unique within a bar.
- **0033 (Pine import).** What this unlocks, by refusal code: **P0305** (`strategy.entry(stop=)`, `(stop=, limit=)`, `strategy.cancel`, per-order `qty=` series) translate to D1, D2, D3 and D4; **P0302** (`pyramiding`) to D13, with a per-entry trade view for the trade-for-trade check (D13's alternative; equity matches, per-entry P&L differs only by FIFO); **P0303** (`qty`, `qty_percent`) to D14; **P0301**'s position-derived variables (fill detectors, bars-in-trade counters, break-even flags, `strategy.position_avg_price`, `strategy.opentrades.*` of the open trade) to `Trade` fields, which is what TASC needs. **P0304** (intrabar `trail_*`) stays refused (D7a); a close-updated `trail()` is not the same order, and the importer should not map one to the other without the user asking. `process_orders_on_close` stays refused (it is lookahead, W0106).
- **0034 (paper trading).** D5 is the "sizing at the decision, with lots" engine design that 0034 §3.6 and §11 ask for (the owner's decision 4 there): a real-broker run can then accept every sizing rule with `size_at="decision"`, which unblocks the Alpaca connector in its phase 5. New capability checks at the start (0034 §3.6): stop and stop-limit order types where the strategy uses them; for legs, linked reduce-only orders for each leg with the stop (one cancels the others' remainder), or a refusal. Expiry and cancel need nothing: the model drops the order, and the runner cancels what the model no longer wants.
- **0037 (prop-firm account rules, LUC-114), which reads this design.** They meet in four places. (1) **Trade state:** a daily-loss or trailing-drawdown rule written by the user reads `trade.open_pnl` and the account's equity; a rule enforced by the broker itself (a forced flatten) is 0037's to specify, and should be a fill-phase check like a liquidation, not a rule reading `trade` (D12 would refuse it as a cycle if it fed `exit_on_close`). (2) **Size limits** (max contracts) act on D5's decided quantity, before 0021's and 0022's cuts; 0037 should say where in §3.6's sequence its cap sits. (3) **Pyramiding and legs** count toward a max-position rule per fill (§3.7, §3.8). (4) **Exit reasons:** this design adds none, so 0037 can take the next code (8) for a rule-forced exit.
- **0038 (futures rolls, LUC-100).** A roll closes and reopens a position: if 0038 models it inside the broker it is a reversal-like pair of fills, and §3.8's bound must count it; D13's average price and D5's lots in contracts apply to the new contract. Nothing here decides how rolls work.

## 7. Compatibility

- **Old programs** (no new field, no `Trade`): no new param, arg, output, state or op; same IR version, text, fingerprint, outputs, goldens and snapshots (0022 D14's rule). A compatibility fixture, written on `main` before phase 1 (0016 §10's method: saved text and `to_text()` of a random corpus, outputs and trades on both engines, integer random-walk prices so the bits are the same on every machine), is checked unchanged after every phase.
- **New programs** are written at the IR version of the newest feature they use, and only then. An older engine reading them says "upgrade" (0006 D2's `UnsupportedVersion`).
- **Python:** `breakeven=level` keeps its meaning (D8); `exit=` keeps accepting a Bool; constants in sizing rules stay params (D4). `Result.bars` gains columns only for strategies that set a bit, filled empty in `Strategy._pad` as 0016 D3 did for the second slot.
- **The bull-flag shadow run** is not touched: its pre-registered strategy keeps the next-open entry, and its fingerprint excludes Weir's engine. Each phase changes the engine library's hash in `days.csv` (recorded by design there), not the rules fingerprint. A buy-stop variant of the bull flag would be a new pre-registration, not a change to this one.

## 8. Testing

- **The three guarantees on random programs** (0014 phase 3's and 0016's generators, extended per phase): random entry types, levels on and off a grid (coarse ticks make ties and gaps common), `expire`, `cancel`, size series with NaN and zeros, `size_at` both ways with lots, D6 on and off, trails, both breakevens, `Trade` reads in random rule positions, adds and legs. Each corpus **asserts its feature fires often** (as 0016 asserted its two-exit bars): stop fills at the open and at the level, stop-limits gapped past their cap and filled later, expiries, fill-bar stops, ratchets, adds, legs, bars with K + 1 exits. Then, bit for bit on every output: **Rust == Python**; **batch == live** (`Stream`, the Python row schedule, `backtest(live.log)`), with batch block sizes 1, 7 and 1024 for programs with a feedback region; **causality** (changing any input after *t* changes nothing at or before *t*).
- **The split is invisible:** every random strategy run with its broker split (a `Trade` parameter declared and read by a no-op rule) equals the unsplit run, bit for bit.
- **Invariants on every run:** every fill inside its bar's range or at the open on a gap; a buy stop never fills below its level, a sell stop never above; a stop-limit never fills beyond its limit; nothing fills after expiry or cancel; a trail never loosens; a breakeven floor never drops; `final equity = capital + Σ trade P&L + open mark`; exits per bar ≤ the slot count; at most one entry per bar; with `size_at="decision"`, every entry fill's quantity is its order's `entry_size` unless 0021 or 0022 cut it (counted).
- **Replay** (0014 §6): the naive matcher learns stop and stop-limit entries, expiry, cancel, D6's polyline from a fill point, adds and legs, and reproduces the trade list from the live intents alone.
- **Hand cases** written from §3.2–§3.9: §3.4's two worked bars; a stop-limit gapped past its cap that fills two bars later; `expire=1` blocked by a position (§3.3); a pyramid's average on a tick grid, with expected bits; a K = 3 scale-out with a market-on-close; `trade.filled` reacting on its fill bar; W0230 on `exit_on_close=trade.in_position`.
- **The feedback region:** its size and contiguity on hand programs; a program with stateful nodes inside it (a rolling mean of `open_pnl`); no allocation (`no_alloc.rs` with region programs); fuzz targets with fixed region programs; snapshots split inside a region.
- **Compatibility** (§7) and **new goldens** per phase (never regenerated), named at merge.
- **Planted bugs,** each caught and reverted, in both engines: a buy stop rounded down; a gap fill at the level instead of the open; a stop-limit filled above its cap; a stop-limit forgetting `triggered`; expiry counted on NaN bars; expiry off by one; D6's path started at the open for an intrabar fill; the near extreme chosen the wrong way; a trail that loosens; the breakeven floor lost on a later stop update; `best` including the fill bar's extreme before the fill; trade state written after the orders (one bar late); the region run columnwise; a decision size recomputed at the fill; lots rounded to nearest; an add's average in the other arithmetic order; the entry commission subtracted at a partial leg instead of the last one; a leg filled twice.
- **Benchmarks** (phase 4): a bracketed strategy with and without a `Trade` read, on 1M and 10M bars, both engines; the slowdown is reported in `bench/results.md`, not assumed.

## 9. Validation

- **Bull flag, buy-stop entry** (phase 1). A new folder, `case-studies/order-layer-v2/`, imports `case-studies/bull-flag/`'s pattern and study code read-only (0021 §7's pattern) and reruns both timeframes' headline variants with `entry_type=stop(high)` and `expire=1`, decided at the last flag candle's close, against the study's next-open run. It reports, per trade, the fill against the buy-stop price the study already computes, and checks that the median gap reproduces the study's 0.21 R (1-minute) and 0.08 R (5-minute); then the headline table with the buy-stop. The real-data run needs the owner's machine (Yahoo's bars aren't in CI); the tests run on synthetic candles.
- **Bull flag, fill-bar stops** (phase 2): the same run with `exits_on_fill_bar=True`, reporting the trades whose outcome changes (the README's "breakout candle that reverses through the flag's low").
- **Sizing** (phase 3): the bull flag sized by risk in whole shares at the decision, the README's caveat ("Ross Cameron sizes by risk"), against the fixed-sleeve run.
- **TASC** (phase 4): rewritten with `Trade` (its fill flag and bars-in-trade), bit for bit with the current port on synthetic data; 0033's P0301 TASC example translates when the importer adopts §6.
- **Pyramiding and partials** (phase 5): a synthetic strategy with known answers in CI; a real-data case is chosen then (none of the existing case studies scales in or out).

## 10. Phases

Each phase is a PR (or a Python PR then a Rust PR, as 0016 did) that leaves main green, takes the next free IR version and flag bit when it merges, and can ship alone.

1. **Stop and stop-limit entries, expiry and cancel** (D1–D3; the entry-orders bit): Python reference, Rust, goldens, the bull-flag validation (§9). The most valuable part: it closes the gap the study measured.
2. **Trade management in the broker** (D6–D8; the management bit): fill-bar brackets on the polyline, `trail()`, `Breakeven(moves="stop")`. No cycle, no schedule change.
3. **Sizing** (D4, D5; the sizing bit): size series, `size_at="decision"`, lots, `entry_size`. Unblocks 0034's real-broker runs for every sizing rule.
4. **Trade state** (D9–D12; the split bit and the `trade` op): the split broker, the feedback region in both schedules and panels, W0230/W0231, benchmarks, TASC.
5. **Pyramiding and partial exits** (D13–D15; the scaling bit): adds, `part()`, legs, the K + 1 slots, the trade table's legs, the per-entry view for 0033. Last, because it changes the broker's accounting most and no case study needs it yet (§12, question 3).

## 11. Out of scope

- **Intrabar trailing** (TradingView's `trail_offset` ratcheting inside a bar) and a bar magnifier.
- **Reversing stop or limit entries** (D1, 0016 §3.4).
- **OCO groups between entries** (Pine's `oca_*`), bracket-on-entry orders whose levels are relative to the *intended* price, and `strategy.order`.
- **Partial stop legs** (D14a), and partial fills of a leg with capacity, or pyramiding with margin (D16).
- **Trade state for `@portfolio`** (0015's node has per-lane positions, not trades), and FIFO lot accounting in the broker (D13).
- **Changing 0022's liquidation path on the fill bar** (§3.4).
- **Exits at a distance in ticks** (Pine's `profit=`, `loss=`; 0033 P0306): `from_entry` is a ratio. A tick distance is a `Price` offset from `trade.entry_price` once phase 4 exists.

## 12. Questions for the owner

1. **Fill-bar stops (D6): off by default?** Recommended: yes, so nothing changes for existing strategies and the TradingView ports stay exact. The bull-flag rerun shows both (§9). TradingView's own rule for a stop on its entry bar is checked against its Strategy Tester in phase 2 before the docs describe it.
2. **The trade list with pyramiding (D13): one trade per position, with legs?** Recommended: yes, with a per-entry FIFO view derived in Python for comparisons with TradingView. Equity is the same either way.
3. **Build phase 5 now or wait?** Recommended: design it now (here), build it after phases 1–4, when a strategy or the Pine importer needs it. 0014 D4 deferred pyramiding because no case study used it, and that is still true.
4. **Breakeven naming (D8):** `Breakeven(trigger, moves="stop")`, with `breakeven=level` keeping today's target pin. Recommended as written; the alternative is a separate field (`stop_to_entry=`), which is shorter but leaves two unrelated fields both called breakeven in the docs.
