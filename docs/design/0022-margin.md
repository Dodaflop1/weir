# Design: margin, liquidation and financing (borrow fees, perpetual funding)

Status: **Approved** by the owner (8 December 2026), with every decision as recommended. D8's deficit stays on the account (`deficit="owe"`). Proposed in LUC-83; nothing here is built yet. It extends the order layer ([0014](0014-order-layer.md)), the portfolio broker ([0015](0015-portfolio-broker.md)) and the two exit slots ([0016](0016-two-exits-per-bar.md)), and it replaces two items of their "out of scope" lists: 0014 §9's "funding and borrow costs" and 0015 §10's "margin mechanics" and "borrow costs beyond a flat rate". It is written next to two designs that touch the same code: **0021** (capacity and liquidity: fill sizes and price impact) and **0023** (as-of event joins). §7 says exactly where they meet. IR versions, warning codes and exit-reason codes follow the wave-1 coordinator's allocation (provisional: the next free number at build time wins): **IR 16**, warnings **W0914–W0916**, exit reason **7** (`liquidation`).

## 1. Problem

Three things flatter every result that shorts or uses leverage:

- **An account can go below zero and keep trading.** The strategy broker (0014) has no margin at all: a short with no stop loses without limit, and a fixed-size entry into a sleeve that has lost money borrows the difference. In [case study 3](../../case-studies/crypto-universe/), 28 reversing UT Bot sleeves and 244 reversing EWO/RSI sleeves (and 149 long-only EWO sleeves) reached zero or below; 110 EWO sleeves *end* below zero, DOGE's at −$560,670 on a $10,000 sleeve. LUC-69 made `stats()` honest about it (a ruined account's Sharpe stops at the ruin, W0910), but the account still carries those losses, which no broker would have let happen. The portfolio broker (0015 D6) liquidates only when equity reaches zero.
- **Shorts cost nothing to hold.** A real short pays a borrow fee every day it is open. 0015 has one flat `borrow_pct` per year for the whole portfolio; the strategy broker has nothing.
- **Perpetual futures pay no funding.** On Binance, a long perpetual pays the shorts (or is paid by them) every 8 hours. A strategy that holds longs through a bull market pays a material fraction a year; a short collects it. Neither shows in a Weir backtest.

**Goal:** an account that a broker would recognise, opt-in and exact:

- **initial and maintenance margin** per instrument, for single strategies, sleeves and portfolios;
- a **liquidation** rule when equity falls below the maintenance margin, at a stated price, with a stated fee, and a stated account afterwards;
- **short-borrow fees** and **perpetual funding**, constant or as data, charged on the equity curve when they are paid;

with every guarantee kept and tested: **backtest == live bit for bit**, **Rust == Python**, **no lookahead**, **no allocation or panic on the tick path** (0006 D6), and **old programs keep their exact outputs** (0006 D2): nothing changes unless a program asks for margin or financing.

This design is about **account limits and holding costs**. How much of an order the market can fill, and at what price impact, is 0021's.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | Margin model: what is a requirement? | **A fraction of the position's notional, per instrument, initial and maintenance.** `Margin(initial=0.2, maintenance=0.05, ...)` on the decorator gives constants for every instrument; `Orders(initial_margin=..., maintenance_margin=...)` and `Weights(...)` take per-bar `Ratio` series, so a per-instrument table or **any function of price** is an expression (`initial_margin=where(close < 5.0, 1.0, 0.5)` is a common broker house rule: no margin on low-priced stocks; a column per coin gives each Binance coin its own leverage limit). An optional `maintenance_short` covers brokers that margin shorts differently (FINRA's minimums are 25% of a long's value and 30% of a short's). Requirements are `0 < initial`, `0 ≤ maintenance ≤ initial` and `maintenance < 1`, checked at compile time for constants and per bar for series (§3.1: a bad series value is clamped and counted, W0916). | (a) **Built-in tables** (Reg T, Binance's notional brackets): brackets depend on the position's size, and rules can't read their position (0014 D1), so a table would need broker-side logic per venue that nobody can check against a spec. Notional brackets are out of scope (§11); a per-instrument series already gives each coin its lowest-bracket rate. (b) **A function of price only, no series:** can't express "this coin is 10×, that one 50×". |
| D2 | Which account is margined | **A strategy's account is margined on its own; with sleeves, each sleeve is its own isolated margin account. A portfolio is one cross-margined account.** That is the shape both nodes already have: each sleeve is its own broker with its own cash (0004 §10), a portfolio has one shared cash (0015 D5). | **Cross margin across sleeves** (one sleeve's profit holds up another's loss): every sleeve's step would read every other sleeve's equity in the same bar, which is the cross-lane coupling 0015 D12 rejected for the same reason, and it would break each sleeve's equality with its instrument run alone (0016 D6's check). An account that wants shared collateral is a `@portfolio`. |
| D3 | Initial margin: what happens to an entry that needs more than the account has? | **It is cut to the largest quantity the equity supports, and counted.** At an entry fill the broker requires `equity_after_commission ≥ initial · |q| · price` (§3.3); a larger entry is reduced to the bound (**W0914**, once per backtest with the count and first bar; `live().capped`). A cut that only makes room for the entry's own commission (the request fits `i · |q| · px ≤ E` before commission) is applied but neither counted nor warned, so `percent_of_equity(100)` at `initial=1` stays silent. An entry when equity ≤ 0 places nothing (counted as W0914). A portfolio scales every weight of a rebalance by `1 / Σ initial_i·|w_i|` when that sum exceeds 1, after `max_gross` (0015 D4) and before the cash buffer (D15 there), counted as **W0915**. | **Refuse the entry** (a venue rejects an order above buying power): `percent_of_equity(100)` at `initial=1` would be refused every time by its own commission, and a fixed $10,000 entry into a sleeve with $9,990 would simply vanish. Cutting is what a sizing rule that respects buying power does, and the count says how often it bit. |
| D4 | Liquidation trigger, strategies | **On the bar's adverse extreme, through an exact liquidation level.** With one position, equity is linear in the price, so the price at which equity meets the maintenance requirement is a level `L` computed in closed form (§3.2). `L` joins the bar's path as a stop that is **always active, including on the bar the position filled** (a bracket is not, 0014 §4.3): a gap through `L` liquidates at the open, a touch at `L`; with a bracket stop on the same side, whichever the path reaches first fills (`tv_exit_fill`'s rule, unchanged). | **On the close:** a daily bar hides the intraday spike that a real exchange liquidates on. On case study 3 (§9.2) a close-only check still leaves 28 reversing UT Bot sleeves and 146 reversing EWO sleeves ruined; on the extreme, none is ruined by a price move. **On the close and the extremes, without a level** (liquidate at the extreme): fills at a price worse than the one that triggered it, on every bar. |
| D5 | Liquidation trigger, portfolios | **At each close, on the marks; liquidated at the next fill** (0015's existing liquidation path, with the threshold moved from `equity ≤ 0` to `equity < maintenance`). The portfolio has no high or low (0015 §3), and in a cross-margined book the lanes' extremes don't happen at the same moment, so a sum of extremes would liquidate on a loss that never existed. The check also runs at the open, after the fills. | **Require `high` and `low` and sum each lane's worst price:** a liquidation rule that fires on a fiction. **Intrabar levels per lane:** the level of a cross-margined account depends on every lane at once, so it isn't a level. Portfolios on daily bars should say this is optimistic; §9 measures the gap for strategies. |
| D6 | Liquidation price and fee | **At `L` (or the open on a gap), moved by slippage and half spread like any exit, plus the commission, plus `liquidation_fee_pct` of the notional** (Binance's own liquidation example charges a 1% clearance fee for BTCUSDT; stock brokers charge a flat fee or none). `liquidation_fee_pct` has no default: `Margin` requires it, so no venue's number is assumed silently. The exit's reason is `liquidation` (code 7). A liquidation is **forced**, like a delisting close: never capped by 0021's volume budget and never carried to a later bar, with 0021's impact charged at its real participation (§7.1). | **At the bankruptcy price** (equity exactly 0, what an isolated perpetual effectively takes): too harsh for a stock broker, and expressible here as a fee equal to the maintenance rate. **At the extreme:** D4. |
| D7 | Full or partial | **Full: the whole position** (a strategy, or a sleeve), **or every position** (a portfolio). Deterministic, needs no rule for how much, and is what an isolated perpetual does. | **Partial** (TradingView's emulator closes four times the shortfall; Binance steps down notional brackets): needs a rule for how much and, in a portfolio, which lanes first. A later option on the same node (§11). |
| D8 | The account after a liquidation | **Strategy and sleeve:** flat, the pending market exit dropped, levels cleared; it **keeps trading** from its next entry signal with what is left, through D3's initial margin (so an account at or below zero never enters again). **Portfolio:** every position closed at the next fill; it **rebalances again at its next rebalance** if its equity is positive; at or below zero it stops for good, as 0015 D6. **A deficit** (a gap past the bankruptcy price) **stays on the account** by default (`deficit="owe"`, the account owes it, as with a stock broker; `stats()` reports the ruin, LUC-69); `deficit="forgive"` floors the equity at zero at the liquidation (a perpetual's insurance fund) and counts the amount forgiven. **A choice for the owner:** a deficit can also come from D10's funding rule, which charges a position liquidated intrabar the rest of its bar's funding. On case study 3 with real funding that takes 17 UT Bot and 9 EWO sleeves slightly below zero (worst −$2,738; §9.2). Keep `"owe"` as the default (conservative: those sleeves show as ruined) or make `"forgive"` the default for perpetuals; this design recommends `"owe"`. | **Stop trading after any liquidation** (0015's bust rule, extended): a margin call isn't an account closure, and a sleeve's whole later history would hinge on one bar. **Forgive by default:** flatters exactly the accounts this design is about. |
| D9 | Borrow fees | **`borrow_pct` per year on short notional, accrued at each close for the time since the previous bar, on the short held at that close, at the close** (0015 §11's rule, so one rule for both nodes). Constant on the decorator, or a per-bar series `Orders(borrow=...)` / `Weights(borrow=...)` (percent per year) for hard-to-borrow names. **A NaN borrow rate means "not borrowable"**: a short entry (or a short weight) is refused and counted, and a short already open accrues at the constant. `cash_pct` charges leveraged longs on the borrowed cash (`max(0, units·price − equity)` for a strategy; negative cash for a portfolio). | **Hourly discrete accrual** (Binance margin charges at the start of each hour): differs from continuous accrual by at most one hour's interest per position, and needs a clock finer than the bars. **Borrow availability as a separate input:** NaN already says it with no new column. |
| D10 | Funding: rate and schedule | **A rate and a mark per funding event. Each event is charged `rate × mark × units` on the position held across it; per bar, `units × fillna(new_sum(rate * mark), 0)`, 0023's statement of the same charge.** Which bar an event belongs to is 0023's visibility rule, `t + bar ≥ known_at`, with `bar` the declared bar length (0018, 0023). **A settlement exactly on a bar's end (`known_at = t + bar`) is visible on that bar and charged on that bar's position, before the next open's fills**: that is how exchanges settle, and what the visibility rule implies. **The position held across an event inside a bar is the position after the bar's open fills**: a market-on-close exit or an intrabar exit (a stop, a target, a liquidation) in that bar doesn't escape the bar's events. The mark is the event's own (Binance's funding-history API returns each settlement's mark price). An event table without marks (Binance's monthly archive files have none) gets the bar's close as each event's mark, the only price bar data has at or after the event: exact for a settlement on the bar's end. **NaN products are skipped and a bar with no event charges 0**, so a NaN rate counts as 0 (`new_sum` is NaN on a bar with no event; `fillna` makes it 0). **Constant:** `funding_pct=0.01, funding_every="8h"`: events on a UTC grid (Binance's 00:00, 08:00, 16:00), counted per bar with integer arithmetic on the timestamps by the same rule. **Data:** `Orders(funding=...)` / `Weights(funding=...)`, a per-bar `Price`: the funding per unit held, `fillna(new_sum(rate * mark), 0)`, with rates as fractions (Binance publishes 0.0001 for 0.01%). Until 0023 is built (IR 17) that is a plain series: 0023's interim pandas column, bit-identical to `new_sum`, or `weir.margin.funding_per_bar(events, bars, bar=...)` built on it; after it, the expression itself (§7.2). | **The position held at the close** (this design's first draft): a strategy that exits on the close never pays any of the bar's events, and on daily bars every event of the day is inside the bar. **Continuous accrual** (rate × Δt / 8 h, every bar): a position held only between two events pays a funding nobody charged it; on 15-minute bars it charges every bar instead of every 32nd. **The position at each event's own time:** bar data doesn't say when an intrabar exit happened. |
| D11 | Sign convention | **A positive funding rate means longs pay shorts:** `cash −= units · Σ rate · mark`, `units` signed, so a short with a positive rate is paid. Borrow is always a cost to shorts (`cash −= rate · Δt · max(0, −units) · price`); `cash_pct` always a cost to borrowed cash. The cumulative outputs `funding`, `borrow` count **costs as positive** (as 0015's `costs` and `borrow`), so a short collecting funding drives `funding` negative. | **Rates quoted from the short's side:** every venue quotes perpetual funding from the long's side. |
| D12 | On the equity curve | **Cash moves at the close the charge belongs to,** so the equity of that bar includes it, as 0015 does for borrow. A strategy's `trade_pnl` **includes the financing charged while the trade was open**, so 0014's identity `final equity = capital + Σ trade P&L + open trade` still holds; `funding` and `borrow` (cumulative) say how much of it was financing. | **Report the cost beside the curve without touching cash:** the flattered curve stays the headline. **Charge at the trade's exit:** the curve jumps at exits, and drawdowns while a short bleeds are understated. |
| D13 | Live | **Everything is an output column, so `backtest(live.log)` reproduces it** (0014 D2's paper mirror). Per bar: `liq_price` (the level for the next bar, like `stop`), `maintenance` (the requirement at the close), `funding`, `borrow`. A liquidation is an exit with reason `liquidation` in `expected_fills`; `Step.margin` gathers equity, requirement and level; a portfolio's liquidation intents are 0015 §13's, now also raised by a maintenance breach. Funding and borrow series are inputs, so they are in the log. The venue's own liquidation engine is not Weir's: §6 says what to compare. | **Let the venue's fills drive the account** (read real liquidations and funding back in): the live account would no longer be a function of the logged inputs, which is the guarantee. |
| D14 | IR and compatibility | **Opt-in, and invisible when off.** Without `margin=` or a financing argument, no param, arg, output or state changes: same IR text, fingerprint, outputs and snapshots (0006 D2, checked by a compatibility fixture as 0016 did). With them, the node carries **one flag word** (§5.1), shared with 0021 and 0020, saying which optional blocks follow; the margin block is **appended** to the broker's and the portfolio's params, and the node gains its margin args and outputs, and the program is written at **IR 16** (provisional, by the coordinator's build order: 0019 is 14, 0021 15, this design 16, 0023 17, 0020 18; the next free version at build time wins). A reversing broker with margin has **two exit slots** even without market-on-close (a reversal at the open and a liquidation of the new position intrabar are two exits; §3.2), extending 0016 D3's arity rule. | **Always the new layout in the new IR:** every program saved after the change would change text and fingerprint for empty columns (0016 D3's argument). **A new op** (`margin_broker`): two names for one kernel. |
| D15 | Testing | **Hand-computed liquidations, fees and funding (§8.1), the three guarantees on random programs with a corpus biased to liquidate often, invariants on every run, and planted bugs** in both engines. | Random tests only: a liquidation formula wrong by the commission term would pass every equality test, since both engines would share it. |
| D16 | Validation | **Case study 3's reversing UT Bot and EWO/RSI rerun with margin and financing** in two settings: a Binance-like cross margin (3×, maintenance 10%, 10% a year to borrow the coin) and Binance perpetuals (5×, maintenance 2.5%, 1% liquidation fee, each coin's real funding history). Report sleeves liquidated, account Sharpe, return and drawdown, and the gap to a close-only check. A throwaway prototype did this before the design (§9). | Synthetic data only: it can show the code works but not whether margin changes the study's conclusions. |

## 3. Semantics

### 3.1 Terms

- **Notional** of a position: `|units| · price` (0002 §4.4's money on a tick grid; times `point_value` for contracts, as in 0014's sizing).
- **Equity** of a strategy at price `p`: `cash + units · (p − avg)` (0014's mark, with `cash` the realised account). Of a portfolio: `cash + Σ units · mark` (0015 §4.2).
- **Maintenance requirement:** `m · notional` with `m` the maintenance rate (`maintenance_short` for a short, if given), read at the previous close; for a portfolio `Σ m_i · |units_i| · mark_i` in lane order with Neumaier compensation (0015 D11).
- **Bad values.** A NaN in a margin series falls back to the decorator's constant on that bar. A series value outside `0 ≤ maintenance ≤ initial`, `initial > 0`, `maintenance < 1` is clamped into range (`initial` to at least 1e-6, `maintenance` into `[0, min(initial, 1 − 1e-6)]`) and counted in its own counter, `clamped` (**W0916**, once per backtest with the count and first bar; `live().clamped`), not with the fixed-point overflows, so neither engine raises on the tick path and a clamp is never mistaken for a tick overflow. A NaN funding rate is 0 (D10); a NaN borrow rate is "not borrowable" (D9).

### 3.2 One bar of a strategy with margin

0014 §4's order, with the steps marked **new**. A bar with a NaN open, high, low or close is skipped as today (no fills, no charges: the next bar's charges cover the time since the last bar that wasn't skipped).

1. **At the open:** a pending market entry (closing an opposite position first, reason `reverse`), or a pending market exit, or (when flat) a resting limit, as today. **New:** an entry goes through D3's initial margin (§3.3).
2. **Intrabar** (**new** in part): if a position is open, its liquidation level `L` is computed from the state after step 1:
   ```text
   long  (u > 0):  L = (u·avg − cash) / (u · (1 − m))
   short (u < 0):  L = (cash + s·avg) / (s · (1 + m))      s = −u
   ```
   On a tick grid `L` is rounded to the grid **against the trader** (up for a long, down for a short: liquidated a tick early rather than late), with 0002's `level_to_ticks`. `L` then joins the bracket check as an always-active stop: the path rule of `tv_exit_fill` decides which of stop, target and `L` fills first; a bracket stop exactly at `L` wins the tie (the trader's own order). A long whose `L ≤ 0` can't be liquidated (an unlevered long); a short's `L` is always positive.
   - **Fill:** `L` (or the open, on a gap), moved by `adv` against the trader like every exit; commission as for any fill; then `liquidation_fee_pct · notional` at the fill price. Reason `liquidation` (7). The whole position, in one fill: forced, so 0021's budget never caps it and nothing is carried; with 0021 on, its impact is charged at the fill's real participation, which can exceed the cap (§7.1).
   - **Which slot pays what.** The trade's financing (step 4), the liquidation fee and the entry commission are all subtracted in the slot whose fill brings the position to 0 (0021's rule for the entry commission). A liquidation is full, so that is always its own slot.
   - **Deficit:** with `deficit="forgive"`, if the cash after the fill and fees is negative, it is set to 0 and the amount forgiven is counted.
   - Brackets are still not active on their fill bar; **`L` is.** A position opened at the open can be liquidated in the same bar: one entry and one exit, a round trip.
3. **At the close:** a market-on-close exit, as today.
4. **Financing** (**new**), charged at the close (cash moves here), for this bar:
   ```text
   funding  = u_open · G                                      G = fillna(new_sum(rate · mark), 0), per unit (D10)
   borrow   = b · (t − t_prev) / YEAR · max(0, −units) · c     b = borrow rate per year (D9)
   carry    = k · (t − t_prev) / YEAR · max(0, units·c − equity_before)   k = cash_pct per year
   cash    -= funding; cash -= borrow; cash -= carry
   ```
   `u_open` is the position after step 1's fills (D10: the position held across the bar's events, whatever exits later in the bar); `units` is the position held now, after step 3, for the time-accrued charges, as 0015 accrues borrow. In that order, each rounded once, `YEAR` = 365.25 days in µs (0015's constant). `t_prev` is the previous bar that wasn't skipped; on the first bar nothing accrues. A settlement on this bar's end is in `G` and so is charged on this bar's `u_open`, before the next open's fills. Constant funding computes `G` as `rate · n · c`, with `n` the grid's settlements visible on this bar (the same inequality on the timestamps) and `c` the close. The amounts go to the trade that held the position (an open trade's running financing, or, for a trade that closed in this bar, its closing slot's P&L), and to the cumulative `funding` / `borrow` outputs. A trade closed intrabar can therefore end with a little less than its liquidation left it, or below zero: `deficit=` applies to that too (§9.2 measures it).
5. Levels, break-even, this bar's orders, and the mark to market, as today. **New:** `liq_price` (the level computed from the state now, for the next bar) and `maintenance` are written.

**Two exits.** Step 2 adds one possible exit. A bar can now hold: a reversal at the open, the new position's liquidation intrabar; or a reversal at the open and a market-on-close (0016). Not three: a liquidation is full and forced (nothing is carried to the close or to a later bar), so after it the position is flat and nothing fills at the close. So 0016's two slots stay complete; they are needed whenever the policy is `reverse` and either market-on-close or margin is on (D14).

**The trade table.** 0016 §3.3 orders a bar's fills as "slot 1 unless it is a `close`, the entry, slot 1 if it is a `close`, slot 2". A liquidation in a bar with an entry is always of the new position (a pending entry while holding the same side is ignored, and an opposite one closes the old position at the open), so `liquidation` is placed **after the entry**, like `close`. The rule becomes: an exit with reason `close` or `liquidation` in slot 1 comes after the bar's entry.

### 3.3 Initial margin at an entry

At an entry fill at price `px` **before impact** (the open, or the limit, moved by slippage and half spread; 0021's impact is not yet applied), with `E` the equity just before the entry (after any reversal's close, so for a reversal, the realised cash), the entry needs

```text
E − commission(q, px)  ≥  i · |q| · px          i = initial (or initial_short) at the decision close
```

With 0014's commission `rate·|q|·px + unit·|q| + per_order`, the largest quantity is

```text
q_max = (E − per_order) / (px · (i + rate) + unit)       (0 if E − per_order ≤ 0)
```

and an entry above it is cut to `q_max` (W0914, unless the cut only removes the commission, D3). On a ticked or lotted instrument the cut is rounded toward zero, as 0015 D8 rounds. A resting limit entry is checked the same way when it fills. `risk()` sizing computes its quantity first, then the cut applies.

**The order at an entry** (the coordinator's decision, shared with 0021): (1) the strategy's size; (2) this margin cut, at the price before impact; (3) 0021's volume cap; (4) 0021's impact. Steps 3 and 4 only shrink the quantity or move its price, so the check of step 2 is the one stated in the invariant (§3.6).

**Impact can push the initial margin past its limit, and that is tolerated.** The cut is at the price before impact `px`; the fill is at `px · (1 + δ)` for a buy (δ is 0021's impact as a fraction of the price), so the requirement `i · |q| · px · (1 + δ)` can exceed the equity by a factor of at most `1 + δ`. With 0021, an entry's participation is capped, so `δ ≤ k · sqrt(max_participation)` (3.2% at `k = 0.1` and a 10% cap); without 0021, δ = 0 and there is no overshoot. The overshoot is not counted as W0914 and nothing is cut again: a venue checks buying power when the order is sent, at the price it can see, which is the price before impact. **The maintenance check still holds exactly, on the fill bar itself**: `L` is computed from the actual fill, with `avg` the post-impact fill price (§3.2 step 2, D4), and it is active on the bar the position filled, so an entry whose impact takes it past maintenance is liquidated on that bar by the same rule as any other position, not at a later check. The alternative, re-checking at the next close and cutting the position there, would add a second, forced trade that no strategy asked for and no venue makes.

**Partial fills.** `per_order` is charged once per fill. Under 0021 an entry is one fill (its rest is cancelled, not carried), so `q_max` holds one `per_order`. If an entry ever fills in several pieces, each piece is checked on its own against the equity after the previous pieces, with its own `per_order`, so a commission on each partial fill is always covered.

For a **portfolio**, at the rebalance decision, after `max_gross`'s cap: if `Σ i_j · |w_j| > 1` (lane order), every weight is multiplied by `1 / Σ i_j·|w_j|` (W0915), then by `1 − cash_buffer`. The solve of 0015 §5.3 then runs as today. A long-only cash account with `max_gross ≤ 1` needs no margin: `Margin` on it is accepted, and it changes nothing as long as every `initial ≤ 1`.

### 3.4 The portfolio row

0015 §4's row, changed in three places:

- **Step 6 (borrow) becomes financing:** per lane, the funding on the units held after the row's open fills (D10), at the mark, and the borrow on the short notional, at that lane's rates (series or constants), then the carry on negative cash; each summed in lane order with Neumaier compensation and taken from cash once.
- **New, after the account is marked (step 8):** with margin, if `equity < maintenance` and the account isn't already liquidating, flag a liquidation: pending orders are dropped and every position is closed at the next fill (0015 §4.1 step 3), each fill paying its commission plus `liquidation_fee_pct` of its notional. The bust check (`equity ≤ 0` stops for good) is unchanged and runs after it.
- **After a liquidation completes** (every lane flat), the account is no longer liquidating, and if its equity is positive its next rebalance trades as usual (D8). The same check runs at the open after the fills, since a fill at a gapped open can breach maintenance before the close.

### 3.5 Causality

Nothing a rule can read changes. Margin and financing are fill rules applied by the broker: the rates are inputs read at or before the bar they apply to, the level for bar *t+1* is computed from the state at the close of *t* plus the fills at *t+1*'s open, and an intrabar liquidation reads *t+1*'s open, high and low as a stop does. A funding value for bar *t* holds the events visible at the end of bar *t* (0023's `t + bar ≥ known_at`), which is the moment it is charged: it is data about the bar, as the bar's close is. Rules can't read the broker's outputs (0014 D1), so `liq_price` can't leak into a decision.

### 3.6 Invariants

- No position is held at a close with `equity < maintenance` when the price path from that bar's extremes passed `L`: every breach either liquidated intrabar or is a close-time breach caused by step 4's financing, which liquidates at the next open.
- After any entry fill, `equity − commission ≥ initial · |q| · px` with `px` the fill price **before impact** (to 1e-12 relative; §3.3's order); at the price after impact the requirement exceeds that equity by a factor of at most `1 + δ`.
- With `deficit="forgive"`, equity is never below zero after a liquidation; with `"owe"`, equity below zero only follows a gap past the bankruptcy price (the open beyond the price where equity is 0), or a liquidated position's funding for the rest of its bar (D10).
- `final equity = capital + Σ trade P&L + open trade's mark`, financing included in the trades.
- Σ funding over a long and a short of the same notional on the same bars is zero.
- No liquidation leaves a position open, and no liquidation is ever carried to another bar.

## 4. API sketch

```python
from weir import strategy, portfolio, Orders, Weights, Costs, Margin, Price, Ratio, Notional, percent_of_equity

# A perpetual on Binance: 5x, 2.5% maintenance, 1% liquidation fee, real funding from a column
@strategy(size=percent_of_equity(100), costs=Costs(commission_pct=0.05),
          margin=Margin(initial=0.2, maintenance=0.025, liquidation_fee_pct=1.0),   # deficit="owe" by default
          bar="1D")                                                                   # funding events per bar (D10)
def ut_perp(open: Price, high: Price, low: Price, close: Price, funding: Price) -> Orders:
    sig = ut_bot(high, low, close)
    return Orders(entry=sig, when_in_position="reverse", funding=funding)          # per unit: Σ rate · mark over the bar's settlements

# A stock short at a broker: Reg T, 3% a year to borrow, none for unborrowable names (NaN)
@strategy(size=percent_of_equity(50),
          margin=Margin(initial=0.5, maintenance=0.25, maintenance_short=0.30, liquidation_fee_pct=0.0),
          borrow_pct=3.0, cash_pct=6.0)
def mean_rev(open: Price, high: Price, low: Price, close: Price, borrow: Ratio) -> Orders:
    return Orders(entry=..., borrow=borrow,                                        # % a year per bar, NaN = no borrow
                  initial_margin=where(close < 5.0, 1.0, 0.5))                     # a function of price: no margin below $5

# Constant funding with no data: 0.01% every 8 hours on Binance's grid
@strategy(..., margin=Margin(initial=0.1, maintenance=0.02, liquidation_fee_pct=1.0),
          funding_pct=0.01, funding_every="8h", bar="15min")

# A long/short portfolio, cross-margined
@portfolio(long_only=False, max_gross=2.0,
           margin=Margin(initial=0.5, maintenance=0.1, liquidation_fee_pct=0.5),
           borrow_pct=5.0)                                                         # replaces 0015's borrow_pct when margin= is given
def long_short(t: Time, open: Price, close: Price, funding: Price) -> Weights:
    return Weights(w, rebalance=..., funding=funding)

res = ut_perp.backtest(panel)
res.bars[["liq_price", "maintenance", "funding", "borrow"]]
res.trades.query("reason == 'liquidation'")
res.counts          # capped entries (W0914), scaled rebalances (W0915), clamped margin values (W0916), refused shorts, forgiven deficits, liquidations
```

- **`Margin(initial, maintenance, liquidation_fee_pct, *, initial_short=None, maintenance_short=None, deficit="owe")`**: rates as fractions (Binance's "20×" is `initial=0.05`), the fee in percent like `Costs`. All three of the first are required.
- **Decorator arguments:** `margin=`, `borrow_pct=` (percent a year), `cash_pct=` (percent a year), `funding_pct=` (percent per event) with `funding_every=` (a duration on a UTC grid), `bar=` (the bar length; required when any funding is given, and checked against the data's spacing in a backtest: a mismatch warns). `@portfolio`'s existing `borrow_pct` keeps its 0015 meaning (shorts and negative cash) when `margin=` is not given; with `margin=` it means shorts only and `cash_pct` covers the cash.
- **Series fields** on `Orders` and `Weights`: `initial_margin=`, `maintenance_margin=` (`Ratio`, fractions), `borrow=` (`Ratio`, percent a year, NaN = not borrowable), `funding=` (`Price`, the funding per unit held, `fillna(new_sum(rate * mark), 0)`: 0 on a bar with no event, as 0023's interim column is; a NaN value is read as 0). Units are checked as for every field: a funding in percent per year is a unit error only if the user declared it so; the names and the docstrings carry the convention, and W0403's hint names it.
- **Financing without margin** is allowed (`borrow_pct=` alone charges a short its fee with no liquidation), and margin without financing.

## 5. Engine plan

### 5.1 Python reference (`engine_py.py`, `orders.py`, `portfolio.py`, a new `weir/margin.py`)

- **`Broker`**: params grow by an appended block when margin or financing is on: `initial`, `maintenance`, `initial_short`, `maintenance_short`, `liq_fee`, `deficit`, `borrow` (fraction a year), `carry` (fraction a year), `funding_rate` (fraction per event), `funding_every` (µs), `bar` (µs), behind the flag word below. Args grow by `t` (hidden `_t`, as 0015's borrow), `initial_margin`, `maintenance_margin`, `borrow`, `funding` (an empty slot is a constant NaN, as in 0015). New state: `t_prev`, the open trade's financing, cumulative funding and borrow, the counters (capped, refused shorts, forgiven). New outputs: `liq_price`, `maintenance`, `funding`, `borrow`, and exit reason code **7** = `liquidation` (1–5 exist: stop, target, exit, reverse, close; 0021 takes 6 for `rest`). `u_open` is a per-step field, not state. `step` follows §3.2; `tv_exit_fill` gets the level as one more adverse level, not a new path rule.
- **The flag word** (one scheme for every optional broker block, shared with 0021 and 0020). A broker or portfolio line with any optional block writes, after its fixed params (and the tick pair, which 0021 always writes), one param holding a whole number below 2^53 whose bits say which blocks follow, in bit order:

  | Bit | Value | Block | Params (in order) | Args (in order, after today's 11) | Outputs | First IR | Owner |
  |---|---|---|---|---|---|---|---|
  | 0 | 1 | capacity | 3: `max_participation`, `k`, `open_from` | 3: the open reference volume, `volume`, `delist` | the broker has 22: 0016's 18, then `entry_req`, `exit_qty`, `exit2_qty`, `impact` | 15 | 0021 (D13 there) |
  | 1 | 2 | split adjustment | 0020's | 0020's | 0020's | 18 | 0020 |
  | 2 | 4 | margin | 6: `initial`, `maintenance`, `initial_short`, `maintenance_short` (NaN = same as long), `liq_fee`, `deficit` (0 owe, 1 forgive) | 2: `initial_margin`, `maintenance_margin` | 2: `liq_price`, `maintenance`; and the two exit slots of 0016 with the `reverse` policy | 16 | this design |
  | 3 | 8 | financing | 5: `borrow`, `carry` (fractions a year), `funding_rate` (fraction per settlement; 0 = none), `funding_every` (µs; 0 = none), `bar` (µs) | 3: `t`, `borrow`, `funding` (per unit, `Price`; D10) | 2: `funding`, `borrow` (cumulative) | 16 | this design |
  | 4 | 16 | cash dividends | 0020's | 0020's | 0020's | 18 | 0020 |
  | 5–52 | | reserved: must be 0 | | | | | |

  A bit set in a file below its first IR is refused at load with 0006's version message, as `Broker::check_version` refuses two exits below IR 10; a reserved bit is a `Parse` error. The portfolio line uses the same word and the same bits, each with that node's own counts (0021 §6 for bit 0; §3.4 here for bits 2 and 3: the same params, the margin and financing args per lane, and the account outputs `maintenance`, `funding`, `liquidations`).

  Each set bit's params follow in bit order, so a line's param count is fixed by its flags, and the parser checks it. The optional args follow the same order (an unused slot is a constant NaN), and so do the optional outputs. The parser reads the flag word first and derives every count from its bits, never from a line's length. A program with no bits set writes no flag word, so its line is unchanged (D14). Margin and financing are separate bits because either works without the other (§4).
- **`Portfolio`**: §3.4, with the same appended params and per-lane args (`initial_margin`, `maintenance_margin`, `borrow`, `funding`), and account outputs `maintenance`, `funding`, `liquidations`.
- **`orders.py` / `portfolio.py`**: `Margin`, the decorator arguments, the series fields, the counters and warnings, `trades_from_bars`'s rule for `liquidation` (§3.2), `Step.margin`, `PortfolioStep.account["maintenance"]`.
- **`weir/margin.py`**: `funding_per_bar(events, bars, bar=)`: the funding per unit for each bar, `fillna(new_sum(rate * mark), 0)`, from an events frame (instrument, known_at, rate, and mark if the venue gives one; otherwise the bar's close is each event's mark, D10). It is built on 0023's interim pandas column, so it is bit-identical to `new_sum` by 0023's own guarantee: the same rule (`t + bar ≥ known_at`), no rounding of event times, NaN products skipped. It exists only until IR 17; then it is the oracle that the engine's expression is tested against (§7.2). It does not go in `weir.research`, which the bull-flag shadow run hashes.

### 5.2 Rust (`broker.rs`, `portfolio.rs`, `ir.rs`)

- Mirrors Python method for method, with the same arithmetic order. The level formula, the clamp of bad series values and every division are guarded so that no input panics: `L` with `1 − m ≤ 0` is impossible after the clamp; `s = 0` never reaches it (a position is non-zero); an infinite or NaN `L` is "no level". The module's lint rules apply.
- **No allocation:** the new state is fixed-size per broker and per lane, written when a lane is added, as 0015's arrays are; the financing sums are scalar accumulators.
- **IR 16** (provisional, the coordinator's order; the next free version at build time wins). It is cumulative; a program is written at it only if it uses margin or financing. The parser checks the params at load: finite, in range (`0 < initial`, `0 ≤ maintenance ≤ initial`, `maintenance < 1`, fees and rates ≥ 0, `deficit` 0 or 1, durations positive when funding is on, the flag word's reserved bits 0). An older engine refuses the file with 0006's version message.
- **Snapshots:** the node's state grows by the block above only for programs that have it. The snapshot format stays version 1 (its layout is per node, and the fingerprint covers the params, so a margin program's snapshot can't be restored into another program). Both engines write the same bytes, checked as for 0015 §12.
- **C ABI:** nothing new. The outputs are counted per program, so the new columns cross like any output.

## 6. Live

- **What a step reports.** `Step.values` gains `liq_price`, `maintenance`, `funding`, `borrow`. `Step.margin` = `{equity, maintenance, level, ratio}` where `ratio = equity / maintenance`, the number a venue shows as "margin ratio". `expected_fills` gains `{"kind": "liquidation", "price", "pnl"}` in §3.2's order. A portfolio's `PortfolioStep` gains `account["maintenance"]`; its liquidation intents are 0015 §13's (`Intent(-units, 0.0, "liquidation")`), raised now by a breach as well as a bust.
- **Inputs.** A funding or borrow series is an input like any other: the caller sends it with the bar (`update(..., funding=...)`), and it is in `live.log`, so `backtest(live.log)` reproduces every charge. With 0023, funding arrives on an event feed and the join assigns it to bars (§7.2). The constant forms need nothing but `t`.
- **Backtest == live** holds by construction: every number is an output of the node, from logged inputs. The test of 0015 §13 (`backtest(live.log) == live`, through the Assembler, with late ticks) runs on programs with margin and financing.
- **Against the venue.** Weir is a paper mirror (0014 D2). A real exchange liquidates on its own engine, usually on a **mark price** (an index of several venues), not the last trade, and in steps; it charges funding at its own mark price. So the live account and the venue's can differ, and the design reports what to compare: `liq_price` against the venue's liquidation price (a gap means the margin parameters are wrong), each `expected_fills` liquidation against the venue's, and the cumulative `funding` against the venue's funding history. A difference is a measured model error, like slippage in 0014 D2, not a broken guarantee.

## 7. Where this meets the parallel designs

### 7.1 0021 (capacity and liquidity)

0021 decides how much of an order fills and at what impact; this design decides whether the account may hold it and what holding it costs. The wave-1 coordinator settled where they meet, and both documents state the same rules:

1. **A liquidation is forced, like a delisting close** (0021 D7): never capped by the volume budget and never carried to a later bar, with 0021's impact charged at its real participation (which can exceed the cap, counted in 0021's `over_cap`). So a liquidation is one fill of the whole position, and §3.2's "nothing fills at the close after it" holds. The same goes for a portfolio's liquidation fills: 0021 caps and cancels a rebalance's rest, but a liquidation fills in full.
2. **The order at an entry:** (1) the strategy's size; (2) this design's margin cut, at the price before impact; (3) 0021's volume cap; (4) 0021's impact (§3.3). The invariant of §3.6 is stated at the price before impact.
3. **Cost accounting with 0021's split exits:** financing, the liquidation fee and the entry commission are subtracted in the slot whose fill brings the position to 0 (0021's rule, as 0021 suggested; for a liquidation, being full, its own slot). 0021 charges the commission per fill, which `q_max` already assumes. Under 0021 a trade can close over several `rest` fills; its financing keeps accruing to it until the last one. `q_max` reserves one `per_order` commission per fill (§3.3).
4. **A portfolio rebalance:** D3's margin scale acts on the weights before 0015's cost solve; 0021's impact enters the solve's cost function.
5. **The IR:** one flag word (§5.1), bit 0 for 0021's block, bits 2 and 3 for this design's; IR 15 is 0021's and IR 16 this design's, cumulatively. Exit reason 6 is 0021's `rest`, 7 this design's `liquidation`.

Holding costs (funding, borrow, carry) never touch a fill price, so 0021 has no say in them.

### 7.2 0023 (as-of event joins)

Funding rates are events: a time, an instrument, a rate, published by the venue at the funding instant. This design needs from 0023:

1. **An event input** per instrument, independent of the bars, carried in the live log.
2. **A window aggregate, not only an as-of value:** the **sum** of the events that become visible on each bar. 0023 provides it as `new_sum(rate * mark)` (its §8.1): NaN products are skipped, and a bar with no event is NaN, which `fillna(…, 0)` makes 0 (D10). 0023 states the charge as `units × fillna(new_sum(rate * mark), 0)` with `units` the position after the row's open fills; this design's §3.2 step 4 is that formula. "The last rate as of the close" is not enough: a daily bar holds three funding events.
3. **The boundary rule:** a settlement exactly on a row's end (`known_at = t + bar`) is visible on row *t* and charged on that row's position, before the next open's fills. Both documents state it this way; nothing extra is needed from the join.
4. **Timestamps that drift:** Binance's funding files stamp many settlements a few milliseconds after the hour. This design doesn't round them: 0023's rule applies to the times as published. In the archive (2,210,352 settlements), 225,080 of the 526,565 at midnight (43%) are stamped up to a minute after 00:00, so on daily bars they are charged on the next day's bar (on the position after that day's open fills). §9.2 measures the effect on case study 3: under 0.3% of the funding total.
5. **Lateness live:** a funding event is known at its instant, which is a bar's close; the bar's sum must be final when the bar closes, or the event joins the next bar by 0023's lateness rule, the same way in backtest and live.

**Until then**, a constant (`funding_pct`, `funding_every`) or a plain per-bar series (0023's interim column, through `weir.margin.funding_per_bar`) covers every use. When IR 17 lands, `fillna(new_sum(rate * mark), 0)` computed by each engine on Binance's real files must equal `funding_per_bar` on every bar of case study 3's panel, bit for bit, which is the acceptance test of the switch. Both apply the same inequality with no rounding and the same NaN rule, so the test holds at the boundaries by construction, and hand cases pin them: a settlement at exactly `t + bar` (charged on this bar's position, before the next open's fills), one at `t + bar + 1 ms` (the next bar), one at exactly `t` (the previous bar), an event with a NaN rate among non-NaN ones (skipped), and a bar with no event (charged 0).

## 8. Testing

### 8.1 Hand cases (both engines, exact values written out)

- **Short liquidated intrabar:** $10,000 cash, short 100 units at 100, maintenance 10%. `L = (10,000 + 100·100) / (100 · 1.1) = 181.8181…`. The bar opens at 150 and trades to 190: the fill is at `L`, the P&L `−100 · 81.8181… = −8,181.82`, the fee at 1% `181.82`, the cash after `1,636.36`; equity at `L` was exactly 10% of the notional (`1,818.18` of `18,181.82`).
- **The same short gapping through:** the bar opens at 200: the fill is the open, P&L −10,000, fee 200, cash −200 with `deficit="owe"`, 0 with `"forgive"` (200 forgiven, counted).
- **Long, ticked:** `L` rounded up to the grid; a low exactly at the rounded level liquidates, a tick above it doesn't.
- **Liquidation on the fill bar:** an entry at the open and a liquidation in the same bar; the trade table lists the entry first.
- **Reversal then liquidation:** a reversal at the open (slot 1, `reverse`), the new position liquidated intrabar (slot 2), on a reversing broker without market-on-close: it has 15 outputs today and two exit slots once margin is on (D14).
- **Stop and level on the same side:** a stop nearer the open fills as `stop`; a stop beyond `L` never fills; a stop at exactly `L` fills as `stop`.
- **Initial margin:** `percent_of_equity(100)`, `initial=1`, 0.1% commission: the entry is cut to `E / (px · 1.001)` and **not** counted (only the commission was cut); `initial=0.5` with a request of 3× the equity: cut to `E / (px · 0.501)` and counted (W0914); a fixed $10,000 entry into a sleeve with $1,800 at `initial=1/3` is cut to $5,400 of notional (less the commission term).
- **Funding:** long 2 units, three events in the bar of rates +0.0001, +0.0002, −0.00005 at marks 50,000, 49,000 and 51,000: `G = 5 + 9.8 − 2.55 = 12.25` per unit, so the long pays 24.50 and a short of the same size receives 24.50; with no marks in the table, each mark is the close (50,000): `G = 12.5`, 25.00. A settlement at exactly the bar's end is charged on this bar's position, before the next open's fills (a reversal at the next open doesn't change who pays it); one stamped 1 ms later is charged on the next bar. An event with a NaN rate is skipped; the other two still count. A position opened at the bar's open pays the bar's events; one closed in the bar by a stop, a liquidation or a market-on-close pays them too (the position after the open fills); one closed at the bar's open pays none. A bar whose rate is NaN charges nothing.
- **Borrow:** short 100 at 50, 10% a year, one day: `0.1 · (1 / 365.25) · 5,000 = 1.36893…` (one day is `86,400·10⁶ µs` over `YEAR`); a NaN borrow rate refuses a short entry and leaves a long entry alone.
- **Portfolio:** a long/short book breaching maintenance at a close (not at zero): liquidated at the next open with fees, then rebalanced at the next rebalance; a book breaching at the open after a gap.
- **Impact past the initial margin:** `initial=0.5`, equity 10,000, no commission, a buy of 300 units requested at an open of 100: cut to 200 units at the price before impact (W0914). With 0021's impact at δ = 2% the fill is at 102, so the requirement is `0.5 · 200 · 102 = 10,200`, 2% over the equity: tolerated, not counted, nothing cut again. With maintenance 0.1, `L = (200 · 102 − 10,000) / (200 · 0.9) = 57.78`, from the post-impact average 102, and it is active on the fill bar: a low of 57.70 on that bar liquidates the position there, a low of 57.80 doesn't. A planted bug computing `L` from the pre-impact 100 (`L = 55.56`) is caught by the low of 57.70.
- **Clamps:** a maintenance series value above `initial`, and one of 1.5, are clamped and counted in `clamped` (W0916), not in `overflowed`.
- **With 0021:** a liquidation on a bar whose volume is a tenth of the position fills in full, with impact at participation 10, counted in `over_cap`; the margin cut happens before the volume cap (a hand case where the other order gives different bits).
- **Constant funding grid:** 15-minute bars, events every 8 h: exactly every 32nd bar is charged, and on daily bars three events a bar.

### 8.2 The three guarantees

The random generators of 0014 phase 3, 0004 phase 5, 0016 §6 and 0015 §8 draw margin (constants and series, sometimes NaN or out of range), financing (constant, series, NaN borrow) and both deficit rules, on random OHLC with spikes and gaps. Entries are biased to lever up and the data to spike, and **the test asserts the corpus holds at least a few hundred liquidations**, including on fill bars, after reversals (two-exit bars), through gaps past the bankruptcy price, and portfolio liquidations followed by a rebalance. Then, bit for bit on every output: **Rust == Python**; **batch == live** (`Stream`, `PanelStream`, the Python row schedules, `backtest(live.log)` through the Assembler with late ticks); **causality** (changing anything after *t* leaves every output at or before *t* unchanged); **snapshots** split at random bars, including mid-trade with financing accrued and right after a liquidation. The no-allocation, robustness and fuzz generators draw margin programs too.

### 8.3 Compatibility

A fixture of saved text, `to_text()`, fingerprints, outputs and snapshots of random programs without margin, written on main before phase 1 (as 0016's `two_exits_compat.json`), must be unchanged on both engines after every phase. Every golden runs unchanged. New goldens (never regenerated): one strategy and one panel with every case of §8.1, one portfolio.

### 8.4 Invariants and replay

§3.6 on every random run, checked by code written apart from the kernels; the replay matcher (0014 §6, 0015 §13) learns `L` and liquidations from §3 alone and reproduces `expected_fills`; `funding_per_bar` against a loop over the events in `Fraction`s.

### 8.5 Planted bugs (each caught, then reverted)

The liquidation checked on the close instead of the extreme; the level computed with the maintenance on the entry price instead of the current price; `L` rounded with the trader on a tick grid; the level inactive on the fill bar; the funding sign flipped; funding charged on the position at the close instead of after the open fills (a market-on-close escapes it); a settlement on the bar's end charged after the next open's fills; the bar's close used as the mark when the events carry one; a NaN product propagated instead of skipped; funding charged on the position after the next open's fills; an event on a boundary given to the next bar; event times rounded before the visibility test; a NaN funding rate propagated into cash; borrow charged on longs; financing left out of `trade_pnl` (the P&L identity); the initial margin checked before a reversal's close; `deficit="owe"` flooring at zero; a liquidation placed before the entry in the trade table; a portfolio's maintenance summed in value order; a portfolio that stops for good after a maintenance liquidation; a liquidation size capped by a participation limit, or its rest carried (with 0021); the margin cut applied at the price after impact; a commission-only cut counted as W0914; a clamp counted as a tick overflow.

## 9. Validation: case study 3 with margin and funding

### 9.1 The prototype

A throwaway script (not committed, per this issue's rules) replayed case study 3's two reversing strategies with margin before this design was written:

- **Data:** the study's own panel, rebuilt with its `fetch_data.py` (every Binance USDT spot pair, daily, 2020-01 to 2026-10, delisted pairs included), and every USDⓈ-M perpetual's funding history from Binance's public archive (`data/futures/um/monthly/fundingRate/`, 8-hourly rates as fractions).
- **Orders:** Weir's own backtest of each strategy (the study's `ut_bot_reversing_panel` and `ewo_reversing_panel`, no costs, as published) gives every sleeve's `next_entry` and `next_exit` at each close. Rules can't read their position (0014 D1), and both strategies' signals alternate, so a liquidated sleeve receives the same orders. The script's small per-sleeve broker follows §3.2–§3.4 (market fills at the open, reversals, the delisting close, `L` on the adverse extreme, D3's cut, financing at the close). **With margin off it reproduces every Weir sleeve's equity on every bar** (relative 1e-9) and the README's numbers (28 and 244 ruined sleeves, +4.3% and −8.1% a year), so the differences below are margin and financing alone. The close-only variant flags a breach at the close and liquidates at the next open, with the same fee.
- **Settings:**
  - *Spot cross margin:* initial 1/3 (3×), maintenance 10% (close to Binance cross margin's liquidation at a margin level of 1.1, total assets over debt; the exact rule wasn't checked against Binance's current page), liquidation fee 1%, borrow 10% a year on shorts.
  - *Perpetuals:* initial 20% (5×), maintenance 2.5%, liquidation fee 1%, each coin's real funding history where a perpetual existed that day, and none where it didn't (counted). Each settlement goes to the daily bar by 0023's rule as published (no rounding) and is charged on the position after that bar's open fills, at the close (D10 as revised).
  - Each also with the check on the close only (D4's alternative), with constant funding (0.01% every 8 h, Binance's interest-rate floor), and with margin but no fees, to separate the effects.

### 9.2 Results

Daily bars, 709 coins, January 2020 to October 2026, no trading costs (as published, and as the README's ruined-sleeve counts). "Liquidated" counts sleeves with at least one liquidation; "ruined" sleeves whose equity reached zero or below; the Sharpe is the account's, daily, over 365 days (`weir.research.stats`).

**UT Bot, reversing** (100% of the sleeve's equity per entry, so never more than 1× at entry):

| Setting | Sleeves liquidated (liquidations) | Ruined | Account return (per year) | Sharpe | Max drawdown | Financing |
|---|---:|---:|---|---:|---:|---|
| No margin (today; the README) | 0 | 28 | +33.1% (+4.3%) | +0.29 | −33.7% | none |
| Spot cross margin, margin only | 143 (197) | 0 | +35.6% (+4.6%) | +0.31 | −30.3% | none |
| Spot cross margin, with fee and borrow | 143 (197) | 0 | +18.4% (+2.5%) | +0.22 | −31.1% | borrow $1,046,482, liquidation fees $27,024 |
| The same, checked on the close only | 38 (39) | 28 | +10.9% (+1.5%) | +0.18 | −39.2% | borrow $1,100,772; 1,161 entries refused on equity ≤ 0 |
| Perpetuals, real funding | 106 (137) | 17 | +30.0% (+3.9%) | +0.28 | −32.9% | funding paid $340,004; 300 entries refused on equity ≤ 0 |
| The same, charged on the position at the close, times rounded (first draft) | 106 (137) | 0 | +30.1% (+3.9%) | +0.28 | −32.8% | funding paid $340,948 |
| Perpetuals, no funding | 106 (138) | 0 | +35.2% (+4.5%) | +0.30 | −34.0% | none |
| Perpetuals, constant 0.01% per 8 h | 105 (137) | 0 | +39.8% (+5.0%) | +0.32 | −33.6% | funding **received** $275,027 |

**EWO/RSI, reversing** (a fixed $10,000 per entry, so a sleeve that has lost money levers up):

| Setting | Sleeves liquidated (liquidations) | Ruined | Account return (per year) | Sharpe | Max drawdown | Entries cut by initial margin | Financing |
|---|---:|---:|---|---:|---:|---:|---|
| No margin (today; the README) | 0 | 244 | −43.6% (−8.1%) | **+0.31** | −87.0% | 0 | none |
| Spot cross margin, margin only | 297 (1,189) | 0 | −16.8% (−2.7%) | −0.37 | −27.9% | 1,315 | none |
| Spot cross margin, with fee and borrow | 302 (1,210) | 0 | −20.0% (−3.2%) | −0.45 | −29.9% | 1,336 | borrow $192,879, liquidation fees $65,583 |
| The same, checked on the close only | 272 (666) | 146 | −21.4% (−3.5%) | −0.48 | −30.2% | 665 (and 648 refused) | borrow $211,926 |
| Perpetuals, real funding | 278 (1,206) | 9 | −13.7% (−2.1%) | −0.29 | −24.1% | 1,276 (and 13 refused) | funding **received** $236,618 |
| The same, charged on the position at the close, times rounded (first draft) | 278 (1,216) | 0 | −13.6% (−2.1%) | −0.29 | −24.1% | 1,288 | funding **received** $237,410 |
| Perpetuals, no funding | 278 (1,235) | 0 | −17.0% (−2.7%) | −0.39 | −26.6% | 1,306 | none |
| Perpetuals, constant 0.01% per 8 h | 299 (1,280) | 0 | −20.2% (−3.3%) | −0.47 | −28.8% | 1,337 | funding paid $223,417 |

The real-funding rows charge funding only where the coin had a USDⓈ-M perpetual that day (469 symbols have a funding history in Binance's archive). 31% of UT Bot's short sleeve-days and 21% of EWO's fell on days with no perpetual; they paid nothing there, which a short that couldn't exist at all would not deserve either.

**What changes:**

- **No sleeve is ruined by a price move once the check is on the bar's extreme.** 143 (spot) or 106 (perpetual) UT Bot sleeves and 278–302 EWO sleeves are liquidated at least once, against today's 28 and 244 ruined ones. No gap in this panel went past a bankruptcy price.
- **D10's rule has one cost, and the owner should see it.** Charging a bar's funding on the position after the open fills means a position liquidated intrabar still pays the rest of that bar's events. With 1.5% of its notional left after a 2.5% maintenance and a 1% fee, a sleeve on a coin whose funding spiked goes slightly below zero: 17 UT Bot sleeves (the worst, LPT, at −$2,738) and 9 EWO sleeves (the worst at −$1,181), none at the constant rate. A venue would have charged the events before the liquidation (and liquidated a little earlier) and not those after; bar data can't tell them apart. The rule is conservative, and `deficit="forgive"` floors these sleeves at zero, as a perpetual's insurance fund would. Charging on the position at the close (the first draft) leaves no sleeve ruined, but lets every market-on-close exit escape a day's funding, which is the larger error.
- **The funding rule and the timestamps barely move the totals:** UT Bot pays $340,004 instead of $340,948 (−0.3%), EWO receives $236,618 instead of $237,410; returns and Sharpe ratios are unchanged at the precision shown.
- **A close-only check doesn't do the job on daily bars** (D4). 28 UT Bot sleeves are still ruined, as many as with no margin at all, and 146 EWO sleeves: a short on a coin that spikes closes far beyond its maintenance and is liquidated a bar later, at an open that is often worse still. It also refuses 1,161 later UT Bot entries for lack of equity, which makes it look *safer* than it is. This is the evidence for D4 and for D5's warning that a portfolio's close-only check is optimistic.
- **EWO/RSI's +0.31 Sharpe was an artefact of unlimited losses.** With any margin it is between −0.29 and −0.48, its drawdown falls from −87% to under −30%, and it loses less money (a liquidation caps each short's loss near the sleeve instead of at many times it). Its losses were in the tails that margin cuts off; its Sharpe came from levered sleeves whose losses no broker would have let it take. Initial margin cut 1,288–1,337 of its fixed $10,000 entries.
- **UT Bot reversing barely moves on margin alone** (+4.3% → +4.6% a year: liquidating its worst shorts early helps it slightly) but **loses most of its edge to financing.** At 10% a year to borrow the coins, its return falls to +2.5% a year; on perpetuals with real funding to +3.9%.
- **A constant funding rate gets the sign wrong.** At Binance's 0.01% floor, UT Bot *receives* $275,027 (its short notional-days outweigh its long ones). At the real rates it *pays* $340,004: funding runs high in the bull markets when it is long and turns negative in the crashes when it is short. EWO is the mirror image. So a constant rate is a placeholder only, and D10's per-event data, and 0023 behind it, are needed for honest numbers on perpetuals.
- **The study's conclusions stand, more firmly:** neither reversing strategy has an edge; EWO's positive Sharpe disappears; UT Bot's small positive return halves or worse once shorts pay to borrow.

**Limits of the prototype:** no trading costs (the published setting); one liquidation fee and maintenance rate for every coin, where Binance's vary by coin and size; the bar's high and low stand in for the venue's mark price (§6); a borrow rate of 10% a year for every coin (rates on small coins are often far higher, when they can be borrowed at all); funding at each daily bar's close price, not at each settlement's mark (D10). Its numbers are evidence for the decisions, not the study's results: phase 5 produces those through Weir itself.

### 9.3 The validation phase

Phase 5 (§10) makes this the study's own: `study.py` runs the two reversing strategies with `Margin` and funding through Weir itself, and the prototype's numbers above become its acceptance check (the same counts of liquidated sleeves, the account to 1e-9). The README's "A sleeve can go below zero" caveat and its ruined-sleeve columns are rewritten from the result. Case study 3b (15-minute bars) gets the same rows: its reversing UT Bot is in the market almost all the time, half long and half short, so constant funding nearly cancels there, while 15-minute bars put a funding event on every 32nd bar and exercise D10's attribution far more than daily bars do.

## 10. Phases

Each phase is a PR that leaves main green.

1. **Python reference, strategies and sleeves:** `Margin`, the decorator arguments and series fields, §3.2–§3.3, financing with constants and series, `weir.margin.funding_per_bar`, the trade table, live steps, the counters and warnings, the compatibility fixture (written first), §8's hand cases, invariants, replay and Python planted bugs. `engine="auto"` runs margin programs on Python, as 0015 and 0016 did.
2. **Rust and the IR** for strategies and sleeves: IR 16, goldens, Rust == Python, batch == live, snapshots, no-allocation and fuzz generators, Rust's planted bugs.
3. **Portfolios** (§3.4), Python and Rust together: cross margin, D3's weight scale, per-lane financing, the portfolio golden and its tests.
4. **Funding as events, with 0023:** the event join replaces `funding_per_bar` in the API (the helper stays as the test oracle); live funding from an event feed.
5. **Case studies 3 and 3b** with margin and funding (§9.3); the real-data runs need the owner's machine or a session that can reach Binance's archive.

## 11. Out of scope

- **Notional brackets** (maintenance rising with position size, Binance's tiers) and **partial liquidation** (TradingView's four-times rule, Binance's steps): later options on the same nodes (D1, D7).
- **Mark prices:** liquidation and funding on an index price instead of the bar's own prices. A mark-price input would be a drop-in later (`mark=` on the broker), and it is what §6 compares against.
- **Borrow recalls and locates:** a lender recalling a short (common on dying coins, case study 3's caveat on shorts held into a delisting). A NaN borrow rate stops new shorts; forcing an open one closed is a later, separate rule.
- **Interest on positive cash**, and **currency conversion** between collateral and quote currencies.
- **Cross margin across sleeves** (D2), and several strategies sharing one account.
- **Fill sizes, capacity and price impact,** including on liquidation fills: 0021.
- **The event join itself:** 0023.
