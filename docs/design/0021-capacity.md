# Design: capacity and liquidity (volume caps, partial fills, price impact)

Status: **Approved** by the owner (8 December 2026), with every decision as recommended; **phase 1 built** (the Python reference, LUC-104, §11). Proposed in LUC-82 (8 December 2026; revised the same day after review: open fills read only volume known at the decision, a separate `delist` argument, and the wave-1 coordinator's cross-document decisions, §9). Docs only: nothing is built until the owner approves or changes D1–D16. It changes how much of an order fills and at what price. The account side of the broker (margin, liquidation, borrow, funding) belongs to design 0022 (margin, liquidation and financing), written at the same time; §9 says where the two meet.

## 1. Problem

Every order in Weir fills in full, at any size. The #14 broker ([0014](0014-order-layer.md)) fills a market entry at the next open, a stop at its level, a market-on-close at the close, and the only cost of size is `Costs` (commission, slippage, half spread), all linear in the quantity. The portfolio broker ([0015](0015-portfolio-broker.md)) is the same: it rounds to lots and skips orders below `min_notional`, but never asks whether the market could take the order.

That flatters exactly the strategies the case studies test:

- **[Bull flag](../../case-studies/bull-flag/)**: US small caps from $2 to $20 on 1-minute and 5-minute bars, $10,000 per stock-day, 100% of it per trade. The median 1-minute trade buys about 2,500 shares of a $3.93 stock at the next open. At 100× that is 250,000 shares in one minute of a stock that may have traded a few tens of thousands in that minute: today it fills completely, at the open, paying only the study's commission of one cent a share.
- **[Crypto intraday](../../case-studies/crypto-intraday/)**: the 20 most-traded Binance coins on 15-minute bars, $10,000 per sleeve. A top-20 coin's 15-minute bar usually trades millions of dollars, so the cap should not bind at the study's size, and the design must show that it doesn't.

A backtest that ignores liquidity can't tell a strategy that works with $10,000 from one that works with $10M, and the strategies most likely to look good (thin stocks, fast moves, one squeeze) are the ones whose size the market limits most.

**Goal:** a fill model that knows the bar's volume, opt-in, with every guarantee kept and tested: **backtest == live bit for bit**, **Rust == Python**, **no lookahead**, **no allocation or panic on the tick path** (0006 D6), and **old programs keep their exact outputs** (0006 D2). Concretely:

1. a cap on each bar's fills as a share of volume: a volume known at the decision for fills at the open, the bar's own volume for fills inside it or at its close;
2. partial fills, with a rule for every kind of order's unfilled rest;
3. a price-impact cost that grows with the order's share of the volume;
4. a capacity report: return, Sharpe and the share of orders capped, at several capital levels.

### 1.1 What a bar can hold today, and with a cap

From `Broker.step` (`engine_py.py`, mirrored in `engine/src/broker.rs`; 0016 §1.1), a bar has two phases: **the open and intrabar** (one of: a pending market entry, which first closes an opposite position; a resting limit entry while flat; a pending market exit; the brackets) and **the close** (a market-on-close exit). So at most one entry and two exits, and a second exit only after a reversal.

This design keeps both phases exactly as they are and adds one rule: **every fill of the bar draws on one budget, `max_participation` times a reference volume, in the order it happens.** For a fill at the open, the reference is a volume known at the decision close. For a fill intrabar or at the close, it is the bar's own volume (D1). §3.4 shows that the bound stays one entry and two exits, so 0016's second exit slot is enough, and no third column set is needed.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | Which volume does the cap read? | **It depends on when the fill happens.** **A fill at the open** (a market entry or exit, a carried rest, a reversal, a bracket or limit gapped through at the open) is capped by **a volume known at the decision close**: by default the decision bar's own volume, `V_open = volume[t−1]`. **A fill intrabar or at the close** (a stop, target or limit crossed inside the bar, a market-on-close) is capped by **the fill bar's own volume**, `V = volume[t]`. All fills of a bar share one running total `u` (§3.1). A fill at the open happens before the rest of the bar has traded. If the bar's total volume capped it, the quantity filled at the open would depend on volume traded later in that bar. That volume correlates with the bar's move, most of all on gappers, the very bars the cap is for. That is an intra-bar lookahead, and the bar-level causality test can't see it. A fill intrabar or at the close happens after or during the volume it reads, as it already reads the bar's high and low. **A backtest-only switch, `Capacity(open_from="fill_bar")`, caps open fills by the fill bar's volume instead.** It warns at every backtest, as `fills="close"` does (0015 D3), and `live()` refuses it. It exists so that §7 can measure how much the lookahead flatters a strategy. | **The fill bar's volume for every fill** (this document's first draft): the lookahead above. **A rolling average for every fill:** it misses the thin bar for fills that happen after the volume is known. Users who want an average at the open pass one (D2). |
| D2 | Which column is required? | **An input named `volume`, of type `Volume`, in the instrument's units** (shares, coins or contracts). The fill model already finds `open`, `high`, `low` and `close` by name (0014 §3). A strategy with `capacity=` and no such input is refused at compile time (W0405, with the hint). **Intrabar and close fills read this input column itself, never an expression.** **The open-fill reference can be any `Volume` series: `Orders(open_volume=expr)`, read at the decision close like every other `Orders` field.** The default is `volume`, and `rolling_mean(volume, 20)` gives a smoother reference. The compiler passes the broker the expression's value from the decision bar, so no expression can read the bar it fills on. A notional volume is converted in a column before the backtest (`quote_volume / close`), as data. | **Any expression read on the fill bar** (the first draft's `fill_volume=`): `fill_volume=where(close > open, inf, 0)` would fill entries at the open only on bars that close up. **Quote (notional) volume:** converting it needs a price, and which price to use is the user's choice, made in the data. Binance and Yahoo both give base volume, which the bull-flag and crypto studies already read. |
| D3 | Missing, zero or negative volume | **No capped fill on that bar.** If the reference volume is NaN, zero or negative, the budget is 0: nothing fills, and each order follows its own rule for an unfilled rest (D4, D5). This holds **even with `max_participation=None`**: no traded volume means no fill. Only `+inf` lifts both the cap and the impact on a bar, which is how a test or a user turns the model off for chosen bars. Each such bar is counted (`starved`) and warned once per backtest (W0912, D14). A forced fill (D7) still happens. Its impact is then taken at a participation of 1, i.e. `impact = price · k`, a floor rather than a measurement, and counted as `over_cap`. A bar with a NaN price is skipped as today, before any of this. | **NaN means no cap:** silently optimistic exactly where the data is worst. **Refuse the input:** the bull-flag data has volume 0 on every pre-market bar (its README). Those bars hold real prices, and the strategy never fills on them (its entries are 09:30–15:30). |
| D4 | The unfilled rest of an entry | **Cancelled at the end of the bar.** A market entry, a limit entry and a reversal's new leg each fill what the budget allows, and the rest is dropped. A trade therefore has exactly one entry fill, so its average price, `from_entry` levels, entry commission and brackets are exactly today's, on a smaller quantity. The intent is "a participation order for one bar" (D12), which a live trader can place. | **Carry the rest to the next bar:** a trade would then grow over several fills, which is pyramiding in all but name (0014 D4 and §9 left it out): the average price moves, `from_entry` levels and break-even need a rule for which entry they follow, the entry commission is paid several times, and the strategy keeps buying on a signal it decided bars ago and never re-decided. |
| D5 | The unfilled rest of an exit | **Carried until flat.** A stop, a target, a market exit, a reversal's close leg or a market-on-close that fills only in part leaves the rest as a **market exit at the next bar's open**, capped again, with reason `rest` (6), bar after bar until the position is flat. While a rest is pending the brackets are off (as after any exit today), and every new entry is ignored under both policies: an exit in progress finishes first. A market-on-close on a later bar takes whatever the open left (§3.2). | **Cancel the rest:** a stopped-out trade would stay open with no stop, a position the strategy has decided to close. An exit is not a choice the strategy can take back, so the model must keep working it, as a trader would. **Carry it as the original order kind** (a stop rest stays a stop): the level has already been crossed, so it is a market order in all but name. |
| D6 | Reversals | **The close leg first, then the new entry from what is left of the budget** (0016 D5's order). If the close leg fills in full, the new position opens with `min(requested, budget left)`. If the close leg fills only in part, **the new entry is cancelled** (one position at a time: it can't open while the old one is still partly held) and the rest exits as in D5. | **One net order of twice the size:** 0016 D8 already rejected it for the trade list and the replay. **Keep the new entry pending until flat:** more state, and a stale signal (D4's argument). |
| D7 | Forced closes: a delisting and a liquidation | **Never capped and never carried.** A sleeve's `_delist` close (0004 §10) and a liquidation (0022's, §9) fill in full: a delisting at the close, a liquidation wherever 0022 places it. **Each pays impact at its real participation**, which can exceed 1; with no usable volume the participation is taken as 1 (D3). Each is counted (`over_cap` when its participation exceeds the cap) and warned once per backtest (W0913). **The broker gets a `delist` argument** (the `_delist` flag; a constant false without sleeves) so it can tell a delisting from a user's `exit_on_close=`. Today `orders.py` folds the flag into the market-on-close argument (`delisting_wins`, LUC-64), so the broker can't tell them apart. The market-on-close argument stays as it is (`where(_delist, true, rule)`). A user's `exit_on_close=` is not forced: it is capped like any exit. | **Cap a delisting and write off the rest:** Weir would have to invent a price for the loss. **Cap it and keep the rest:** the instrument has no more bars. **Cap and carry a liquidation** (the first draft): the account would keep losing while below its margin for several bars, and 0022 would need a rule for that state. The coordinator decided, with 0022, that liquidations are forced. |
| D8 | Price impact: the model | **A square root in the bar's participation.** A fill of `q` units that brings the bar's filled total to `u` (this fill included) moves its price against the trader by `impact = price · (k · sqrt(u / W))`, with `W` the fill's reference volume (D1), on top of today's slippage and half spread: `fill = raw ± (adv + impact)`. The square root is the empirical law of metaorder impact (Almgren et al. 2005; Tóth et al. 2011, Y of order 1), measured over many markets and sizes. Using the bar's running total `u` means splitting a bar's volume between two fills (a reversal's legs) costs no less than one fill of the same total. `sqrt` is correctly rounded in IEEE 754 (Rust's `f64::sqrt`, Python's `math.sqrt`), so both engines give the same bits. Impact is temporary: it moves the fill price only, never the bars that follow (the data are what they are). | **Linear in participation** (Kyle's λ): understates the cost of small orders and overstates large ones against the evidence, and costs grow with the square of the size. **Each fill's own `q / V`:** cheaper to split a bar's volume into two fills, which no market rewards. **A permanent component** moving later prices: Weir replays recorded bars and can't move them. |
| D9 | Price impact: its parameter | **One constant, `k`: the fraction of the price that trading the bar's whole volume would cost** (`u = V`). The law's form is `Y · σ · sqrt(Q / V)` with `σ` and `V` over the same horizon; per bar that is the bar's return volatility, and `k = Y · σ_bar` with `Y ≈ 1`. So `k` is set per strategy from the bars it trades (§7 measures `σ_bar` for the bull-flag bars), and swept in the capacity report. **Default 0** (no impact) when `capacity=` is given without it. | **`k` as a series** (a per-instrument, per-bar `σ`, e.g. a lagged rolling volatility): more faithful across instruments, and a natural phase 5 (`Orders(impact_vol=...)`, read at the decision like a stop level). Left out of v1 because one constant per study is enough to answer "does capacity bind", is one number to approve, and the report can sweep it. |
| D10 | Sizing and the order of the arithmetic | **Size first, from the price without impact; then cap; then impact on the capped quantity; then commission.** The requested quantity is today's (`size(side, raw ± adv, stop)`), so the sizing modes need no change. The filled quantity is `side · min(|requested|, budget left)`, unrounded (the #14 broker has no lots). Its price adds impact (D8), and the commission is 0014's, on the filled quantity at that price. **Each fill pays the per-order commission**: in live (D12) each bar's fill is its own order. Brackets `from_entry` are relative to the fill price, impact included, as they are relative to the fill price with slippage today. | **Size with impact included:** the quantity and the impact depend on each other (a fixed-point problem per fill, as 0015's cost solve) for a second-order effect on the quantity, while the cap usually binds far more. |
| D11 | Sleeves and portfolios | **Sleeves need nothing new:** each lane is its own #14 broker, with its own volume and budget. **The portfolio** (0015) caps each lane's rebalance fill at the open by its open reference volume (D1, read at the decision close, like the weights), with impact, and **cancels the rest** (the next rebalance targets again from the units actually held: D4's rule, and 0015 D7's drift handles the rest); a liquidation and a delisting close are forced, never capped or carried (D7). With `fills="close"` the fill is at the close, so the bar's own volume is the reference. Capped sells free less cash, which 0015's shortfall rule (§4.1 step 2, W0906) already scales the buys for. The cost solve leaves impact out: it isn't known at the decision close; D15's cash buffer and the shortfall rule absorb it. Phase 4. | **Carry a rebalance's rest:** a lane would keep trading towards a target from days ago between rebalances. **Impact in the solve, from a lagged volume:** an estimate the fills won't match, in a solve that is specified to the bit; later, if the report shows it matters. |
| D12 | Live | **The paper mirror stays a mirror** (0014 D2): the live engine runs the same broker on the same bars, the volume included, so its state follows the modelled fills and `backtest(live.log)` reproduces every step bit for bit. **Intents** gain the cap. **An order filling at the open is capped by a volume known at the decision close (D1)**, so its intent carries `max_qty = max_participation · V_open` next to the requested `qty`. The trader knows before the open how much the model will fill, and sends `min(qty, max_qty)`; the rest is cancelled (D4). A pending rest is an `exit` intent with `qty` = the position and the same `max_qty`, every bar until flat. Brackets and limits, which fill intrabar against the bar's own volume, carry `participation=max_participation` for a participation order on the level. **`expected_fills`** gain `qty`, `requested` and `impact` per fill, and `Step.unfilled` lists the orders the model cut, with the part cut. Comparing them with the real fills now measures fill rate as well as slippage. | **Follow the real fills** (a real partial fill becomes the model's position): the strategy's state would depend on the broker's reports, which 0014 D1 deliberately keeps out; backtest == live would no longer be something the engine can check. Reconciling the two is an execution-layer feature, out of scope (§10). |
| D13 | IR and compatibility | **Opt-in, marked by a flag, not by a count.** Only a strategy with `capacity=` gets the capacity broker. It sets **the first bit of 0022's broker flag word**, the one scheme every design changing the broker uses (0022 defines the word; 0020 takes the next bit). The bit adds **three args, in this order, after today's 11 (indices 11, 12, 13):** `open_volume` (the open reference volume, its value at the decision bar, D2), `volume` (the bar's `volume` input, D1) and `delist` (the `_delist` flag, a constant false without sleeves, D7). It adds **three params, in this order:** `max_participation` (a fraction in (0, 1], or `+inf` for `None`), `k` (the impact coefficient, ≥ 0, D9) and `open_from` (0 = the decision bar, 1 = the backtest-only `"fill_bar"`, D1). Where the three params sit among 0022's appended params is 0022's layout to fix; their order among themselves is this one. It also adds **22 outputs**: 0016's 18, then `entry_req`, `exit_qty`, `exit2_qty` and `impact` (§3.5). The parser reads the flag word first and derives the arg, param and output counts from its bits, never from the line's length. **IR 15** (the coordinator's order: 0019 takes 14, 0022 16; the next free version at build time wins). Every program without the bit keeps its version, text, fingerprint, outputs and goldens. | **Tell lines apart by their param count** (the first draft): two designs adding params can collide, as a ticked broker (17 params) already shows. **Always write the new line:** every saved strategy would change its text and fingerprint for columns that are always empty, and snapshots keyed by fingerprint (0006 D7) would stop matching (0016 D3's argument). **A new op name:** 0016 D3 rejected it. |
| D14 | Reporting in a backtest | **`res.capacity`**, a summary: entries requested and capped, the fill rate (Σ filled / Σ requested notional), exits carried and the bars they took to finish, the largest participation, impact as money and as a share of gross P&L, `starved` and `over_cap` counts. **Two warnings, each once per backtest: W0912 for `starved` bars (no usable volume where an order was due) and W0913 for forced fills over the cap**: capping is the feature, not an anomaly, so it is reported, not warned. | Warn whenever an order is capped: on a thin universe every backtest would warn, and warnings people learn to ignore hide the two that matter. |
| D15 | The capacity report | **`weir.capacity(make, data, capital=[...])`**, built on `weir.sweep` (0017) with `capital` as the swept argument: `make(capital=c)` returns the strategy at that capital, so the user says how sizes scale (a `percent_of_equity` strategy scales by itself; one sized in `units` must scale them). One row per level: return, Sharpe with Lo's interval, drawdown, trades, the share of entries capped, the fill rate, the mean and largest participation, impact as a share of gross P&L, carried exits, `over_cap`; and the capital where the Sharpe falls to half its smallest-capital value, interpolated in log capital. It lives in a new module (`python/weir/capacity.py`), not in `weir/research.py`, whose hash the bull-flag shadow run records. | **A method on the result** (`res.capacity_curve()`): it would have to rebuild the strategy at other capitals without a factory, which only works for `percent_of_equity` sizing. **Rerun loops in each case study:** the sweep already runs settings in parallel, bit for bit with each run alone. |
| D16 | Validation | **The bull-flag study at its real size, 10× and 100×** ($10k, $100k and $1M per stock-day), both timeframes, cap 10% with 5% and 25% beside it, `k` from the bars' measured volatility and 0; **the crypto-intraday study** at 1×, 10× and 100× as the case where the cap shouldn't bind (§7). In a new folder, `case-studies/capacity/`, importing the two studies read-only: the bull-flag shadow run fingerprints `study.py`, `pattern.py`, `fetch_data.py` and `shadow.py`, so they must not change. | Change the bull-flag study itself: its pre-registered fingerprint would refuse the shadow run. |

## 3. Semantics

### 3.1 One bar, exactly

For a broker with `capacity=`, each bar *t*, in this order. Every step is 0014's and 0016's; only the budget, the rest and impact are new.

0. The outputs start as today (0016 §3.1), plus `entry_req = NaN`, `exit_qty = NaN`, `exit2_qty = NaN` and `impact = 0`. A bar with a NaN open, high, low or close is skipped as today. Otherwise there are two reference volumes, each a budget `cap · W` for its `W` (D1):
   - `V_open` (the open reference, `open_volume` read at the decision close, by default the decision bar's `volume`) serves fills at the open;
   - `V` (this bar's `volume` input) serves fills intrabar and at the close.

   `cap` is `max_participation`, or `+inf` for `None`. A `W` that is NaN, zero or negative gives a budget of 0 even with `None` (D3), and `W = +inf` gives `+inf`. `u = 0` counts the units filled on this bar so far, at any time.
1. **At the open and intrabar** (one of, as today):
   - **a pending rest** (D5): a market exit of the position at the open, reason `rest`, capped;
   - **a pending market entry on the other side** (a reversal): the close leg at the open, reason `reverse`, capped; then, **only if the position is now flat**, the new entry at the open, capped by what is left (D6);
   - **a pending market entry while flat**, or **a resting limit entry while flat** (at the open or the limit, as today): capped, the rest cancelled (D4);
   - **a pending market exit** at the open (`exit`), or **the brackets** (`stop`, `target`, at the open on a gap or at the level): capped.

   A fill **at the open** uses `W = V_open`. A level crossed **inside the bar** uses `W = V`: a stop or target at its level, or a resting limit at its limit.
2. **At the close:** a market-on-close exit, if its argument is true and a position is open, with `W = V`: capped by what is left, except when the broker's `delist` argument is true. A delisting close is forced (D7).
   **A liquidation** fills wherever 0022 places it, forced like a delisting (§9).
3. **The rest:** if an exit filled on this bar (at 1 or 2) and the position is not flat, or a rest was pending and the position is not flat, a rest is pending for the next bar: `exiting = true`, the brackets are cleared, `pend_exit` is 1 (so the existing "exit at the next open" intent appears, D12). A flat position clears `exiting`.
4. Level updates, the break-even check, this bar's orders for the next bar (**no entry is placed while `exiting`**, under either policy), and the mark to market, as today.

**A capped fill**, for an order of `r` units requested (signed) at the raw price `raw` (the open, a level or the close), with the fill's reference volume `W`:

```text
B      = cap · W                              # 0 if W is NaN or W <= 0; +inf if W == +inf
q      = sign(r) · min(|r|, max(0, B − u))    # a forced fill: q = r
u      = u + |q|
p      = u / W  if 0 < W < +inf               # participation; > 1 only for a forced fill
       = 0      if W == +inf
       = 1      otherwise (a forced fill with no usable volume, D3)
impact = price(raw) · (k · sqrt(p))           # sqrt only ever sees a finite p >= 0
px     = raw + side · (adv + impact)          # side +1 for a buy, −1 for a sell
```

The running total `u` is shared by every fill of the bar, whatever its `W`. So a stop crossed intrabar after an open fill gets `cap · V − u`: what the bar's own volume allows, less what the open already took.

On a tick grid (0002), `adv` is whole ticks as today and `impact` becomes a whole number of ticks **rounded up** (against the trader), after 0002 §4.4's snap, so a value a few ulps over a tick doesn't cost a whole tick more: `n = snap_or_ceil(impact · q_tick / p_tick)`. The sum is checked against ±2^53 ticks as every ticked fill is (`fill_price`). A fill with `q = 0` doesn't happen: nothing is written, no commission is paid.

For an exit, `r` is the whole position (`−qty`). For an entry, `r` is today's size at `raw ± adv` (D10). P&L and cash are today's formulas on `q`: `pnl = money_move(q, px) − comm(q, px)` for an exit (the position falls to `qty + q`, `avg` unchanged), and `cash −= comm(q, px)` for an entry.

### 3.2 Worked examples

From a throwaway prototype of §3.1 (a 30-line Python function, not committed), with no slippage:

- **A capped entry.** 2,500 shares requested at a $4.00 open; the decision bar (the one before) traded 12,000; cap 10%, `k = 0.02`. `B = 1,200`, so 1,200 shares fill; `impact = 4.00 · 0.02 · sqrt(0.1) = 0.0253`, fill at $4.0253, or **$4.03** on a cent grid (2.53 ticks rounded up). The other 1,300 are cancelled; the trade is 1,200 shares for its whole life.
- **A carried stop.** 1,200 shares held, stop at $3.90 crossed intrabar on a bar that trades 8,000: 800 fill at `3.90 − 3.90 · 0.02 · sqrt(0.1) = $3.8753`, reason `stop`; 400 are carried. At the next open, $3.85, the rest is an open fill, so its reference is the decision bar: the stop bar's 8,000, a budget of 800. The 400 fill (`u/W = 0.05`) at $3.8328, reason `rest`, whatever that next bar trades later. The trade closes there: two exit fills, exit reason `stop`, exit price their quantity-weighted average.
- **A reversal sharing the budget.** Long 300, a sell is pending; the decision bar traded 5,000, cap 10%, so `B = 500`, `k = 0.01`, open $10. The close leg fills all 300 at $9.9755 (`u = 300`); the short entry asks for 500 and gets the 200 left, at $9.9684 (`u = 500`: the second leg pays the bar's total participation). The new position is short 200.

These three are the first hand cases of §6, computed again by hand there.

### 3.3 The trade list

A trade still has one entry fill (D4). It may have several exit fills: a first exit (any reason) and then `rest` fills, at most one per slot per bar. `trades_from_bars` (and `sweep.closed_trades`, LUC-61's vectorised `_trade_table`) walk each bar's fills in 0016 §3.3's order, as today, with one change: **an exit closes the trade only when the position after it is 0**; an exit that leaves a position open adds to the trade. A trade's:

- **exit price** is the quantity-weighted average of its exit fills, `Σ(|q|·px) / Σ|q|`, summed in time order;
- **exit reason** is its first exit's (`stop`, `target`, `exit`, `reverse`, `close`), so a stopped trade is still a stop; `rest` never names a trade;
- **exit bar** is its last fill's; **`exit_fills`** (a new column) counts them;
- **P&L** is the sum of its exit fills' P&L. Each slot's P&L column holds the fill's own P&L, and the entry commission is subtracted **in the slot of the fill that brings the position to 0** (today it is subtracted in the only exit slot, so an uncapped trade's columns are unchanged).

The P&L identity (`final equity = capital + Σ trade P&L + open trade's mark`, 0016 §3.3) holds as before, and is checked on every random run.

### 3.4 Invariants

- **Budget:** on every bar, the units filled at the open total at most `cap · V_open`, and all the units filled on the bar total at most `max(cap · V_open, cap · V)`, except forced fills (D7), which are counted.
- **No fill at the open reads the bar it fills on:** its quantity and price are functions of the open, the state and values known at the decision close only (§3.6).
- **One entry, two exits per bar** (0016 §1.1, unchanged): phase 1 fills a rest, or a reversal's close leg and maybe an entry, or an entry, or one exit; phase 2 fills one market-on-close. A rest and a reversal can't both be pending (no entry is placed while exiting). So 0016's two exit slots are enough.
- `|entry_qty| ≤ |entry_req|` with the same sign; an entry is never followed by a second entry in the same trade.
- While `exiting`, no bracket is active and no entry fills; `exiting` ends exactly when the position is 0.
- **An uncapped broker is today's broker:** with both reference volumes `+inf` on every bar, every one of the 18 shared outputs equals the broker without `capacity=`, bit for bit, and `exit_qty` is the position closed. The same holds with `max_participation=None` and `k = 0` on bars whose volumes are positive. Bars with no volume refuse fills even then (D3).

### 3.5 Outputs

The 22 outputs of a capacity broker: 0016's 18 (`exit2_*` always present, because a carried rest plus a market-on-close is a two-exit bar even without reversals), then:

| Output | Meaning |
|---|---|
| `entry_req` | the requested entry quantity (signed) on a bar where an entry was due, NaN otherwise; `entry_qty` (existing) is what filled, NaN if nothing did |
| `exit_qty`, `exit2_qty` | the signed quantity of each exit slot's fill (needed now that an exit can be partial) |
| `impact` | the money this bar's impact cost, `Σ |q| · impact` over its fills (`money_move`'s formula on a tick grid) |

`Result.bars`, `Step.values` and `PanelResult.bars` always have the four columns, filled with NaN and 0 for other brokers, so user code sees one schema (0016 D3's rule). The volume itself is an input, so the capacity report reads participation from the bars without another output.

### 3.6 Causality

Nothing a rule can read changes. Orders are decided at close *t−1* from data up to *t−1*, and the broker's outputs can't feed a rule (0014 D1). The causality property test applies as it stands, with volume among the values it perturbs: changing anything after *t* leaves every output up to *t* unchanged.

**Inside a bar**, which that test treats as one unit, this design adds one rule: **a fill at the open of *t* reads only the open of *t* and values known at the close of *t−1*.** That is why the open reference is `open_volume` from the decision bar (D1, D2), and why no expression is read on the fill bar. The bar-level test can't see this rule, so a new **intra-bar causality test** checks it (§6): changing bar *t*'s high, low, close or volume must leave every fill at *t*'s open unchanged, quantity and price. Fills intrabar and at the close read the bar's own volume, as they already read its high and low. A stop crossed at its level is filled from volume partly traded after the cross, a known optimism of whole-bar data (§10). The backtest-only switch `open_from="fill_bar"` breaks the rule on purpose (D1). It warns, live refuses it, and the intra-bar test runs without it.

## 4. API sketch

```python
from weir import strategy, Orders, Costs, Capacity, Price, Volume, Time, percent_of_equity

@strategy(size=percent_of_equity(100),
          costs=Costs(commission_per_unit=0.01),
          capacity=Capacity(max_participation=0.10,   # at most 10% of each bar's volume (D1)
                            impact=0.02),             # k: 2% of the price at 100% of the bar (D8, D9)
          capital=SLEEVE * n, sleeves=n)
def bull_flag(t: Time, open: Price, high: Price, low: Price, close: Price, volume: Volume, ...) -> Orders:
    ...
    return Orders(entry=..., stop=..., target=...)
    # Orders(..., open_volume=rolling_mean(volume, 20))  # the open reference, read at the decision close (D2)

res = bull_flag.backtest(panel)
res.capacity          # D14: entries capped, fill rate, carried exits, impact, starved, over_cap
res.trades            # one row per trade; exit price averaged over its exit fills; exit_fills

live = bull_flag.live(universe=[...])
step = live.update(t, {...})
step.intents          # max_qty for orders filling at the open; participation for brackets and limits
step.expected_fills   # per fill: qty, requested, price, impact
step.unfilled         # orders the model cut on this bar, and by how much
```

- **`Capacity(max_participation=0.1, impact=0.0, open_from="decision")`**: `max_participation` in (0, 1] or `None` (no cap, impact only; volume must still be positive, D3); `impact` ≥ 0; `open_from="fill_bar"` is D1's backtest-only switch. Both are constants of the strategy, written as params, so a sweep over them makes one program per setting (0017 D1).
- **`capacity=None` is the default**: no volume is read, and the program is exactly today's.
- **The portfolio** (phase 4): `@portfolio(..., capacity=Capacity(...))` with a `volume: Volume` input (and `Weights(open_volume=...)`, read at the decision close).

### 4.1 The capacity report

```python
from weir import capacity

def make(capital):
    return bull_flag_strategy(n, sleeve=capital / n, capacity=Capacity(0.10, impact=k))

rep = capacity(make, panel, capital=[1e4 * n, 1e5 * n, 1e6 * n], periods=252, freq="B")
rep.table      # per capital: return, sharpe (lo, hi), max_dd, trades, capped_share, fill_rate,
               #   participation (mean, max), impact_share, carried, over_cap
rep.half_sharpe_capital   # where the Sharpe falls to half its smallest-capital value, or None
rep.sweep      # the underlying SweepResult (0017): result(i), curve(i), program(i)
```

`capital=` may be given with other grid axes (`grid={"k": [0, 0.01, 0.02]}`), which the report passes through to `weir.sweep`, so the sensitivity to `k` and to the cap is one call.

## 5. Engine plan

### 5.1 Python reference (`engine_py.py`, `orders.py`, `compiler.py`)

- `Broker`: `capacity` is the first bit of 0022's flag word (D13); state gains `exiting`; `step` computes `B` and `u`, and `open` / `close` take the requested quantity, cap it, add impact, and write `entry_req`, `exit_qty`, `exit2_qty`, `impact` into `out[18:22]`. `close` becomes a partial close (`qty + q`), and the slot's P&L subtracts `entry_comm` only when the position reaches 0 (§3.3).
- `Capacity` (a frozen dataclass, beside `Costs`), `Orders(open_volume=)`, and `Strategy._broker`: the three new args (`open_volume` as the decision bar's value, the `volume` input, and `_delist` kept apart from the market-on-close argument, D7), W0405 when there is no `volume`, the flag bit and the three params. `open_from="fill_bar"` warns at every backtest and `live()` refuses it.
- `BROKER_OUTPUTS` gains the four outputs (types `Volume`, `Volume`, `Volume`, `Notional`); `MULTI_OUT["broker"]` returns 22 for a capacity broker.
- `trades_from_bars`, `_trade_table`, `sweep.closed_trades`, `orders.fills()`, `Result.capacity`, the live `Step` (D12) and the warnings W0912 and W0913 (D14).
- `engine="auto"` runs capacity programs on Python until phase 2; `engine="rust"`, `save()` and `to_text()` raise naming phase 2 (0015 and 0016's pattern).

### 5.2 Rust (`broker.rs`, `ir.rs`)

- `out: [f64; 22]`; `n_out()` is 15, 18 or 22. `with_ticks` reads 0022's flag word and, with the capacity bit, takes 14 args and the three params. The budget, `u` and the slot counter are locals or per-step fields reset at the top of `step_with_overflow`; `exiting` is a field. **Nothing allocates and nothing panics**: the module's lint rules apply, `sqrt` of a NaN or negative is never taken (`V > 0` and `u ≥ 0` are checked first), and the tick rounding reuses `TickScale::level_to_ticks`.
- `ir.rs`: the parser reads the flag word and takes the arg, param and output counts from its bits (the version check refuses the capacity bit below IR 15, as `Broker::check_version` does for two exits); a `CAPACITY_VERSION` constant; the refused-version golden moves up one.
- **Snapshots:** a capacity broker writes today's 12 values and `exiting` (one more `u8`). The layout differs only for programs whose fingerprint differs, so the snapshot format stays at version 1 (0015 phase 4's argument).
- **C ABI:** nothing new: the volume is an input like any other, and outputs are counted per program. `weir.h` and `docs/rust.md` list the columns.

### 5.3 The portfolio (phase 4)

`portfolio_row` gains two per-lane args (the open reference, from the decision row, and `volume`) and the capacity params; each lane's fill is capped and priced by §3.1's formulas with that lane's budget and `u` (the open reference for fills at the open, the row's volume with `fills="close"`), inside 0015 §5.4's order (sells, then buys, each in lane order), so a lane's budget is never shared with another lane's. A capped rebalance order's rest is dropped (`order` cleared, a new per-lane `cut` output); a liquidation and a delisting close are forced (D7). The shortfall factor is computed after the capped sells, as today. One new per-lane output, `fill_impact`. A later IR version, only for portfolios with a cap.

## 6. Testing

- **Hand cases** (Python and Rust): §3.2's three, each computed by hand in the test from §3.1's formulas on numbers where a wrong order of operations changes the bits; a rest that takes three bars to finish, with a market-on-close on the second; a reversal whose close leg is partial (the entry is cancelled); a limit entry capped at its limit; a stop crossed on a bar with volume 0 (no fill, carried); NaN and negative volume; `+inf` volume; a delisting close over the cap (forced, counted, impact above `k`) and one on a bar with volume 0 (forced, impact exactly `k`, the participation-1 floor of D3); a user `exit_on_close=` on a sleeve's delisting bar and on another bar (the delisting is forced, the rule alone is capped); a ticked impact of 2.0000000001 ticks (2, not 3, after the snap) and of 2.4 (3).
- **The uncapped equality** (§3.4): random strategies with both reference volumes `+inf`, and with `max_participation=None, k=0` on positive volumes, equal today's broker on the 18 shared columns, bit for bit, on both engines. This is the strongest single check that the refactor of `open` and `close` changed nothing.
- **Random strategies,** from the generators of 0014 phase 3, 0004 phase 5 and 0016 §6, with `capacity=`: random caps (1% to 100%), `k` from 0 to 0.1, random volumes (a lognormal around the order sizes, so caps bind often, with planted zeros, NaNs and spikes), single instruments and panels with sleeves, both policies, market-on-close, limits, ticks. **The test asserts the corpus holds at least a few hundred capped entries, carried exits, rests that finish on a market-on-close, partial reversals and two-exit bars**, so nothing is checked vacuously. Then, bit for bit on all 22 outputs: **Rust == Python**; **batch == live** (`Stream`, `PanelStream`, the Python row schedule, and `LivePanelStrategy` with `backtest(live.log)`); **causality** (volume among the perturbed values).
- **Intra-bar causality** (§3.6), on the same corpus: for each bar *t* with a fill at its open, change *t*'s high, low, close and volume (and every later bar) at random; the quantity, price, commission and impact of every fill at *t*'s open must not change, bit for bit, on both engines. It runs with the default `open_from`, and a check asserts that `open_from="fill_bar"` fails it, so the test is known to see the lookahead.
- **Invariants on every run:** §3.4's; the P&L identity with partial exits; the trade list replayed from the fills (every trade's exit quantities sum to its entry quantity); no entry fills while exiting.
- **Replay:** 0014's naive matcher learns the cap, the rest and impact, written again from §3.1 alone, and reproduces the trade list and `expected_fills` from the live intents and the bars' volumes.
- **Compatibility:** every golden runs unchanged; the compatibility fixtures of 0016 (`two_exits_compat.json` and LUC-64's overlay) pass unchanged on both engines; programs without `capacity=` keep their saved text and fingerprint.
- **New goldens** (generated once, never regenerated): one instrument on a cent grid (capped entries, a three-bar rest, a partial reversal, a market-on-close rest, zero and NaN volume) and a panel with sleeves (a delisting over the cap, a rest across a gap, a late listing), at IR 15 (D13).
- **No allocation and fuzzing:** the shared Rust generator draws capacity brokers, so `no_alloc.rs`, `robustness.rs`, the snapshot split-point tests and the `update` / `panel_update` fuzz targets cover them (asserted present).
- **Planted bugs,** each caught and then reverted (Rust behind `cfg(test)`, Python by patching):
  - the budget not shared between a reversal's legs (each leg capped alone): the budget invariant, the hand case;
  - impact on the fill's own `q / V` instead of the bar's `u / V`: the reversal hand case, Rust == Python;
  - an entry's rest carried to the next bar: the one-entry invariant, the goldens;
  - an exit's rest cancelled: the trade replay (exit quantities don't sum to the entry), the goldens;
  - the entry commission subtracted on the first partial exit: the slot P&L hand case and the goldens (the P&L identity alone can't see it: same total);
  - a bracket left active while exiting: the invariants;
  - the delisting close capped: the "no delisted sleeve holds a position" invariant;
  - NaN volume read as no cap: the NaN-volume hand case;
  - **the open reference read on the fill bar** (`open_volume` from row *t* instead of *t−1*, the first draft's lookahead): the intra-bar causality test;
  - **a `fill_volume`-style expression on the fill bar** (`where(close > open, +inf, 0)` as the open reference, planted in the compiler): the intra-bar causality test, and a hand case where entries fill only on up-closing bars;
  - a delisting read from the market-on-close argument (no `delist` arg): the hand case with `exit_on_close=` on a delisting bar;
  - a forced fill with no usable volume giving a NaN impact: the volume-0 delisting hand case, and Rust's no-panic tests;
  - impact rounded to the nearest tick instead of up: the ticked hand case;
  - sizing with impact included: the capped-entry hand case.

## 7. Validation

All in a new folder, `case-studies/capacity/`, whose script imports the bull-flag and crypto-intraday studies' functions and data **read-only**: none of their files changes, so the shadow run's fingerprint and `weir/research.py`'s hash stay as they are. The real-data runs need the owner's machine (Yahoo's and Binance's data aren't in CI); the tests run on synthetic panels with the same shapes.

### 7.1 The bull flag at its real size, 10× and 100×

- **The strategy**, unchanged: the headline pattern on 1-minute and 5-minute bars, the 1c/share cost row, `percent_of_equity(100)` per stock-day, with `capacity=Capacity(max_participation, impact=k)`, through `weir.capacity` at **$10k, $100k and $1M per stock-day** (`make(capital)` sets `SLEEVE = capital / n`).
- **The cap:** 10%, with 5% and 25% beside it (a `grid` axis).
- **`k`:** 0 (the cap alone), and `k = σ_bar`, the median standard deviation of one-bar returns on the eligible stock-days' regular-session bars, measured per timeframe in the script and printed (D9 with `Y = 1`), and twice that.
- **The open reference:** the default (the decision bar's volume), `rolling_mean(volume, 20)`, and the backtest-only `open_from="fill_bar"`. The gap between the default and `fill_bar` measures how much the intra-bar lookahead would have flattered the strategy (D1). On gappers the breakout candle's volume is high, so the default may cap less than the next bar would; the run says which way it goes.
- **Reported, per timeframe, cap, `k`, open reference and capital:** return, Sharpe with Lo's interval, average R, the share of entries capped, the fill rate, the mean and largest participation, impact as a share of gross P&L, carried exits and the bars they took, and `over_cap` (the stock-day's last-bar close, D7, can exceed the cap at 100×, and the count says how often). Plus the half-Sharpe capital.
- **The two trades that make the results** (CCTG on 1-minute bars, SXTC on 5-minute bars, README): their fill, participation and impact at each size, printed on their own, since each decides its timeframe's total.
- **Checks:** `max_participation=None, k=0` equals the study's run bit for bit except for fills on bars with no volume (D3), which the script lists (there should be none in regular hours); with a 100% cap and `k = 0` the trades differ from the study's only where an order exceeded its reference volume, and the script lists those; Rust == Python on the full run.
- **What the run must not do:** guess the result. Whether the cap binds at $10k on the next 1-minute bar of a 5×-relative-volume gapper is exactly what it measures. The pre-market bars' volume of 0 (README) doesn't matter here: entries are 09:30–15:30 and positions close before 16:00, so no fill happens on them (D3 would refuse to fill there if one did).

### 7.2 Crypto intraday: where the cap shouldn't bind

The same report on the crypto-intraday panel (UT Bot long-only and ATR Trend, 208 sleeves of the 20 most-traded coins, 15-minute bars, Binance's base volume), at 1×, 10× and 100× of its $10k sleeves, cap 10%, `k = 0` and `σ_bar`, with the default open reference and `fill_bar`. The expectation, to be confirmed: almost nothing capped at 1× and 10×, so the results equal the study's to the bit wherever nothing is capped. A `seg_exit` close (the study's exit before a hole in a coin's bars) is a user `exit_on_close`, not a delisting: if it is capped, its rest carries across the hole to the coin's next bar, and the script counts how often (it should be rare).

### 7.3 Prototype evidence in this document

Only §3.2's examples come from a prototype (a throwaway function of §3.1, run on hand-picked numbers); no real or synthetic backtest was run for this design. The numbers in §7 are phase 3's to produce.

## 8. Phases

Each phase is a PR that leaves main green.

1. **Python reference** (D1–D10, D12–D14): `Capacity`, `Orders(open_volume=)`, the `delist` argument, the capped broker with rests and impact, the four outputs, the trade list, `res.capacity`, live intents, expected fills and `unfilled`, the warning; the hand cases, the uncapped equality, the random corpus on Python, the replay, the invariants and the Python planted bugs. `engine="auto"` routes capacity programs to Python.
2. **Rust and the IR:** `broker.rs`, IR 15 (D13; the next free version at build time), the goldens, Rust == Python and batch == live on both engines, snapshots, the no-allocation and fuzz generators, the Rust planted bugs. `engine="auto"` sends them to Rust.
3. **The capacity report and validation** (D15, D16): `weir.capacity` on `weir.sweep`, `case-studies/capacity/` on synthetic data in CI, the real-data run on the owner's machine, and its README.
4. **The portfolio** (D11, §5.3), with its own goldens and the crypto-momentum portfolios at several capitals.
5. **Later, if the report shows it matters:** `k` as a series (D9's alternative).

## 9. Where this meets design 0022 (margin, liquidation and financing)

0022 is written at the same time and also changes the broker. The split: **0022 decides whether an order may be placed and which orders the account forces; 0021 decides how much of any order fills and at what price.** The coordinator of the five wave-1 designs (0019–0023) fixed the points below; 0022 states the same ones, and the owner can still change them when approving either document.

- **The order of operations at an entry** (0022 states the same in its §7.1):
  1. the size (the strategy's sizing mode, today's `size`, at the price before impact);
  2. **0022's margin cut**, at the price before impact;
  3. **0021's volume cap** (D1, D10);
  4. **0021's impact** on the capped quantity (D8), then the commission.

  The cap never raises a quantity, so a quantity 0022 allows stays allowed after it. Because the margin cut uses the price before impact, the impact on the filled quantity can take the margin used slightly past 0022's limit. That is 0022's to tolerate or check at the next close, as it does for any adverse move.
- **Liquidations are forced, like a delisting** (D7): never capped and never carried, filled in full wherever 0022 places them, with impact at their real participation (the participation-1 floor when the bar has no usable volume, D3), and counted. A liquidation is exit reason 7 (0022's); this design's `rest` is 6. Nothing about a liquidation is carried, so 0022 needs no multi-bar liquidation state.
- **Slots.** A liquidation fill is an exit in one of 0016's two slots, in the phase where 0022 places it, never a third. If a rest is pending when the account is liquidated, the liquidation replaces it (it closes the whole position, forced), so the bound of §3.4 holds.
- **Cost accounting.** Each partial fill pays its own commission (D10), and 0022's `q_max` allows for that. 0022 says which exit slot carries financing and the liquidation fee. This design leaves room for any choice. Each slot's P&L column holds its own fill's P&L, and the slot whose fill brings the position to 0 already carries the entry commission (§3.3), so it is the natural place for costs charged once per trade. Impact is part of the fill price, so it reaches cash and equity as slippage does, and whatever 0022 computes from equity sees it. Financing accrues on the position actually held, the smaller one after a capped entry.
- **The broker layout.** One scheme for every design changing the broker: **0022's flag word**. 0022 defines the word, this design takes its first bit (D13) and 0020 the next. Arg, param and output counts follow from the bits, never from a line's length.
- **IR versions** (provisional; the next free version at build time wins): 14 for 0019, **15 for this design**, 16 for 0022, 17 for 0023 and 18 for 0020. **Warning codes:** W0912 and W0913 are this design's; W0911 is 0020's.
- **Not here:** margin requirements, liquidation triggers, borrow fees and funding rates are all 0022's.

## 10. Out of scope

- **Account limits:** margin, buying power, liquidation rules, borrow fees, funding (design 0022).
- **Intrabar volume:** a fill intrabar or at the close is capped by the whole bar's volume even when its level is crossed in the bar's last second; Weir has no intrabar data (0014 §9). Fills at the open never read the bar (D1).
- **Fill prices other than the open, the level or the close** (a VWAP of the bar, the order's own execution path): a fill model of its own.
- **Permanent impact,** and impact that moves other instruments' prices.
- **Reconciling real partial fills** with the model's state, and execution algorithms (0015 §10): the execution layer's job; the model gives the participation to send.
- **Order-book models** (queue position for limits, spread as a function of size): the half spread stays a constant per strategy.
- **Carrying an entry's rest** (D4) and pyramiding (0014 D4).
- **`k` per instrument or per bar** (D9), until the report shows one constant isn't enough.

## 11. Phase 1 as built

LUC-104 built §8's phase 1 in the Python reference engine. What it had to decide, and what it found:

- **Compatibility first.** `tests/capacity_compat.py` was written and run on main (`fbc3fd9`) before any change; `tests/fixtures/capacity_compat.json` holds the saved text (without its `writer` line), `to_text()`, the fingerprint, the engine's own outputs and trade list on both engines, and a live snapshot after half the bars, for 135 programs without `capacity=`: 0016's cases, reversing strategies with two exit slots (with and without sleeves), and strategies that read a `volume` input without `capacity=`. They are unchanged. Its data are integer walks over 1024, as 0016's fixture's.
- **The flag word (D13, 0022 §5.1).** A capacity broker's params are the 15 of today, the tick pair (always written: `0 0` off a tick grid, which no real tick can be), the flag word (1), then `max_participation` (`+inf` for `None`), `k` and `open_from`: 21. Its args are today's 11, then the open reference, `volume` and the delisting flag (a constant false without sleeves). `engine_py.broker_flags` reads the word at param 17; `Broker` refuses any bit other than 0 and a capacity line of another length. Programs without capacity write no word, so their lines are unchanged.
- **The open reference (D1, D2).** The decision bar is the last bar the broker stepped, not the previous row: a bar with a NaN price makes no decision, and an order pending across it must still read its decision bar's volume. The compiler latches `open_volume` with a `scan` that moves only on rows whose open, high, low and close are all known (its captures are the row's NaN flag, the reference's NaN flag and the reference with NaN as 0, so none is ever NaN), and passes the broker `lag(latch, 1)`. The broker itself needs no new state, and its snapshot layout is unchanged; the scan's state is in the snapshot as any scan's is. The same latch is the `open_volume` output, so the live `max_qty` and `res.capacity` read what the fill reads. `open_from="fill_bar"` reads the `volume` arg instead. (The first version lagged by row, so a NaN-price bar between the decision and the fill handed the fill its own volume, usually NaN, and starved it even with no cap; the review found it, and a hand case, an uncapped-equality variant with NaN volume on the NaN-price rows, and a planted bug now cover it.)
- **An exit due that fills nothing writes its slot.** §3.1 says "a fill with `q = 0` doesn't happen: nothing is written". Phase 1 writes no price, P&L or commission for it, but does write its `exit_reason` and an `exit_qty` (or `exit2_qty`) of 0, in the next free slot. Without that, a stop crossed on a bar with no volume would leave no trace in the outputs, and `starved` (W0912), `Step.unfilled` and the trade's exit reason could not be derived from the outputs without new ones (§5.2 says the C ABI gets nothing new). The bound of §3.4 still holds: one exit attempt in phase 1 and one market-on-close in phase 2.
- **What starts a rest.** §3.1 step 3 says "if an exit filled on this bar … and the position is not flat". Built as: an exit that was due and left part of the position (a partial fill, or nothing because the budget was 0, D3). A reversal's close leg that fills in full doesn't start a rest, though the position after the bar (the new entry) isn't flat.
- **The trade's exit reason** is its first exit's, even one that was due and filled nothing, so `rest` never names a trade (§3.3): a stop crossed on a bar with no volume and filled at the next opens is a `stop` trade. `exit_fills` counts the fills that filled something.
- **Two extra strategy outputs.** A capacity strategy's program also outputs `volume` and `open_volume` (the reference read at this close), after the broker's 22 columns and before the account's. The live intents need `open_volume` for `max_qty` (D12), and `res.capacity` reads both. They aren't broker outputs, so the broker's 22 are as §3.5 says.
- **`res.capacity` (D14)** is computed from the bars alone (`orders.capacity_summary`): `entries`, `entries_capped`, `capped_share`, `fill_rate`, `carried` (trades with more than one exit fill), `exit_fills_max`, `participation_mean` and `participation_max` (each bar's filled units over its own volume), `impact`, `impact_share`, `starved` and `over_cap`. Two simplifications: `fill_rate` is in units, not notional (an entry that filled nothing has no fill price to weigh it by), and `impact_share` is the impact over the closed trades' P&L plus the impact (NaN unless that is positive). `over_cap` counts market-on-close fills larger than what was left of the bar's budget, which only a forced fill can be.
- **Impact in money** (§3.5's `impact` column) is `(|q| · point value) · impact`, i.e. `money_move`'s formula; the design's `Σ |q| · impact` leaves out the point value.
- **Signed exit quantities.** `exit_qty` and `exit2_qty` are the fill's signed quantity: negative when selling to close a long.
- **Live (D12).** An order filling at the next open carries `max_qty` (`cap` times the reference latched at this close, 0 when it is unusable, `+inf` when it is `+inf`); an exit at the open also carries `qty`, the position. Brackets and limits carry `participation`. `expected_fills` gain `qty` and `requested` per fill; a fill's impact is in its price, and the bar's total is `values["impact"]` (per-fill impact isn't in the outputs). `Step.unfilled` lists cut entries, partial exits and exits that filled nothing.
- **Routing, as 0019's phase 1.** `engine="auto"` runs capacity programs on Python; `engine="rust"` raises; `save()` / `saved_ir()` raise W0501 and `ir.to_text()` a `ValueError`, all naming phase 2. A Python snapshot's fingerprint is that of the saved form's lines under a placeholder header (as for 0019's operators); a capacity broker writes `exiting` after today's state (the open reference's latch is a `scan`'s state, not the broker's).
- **The `fill_bar` warning** has code **W0950**. 0021's D1 names no code for it, so the wave-1 coordinator allocated W0950: W0914–W0916 are 0022's, W0917–W0920 belong to 0023 and 0019, and W0921–W0949 are allocated to designs on open PRs.
- **The sweep** pairs a capacity program's trades with the same walk as `Result.trades` (`sweep.capacity_closed_trades`), and reads the extra trade columns.
- **Tests** (`tests/test_capacity.py`). The corpus (40 single instruments, a third on a tick grid, and 24 panels with sleeves) holds 4,609 capped entries, 3,344 carried exit fills, 314 rests finished by a market-on-close, 210 partial reversals, 322 two-exit bars and 943 starved bars (each asserted at well under that). On it: the invariants of §3.4 (the budget, entries never above their request, a rest with its exit pending and no bracket, no entry while exiting, every trade's exits adding up to its entry, `rest` naming no trade, the P&L identity with the open trade's partial exits), batch == live (the Python stream; the live panel with `backtest(live.log)`), the row schedule, each sleeve without a delisting equal to its instrument alone, causality, intra-bar causality (§3.6: on bars after a pending market order, a new high, low, close and volume on that bar and all later ones leave the fills at its open unchanged; with `fill_bar` the check fails, as it should), snapshots split at random bars, and the replay of the live intents through a matcher written from §3.1 alone (market orders, brackets, market-on-close, delistings; unticked, no limits). The uncapped equality holds bit for bit on the 18 shared columns and the trade list, with `+inf` volumes and with `None, k = 0` on positive volumes, each also with NaN volume on the bars without prices; every exit there closes the whole position, checked bar by bar. Hand cases: §3.2's three, a rest over three bars with a market-on-close on the second, the slot P&L with commissions, a partial reversal, a limit capped at its limit, a stop on a bar with volume 0 (and the rest starved again at the next open, whose decision volume is that 0), NaN, negative, zero and `+inf` volume, `None` still needing volume, a delisting forced over the cap and one on a bar with volume 0, a user market-on-close capped, an open reference read from the decision bar, and from it again across a bar without prices, sizing without impact, ticked impact rounding, and the live intents and `unfilled` (including a market-on-close cut to nothing after the bar's entry). Sweeps of capacity programs equal their backtests.
- **Planted bugs** (Python, by patching): all fourteen of §6 are caught, and a fifteenth, the open reference lagged by row instead of from the last stepped bar (the hand case and the uncapped equality with NaN-price rows), each by the check §6 names or a stronger one: the budget not shared (the hand cases, the invariants), impact on the fill's own `q / V` (the hand cases, the replay), an entry's rest carried (the hand cases, the invariants), an exit's rest cancelled (the hand cases, the invariants), the entry commission on the first partial exit (the slot-P&L hand case), a bracket active while exiting (the invariants), the delisting close capped (the delisting check, the hand cases), NaN volume as no cap (the hand cases, the invariants), the open reference read on the fill bar and a `fill_volume`-style expression (the intra-bar causality check, the hand cases), a delisting read from the market-on-close argument (the hand cases), a NaN impact for a forced fill with no volume (the hand case), impact rounded to the nearest tick (the ticked hand case), and sizing with impact (the sizing hand case).
- **Found here, in the design:** §6's ticked hand case "2.0000000001 ticks (2, not 3, after the snap)" doesn't snap under 0002's rule: the snap window is `2^-36` of the tick count, about `3·10^-11` ticks at 2, and `10^-10` is outside it, so that impact is 3 ticks. The hand case uses an impact `2^-40` above 2 ticks (2) and 2.0001 ticks (3).

