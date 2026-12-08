# Design: capacity and liquidity (volume caps, partial fills, price impact)

Status: **proposed** (LUC-82, 8 December 2026). Docs only: nothing is built until the owner approves or changes D1–D16. It changes how much of an order fills and at what price. The account side of the broker (margin, liquidation, borrow, funding) belongs to design 0022 (margin, liquidation and financing), written at the same time; §9 says where the two meet.

## 1. Problem

Every order in Weir fills in full, at any size. The #14 broker ([0014](0014-order-layer.md)) fills a market entry at the next open, a stop at its level, a market-on-close at the close, and the only cost of size is `Costs` (commission, slippage, half spread), all linear in the quantity. The portfolio broker ([0015](0015-portfolio-broker.md)) is the same: it rounds to lots and skips orders below `min_notional`, but never asks whether the market could take the order.

That flatters exactly the strategies the case studies test:

- **[Bull flag](../../case-studies/bull-flag/)**: US small caps from $2 to $20 on 1-minute and 5-minute bars, $10,000 per stock-day, 100% of it per trade. The median 1-minute trade buys about 2,500 shares of a $3.93 stock at the next open. At 100× that is 250,000 shares in one minute of a stock that may have traded a few tens of thousands in that minute: today it fills completely, at the open, plus one cent.
- **[Crypto intraday](../../case-studies/crypto-intraday/)**: the 20 most-traded Binance coins on 15-minute bars, $10,000 per sleeve. A top-20 coin's 15-minute bar usually trades millions of dollars, so the cap should not bind at the study's size, and the design must show that it doesn't.

A backtest that ignores liquidity can't tell a strategy that works with $10,000 from one that works with $10M, and the strategies most likely to look good (thin stocks, fast moves, one squeeze) are the ones whose size the market limits most.

**Goal:** a fill model that knows the bar's volume, opt-in, with every guarantee kept and tested: **backtest == live bit for bit**, **Rust == Python**, **no lookahead**, **no allocation or panic on the tick path** (0006 D6), and **old programs keep their exact outputs** (0006 D2). Concretely:

1. a cap on each bar's fills as a share of that bar's volume;
2. partial fills, with a rule for every kind of order's unfilled rest;
3. a price-impact cost that grows with the order's share of the volume;
4. a capacity report: return, Sharpe and the share of orders capped, at several capital levels.

### 1.1 What a bar can hold today, and with a cap

From `Broker.step` (`engine_py.py`, mirrored in `engine/src/broker.rs`; 0016 §1.1), a bar has two phases: **the open and intrabar** (one of: a pending market entry, which first closes an opposite position; a resting limit entry while flat; a pending market exit; the brackets) and **the close** (a market-on-close exit). So at most one entry and two exits, and a second exit only after a reversal.

This design keeps both phases exactly as they are and adds one rule: **every fill of the bar draws on one budget, `max_participation × V`, in the order it happens.** §3.4 shows that the bound stays one entry and two exits, so 0016's second exit slot is enough, and no third column set is needed.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | Which volume does the cap read? | **The fill bar's own volume.** A bar's fills may total at most `max_participation × V`, with `V` the volume of the bar the fills happen on, shared by every fill of that bar in time order (§3.1). That is what the market traded while the order was working, and the thin bar is exactly the case the problem names. It reads no more than the fill model already does: the broker reads the fill bar's high and low to decide stops, and rules can't read the broker's outputs (0014 D1), so nothing reaches a decision. A cap known in advance stays available: `Orders(fill_volume=...)` (D2) can pass a lagged average. | **A rolling average volume, known at the decision.** The quantity could then be capped when the order is placed, and the intent would carry it. But it misses the thin bar the problem is about (a $100k order on a bar that traded $20k fills in full if the last 20 bars were busy), and the bars where this matters most, gappers, are the ones whose volume differs most from their average. Expressible anyway through D2. |
| D2 | Which column is required? | **An input named `volume`, of type `Volume`, in the instrument's units** (shares, coins, contracts), as the fill model already finds `open`, `high`, `low` and `close` by name (0014 §3). A strategy with `capacity=` and no such input is refused at compile time (W0405, with the hint). `Orders(fill_volume=expr)` overrides it with any `Volume` series, **read on the fill bar** (unlike every other `Orders` field, which is read at the decision close; the docstring and `weir explain` say so): `rolling_mean(lag(volume, 1), 20)` gives D1's alternative, `quote_volume / close` converts a notional volume. | **Quote (notional) volume:** the cap would compare money with money, but converting needs a price, and which one (the open, the close, a VWAP the data doesn't have) is a choice the user should make in the open, through `fill_volume=`. Binance and Yahoo both give base volume, which is what the bull-flag and crypto studies already read. |
| D3 | Missing, zero or negative volume | **No fill on that bar.** A volume that is NaN, zero or negative gives a budget of 0: nothing fills, and each order follows its own rule for an unfilled rest (D4, D5). It is counted (`starved`) and warned once per backtest (D14). `+inf` means no cap and no impact on that bar, which is how a test or a user turns the model off for chosen bars. A bar with a NaN price is skipped as today, before any of this. | **NaN means no cap:** silently optimistic exactly where the data is worst. **Refuse the input:** the bull-flag data has volume 0 on every pre-market bar (its README), and those bars are real prices; a strategy that can't trade there (it doesn't: entries are 09:30–15:30) shouldn't be refused for them. |
| D4 | The unfilled rest of an entry | **Cancelled at the end of the bar.** A market entry, a limit entry and a reversal's new leg each fill what the budget allows, and the rest is dropped. A trade therefore has exactly one entry fill, so its average price, `from_entry` levels, entry commission and brackets are exactly today's, on a smaller quantity. The intent is "a participation order for one bar" (D12), which a live trader can place. | **Carry the rest to the next bar:** a trade would then grow over several fills, which is pyramiding in all but name (0014 D4 and §9 left it out): the average price moves, `from_entry` levels and break-even need a rule for which entry they follow, the entry commission is paid several times, and the strategy keeps buying on a signal it decided bars ago and never re-decided. |
| D5 | The unfilled rest of an exit | **Carried until flat.** A stop, a target, a market exit, a reversal's close leg or a market-on-close that fills only in part leaves the rest as a **market exit at the next bar's open**, capped again, with reason `rest` (6), bar after bar until the position is flat. While a rest is pending the brackets are off (as after any exit today), and every new entry is ignored under both policies: an exit in progress finishes first. A market-on-close on a later bar takes whatever the open left (§3.2). | **Cancel the rest:** a stopped-out trade would stay open with no stop, a position the strategy has decided to close. An exit is not a choice the strategy can take back, so the model must keep working it, as a trader would. **Carry it as the original order kind** (a stop rest stays a stop): the level has already been crossed, so it is a market order in all but name. |
| D6 | Reversals | **The close leg first, then the new entry from what is left of the budget** (0016 D5's order). If the close leg fills in full, the new position opens with `min(requested, budget left)`. If the close leg fills only in part, **the new entry is cancelled** (one position at a time: it can't open while the old one is still partly held) and the rest exits as in D5. | **One net order of twice the size:** 0016 D8 already rejected it for the trade list and the replay. **Keep the new entry pending until flat:** more state, and a stale signal (D4's argument). |
| D7 | Forced closes: a delisting | **Never capped.** A sleeve's `_delist` close (0004 §10) has no later bar to carry a rest to, so it fills in full at the close, **with impact at its real participation** (which can exceed 1), and is counted (`over_cap`) and warned once per backtest (D14). A user's `exit_on_close=` is not forced: it is capped like any exit. **Liquidations are 0022's** (§9): they are exits, so they are capped and carried. | **Cap it and write off the rest:** a loss Weir would have to invent a price for. **Cap it and keep the rest:** the instrument has no more bars, so the rest can never fill. |
| D8 | Price impact: the model | **A square root in the bar's participation.** A fill of `q` units that brings the bar's filled total to `u` (this fill included) moves its price against the trader by `impact = price · (k · sqrt(u / V))`, on top of today's slippage and half spread: `fill = raw ± (adv + impact)`. The square root is the empirical law of metaorder impact (Almgren et al. 2005; Tóth et al. 2011, Y of order 1), measured over many markets and sizes. Using the bar's running total `u` means splitting a bar's volume between two fills (a reversal's legs) costs no less than one fill of the same total. `sqrt` is correctly rounded in IEEE 754 (Rust's `f64::sqrt`, Python's `math.sqrt`), so both engines give the same bits. Impact is temporary: it moves the fill price only, never the bars that follow (the data are what they are). | **Linear in participation** (Kyle's λ): understates the cost of small orders and overstates large ones against the evidence, and costs grow with the square of the size. **Each fill's own `q / V`:** cheaper to split a bar's volume into two fills, which no market rewards. **A permanent component** moving later prices: Weir replays recorded bars and can't move them. |
| D9 | Price impact: its parameter | **One constant, `k`: the fraction of the price that trading the bar's whole volume would cost** (`u = V`). The law's form is `Y · σ · sqrt(Q / V)` with `σ` and `V` over the same horizon; per bar that is the bar's return volatility, and `k = Y · σ_bar` with `Y ≈ 1`. So `k` is set per strategy from the bars it trades (§7 measures `σ_bar` for the bull-flag bars), and swept in the capacity report. **Default 0** (no impact) when `capacity=` is given without it. | **`k` as a series** (a per-instrument, per-bar `σ`, e.g. a lagged rolling volatility): more faithful across instruments, and a natural phase 5 (`Orders(impact_vol=...)`, read at the decision like a stop level). Left out of v1 because one constant per study is enough to answer "does capacity bind", is one number to approve, and the report can sweep it. |
| D10 | Sizing and the order of the arithmetic | **Size first, from the price without impact; then cap; then impact on the capped quantity; then commission.** The requested quantity is today's (`size(side, raw ± adv, stop)`), so the sizing modes need no change. The filled quantity is `side · min(|requested|, budget left)`, unrounded (the #14 broker has no lots). Its price adds impact (D8), and the commission is 0014's, on the filled quantity at that price. **Each fill pays the per-order commission**: in live (D12) each bar's fill is its own order. Brackets `from_entry` are relative to the fill price, impact included, as they are relative to the fill price with slippage today. | **Size with impact included:** the quantity and the impact depend on each other (a fixed-point problem per fill, as 0015's cost solve) for a second-order effect on the quantity, while the cap usually binds far more. |
| D11 | Sleeves and portfolios | **Sleeves need nothing new:** each lane is its own #14 broker, with its own volume and budget. **The portfolio** (0015) caps each lane's rebalance fill by its bar's volume, with impact, and **cancels the rest** (the next rebalance targets again from the units actually held: D4's rule, and 0015 D7's drift handles the rest); a liquidation's rest is carried (D5; 0015 already retries a lane that can't trade); a delisting close is forced (D7). Capped sells free less cash, which 0015's shortfall rule (§4.1 step 2, W0906) already scales the buys for. The cost solve leaves impact out: it isn't known at the decision close; D15's cash buffer and the shortfall rule absorb it. Phase 4. | **Carry a rebalance's rest:** a lane would keep trading towards a target from days ago between rebalances. **Impact in the solve, from a lagged volume:** an estimate the fills won't match, in a solve that is specified to the bit; later, if the report shows it matters. |
| D12 | Live | **The paper mirror stays a mirror** (0014 D2): the live engine runs the same broker on the same bars, the volume included, so its state follows the modelled fills and `backtest(live.log)` reproduces every step bit for bit. **Intents** gain the cap: an entry intent is `qty` (the requested size, as today) with `participation=max_participation`, to be sent as a participation order for the next bar and cancelled at its end (D4); a pending rest is an `exit` intent with `qty` = the position, every bar until flat. **`expected_fills`** gain `qty`, `requested` and `impact` per fill, and `Step.unfilled` lists the orders the model cut, with the part cut. Comparing them with the real fills now measures fill rate as well as slippage. | **Follow the real fills** (a real partial fill becomes the model's position): the strategy's state would depend on the broker's reports, which 0014 D1 deliberately keeps out; backtest == live would no longer be something the engine can check. Reconciling the two is an execution-layer feature, out of scope (§10). |
| D13 | IR and compatibility | **Opt-in, and a new kind of broker line.** Only a strategy with `capacity=` gets the new broker: **12 args** (the volume last), **19 params** (today's 15, the tick pair always written, `0 0` when untyped, then `max_participation` and `k`), **22 outputs** (0016's 18, then `entry_req`, `exit_qty`, `exit2_qty`, `impact`; §3.5). The IR version is the next free one at merge (main is at 13; 0019, 0020, 0022 and 0023 may take some first). Every other program keeps its version, text, fingerprint, outputs and goldens. A 19-param line can't be confused with today's ticked broker, which has 17. | **Always write the new line:** every saved strategy would change its text and fingerprint for columns that are always empty, and snapshots keyed by fingerprint (0006 D7) would stop matching (0016 D3's argument). **A new op name:** 0016 D3 rejected it. |
| D14 | Reporting in a backtest | **`res.capacity`**, a summary: entries requested and capped, the fill rate (Σ filled / Σ requested notional), exits carried and the bars they took to finish, the largest participation, impact as money and as a share of gross P&L, `starved` and `over_cap` counts. **A warning (the next free W09xx code, W0911 if free) once per backtest, only for `starved` and `over_cap`**: capping is the feature, not an anomaly, so it is reported, not warned. | Warn whenever an order is capped: on a thin universe every backtest would warn, and warnings people learn to ignore hide the two that matter. |
| D15 | The capacity report | **`weir.capacity(make, data, capital=[...])`**, built on `weir.sweep` (0017) with `capital` as the swept argument: `make(capital=c)` returns the strategy at that capital, so the user says how sizes scale (a `percent_of_equity` strategy scales by itself; one sized in `units` must scale them). One row per level: return, Sharpe with Lo's interval, drawdown, trades, the share of entries capped, the fill rate, the mean and largest participation, impact as a share of gross P&L, carried exits, `over_cap`; and the capital where the Sharpe falls to half its smallest-capital value, interpolated in log capital. It lives in a new module (`python/weir/capacity.py`), not in `weir/research.py`, whose hash the bull-flag shadow run records. | **A method on the result** (`res.capacity_curve()`): it would have to rebuild the strategy at other capitals without a factory, which only works for `percent_of_equity` sizing. **Rerun loops in each case study:** the sweep already runs settings in parallel, bit for bit with each run alone. |
| D16 | Validation | **The bull-flag study at its real size, 10× and 100×** ($10k, $100k and $1M per stock-day), both timeframes, cap 10% with 5% and 25% beside it, `k` from the bars' measured volatility and 0; **the crypto-intraday study** at 1×, 10× and 100× as the case where the cap shouldn't bind (§7). In a new folder, `case-studies/capacity/`, importing the two studies read-only: the bull-flag shadow run fingerprints `study.py`, `pattern.py`, `fetch_data.py` and `shadow.py`, so they must not change. | Change the bull-flag study itself: its pre-registered fingerprint would refuse the shadow run. |

## 3. Semantics

### 3.1 One bar, exactly

For a broker with `capacity=`, each bar *t*, in this order. Every step is 0014's and 0016's; only the budget, the rest and impact are new.

0. The outputs start as today (0016 §3.1), plus `entry_req = NaN`, `exit_qty = NaN`, `exit2_qty = NaN`, `impact = 0`. A bar with a NaN open, high, low or close is skipped as today. Otherwise `B = max_participation · V` if `V > 0` (NaN, zero and negative give `B = 0`, D3; `max_participation = None` gives `B = +inf`), and `u = 0` (the units filled on this bar so far).
1. **At the open and intrabar** (one of, as today):
   - **a pending rest** (D5): a market exit of the position at the open, reason `rest`, capped;
   - **a pending market entry on the other side** (a reversal): the close leg at the open, reason `reverse`, capped; then, **only if the position is now flat**, the new entry at the open, capped by what is left (D6);
   - **a pending market entry while flat**, or **a resting limit entry while flat** (at the open or the limit, as today): capped, the rest cancelled (D4);
   - **a pending market exit** at the open (`exit`), or **the brackets** (`stop`, `target`, at the open on a gap or at the level): capped.
2. **At the close:** a market-on-close exit, if its argument is true and a position is open: capped by what is left, except a sleeve's delisting close, which is forced (D7).
3. **The rest:** if an exit filled on this bar (at 1 or 2) and the position is not flat, or a rest was pending and the position is not flat, a rest is pending for the next bar: `exiting = true`, the brackets are cleared, `pend_exit` is 1 (so the existing "exit at the next open" intent appears, D12). A flat position clears `exiting`.
4. Level updates, the break-even check, this bar's orders for the next bar (**no entry is placed while `exiting`**, under either policy), and the mark to market, as today.

**A capped fill**, for an order of `r` units requested (signed) at the raw price `raw` (the open, a level or the close):

```text
q      = sign(r) · min(|r|, max(0, B − u))
u      = u + |q|
impact = price(raw) · (k · sqrt(u / V))       # 0 when k == 0 or V == +inf
px     = raw + side · (adv + impact)          # side +1 for a buy, −1 for a sell
```

On a tick grid (0002), `adv` is whole ticks as today and `impact` becomes a whole number of ticks **rounded up** (against the trader), after 0002 §4.4's snap, so a value a few ulps over a tick doesn't cost a whole tick more: `n = snap_or_ceil(impact · q_tick / p_tick)`. The sum is checked against ±2^53 ticks as every ticked fill is (`fill_price`). A fill with `q = 0` doesn't happen: nothing is written, no commission is paid.

For an exit, `r` is the whole position (`−qty`). For an entry, `r` is today's size at `raw ± adv` (D10). P&L and cash are today's formulas on `q`: `pnl = money_move(q, px) − comm(q, px)` for an exit (the position falls to `qty + q`, `avg` unchanged), and `cash −= comm(q, px)` for an entry.

### 3.2 Worked examples

From a throwaway prototype of §3.1 (a 30-line Python function, not committed), with no slippage:

- **A capped entry.** 2,500 shares requested at a $4.00 open; the bar trades 12,000; cap 10%, `k = 0.02`. `B = 1,200`, so 1,200 shares fill; `impact = 4.00 · 0.02 · sqrt(0.1) = 0.0253`, fill at $4.0253, or **$4.03** on a cent grid (2.53 ticks rounded up). The other 1,300 are cancelled; the trade is 1,200 shares for its whole life.
- **A carried stop.** 1,200 shares held, stop at $3.90 crossed intrabar on a bar that trades 8,000: 800 fill at `3.90 − 3.90 · 0.02 · sqrt(0.1) = $3.8753`, reason `stop`; 400 are carried. At the next open, $3.85 on a bar of 20,000 shares, the 400 fill (`u/V = 0.02`) at $3.8391, reason `rest`. The trade closes there: two exit fills, exit reason `stop`, exit price their quantity-weighted average.
- **A reversal sharing the budget.** Long 300, a sell is pending; the bar trades 5,000, cap 10%, so `B = 500`, `k = 0.01`, open $10. The close leg fills all 300 at $9.9755 (`u = 300`); the short entry asks for 500 and gets the 200 left, at $9.9684 (`u = 500`: the second leg pays the bar's total participation). The new position is short 200.

These three are the first hand cases of §6, computed again by hand there.

### 3.3 The trade list

A trade still has one entry fill (D4). It may have several exit fills: a first exit (any reason) and then `rest` fills, at most one per slot per bar. `trades_from_bars` (and `sweep.closed_trades`, LUC-61's vectorised `_trade_table`) walk each bar's fills in 0016 §3.3's order, as today, with one change: **an exit closes the trade only when the position after it is 0**; an exit that leaves a position open adds to the trade. A trade's:

- **exit price** is the quantity-weighted average of its exit fills, `Σ(|q|·px) / Σ|q|`, summed in time order;
- **exit reason** is its first exit's (`stop`, `target`, `exit`, `reverse`, `close`), so a stopped trade is still a stop; `rest` never names a trade;
- **exit bar** is its last fill's; **`exit_fills`** (a new column) counts them;
- **P&L** is the sum of its exit fills' P&L. Each slot's P&L column holds the fill's own P&L, and the entry commission is subtracted **in the slot of the fill that brings the position to 0** (today it is subtracted in the only exit slot, so an uncapped trade's columns are unchanged).

The P&L identity (`final equity = capital + Σ trade P&L + open trade's mark`, 0016 §3.3) holds as before, and is checked on every random run.

### 3.4 Invariants

- **Budget:** on every bar, the units filled (entries and exits, every slot) total at most `B`, except a forced delisting close (D7), which is counted.
- **One entry, two exits per bar** (0016 §1.1, unchanged): phase 1 fills a rest, or a reversal's close leg and maybe an entry, or an entry, or one exit; phase 2 fills one market-on-close. A rest and a reversal can't both be pending (no entry is placed while exiting). So 0016's two exit slots are enough.
- `|entry_qty| ≤ |entry_req|` with the same sign; an entry is never followed by a second entry in the same trade.
- While `exiting`, no bracket is active and no entry fills; `exiting` ends exactly when the position is 0.
- **An uncapped broker is today's broker:** with `V = +inf` on every bar (or `max_participation=None` and `k = 0`) every one of the 18 shared outputs equals the broker without `capacity=`, bit for bit, and `exit_qty` is the position closed.

### 3.5 Outputs

The 22 outputs of a capacity broker: 0016's 18 (`exit2_*` always present, because a carried rest plus a market-on-close is a two-exit bar even without reversals), then:

| Output | Meaning |
|---|---|
| `entry_req` | the requested entry quantity (signed) on a bar where an entry was due, NaN otherwise; `entry_qty` (existing) is what filled, NaN if nothing did |
| `exit_qty`, `exit2_qty` | the signed quantity of each exit slot's fill (needed now that an exit can be partial) |
| `impact` | the money this bar's impact cost, `Σ |q| · impact` over its fills (`money_move`'s formula on a tick grid) |

`Result.bars`, `Step.values` and `PanelResult.bars` always have the four columns, filled with NaN and 0 for other brokers, so user code sees one schema (0016 D3's rule). The volume itself is an input, so the capacity report reads participation from the bars without another output.

### 3.6 Causality

Nothing a rule can read changes. Orders are decided at close *t−1* from data up to *t−1*. A fill at *t* reads bar *t*'s prices (as today) and its volume (new). The broker's outputs can't feed a rule (0014 D1), so the volume of *t* can't reach a decision made before *t*. A rest pending at the close of *t* depends on bar *t* only. The causality property test (changing anything after *t* leaves every output up to *t* unchanged) applies as it stands, with volume among the values it perturbs.

`Orders(fill_volume=...)` is read on the fill bar, so it may read that bar's own volume, as the default does; W0106's check (a market-on-close argument must be known before the close) doesn't apply to it, because it decides how much fills, not whether to trade.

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
    # Orders(..., fill_volume=rolling_mean(lag(volume, 1), 20))  # D1's alternative: a cap known in advance

res = bull_flag.backtest(panel)
res.capacity          # D14: entries capped, fill rate, carried exits, impact, starved, over_cap
res.trades            # one row per trade; exit price averaged over its exit fills; exit_fills

live = bull_flag.live(universe=[...])
step = live.update(t, {...})
step.intents          # entries with participation=0.10; a carried rest as an exit of the whole position
step.expected_fills   # per fill: qty, requested, price, impact
step.unfilled         # orders the model cut on this bar, and by how much
```

- **`Capacity(max_participation=0.1, impact=0.0)`**: `max_participation` in (0, 1] or `None` (no cap, impact only); `impact` ≥ 0. Both are constants of the strategy, written as params, so a sweep over them makes one program per setting (0017 D1).
- **`capacity=None` is the default**: no volume is read, and the program is exactly today's.
- **The portfolio** (phase 4): `@portfolio(..., capacity=Capacity(...))` with a `volume: Volume` input (or `Weights(fill_volume=...)`).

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

- `Broker`: `capacity = params has 19 entries`; state gains `exiting`; `step` computes `B` and `u`, and `open` / `close` take the requested quantity, cap it, add impact, and write `entry_req`, `exit_qty`, `exit2_qty`, `impact` into `out[18:22]`. `close` becomes a partial close (`qty + q`), and the slot's P&L subtracts `entry_comm` only when the position reaches 0 (§3.3).
- `Capacity` (a frozen dataclass, beside `Costs`), `Orders(fill_volume=)`, and `Strategy._broker`: the volume arg (the `volume` input, or `fill_volume`), W0405 when there is none, the 19 params.
- `BROKER_OUTPUTS` gains the four outputs (types `Volume`, `Volume`, `Volume`, `Notional`); `MULTI_OUT["broker"]` returns 22 for a capacity broker.
- `trades_from_bars`, `_trade_table`, `sweep.closed_trades`, `orders.fills()`, `Result.capacity`, the live `Step` (D12) and the W09xx warning (D14).
- `engine="auto"` runs capacity programs on Python until phase 2; `engine="rust"`, `save()` and `to_text()` raise naming phase 2 (0015 and 0016's pattern).

### 5.2 Rust (`broker.rs`, `ir.rs`)

- `out: [f64; 22]`; `n_out()` is 15, 18 or 22. `with_ticks` accepts 12 args with 19 params. The budget, `u` and the slot counter are locals or per-step fields reset at the top of `step_with_overflow`; `exiting` is a field. **Nothing allocates and nothing panics**: the module's lint rules apply, `sqrt` of a NaN or negative is never taken (`V > 0` and `u ≥ 0` are checked first), and the tick rounding reuses `TickScale::level_to_ticks`.
- `ir.rs`: the parser tells a capacity broker by its 19 params (the version check refuses it below the new version, as `Broker::check_version` does for two exits); a `CAPACITY_VERSION` constant; the refused-version golden moves up one.
- **Snapshots:** a capacity broker writes today's 12 values and `exiting` (one more `u8`). The layout differs only for programs whose fingerprint differs, so the snapshot format stays at version 1 (0015 phase 4's argument).
- **C ABI:** nothing new: the volume is an input like any other, and outputs are counted per program. `weir.h` and `docs/rust.md` list the columns.

### 5.3 The portfolio (phase 4)

`portfolio_row` gains a per-lane `volume` arg and two params; each lane's fill is capped and priced by §3.1's formulas with that lane's `B` and `u`, inside 0015 §5.4's order (sells, then buys, each in lane order), so a lane's budget is never shared with another lane's. A capped rebalance order's rest is dropped (`order` cleared, a new per-lane `cut` output); a liquidation's rest stays pending. The shortfall factor is computed after the capped sells, as today. One new per-lane output, `fill_impact`. A new IR version, only for portfolios with a cap.

## 6. Testing

- **Hand cases** (Python and Rust): §3.2's three, each computed by hand in the test from §3.1's formulas on numbers where a wrong order of operations changes the bits; a rest that takes three bars to finish, with a market-on-close on the second; a reversal whose close leg is partial (the entry is cancelled); a limit entry capped at its limit; a stop crossed on a bar with volume 0 (no fill, carried); NaN and negative volume; `+inf` volume; a delisting close over the cap (forced, counted, impact above `k`); a ticked impact of 2.0000000001 ticks (2, not 3, after the snap) and of 2.4 (3).
- **The uncapped equality** (§3.4): random strategies with `V = +inf`, and with `max_participation=None, k=0`, equal today's broker on the 18 shared columns, bit for bit, on both engines. This is the strongest single check that the refactor of `open` and `close` changed nothing.
- **Random strategies,** from the generators of 0014 phase 3, 0004 phase 5 and 0016 §6, with `capacity=`: random caps (1% to 100%), `k` from 0 to 0.1, random volumes (a lognormal around the order sizes, so caps bind often, with planted zeros, NaNs and spikes), single instruments and panels with sleeves, both policies, market-on-close, limits, ticks. **The test asserts the corpus holds at least a few hundred capped entries, carried exits, rests that finish on a market-on-close, partial reversals and two-exit bars**, so nothing is checked vacuously. Then, bit for bit on all 22 outputs: **Rust == Python**; **batch == live** (`Stream`, `PanelStream`, the Python row schedule, and `LivePanelStrategy` with `backtest(live.log)`); **causality** (volume among the perturbed values).
- **Invariants on every run:** §3.4's; the P&L identity with partial exits; the trade list replayed from the fills (every trade's exit quantities sum to its entry quantity); no entry fills while exiting.
- **Replay:** 0014's naive matcher learns the cap, the rest and impact, written again from §3.1 alone, and reproduces the trade list and `expected_fills` from the live intents and the bars' volumes.
- **Compatibility:** every golden runs unchanged; the compatibility fixtures of 0016 (`two_exits_compat.json` and LUC-64's overlay) pass unchanged on both engines; programs without `capacity=` keep their saved text and fingerprint.
- **New goldens** (generated once, never regenerated): one instrument on a cent grid (capped entries, a three-bar rest, a partial reversal, a market-on-close rest, zero and NaN volume) and a panel with sleeves (a delisting over the cap, a rest across a gap, a late listing), at the new IR version.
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
  - impact rounded to the nearest tick instead of up: the ticked hand case;
  - sizing with impact included: the capped-entry hand case.

## 7. Validation

All in a new folder, `case-studies/capacity/`, whose script imports the bull-flag and crypto-intraday studies' functions and data **read-only**: none of their files changes, so the shadow run's fingerprint and `weir/research.py`'s hash stay as they are. The real-data runs need the owner's machine (Yahoo's and Binance's data aren't in CI); the tests run on synthetic panels with the same shapes.

### 7.1 The bull flag at its real size, 10× and 100×

- **The strategy**, unchanged: the headline pattern on 1-minute and 5-minute bars, the 1c/share cost row, `percent_of_equity(100)` per stock-day, with `capacity=Capacity(max_participation, impact=k)`, through `weir.capacity` at **$10k, $100k and $1M per stock-day** (`make(capital)` sets `SLEEVE = capital / n`).
- **The cap:** 10%, with 5% and 25% beside it (a `grid` axis).
- **`k`:** 0 (the cap alone), and `k = σ_bar`, the median standard deviation of one-bar returns on the eligible stock-days' regular-session bars, measured per timeframe in the script and printed (D9 with `Y = 1`), and twice that.
- **Reported, per timeframe, cap, `k` and capital:** return, Sharpe with Lo's interval, average R, the share of entries capped, the fill rate, the mean and largest participation, impact as a share of gross P&L, carried exits and the bars they took, and `over_cap` (the stock-day's last-bar close, D7, can exceed the cap at 100×, and the count says how often). Plus the half-Sharpe capital.
- **The two trades that make the results** (CCTG on 1-minute bars, SXTC on 5-minute bars, README): their fill, participation and impact at each size, printed on their own, since each decides its timeframe's total.
- **Checks:** `max_participation=None, k=0` equals the study's run bit for bit (§3.4's uncapped case); with a 100% cap and `k = 0` the trades differ from the study's only where an order exceeded its fill bar's whole volume, and the script lists those; Rust == Python on the full run.
- **What the run must not do:** guess the result. Whether the cap binds at $10k on the next 1-minute bar of a 5×-relative-volume gapper is exactly what it measures. The pre-market bars' volume of 0 (README) doesn't matter here: entries are 09:30–15:30 and positions close before 16:00, so no fill happens on them (D3 would refuse to fill there if one did).

### 7.2 Crypto intraday: where the cap shouldn't bind

The same report on the crypto-intraday panel (UT Bot long-only and ATR Trend, 208 sleeves of the 20 most-traded coins, 15-minute bars, Binance's base volume), at 1×, 10× and 100× of its $10k sleeves, cap 10%, `k = 0` and `σ_bar`. The expectation, to be confirmed: almost nothing capped at 1× and 10×, so the results equal the study's to the bit wherever nothing is capped. A `seg_exit` close (the study's exit before a hole in a coin's bars) is a user `exit_on_close`, not a delisting: if it is capped, its rest carries across the hole to the coin's next bar, and the script counts how often (it should be rare).

### 7.3 Prototype evidence in this document

Only §3.2's examples come from a prototype (a throwaway function of §3.1, run on hand-picked numbers); no real or synthetic backtest was run for this design. The numbers in §7 are phase 3's to produce.

## 8. Phases

Each phase is a PR that leaves main green.

1. **Python reference** (D1–D10, D12–D14): `Capacity`, `Orders(fill_volume=)`, the capped broker with rests and impact, the four outputs, the trade list, `res.capacity`, live intents, expected fills and `unfilled`, the warning; the hand cases, the uncapped equality, the random corpus on Python, the replay, the invariants and the Python planted bugs. `engine="auto"` routes capacity programs to Python.
2. **Rust and the IR:** `broker.rs`, the new IR version (numbered at merge), the goldens, Rust == Python and batch == live on both engines, snapshots, the no-allocation and fuzz generators, the Rust planted bugs. `engine="auto"` sends them to Rust.
3. **The capacity report and validation** (D15, D16): `weir.capacity` on `weir.sweep`, `case-studies/capacity/` on synthetic data in CI, the real-data run on the owner's machine, and its README.
4. **The portfolio** (D11, §5.3), with its own goldens and the crypto-momentum portfolios at several capitals.
5. **Later, if the report shows it matters:** `k` as a series (D9's alternative).

## 9. Where this meets design 0022 (margin, liquidation and financing)

0022 is written at the same time and also changes the broker. The split: **0022 decides whether an order may be placed and which orders the account forces; 0021 decides how much of any order fills and at what price.** Concretely:

- **Order of operations on one fill:** the requested quantity (the strategy's size) → **0022's limits** (margin, buying power: they may reduce or refuse it, at the decision or at the fill, as 0022 decides) → **0021's cap and impact** at the fill. The cap never raises a quantity, so a quantity 0022 allows stays allowed after the cap.
- **Liquidations are exits.** A forced close that 0022 orders (a margin call, a liquidation) goes through §3.1 like any exit: capped, with impact, its rest carried bar by bar (D5). So 0022 must expect a liquidation that takes several bars, during which equity can keep falling (and below zero), and say what the account does meanwhile. 0015's liquidation already retries a lane that can't trade, which is the same shape. If 0022 prefers liquidations to be forced (filled in full, like a delisting, D7), that is one switch here, and the two documents should agree on it before either is built.
- **Costs flow into the account.** Impact is part of the fill price, so it reaches cash and equity the way slippage does; whatever 0022 computes from equity (margin used, financing on the position held) sees it with no extra wiring. Financing and borrow accrue on the position actually held, which after a capped entry is the smaller one.
- **State and IR.** Both add broker params, outputs and maybe state. Whichever merges second rebases onto the other: the broker line's param count must stay unambiguous (§2 D13), the slot rule of 0016 must still bound the exits per bar (a liquidation fill is an exit in one of the two slots, never a third), and the IR versions are numbered at merge.
- **Not here:** margin requirements, liquidation triggers, borrow fees and funding rates are all 0022's.

## 10. Out of scope

- **Account limits:** margin, buying power, liquidation rules, borrow fees, funding (design 0022).
- **Intrabar volume:** the cap uses the whole bar's volume even for a stop crossed in its last second; Weir has no intrabar data (0014 §9).
- **Fill prices other than the open, the level or the close** (a VWAP of the bar, the order's own execution path): a fill model of its own.
- **Permanent impact,** and impact that moves other instruments' prices.
- **Reconciling real partial fills** with the model's state, and execution algorithms (0015 §10): the execution layer's job; the model gives the participation to send.
- **Order-book models** (queue position for limits, spread as a function of size): the half spread stays a constant per strategy.
- **Carrying an entry's rest** (D4) and pyramiding (0014 D4).
- **`k` per instrument or per bar** (D9), until the report shows one constant isn't enough.
