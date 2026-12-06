# Design: a portfolio broker with target weights and shared cash (0004, phase 6)

Status: **approved** (LUC-43, 5 December 2026); **phase 1 built** (the Python reference, LUC-44, §11); **phase 2 built** (the Rust engine, LUC-45, §12); **phase 4 built** (live portfolios, LUC-47, §13); **phase 3 built** (lots, minimum orders and ticks, LUC-46, §14); phase 5's case study (LUC-48) is merged (its evidence is in §11 and the [case study](../../case-studies/crypto-momentum/)). It is phase 6 of [design 0004](0004-cross-sectional.md), which left the portfolio broker to its own document (D7, §6, §7). The owner approved D1–D14 as proposed and added D15, a cash buffer.

## 1. Problem

A strategy on many instruments today is `@strategy(sleeves=n)` (0004 §10): each instrument gets a fixed sleeve of `capital / n`, traded by its own copy of the #14 broker. That can't express the most common cross-sectional strategy: **hold the top 20% by momentum in equal weights and rebalance weekly.** With 250 liquid coins and 50 held, four sleeves in five sit in cash, and an instrument that enters the top quintile can't use the money its neighbour just freed. Long/short books, equal-weight baskets and anything sized "as a fraction of the whole account" have the same problem.

[The crypto momentum study](../../case-studies/crypto-momentum/) simulates exactly this kind of portfolio in pandas (`quintile_weights` and `simulate` in `study.py`). That code is where its lookahead lives, explicitly, and nothing guarantees that a live process would trade the same way. This design moves it into the engine.

**Goal:** a portfolio broker whose input is a target weight per instrument and whose account is one shared pool of cash, so that:

- the guarantees keep holding and stay tested: **backtest == live bit for bit**, **no lookahead**, and **Rust == Python**;
- the fills follow 0014's rules (next open by default, costs, slippage, ticks from 0002);
- the per-tick path keeps 0006's no-allocation and no-panic promise (D6, §9);
- the first acceptance test reproduces the crypto study's long-only and long/short portfolios to within float noise.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | API: what does a portfolio strategy return? | **Target weights.** A new decorator, `@portfolio`, returns `Weights(w, rebalance=...)`: one `Ratio` per instrument, a signed fraction of the account's equity. Weights compose directly with `cs_*` ops: `top = where(cs_rank(mom, pct=True) > 0.8, 1.0, 0.0); w = top / cs_sum(top)`. `@strategy` with `Orders` is unchanged. | **Orders sized by a portfolio** (`Orders(entry=...)` per instrument, with a shared-cash `size=`). Orders are events (enter, exit), but a portfolio is a state (what to hold). Events can't say "rebalance back to 2%" after drift, and when the cash can't cover every entry, one needs an arbitrary rule for which orders fill first (lane order would favour instruments named "A…"). Weights say what to hold, and the broker works out the orders. |
| D2 | When does the portfolio rebalance? | **When `rebalance` is true; the default is every bar.** `rebalance` is a `Bool` series, usually from the clock (`weekday(t, "UTC") == 0`). The node rebalances at row *t* when `rebalance` is true in **any present lane** at *t* (an OR in lane order), so a cross-sectional condition like `cs_count(liquid) >= 20` works even though it is NaN outside the cross-section. Between rebalances the weights are ignored. | A schedule parameter (`every="W-MON"`): one more calendar language next to 0003's. A per-lane flag (rebalance some lanes only): the turnover and cash then depend on which lanes asked, and it is rarely what anyone means. |
| D3 | At what price? | **0014's rule: decided at the close of *t*, filled at the open of the next row** (`fills="tradingview"`, the default). Quantities are fixed at the close of *t* (D5), so the live process knows exactly what to send. **`fills="close"`**, the deliberately optimistic baseline 0014 §4 already names, fills at the same close the weights read. It is for backtests only: it warns (W0907, every time) and `live()` refuses it. The crypto study's parity test uses it. | Close fills as the default: they read the close they trade at, which no live process can do (it is W0106's lookahead). Fills at a VWAP or the next close: no data for the first, and the second wastes a day of signal for no gain in realism over the open. |
| D4 | Weights summing above 1, and leverage | **A cap, not an error and not a normalisation.** `max_gross` (default **1.0**) bounds Σ\|w\|. Above it, every weight in that rebalance is scaled by the same factor `max_gross / Σ|w|`, and the run counts it: `backtest` warns once with the first row and the count (**W0904**), `live().scaled` is the count so far, as 0002 D6 does for overflow. Σ\|w\| below 1 is never scaled up: cash is a position. Leverage is opt-in: `max_gross=2` for a 100/100 long/short book. | (a) An error: a backtest could raise, but a live update can't usefully raise mid-session, and the two must behave the same (0002 D6). (b) Always normalise to Σ\|w\| = 1: then "hold 10 coins at 5% each and keep half in cash" can't be written. |
| D5 | Shared cash and costs: how are targets turned into quantities? | **Spot accounting: cash pays for what is bought.** At the decision close the broker marks the account, `V = cash + Σ units·close` (lane order, Neumaier). It then solves for the equity left after this rebalance's costs, `V′ = V − cost(V′)`, where `cost` is 0014's `Costs` (commission, slippage, half spread) on each lane's traded notional `|w·V′ − units·close|`, by a fixed-point iteration with a specified stop rule (§5.3). Target units are `w·V′ / close`, rounded toward zero to the lot size (D8). Each fill then pays 0014's commission on its own notional. A fully invested long-only book ends with cash ≈ 0, never borrowed. Option `cost_basis="pre_trade"` reproduces the crypto study, which charges `fee·Σ|w·V − units·close|` on the pre-trade equity: the first step of the same iteration. | (a) Size from pre-trade equity and take the fees out of cash afterwards: simple, but a fully invested spot account ends every rebalance a little overdrawn, which an exchange would refuse. (b) The pre-trade rule as the default: it books a fee that isn't the fee on the fills (§7.2 measures the gap: 0.04–0.18% of final equity over 6.7 years), so per-fill commissions wouldn't add up to the account's costs. (c) An exact piecewise-linear solve: needs a sort of breakpoints per rebalance, and agrees with the iteration to an ulp. |
| D6 | Shorts and margin | **`long_only=True` by default** (a cash account: spot crypto, most retail stock accounts). Negative weights are clipped to 0 and counted (**W0905**). `long_only=False` allows shorts: a short sale adds its proceeds to cash, as the study does, and is bounded only by `max_gross`. A flat `borrow_pct` per year (default 0) accrues on short notional and on negative cash, per row, from the timestamps. If equity reaches 0 or below at any close, the account is **liquidated**: every position is closed at the next fill, and the portfolio stops trading. | Shorts allowed by default: a default that silently runs a book nobody can trade on Binance spot. Margin calls, maintenance margin and per-coin borrow availability: risk modelling, out of scope (§10). |
| D7 | Drift between rebalances | **Positions are held in units, not weights.** Between rebalances nothing trades; the weights drift with the prices, and the per-lane output `weight` (`units·close / equity`) shows the drift. A rebalance trades back to the targets, and turnover is measured against the drifted weights. | Constant weights between rebalances (rebalance every bar implicitly): it hides the turnover cost of staying at target, and it is not what a held portfolio does. |
| D8 | Fractional units, lots, minimum orders, ticks | **Fractional by default.** `lot=` (a constant, or a per-instrument `Volume` input) rounds every target position **toward zero** to a multiple of the lot, read as an exact fraction the way 0002 reads a tick (D1 there), with the same float-noise snap (0002 §4.4). Toward zero means a long buys less and sells more, so rounding never spends cash the account doesn't have. `min_notional=` skips a lane's trade when `|Δunits·price|` is below it (the lane keeps its units), except the forced closes of D9 and D6's liquidation. Ticked prices (`Price(tick=...)`) work as in the broker: fills at the open or close are on the grid, slippage is whole ticks, and money is computed with 0002 §4.4's formula. The portfolio places only market orders, so no levels need rounding. | Round to the nearest lot: it can overspend by half a lot per instrument. Lot sizes in the decorator only: one lot per portfolio fits futures, but Binance's lots differ by coin. |
| D9 | Delisting | **As with sleeves (0004 §10): a position open on an instrument's last bar is closed at that bar's close.** The same `_delist` input, derived in a backtest from the instrument's last row and set by the caller live, is the market-on-close flag of that lane. Slippage and commission apply. The proceeds stay in the shared cash until the next rebalance. A fill pending for that bar's open fills first, then closes at the close (a round trip, as in 0004). | Hold the dead position at its last close until the next rebalance and sell it there (the study's rule). It "trades" at a price from days earlier. It stays available as the parity switch (D10, §7.1), not as the default. |
| D10 | Missing prices: an instrument absent at a decision or fill row | **No trade for that lane, and it doesn't distort the others.** A lane absent at the decision close gets no target: it keeps its units, valued at its last close, and the targets of the present lanes apply to the **tradable equity** `V′ − H`, where `H` is the value held in absent lanes. So present weights summing to 1 can't overdraw the cash. A lane present at the decision but absent at the fill row has its order dropped, and the drop is counted per lane (`missed`). A present bar with a NaN open, high, low or close is absent for trading, as in #14. `absent="last_close"` (backtest only) trades an absent lane at its last close, as a forward-filled frame does; the parity test uses it. | (a) Keep the order pending until the lane's next present bar, as the per-lane broker does (0004 §10): a single-lane rebalance at an unrelated time, against an equity nobody decided on. (b) Trade at the last close by default: a stale price, and live can't do it. |
| D11 | Determinism across instruments | **One row function, `portfolio_row`, run by both schedules, with every cross-lane step specified:** sums in lane order with Neumaier compensation (as `cs_*` and `cs_account`); the cost solve's stop rule (§5.3); fills in lane order, sells before buys (§5.4); one common scale factor for a cash shortfall. A lane holding nothing is skipped in every sum, so lanes not yet listed don't change any bits (the `cs_account` argument). | Leave the order to the implementation: sums of hundreds of positions differ in the last bits between orders, and a rebalance that rounds a lot the other way changes every later bar. |
| D12 | Engine: reuse the per-lane broker? | **A new cross-lane node, `portfolio`, with per-lane state arrays and one shared cash.** It reuses the #14 kernel's pieces, factored out as functions: `fill_price` (slippage, half spread, tick overflow), `comm`, `TickScale` (money and level conversion), the NaN-bar rule and the market-on-close step. It does not reuse `Broker` itself: a broker owns its cash, and here the cash is shared. | N brokers plus a coordinator node that passes cash between them: every broker step would depend on the others' fills in the same row, which breaks the per-lane schedule's independence and makes the order of lanes leak into each fill. |
| D13 | Live | **`live(universe=...)` from 0004's phase 4 (LUC-41), with the Assembler unchanged.** Each closed cross-section is one `update`. At a rebalancing close the step returns **intents per instrument**: the signed quantity to trade at the next open, already in lots and checked against `min_notional`, plus the target weight it came from. The next step returns the **expected fills** (0014 D2's paper mirror). The portfolio's state joins 0006's snapshots (D7 there, LUC-42) as one more node kind. | Intents as target weights only, sized by the execution layer: the backtest's quantities and live's would come from two pieces of code, which is what Weir exists to prevent. |
| D14 | Validation | **The first acceptance test reproduces the crypto study's long-only and long/short portfolios**, at 0.1% per side, rebalanced at the close, to within float noise (relative 1e-10 on every equity row; observed differences should be about 1e-13), with five switches (§7.1). The same test with the defaults shows and documents the differences. | Parity with a new reference simulator written for the test: it would check the code against itself. The study's `simulate` was written before this design and is independent of it. |
| D15 | Cash buffer: what absorbs the price move between the decision close and the fill open? | **`cash_buffer=0.01` by default.** At each rebalance, after D4's cap, every weight is multiplied by `1 − cash_buffer`, so 1% of the equity stays in cash. Quantities are fixed at the close (D5) and filled at the next open (D3), so a fully invested cash account runs short whenever its buys open higher, relative to the close, than its sells: without a buffer, about half of all rebalances. The buffer absorbs a net rise of the buys up to 1% of equity, so §4.1's shortfall scaling (W0906) becomes the exception it is meant to be. `cash_buffer=0` gives a fully invested book, as the parity test needs (§7.1). The buffer applies in every mode (`fills="close"`, shorts allowed), so a rule's weights mean the same exposure everywhere. Its cost is 1% less exposure; on 24/7 markets, where the next open is the previous close, it buys little, and `cash_buffer=0` is reasonable there. Phase 1 reports how often W0906 still fires at the default on the test panels and on the crypto panel, as the evidence for keeping 1% or changing it. | (a) No buffer, with W0906 counted silently: every buy is still scaled on half the rebalances, and the warning that would point at a real problem is lost. (b) Size at the fill's open: the live process wouldn't know its quantities until the open, so the intents (D13) couldn't be sent ahead. (c) A buffer only for cash accounts: the same weights would mean different exposures in different modes. |

## 3. API sketch

```python
from weir import (portfolio, Weights, Costs, Price, Notional, Volume, Time, Ratio,
                  cs_rank, cs_sum, cs_count, isnan, lag, log, rolling_mean, where, weekday, NAN)

@portfolio(capital=100_000.0,
           costs=Costs(commission_pct=0.1),       # 0014's Costs: commission, slippage, half spread
           fills="tradingview",                    # default: decided at the close, filled at the next open
           long_only=True, max_gross=1.0,          # defaults: a cash account (D4, D6)
           cash_buffer=0.01,                       # default: 1% of equity kept in cash at each rebalance (D15)
           min_notional=10.0)                      # Binance's minimum order (D8)
def top_quintile(t: Time, open: Price, close: Price, quote_volume: Notional, lot: Volume) -> Weights:
    liquid = (rolling_mean(quote_volume, 30) > 1e6) & ~isnan(lag(close, 59))
    mom = log(lag(close, 1) / lag(close, 8))
    top = where(cs_rank(mom, pct=True, among=liquid) > 0.8, 1.0, 0.0)
    return Weights(top / cs_sum(top),              # equal weights on the top quintile
                   rebalance=weekday(t, "UTC") == 0,
                   lot=lot)                        # per-instrument lot size, an input column (D8)

res = top_quintile.backtest(panel)                 # long or wide frames, as for signals (0004 D1)
res.equity, res.cash                               # the account, per timestamp
res.weights                                        # drifted weight per (timestamp, instrument)
res.fills                                          # one row per fill: instrument, time, qty, price, cost, reason
res.turnover                                       # per rebalance: traded notional / equity
res.stats(periods=365, freq="D")

live = top_quintile.live(universe=[...])           # 0004 phase 4 (LUC-41)
step = live.update(t, {"BTCUSDT": dict(open=..., close=..., quote_volume=..., lot=1e-5), ...})
step.intents          # {instrument: Intent(qty=+0.31, weight=0.02)} to send for the next open
step.expected_fills   # what the backtest filled at this row's open
```

- **`@portfolio` is a `@signal` that returns `Weights`,** so it gets the same compile-time checks: lookahead along both axes, units (`w` must be a `Ratio`, `rebalance` a `Bool`, `lot` a `Volume`), W0107 for survivorship patterns. It must take `open` and `close` as `Price` inputs, because the fills need them. It needs no `high` or `low`: it places no stops or limits (§10).
- **`Weights` fields:** `w` (required), `rebalance=True`, `lot=0` (fractional), `delist` (normally left to the derived `_delist` input, as in 0004 §10).
- **NaN weight means 0.** A present lane with a NaN weight (outside the cross-section, for instance) is targeted flat. "Keep whatever I hold" would need rules that read their own position, which 0014 D1 leaves out.
- **Decorator parameters:** `capital`, `costs`, `fills` (`"tradingview"` or `"close"`), `long_only`, `max_gross`, `cash_buffer`, `borrow_pct`, `min_notional`, and the two parity switches `cost_basis` (`"solve"` or `"pre_trade"`) and `absent` (`"hold"` or `"last_close"`).
- **Units.** A weight is a `Ratio`. `top / cs_sum(top)` is a ratio over a ratio. A weight in another unit (a price, a notional) is W0403 with the hint to divide by the equity's unit. Equity and cash are `Notional`.

### Examples

```python
# Long/short quintiles, gross 2, net 0 (the study's theoretical factor)
@portfolio(costs=Costs(commission_pct=0.1), long_only=False, max_gross=2.0)
def long_short(t: Time, open: Price, close: Price, quote_volume: Notional) -> Weights:
    rank = cs_rank(momentum(close), pct=True, among=liquid(close, quote_volume))
    top, bottom = where(rank > 0.8, 1.0, 0.0), where(rank <= 0.2, 1.0, 0.0)
    return Weights(top / cs_sum(top) - bottom / cs_sum(bottom), rebalance=weekday(t, "UTC") == 0)

# Equal weight on every liquid instrument, every bar
w = where(liquid, 1.0, 0.0) / cs_count(where(liquid, 1.0, NAN))

# Inverse-volatility weights among the top 50
sel = cs_top(mom, 50)
iv = where(sel, 1.0 / rolling_std(log(close / lag(close, 1)), 60), 0.0)
w = iv / cs_sum(iv)
```

A division by `cs_sum(top)` when nothing is selected is 0 / 0 = NaN, which counts as 0 (below): an empty top quintile holds cash.

## 4. Semantics

One row *t* of the grid, in this order. "Present" is 0004's presence: the lane has a row at *t*. A lane is *tradable* at *t* when it is present and its open (for an open fill) or close (for a close fill) is not NaN; with ticked prices, also on the grid.

### 4.1 At the open of *t* (`fills="tradingview"`)

1. **Pending orders fill** for tradable lanes, at `open ± (slippage + half spread)` against the trader, in the order of §5.4 (sells, then buys, each in lane order). Each fill pays 0014's commission on its own notional. A lane with a pending order that isn't tradable at *t* loses the order (`missed += 1`, D10).
2. **Cash shortfall** (only possible with `fills="tradingview"`, since the quantities were fixed at the previous close and the opens moved): if the account may not borrow (a cash account: `long_only=True` and `max_gross ≤ 1`) and the cash after the sells can't pay for every buy and its costs, every buy is scaled by one factor `k = available / needed` (then rounded toward zero to its lot) and the event is counted (**W0906**). Sells are never scaled. D15's cash buffer makes this rare: it happens only when the buys' net rise from the decision close exceeds the buffer.
3. **Liquidation** (D6): if the previous close flagged it, every position is closed here instead, and the portfolio stops.

### 4.2 At the close of *t*

4. **Delisting** (D9): a tradable lane with `_delist` true and a non-zero position is closed at the close, with costs (reason `"delist"`).
5. **Mark to market:** each present lane with a non-NaN close updates its mark. `equity = cash + Σ units·mark` over lanes holding units, in lane order with Neumaier compensation. An absent lane keeps its last mark (as `cs_account` keeps its last value).
6. **Borrow** (D6): if `borrow_pct > 0`, interest on `Σ max(0, −units·mark)` plus `max(0, −cash)` accrues over the time since the previous row, and is taken from cash.
7. **Rebalance decision**, if `rebalance` is true in any present lane:
   1. Read each tradable lane's weight (NaN → 0). With `long_only`, clip negatives to 0 (W0905).
   2. If `Σ|w| > max_gross` (lane order), scale every weight by `max_gross / Σ|w|` (W0904). Then multiply every weight by `1 − cash_buffer` (D15).
   3. Hold aside the absent lanes' value `H` (D10).
   4. Solve for `V′` (§5.3) on the tradable equity `equity − H`.
   5. Target units `u*_i = w_i · V′ / close_i`, rounded toward zero to the lot. The order is `Δ_i = u*_i − units_i`, dropped if `|Δ_i · close_i| < min_notional`.
   6. With `fills="tradingview"` the orders wait for the next row's open: they are this step's **intents**. With `fills="close"` they fill now, at the close, by §4.1's rules (steps 1–2 with the close in place of the open).
8. **Bust check:** if `equity ≤ 0`, flag liquidation for the next fill.

With `fills="close"`, step 7 marks and fills at the same close, which is exactly what the crypto study's `simulate` does.

### 4.3 Outputs

Per lane: `units`, `mark`, `weight` (`units·mark / equity`, the drifted weight), `target` (the target weight after D4, D6 and D15), `order` (the pending Δ, i.e. the intent), `fill_qty`, `fill_price`, `fill_cost`, `fill_reason` (rebalance, delist, liquidation), `missed`. Account, the same in every present lane as for `cs_account`: `equity`, `cash`, `gross`, `net`, `turnover` (this rebalance's traded notional over the equity before it), `costs`, and the counters for W0904–W0906. `res.fills`, `res.turnover` and `stats()` are derived from these per-row columns in Python, as 0014 §5 does, so nothing variable-length crosses the FFI.

**Round-trip trades.** With resizing, a "trade" is ambiguous. `res.fills` is the primary record. `res.trades` lists each lane's *episodes*, from leaving flat to returning to flat, with their P&L, so `stats()` can still report a trade count and win rate.

### 4.4 Causality

The weights and the rebalance flag at *t* read only data up to *t* (the compiler's checks, as for every signal). A fill at the open of *t+1* reads that open and nothing later. The decision's quantities use the close of *t*, which the decision is made at. `fills="close"` breaks this on purpose (it reads the close it trades at), which is why it warns and live refuses it. The derived `_delist` flag reads the instrument's last row: 0004 §10 already treats it as a fill rule fed as data, not something rules can read, and so does this design.

## 5. Engine design

### 5.1 The node

- **One new op, `portfolio`, in a new module `engine/src/portfolio.rs`**, mirrored line by line from a `Portfolio` class in `engine_py.py`, which is the specification (as `Broker` is).
- **It is a cross-lane node,** scheduled like the `cs_*` nodes: in the batch schedule it runs row by row over the grid after the per-lane nodes it depends on; in the row schedule (`PanelStream`) it runs between the lane ranges, as a `cs` node does (0004 §9). Both call one function, `portfolio_row(state, lanes, inputs, presence, scratch, out)`. That one function is the argument for batch == live, as `cs_row` is for `cs_*`.
- **Args per lane:** `open`, `close`, `weight`, `rebalance`, `delist`, `lot` (an empty slot is a constant NaN, as in 0004). **Params:** `capital`, fill model, the five cost numbers of 0014, `long_only`, `max_gross`, `borrow_pct`, `min_notional`, `cost_basis`, `absent`, and the tick `p q` of 0002 (0 = untyped). **Outputs:** §4.3's columns through `slot` nodes (0014 phase 1).
- **State:** per lane `units`, `mark`, `pending`, `missed` and a has-mark flag; for the account `cash`, the previous timestamp, the stopped and liquidate flags, and the counters. Per-lane arrays grow only when a lane is added (`add_lane`, `reserve_lanes`), the exception 0006 §9 already documents for panels. The solve and the fill order use scratch arrays sized with the lanes. **Nothing allocates per row.**
- **Accounting.** Cash is notional (what is not invested), because that is what a shared cash constraint is about; the #14 broker's cash holds only realised P&L. So a one-lane portfolio with weight 1 equals the broker with `percent_of_equity(100)` only to rounding, not bit for bit. Notional is `units · price` (`(units · p) · n / q` on a tick grid, one rounding per multiplication, as in 0002 §4.4).

### 5.2 Reuse of the #14 kernel

Factored out of `Broker` into free functions (and the same in Python), with no change to the broker's bits:

| Piece | Used for |
|---|---|
| `fill_price(raw, offset)` with tick overflow | every portfolio fill, with the side's sign |
| `comm(q, px)` | each fill's commission, and the cost function in the solve |
| `TickScale::{money_move, ticks_to_price}`, the snap of `level_to_ticks` | ticked prices; lot rounding reuses the snap with the lot as the scale |
| NaN-bar rule | a bar with a NaN open or close is not tradable |
| market-on-close step | the delisting close |

The broker's position logic, brackets, limit entries, reversals and sizing modes are not used. The goldens `v8_panel_strategy*` and the #14 tests check that the refactor changes no bits.

### 5.3 The cost solve

`V′` is the equity left after this rebalance's costs, the fixed point of

```text
f(x) = T − Σ_i cost_i(w_i · x − c_i)          T = equity − H, c_i = units_i · close_i
cost_i(d) = 0 if d == 0, else comm(|d| / close_i, close_i) + |d| / close_i · (slippage + half_spread)
```

summed in lane order with Neumaier compensation over lanes whose weight or holding is non-zero. Iterate `x₀ = T`, `x_{n+1} = f(x_n)`:

- stop when `x_{n+1} == x_n` (bitwise);
- or when `x_{n+1} == x_{n−1}` (a two-cycle of adjacent floats), and take `min(x_n, x_{n+1})`, the more conservative;
- or after 32 steps, and take the minimum of the last two.

`f` is a contraction with factor `rate · Σ|w|`, at most about 0.03 for 1% costs and gross 3, so it gains about 1.5 decimal digits per step. On 2,000 random rebalances (250 lanes, costs 0.1–1%, gross 1–3, a throwaway script, not committed) it reached a fixed point in at most 11 steps, and 23 of them ended in a one-ulp two-cycle; none reached the cap. The stop rule makes the result a function of the inputs only, so both engines return the same bits. `cost_basis="pre_trade"` stops after the first step: `V′ = T − fee·Σ|w·T − c|`, the crypto study's formula.

With `V′` the fixed point, the cash after the trades is `V′ · (1 − Σw)` up to rounding, with `w` the weights after D15's buffer: `cash_buffer · V′` for a long-only book whose weights sum to 1, and zero with `cash_buffer=0`. Rounding toward zero to lots (D8) only raises it. Tests allow cash down to `−1e-12 · equity` in a no-borrow account, and check that bound.

### 5.4 Fill order

Within a row, fills run in two passes: every sell (Δ < 0 on a long, or a short sale), in lane order, then every buy, in lane order. Cash is updated once per fill, in that order. A shortfall factor (§4.1 step 2) is computed once, as `available / needed`, with `needed` summed in lane order, and applied to every buy. That order also makes a real account's sequence safe: sells free the cash the buys use.

### 5.5 IR, saving and snapshots

- **IR 9** is IR 8 plus `portfolio` (0006's rule: a new op is a new version). The refused-version golden `v9_future` becomes `v10_future`. New goldens: `v9_portfolio.panel-golden` (listings, delistings with positions open, a gap at a rebalance, a NaN open, a cash shortfall, lots and `min_notional`) and `v9_portfolio.golden` (one instrument).
- **`save()`** writes portfolio programs like any panel program; `weir-run --panel` runs them.
- **Snapshots (0006 D7, LUC-42):** the portfolio node writes its lane count, then each lane's state and the account's, as raw `f64` bits; a lane count that doesn't match the stream is `Corrupt`. Restoring adds lanes first, then loads. The layout, byte by byte, is in §12 (phase 2 as built); the Python engine writes the same bytes (LUC-60), and `tests/test_snapshots.py` checks that both engines' snapshots of random portfolios are byte-identical and that each restores the other's.
- **C ABI:** nothing new. The node's outputs are ordinary panel outputs, so `weir_panel_batch` and `weir_stream_update_panel` carry them.

## 6. Live (D13)

- **Python:** `@portfolio(...).live(universe=[...])` returns a live panel from 0004's phase 4 (LUC-41). `live.assembler(...)` closes cross-sections by 0004 D6's rule; each closed one is one `update`, and `backtest(live.log)` reproduces it bit for bit, intents included, because the intents are an output column (`order`).
- **What a step returns:** `step.intents`, one per instrument with a non-zero order at a rebalancing close: the signed quantity, already in lots and above `min_notional`, and the target weight. `step.expected_fills` at the next step: quantity, price and cost per instrument, after any shortfall scaling. Comparing them with the real fills measures slippage, as 0014 D2 intends. `step.delist_closes` lists the forced closes.
- **Delisting live** is the caller's `_delist` flag on the last bar, as in 0004 §10. `live()` refuses `fills="close"` and `absent="last_close"` with a `ValueError` naming the parameter.
- **Late ticks** (0004 D6): a late instrument is absent at *t*. If *t* is a rebalancing close, it gets no target and the rest are sized on the tradable equity (D10); if *t* is a fill row, its order is dropped and counted. Both are in the log, so the backtest of the log does the same.
- **Restarts:** a snapshot (LUC-42; from Python with LUC-60's `save_state` / `weir.load_state`) taken after any `update` restores the portfolio, pending intents included. The restored stream continues bit for bit, as 0006 §5.3 requires of every node.
- **Rust:** `PanelStream::update` runs the portfolio with no Python in the process. The intents are the `order` output column; turning them into named orders is the caller's job, as for the broker's columns (0006 §8).

## 7. Validation against the crypto study (D14)

### 7.1 The parity test

`tests/test_portfolio.py::test_reproduces_crypto_study` runs the study's own `momentum` signal and `simulate` on the synthetic panels of `tests/test_crypto_momentum.py` (listings, delistings while held, a crash, gaps), and the same portfolios as `@portfolio` strategies:

- long-only top quintile and long/short Q5−Q1 (gross 2, `long_only=False`, `max_gross=2`), plus the equal-weight universe as a bonus;
- 0.1% per side (`Costs(commission_pct=0.1)`) and no costs;
- the study's schedule: `rebalance = (weekday(t, "UTC") == 0) & (cs_count(where(liquid, 1.0, NAN)) >= 20)`. The study rebalances on every Monday after the first with 20 liquid pairs; the count never falls below 20 again on its data (the minimum was 34) or on the test panels, and the test asserts it.

The five switches that turn off the intended differences:

| Switch | Default behaviour | The study's behaviour |
|---|---|---|
| `fills="close"` | fill at the next open (D3) | fill at the decision close |
| `cost_basis="pre_trade"` | fees on the fills' notional, with the solved `V′` (D5) | fee on the turnover measured at the pre-trade equity |
| `absent="last_close"` | an absent lane doesn't trade (D10) | prices are forward-filled, so it trades at its last close |
| `_delist` column all false | close a delisting position at its last close (D9) | hold it at its last close until the next Monday, then sell it there |
| `cash_buffer=0` | keep 1% of equity in cash at each rebalance (D15) | invest the whole equity |

With all five, every equity row from the first rebalance on must agree to relative 1e-10, and every rebalance's turnover to 1e-12 absolute. The bits differ because the study sums with `np.sum` (pairwise) and `path @ units` (BLAS order) while Weir sums in lane order with compensation; the expected size is about 1e-13. Before the first rebalance the study's equity is NaN and Weir's is the capital; the test compares from the first rebalance. The study clamps a busted long/short book at 0 (`value <= 0`) where Weir liquidates; neither test panel nor the real data comes close (worst drawdown −92%), and the test asserts that equity stays positive.

On the owner's machine (the data isn't in CI), the same comparison on the real panel must reproduce every line of `results.txt` for these portfolios to its printed precision.

### 7.2 The expected differences, measured

The same test runs the defaults and reports each switch's effect alone, which also goes into the case study's README:

- **Next-open fills** change the results the most: the study's Monday-close weights then earn from Tuesday's open. For weekly crypto momentum, where the study found next-day reversal, the sign of the effect isn't obvious; that is exactly why it should be measured rather than assumed.
- **Fees on the fills' notional** instead of the pre-trade estimate: on a synthetic panel of 250 random walks with random quintiles, weekly, 6.7 years at 0.1% per side, final equity moved by +0.04% (long-only) and +0.18% (long/short), using a throwaway copy of `simulate` with the solve. That's far above float noise, so the switch is needed for parity, and small enough not to change any conclusion of the study.
- **Absent lanes held** instead of traded at a stale close: zero on the test panels' Mondays unless a gap is planted; the count of affected (rebalance, instrument) cells is reported.
- **The cash buffer:** the book holds 99% of its equity at each rebalance, so its returns scale by about 0.99, and the count of W0906 events with and without the buffer shows what it buys.
- **Delisting closes at the last close** instead of at the next Monday: the same price, so only the fee's timing moves (the cash is in the account a few days earlier, and the next rebalance's `V′` differs at second order).

## 8. Testing

- **The three guarantees, extended.** The random program generator draws random portfolios: weights from random `cs_*` expressions (including negative, NaN, above `max_gross`), random rebalance flags (constants, the clock, random Bools), every switch, costs, lots, `min_notional`, ticked and plain prices. Random OHLC panels as in 0004 §10 (listings, delistings, gaps, NaN bars, coarse prices). Then:
  - **Rust == Python**, bit for bit, every output.
  - **Batch == live:** Rust's `PanelStream` fed one cross-section at a time, with lanes added as they list, and an independent Python row schedule that creates a lane's state when it lists.
  - **Causality:** changing any value after *t* in any lane leaves every output at or before *t* unchanged, and so does adding an instrument whose rows all lie after *t*. Changing the open of *t+1* may change *t+1*'s fills and nothing at *t*.
  - **Snapshots** (with LUC-42): split at a random row, snapshot, restore, continue: bit-identical outputs and final snapshot.
- **Invariants on every run,** checked by independent code:
  - equity = cash + Σ units·mark, recomputed with Python `Fraction`s, to 1e-12 relative;
  - Σ fill costs = the account's costs; a rebalance at `fills="close"` with zero costs leaves equity unchanged;
  - `long_only` never holds negative units; a no-borrow account never has cash below `−1e-12 · equity`;
  - after a rebalance, Σ|units·close| ≤ `max_gross · V′` (plus rounding);
  - every position is a whole number of lots; every non-forced trade is at least `min_notional`;
  - no delisted lane holds a position after its last bar; an absent lane never fills.
- **The cost solve:** its result against an exact piecewise-linear solve in `Fraction`s, to one ulp; the stop rule on hand-built two-cycles; the 32-step cap reached by a planted slowly contracting case.
- **Single-lane cases:** one lane with weight 1 and `cash_buffer=0` equals the #14 broker with `percent_of_equity(100)` and the same costs, to 1e-12 (different accounting, §5.1); weight 0 never trades; a constant weight with `rebalance=False` after the first bar equals buy-and-hold.
- **Replay:** a naive matcher, written from §4 alone, takes the intents of a live run and the next rows' opens and reproduces `expected_fills` exactly.
- **The crypto study** (§7), as the acceptance test.
- **Hand cases:** a cash shortfall after an opening gap, with `cash_buffer=0` and with a gap larger than the buffer; a gap smaller than the buffer, which needs no scaling; weights summing to 1.3 (scaled, W0904); a negative weight in a long-only portfolio (W0905); a lane absent at the decision, and one absent at the fill; a delisting with an order pending for its last open; lots that round a target to zero; liquidation of a busted long/short book.
- **Planted bugs,** each caught and then reverted, in Rust behind `cfg(test)` as in 0004 §9:
  - the account summed in value order instead of lane order;
  - buys filled before sells (caught by the shortfall hand case and the cash invariant);
  - fees computed on the pre-trade equity in `"solve"` mode;
  - the solve's two-cycle resolved to the max instead of the min;
  - lots rounded to the nearest instead of toward zero (the cash invariant);
  - an absent lane traded at its stale mark in `"hold"` mode;
  - a delisting position left open;
  - the rebalance flag read from lane 0 instead of any present lane;
  - a new lane created with non-fresh state;
  - drifted weights reset to target between rebalances.

## 9. Phases

Each phase is a PR that leaves main green.

1. **Python reference** (D1–D7, D9–D11, D15): `@portfolio`, `Weights`, the `portfolio` node in `engine_py.py`, both fill models, the cost solve and `cost_basis`, `long_only` / `max_gross` / `cash_buffer` / `borrow_pct`, delisting, absent lanes, `PanelResult` for portfolios (`weights`, `fills`, `turnover`, episodes, `stats()`), W0904–W0907, the invariants, **the crypto-study parity test**, and the count of W0906 events at the default buffer (D15).
2. **Rust** (D11, D12): factor the #14 kernel's pieces out (no bit changes), `portfolio.rs` in both schedules, IR 9, goldens, `weir-run --panel`, Rust == Python and batch == live on random portfolios, the no-allocation test and the fuzz target extended, the planted bugs.
3. **Lots, minimum orders and ticks** (D8), with their hand cases and the replay matcher.
4. **Live** (D13), after LUC-41: `live(universe=...)`, intents, expected fills, the Assembler's log replay with portfolios. Snapshots of the portfolio node with LUC-42 (0006 phase 4), or in this phase if that has landed. **Built** (LUC-47, §13), before phase 3: lots and `min_notional` (LUC-46) follow it.
5. **Case study:** the crypto study's portfolios become `@portfolio` strategies; `simulate` stays in its tests as the oracle. The README gains the default-rules row (next open, fees on fills, delisting closes) next to the published ones. Re-running on real data needs the owner's machine.

## 10. Out of scope

- **Risk models and optimisers:** covariance estimates, mean-variance, risk parity solved for, sector or factor neutralisation as constraints. Weights are whatever the signal computes.
- **Borrow costs beyond a flat rate:** per-instrument or time-varying borrow, hard-to-borrow lists, locates, funding rates on perpetuals.
- **Margin mechanics:** maintenance margin, margin calls, partial liquidation. D6's liquidation at equity ≤ 0 is the only rule.
- **Stops, targets and limit orders inside a portfolio.** Market orders only; per-instrument brackets stay with `@strategy(sleeves=n)`.
- **Rebalance bands** (skip a lane when its weight is within a band of the target) and turnover limits. `min_notional` is the only threshold in v1; bands are a small later addition on the same node.
- **Weights that depend on the portfolio's own state** (hold what I have unless...), for the same reason as 0014 D1.
- **Several portfolios sharing one account,** and currency conversion between instruments quoted in different currencies.
- **Execution algorithms** (TWAP, VWAP, participation limits) and market impact beyond 0014's slippage and half spread.

## 11. Phase 1 as built

Decisions taken while implementing phase 1 (LUC-44), within D1–D7, D9–D11 and D15. The code is `python/weir/portfolio.py` (`@portfolio`, `Weights`, `PortfolioResult`) and `engine_py.Portfolio`, the kernel phase 2 will mirror in Rust; the tests are `tests/test_portfolio.py`.

- **The kernel.** `engine_py.Portfolio` holds fixed per-lane arrays (`units`, `mark`, `pending`, `pend_comm`, `missed`, and scratch for the weights, the holdings, the prices, the orders and the solve's lane list) that grow only in `add_lanes`, and the account (`cash`, the last timestamp, `stopped`, `liquidating`, the totals and counters). `row(present, open, close, weight, rebalance, delist, lot, t, out)` is §5.1's `portfolio_row`: one row over every lane, reading only present lanes' args and writing only present lanes' outputs. The batch schedule (`PyProgram._portfolio_column`) runs it row by row over the grid after the per-lane nodes; the row schedule (`PyPanelStream`) runs it between the lane ranges and adds lanes as instruments list; one instrument is a lane of one, always present (`PortfolioOne`). Every sum skips lanes holding nothing, so lanes that haven't listed change no bits.
- **The node.** `portfolio`, a multi-output node (its outputs through `slot` nodes), with 7 args per lane: `open`, `close`, `weight`, `rebalance`, `delist`, `lot` (phase 3; a constant NaN) and `t` (the borrow's clock; a constant NaN unless `borrow_pct > 0`). 13 params: `capital`, the fill model, the adverse move (`slippage + half_spread`), the commission rate, per unit and per order, `long_only`, `max_gross`, `cash_buffer`, the borrow rate per year as a fraction, `min_notional` (phase 3, always 0), `cost_basis` and `absent`. `IR.lanes` is true for a portfolio program, so even one instrument runs the panel code. No IR text is written for it yet: IR 9 is phase 2.
- **Outputs** (§4.3, with these choices). Per lane: `units`, `mark`, `weight` (drifted), `target` (after D4, D6 and D15; NaN except at a decision), `order` (the order waiting for the next open), `fill_qty` / `fill_price` / `fill_cost` / `fill_reason` (the row's rebalance or liquidation fill: at the open, or at the close with `fills="close"`), **`delist_qty` / `delist_price` / `delist_cost`** (a delisting's close, in columns of its own because a lane can fill at the open and close at the close on the same row, D9's round trip), and `missed` (cumulative). The account: `equity`, `cash`, `gross` and `net` (as notional), `turnover` (NaN except at a decision), `costs` (cumulative commissions), `borrow` (cumulative interest), `rebalanced`, the cumulative counters `scaled`, `clipped` and `shortfalls` (W0904–W0906), and `stopped`. `fill_cost` is the commission: slippage and half spread are in the fill price, as in the #14 broker, so each fill moves cash by `-(qty * price) - cost`.
- **Tradable** means present with a non-NaN open and close, for both fill models (#14's NaN-bar rule). A delisting lane is targeted flat at its last close's decision: it has just been closed, and an order would have no bar to fill on.
- **The cost function** of §5.3 takes the commission at the fill price, `close ± adv`, not at the close: `cost_i(d) = comm(q, close_i + sign(d)·adv) + q·adv` with `q = |d| / close_i`. That is what each fill pays, so with `fills="close"` the cash after a rebalance is `V′·(1 − Σw)` up to rounding even with slippage; without slippage it is §5.3's formula.
- **`cost_basis="pre_trade"`** books each fill's commission as its lane's term of the pre-trade cost, `comm(|w_i·T − c_i| / close_i, ...)`: the fee the study charges on the turnover it measures. Booking 0014's commission on the fills' notional instead would leave the equity after the rebalance second-order (about `fee² · turnover`, 1e-6) away from the study's `V′`. **Turnover** is the traded notional the costs were computed on, over the equity before the rebalance: `Σ|w_i·x − c_i| / equity`, with `x = V′` for the solve and `x = T` for the pre-trade basis, which is the study's `Σ|target − current|`.
- **Cash shortfalls** (§4.1 step 2) apply to rebalance fills in a cash account under both fill models. A shortfall smaller than `1e-12` of the buys' cost is rounding, not a shortfall. Per-order commissions don't shrink with the quantity, so the factor is `k = (cash − F) / (needed − F)`, with `F` the buys' per-order commissions (0 if the cash doesn't cover them); a pre-trade commission scales with its fill. Liquidation fills are never scaled.
- **Liquidation and bust accounts.** A liquidation closes every position at the next fill (the open, or the next close with `fills="close"`); a lane that can't trade then is retried on later rows. The portfolio never trades again. A decision is skipped when the equity, the tradable equity `T` or the solved `V′` is not positive.
- **Borrow** is charged at each close on what is held there (short notional at the marks, and negative cash), for the time since the previous row, at `borrow_pct / 100` per year of 365.25 days. It reads the portfolio's own `Time` input if it has one, else a hidden `_t` input added only when `borrow_pct > 0` (a panel's timestamps, or a frame's `DatetimeIndex`).
- **`absent="last_close"`:** a lane with a mark but no tradable bar takes part in a decision with weight 0 at its mark, and fills at its mark. Those fills move the cash and the account's costs, but have no row in the per-lane outputs (the instrument has none at that timestamp), so `res.fills` leaves them out. It is a parity switch; the invariants that replay the fills run with the default `"hold"`.
- **Engines.** As for `cs_*` ops before 0004's phase 3, `engine="auto"` runs a portfolio on the Python engine and `engine="rust"` raises a `ValueError` naming phase 2. `save()` raises W0501 and `live()` `NotImplementedError` (phase 4). `min_notional`, `Weights(lot=...)`, ticked `open` / `close` and tick-based costs are refused, naming phase 3.
- **Warnings.** W0904 (weights scaled to `max_gross`), W0905 (negative weights clipped) and W0906 (buys scaled for a shortfall) are `WeirWarning`s raised once per backtest with the first timestamp and the count of rebalances (W0904, W0905) or fills (W0906); W0907 warns at every backtest with `fills="close"`. `weir explain` knows all four.
- **`PortfolioResult`:** `bars` (every output per (timestamp, instrument) row, in the input's order), `equity` and `cash` per timestamp, `weights` (drifted, per row), `fills` (time, instrument, qty, price, cost, reason, ordered as they happened: per timestamp, at the open the order fills, sells then buys in lane order, then the delisting closes; at the close the delisting closes first), `turnover` per rebalance, `trades` (each instrument's closed *episodes* from leaving flat to returning to flat, with their P&L as cash in minus cash out; a fill that flips the side closes one and opens the next, its quantity and cost split in proportion), `open_trades`, `counts`, `res[name]` (one instrument's rows) and `stats()` (the account's equity and the episodes' P&L). A single frame is a portfolio of one instrument, named after the portfolio.

### Tests and results

- **The crypto study (§7.1).** `test_reproduces_crypto_study` runs the study's `momentum` and `simulate` on two synthetic panels (the case-study tests' `synth`, 40 coins over 600 days with planted momentum and delistings while held, plus late listings, missing days including Mondays, and a coin that loses 95% in a day and delists), and the long-only top quintile (L = 7 and 28), the long/short Q5−Q1 (L = 14 and 28) and the equal-weight universe as `@portfolio`s, at 0.1% per side and with no costs, with the five switches. Every equity row from the first rebalance agrees to relative 1e-10 (observed: at most 9e-15) and every turnover to 1e-12 absolute (observed: at most 3e-15). The schedule's liquid count never falls below 20 after the first rebalance, and the study's equity stays positive.
- **The defaults (§7.2)**, each switch alone on final equity, are printed by `test_defaults_and_cash_buffer_evidence` (`pytest -s`). With opens at the previous close (a 24/7 market), filling at the next open changes nothing; with opens moved by N(0, 1%) from the previous close it moves final equity by −2.9% to +8.7%. Fees on the fills instead of the pre-trade estimate: +0.007% (long-only) and +0.02% (long/short). The cash buffer: −0.06% to −0.97%. Closing a delisting at its last close: below 0.001% (the same price; only the fee's timing moves). Holding absent coins instead of trading them at their stale close moves results by up to 29%, but alone it means never selling a delisted coin (the delisting switch is still off), so it measures the two switches together.
- **D15's evidence: W0906 events** (rebalances whose buys were scaled), with the defaults otherwise, out of 77 rebalances per panel. The long/short book is not a cash account and never scales.

  | Opens | Panel | Long-only top quintile, buffer 1% / 0 | Equal weight, buffer 1% / 0 |
  |---|---|---|---|
  | previous close (24/7) | seed 4 | 3 / 5 | 0 / 6 |
  | previous close (24/7) | seed 9 | 3 / 3 | 0 / 7 |
  | previous close · N(0, 1%) | seed 4 | 5 / 35 | 0 / 41 |
  | previous close · N(0, 1%) | seed 9 | 5 / 45 | 0 / 40 |

  Without a buffer about half the rebalances scale their buys when the opens move (D15's estimate); with 1% almost none do. Every event left at 1% on these panels follows a sale that missed its fill because the coin had no bar at the next open (the planted gaps). The evidence supports keeping 1%. On the crypto panel itself (phase 5, LUC-48: the study's long-only top quintile at 7, 14 and 28 days and the equal-weight universe, Weir's defaults otherwise, 348 weekly rebalances, Binance's 00:00 UTC opens), the counts are 0 at 1% against 155–165 with no buffer, which supports it too.
- **Invariants** (§8) on 40 random portfolios (weights from `cs_top`, `cs_zscore`, `cs_rank`, constants and `1 / cs_count`, with NaNs, negatives and sums above the cap; rebalance flags that are constants, the clock, a random input and a per-lane condition; every switch, costs, borrow) on random OHLC panels with listings, delistings, gaps and NaN bars: the cash and each lane's units replayed from `res.fills`, the equity against `cash + Σ units·mark` in `Fraction`s (1e-12) and bit for bit against a lane-order Neumaier sum written again in the test, Σ fill costs = the account's costs, long-only holds no negative units, a cash account's cash stays above `−1e-12 · equity`, targets within `max_gross · (1 − cash_buffer)`, and no delisted instrument holds a position after its last bar.
- **Schedules and causality:** the batch schedule equals an independent row schedule (`PyPanelStream`, one cross-section per update, lanes created as instruments list) bit for bit on every output; cutting the panel after a random timestamp, or adding an instrument whose rows all lie after it, leaves every output at or before it unchanged (with the full panel's delisting flags, a fill rule fed as data). Long and wide frames agree.
- **The cost solve:** 60 random rebalances over 250 lanes (costs 0.1–1%, gross 1–3, slippage, per-unit commissions) against an exact piecewise-linear solve in `Fraction`s: within one ulp. A hand-built two-cycle of adjacent floats resolves to the smaller; a slowly contracting case (a 90% commission) stops at the 32-step cap with the minimum of the last two. At `fills="close"`, every rebalance of a backtest ends at the exact fixed point of its costs (1e-12).
- **Single lane:** weight 1 with no buffer, entered once, equals the #14 broker with `percent_of_equity(100)` to 1e-12, with slippage and half spread. Commission is left out of that comparison on purpose: the broker sizes from its cash before the commission and goes a commission overdrawn, which is exactly what D5's solve avoids, so the two hold different quantities. Weight 0 never trades; a constant weight rebalanced only on the first bar is buy-and-hold; a one-instrument panel equals the plain frame bit for bit.
- **Hand cases:** a cash shortfall after an opening gap with no buffer (the exact factor), a gap larger than the buffer, one smaller (no scaling), sells funding buys, weights summing to 1.3 (W0904), a negative weight long-only (W0905), a lane absent at the decision (held aside, the others sized on the tradable equity) and at the fill (`missed`), a delisting with an order pending for its last open (the round trip), the liquidation of a busted long/short book, the rebalance flag in a lane other than lane 0, and borrow interest.
- **Planted bugs,** each caught and then reverted (`PlantedBugs`): the account summed in value order (an order-sensitive cross-section against a lane-order oracle); buys filled before sells (the sells-fund-buys hand case reports a shortfall); fees on the pre-trade equity in `"solve"` mode (the fixed-point check); the two-cycle resolved to the max; an absent lane traded at its stale mark in `"hold"` mode (the absent-at-fill case and the replayed units); a delisting position left open (the invariants on random panels); the rebalance flag read from lane 0; a new lane created with lane 0's holdings (batch == row schedule on panels with listings); and drifted weights reset to target, planted as a rebalance on every bar (the buy-and-hold case). Lots rounded to the nearest waits for phase 3's lots.

## 12. Phase 2 as built

Decisions taken while implementing phase 2 (LUC-45), within D11, D12 and §5. The code is `engine/src/portfolio.rs` (the node and `portfolio_row`), its schedules in `panel.rs`, `batch.rs` and `stream.rs`, and the tests in `engine/src/portfolio_tests.rs`, `engine/tests/` and `tests/test_portfolio.py`.

- **The kernel** mirrors `engine_py.Portfolio` method for method (`account`, `fill`, `fill_orders` / `fill_sells` / `fill_buys`, `price`, `liquidate`, `rebalancing`, `decide`, `solve_equity`, `two_cycle`), with the same order of operations and every sum in lane order with Neumaier compensation. The first run of the Rust engine on phase 1's 40 random portfolios matched the Python engine bit for bit on every output; nothing in the Python reference changed.
- **Reuse of the #14 kernel (§5.2).** `fill_price`, the commission (`Commission::on`, 0014's three rates) and the NaN-bar rule (`any_nan`) are free functions in `broker.rs`, used by `Broker` and the portfolio; the goldens `v7_strategy` and `v8_panel_strategy*` show that no bit changed. `TickScale` and the market-on-close step are not used yet: there are no ticks before phase 3, and the delisting close is the portfolio's own `fill` at the close.
- **One row function, three callers.** `portfolio_row(state, present, args, out, ...)` takes the args arg-major (`args[a * n + j]`) and writes the outputs lane-major (`out[j * 25 + m]`). The batch schedule (`panel::run`) runs it row by row over the grid after the per-lane nodes, transposing args and outputs a block of 16 rows at a time, as `CsBlock` does for `cs_*` nodes, so the gather and scatter read and write each lane's slice in order. The row schedule (`panel::Rows`) runs it between the lane ranges; its state is the panel's (`Rows` holds it next to the `cs` nodes), not a lane's, and grows in `add_lane`. On one instrument (`Program::backtest`, `Stream`), the node is a portfolio of one lane, always present, given its lane when the stream or backtest starts, so the tick path doesn't allocate.
- **A row no lane is present at still runs,** in both schedules and in the Python engine: a pending order misses its fill there (`missed`). The grid of a backtest never has such a row; a live caller can send one.
- **IR 9** is IR 8 plus `portfolio`, with 7 args and 13 params (§11's list) and 24 slots. A portfolio needs IR 9 and the `lanes 1` line, and can't be inside a scan body. The engine checks the params when it loads: every one finite; the fill model, long-only flag, cost basis and absent rule 0 or 1; capital and `max_gross` positive; `0 <= cash_buffer < 1`; borrow at least 0. Phase 3's features are refused at load with a message naming phase 3: a non-zero minimum notional, and a `lot` slot (arg 5) that isn't a constant NaN. So phase 3 can add lots to IR 9 without a new version: an engine older than phase 3 refuses such a file with that message rather than running it wrongly. (By 0006's rule a new *op* is a new version; lots and `min_notional` are values of the op phase 2 already reads.)
- **Python.** `save()` and `ir.to_text()` write a portfolio program as IR 9 with declaration lines (the ctypes binding sends the same text); every other program keeps its version. `engine="auto"` runs portfolios on the Rust engine and `engine="rust"` is allowed. Calendar fields still can't be saved (W0501), so a portfolio rebalancing on `weekday(t)` runs in Rust from Python but not from a saved file; pass the flag as an input to save it. Phase 1's planted bugs patch the Python engine, so their checks now ask for `engine="python"` explicitly.
- **Snapshots** (LUC-42 merged during this phase). A `Stream` writes the one-lane portfolio as its node's state (tag 43): the lane count, each lane's `units`, `mark`, `pending`, `pend_comm` and `missed`, then the account (`cash`, the last timestamp, `costs`, `borrow`, `stopped`, `liquidating` and the three counters). A `PanelStream` writes each lane's copy of the node as an empty state (0 lanes; it is never stepped), and after every lane, each portfolio node's state across the lanes; restoring adds the lanes first, then loads it, and a lane count that differs is `Corrupt`. The scratch arrays are not state: a row writes them before reading them. No other program's snapshot changes, so the format stays at version 1.
- **Snapshot layout, byte by byte** (snapshot format version 1, 0006 §10; every number little-endian, `f64` as its raw IEEE bits, so NaN payloads and `-0.0` survive). The portfolio's state, as `Portfolio::save` writes it:

  ```text
  lanes        u64        n, the portfolio's lane count
  per lane j = 0..n, in lane order, five f64:
               units[j]   held units (signed)
               mark[j]    the last non-NaN close; NaN before the first
               pending[j] the order waiting for the next open (signed units; 0 if none)
               pend_comm[j]  its commission with cost_basis="pre_trade", else 0
               missed[j]  orders dropped so far (a count, held as f64)
  account, four f64:
               cash, last_t (the borrow clock's last timestamp; NaN before the first), costs, borrow
  two u8 flags (0 or 1; any other value is Corrupt):
               stopped, liquidating
  three u64 counters:
               scaled (W0904), clipped (W0905), shortfalls (W0906)
  ```

  That is `8 + 40·n + 32 + 2 + 24` bytes. Where it goes: in a `Stream` (one instrument), as the payload of the portfolio node's entry, tag `43`, with `n = 1`. In a `PanelStream`, each lane's node list has the portfolio node with tag `43` and an empty state (`n = 0`, then a fresh account: the capital as `cash`, NaN `last_t`, zeros and false flags), because a lane's copy of the node is never stepped; after the last lane, each portfolio node's state across the lanes follows, in node order, with `n` equal to the panel's lane count, before the checksum. Restoring adds the lanes first, then loads it; an `n` that differs from the lanes is `Corrupt` ("a portfolio's lane count differs from the stream's"). The scratch arrays (`w`, `c`, `px`, `q`, `q_comm`, `idx`) are not written: a row writes them before reading them.
- **Zero and negative prices.** The Python engine raises `ZeroDivisionError` where the Rust engine follows IEEE (a close of 0 at a decision, or an equity of exactly 0 with units held); Rust never panics on any input, which the robustness, fuzz and no-allocation tests drive with any bits. Rust == Python is checked where Python runs.
- **Goldens.** `v9_portfolio.panel-golden` has six instruments: listings, two delistings with positions open (one with an order filled at its last open, a round trip), a gap at a rebalance and one at the fill (a missed order), a NaN open, five cash shortfalls after opening gaps (`cash_buffer=0`), weights scaled to `max_gross` and clipped, borrow on negative cash, and the rebalance flag in lanes other than lane 0. `v9_portfolio.golden` is the same program on one instrument, delisting on its last bar. Lots and `min_notional` (§5.5) wait for phase 3, which needs a golden of its own (goldens are never regenerated).

### Tests and results

- **Rust == Python**, every output bit for bit: phase 1's 40 random portfolios and panels, single frames (one lane), the crypto study's long-only and long/short portfolios with and without the parity switches, and saved portfolios run by `weir-run --panel` in both schedules against both engines. The goldens pin the Python engine's bits for both Rust schedules.
- **Batch == live:** in Python, Rust's `PanelStream` fed one cross-section at a time (lanes added as they list) equals the batch schedule on the 40 random cases; in Rust, 120 random portfolio programs (five weight rules, three rebalance rules, every switch) on random OHLC panels (listings, delistings, gaps, NaN opens and closes); one lane always present equals `Program::backtest` and `Stream`; the account equals cash plus the holdings recomputed in lane order, and long-only portfolios hold no negative units.
- **Snapshots:** split points on those 120 trading portfolios (a quarter of the splits cut through a pending order, most through open positions, many before later listings) and on single instruments continue bit for bit, with the same final snapshot; the random-program generators of the no-allocation, robustness and snapshot tests draw portfolios too (and the fuzz targets run `v9_portfolio`); a wrong lane count is refused.
- **Planted bugs** (§8), behind `cfg(test)`, each caught and then reverted: the account summed in value order (an order-sensitive hand case), buys before sells (the sells-fund-buys hand case, and the golden), fees on the pre-trade equity in `"solve"` mode, an absent lane traded at its stale mark, a delisting left open (the golden and random panels), the rebalance flag read from lane 0 and drifted weights reset to target (the golden), the two-cycle resolved to the max (a hand-built two-cycle), and a new lane created with lane 0's state (batch == live). Lots rounded to the nearest waits for phase 3.
- **Timings** (`bench`-style, one machine, best of three, the whole `backtest` call: §3's top-quintile portfolio with a 30-day liquidity filter, weekly, on synthetic daily panels with listings and delistings):

  | Panel | Rust | Python | |
  |---|---|---|---|
  | 50 instruments × 500 days (23k rows) | 0.023 s | 0.23 s | 10× |
  | 250 instruments × 2,400 days (550k rows) | 0.56 s | 6.6 s | 12× |
  | 1,000 instruments × 2,400 days (2.2M rows) | 3.0–3.7 s | | |

  Both engines give the same bits on these panels. Of Rust's 0.56 s, the engine call is about 0.35 s (the weights alone, as a signal, take 0.11 s; most of the rest is writing 25 outputs for every cell); the remainder is the panel's layout and `PortfolioResult` (fills and episodes) in Python, which both engines share, so the Python engine spends about 6.2 s in the engine itself, some 18 times Rust's.

## 13. Phase 4 as built

Decisions taken while implementing phase 4 (LUC-47), within D13 and §6, including every choice they left open. The code is `LivePortfolio`, `PortfolioStep`, `Intent` and `Fill` in `python/weir/live.py`, `Portfolio.live` and `snapshot_state` in `python/weir/portfolio.py`; the tests are `tests/test_portfolio_live.py`, a no-allocation test in `engine/tests/no_alloc.rs` and a planted bug in `engine/src/portfolio_tests.rs`. Phase 3 (lots, `min_notional`, ticks; LUC-46) comes after this phase, so "already in lots and above `min_notional`" holds trivially: units are fractional and `min_notional` is 0.

- **Nothing new in either engine.** The live path is phase 2's: `PanelStream` in Rust and `PyPanelStream` in Python, through the live panel of 0004's phase 4 (LUC-41), with the Assembler unchanged. Every step's numbers are output columns of the portfolio node, so `backtest(live.log)` reproduces them by construction; the Python layer reads them, and derives only the liquidation intents and `missed` (below) from them. The C ABI doesn't grow. The Rust API grows by one method, `PanelStream::portfolio_orders(&mut [f64]) -> Result<bool, TickError>`, which writes every order to send for the next open per lane, read from the portfolio's state: each lane's pending order (its `order` output), or, while a bust account liquidates, `-units` for every lane still holding units. Without it a Rust caller following §6 ("the intents are the `order` output column") would never send a liquidation, which isn't in `order` (below). It doesn't allocate, and the `target` output still gives the weight.
- **`live()` needs `universe=`.** A portfolio is a panel program (`IR.lanes`), so `live()` without a universe raises a `ValueError` that suggests `universe=["name"]` for one instrument. (Rust's single `Stream` of a portfolio program, phase 2's lane of one, stays available from Rust.) `fills="close"` and `absent="last_close"` raise a `ValueError` naming the parameter, checked before any engine is built; `weir.load_state` without `universe=` goes through `live()` and is refused the same way.
- **`PortfolioStep`.** `update(t, {instrument: bar})` returns `t`; `values`, every per-lane output (§11's list) per instrument present, in lane order (`step[inst]`); `account`, the account outputs (NaN when no instrument is present, since the engine writes outputs to present lanes only), with `equity`, `cash`, `rebalanced` and `stopped` as properties; and the four lists below.
- **`intents`:** `{instrument: Intent(qty, weight, reason)}` in lane order, one per present instrument whose `order` output is non-zero, with `weight` its `target` output (after D4, D6 and D15) and `reason="rebalance"`. An order of exactly 0 is no intent. Between rebalances `order` is 0 everywhere (pending orders are consumed at the open), so `intents` is empty.
- **Liquidation intents** (a choice D13 left open). After the bust check stops the account (D6), the next open closes every position, absent lanes' included, and a lane that can't trade is retried. That isn't in `order` (phase 2's goldens pin its bits, and `pending` is cleared at the bust), so the Python layer derives it: while `stopped` is 1, every instrument still holding units, in lane order, is an `Intent(-units, 0.0, "liquidation")`. It tracks each instrument's units from the `units` output; an absent lane's units can't change (it can't fill), so this is exact. The tests read the same intents independently from the backtest's bars. A Rust caller reads the same quantities from `PanelStream::portfolio_orders` (tested against `order` on 120 random panels until a bust, and on the bust case), or derives them, on a single `Stream`, from `stopped` and `units`.
- **`expected_fills`:** `{instrument: Fill(qty, price, cost, reason)}`, the `fill_*` outputs of this row: the previous step's intents as the backtest filled them at this open, after any shortfall scaling (W0906), `price` including slippage and half spread and `cost` the commission, as in `res.fills`. `reason` is `"rebalance"` or `"liquidation"`.
- **`delist_closes`:** the `delist_*` outputs, `Fill(..., reason="delist")`, kept apart from `expected_fills` because a lane can fill at the open and close at the close on the same row (D9's round trip). The caller sends `_delist=True` on an instrument's last bar (default False; the backtest of the log reads the logged column instead of deriving it), and the instrument leaves the universe after that update, as with sleeves.
- **`missed`** (new): the instruments whose previous-step intents got no fill at this step, in the order they were sent: no bar at the open (absent, late, or a NaN open or close; D10's `missed` counter), or a buy a cash shortfall scaled to nothing. It is computed from the previous step's intents and this step's fills, so it needs no engine output; a lane absent at the fill has no outputs at that step, which is why the counter alone can't say it.
- **Late ticks** are 0004 D6's: a late instrument is absent. At a rebalancing close it gets no target and the others are sized on the tradable equity; at a fill its order is dropped and it is in `missed`. A hidden `_t` input (borrow on a portfolio without a `Time` input) takes `t`, as every left-out `Time` input does.
- **`warmup(frame)`** feeds a long frame through `update` and returns the `PortfolioResult` a backtest of it gives (a restart by replay, as for strategies).
- **Snapshots: no format change.** Phase 2 already wrote the portfolio node into both engines' panel snapshots (§12's layout, the same bytes from Rust and Python, and LUC-60's `save_state` / `weir.load_state` reach it from Python), so phase 4 adds nothing to the format: it stays version 1, snapshots of every other program are unchanged and still restore (the golden snapshot `tests/golden/snapshots/golden_state.*` and its tests are untouched), and a snapshot of another program, including the same portfolio with another parameter, is refused by its fingerprint (`WrongProgramError`, tested). The Python layer's own state (units per instrument, the intents just sent, `stopped`) is not written either: `load_state` rebuilds it from the portfolio's state at the end of the snapshot (`snapshot_state`, which reads §12's layout: the last `8 + 40·n + 58` bytes before the checksum; it checks the lane count and the two flags, and a test ties it to `Portfolio.save`: the bytes there are exactly the kernel's `save`, Rust's are the same, and the values read are the kernel's state), so the first step after a restart reports the fills and `missed` of the intents sent before it. A restored pending order's target weight isn't state; it is never reported again, so nothing is lost. The log, as for every live panel, isn't in the snapshot.
- **No allocation.** Rust's live portfolio allocates only when an instrument lists (that lane's kernel state, and the portfolio's per-lane arrays unless `reserve_lanes` reserved them), the exception the README already states for a live panel adding a lane; steady cross-sections, `snapshot_into` and a restored stream with its lanes reserved allocate nothing. The Python layer allocates per step (dicts of intents and fills), as the rest of the Python live API does; the guarantee is the Rust engine's.
- **The replay matcher** (§8, listed under phase 3) is built here for the fills, without lots: written from §4.1 alone, it takes each step's intents, the account's cash and the next cross-section's opens and reproduces `expected_fills` bit for bit (sells then buys, each in lane order, one shortfall factor with the per-order commissions left whole). It runs on the sizing basis `"solve"`; with `"pre_trade"` each order carries the commission its decision estimated (`pend_comm`), which an intent doesn't. Phase 3 extends it to lots and `min_notional`.

### Tests and results

All on both engines, on 24 random live-eligible portfolios (phase 1's generator with `fills="tradingview"` and `absent="hold"`: five weight rules, four rebalance rules, both cost bases, shorts, borrow, buffers, costs) and random OHLC panels with listings, delistings (sent as `_delist` on the last bar) and gaps.

- **backtest(live.log) == live**, through the Assembler on a fake clock: on time, and with random arrival jitter and late ticks (471 late ticks over 2,278 steps; 3,075 intents, 2,525 expected fills, 528 missed intents, 47 delisting closes). Every output, intent, expected fill, delisting close and missed intent is checked bit for bit against values read independently from the backtest's bars (including the liquidation rule above). Without late ticks, live also equals the backtest of the original panel, whose delisting flags are derived rather than sent.
- **Rust == Python:** both engines' live portfolios, fed the same cross-sections, give the same steps and the same snapshot bytes after every step.
- **Snapshots:** three random split points per case, saved and restored on the same engine, Python to Rust and Rust to Python, continue bit for bit (the steps against the backtest of the uninterrupted log) and end in the same state; at a split right after a rebalancing close, the restored portfolio's first step reports the fills or misses of every intent sent before the restart. A snapshot of the same portfolio with another `cash_buffer` is refused (`WrongProgramError`).
- **Replay:** the matcher reproduces every expected fill of the 11 `"solve"` cases (436 steps with intents, 14 with a cash shortfall).
- **Hand cases:** a long/short book that busts, whose liquidation intents include an instrument absent at the next open (missed, sent again, filled a row later); a delisting close after a fill at the same bar's open; a tick late at a rebalancing close (no intent) and one late at a fill (missed).
- **No allocation (Rust):** the golden `v9_portfolio` panel through `PanelStream` with its lanes reserved: no allocation on any cross-section where no instrument lists, snapshots included, and none on a stream restored mid-panel; it ends in the uninterrupted stream's state. A long/short book that busts (`tests/fixtures/portfolio_long_short.weir-ir`) liquidates, one instrument a row late, without allocating, `portfolio_orders` and snapshots included.
- **Planted bugs,** each caught and then reverted: intents computed from post-fill positions, in the Python live layer (the order taken against the units after this row's fills, applied again: the intents differ from the bars' `order`) and in the engine's sizing (`Bug::OrdersFromPostFillPositions`: `decide` counts the row's open fill again on top of the units; the goldens catch it); the portfolio node missing from the snapshot, in Python (a live restart refuses the snapshot, and the bare panel stream restored from it diverges) and in Rust (`Bug::PortfolioNotSaved`, caught by phase 2's split test).

## 14. Phase 3 as built

Decisions taken while implementing phase 3 (LUC-46), within D8, §4.2 step 7.5 and §8, including every choice they left open. The code is `lot_scale`, `lot_units` and the `Portfolio` kernel in `python/weir/engine_py.py`, mirrored in `engine/src/portfolio.rs`, and `Weights(lot=...)`, `min_notional=` and ticked prices in `python/weir/portfolio.py`; the tests are `tests/test_portfolio_lots.py`, `engine/src/portfolio_tests.rs`, the goldens `v9_portfolio_lots` and `v11_portfolio_ticks`, and the shared Rust generators.

- **Reading a lot** (D8: "an exact fraction the way 0002 reads a tick"). 0002 reads a tick through its shortest spelling, which needs a decimal printer neither engine has on the tick path. So a lot `L` is read as the decimal with the fewest places `k <= 15` such that the nearest integer `n <= 2^53` to `L · 10^k` gives `n / 10^k == L` (one correctly rounded division), in lowest terms: `0.001` is 1/1000, `0.25` is 1/4. That is the shortest spelling for every lot with at most 15 decimal places (tested against `Fraction(repr(lot))` on 215 lots); `1/3`, `0.1 + 0.2` or `2^60` aren't readable. Only `+ - * /`, `floor` and comparisons, so both engines read the same fraction.
- **Rounding** (D8). The target `w · V′ / close` goes through 0002 §4.4's snap with the lot as the tick (`level_to_ticks`, in both engines), rounding up for a negative target and down for a positive one, i.e. toward zero, then back to units as `(n · p) / q`, rounded once. The order is that rounded target minus the units held. So a position is a whole number of lots up to the float noise of `units + order` (within the snap's window, which the next rebalance absorbs), and exiting to flat is exact. A NaN or zero lot is fractional: the empty slot is a constant NaN (phase 2's IR), and a NaN in a lot series reads the same, on that row. A lot that isn't readable (negative, infinite, too many places) or a target of more than 2^53 lots gives that lane no order at that decision: it keeps its units, as D10's absent lane does. The front end refuses an unreadable constant lot (W0405) and a lot series that isn't `Volume` (W0403); `lot=0` or `None` writes the constant NaN, so every existing program keeps its IR and its fingerprint.
- **Which lot.** Each row reads a present lane's `lot` arg; an absent lane's is not read (NaN). The decision uses the decision row's lot, a scaled buy the fill row's: for a constant lot, or one that doesn't change between a close and the next open, they are the same. The one consequence: with `absent="last_close"` (a backtest-only parity switch), a lane with no bar at a fill trades at its mark and its scaled buy isn't rounded to lots, because the lot of a row it doesn't have isn't read. Keeping each lane's last lot would add state to the snapshot, so this is documented instead, and the whole-lot invariant is checked with `absent="hold"`.
- **The minimum notional** (§4.2 step 7.5): an order is dropped when `|Δ · close|` is below it, the notional computed as every other (on a tick grid, 0002 §4.4's formula). A dropped order leaves `order` at 0 and the lane keeps its units. The forced closes (a delisting, D9; a liquidation, D6) never go through lots or the minimum.
- **Cash shortfalls** (§4.1 step 2, "then rounded toward zero to its lot"). After the common factor `k`, each scaled buy is rounded toward zero to its lot, and dropped when its notional at the close it was sized at (the lane's mark, which the row hasn't updated yet at its open) is below the minimum, so that every non-forced fill is at least `min_notional` (§8's invariant) at one price per order. Real exchanges check the notional at the execution price; the decision's close is what both the intent and the invariant can know. A `"pre_trade"` commission is scaled by `k`, as in phase 1, not by the rounded ratio. Unscaled orders are not checked again at the fill.
- **The cost solve and turnover** are unchanged: `V′` is solved on the unrounded targets, and `turnover` is the traded notional the costs were computed on. Rounding toward zero only lowers what a long-only book spends; the cash floor holds without a second solve.
- **Ticks** (D8). A portfolio whose `open` and `close` are `Price(tick=p/q)` (both the same, else W0405) has two more params, `p` and `q`, written as integers (IR 11, below). Open and close arrive as tick counts; slippage and half spread must be whole ticks (`Costs(slippage_ticks=, half_spread_ticks=)`, or on-grid price amounts, as for the broker, W0405; the engine refuses a fractional adverse move); a fill is `open ± adv` in ticks, checked against ±2^53 ticks (`fill_price`, shared with the broker). Every notional, `units · price`, is 0002 §4.4's `(u · (n · p)) / q`, the integer product rounded once (`TickScale::money_move`, the broker's formula, which §5.2 names; §5.1's "(units · p) · n / q" is read as that formula, since it says "as in 0002 §4.4"); a commission takes the price `(n · p) / q`, and so does the solve's `|d| / close`. `mark`, `fill_price` and `delist_price` are tick counts inside the node and leave through the program's `t2p` outputs as prices, as the broker's do.
- **IR 11** is IR 10 plus a `portfolio` line with 15 params (the tick's numerator and denominator last); an older file with one is refused (`Parse`), and `v11_future` became `v12_future`. Lots and `min_notional` are values IR 9 already carries, as §12 planned: an engine from phase 2 refuses them with a message naming phase 3. Only ticked portfolios get the new version, so every other program's text and fingerprint is unchanged.
- **Snapshots:** no change. A lot is an input, not state; the portfolio's bytes are §12's.
- **Planted bug** "lots rounded to the nearest": `Bug::LotsNearest` in Rust (behind `cfg(test)`), and `engine_py.lot_units` patched in Python.
- **Found, not changed** (phase 1's rule): in a cash account with no buffer, a sell whose proceeds are below its per-order commission takes the cash slightly below zero (about 2e-7 of equity on one random case). A minimum notional above the per-order commission keeps such sells out; the random cash accounts below are run without a per-order commission.

### Tests and results

- **Lot arithmetic:** `lot_scale` against `Fraction(repr(lot))` on 215 lots, and the unreadable ones; `lot_units` against an exact rewrite of the snap and the floor on 4,000 random targets (a third of them whole numbers of lots with float noise), toward zero for longs and shorts, NaN and 0 fractional. Rust has the same hand values.
- **Invariants** on 40 random portfolios (five weight rules, three rebalance rules, both fill models, both cost bases, both absent rules, shorts, buffers, costs; lots per instrument from an input column, a constant, or none; `min_notional` from 0 to 500 per 1,000 of capital; every other case on a 0.01 tick grid with 0 to 3 ticks of slippage) and the same 40 as cash accounts with no buffer: every position and every rebalance fill a whole number of lots; every non-forced fill at least `min_notional` at the close its order was sized at; ticked fills and marks on the grid; and phase 1's invariants (cash and units replayed from the fills, the account in `Fraction`s and bit for bit against a lane-order sum, with 0002 §4.4's money on a tick grid; the cash floor of a cash account).
- **Hand cases:** a target rounded to zero; toward zero for a long (buys less, sells more) and a short; an order below the minimum kept back while a delisting close below it trades; a shortfall after an opening gap whose scaled buy is rounded to its lot (90 · 1000/1100 = 81.8 → 81) while another, below the minimum after scaling, is dropped; ticked money to the cent with one tick of slippage.
- **The planted bug** "lots rounded to the nearest" is caught by the cash invariant: in the hand case (1,000 of cash, a price of 400, lots of 1: 2.5 lots round to 3, the shortfall's 2.5 to 3 again, cash −200) and on 14 of the 40 random cash accounts in Python; by the same hand case and the goldens in Rust.
- **Rust == Python**, every output bit for bit: the 40 random portfolios, one instrument, and the goldens `v9_portfolio_lots` (IR 9: a long/short book, lots from 0.01 to 5 with NaN and zero lots on some rows, a minimum of 250, scaling, borrow) and `v11_portfolio_ticks` (IR 11: a no-buffer cash account on a 0.01 grid, a minimum of 300, five cash shortfalls with scaled buys rounded and dropped, lots that round targets to zero), each a panel of six instruments with listings, delistings with positions open, gaps and a NaN open, and the same program on one instrument. Saved portfolios are IR 9, or IR 11 on a grid.
- **Batch == live:** in Python, an independent row schedule equals the batch schedule on the random cases; Rust's `PanelStream` equals it too. The Rust generators shared by the no-allocation, robustness, snapshot and fuzz tests draw lots (none, a constant, any node), a minimum notional and a tick grid a quarter of the time; the portfolio tests' random programs draw lots and minimums; the no-allocation test runs both new goldens through `PanelStream` with snapshots and a restore mid-stream: no allocation on any cross-section where no instrument lists.
- **Live == backtest** for portfolios with lots: 16 live-eligible random portfolios (two thirds of them no-buffer cash accounts) through the Assembler with and without late ticks, on both engines: every output, intent, expected fill, delisting close and missed intent of `backtest(live.log)`, read from the bars, bit for bit. Every rebalance intent is a whole number of lots and at least the minimum at its close.
- **Replay:** §8's naive matcher, written again from §4 with D8 (the scaled buys rounded with the lot read from its shortest decimal and the snap written from 0002 §4.4, then the minimum at the previous step's mark), reproduces every expected fill bit for bit: 191 steps with intents, 68 with a cash shortfall. Without lots or a minimum it agrees with phase 4's matcher. It runs on plain prices and the `"solve"` basis, as phase 4's.
