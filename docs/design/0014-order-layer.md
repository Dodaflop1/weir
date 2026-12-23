# Design: order and position layer (#14)

Status: **implemented**. Phases 1 (multi-output nodes and signals), 2 (Python reference broker, `@strategy`, `stats()`) 3 (Rust broker, replay and property tests), 4 (ATR Trend port, `random_entry_control`, case study switched) and 5 (resting limit entries, market-on-close, TASC port) are on `main`.

Implementation notes from phase 2:
- The broker node has 12 outputs: `position`, `avg_price`, `cash`, `equity`, `entry_price`, `exit_price`, `exit_reason`, `trade_pnl`, `next_entry`, `next_exit`, `stop`, `target`. The trade list, live intents and expected fills are derived from them in Python.
- A bar with a NaN open, high, low or close is skipped: no fills, no decisions, NaN equity.
- Non-frozen levels are replaced together, and only when all configured levels are non-NaN (ATR Trend's rule). A NaN level keeps the old ones.
- Phase 3: Rust == Python, backtest == live and causality are tested on 84 random strategies, 60 of them with rules from the random program generator. Coarse tick sizes make ties and both-touched bars common. The replay matcher models the intrabar path as a polyline, independently of `tv_exit_fill`. All ten bugs planted in the Rust broker are caught.
- Phase 4: `Strategy.with_entries()` replaces a strategy's entries with a data column; `random_entry_control` is built on it. The case study's own control (random entries *and* random stop distances) is a small strategy with both as inputs. Run on the same synthetic data files, the old and new case-study scripts print identical reports.
- Phase 5: the broker has 11 args, 15 params and 15 outputs (new: `entry_qty`, `entry_limit`, `on_close`).
  - `entry_type=limit(price)`: rests from the next bar until filled or replaced by a new request; a NaN limit places nothing. A buy fills at the open when the bar opens at or below the limit, else at the limit when the low reaches it. A limit placed while in a position is kept and fills only while flat, from the bar after the position closes (TradingView keeps an entry order blocked by pyramiding; the TASC loop did the same). Slippage applies to limit fills too, as it already did to targets.
  - `exit_on_close=`: fills at the bar's close, after any fill at the open or intrabar, so a limit can fill and close on the same bar (a round trip; `fills()` lists the entry first). Checked for lookahead at compile time (W0106).
  - `breakeven=`: a trigger level; once a bar's low (high for a short) goes strictly beyond it, at a close from the fill bar on, the target is pinned at the entry price for the rest of the trade.
  - Limit entries and market-on-close need `when_in_position="ignore"`: with reversals a bar could hold two exits, which the per-bar columns cannot represent. Both engines reject the combination. *Later:* [design 0016](0016-two-exits-per-bar.md) lifts the market-on-close refusal with a second exit slot (`exit2_*`; phase 1 in Python, phase 2 in Rust). Reversing limit entries stay refused, for a fill-model reason (0016 §3.4).
  - TASC is a `@strategy`. On synthetic data it reproduces the old loop's equity bit for bit and its trades, on both engines. The one intended difference is an early-close Friday: the loop's "next row is a new day" flattened at 12:30; the clock-based close does not fire, and the position is held.
- Trade P&L is `exit P&L - exit commission - entry commission`. The Momentum simulator computes the same quantity as a cash difference, so it matches only up to rounding (about 1e-12). Equity curves match bit for bit.

## 1. Problem

Every case study needed a hand-written trade simulator, and the four in
`case-studies/tradingview-strategies/strategies.py` each make slightly different
choices: cash-based vs fixed-notional sizing, per-trade vs per-contract
commission, whether an exit can fill on the bar its entry filled, reversals at
the same open. Those simulators are where the real backtest-vs-live gaps came
from: fills at the signal close vs the next open, missing costs, exits active
one bar later. Weir guarantees that a *signal* is identical in backtest and
live. Nothing yet guarantees that the *trades* are.

**Goal:** a built-in order layer whose trades are bit-identical between
backtest and live, causal, and implemented twice (Rust and Python reference).
It should replace three of the four case-study simulators with results
unchanged, and cover the fourth once timestamps (#3) land.

## 2. Decisions to approve

These are the choices that shape everything else. The recommended option is first.

| # | Question | Recommendation | Alternative |
|---|---|---|---|
| D1 | Can strategy rules read their own position (size, entry price)? | **No, not in v1.** Rules emit order *requests*; position-dependent behaviour comes from broker policies (`when_in_position=`) and brackets *relative to the fill price*. | Full feedback (strategy as a `scan` over broker state). It's more general, but it makes the order layer part of user code and much harder to test. Revisit later. |
| D2 | What does `live()` do? | **Paper mirror.** Each bar it emits the order intents to send to the broker, plus the fills it *expects*. Comparing expected with actual fills measures real slippage. | Talk to a broker API. That's out of scope and would add a dependency. |
| D3 | Where does the broker run? | **As an IR node** (`broker`), with a Rust kernel mirrored in Python, run by the same two schedules. Backtest == live then holds by the same argument as for every other kernel, and the existing property tests extend naturally. | A separate Python simulator after the signal. Simpler, but it loses the guarantee that motivates the feature. |
| D4 | Positions | **One position per strategy, long or short, with reversal.** No pyramiding in v1. | Pyramiding (the issue's scope lists it). Defer, because none of the four case studies uses it. |
| D5 | Trade P&L convention | **Net of both commissions and slippage**, as in the case study. | Gross P&L with costs reported separately. Could be offered as an extra column. |

## 3. API sketch

```python
from weir import strategy, Orders, Costs, Price, Ratio, lag, where, from_entry, percent_of_equity

@strategy(fills="tradingview",
          size=percent_of_equity(10),
          costs=Costs(commission_pct=0.04, slippage=2.0))
def atr_trend_trades(open: Price, high: Price, low: Price, close: Price,
                     tp_pct: Ratio, sl_pct: Ratio) -> Orders:
    trend = atr_trend(high, low, close)            # any Weir signal, inlined
    flip = (trend != lag(trend, 1)) & (trend != 0.0)
    return Orders(
        entry=where(flip, trend, 0.0),             # +1 buy, -1 sell, 0 nothing, decided at the close
        when_in_position="ignore",                 # or "reverse"
        stop=from_entry(-sl_pct / 100.0),          # relative to the fill price, signed by side
        target=from_entry(tp_pct / 100.0),
    )

res = atr_trend_trades.backtest(df)   # Result: .trades (DataFrame), .equity (Series), .fills, .stats()
live = atr_trend_trades.live()
step = live.update(open=..., high=..., low=..., close=...)
step.intents         # orders to send now, for the next bar
step.expected_fills  # what the backtest would have filled on this bar
```

- A `@strategy` is a `@signal` that returns `Orders` instead of a series, so it gets the same checks: lookahead and units are compile errors.
- It must take `open`, `high`, `low` and `close` as `Price` inputs, because the fill model needs them. Any other inputs are allowed, e.g. `tp_pct` precomputed in Python while Weir has no arrays.
- Unit checks extend to orders: a `stop` must be a price, or a `from_entry(...)` ratio.

### `Orders` fields (all series, read at each bar's close)

| Field | Meaning |
|---|---|
| `entry` | +1, -1 or 0. A request to be long or short from the next bar. |
| `entry_type` | `"market"` (default): next open. `limit=price` or `stop=price`: resting until filled or cancelled. |
| `exit` | Bool. Close the position at the next open. |
| `stop`, `target` | Bracket levels: an absolute price series, or `from_entry(r)` (fill price × (1 + side·r), or below 0 × (1 − side·r), LUC-177). Re-read every bar while in a position, so trailing stops work, e.g. a `scan` from #13. `frozen=True` keeps the levels decided at entry. |
| `when_in_position` | `"ignore"`: entries are ignored while in a position (ATR Trend, Momentum). `"reverse"`: an opposite entry closes and reopens at the same open (EWO). |

### Sizing and costs

- **Sizing:** `units(n)`, `contracts(n, point_value=)`, `notional(x)`, `percent_of_equity(p)`, or `risk(amount_or_pct, stop=)`, which sizes from the stop distance.
- **Costs:** `Costs(commission_pct=, commission_per_unit=, commission_per_order=, slippage=, half_spread=)`. Slippage and spread move every fill against the trader.

## 4. Fill model: `fills="tradingview"`

This follows TradingView's broker emulator, as the case-study simulators already do. For each bar *t* the order is:

1. **Pending market orders** placed at close *t−1* fill at `open[t]`, plus costs. For a reversal, the old position closes first at the same price.
2. **Resting entry orders** (limit/stop): a gap through the level fills at the open, otherwise at the level if the bar's range touches it.
3. **Active exits.** Brackets become active on the bar *after* they are placed. A bracket placed at the close of the fill bar can't fill on that bar, which matches the two simulators that use brackets (ATR Trend and Momentum). A gap fills at the open. When one bar touches both stop and target, the path is assumed to visit the extreme nearer the open first (`tv_exit_fill`).
4. **At the close:** read `Orders[t]`, place or replace orders for *t+1*, and mark equity to market (`cash + qty·(close − avg)`).

Other fill models can come later behind the same interface, e.g. `"close"` (fill at the signal's own close) as a deliberately optimistic baseline. No other fill model is needed for v1.

**Causality:** orders read only values at or before *t*, and a fill at *t+1* reads only bar *t+1*. The existing causality property test applies as it stands.

## 5. Engine design

- **One new kernel, `Broker`,** with the mutable state: position, average price, cash, pending entry, active brackets, and whether they are active yet.
- **It is an IR node.** It takes OHLC and the `Orders` columns as arguments and produces several outputs per bar: `position`, `equity`, `entry_px`, `entry_qty`, `exit_px`, `exit_qty`, `exit_reason`.
- **Several outputs reuse #13's `slot` nodes,** which already give a node k outputs. Generalising that from `scan` to any node is the first step, and it also unblocks #5 (multiple outputs per signal).
- **Variable-length results are derived in Python.** The trade list, intents and `stats()` come from the per-bar fill columns, deterministically, so no variable-length data crosses the FFI boundary.
- **Arithmetic order is specified** (e.g. P&L = `qty·(exit − avg) − commission`) and mirrored in both engines, which keeps Rust == Python bit-for-bit.

## 6. Testing

- **The three existing guarantees, extended.** The random program generator produces random strategies (random signals as `entry`, stop and target), and random OHLC data is generated consistently (high ≥ open, close ≥ low), with gaps and NaNs. Backtest == live, causality, and Rust == Python must all hold.
- **Replay (the issue's guarantee).** Feed the live intents to an independent, deliberately naive matcher written straight from the TradingView rules. It must reproduce the backtest's trade list exactly.
- **Invariants on every random run:**
  - final equity = capital + the sum of trade P&L;
  - every fill lies inside its bar's [low, high], or at the open on a gap;
  - an exit never happens before its entry, and there's at most one position at a time.
- **Parity with the case study.** Keep the current hand-written simulators as test oracles. On synthetic OHLC, the new layer must produce the same trades (bars, sides, prices) and the same equity curve as `run_ewo`, `run_momentum` and `run_atr_trend`. The aim is bit-for-bit; where an old simulator's arithmetic order differs, I'll match it or document the difference. Re-running `strategies.py` on real data then confirms results are unchanged. That step needs your machine, because market data is blocked here.
- **Planted bugs,** as for `scan`: e.g. exits active on the fill bar, the wrong path order, a missing slippage sign. Each must be caught.

## 7. Research helpers

- **`res.stats()`:** Sharpe from daily mark-to-market returns with a 95% CI (the case study's formula), return, max drawdown, trade count, win rate, profit factor, and first-half vs second-half Sharpe.
- **`weir.research.random_entry_control(strategy, data, runs=300, seed=)`:** keeps exits, sizing and costs, and draws entries at random times with the same count. Returns the distribution of Sharpe ratios and the strategy's percentile in it, as in the case study.

## 8. Phases

Each phase is a PR that leaves main green.

1. **Multi-output nodes.** Generalise `slot` beyond `scan`, which also covers most of #5.
2. **Python reference broker, `@strategy`, `Orders`, `stats()`.** Parity with `run_ewo` and `run_momentum` on synthetic data.
3. **Rust `Broker`.** Bit-for-bit with Python, plus the property, replay and invariant tests and the planted-bug check.
4. **Relative and trailing brackets, `percent_of_equity`, `random_entry_control`.** Port `run_atr_trend`. Switch the case study to the built-in layer, then re-run on real data.
5. **After #3 (timestamps):** resting limit entries on calendar rules and market-on-close exits, to port TASC.

## 9. Out of scope for v1

- Pyramiding and partial exits.
- Several instruments, or portfolio-level sizing. (Several instruments, one broker and one sleeve each, came with design 0004, phase 5; portfolio-level sizing is its phase 6.)
- Real broker connectivity.
- Intrabar data or tick-level fills.
- Funding and borrow costs.
- Rules that read their own position (D1).
