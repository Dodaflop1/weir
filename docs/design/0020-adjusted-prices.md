# Design: adjusted prices that can't leak later splits and dividends (LUC-81)

Status: **Approved** by the owner (8 December 2026), with every decision as recommended. **Phase 1 built** (types, diagnostics, `weir.actions` and the adjust kernel in the Python engine, LUC-141, §11). **Phase 2 built** (the adjust kernel in the Rust engine, IR 18, saved programs, the capacity of §6.1, LUC-142, §12). **Phase 3 built** (the strategy and portfolio brokers across splits, flag bit 1, both engines, §13). Revised after review to follow the wave 1 cross-doc decisions: 0023's known-at rule and event queue, 0022's broker flag word, IR 18 (provisional), codes W0214–W0219 and W0911.

## 1. Problem

A split-adjusted price series is rewritten every time a new split happens. On 7 October 2026 SXTC traded between $1.87 and $9.59. After its 1-for-100 reverse split on 26 October, Yahoo shows that same day as $187 to $959. A rule such as `close <= 20`, run on those prices, doesn't describe the stock on 7 October. It describes the stock on 7 October as it looks after an event 19 days later. Dividend-adjusted prices and back-adjusted futures have the same problem, with smaller factors and many more events.

Weir can't detect this today. An adjusted column is just a `Price`, so every use of it compiles:

- **Rules against a fixed level.** `close > 5`, `close <= PRICE_MAX`, a $1 delisting rule, a round-number breakout. With adjusted data, the answer on day *s* depends on the splits that happen after *s*.
- **Fills, stops, targets and sizing.** A broker that fills at an adjusted open fills at a price that never traded. `notional(10_000)` at an adjusted $600 buys 16 shares when the stock really traded at $6 and the order would have bought 1,666. A per-share commission is then off by the same factor of 100.
- **A split during an open position, even on raw data.** The broker doesn't know about splits. A long of 1,000 shares at $10 with a stop at $9.50 opens at $5.02 after a 2-for-1 split. The broker reads that as a gap through the stop and books a $4,980 loss. The account actually holds 2,000 shares worth $10,040 (§6.3).

The bull-flag study ([case-studies/bull-flag](../../case-studies/bull-flag/)) had to handle this by hand. Yahoo's intraday prices are adjusted for later splits and its volumes are not. `study.py`'s `Splits.factor(sym, day)` multiplies each stock-day's prices back to what traded, and rescales the 10-session volume baseline to that day's shares. On 5-minute bars this changed the run (README, "Splits"):

- 134 stock-days and 2 setups that only passed the $2–$20 filter because of a later reverse split drop out.
- 60 stock-days and 1 setup come in. That setup is SXTC on 7 October, the run's best trade.

Weir checks lookahead at compile time, so it should catch this mistake too. What the issue asks for:

- **An adjusted-price type** that may feed returns, ratios and indicators, and is refused wherever a real dollar level is needed: comparisons with a fixed price, fills, stops and sizing.
- **One source of data.** The raw and adjusted views both come from raw prices plus a table of adjustment events, so they can't disagree.
- **The guarantees still hold and stay tested:** backtest == live bit for bit, Rust == Python, no lookahead, and no allocation or panic on the tick path.

## 2. The key observation

Write *M(t)* for the product of every adjustment factor that has taken effect by bar *t*. That product is causal: at bar *t* it is known. A vendor that adjusts "as of" date *T* publishes

```text
adj_T(s) = raw(s) · M(T) / M(s)
```

That value depends on *T*, which is the future as seen from *s*. Now define Weir's **anchored adjusted value**

```text
A(s) = raw(s) / M(s)
```

*A* is causal, and `adj_T(s) = A(s) · M(T)` for every *T*. An expression built from adjusted prices therefore scales with M(T) raised to some power, which is its **degree**:

- **Degree 0** (ratios, returns, `close / ema(close, 20)`, `log(x / lag(x, 1))`, z-scores): M(T) cancels. These are the same whatever date the data was adjusted to, so they are causal and safe.
- **Degree ≠ 0** (an adjusted level, an adjusted ATR, an adjusted EMA): the value carries an arbitrary scale. On a vendor's series that scale is *M(T)*, which depends on events after *s*: that is the lookahead. On Weir's anchored series it is *1 / M(first row)*, which is causal but depends on where the data starts, so the same rule gives different answers on a backtest from 2015 and one from 2020. Either way the level is not a price that traded. Its sign is meaningful, and so is its comparison with another value of the same degree, but its size in dollars is not.

A unit system already tracks exactly this kind of exponent. Weir's units have rational exponents over base dimensions (`price`, `volume`, `time`). Adjustment becomes one more set of base dimensions, so the existing algebra decides what is causal, and the rules come down to one sentence:

> **A quantity whose adjustment exponent is not zero may be combined with quantities of the same type, but never with a fixed number, a raw price, another instrument, the broker, or a signal's output.**

`as_traded(x)` multiplies by *M(t)* at the current bar. It turns an adjusted value back into a level in the shares that trade at *t*, which is how a chart drawn on day *t* shows it. That conversion is causal too, because *M(t)* is known at *t*. A 20-day EMA computed across a split and expressed in today's shares is therefore a legitimate stop level.

The prototype in §8.1 checks this numerically.

## 3. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | The type: `AdjustedPrice` as its own type, or `Price[adjusted=True]`? | **Its own types, `AdjustedPrice` and `AdjustedVolume`, implemented as units with adjustment dimensions** (§2, §4.1). `AdjustedPrice` is `price · adj`, and `AdjustedVolume` is `volume / adj` for splits. Their product is an ordinary `Notional`, as it should be: dollar volume doesn't change in a split. Nothing that takes a `Price` accepts an `AdjustedPrice`. | **`Price(adjusted=True)`**, spelled as in 0002 D1, since `Price[adjusted=True]` is a `SyntaxError`. (a) It reads as a variant of `Price` that can stand in for one, which is exactly the substitution to forbid. (b) A boolean can't express that adjusted volume cancels adjusted price, or that `adjusted / raw` is the factor *1 / M* itself rather than a price, so every operator would need special cases. (c) It would allow `Price(tick=0.01, adjusted=True)`, a contradiction: adjusted prices aren't on any grid, and 0002 D8 already rejects split-adjusted series as off-grid input. |
| D2 | What does an adjusted value allow? | **Everything whose result has the same adjustment exponent on both sides, or exponent 0:** `+ -` and comparisons between equal types, `* /` by ratios and literals, `/` between adjusted values (giving a ratio), `lag`, `diff`, every rolling and EMA indicator, `scan` state, `where` with adjusted branches, `minimum`/`maximum`, `log`/`exp` of the resulting ratios, `as_traded`. The literals 0, NaN and ±inf are allowed next to an adjusted value, because they are scale-free: `ta.macd(adjusted(close), 12, 26, 9).hist > 0` is fine. | Allowing a list of named "safe" operators. That is fragile, because the next new operator would need a ruling. The unit algebra already gives the answer. |
| D3 | What does an adjusted value refuse? | **New error W0214: an adjusted quantity meets a fixed level.** It covers a literal other than 0, NaN or ±inf (`adj > 5`); a raw price or volume (`adj - close`, where today the error would be W0201/W0202); a different adjustment (`adjusted(c, dividends=True) / adjusted(c)`, which is the cumulative dividend factor since the data started, or on vendor data the factor of later dividends); and a `cs_*` operator across instruments (each instrument has its own *M*). **New error W0215: an adjusted quantity where a traded price is needed.** It covers a strategy's `open`/`high`/`low`/`close` inputs, `stop`, `target`, `limit()`, `breakeven`, sizing, `round_to_tick`/`retick`, a ticked annotation, and a signal's return value. Every message names `as_traded(x)` or a ratio as the fix (§5). | Folding the cases into W0201/W0202/W0405. The new codes let `weir explain` teach the lookahead, which these codes don't. The cost is two more codes. |
| D4 | The data model | **Raw prices plus an actions table, from which Weir derives the adjusted view.** Each row of the table is (instrument, effective time, kind, value, optional `announced`), with kinds `split`, `dividend` and `roll` (§4.2). A per-bar cumulative factor column, as CRSP's `cfacpr` or Yahoo's `adjclose / close` give, is accepted and turned into actions. Only its ratios are used, so it doesn't matter what date it is anchored to. `weir.actions.unadjust(bars, actions, as_of=T)` turns vendor-adjusted bars back into raw ones, outside the signal, as `round_to_tick` does for ticks. | **Adjusted prices supplied as-is, only typed.** This is allowed for signals, with the annotation `close: AdjustedPrice` and its own adjustment dimension (§4.1), so all the W0214 checks still apply. It isn't enough on its own, for three reasons. Without factors there is no `as_traded`. The broker still needs raw prices. And a raw column from a second source can disagree with the adjusted one, which is the "two sources" problem the issue wants gone. |
| D5 | Back-adjusted futures | **Ratio back-adjustment fits D1 directly.** A roll is an action with factor `new / old` at the roll, both of which are known then. It adjusts prices and leaves volume alone. **Difference (Panama) back-adjustment** is additive. Ratios of such prices are not causal and can even go negative, while differences are causal. So it gets its own affine type, `BackAdjustedPrice`, in phase 5 (§4.6). Until then, a roll with `method="difference"` is refused. | Treating additive adjustment as multiplicative. That gives the wrong answer for exactly the operations D2 allows, such as returns. |
| D6 | Causal ("known-at") adjustment | **Yes, and it is the only mode, using 0023's rule.** Corporate actions are an 0023 event input (`actions: Events(...)`, §4.2) whose `known_at` is the announcement, or the effective time when there is none. An action is visible on the first row with `t + bar >= known_at` (0023 D3). The signal-side factor *M* applies it on the first row that is both at or after its effective time (`t >= effective`) and visible. A backtest therefore sees each event when live trading could have seen it. An action announced after it took effect is applied late and counted by runtime warning **W0911**. **Live never refuses an action** (0023 D10). `live.event("actions", ...)` queues it. One pushed after its row was processed is late: it is applied on the next row, reported by 0023's W0917, and written to the event log with the time it took effect, so `backtest(live.log, actions=live.event_log["actions"])` reproduces live bit for bit. | (a) Applying each event at its effective date even when it was announced later. That is lookahead hidden in the data: a vendor that "corrects" a split weeks later would give a backtest that live trading can't reproduce. (b) Refusing a late action live, as the first draft of this doc did. Then the backtest, which applies it late, and live, which never applies it, disagree on the same inputs. |
| D7 | The broker | **The broker always trades raw prices, and a split rescales the open position at the open of the bar on which it happens. The broker's split is a per-bar input column, `_split`, as `_delist` is (0004 §10), not an event.** The exchange's split is market data on the bar where it happens: the bar's raw prices already show it, and the exchange splits the account that day whatever the strategy knew. Rules can't read broker state (0014 D1), so the column gives them no information. Only the signal-side adjustment goes through 0023's events and its known-at rule (D6). Both paths keep backtest == live. In a backtest, `_split` is derived from the actions table's effective dates, announced or not, and a `_split` column in the data overrides the derivation. Live, the caller sets it on the bar's `update`. If it is omitted, Weir derives it from actions already pushed whose effective time falls in the bar, and the value used is written to `live.log` as an input column, so `backtest(live.log)` replays it exactly. On a split bar the quantity is multiplied by *q* (new shares per old), and the price-valued state is divided by *q*: the average price, the active stop and target, and the pending stop, target and limit, but only those held as prices (§6.3). A `from_entry` ratio is left alone. Ticked levels are re-rounded by direction (0002 D7). Cash and equity don't change. For a split announced late, the broker splits on its bar while *M* moves later, so a stop computed with `as_traded` is still in old shares on the split bar. That is what live trading would also have computed. Dividends credit or debit cash at the ex-date, from a second column, `_cash` (phase 4, opt-in, off by default to match TradingView, which ignores them). | (a) Leaving the broker alone and telling users to un-adjust. Even fully raw data breaks an open position across a split (§1, third case). (b) Giving the broker the known-at ratio. A late announcement would then reproduce §1's fake $4,980 loss in every backtest. (c) Feeding the broker from the `adjust` kernel at the effective date (the previous draft of this doc). The kernel sees an action only once it is visible under 0023's rule, so it can't act before the announcement. And restamping a late push changes the event's time but not `effective`, so the replay would differ from live. |
| D8 | Panels and delistings | **One set of factors per instrument, held in its lane's state** (0004 D2, 0023 D7). An action on a row where the instrument is absent takes effect on its next present row. A delisting is unchanged: the last bar closes the position at the raw close (0004 §10). Actions after an instrument's last row are never applied. In live panels, actions don't pass through the Assembler (0023 D10). They sit in the engine's per-lane event queue, so a tick dropped as late (W0903) doesn't lose them, and they are written to the event log. | Applying actions only to bars that exist on the event day. A gap on the ex-date would lose the factor. |
| D9 | Dividends | **Opt-in, as a separate adjustment dimension:** `adjusted(close, dividends=True)`. A dividend's factor is `1 - D / previous close`, computed in the engine from the instrument's own previous raw close, so it is causal and the same in both schedules. *D* is the cash per share taking effect on the row, summed over several dividends. Splits-only and total-return prices are different types: dividing one by the other is W0214. | Folding dividends into one "adjusted" type. A total-return price divided by a split-adjusted price is a cumulative dividend factor, which depends on where the data starts (or, on vendor data, on later dividends), and the type system should see that. |
| D10 | Existing programs | **Opt-in, as 0002 D9 did it.** A program that never calls `adjusted()`, annotates `AdjustedPrice`, or receives `actions=` compiles to exactly the IR it compiles to today. The broker change (D7) applies only when split actions are given. | Splitting raw prices automatically whenever a table is around. That would silently change results that are already published. |

## 4. Semantics

### 4.1 Types

`units.py` gains four base dimensions that users never write: `adj_split`, `adj_cash`, `adj_roll` and `adj_vendor`. The exponent of each one is the power of the corresponding scale factor that a value carries: *M(T)* on a vendor's series, *1 / M(first row)* on Weir's anchored one (§2).

| Value | Dimensions | Shown as |
|---|---|---|
| `adjusted(close)` | `price · adj_split · adj_roll` | `adjusted price` |
| `adjusted(close, dividends=True)` | `price · adj_split · adj_roll · adj_cash` | `adjusted price (with dividends)` |
| `adjusted(volume)` | `volume / adj_split` | `adjusted volume` |
| an input annotated `close: AdjustedPrice` (data adjusted by the vendor) | `price · adj_vendor` | `adjusted price (as supplied)` |
| `adjusted(close) * adjusted(volume)` | `price · volume · adj_roll`; on stocks with no rolls, `notional` | `notional` (or `adjusted notional` on futures) |
| `adjusted(close) / lag(adjusted(close), 1)` | none | `ratio` |
| `ema(adjusted(close), 20) - adjusted(close)` | `price · adj_split · adj_roll` | `adjusted price` |
| `as_traded(ema(adjusted(close), 20))` | `price` | `price` |

Rolls apply only to an instrument that has roll actions. On a stock, the factor *M_roll* stays at 1, so its exponent is harmless. It is still tracked, which keeps one program valid for both stocks and futures.

The annotation names are `AdjustedPrice` and `AdjustedVolume` (D1). As annotations they mean "as supplied" (`adj_vendor`). The types that `adjusted()` produces are shown by their dimensions, as in the table. A `Price(tick=...)` with any adjustment exponent is refused by `Type.__call__`, as `tick=` on a non-price is today.

### 4.2 The actions table

```python
actions = pd.DataFrame({
    "instrument": ["SXTC", "SOS", "SOS", "AAPL"],
    "effective":  ["2026-10-26", "2026-11-19", "2026-11-20", "2026-11-10"],   # a date: start of that session
    "kind":       ["split", "split", "split", "dividend"],
    "value":      [0.01, 0.05, 0.05, 0.26],    # split: new shares per old; dividend: cash per share; roll: new/old
    "announced":  [None, None, None, "2026-10-30"],                         # optional
})
```

- **The table is an 0023 event input.** `weir.actions.events(table)` turns it into one, with `known_at` = `announced`, or `effective` when there is no announcement, and fields `effective` (`Time`), `split` (*q*, a `Ratio`, default 1), `cash` (*D*, a `Price` per share, default 0) and `roll` (a `Ratio`, default 1). A row of the user-facing table with `kind` and `value` sets one of those fields. Programs that use `adjusted()` declare nothing themselves: the compiler adds the event input, named `actions`, and `backtest(..., actions=table)` and `live.event("actions", ...)` feed it.
- **`effective`** is a timestamp, or a date that means the start of that trading day in the calendar's time zone (0018's calendars). Pre-market bars on the ex-date trade in new shares, so they get the new factor, as the study's `Splits` rule does. This is the start of a day, not 0023 D2's end-of-day reading of a `known_at` date: `effective` says when prices change, not when news was public.
- **Per row**, the engine's `adjust` kernel (§6.1) applies every action that has become due since the lane's previous present row:
  - **Signal side.** An action is due on the first row with `t >= effective` and `t + bar >= known_at`. On that row, *q* and *roll* multiply into their factors, and the *cash* amounts are summed into one *D* for the row.
  - **Broker side.** Not from the event input: the broker reads the per-bar `_split` (and, in phase 4, `_cash`) columns (D7). `weir.actions.split_column(bars, actions)` derives them from the same table, on each lane's present rows, folding an event on a missing bar into the lane's next present row.
  - **Defaults.** A row with nothing due has *q* = 1, *D* = 0 and *roll* = 1. A program receives only the channels it uses, so D10 holds.
- **Validation.** Rows must be finite and positive (a dividend must be below the previous close). Exact duplicates are dropped, as `Splits.__init__` does. Two different events on consecutive days are kept: SOS's two 1-for-20 splits are both applied, as Yahoo applies both. A per-bar factor column must be constant between changes, and each change becomes one action.

### 4.3 Operators

- **`adjusted(x, dividends=False)`** takes a raw `Price` or `Volume` and returns the anchored adjusted value `x / M(t)` for a price, or `x · M_split(t)` for a volume. *M* is the product of the price factors: `1 / q` for a split of *q* new shares per old, `1 - D / previous close` for a dividend, `new / old` for a roll. It starts at 1 at each lane's first row.
- **`as_traded(x)`** multiplies by *M(t)* raised to the exponents that `x` carries and returns the type without them. It needs actions: on an `adj_vendor` value it is W0215, with the hint "give `actions=` so Weir can derive the adjustment".
- **No other new operators.** `as_traded(adjusted(close))` is `close` up to one rounding, `(raw / M) · M`. It is not bit for bit `close`, and the docs say so; use `close` itself where the raw value is meant.

### 4.4 What compiles

| Expression | Result |
|---|---|
| `adjusted(close) / lag(adjusted(close), 20) - 1` | ratio |
| `adjusted(close) > ema(adjusted(close), 50)` | bool |
| `ta.atr(adjusted(high), adjusted(low), adjusted(close), 14) / adjusted(close)` | ratio |
| `ta.macd(adjusted(close), 12, 26, 9).hist > 0` | bool (0 is scale-free) |
| `cs_rank(adjusted(close) / lag(adjusted(close), 252))` | ratio, ranked across instruments |
| `stop=as_traded(ema(adjusted(close), 20))` | a raw price level, as charted on that day |
| `adjusted(close) > 5` | **W0214** |
| `adjusted(close) > close` | **W0214** |
| `cs_rank(adjusted(close))` | **W0214** |
| `stop=lag(adjusted(low), 5)` | **W0215** |
| `def f(close: AdjustedPrice) -> AdjustedPrice` | **W0215** (return value) |
| `@strategy ... def s(open: AdjustedPrice, ...)` | **W0215** |

### 4.5 Higher timeframes, scans and panels

- **Higher timeframes.** `day.last(adjusted(close))` and the other timeframe accessors keep the type. The adjustment is applied on the base bars, so a split between two days is already in the daily series.
- **`scan`.** A scan's state may be adjusted. W0204 already prevents the step from changing its unit, and that now includes the adjustment exponent.
- **Panels.** A `cs_*` operator needs exponent 0: each lane has its own *M*, so adjusted levels of two instruments aren't comparable.

### 4.6 `BackAdjustedPrice` (phase 5)

Difference-adjusted futures are an affine space, like timestamps (0003):

- `point - point` is a `Price` difference, and it is causal.
- `point + Price` is a point.
- Affine combinations are points: `ema`, `rolling_mean` and `vwap` weights sum to 1, so the unknown offset cancels in `ema(p, 20) - p`.
- Comparing two points is allowed.

Refused are `point / point` and `log(point)` (W0214), a point next to a literal, and the broker (W0215). The implementation mirrors `_time_binary`. The actions are rolls with `method="difference"`, whose value is the gap `new - old`.

## 5. API sketch

```python
from weir import signal, strategy, Orders, Price, Volume, Ratio, Bool, adjusted, as_traded, lag, ema, log, where
from weir import cs_zscore, percent_of_equity, Costs
import weir.actions

@signal
def momentum(close: Price) -> Ratio:
    a = adjusted(close)                                    # anchored, causal
    return cs_zscore(log(lag(a, 21) / lag(a, 252)))        # degree 0: safe across splits

@strategy(size=percent_of_equity(100), costs=Costs(commission_per_unit=0.01), sleeves=500)
def pullback(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
    a = adjusted(close)
    trend = ema(a, 20) > ema(a, 50)                        # adjusted vs adjusted
    cheap = (close >= 2) & (close <= 20)                   # raw price vs a fixed level: what traded
    stop = as_traded(ema(a, 50))                           # a real level, in today's shares
    return Orders(entry=where(trend & cheap, 1.0, 0.0), stop=stop)

res = pullback.backtest(bars, actions=actions)            # raw bars + one actions table (_split derived from it)
live = pullback.live(universe=[...])
live.event("actions", "SXTC", known_at="2026-10-22", effective="2026-10-26", split=0.01)   # 0023's push
live.update(t, {...})                                      # M: on its first row (a late push: the next row, W0917); broker: _split on the bar

raw = weir.actions.unadjust(yahoo_bars, actions, as_of="2026-12-06")    # vendor-adjusted -> raw, outside a signal
acts = weir.actions.from_factor(df["adjclose"] / df["close"], kind="split")  # a factor column -> actions
```

### Errors

```text
error[W0214]: `adjusted price` compared with the fixed level `5`: an adjusted level is not a price that traded
 --> strategies/smallcaps.py:9:12
  |
9 |     cheap = adjusted(close) > 5
  |             ^^^^^^^^^^^^^^^^^^^ its scale depends on where the data starts
  |
  = help: compare the price that traded: `close > 5`
          or turn the adjusted value into today's shares first: `as_traded(adjusted(close)) > 5`

error[W0214]: lookahead bias: `adjusted price (as supplied)` compared with the fixed level `2.0`: its scale depends on later splits
 --> case-studies/naive.py:6:32
  |
6 |     ok = window & (close >= PRICE_MIN) & ...
  |                    ^^^^^^^^^^^^^^^^^^ on that day the stock never traded at this adjusted price
  |
  = help: load raw prices and an actions table (`weir.actions.unadjust`), then compare the raw `close`

error[W0214]: `cs_rank` of `adjusted price` compares instruments with different adjustments
 = help: rank a ratio, e.g. `cs_rank(adjusted(close) / lag(adjusted(close), 252))`

error[W0214]: cannot divide `adjusted price (with dividends)` by `adjusted price`: the result is a cumulative dividend factor, not a ratio of prices
 = help: use one adjustment on both sides

error[W0215]: `stop` is an `adjusted price`, but the broker needs a price that traded
 --> strategies/breakout.py:14:31
   |
14 |     return Orders(entry=..., stop=lag(adjusted(low), 5))
   |                                   ^^^^^^^^^^^^^^^^^^^^^ adjusted
   |
   = help: `as_traded(lag(adjusted(low), 5))` is that level in the shares trading now
           or set the stop relative to the fill: `from_entry(-0.02)`

error[W0215]: a signal can't return an `adjusted price`: its level depends on where the data starts
 = help: return a ratio, or `as_traded(x)`
```

W0214's message says "lookahead bias" only on vendor-adjusted values (`adj_vendor`), whose scale really does come from later events. On Weir's anchored values it says what is wrong without claiming lookahead: the level is causal, but it isn't a price that traded and it changes with the backtest's start. `weir explain W0214` gives the SXTC example and the rule from §2. W0215's long form lists every broker argument.

## 6. Engine plan

### 6.1 Compiler

- **`units.py`.** Add the four base dimensions. In `Type.name`, a non-zero adjustment exponent is shown with the names in §4.1, falling back to `price[adjusted^k]`.
- **`expr.py`.**
  - `_literal_type` reports W0214 for a literal next to a type with an adjustment exponent, unless the literal is 0, NaN or ±inf.
  - `_binary` reports W0214, ahead of W0201/W0202, when two types differ only in their adjustment exponents.
  - `cs_*` operators check for exponent 0.
  - The strategy and order checks (`orders.py`), output checking and `retick` raise W0215.
- **Lowering.** `adjusted(x)` lowers to `div(x, M)`, `adjusted(volume)` to `mul(v, M_split)`, and `as_traded(x)` to `mul` by the required powers of *M*. *M* comes from one new kernel, **`adjust`**, per lane. It reads the `actions` event input through 0023's machinery and keeps a fixed-capacity list of actions announced but not yet effective. The capacity is 8 per lane by default, set at start-up with `reserve_actions(n)`. A full list is an error in both schedules. Live, it is a `TickError` with the state untouched, as for 0023 D11's queue. A backtest raises the same error before running, naming the instrument and the row, because the backtest checks the list's size at every row with the same capacity. A table that would overflow live therefore fails in the backtest first; it never silently gives a different result. Each row the kernel outputs *M_split*, *M_cash* and *M_roll*, applying what is due on the signal side (§4.2).

  *M_cash* uses `1 - D / previous close` with the lane's previous raw close, which the kernel holds. Products are folded in time order, then in table order within a row. The order is part of the specification, and the kernel uses only `*`, `/` and `-`, so Rust == Python bit for bit with no libm exception.
- **IR.** The `adjust` op and the event input make a new IR version: **IR 18**, provisional by the cross-doc build order (0019 is 14, 0021 is 15, 0022 is 16, 0023 is 17). The next free version at build time wins. It sits on top of 0023's IR, so 0020 is built after 0023. Programs that don't adjust keep their version, text and fingerprint (D10, 0006 D2).
- **`diagnostics.py`.** Add W0214, W0215 and W0911 to `EXPLANATIONS`, and rows to the README table.

### 6.2 Inputs

`weir.actions` is new and holds `unadjust`, `from_factor` and `events` (the table → 0023 event input conversion, with its validation). It builds no per-bar columns: application happens in the `adjust` kernel, so the backtest (0023's forward cursor) and live (0023's queue) go through the same code in the engine.

`backtest(..., actions=)` feeds the event input. A program that uses `adjusted()` but is given no actions raises before running: "this signal adjusts prices: pass `actions=` (an empty table if there are no events)". An empty table means the data has no events, which is a claim the user has to make explicitly.

### 6.3 The broker (phase 3)

**How the broker knows it has a split argument.** It uses 0022's broker flag word, the one layout scheme for all of wave 1:

- **Bit 1 (value 2): splits.** It adds one broker argument, `split`, read from the per-bar input `_split`: *q* on a split bar, 1.0 otherwise. It adds no params and no outputs, apart from the trade list's `split_ratio`, which is derived in Python.
- **Bit 4 (value 16): cash dividends** (phase 4). It adds one argument, `cash`, read from `_cash`: *D* per share on the ex-date bar, 0 otherwise. No params.

Both bits are refused below IR 18 (§6.1). They follow 0022's rules: args in bit order, and no flag word on a line with no bit set. A broker without the bits is today's broker, so an old program's line can't be mistaken for a new one. The portfolio broker (0015) takes the same bits with per-lane args.

When *q* ≠ 1, before anything else on the row, every price-valued field of the broker's state (`engine/src/broker.rs`) is rescaled:

```text
qty          *= q          # 1,000 shares, 2-for-1  ->  2,000
avg          /= q          # $10.00                 ->  $5.00
stop, target /= q          # active levels: $9.50 -> $4.75
pend_stop, pend_target /= q   # only in modes 1 (absolute price) and 3 (ticks); mode 2 (from_entry) holds a ratio: unchanged
pend_limit /= q               # only for a pending limit entry (it is NaN otherwise)
cash, entry_comm, equity unchanged          # 2,000 x $5.02 = $10,040 marked at the open, against $10,000 paid
```

The pending fields hold the strategy's raw argument (`broker.rs`, set at the decision close), which `level()` turns into a price only at the fill: in mode 2 that argument is a ratio, `from_entry(-0.02)`, and dividing it would turn a 2% stop into a 1% one. Ticked levels (mode 3, and the active levels on ticked prices) are re-rounded by direction after the division (0002 D7). Fields that hold no price don't change: `pend`, `pend_exit` and `pinned`. The break-even trigger isn't state. It is recomputed every row from its argument, relative to `avg` (which is rescaled) or as an absolute level from the rules (which must be a traded price, W0215). A target pinned at the entry price is held in `target`, so it is rescaled with it. The implementation PR must check the list against the struct, and a test fails if a new price-valued field is added without a rescale (§7). The portfolio broker (0015) rescales its holdings and the targets it has pending in the same way.

The bar then proceeds as usual: fills at the open, stops, targets.

- **Fills and commissions.** Fills report what traded. `commission_per_unit` is charged on the real shares at each fill.
- **Trades.** A trade that spans a split gets a `split_ratio` column (the product of *q*). The entry is reported in the entry's own prices, and P&L comes from cash, so `entry_qty · split_ratio = exit_qty`.
- **Fractional shares.** The strategy broker's quantity is already a float, so it scales exactly. The portfolio broker's `Weights(lot=)` rounds toward zero after a reverse split, with the remainder paid in cash at the open (cash in lieu).
- **Versions and engines.** The flag bit and the argument are part of IR 18 (§6.1). Programs without the bit keep their version and fingerprint (0006 D2). The Rust and Python brokers change together, and the work is a few multiplications on fixed-size state, so the no-allocation and no-panic guarantees are unaffected.
- **Dividends** (phase 4, opt-in: `@strategy(dividends="cash")`). At the ex-date open, cash changes by `D · qty`, credited on a long and debited on a short, with *D* from the per-bar `_cash` column (flag bit 4), derived like `_split`. Levels are not moved.

### 6.4 Live and panels

- **Single instrument.** `live.event("actions", ...)` queues an action in the engine (0023 D10, D11). Each `update` makes visible what is due and lets `adjust` apply it. A late push follows 0023 D10 exactly: it is restamped, applied on the next row, reported by 0023's **W0917**, and logged. It is never refused. **W0911** is only this doc's data check: an action announced after its effective time, in a backtest table or a live push. The broker's split comes from the bar's `_split` input, not from the queue (D7).
- **Panels.** Actions go to their lane's queue, not through the Assembler, so a tick dropped as late (W0903) doesn't lose one. An action due on a row where its instrument is absent applies on the lane's next present row (D8).
- **Rust.** The queue and the `adjust` kernel are engine state, so a Rust-only live process pushes actions with 0023's `Stream::push_event` (and the `PanelStream` form, with a lane) and needs no Python.
- **Snapshots.** They carry *M*, the pending list, the previous close and 0023's queue, as new kernel tags under snapshot format 1 (0023 D11). A restored stream, in either engine, continues bit for bit with its pending actions.

## 7. Testing

- **Compile errors.** One test per refused use, with its span, message and hint, and a check that one error doesn't cascade. The refused uses are:
  - W0214: a literal on each side of each comparison and of `+ - min max clip`; a `where` branch; a raw price; a raw volume; a mixed adjustment (dividends vs not, vendor vs derived); `cs_rank`/`cs_zscore`/`cs_demean`/`cs_top` of a level; `scan` with a literal initial value of 5 for an adjusted state.
  - W0215: each strategy input, `stop`, `target`, `limit`, `breakeven`, sizing, `round_to_tick`, `retick`, a ticked annotation, a signal's return value, and `as_traded` on a vendor-adjusted value.
  - Positive cases: 0, NaN and ±inf literals compile, and every row of §4.4 marked as compiling does.
- **A planted split shows the naive version's lookahead.** A synthetic stock gets a 1-for-10 reverse split planted at bar *k*. The naive program (vendor-adjusted data typed as `Price`, `close > 5`) fails Weir's own causality test: replacing the data after *k* by data without the split changes outputs before *k*, on 23 of 250 bars in the prototype (§8.1). The same program typed as `AdjustedPrice` doesn't compile (W0214). The correct program (raw `close > 5`, or degree-0 adjusted rules) passes the causality test bit for bit.
- **The causality test gains a second axis.** For random programs with random actions, moving or adding an action at a time after *t* must leave every output at or before *t* unchanged. So must changing `announced` to a later time after *t*.
- **Invariance (the heart of §2).** On random programs whose outputs have degree 0, multiplying all raw prices by a random constant, or anchoring the factor column at a different date, leaves outputs equal within 1e-12. They are not bitwise equal, because the roundings differ. A planted bug that drops an exponent (`as_traded` multiplying by *M* once instead of squared for a variance) must be caught.
- **Rust == Python and batch == live.** The random program generator draws `adjusted`, `as_traded` and random actions (splits from 1-for-200 to 10-for-1, dividends, rolls, events on missing bars, two events on one bar). Rust == Python and backtest == per-tick live with `live.event("actions", ...)` must hold bit for bit, on single instruments, panels and live panels with late ticks. **Late actions**, pushed after their row on random rows, must give `backtest(live.log, actions=live.event_log["actions"])` == live, bit for bit, for the signal-side *M*. The broker's `_split` must equal the logged column, both when the caller passes it and when Weir derives it from pushed actions, including a split whose action is pushed late (the broker still splits on its bar; *M* moves on the restamped row). A full pending list must fail at the same row in a backtest and live. Snapshots taken with actions pending restore in the other engine and continue bit for bit.
- **Broker.** Hand cases: a split on the entry bar, an exit bar, the bar a stop is hit, a reverse split with ticked levels on both sides of a tie, and a split while a limit rests. The replay matcher learns splits. Equity continuity across every split is checked on random strategies. Planted bugs: levels not rescaled, a pending stop, target or limit (`pend_*`) not rescaled, a `from_entry` pending stop or target (mode 2) divided by *q* (a 2% stop becoming 1%), `pend_limit` rescaled on a market entry, quantity divided instead of multiplied, the split applied after the open fill, the broker's split taken from the event queue instead of `_split`, re-rounding to nearest instead of by direction. A field-list test fails when the broker's state gains a price-valued field that §6.3's rescale doesn't cover.
- **`ta.*` on adjusted inputs, shared with 0019.** Every `ta.*` function compiles on `adjusted(...)` inputs (and on `ta.atr`-style multi-input functions with all inputs adjusted). Where a function would trip W0214–W0219 (one comparing its input with a fixed level), the diagnostic's span points at the user's call, not inside `weir.ta`. The test lives with 0019's library tests and is listed in both docs.
- **Data checks.** W0911 fires for an action announced after its effective time, and is quiet otherwise. It is not raised for a late live push, which is 0023's W0917. `unadjust` matches the study's `Splits.factor` on its recorded splits, including the date rule for midnight-UTC stamps and SOS's double split. `split_column` matches the study's per-day factors.

## 8. Validation

### 8.1 Prototype (throwaway, not committed)

A 70-line numpy script in the session's scratchpad modelled §2 and §6.3 without Weir. Seed 81, synthetic data.

- **The algebra holds.** Returns from the anchored value *A* equal those from a vendor-style series adjusted to the end of the data, within 4.4e-16. `as_traded(ema(A, 20))` equals the EMA of a series adjusted to that very bar, within 1.1e-16. With the data after bar *k* + 10 replaced by noise, `ema(A, 20) / A` before that bar is bitwise unchanged.
- **The lookahead is real.** On one stock with a 1-for-10 reverse split at bar 250, `adj_close > 5` gives a different answer on 23 of the 250 bars before the split depending on whether the split is in the data yet. The raw rule is true on 227 of them and the naive rule on all 250.
- **The bias can flatter.** The setup: 3,000 declining small caps that reverse-split 1-for-10 under $1, and a one-day rule that buys a 10% gainer priced $2–$20.
  - The naive version (vendor-adjusted prices) took 24,868 trades with a mean next-day return of +0.07%. The correct version (raw prices) took 28,394 trades with a mean of −0.02%.
  - The naive version skips the stocks that later reverse-split, which are the losers, because their earlier prices look too high after adjustment. It does so using information it couldn't have had.
  - 951 of the naive trades are on days the stock really traded under $2. Their mean was −0.56%, at a median adjusted price 10× the traded one, so share counts and per-share costs were off tenfold.
- **The broker.** The 2-for-1 example of §1 and §6.3: −$4,980 for a broker that doesn't know about the split, against +$40 marked-to-market for one that does.

These numbers show the mechanism, not a market estimate.

### 8.2 The bull-flag study with the new type

The study's split handling maps onto this design one for one.

| Today (`study.py`) | With design 0020 |
|---|---|
| `Splits(splits.csv)`, ex-date = New York date of the stamp + 8 h | `actions` with kind `split`, value `num / den`, `effective` from the same rule; the rule moves into the loader |
| `Splits.factor(sym, day)` multiplies Yahoo's adjusted bars back to what traded | `weir.actions.unadjust(bars, actions, as_of=fetch_date)`, once, before Weir |
| `close >= PRICE_MIN`, `close <= PRICE_MAX` on the un-adjusted close | unchanged: `close` is a raw `Price`, and a fixed level is allowed |
| `prev_close` = previous regular close × `factor(day)`, "split-adjusted to today's shares (as a scanner shows it)" | `as_traded(day.last(adjusted(close)))` on the per-symbol panel; `close / prev_close` is then raw / raw |
| volume baseline rescaled by `factor(d) / factor(day)` | `rvol = today's cumulated adjusted(volume) / its 10-session average`: degree 0, so the rescaling is automatic |
| `split_factor` column, kept for the report | not needed in the program; the report reads the actions table |

The naive version is the study without `Splits`. Typed honestly, with Yahoo's bars annotated as `AdjustedPrice`, it no longer compiles: `close >= PRICE_MIN` is W0214 (the second error in §5). Typed as `Price`, which is today's situation, it runs, and the study has already measured what that costs (README, "Splits"; results.txt):

- **5-minute bars.**
  - 134 stock-days and 2 setups pass only because a later reverse split inflated their prices: the stocks traded under $2 that day.
  - 60 stock-days and 1 setup are lost. The lost setup is SXTC on 7 October, shown at $187–$959 against a $20 cap. It was the run's best trade: +$20,043, or 20.3 R, of the run's +$22,837 with no costs. Without it, the run makes +$2,794.
  - So the naive run misses 88% of the correct run's P&L from that one trade alone. It also trades two setups at prices that never traded, with share counts off by the split factor, and so per-share commissions off by the same factor.
- **1-minute bars.** No eligible stock-day comes before a split. The difference there is the volume baseline: 6 stock-days drop out and 20 come in, with no change in setups.

Here the lookahead hurt the naive run, while in §8.1 it flattered. What it never does is leave the result alone.

**Phase 6** reruns the study's logic on the new type in a separate script. It must not edit `case-studies/bull-flag/`, whose files a live shadow run hashes. The rerun must show:

- the correct run's trades equal to the study's, bit for bit;
- the naive run refused at compile time;
- the naive run's P&L when it is forced through as `Price`, including the two extra setups, which results.txt doesn't give.

## 9. Phases

Each phase is a PR that leaves `main` green.

1. **Types and diagnostics, Python engine** (D1–D4, D6, D9, D10): adjustment dimensions, `adjusted`, `as_traded`, the `AdjustedPrice`/`AdjustedVolume` annotations, W0214, W0215, `weir.actions` (the table, `unadjust`, `from_factor`, `events`), the `adjust` kernel in the Python engine on 0023's event input, W0911, and the compile-error, invariance and planted-split tests. Built after 0023 (IR order: 0019, 0021, 0022, 0023, then 0020).
2. **The `adjust` kernel in Rust, and live** (after 0023 is built): IR 18, the guarantee tests with random actions (Rust == Python, batch == live with late actions, causality on the action axis), live pushes through 0023's queue, panels (D8), and snapshots with pending actions.
3. **The broker across splits** (D7): the strategy broker and the portfolio broker, on both engines, bit 1 of 0022's flag word and the `_split` column (bit 4 and `_cash` in phase 4), the replay matcher, and the hand cases.
4. **Dividends in the broker** (`dividends="cash"`).
5. **`BackAdjustedPrice`** for difference-adjusted futures (D5, §4.6).
6. **Validation** (§8.2): the bull-flag rerun in a new script, with the naive bias measured in full.

## 10. Out of scope

- **Mergers, spin-offs, rights issues and stock dividends in another security.** A spin-off changes what the position *is*, not only its scale. A rights issue can be given as a split-like factor by hand.
- **Delisting returns** (CRSP's `dlret`). A delisting still closes at the last raw close (0004).
- **Rolling a futures position** (trading the roll). D5 adjusts the price series. Moving the position into the next contract is an order-layer feature with its own costs.
- **Detecting unannounced splits in raw data** (a gap that looks like 1-for-10 with no action). This could be a later runtime warning. It is a heuristic, so it is not part of the type rules.
- **Tick tables after a split.** A reverse split can move a stock into a different tick regime. The tick is a constant per input (0002 §7).
- **Diagnostic numbering.** By the wave 1 assignment, 0020 owns W0214–W0219 and W0911, and uses W0214, W0215 and W0911 (W0216–W0219 are free for later phases, e.g. `BackAdjustedPrice`).

## 11. Phase 1 as built (LUC-141)

LUC-141 built §9's phase 1 (D1–D4, D6, D9, D10) in the Python reference engine, on design 0023's event input, which is built in Python and in Rust (IR 17). Nothing changed in Rust, the C API or the IR versions: IR 18 stays reserved for this design's phase 2, and `RESERVED_VERSIONS` is untouched. The design predates several merged features (0023's build, 0036's order layer v2, 0039's percent costs); each place where they meet is decided below. What it had to decide, and what it found:

- **Compatibility first.** `tests/adjusted_compat.py` was written and run on main (`f8c1507`) before any change, and run again on main at `471cfc4` when the branch took in design 0039's cost series and 0036's excursions (which reworded W0245 and W0247 and added seven codes, so the fixture is regenerated only from main itself); `tests/fixtures/adjusted_compat.json` holds 1,419 digests: `events_rust_compat`'s 890 (random signals plain, ticked and with time windows, timeframe programs, cross-sectional panels, `margin_compat`'s strategies, design 0019's and 0040's operators, resting entries, random event programs on one instrument and on panels), `trade_management_compat`'s 432 (0016's random strategies, two exit slots, market-on-close rules, capacity, margin, financing, percent costs, brackets with trails and break-evens), the code, message, label and help of 15 compile errors next to the new ones (W0201, W0202, W0203, W0208, W0403, W0405, and two programs that must keep compiling: `close - 5` and `clip(close, 1, 2)`), and the text of all 82 `weir explain` entries. Every one is unchanged on both engines (IR versions, saved texts, `to_text()`, fingerprints, outputs, trades and snapshots); the only new entries are the six new explanations (W0214–W0218, W0911). The bull-flag shadow run's fingerprint is still `8ba095ba62282b60`, and `weir.research` and `case-studies/bull-flag/` are not edited.
- **Routing (D10).** A program becomes an adjusting program only if `adjusted()` or `as_traded()` built a read of the adjust kernel; every other program compiles to exactly the IR it compiled to before. An adjusting program runs on the Python engine: `engine="auto"` picks it, `engine="rust"` raises (naming phase 2), `save()` and `saved_ir()` raise W0501, and `ir.to_text()` raises `ValueError`. Its snapshots name the fingerprint of `ir.provisional_text()`, its declarations and node lines under the placeholder header `weir-ir provisional-0020` (which the fingerprint skips). Phase 2's IR 18 text will differ (a new op rather than an `ev` kind, below), so phase 1's snapshots will then be refused (`WrongProgramError`); phase 1 isn't released. `weir.sweep` refuses an adjusting program with W0501, as it refuses every program with an event input. A signal that adjusts can't be called inside another signal (W0404, as for event inputs).
- **The `actions` input (D4, D6).** The compiler adds an event input named `actions` after the declared ones, with fields `effective` (`Time`), `split` (q, `Ratio`), `cash` (D, `Price`) and `roll` (`Ratio`), per instrument. `backtest(..., actions=table)` takes the user-facing table of §4.2 (converted by `weir.actions.events`) or a table already in the event form (`events()`'s output, or a live `event_log["actions"]`); `live.event("actions", [instrument,] known_at=..., effective=..., split=..., cash=..., roll=...)` pushes one, with the unnamed fields at their defaults (q 1, D 0, roll 1). A program that adjusts and gets no `actions=` raises `KeyError`, saying that an empty table means no events (§6.2).
  - **Visibility: the row's start (`bar` 0).** §4.2 uses 0023's rule `t + bar >= known_at`, which needs a `bar=`; the compiler adds the input without one, and nothing in a program says it. Phase 1 makes an action visible on the first row with `t >= known_at` (0023's `at_open` reading), conservative for any bar length, and the same instant as the due rule `t >= effective`. So an action is due on the first row whose start is at or after both times. An action announced during a bar is seen one row later than 0023's rule would see it; that only matters when it is announced on its own ex-date or later (W0911). The `actions` input is left out of W0222's check that event inputs and timeframes give one `bar`. Declaring the input (`actions: Actions(bar=..., calendar=...)`) to use the row's end is left for a later phase.
  - **A `Time` input.** An adjusting signal needs exactly one `Time` input (W0216), as an event input does (0023 §3.1): the examples of §5 without one don't compile. Strategies have a hidden timestamp only with financing, so a strategy that adjusts declares `t: Time` too.
  - **Midnights.** The `actions` input is declared `real_midnights=True`: an effective date read as the start of its day is a real midnight (design 0023's LUC-134 refusal is for publication times).
  - **Reads on the plain visibility.** An adjusted value is an event read with the plain visibility, so `exit_on_close` reading one is W0106 (an action pushed after the bar opened could be taken at its close). With `bar` 0 the two visibilities are the same instant in a backtest; the refusal is about live pushes during the bar.
  - **The name.** An input named `actions`, or an event input of that name, in a signal that adjusts is W0216.
- **The kernel (§4.2, §6.1).** One new `ev` read kind, `adjust` (`events.ADJUST`, 6, next to 0023's kinds), with the channel in its `n` param, in the order of `events.ADJUST_CHANNELS`: 0 the product of q, 1 the product of roll, 2 the cash D due on the row, 3 the row's **step**, q / roll of the splits and rolls due on the row (1 when none: a raw price jumps by 1 / step there). One class, `engine_py.AdjustState`, is stepped by both schedules (the column schedule's `EventReads` and the row schedule's and live's `EventCursor`), so their bits agree by construction:
  - an action is taken when the cursor takes it (design 0023's queue, cursor, late restamping and event log, unchanged) and kept pending;
  - on each row, after the row's events are taken, the pending actions with `effective <= t` are due. They are folded in order of `effective`, then in the order taken (`e`, then sequence): q and roll multiply into their products and into the row's step (`step · q / roll`), and the cash amounts are added into the row's D, with `*`, `/` and `+` only;
  - **the anchor:** the factors start at 1 on the lane's first row, whose start the kernel keeps. Every action effective at or before it is absorbed, whenever it becomes visible: the data's first row already trades in the shares after it. So `M(first row) = 1` as §4.3 says, and a backtest started later is anchored at its own first row (the invariance tests rely on it). As first built, an action effective before the data but announced after the first row was applied when it became visible, a fake jump (a 2-for-1 split effective 30 days before the data and announced at bar 3 gave +100% at bar 3); review found it, and the rule is now the one above, causal (the first row's start is known when the action is taken) and the same in both schedules;
  - **panels:** each instrument has its own cursor and state (D8), and an action due on a row where its instrument is absent is due on its next present row.
- **The lowering.** `adjusted(close)` is `close · Q / R` (Q the product of q, R the product of roll; `M_split = 1 / Q`, `M_roll = R`), typed `price · adj_split · adj_roll`; `adjusted(volume)` is `volume / Q`, typed `volume / adj_split`. `adjusted(close, dividends=True)` divides further by `M_cash`, the product of each dividend's factor `f = 1 - D / (prev / step)` (`expr.dividend_factor`), computed in the main program as `cumprod(where(f finite and > 0, f, 1))` with `prev = lag(ffill(close), 1)`: the kernel doesn't see the bars, so the instrument's previous raw close is the last non-NaN `close` before the row. It needs an input named `close` of type `Price` (W0216 otherwise). `as_traded(x)` multiplies `x` by `M^k` for each adjustment exponent `k` it carries: whole exponents by repeated `*` and `/` (so a variance's square is two multiplications), others by `pow`.
  - **The share basis.** D is the cash per share trading on its row. With a split (or roll) taking effect on the same row, the previous close is in the old shares, so it is put in the row's shares first: `prev / step`. A 2-for-1 split and a dividend of 1 on one row, after a close of 10, is a factor of `1 - 1 / 5`; as first built it divided D by the old shares' close (`1 - 1 / 10`), a fake 11% loss on the row in this example. `unadjust` and its tests use the same convention.
  - **A dividend that can't be applied.** A dividend at or above the previous close in the row's shares, or on a row with no previous close, has no factor that is finite and positive: it is left out (factor 1), so only the return over its row is off (by the dividend), and the rows after it are exactly those of a run without it. As first built, it made `M_cash` 0 or negative and then infinite and NaN for every later row. It warns **W0218** at runtime (from this design's free W0216–W0219): the backtest once, with the count and the first row; live on each row it happens. Both read the same values, the kernel's D and step (the backtest by stepping `AdjustState` over each lane, `engine_py.adjust_lanes`; live from the stream's kernel after each update) and the previous raw close, through `actions.bad_dividends`, the same float operations as the program, so they name the same rows (tested on random dividends: the rows W0218 counts are exactly those a run without them reproduces).
- **Snapshots (§6.4).** An adjusting program's event cursor writes, after its 0023 state, tag 47 and the kernel's state: the lane's first row start (f64, NaN before it), Q, R, the last row's D and step (f64), then the pending actions (a count, then each action's `effective`, q, D and roll), then the live checks' memory (the last raw close seen and the exposure held into the next row, two f64s; below). A format byte follows the tag, 2 (`ADJUST_STATE_VERSION`): the first build wrote a bool there (0 or 1) and none of these fields, so its snapshots, which have the same fingerprint, are refused with a `WrongProgramError` that names the format and says to take a new one, rather than failing as corrupt partway through (tested). 0023's queue already holds actions pushed but not yet visible. A restored stream continues bit for bit with its pending actions (tested, with a planted bug).
- **The capacity limit (§6.1) is not built.** The Python engine's lists grow, as 0023's Python queue does. The fixed capacity of 8 per lane, `reserve_actions(n)`, and the backtest that checks the same capacity at every row belong with the kernel in Rust, phase 2, where the no-allocation guarantee applies.
- **Types (§4.1).** `units.py` has the four adjustment dimensions; `Type.adjusted`, `Type.vendor`, `Type.adj()` and `Type.unadjusted()` read them. Names: `adjusted price`, `adjusted price (with dividends)`, `adjusted volume`, `adjusted price (as supplied)` and `adjusted volume (as supplied)` (the annotations `AdjustedPrice`, `AdjustedVolume`), `adjusted notional`, and otherwise the unit with its exponents (`price^2[adjusted^2]`, `ratio[adj_cash^-1]`). **`adjusted(close) * adjusted(volume)` is `adjusted notional`, not `notional`**: D1 calls it an ordinary notional, while §4.1 tracks the roll exponent on prices only; phase 1 keeps the type honest (the roll factor doesn't cancel on futures), so a fixed dollar-volume threshold on it is W0214 (use `close * volume`), and its ratio to its own lag is a ratio. `AdjustedPrice(tick=...)` raises W0215 when the annotation is evaluated.
- **W0214 as built.** A literal other than 0, NaN or ±inf next to an adjusted value in any operation where a bare number takes the other side's unit: the six comparisons, `+`, `-`, `%`, `minimum`, `maximum`, `clip`, `fillna`, a `where` branch, and a `scan`'s initial value for an adjusted state. Two sides that must share a unit and differ only in their adjustment, reported ahead of W0201/W0202: a raw price or volume (ticked raw prices included), a different adjustment (dividends or not, a vendor's against a derived one). A product or quotient whose result is only an adjustment: `adjusted(close) / close` (`1 / M`), `adjusted(close, dividends=True) / adjusted(close)`, `adjusted notional / notional`. Any `cs_*` operator on an adjusted value (order-only ones too: a rank across instruments with different scales means nothing). On a vendor's series the message starts "lookahead bias"; on Weir's anchored values it doesn't (§5). One call site reports once, so a function that compares twice doesn't cascade.
- **`weir.ta` on adjusted inputs (§7).** Every `weir.ta` function compiles on adjusted inputs, and each output is an adjusted price of the same adjustment or a ratio, except **`ta.stdev` and `ta.bb`**, which snap deviations within 1e-10 to 0 as Pine's manual does (0019): a fixed level in price, so W0214, with its span at the user's call. `rolling_std` is the scale-free spelling. Changing `ta.stdev` would change existing outputs, so it stays.
- **W0215 as built: the broker arguments that need a traded price.** 0036 §13 and 0039 §6 asked for the list to be decided against what is built now. The rule: any order field whose unit is a price or a volume refuses an adjusted value; a field whose unit is a ratio takes ratios, including ones built from adjusted values, which have no scale.

  | Argument | Phase 1 |
  |---|---|
  | a strategy's `open`, `high`, `low`, `close` inputs; `volume` with `capacity=` | refused |
  | `stop=`, `target=`, `breakeven=` as a price | refused |
  | `limit()`, `stop()`, and both levels of `stop_limit()` (0036 §13) | refused |
  | `trail(distance)` with a distance in price, `trail(activate=)` as a price | refused |
  | `Breakeven(trigger)` as a price, `Breakeven(offset=)` as a price | refused |
  | `from_entry(r)` anywhere it is accepted (stop, target, breakeven, trail distance, activation, offset) | allowed: `r` is a ratio, and `adjusted(low) / adjusted(close) - 1` is one (an adjusted price there is W0405, as any non-ratio) |
  | `risk()` sizing | follows the stop: refused with an adjusted stop, allowed with `as_traded` or `from_entry` |
  | `units`, `notional`, `percent_of_equity`, `contracts` | constants: nothing to refuse |
  | `Costs(...)` amounts, `slippage_pct`, `half_spread_pct` | constants today: nothing to refuse |
  | 0039's slippage and half-spread **series and timetables** (phase 2, not built) | to be refused when built: they are amounts per unit in price |
  | `open_volume=` (capacity) | refused: capacity caps by the shares that traded |
  | `Orders(funding=)` | refused: an amount per unit |
  | `Orders(initial_margin=, maintenance_margin=, borrow=)` | allowed: ratios |
  | `entry=`, `exit=`, `exit_on_close=`, `cancel=` | allowed: decisions, not levels (an `exit_on_close` reading an adjusted value is W0106, above) |
  | `retick`; `AdjustedPrice(tick=...)` | refused |
  | `round_to_tick` | a function on data, outside signals: nothing to refuse |
  | a signal's return value, or its return annotation | refused, ahead of W0403 |
  | `as_traded(x)` of a vendor's series | refused |

  The message names `as_traded(x)` and a ratio (`from_entry`, a return) as the fixes, or for a vendor's series `weir.actions.unadjust`. One builder, `expr.adjusted_misplaced`, writes every W0215 of this kind (order fields, strategy inputs, `retick`, a signal's output), so the wording is the same everywhere; the declared return annotation, `AdjustedPrice(tick=)` and `as_traded` of a vendor's series keep their own messages, as they say something different.
- **W0216** (from this design's free W0216–W0219): `adjusted()` of a ratio, of an adjusted value or of a vendor's series; `dividends=` that isn't a bool, or on a volume; `dividends=True` without a raw `close` input; `as_traded()` of a value with no adjustment; a signal that adjusts with no `Time` input or several; an input named `actions`; `adjusted()` or `as_traded()` outside a signal, strategy or portfolio. W0217 and W0218 are this phase's runtime warnings (below and above); W0219 stays free.
- **W0217: a position or a waiting order held across a split or roll.** The broker's split handling is phase 3. Until then a strategy holding a position when a split or roll takes effect keeps the old share count and levels against the new shares' prices: entry 1 with `stop=as_traded(lag(adjusted(close), 1)) * 0.9` and a 2-for-1 split at bar 4, prices 10 then 5, fills the stop at 5 for a P&L of -500 with nothing said. An order decided before the action's bar and filled on it is in the old shares too: a market entry sized at the close before, a resting limit or stop entry at an old-shares level, a portfolio's rebalance sized at the old close. Phase 1 can't fix the fills, so it warns: whenever the row's step isn't 1 (a split or roll with a factor other than 1; a split and a roll that cancel exactly don't move the price) and the program was exposed at the end of the row before: a position (a strategy's `position`, a portfolio's `units`) or an order waiting for the next bar (a strategy's `next_entry`, which is non-zero for a market entry and for each bar a resting entry rests; a portfolio's `order`, except with `fills="close"`, where the order fills at its own close). Those are outputs of the run, read at the bar's end, so the check is causal and reads the same values in a backtest and live. As first built it covered positions only; review found the orders, and the explanation now says exactly which exposures warn. Decided against: refusing such a backtest (it would refuse every long-only strategy on data with a split), and adjusting the broker now (phase 3's design, with its own tests). The check reads the kernel's step and the run's own position column, the backtest after the run once with the count and the first row, live after each update on each row it happens (`actions.held_across`), so the two name the same bars (tested on random strategies, on panels and with rolls, for a market and a resting entry decided the bar before, and for a portfolio's waiting order; a dividend, or a split with nothing held or waiting, doesn't warn).
- **The live checks after a restore.** The live checks keep the last raw close and the exposure held into the next row. They live in each lane's `AdjustState` (`prev`, `exposed`) and so in its snapshot: as first built they were a separate object that a restore started afresh, so a dividend on the first row after `load_state` warned "no previous close" and a split there on a held position didn't warn. Tested by restarts at random rows on single streams, with the counts compared with the backtest's, and on a panel. Only the live checks write them; the backtest's checks step a fresh kernel over each lane, as a fresh live object would.
- **Only programs that apply dividends check them.** W0218 is about `adjusted(..., dividends=True)`, so the check runs only for a program that reads the kernel's cash channel; as first built, any program with a `close` input warned (plain `adjusted(close)` with a dividend above the close), in a backtest and live. Tested both ways.
- **One validator.** `weir.actions.validate` is the one set of checks an action passes, with one wording: `effective` a time, `split` and `roll` finite and positive, `cash` finite and at least 0 (0 is no dividend, the default of a split's or roll's row). `events()` runs it on a user table after conversion and on a table already in the event form, which must have every field (`known_at`, `effective`, `split`, `cash`, `roll`): a missing one is a `KeyError` from `events()` and so from `backtest(..., actions=)`, with the same message (as first built, `events()` checked such a table with the defaults while the backtest then refused it for the missing column) (as first built, an event-form table was returned unchecked: `split=0` or NaN ran in a backtest while live refused it, and a late announcement gave no W0911), and `live.event("actions", ...)` runs it on each push; `actions.DEFAULTS` is the one defaults dict (q 1, D 0, roll 1). A user table's `value` must still be positive: a dividend of 0 is no action.
- **W0911 as built.** `weir.actions.events` warns once per table with the count and the first row, for actions whose `known_at` (announced) is after `effective`, a table in the event form included (so `backtest(..., actions=)` warns for either form); a live push of such an action warns each time. A late push (after its row was processed) is 0023's W0917, not W0911 (tested).
- **`weir.actions`.**
  - `events(table, tz=None)`: `effective` a timestamp, or a date meaning the start of that local day in `tz` (pre-market bars on the ex-date trade in new shares); `announced` a timestamp, or a date meaning the end of that local day (0023 D2); dates without `tz` are refused, naive times are UTC (or local in `tz` when it is given), numbers are microseconds. A string with no time of day (`"2026-10-26"`) is a date. Kinds `split`, `dividend`, `roll`; values finite and positive; each row is one action, so two equal dividends on one date are both paid (as first built, rows equal as strings were dropped as duplicates, which lost one of them) and a row given twice applies twice; a roll with `method="difference"` refused (phase 5). `known_at` is written as integer microseconds.
  - `unadjust(bars, actions, as_of, prices=, volumes=, tz=)`: only actions effective at or before `as_of` are undone, each on the rows before its effective time, by walking the actions from the latest back (a dividend's factor needs the raw close before its ex-date, which needs the later factors first). Prices are multiplied by a split's q, divided by a roll's ratio and divided by a dividend's factor; volumes are divided by q, and left alone unless named in `volumes=` (Yahoo's intraday volumes are raw). The vendor's close before an ex-date, once the later factors are taken out, is `raw / step - D`, so the raw close is `step · (that + D)`, and the date's factor is `(1 / step) · (1 - D / (raw / step))`, the convention of `adjusted(close, dividends=True)`. As first built, it read that close as the raw one, so a dividend came back short by D (raw closes 100, 101, 102 and a dividend of 2 came back as 100.040, 101.040, 102.041); it is now exact, tested on the repro and on random round trips with splits, dividends and rolls sharing dates, whose vendor series' returns are also `adjusted(close, dividends=True)`'s. Tested against the bull-flag study's `Splits.factor` on SXTC's 1-for-100, SOS's double 1-for-20 (one stamped at midnight UTC) and a 3-for-1 stamped after the New York close.
  - The study's date rule (the New York date of the stamp plus eight hours) is a helper in the tests, used to check `unadjust` against the study; as first built it was a public, undocumented `weir.actions.session_dates`, and the loader that will need it is phase 6's.
  - `from_factor(factor, kind=, close=, rtol=)`: each change of a per-bar factor column (adjusted over raw) is one action at the row with the new value; for dividends it needs the raw close. Only ratios are used.
  - `split_column` (§4.2's broker side) is phase 3's, with the broker.
- **Precision of anchored levels.** After a 1-for-200 reverse split the anchored levels shrink 200-fold, so an operator with a running sum (`rolling_mean`, `rolling_std`, `rolling_var`) carries the rounding of the larger, earlier values into a later window. Degree-0 outputs built on running sums agree within about 1e-8 across anchors and scales on the test data, not 1e-12; outputs whose bits depend on the window alone (lags, `rolling_min`/`max`) agree within 1e-12. The invariance test uses 1e-12 for the second kind and 1e-6 for the first, which a dropped exponent (a factor of `M`, orders of magnitude) still fails.
- **Not built in phase 1** (§9's later phases): the Rust kernel, IR 18 and saved programs (phase 2; Rust == Python is therefore not tested), the broker across splits and `_split` (phase 3), dividends in the broker (phase 4), `BackAdjustedPrice` (phase 5), the bull-flag rerun (phase 6). The coordinator asked for the live, late-action and snapshot tests now; they run on the Python engine, where 0023's live machinery already is.
- **Tests** (`tests/test_adjusted.py`, 77 tests). Compatibility (the fixture). Compile errors, one test per refused use with its code, message, help and span where it has one, and one diagnostic each (no cascade): W0214 for a literal on each side of each comparison and of `+ - minimum maximum`, `clip`, a `where` branch, the span and message of §5, a vendor's series, raw prices and volumes and ticked prices, the adjustment-only products, mixed adjustments, `cs_rank`/`cs_zscore`/`cs_demean`/`cs_top`, a `scan` with a fixed start; W0215 for every order field of the table above, `risk()` sizing, each strategy input, `retick` and a ticked annotation, a signal's return value (single, several, declared, ahead of W0403), `as_traded` of a vendor's series; W0216 for each case. Every row of §4.4 that compiles, 0, NaN and ±inf, and every `weir.ta` function on adjusted inputs. An independent oracle of the kernel built from the table with no engine code, on 120 random tables (splits from 1-for-200 to 10-for-1, dividends, rolls, actions sharing a time, on missing rows, before the first row and after the last, announced before, at and after their effective time), and the lowering of `adjusted`, `adjusted(volume)`, dividends and `as_traded` against a pandas reconstruction, bit for bit. Invariance on random degree-0 programs: prices scaled by a random constant, and the data started later (another anchor). The planted split: on a 1-for-10 reverse split at bar 250 of 500, the naive program on vendor-adjusted data changes its answer before the split depending on whether the split is in the data yet, the honest annotation is W0214, Weir's version is bit for bit the same before the split with or without it, and `unadjust` recovers the raw prices. Causality on the action axis: an action added after a row, moved later, or announced later never changes that row's outputs. Batch == live on random programs: actions pushed on time equal the backtest; with 40% pushed late (W0917) live equals `backtest(live.log, actions=live.event_log["actions"])`; restarting from a snapshot at a random row (with actions pending at the snapshot in most cases) continues bit for bit; a strategy with an `as_traded` stop live against its replay; panels against each instrument alone, and a live panel with late actions against its replay. `weir.actions`: `events` (dates, time zones, duplicates, validation), W0911 (backtest and live, not for a late push), `unadjust` against the study, `from_factor`. **Planted bugs**, each caught: `as_traded` multiplying by `M` once for a variance (the anchor test), an action applied at its effective time though announced later (causality on the announced axis), the pending list left out of a snapshot (the restart test), an action applied as soon as it is visible (the oracle), the anchor dropped (the oracle), due actions folded in the order taken rather than by effective time (the oracle, on a hand case), a dividend's factor against the current close (the pandas reconstruction), W0214's literal check removed and W0215's order check removed (the compile-error tests). After review: W0217 on the repro (backtest and live, the -500 it is about), with rolls, not for a dividend or a flat position, on a panel, and the same count in a backtest and live on random strategies; W0218 on a dividend above and at the previous close, the run equal to one without it, and on random dividends the same rows in a backtest and live; a split and a dividend on one row; an action effective before the data and announced later (backtest, live and replay); event-form tables refused for each bad field as live refuses the push, `cash` 0 accepted by both, W0911 on an event-form table; two equal dividends on a date both paid; `unadjust`'s dividend repro and random round trips. The kernel's oracle and the lowering's pandas reconstruction follow the new anchor, step channel and share basis; each of the new tests fails on the code as first built. After the re-check: W0217 for a market and a resting entry waiting across a split and for a portfolio's waiting order; W0217 and W0218 after a restore on the first row after it, at random rows against the backtest's counts, and on a panel; a first-format snapshot refused by name; W0218 quiet for programs that apply no dividends; an event-form table missing a field refused alike by `events()` and the backtest.

## 12. Phase 2 as built (LUC-142)

LUC-142 built §9's phase 2: the adjust kernel in the Rust engine, IR 18 and saved programs, so a program with adjusted prices runs from Python on either engine (`engine="auto"` picks Rust), and from Rust and C with no Python, bit for bit the same in backtests, live, on panels and across snapshots. The broker across splits stays phase 3, so W0217 stays. What it had to decide, and what it found:

- **Compatibility first.** `tests/adjusted_rust_compat.py` was written and run on main (`c6e67e5`) before any change; `tests/fixtures/adjusted_rust_compat.json` holds 1,465 digests: phase 1's 1,425 (`adjusted_compat.digests()`: programs that don't adjust, on both engines, their errors and explanations) and 40 of adjusting programs as main's Python engine ran them (24 random signals in a backtest and live with actions on time and with 40% late, 8 random panels, and 8 strategies' bars, trades and W0217/W0218 warnings in a backtest and live), on prices and programs whose bits don't depend on the platform (as first recorded, the prices came from `np.exp` and some programs took a `log`, whose last bit differs on Windows, so the fixture failed there; it was recorded again on `c6e67e5` with prices on a 1/64 grid from integer steps and without `log`). After the change every one is the same, the adjusting programs now running in Rust, except the explanation of W0501, which says that adjusted prices save since phase 2. Phase 1's own fixture had one stale entry on main (`events_compat_signal_signal1`, whose NaN output LUC-137 made the positive quiet NaN on both engines after LUC-141 recorded it); LUC-143 recorded that fixture again on main, and this branch takes main's. The bull-flag shadow fingerprint is still `8ba095ba62282b60`; `weir.research` and `case-studies/bull-flag/` are not edited.
- **The IR (§6.1).** IR 18 is the next free number only on paper (main is at IR 23): it was reserved for this design, so it is used. The kernel read is its own op, `adjust 0 2 <input> <channel>`, as §11 foresaw, rather than phase 1's `ev` kind 6: the `actions` input's `event` line has `bar 0.0` (no other input may), and the parser checks that every `adjust` reads an input of the exact shape §11 describes (named `actions`, per instrument, no delay, period or revision, the fields `effective Time time`, `split Ratio`, `cash Price`, `roll Ratio`, no event program). Versions are features, as for every IR since 15: an adjusting program is IR 18 unless it has a feature of IR 19 to 23 (a stop entry, design 0040's operators, percent costs, trade management, cost series), which then names the file; `adjusted(close, dividends=True)` builds its factor with `cumprod`, so a program applying dividends is IR 20. Programs that don't adjust keep their version, text and fingerprint. `save()`, `saved_ir()` and `ir.to_text()` write the text, W0501 no longer refuses it, and `RESERVED_VERSIONS` is empty (`v18_reserved` gives way to the `v18_adjusted` goldens and `v17_adjust_too_early`). Phase 1's snapshots named the fingerprint of a placeholder text with `ev` reads, so both engines refuse them (`WrongProgramError`), as §11 said.
- **The kernel in Rust** (`engine/src/events.rs`, `Adjust`) is `engine_py.AdjustState` operation for operation: it lives in the plain cursor of the `actions` input (on a panel, each lane's own source), takes each event's four fields when the cursor takes it, and on each row, after the row's events, folds the due actions in order of `effective`, then in the order taken (a stable selection, as Python's stable sort), with `*`, `/` and `+` only; actions effective at or before the lane's first row are absorbed. The column schedule steps the same struct over each lane's rows (the batch keeps each action's fields beside the event times). Snapshots write it after the cursor, under tag 47 and format byte 2, byte for byte as Python does (first row, Q, R, D, step, the pending actions, the live checks' last close and exposure), so a snapshot taken in either engine restores in the other, with actions pending, and both write the same bytes at the same row (tested).
- **W0217 and W0218 on the Rust engine.** The checks stay in Python (`actions.watch` on each row, `actions.lane_checks` after a backtest), reading the same values from either engine: the Rust stream exposes the kernel's row (D, step) and takes back the checks' memory (`Stream::adjust_state`, `set_adjust_memo`, hidden from the documentation as the calls Weir's Python package makes, and their C forms), so the memory is in the Rust snapshot as in Python's. Tested: the same warnings row for row from both engines on random strategies, after a restart in the same engine and in the other, and no false W0218 on the first row after a restore.
- **The capacity (§6.1, deferred by §11 to this phase).** Built as the coordinator recommended, with the owner's decision pending: each lane's kernel holds at most 8 actions announced (taken) but not yet effective after a row; an action announced on its own effective row never takes a slot. Live, an update that would leave more is refused before anything changes (`TickError::ActionsFull`; the check walks the queue's prefix the row would take, so it allocates nothing). A backtest checks every row with the same capacity and raises before the program runs, naming the instrument and the row. On the Python engine the check is the pass over each lane that W0217 and W0218 already make, now made before the run; on the Rust engine a program of two `adjust` reads (the row's cash and step) runs in Rust first, gives those checks their channels and refuses the same row, and only then does the Python pass run, to word the refusal exactly as the Python engine does (tested: no Python kernel on an accepted Rust backtest, the same message from both engines). As first built the Python pass ran before every Rust backtest, most of its time on long histories; the change made a 200,000-row strategy backtest about 2.4 times faster. `reserve_actions(n)` sets it: on `Stream` and `PanelStream` in Rust (every lane, and lanes and listings added later), on live objects in Python, and `backtest(..., reserve_actions=n)` (`Program::backtest_events_with_actions` in Rust). It is not state: a restored stream starts again at 8, as for the event queue's room. A capacity of 0 is refused everywhere (`TickError::ActionCapacity` in Rust and C, `ValueError` in Python). The kernel folds a row's due actions by sorting the pending list in place by (due, `effective`, order taken), so a large reservation costs O(n log n) on a row with actions due, and no allocation. The Python engine enforces it too, so the two engines refuse the same rows. With the queue and the kernel reserved, 10,000 rows of actions allocate nothing in Rust (`engine/tests/no_alloc.rs`).
- **An action's fields in Rust.** Python checks each action (`weir.actions.validate`) before it reaches an engine; a Rust or C caller doesn't go through it, so the Rust engine checks the same rules (with `effective` whole microseconds of at most 2^53 in magnitude, as Python's time fields require) on each push to the `actions` input and on each row of a backtest's table (`TickError::ActionValue`, naming the field): a NaN effective time would otherwise stay pending forever.
- **C.** `weir_stream_reserve_actions`, `weir_panel_stream_reserve_actions`, `weir_batch_events_actions`, `weir_panel_batch_long_events_actions`, `weir_stream_adjust_state` and `weir_stream_set_adjust_memo` (and their panel forms), and the tick-error kinds `WEIR_TICK_ACTIONS_FULL` (23) and `WEIR_TICK_ACTION_VALUE` (24); the smoke test runs the golden through a backtest and a restored stream and triggers both kinds.
- **Not built** (later phases): the broker across splits (`_split`, flag bits 1 and 4: an IR 18 file with either is still refused), dividends in the broker, `BackAdjustedPrice`, the bull-flag rerun. `weir.sweep` still refuses programs with event inputs, adjusting ones included.
- **Tests.** `tests/test_adjusted_rust.py`: the compatibility fixture; IR 18's text, versions and fingerprint, and the saved file run in Rust; Rust == Python bit for bit on random programs and random actions (backtests, panels, strategies with their trades and warnings, live with actions on time and late, live panels restarted in the other engine, snapshots with actions pending restored in the other engine, with equal bytes); W0217 and W0218 live on Rust; the capacity in a backtest, on a panel and live in both engines; the goldens. `engine/src/adjust_tests.rs`: a hand case of the kernel, the capacity live, in a backtest and in `warmup`, panels, invalid fields, the parser's checks, and two planted bugs (the pending actions left out of a snapshot, an action applied when it becomes visible), each caught by the goldens. Phase 1's tests keep running the Python engine as the reference (`drive(..., engine="python")`), and its routing test now checks phase 2's.

## 13. Phase 3 as built

Phase 3 built §9's phase 3 (D7, §6.3): the strategy broker (0014) and the portfolio broker (0015) rescale across splits, on both engines, behind bit 1 of design 0022's flag word. Dividends in the broker (bit 4, `_cash`) stay phase 4. Seven questions the design left open went to the owner with a recommendation each, and the owner approved all seven as recommended (17 December 2026); they are marked **(decided)** below.

- **Compatibility first.** `tests/broker_splits_compat.py` was written and run on main (`112b31b`) before any change; `tests/fixtures/broker_splits_compat.json` holds 2,216 digests: phase 2's `adjusted_rust_compat.digests()` (which hold phase 1's), design 0037's `account_rules_compat.digests()` (random strategies with every broker block, sleeves, calendars, and the timeframe signals) and random portfolios with lots and tick grids on panels drawn from integers only, each with its IR version, saved text, fingerprint, both engines' outputs and a live snapshot. Every digest of a program whose broker doesn't split is unchanged. What changes on purpose, listed in `test_broker_splits.Compatibility` and in phase 2's own compatibility test: phase 2's eight adjusting strategies (`adj_strategy_0` to `_7`), which now rescale across splits, so their bars and live outputs change where they held a position across one (five of the eight), their trades gain `split_ratio`, and their W0217 warnings, now for rolls only, change; and W0217's explanation.
- **The IR (§6.1).** Design 0022 gave bit 1 IR 18's slot, so it is IR 18: a program whose only newer feature is a broker or portfolio that splits saves as IR 18, and the flag word is refused below it. Programs without the bit keep their version, text and fingerprint.
- **What sets the bit (decided).** (a) Every strategy and portfolio that uses `adjusted()` gets it: it always receives `actions=`, so D10's "only when split actions are given" holds, and §5's sketch passes `actions=` with no flag. (b) Others opt in with `@strategy(splits=True)` and `@portfolio(splits=True)`; they then need `actions=` or a `_split` column in a backtest, as an adjusting program needs `actions=`, and take `live.event("actions", ...)` live, used only to derive `_split` (the program gets no event input). A variant compiled from the data at backtest time was rejected: the saved IR would depend on the data.
- **`_split` (D7, §4.2).** A hidden input of the broker (the last one, after `_delist` and `_t`), one arg per lane of the portfolio. A data column wins; otherwise `weir.actions.split_column(bars, actions)` (and `split_rows` per lane) derives it from the table's effective times, announced or not: the product of the `q` of the actions effective after the lane's previous present row and at or before this one (an action on a missing bar folds into the next present row), in order of `effective` and then of the table, with `*` only; actions at or before the lane's first row are absorbed, as the adjust kernel's anchor absorbs them, and those after its last row never apply. Python checks every value is finite and above 0; the engines read anything else as 1 (no split), so a NaN never panics on the tick path.
- **Rust and C (decided).** `_split` is an ordinary per-bar input that the caller supplies; only Python derives it (in a backtest from the table, live from the actions pushed). Nothing is new in the C ABI.
- **Live.** An update that leaves `_split` out gets the product of the splits pushed so far and not yet applied that are effective by the bar (`weir.live.LiveSplits`, the same rule as `split_rows`); `live.log` records the value used, so `backtest(live.log)` replays it. A split pushed after its own bar was processed splits on the next update and warns W0917 (0023 D10's rule for a late event): live can't split a bar it has already processed. So `backtest(df, actions=table)` and live agree when each split is pushed before its bar or passed as `_split` on it; a caller who learns of a split only when the exchange applies it should pass `_split`. The pushed actions are kept in Python: a live object restored from a snapshot derives from the actions pushed after the restore (pass `_split` otherwise).
- **The rescale (§6.3), checked against the struct.** Before anything else on the row, a bar with NaN prices included, when `q` isn't 1. The field audit, for every price-valued field added since §6.3 was written:

  | Field | Rescaled | Why |
  |---|---|---|
  | `qty` | `* q` | §6.3 |
  | `avg` | `/ q`, exact | §6.3; on a tick grid a fraction of a tick (below) |
  | `stop`, `target` | `/ q`, re-rounded by direction | §6.3 |
  | `pend_stop`, `pend_target` | `/ q` in modes 1 and 3 only | §6.3; mode 2 (`from_entry`) holds a ratio; a trail's distance in mode 3 rounds up (wider) |
  | `pend_limit` | `/ q` | §6.3; NaN for a market entry, which stays NaN |
  | `pend_trigger` (0036's resting stop entry, IR 19) | `/ q`, re-rounded | a price level (a buy stop rounds up) |
  | `best` (0036 phase 2, IR 22) | `/ q`, re-rounded as the stop | the best price since the fill sets the trailing stop |
  | `floor` (0036 phase 2) | `/ q`, re-rounded as the stop | the breakeven floor is a stop level |
  | `trail_d` (0036 phase 2) | `/ q` in modes 1 and 3 | the trail's decided distance, a price (mode 2 a ratio) |
  | `latched` (0039's cost series, IR 23) | `/ q` for slippage and half spread as prices, re-rounded up as ticks | a cost per unit latched at the close before the split; the percents are ratios |
  | the open reference volume (0021, IR 15) | `* q` on the next fill at the open (`ref_q`, saved with capacity) | latched at the last stepped close, in the old shares; the bar's own volume is already in the new ones |
  | `g_skip` (0022's funding carried over skipped bars) | `/ q` | funding per unit |
  | `cash`, `entry_comm`, `fin`, the cumulative funding, borrow and carry | unchanged | money |
  | margin rates (0022) | unchanged | ratios |
  | 0037's account rules (bit 11, Python only) | nothing to rescale | its state is money, times, counts and flags; its levels are recomputed each bar from the equity |
  | constant costs, timetables, percents (0039) | unchanged | the user's statement per share, or a ratio |
  | `pend`, `pend_exit`, `pinned`, `exiting`, `trail_on`, `age` | unchanged | sides, flags and counts |

  `tests/test_broker_splits.py`'s field list classifies every attribute of a broker with every block (and account rules), and fails when a new one has no decision. The portfolio rescales each present lane's `units` (`* q`), its pending `order` (`* q`) and its `mark` (`/ q`); its `pend_comm` (the commission a pre-trade decision estimated) and counts are unchanged.
- **The average on a tick grid (decided).** It is no level, so it stays exact: after a split it is a fraction of a tick. Money from it is computed in floats there (`(weight * ((px - avg) * p)) / q`, which gives the same bits as the integer form for a whole tick count), `t2p` turns a fractional count into a price the same way, and a level taken from it (a target pinned at the entry, a breakeven floor) goes back on the grid by direction. A portfolio's mark is likewise a fraction of a tick after a split, until the lane's next close; a fill at the mark (`absent="last_close"`) is at its nearest tick.
- **The portfolio (decided).** The `portfolio` line takes design 0022's flag word after the tick pair, which it then always writes (`0 0` off a grid), as the broker does; bit 1 is the only bit a portfolio takes, with no params and one more per-lane arg. With `Weights(lot=)` the units and the pending order are rounded toward zero to the lot after the split, and the units' remainder is paid in cash at the bar's raw open, with no commission or adverse move and not reported as a fill, so the outputs don't change; on a lane with no open on that bar it is paid at the rescaled mark.
- **W0217 (decided).** On a broker or portfolio with bit 1 it warns for rolls only: the check reads the step of the product of the rolls (the kernel's `R` before the row over `R` after it) instead of the row's step, in a backtest and live. Every program that adjusts has the bit, so splits never warn now, and neither does a split announced late (applied by the signal on a later row, by the broker on its bar).
- **`split_ratio` (decided).** Only a broker with bit 1 adds the column to the trade list (and to `open_trade`): the product of the splits after the entry bar up to the exit bar, so `qty * split_ratio` is the quantity that exited; the entry stays in its own prices, and the P&L comes from cash. A capacity broker's trade walk scales the quantity left by the splits between its fills, so a rest carried across a split still closes the trade at 0.
- **The replay matcher learns splits.** `naive_replay_splits` (in the tests), written from §6.3 alone, divides each working order's price by `q` on a split bar; fed the live intents it reproduces the backtest's trade list on random strategies with planted splits, on both engines.
- **Not built** (later phases): dividends in the broker (bit 4, `_cash`, phase 4), `BackAdjustedPrice` (phase 5), the bull-flag rerun (phase 6). Rolling a futures position stays out of scope (§10), hence W0217 for rolls.
- **Tests.** `tests/test_broker_splits.py`: the compatibility fixture; the hand cases (§1's 2-for-1, a split on the entry bar, on the exit bar, on the bar a stop is hit, ticked levels on both sides of a 2-for-1 and a 1-for-4, a 3-for-1 on a cent grid with its fractional average, a resting limit, a `from_entry` stop, a bar without prices, `q = 1` changing nothing); invariance (a split planted on random strategies whose decisions come from data, prices after it divided by `q`: cash, equity and every trade's P&L the same bits for powers of two and within rounding otherwise, `split_ratio` on exactly the trades held across it, and the same for random portfolios); Rust == Python and batch == live on random strategies, ticked ones and portfolios with lots; snapshots restored across a split in either engine (with capacity's pending factor); causality (a later split, or an action effective later and announced earlier, changes nothing before it); live's derived `_split` (pushed before its bar, pushed late, panels and portfolios replayed from `live.log`); the replay matcher; the goldens; the field list. `engine/src/split_tests.rs`: the hand case and six planted bugs (the quantity divided, the active levels or the pending ones left alone, a `from_entry` ratio divided, the split after the open, re-rounding to the nearest), each caught by the hand cases and, but for the ratio, by the `v18_splits` golden. The goldens `v18_splits`, `v18_splits_panel` and `v18_portfolio_splits` (written once by the Python engine from `tests/splits_golden_program.py`) are in the fuzz targets' list, and the C smoke test streams `v18_splits` through a snapshot. Phase 1's and 2's tests of W0217 now use rolls, where they checked the memory a restore keeps, and check that splits don't warn.
