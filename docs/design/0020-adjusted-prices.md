# Design: adjusted prices that can't leak later splits and dividends (LUC-81)

Status: **proposed**. Decisions D1–D10 wait for the owner's approval. Nothing here is built.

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
- **Degree ≠ 0** (an adjusted level, an adjusted ATR, an adjusted EMA): the value scales with a factor that depends on future events. Its sign is meaningful, and so is its comparison with another value of the same degree, but its size in dollars is not.

A unit system already tracks exactly this kind of exponent. Weir's units have rational exponents over base dimensions (`price`, `volume`, `time`). Adjustment becomes one more set of base dimensions, so the existing algebra decides what is causal, and the rules come down to one sentence:

> **A quantity whose adjustment exponent is not zero may be combined with quantities of the same type, but never with a fixed number, a raw price, another instrument, the broker, or a signal's output.**

`as_traded(x)` multiplies by *M(t)* at the current bar. It turns an adjusted value back into a level in the shares that trade at *t*, which is how a chart drawn on day *t* shows it. That conversion is causal too, because *M(t)* is known at *t*. A 20-day EMA computed across a split and expressed in today's shares is therefore a legitimate stop level.

The prototype in §8.1 checks this numerically.

## 3. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | The type: `AdjustedPrice` as its own type, or `Price[adjusted=True]`? | **Its own types, `AdjustedPrice` and `AdjustedVolume`, implemented as units with adjustment dimensions** (§2, §4.1). `AdjustedPrice` is `price · adj`, and `AdjustedVolume` is `volume / adj` for splits. Their product is an ordinary `Notional`, as it should be: dollar volume doesn't change in a split. Nothing that takes a `Price` accepts an `AdjustedPrice`. | **`Price(adjusted=True)`**, spelled as in 0002 D1, since `Price[adjusted=True]` is a `SyntaxError`. (a) It reads as a variant of `Price` that can stand in for one, which is exactly the substitution to forbid. (b) A boolean can't express that adjusted volume cancels adjusted price, or that `adjusted / raw` is the future factor itself, so every operator would need special cases. (c) It would allow `Price(tick=0.01, adjusted=True)`, a contradiction: adjusted prices aren't on any grid, and 0002 D8 already rejects split-adjusted series as off-grid input. |
| D2 | What does an adjusted value allow? | **Everything whose result has the same adjustment exponent on both sides, or exponent 0:** `+ -` and comparisons between equal types, `* /` by ratios and literals, `/` between adjusted values (giving a ratio), `lag`, `diff`, every rolling and EMA indicator, `scan` state, `where` with adjusted branches, `minimum`/`maximum`, `log`/`exp` of the resulting ratios, `as_traded`. The literals 0, NaN and ±inf are allowed next to an adjusted value, because they are scale-free: `macd > 0` is fine. | Allowing a list of named "safe" operators. That is fragile, because the next new operator would need a ruling. The unit algebra already gives the answer. |
| D3 | What does an adjusted value refuse? | **New error W0214: an adjusted quantity meets a fixed level.** It covers a literal other than 0, NaN or ±inf (`adj > 5`); a raw price or volume (`adj - close`, where today the error would be W0201/W0202); a different adjustment (`adjusted(c, dividends=True) / adjusted(c)`, which is a future factor); and a `cs_*` operator across instruments (each instrument has its own *M*). **New error W0215: an adjusted quantity where a traded price is needed.** It covers a strategy's `open`/`high`/`low`/`close` inputs, `stop`, `target`, `limit()`, `breakeven`, sizing, `round_to_tick`/`retick`, a ticked annotation, and a signal's return value. Every message names `as_traded(x)` or a ratio as the fix (§5). | Folding the cases into W0201/W0202/W0405. The new codes let `weir explain` teach the lookahead, which these codes don't. The cost is two more codes. |
| D4 | The data model | **Raw prices plus an actions table, from which Weir derives the adjusted view.** Each row of the table is (instrument, effective time, kind, value, optional `announced`), with kinds `split`, `dividend` and `roll` (§4.2). A per-bar cumulative factor column, as CRSP's `cfacpr` or Yahoo's `adjclose / close` give, is accepted and turned into actions. Only its ratios are used, so it doesn't matter what date it is anchored to. `weir.actions.unadjust(bars, actions, as_of=T)` turns vendor-adjusted bars back into raw ones, outside the signal, as `round_to_tick` does for ticks. | **Adjusted prices supplied as-is, only typed.** This is allowed for signals, with the annotation `close: AdjustedPrice` and its own adjustment dimension (§4.1), so all the W0214 checks still apply. It isn't enough on its own, for three reasons. Without factors there is no `as_traded`. The broker still needs raw prices. And a raw column from a second source can disagree with the adjusted one, which is the "two sources" problem the issue wants gone. |
| D5 | Back-adjusted futures | **Ratio back-adjustment fits D1 directly.** A roll is an action with factor `new / old` at the roll, both of which are known then. It adjusts prices and leaves volume alone. **Difference (Panama) back-adjustment** is additive. Ratios of such prices are not causal and can even go negative, while differences are causal. So it gets its own affine type, `BackAdjustedPrice`, in phase 5 (§4.6). Until then, a roll with `method="difference"` is refused. | Treating additive adjustment as multiplicative. That gives the wrong answer for exactly the operations D2 allows, such as returns. |
| D6 | Causal ("known-at") adjustment | **Yes, and it is the only mode.** *M(t)* moves at the first bar at or after `max(effective, announced)`. A backtest therefore sees each event when live trading could have seen it. An action announced after it took effect is applied late and reported by runtime warning **W0911**, with a count and the first instance. In live trading, actions are pushed ahead of time with `live.action(...)` and applied at their bar. An action pushed after its bar has already been processed is refused, because Weir never rewrites state it has already acted on. | Applying each event at its effective date even when it was announced later. That is lookahead hidden in the data. A vendor that "corrects" a split weeks later would give a backtest that live trading can't reproduce. |
| D7 | The broker | **The broker always trades raw prices, and a split rescales the open position at the open of its first bar.** Quantity is multiplied by *q* (new shares per old), and the average price, stop, target, resting limit and break-even trigger are divided by *q*. Ticked levels are re-rounded by direction (0002 D7). Cash and equity don't change. The broker gets the per-bar split ratio as one more argument (§6.3). Dividends credit or debit cash at the ex-date (phase 4, opt-in, off by default to match TradingView, which ignores them). | Leaving the broker alone and telling users to un-adjust. Even fully raw data breaks an open position across a split (§1, third case). |
| D8 | Panels and delistings | **One set of factors per instrument, held in its lane's state** (0004 D2). An event on a bar where the instrument has no row takes effect on its next present row. A delisting is unchanged: the last bar closes the position at the raw close (0004 §10). Events after an instrument's last row are ignored. In live panels, pending actions are held by the assembler per instrument, survive a late (dropped) tick, and are written to `live.log`, so `backtest(live.log)` replays them (§6.4). | Applying actions only to bars that exist on the event day. A gap on the ex-date would lose the factor. |
| D9 | Dividends | **Opt-in, as a separate adjustment dimension:** `adjusted(close, dividends=True)`. A dividend's factor is `1 - D / previous close`, computed in the program from the instrument's own previous raw close, so it is causal and the same in both schedules. Splits-only and total-return prices are different types: dividing one by the other is W0214. | Folding dividends into one "adjusted" type. A total-return price divided by a split-adjusted price is a future dividend factor, and the type system should see that. |
| D10 | Existing programs | **Opt-in, as 0002 D9 did it.** A program that never calls `adjusted()`, annotates `AdjustedPrice`, or receives `actions=` compiles to exactly the IR it compiles to today. The broker change (D7) applies only when split actions are given. | Splitting raw prices automatically whenever a table is around. That would silently change results that are already published. |

## 4. Semantics

### 4.1 Types

`units.py` gains four base dimensions that users never write: `adj_split`, `adj_cash`, `adj_roll` and `adj_vendor`. The exponent of each one is the power of the corresponding future factor that a value scales with.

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

- **`effective`** is a timestamp, or a date that means the start of that trading day in the calendar's time zone (0018's calendars). Pre-market bars on the ex-date trade in new shares, so they get the new factor, as the study's `Splits` rule does.
- **The per-bar factor** is the product over the events whose effective time, or announcement if later (D6), falls in (previous present row, this row]. That gives up to three implicit per-bar inputs, `_split`, `_cash` and `_roll`, each 1.0 when nothing happens. A program receives only the ones it uses, so D10 holds.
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
| `atr(adjusted(high), adjusted(low), adjusted(close), 14) / adjusted(close)` | ratio |
| `macd(adjusted(close)) > 0` | bool (0 is scale-free) |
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

res = pullback.backtest(bars, actions=actions)            # raw bars + one actions table
live = pullback.live(universe=[...])
live.action("SXTC", "split", 0.01, effective="2026-10-26", announced="2026-10-22")
live.update(t, {...})                                      # the split applies on its first bar, and is logged

raw = weir.actions.unadjust(yahoo_bars, actions, as_of="2026-12-06")    # vendor-adjusted -> raw, outside a signal
acts = weir.actions.from_factor(df["adjclose"] / df["close"], kind="split")  # a factor column -> actions
```

### Errors

```text
error[W0214]: lookahead bias: `adjusted price` compared with the fixed level `5`
 --> strategies/smallcaps.py:9:12
  |
9 |     cheap = adjusted(close) > 5
  |             ^^^^^^^^^^^^^^^^^^^ this level is rescaled by every later split
  |
  = help: compare the price that traded: `close > 5`
          or turn the adjusted value into today's shares first: `as_traded(adjusted(close)) > 5`

error[W0214]: lookahead bias: `adjusted price (as supplied)` compared with the fixed level `2.0`
 --> case-studies/naive.py:6:32
  |
6 |     ok = window & (close >= PRICE_MIN) & ...
  |                    ^^^^^^^^^^^^^^^^^^ on that day the stock never traded at this adjusted price
  |
  = help: load raw prices and an actions table (`weir.actions.unadjust`), then compare the raw `close`

error[W0214]: `cs_rank` of `adjusted price` compares instruments with different adjustments
 = help: rank a ratio, e.g. `cs_rank(adjusted(close) / lag(adjusted(close), 252))`

error[W0214]: cannot divide `adjusted price (with dividends)` by `adjusted price`: the result is a future dividend factor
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

`weir explain W0214` gives the SXTC example and the rule from §2. W0215's long form lists every broker argument.

## 6. Engine plan

### 6.1 Compiler

- **`units.py`.** Add the four base dimensions. In `Type.name`, a non-zero adjustment exponent is shown with the names in §4.1, falling back to `price[adjusted^k]`.
- **`expr.py`.**
  - `_literal_type` reports W0214 for a literal next to a type with an adjustment exponent, unless the literal is 0, NaN or ±inf.
  - `_binary` reports W0214, ahead of W0201/W0202, when two types differ only in their adjustment exponents.
  - `cs_*` operators check for exponent 0.
  - The strategy and order checks (`orders.py`), output checking and `retick` raise W0215.
- **Lowering.** `adjusted(x)` lowers to `div(x, M)`, `adjusted(volume)` to `mul(v, M_split)`, and `as_traded(x)` to `mul` by the required powers of *M*. Each *M* is `scan(1.0, m * f)` over its implicit factor input. So signals need **no new op and no new IR version**: `div`, `mul`, `scan` and a dividend factor `1 - D / lag(close, 1)` all exist on both engines. Folding the product in time order is part of the specification, so Rust == Python by the same argument as every other `mul`.
- **`diagnostics.py`.** Add W0214, W0215 and W0911 to `EXPLANATIONS`, and rows to the README table.

### 6.2 Inputs

`weir.actions` is new and holds `unadjust`, `from_factor` and the per-bar factor builder. The builder is one function used by both schedules, like ticks (0002 §4.2):

- **Backtest:** it runs over whole columns, per lane.
- **Live:** it runs per update, from the actions pushed so far.

`backtest(..., actions=)` builds `_split`, `_cash` and `_roll`. A program that uses `adjusted()` but is given no actions raises before running: "this signal adjusts prices: pass `actions=` (an empty table if there are no events)". An empty table means the data has no events, which is a claim the user has to make explicitly.

### 6.3 The broker (phase 3)

The broker gets one more argument, `_split`, the ratio *q* of new shares to old on this bar, which is 1.0 on most bars. When *q* ≠ 1, before anything else on the bar:

```text
qty   *= q                 # 1,000 shares, 2-for-1  ->  2,000
avg   /= q                 # $10.00                 ->  $5.00
stop, target, limit, breakeven /= q                  # $9.50 -> $4.75; ticked: re-rounded by direction (0002 D7)
cash, equity unchanged     # 2,000 x $5.02 = $10,040 marked at the open, against $10,000 paid
```

The bar then proceeds as usual: fills at the open, stops, targets.

- **Fills and commissions.** Fills report what traded. `commission_per_unit` is charged on the real shares at each fill.
- **Trades.** A trade that spans a split gets a `split_ratio` column (the product of *q*). The entry is reported in the entry's own prices, and P&L comes from cash, so `entry_qty · split_ratio = exit_qty`.
- **Fractional shares.** The strategy broker's quantity is already a float, so it scales exactly. The portfolio broker's `Weights(lot=)` rounds toward zero after a reverse split, with the remainder paid in cash at the open (cash in lieu).
- **Versions and engines.** This is a new broker argument, so the broker becomes a new IR version, the next free one when phase 3 lands (IR 13 is the latest today). Programs without `_split` keep their version and fingerprint (0006 D2). The Rust and Python brokers change together, and the work is a few multiplications on fixed-size state, so the no-allocation and no-panic guarantees are unaffected.
- **Dividends** (phase 4, opt-in: `@strategy(dividends="cash")`). At the ex-date open, cash changes by `D · qty`, credited on a long and debited on a short. Levels are not moved.

### 6.4 Live and panels

- **Single instrument.** `live.action(...)` queues actions. Each `update` folds the due ones into `_split`, `_cash` and `_roll` for its bar. An action whose bar has already passed raises and leaves the state untouched (D6). The live log records the factors, so a replay reproduces them.
- **Panels.** The panel builder folds each lane's events into its next present row (D8). The assembler keeps pending actions per instrument, and a tick dropped as late (W0903) doesn't consume them.
- **Snapshots.** *M* is ordinary scan state, so snapshots carry it with no format change. Pending actions not yet applied live in the Python wrapper and are saved next to the state, in the way 0004's `Assembler` handles its own bookkeeping.

## 7. Testing

- **Compile errors.** One test per refused use, with its span, message and hint, and a check that one error doesn't cascade. The refused uses are:
  - W0214: a literal on each side of each comparison and of `+ - min max clip`; a `where` branch; a raw price; a raw volume; a mixed adjustment (dividends vs not, vendor vs derived); `cs_rank`/`cs_zscore`/`cs_demean`/`cs_top` of a level; `scan` with a literal initial value of 5 for an adjusted state.
  - W0215: each strategy input, `stop`, `target`, `limit`, `breakeven`, sizing, `round_to_tick`, `retick`, a ticked annotation, a signal's return value, and `as_traded` on a vendor-adjusted value.
  - Positive cases: 0, NaN and ±inf literals compile, and every row of §4.4 marked as compiling does.
- **A planted split shows the naive version's lookahead.** A synthetic stock gets a 1-for-10 reverse split planted at bar *k*. The naive program (vendor-adjusted data typed as `Price`, `close > 5`) fails Weir's own causality test: replacing the data after *k* by data without the split changes outputs before *k*, on 23 of 250 bars in the prototype (§8.1). The same program typed as `AdjustedPrice` doesn't compile (W0214). The correct program (raw `close > 5`, or degree-0 adjusted rules) passes the causality test bit for bit.
- **The causality test gains a second axis.** For random programs with random actions, moving or adding an action at a time after *t* must leave every output at or before *t* unchanged. So must changing `announced` to a later time after *t*.
- **Invariance (the heart of §2).** On random programs whose outputs have degree 0, multiplying all raw prices by a random constant, or anchoring the factor column at a different date, leaves outputs equal within 1e-12. They are not bitwise equal, because the roundings differ. A planted bug that drops an exponent (`as_traded` multiplying by *M* once instead of squared for a variance) must be caught.
- **Rust == Python and batch == live.** The random program generator draws `adjusted`, `as_traded` and random actions (splits from 1-for-200 to 10-for-1, dividends, rolls, events on missing bars, two events on one bar). Rust == Python and backtest == per-tick live with `live.action` must hold bit for bit, on single instruments, panels and live panels with late ticks.
- **Broker.** Hand cases: a split on the entry bar, an exit bar, the bar a stop is hit, a reverse split with ticked levels on both sides of a tie, and a split while a limit rests. The replay matcher learns splits. Equity continuity across every split is checked on random strategies. Planted bugs: levels not rescaled, quantity divided instead of multiplied, the split applied after the open fill, re-rounding to nearest instead of by direction.
- **Data checks.** W0911 fires for an action announced late and is quiet otherwise. `unadjust` matches the study's `Splits.factor` on its recorded splits, including the date rule for midnight-UTC stamps and SOS's double split.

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

1. **Types and diagnostics, Python engine** (D1–D4, D6, D9, D10): adjustment dimensions, `adjusted`, `as_traded`, the `AdjustedPrice`/`AdjustedVolume` annotations, W0214, W0215, `weir.actions` (the table, `unadjust`, `from_factor`, the factor builder, W0911), and the compile-error, invariance and planted-split tests.
2. **Both engines and live**: the guarantee tests with random actions (Rust == Python, batch == live, causality on the action axis), `live.action`, panel folding (D8), the assembler, and the snapshot of pending actions. There should be no Rust change, since the lowering uses existing ops; the phase confirms that.
3. **The broker across splits** (D7): the strategy broker and the portfolio broker, on both engines, a new IR version, the replay matcher, and the hand cases.
4. **Dividends in the broker** (`dividends="cash"`).
5. **`BackAdjustedPrice`** for difference-adjusted futures (D5, §4.6).
6. **Validation** (§8.2): the bull-flag rerun in a new script, with the naive bias measured in full.

## 10. Out of scope

- **Mergers, spin-offs, rights issues and stock dividends in another security.** A spin-off changes what the position *is*, not only its scale. A rights issue can be given as a split-like factor by hand.
- **Delisting returns** (CRSP's `dlret`). A delisting still closes at the last raw close (0004).
- **Rolling a futures position** (trading the roll). D5 adjusts the price series. Moving the position into the next contract is an order-layer feature with its own costs.
- **Detecting unannounced splits in raw data** (a gap that looks like 1-for-10 with no action). This could be a later runtime warning. It is a heuristic, so it is not part of the type rules.
- **Tick tables after a split.** A reverse split can move a stock into a different tick regime. The tick is a constant per input (0002 §7).
- **Diagnostic numbering.** W0214, W0215 and W0911 are the next free codes on `main` today. Designs 0019 and 0021–0023 are being written at the same time; if one of them claims these numbers first, this doc renumbers.
