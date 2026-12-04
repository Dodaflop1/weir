# Design: fixed-point prices, `Price[tick=0.01]` (#2)

Status: **approved** (D1–D9 as recommended). The Python and Rust engines and the ticked broker are implemented. The owner's TradingView check in §4.6 is still open.

## 1. Problem

Every price in Weir is an `f64`. Two things go wrong because of that.

- **Price arithmetic is inexact.** `0.1 + 0.2 != 0.3`, a spread `ask - bid` can come out as `0.009999999999990905`, and a rolling sum of prices drifts. The Neumaier and Welford kernels keep the drift small, but they can't make it zero. The issue asks for exact spreads, P&L and sums.
- **Orders land between ticks.** A level computed from data is rarely a multiple of the tick. Momentum's target, `close + (close - stop) * 1.5`, is half a tick off the grid on about half the bars of ES-style data with a 0.25 tick. The order layer (#14) fills a target at exactly that price. TradingView rounds order prices to the symbol's tick (`syminfo.mintick`), and a real broker rejects or rounds an off-tick order. So Weir's backtest can fill at a price that neither TradingView nor the exchange would ever produce.

The issue's own title, `Price[tick=0.01]`, is not valid Python: a subscript can't take a keyword argument (PEP 637 was rejected), so `def f(close: Price[tick=0.01])` is a `SyntaxError`. D1 picks a spelling. This document still says `Price[tick=0.01]` when it means the idea.

The guarantees must keep holding and stay tested: backtest == live bit for bit, no lookahead, and Rust == Python.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative |
|---|---|---|---|
| D1 | How is the type written? | **`Price(tick=0.01)`**, also accepting a string, `Price(tick="0.01")`. A float tick is read through its shortest `repr` into an exact fraction (`0.01` → 1/100, `0.25` → 1/4, `1/32` → 1/32), so the tick is exact even though `0.01` isn't. A factory can pass a variable: `Price(tick=tick)`. | `Price["0.01"]` or `Price[0.01]`: valid Python, but the bare number doesn't say what it is, and it reads like an index. |
| D2 | What does `Price[tick=0.01]` mean? | **All three things at once.** (a) A **storage type**: the value travels through the engines as an integer count of ticks. (b) A **unit check**: the tick is part of the type, so two tick sizes can't be mixed silently (D4). (c) A **rounding rule** for the one place a non-tick price must become a tick price: the levels of orders (D7). | Only a rounding rule at the order layer, with prices staying floats. That fixes the fills but not the issue's goal of exact arithmetic. |
| D3 | How are tick counts stored? | **Integer tick counts in an `f64`**, as timestamps are (#3 D1). Every integer up to 2^53 is exact, and `+ - min max` and comparisons of such integers are exact in IEEE arithmetic, on every platform, in both engines. 2^53 ticks of 0.01 is 9 × 10^13, so no real price comes close. | Native `i64` columns. It touches every kernel signature and the FFI, the same reason #3 D1 rejected it, and gains nothing below 2^53. |
| D4 | Mixing tick sizes | **Two different ticks in one operation is compile error W0208.** `Price(tick=0.01) + Price(tick=0.05)` doesn't silently rescale. A signal with two ticks is almost always two instruments or a wrong annotation, and Weir is single-instrument for now. The hint names the explicit conversion, `retick(x, 0.01)`, which is exact when the new tick divides the old one; going coarser needs `retick(x, 0.05, rounding="nearest")`. A ticked price next to a plain `Price` (a float, e.g. an `ema`) is fine: the result is a plain `Price` (D5). | Rescale to the finer tick (the gcd) automatically. Convenient, but it hides exactly the mistake the unit system exists to catch. |
| D5 | Which operations stay exact? | **Those whose result is always a whole number of ticks:** `+ -` and unary `-` between equal ticks, `abs`, `* int` (an integer literal), `lag`, `diff`, `minimum`/`maximum`, `clip` with ticked bounds, `where`, `ffill`, `fillna`, `rolling_sum`/`min`/`max`, `cumsum`/`cummax`/`cummin`, comparisons, and `scan` with a ticked state. **Everything else leaves fixed point** and returns a plain float `Price` (or whatever unit it already returns): `/`, `* 1.5`, `rolling_mean`, `ema`, `rolling_std`/`var`, `vwap`, `sqrt`, time windows other than min/max. Leaving is exact too: a tick count *n* becomes `(n * p) / q` for a tick *p/q*, one correctly rounded division, which gives the same `f64` as parsing the decimal price. | Make every operation return a ticked price, rounding the result. Means and EMAs rounded to a tick are wrong signals, not exact ones. |
| D6 | Overflow | **A result outside ±2^53 ticks is NaN, and the run counts it.** `backtest` warns with the first row and the count; `live().overflowed` is the count so far. Only the operations that can grow a value check (`+ - * int`, `rolling_sum`, `cumsum`); the rest can't overflow. NaN keeps backtest == live: both schedules produce the same NaN on the same tick. | Raise an error. A backtest could, but a live update can't usefully raise mid-session, and the two must behave the same. Checked `i64` would need D3's alternative. |
| D7 | Where does rounding happen, and how? | **Only at order levels, each rounded the way price must move to reach it**, as TradingView's broker emulator does (checked on a real chart, §4.6): a level reached by a rise (a buy stop, a sell limit) rounds **up**, one reached by a fall (a buy limit, a sell stop) rounds **down**. The rounded order is harder to trigger, so it fills only where the unrounded one would have. Float noise is snapped first (§4.4), so a level meant to sit on the grid never moves a whole tick. Inputs aren't rounded but validated (D8). Fills need no rounding: the open, the high/low and a rounded level are all on the grid, and slippage must be whole ticks (§4.3). A level that is already ticked (e.g. `stop=lag(low, 5)`) is used as it is. `retick(..., rounding="nearest")` and `round_to_tick` keep nearest, ties up, like Pine's `math.round_to_mintick`: only broker levels round by direction. | (1) Nearest tick, ties up, like `math.round_to_mintick`: this was D7 until the TradingView check showed the broker does not do it (one tick off on the cases in §4.6). (2) Rounding against the trader's price (a long's stop rounded up, its target down). That is a different rule, not this one: it moves a long's stop toward the market, so it triggers *sooner*, where TradingView's rule moves it away, so it triggers *later*. Both disagree with TradingView by a tick on some bars. |
| D8 | Inputs that aren't on the grid | **Rejected, not rounded.** A backtest with an off-grid price raises with the column and row; a live update raises and leaves the state untouched, as `clock.py` does for timestamps. "On the grid" allows for float noise: `x * q / p` within 1e-6 of an integer. `weir.round_to_tick(df, {"close": 0.01})` is the explicit fix, outside the signal. | Round silently. Bad data (a wrong tick annotation, a split-adjusted series, a quote in the wrong currency) would turn into plausible prices. |
| D9 | Existing signals | **Opt-in. A plain `Price` behaves exactly as today**: no conversion, no rounding, no new nodes. Every existing test, and the case study, run unchanged. | Default all prices to some tick. There is no tick that fits every instrument. |

## 3. API sketch

```python
from weir import signal, strategy, Orders, Costs, Price, Volume, Ratio, Bool, contracts, lag, retick, round_to_tick

@signal
def spread_bps(bid: Price(tick=0.01), ask: Price(tick=0.01)) -> Ratio:
    spread = ask - bid                         # exact: a whole number of cents
    mid = (ask + bid) / 2                      # leaves fixed point: a float Price
    return spread / mid * 10_000

def momentum_strategy(tick=0.25, point_value=20.0, rr=1.5):
    P = Price(tick=tick)

    @strategy(size=contracts(1, point_value=point_value),
              costs=Costs(commission_per_unit=2.50, slippage_ticks=1))
    def momentum_trades(open: P, high: P, low: P, close: P) -> Orders:
        stop = lag(low, 5)                     # exact, already on the grid
        target = close + (close - stop) * rr   # * 1.5 leaves fixed point: a float Price
        return Orders(entry=..., stop=stop, target=target, frozen=True)   # target rounded to 0.25
    return momentum_trades

df = round_to_tick(df, {"open": 0.25, "high": 0.25, "low": 0.25, "close": 0.25})   # only if the data is noisy
```

- **Annotations.** `Price(tick=...)` works for inputs, return types, and `scan(..., unit=Price(tick=0.01))`. `explain()` shows the type as `price[tick=0.01]`, and a ticked node's value in ticks next to its unit.
- **Outputs are prices, not tick counts.** A ticked return value or broker column (`entry_price`, `stop`, ...) is converted back with `(n * p) / q`, so users never see tick counts. `step.intents` carries on-grid levels, which a real broker accepts as they are.
- **Literals.** A bare number next to a ticked price takes its unit, as today (`close - 1` is a price). It must be on the grid: `close + 0.003` with a 0.01 tick is W0208, with the hint `close + 0.01`, or `as_float(close) + 0.003` to leave fixed point on purpose. NaN is allowed (`where(c, close, NAN)`).
- **New functions:** `retick(x, tick, rounding=None)`, `as_float(x)` (leave fixed point explicitly), `weir.round_to_tick(data, ticks)` (a Python helper, not a signal operator), and `Costs(slippage_ticks=, half_spread_ticks=)`.

### Errors for mixing tick sizes

```text
error[W0208]: cannot subtract `price[tick=0.05]` and `price[tick=0.01]`
 --> signals/pairs.py:7:12
  |
7 |     gap = fut - spot
  |           ^^^^^^^^^^ left is price[tick=0.05], right is price[tick=0.01]
  |
  = help: convert one side explicitly: `retick(fut, 0.01)` is exact (0.01 divides 0.05)

error[W0208]: `0.003` is not a whole number of ticks of `price[tick=0.01]`
 --> signals/levels.py:5:20
  |
5 |     trigger = close + 0.003
  |                       ^^^^^ 0.3 ticks
  |
  = help: use a multiple of 0.01, or leave fixed point on purpose: `as_float(close) + 0.003`

error[W0405]: `stop` is `price[tick=0.05]` but the strategy's prices are `price[tick=0.25]`
 = help: a strategy's open, high, low, close and levels share one tick; `retick(x, 0.25, rounding="nearest")`
```

W0208 covers `+ -`, comparisons, `minimum`/`maximum`, `where` branches, `scan` state, and the return annotation (a signal declared `-> Price(tick=0.01)` that returns a float `Price` is W0403 (wrong return unit), with the hint `retick(x, 0.01, rounding="nearest")`). A strategy whose `open`, `high`, `low` and `close` have different ticks is W0405, as are `slippage=` values that are not whole ticks when the prices are ticked.

## 4. Engine design

### 4.1 Types

`Type` gains an optional `tick: Fraction | None`, only on kind `num` with dims exactly `price`. It takes part in `__eq__`, so `_binary`'s existing `a.ty != b.ty` check catches mixed ticks, and a small branch before it reports W0208 instead of W0201 and handles ticked-with-plain (widen to plain `Price`, inserting a conversion node). `*` and `/` drop the tick, except `* int` (D5). `rolling_mean` and the other D5 "leaving" operators already compute their output type from the input type; they return the type with the tick removed.

### 4.2 Input conversion, in Python

Like calendar fields (#3 D3), conversion happens in Python, in one function used by both schedules: `backtest` calls it on the whole column, `live().update` on a 1-element array through the same NumPy ufuncs. For a tick *p/q*:

```text
y = (x * q) / p            # two roundings, specified in this order
n = rint(y)                # nearest integer; float noise only
reject unless |y - n| <= 1e-6 * max(1, |n|)
```

`rint` is exact and identical everywhere. The engines receive `n` and never see the float price. NaN stays NaN; ±inf is rejected like any off-grid value.

### 4.3 Kernels and IR

- **No new kernel for most exact operators.** `sub`, `lag`, `min2`, `where`, `rmin`, `cummax` and comparisons on integer-valued `f64`s are already exact. The engines don't need to know a value is ticked.
- **Checked variants for operators that can grow a value:** `iadd`, `isub`, `imul` (by an integer constant), `icumsum`, `irsum`. Each returns NaN when `|result| > 2^53` (D6) and bumps an overflow counter, a new per-program output read by Python. `irsum` is a plain add/subtract ring buffer: integer sums are exact, so it needs neither Neumaier compensation nor the periodic recompute.
- **Conversions:** `t2p p q` (ticks to price, `(n * p) / q`) where a ticked value meets a float, or leaves through `as_float` or an output; `p2t p q mode` for `retick(..., rounding="nearest")`. The broker rounds its levels itself, by direction (§4.4).
- **IR header** goes to `weir-ir 5` for visibility (version 4 was taken by `bars_since` and `rolling_count`, PR #34); unknown ops are already rejected.

None of these call `libm`: they use `+ - * /`, `rint` and `floor`, which IEEE 754 defines exactly. So Rust == Python bit for bit holds by the same argument as for every other kernel, with no exception like the one for `log`/`exp`/`pow`.

### 4.4 The broker

The broker gains two params, `tick_p` and `tick_q` (0 = untyped: today's float behaviour, unchanged). When set:

- **OHLC arrive in ticks.** `avg_price`, `entry_price` and `exit_price` are tick counts internally and converted at the outputs.
- **Levels.** A level mode for "already in ticks" joins the existing "absolute price" and "relative to the fill". A float level (absolute, or `from_entry(r)` computed as `avg_px * (1 + side * r)` with `avg_px = (avg * p) / q`) becomes ticks once, when it is placed, rounded the way price must move to reach it (D7):

  | level | long | short |
  |---|---|---|
  | limit entry | buy limit: down | sell limit: up |
  | protective stop | sell stop: down | buy stop: up |
  | target | sell limit: up | buy limit: down |
  | break-even trigger | reached by a fall: down | reached by a rise: up |

  Trailing levels and `from_entry(r)` levels follow the row of the order they are. The broker has no stop entries; one would round up for a long (a buy stop) and down for a short. A ticked level (mode "already in ticks") is used as it is.

  Float arithmetic can land a level a few ulps off the tick it means: `102.80 * (1 - 0.025)` is `100.22999999999999`, not `100.23`, and flooring it would lose a whole tick. So a level within a small relative distance of a grid point snaps to that point, and only otherwise rounds by direction:

  ```text
  y       = (level * q) / p                        # ticks._scale_scalar: two roundings, in this order
  nearest = floor(y) + (y - floor(y) >= 0.5)
  n       = nearest              if |y - nearest| <= min(|nearest| * 2^-36, 2^-4)
          = ceil(y)  (floor + 1) if the level is reached by a rise
          = floor(y)             if it is reached by a fall
  ```

  The window is relative because the noise is: `2^-36` (about 1.5e-11) is some 2^17 ulps, far more than the few roundings a level goes through, and a real level that close to a tick count can't be told from it in practice. The `2^-4` cap keeps the window well short of half a tick for tick counts beyond 2^32. A level that is exactly 0 snaps to 0. Every step is `+ - * /`, `floor`, `abs` and `min` on `f64`s, so the Rust broker (`TickScale::level_to_ticks`) equals Python (`ticks.level_to_ticks`) bit for bit.

  It is rounded when it is placed, so `frozen=True` levels round at entry and trailing levels each bar. `tv_exit_fill` then compares integers, so ties between a level and the high or low are exact, which matters for which of a stop and a target is hit first.
- **Slippage and spread** are whole ticks: `slippage_ticks`, or `slippage=` that is a multiple of the tick (else W0405). Every fill price is then a tick count.
- **Cash stays a float.** P&L is specified as `gross = ((qty * pv) * (d * p)) / q` with `d = exit - avg` in ticks: `d` is exact, and there is one rounding per multiplication. For whole contracts it is exact whenever the money amount is a representable number. The same order goes into mark-to-market equity. Like today, the order is part of the specification and mirrored in Rust.

### 4.5 How the guarantees survive

| Guarantee | Why it still holds |
|---|---|
| Backtest == live, bit for bit | Conversion is one function for both schedules (§4.2). The new ops are ordinary `step` kernels run by the same two schedules. Overflow is a deterministic NaN, not an exception. |
| No lookahead | No new operator reads another row. Rounding a level uses only that level. |
| Rust == Python | Only `+ - * /`, `rint` and `floor` on integer-valued `f64`s, with the arithmetic order specified (§4.3, §4.4). |
| Existing results | Opt-in (D9): untyped programs compile to exactly the IR they compile to today, and the broker with `tick_p = 0` is the current code path. |

### 4.6 TradingView

TradingView keeps prices as floats and puts the prices of strategy orders on `syminfo.mintick`; `strategy.exit(profit=, loss=)` are already in ticks, and slippage is set in ticks. The first version of D7 assumed the broker rounds to the nearest tick, ties up, like `math.round_to_mintick`. A check on a real chart (LUC-28) showed it does not: it rounds each level so the order is harder to trigger. SPY 1h at tick 0.01, plus one NDX run; fills at the bar's open are excluded, since they don't show the level:

| order | asked | nearest | TradingView filled |
|---|---|---|---|
| buy stop | 718.755 (tie) | 718.76 | 718.76 (up) |
| buy stop | 718.845 (tie) | 718.85 | 718.85 (up) |
| buy stop | 26247.763 | 26247.76 | 26247.77 (up) |
| buy limit | 718.645 (tie) | 718.65 | 718.64 (down) |
| sell limit | 718.843 | 718.84 | 718.85 (up) |
| sell stop | 718.647 | 718.65 | 718.64 (down) |

The three off-tie rows rule out rounding to the nearest tick whatever the tie rule, and the buy limit tie alone rules out ties up; all six fit "up when reached by a rise, down when reached by a fall". D7 and §4.4 now say that. Only broker levels changed: the `p2t` op behind `retick(..., rounding="nearest")` and `round_to_tick` still round to the nearest tick, ties up. These six cases are fixtures in `tests/test_ticked_orders.py`. For Momentum at tick 0.25 with `rr=1.5`, every target is on the grid or exactly on a tie, which both rules round up, so its ticked port's trades did not change.

## 5. Testing

- **Exactness (the issue's acceptance criterion).** Property tests on random ticked programs built only from D5's exact operators: every output, in both engines, equals the same program evaluated with Python integers and `Fraction`s. `rolling_sum` and `cumsum` of tick prices equal the integer sums; `Price(tick=0.1)` inputs 0.1 and 0.2 add to an output exactly equal to `0.3`.
- **The three guarantees, extended.** The random program generator gains ticked inputs (ticks drawn from 0.01, 0.25, 0.05, 1/32 and 5), random ticked literals, and the leaving operators, so mixed ticked/float programs are covered. Backtest == live, causality and Rust == Python must all hold, on the existing 300 programs plus these.
- **Overflow.** Values around ±2^53 for each checked op: NaN in both engines, the same count, and both schedules agreeing.
- **Input conversion.** Decimal strings round-trip (`float(s)` → ticks → price is `float(s)`) for random prices at each tick; off-grid values raise with the row in a backtest and leave the state untouched live; noise of a few ulps is accepted.
- **Diagnostics.** One test per W0208 and W0405 case above, with the span and hint, and that one error never causes a cascade.
- **Broker.** A table of hand cases for level rounding (each order kind on both sides, on and off ties, the TradingView cases of §4.6, float noise next to the grid, negative prices for spreads, `from_entry` on both sides), the existing invariants (every fill on the grid, now checked exactly), the replay matcher on ticked strategies, and Rust == Python on random ticked strategies.
- **Planted bugs,** as for `scan` and the broker: nearest instead of directional rounding of levels, long and short swapped, float noise floored or ceiled instead of snapped, ties to even instead of up in `retick`, rounding a frozen level each bar, an unrounded `from_entry` level, slippage off by one tick, `irsum` without its overflow check, a missing `t2p` on an output. Each must be caught.
- **Case study.** Untyped strategies must produce identical reports (D9). The Momentum simulator gains a `round_levels=` option as an oracle for the ticked port.

## 6. Phases

Each phase is a PR that leaves main green.

1. **Types, diagnostics and the Python reference** (D1–D6, D8, D9): `Price(tick=)`, W0208, input conversion, the exact and checked ops in `engine_py.py`, `retick`, `as_float`, `round_to_tick`, and the exactness property tests.
2. **Rust kernels** for the new ops and the overflow counter; ticked programs join the three guarantee tests.
3. **Broker in ticks** (D7): level rounding, `slippage_ticks`, the Momentum port on ticks against the oracle, and the TradingView check of §4.6 on the owner's machine.

## 7. Out of scope

- **Tick tables that depend on the price** (US stocks below $1, JPX, many crypto venues). The tick is a constant per input in v1.
- **Volume and lot sizes.** `Volume` stays a float; whole-lot sizing is a separate feature.
- **Exact money.** Cash, P&L and commissions stay floats (§4.4).
- **Several instruments in one signal** with their own ticks, beyond the explicit `retick`.
- **Native `i64` columns** (D3).
