# Getting started with Weir

This guide takes about 15 minutes. You will write a signal, backtest it, run it live, see Weir reject a lookahead bug, and turn the signal into a strategy with orders and statistics.

Every code block below runs as written, in order, in one Python file or one notebook. The data is synthetic and seeded, so you get the same numbers each time and need no network access.

## 1. Install

Weir needs Python 3.11 or newer. It is published on PyPI as `weir-signals` and imported as `weir`:

```bash
pip install weir-signals pandas
python -c "import weir; print(weir.engine())"   # "rust": the bundled engine loaded
```

`pip install weir` installs an unrelated project, not this one.

## 2. Some data

Make two years of daily bars from a random walk. A random walk has no predictable moves, so no strategy should find a real edge on it. That makes it a good test: a backtest that looks great on this data has a bug.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 500
close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
open_ = np.r_[close[0], close[:-1]]                     # each bar opens at the previous close
bars = pd.DataFrame(
    {
        "open": open_,
        "high": np.maximum(open_, close) * (1 + rng.uniform(0, 0.005, n)),
        "low": np.minimum(open_, close) * (1 - rng.uniform(0, 0.005, n)),
        "close": close,
        "volume": rng.lognormal(10, 0.5, n),
    },
    index=pd.bdate_range("2023-01-02", periods=n),
)
print(bars.tail(3).round(2))
```

## 3. Your first signal

A signal is a Python function decorated with `@signal`. Each input is annotated with its **unit**: `Price`, `Volume` or `Ratio` (a plain number, such as a return or a z-score). The return annotation is the unit of the result.

```python
from weir import Price, Ratio, Volume, ema, rolling_mean, rolling_std, signal

@signal
def mean_rev(close: Price, volume: Volume) -> Ratio:
    z = (close - ema(close, 20)) / rolling_std(close, 20)   # price / price = ratio
    return z.where(volume > rolling_mean(volume, 50))       # only on above-average volume

print(mean_rev)
```

Weir runs the function body **once**, when the decorator runs, to build and check an expression graph. The function never sees data. That is why every mistake is reported before any data is touched.

Units are checked as the graph is built. `close - ema(close, 20)` is a price, a price divided by a price is a ratio, and `volume > rolling_mean(volume, 50)` compares a volume with a volume. Adding a price to a volume, or comparing them, is a compile error.

`mean_rev.explain()` prints the compiled program, with the unit of every step and the size of the live state:

```python
print(mean_rev.explain())
```

## 4. Backtest it

`backtest` runs the signal over the whole history at once. Inputs are matched to DataFrame columns by name, and extra columns are ignored:

```python
z = mean_rev.backtest(bars)     # a pandas Series with the same index as `bars`
print(z.describe().round(3))
```

The first values are NaN. A 20-bar window has no value until it holds 20 bars, and the volume filter needs 50. These rules match pandas (`rolling(n)`, `ewm(span=n, adjust=False)`).

You can also pass columns as keyword arguments, as numpy arrays or pandas Series:

```python
z2 = mean_rev.backtest(close=bars["close"].to_numpy(), volume=bars["volume"].to_numpy())
assert np.array_equal(z.to_numpy(), z2, equal_nan=True)
```

## 5. Run it live

In live trading, data arrives one tick (or bar) at a time. `live()` creates a stream that keeps the signal's state, and `update()` feeds it one tick and returns that tick's value. Each update does a fixed amount of work, however long the history.

```python
live = mean_rev.live()
values = [live.update(close=row.close, volume=row.volume) for row in bars.itertuples()]

print("last backtest value:", z.iloc[-1])
print("last live value:    ", values[-1])
assert np.array_equal(z.to_numpy(), np.array(values), equal_nan=True)   # identical, bit for bit
```

The backtest and the live stream run the same compiled kernels, so they agree on every value, not only approximately.

To start a live stream with full windows, feed it recent history first with `warmup`, then call `update` for each new tick:

```python
live = mean_rev.live()
live.warmup(bars.iloc[:-1])                                   # every bar but the last
last = bars.iloc[-1]
value = live.update(close=last.close, volume=last.volume)
assert value == values[-1]
```

## 6. A lookahead bug, caught at compile time

Lookahead bias means using data you would not have had at the time. In pandas it is easy to write by accident: `shift(-1)`, a centred window, or dividing by the mean of the whole column. pandas runs all of them, and the backtest looks better than it should.

In Weir there is no operator that reads the future, and the ones that would are compile errors. Here is a signal that peeks at tomorrow's close:

```python
from weir import WeirError, lag

try:
    @signal
    def next_return(close: Price) -> Ratio:
        return lag(close, -1) / close - 1      # tomorrow's close: the future
except WeirError as e:
    print(e)
```

The decorator raises `WeirError`, and no signal is created. The message looks like this (the path and line number are those of your file):

```text
error[W0101]: lookahead bias: this reads data from the future
 --> peek.py:6:16
  |
6 |         return lag(close, -1) / close - 1      # tomorrow's close: the future
  |                ^^^^^^^^^^^^^^ value from 1 tick in the future
  |
  = help: use a positive lag for past data, e.g. `lag(x, 1)`
          to judge a signal against future returns, do it outside the signal: `weir.research.forward_returns(prices, k)`

weir: signal failed to compile (1 error)
```

How to read it:

- **`error[W0101]`** is the error code, followed by a one-line summary.
- **`-->`** gives the file, line and column of the mistake.
- The **`^^^`** marks underline the exact expression, with a note on what is wrong with it.
- **`help:`** suggests a fix. Here: use `lag(close, 1)` for yesterday's close. To measure how well a signal predicts future returns, compute those returns outside the signal, for example with `weir.research.forward_returns`.

If a signal has several mistakes, Weir reports them all at once. `e.codes` lists the codes, and `weir.explain_error` (or `weir explain W0101` in a shell) gives a longer explanation of any code:

```python
import weir

print(weir.explain_error("W0101"))
```

Unit mistakes are reported the same way. Run `python examples/mistakes.py` from a checkout to see five different errors in one report.

## 7. From a signal to a strategy

A `@strategy` is a signal that returns `Orders` instead of a series. Weir simulates the broker too, so the trades, not only the signal, are the same in a backtest and live.

This strategy follows the trend of two moving averages. It is long when the fast average is above the slow one and short otherwise, and it exits a trade that moves 3% against it:

```python
from weir import Costs, Orders, from_entry, notional, strategy, where

@strategy(size=notional(10_000), costs=Costs(commission_pct=0.05), capital=10_000)
def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
    fast, slow = ema(close, 10), ema(close, 50)
    return Orders(
        entry=where(fast > slow, 1.0, -1.0),   # +1 = long, -1 = short
        when_in_position="reverse",            # a new opposite entry reverses the position
        stop=from_entry(-0.03),                # exit 3% against the entry price
    )

result = trend.backtest(bars)
print(result)
columns = ["entry_time", "exit_time", "side", "entry_price", "exit_price", "reason", "pnl"]
print(result.trades[columns].head().round({"entry_price": 2, "exit_price": 2, "pnl": 2}))
```

- **`size=`** is how much to trade per entry: here $10,000 of notional. `units`, `contracts`, `percent_of_equity` and `risk` are the other choices.
- **`costs=`** sets commission and slippage. `capital=` is the starting equity.
- **Fills** follow TradingView's broker rules. Orders are read at a bar's close, and market orders fill at the next bar's open.

`result.bars` holds every broker column per bar (position, equity, stop level and so on), `result.equity` the equity curve, and `result.trades` the closed trades.

`stats()` summarises the backtest:

```python
stats = result.stats()
print(f"Sharpe ratio:  {stats['sharpe']:.2f}  (95% interval {stats['sharpe_lo']:.2f} to {stats['sharpe_hi']:.2f})")
print(f"return:        {stats['return_pct']:.1f}%")
print(f"max drawdown:  {stats['max_drawdown_pct']:.1f}%")
print(f"trades:        {stats['trades']}, {stats['win_rate_pct']:.0f}% winners, profit factor {stats['profit_factor']:.2f}")
print(f"Sharpe by half: {stats['halves'][0]:.2f}, {stats['halves'][1]:.2f}")
```

Read the Sharpe ratio together with its interval. On two years of daily data the interval is wide, and here it contains zero: there is no evidence of an edge, which is the truth for a random walk. `halves` gives the Sharpe ratio of the first and second half of the sample; a strategy that worked only once shows a large gap between them.

Live, `update()` returns a step with the orders to have working at the broker from the next bar:

```python
live = trend.live()
for row in bars.itertuples():
    step = live.update(open=row.open, high=row.high, low=row.low, close=row.close)

print("position:", round(step["position"], 2))
print("orders for the next bar:", step.intents)
```

## 8. Ticked prices

Exchanges and brokers quote prices on a grid of **ticks**: for most US stocks the tick is $0.01, for an E-mini S&P future it is 0.25. A stop at 101.2345 can't be placed; the broker needs 101.23 or 101.24.

Annotate prices with their tick size to match the broker's grid:

```python
CENT = Price(tick=0.01)

@strategy(size=notional(10_000), costs=Costs(commission_pct=0.05), capital=10_000)
def trend_ticked(open: CENT, high: CENT, low: CENT, close: CENT) -> Orders:
    fast, slow = ema(close, 10), ema(close, 50)
    return Orders(entry=where(fast > slow, 1.0, -1.0), when_in_position="reverse",
                  stop=from_entry(-0.03))

ticked = bars.round(2)                       # real quotes are already on the grid
stops = trend_ticked.backtest(ticked).trades.query("reason == 'stop'")
print(stops[["side", "entry_price", "exit_price"]].head(3))
```

```text
   side  entry_price  exit_price
3     1        94.15       91.32
5    -1        91.03       93.77
7     1        95.77       92.89
```

What changes:

- **Order levels are placed on the grid**, the way TradingView's broker does it. A level reached by a fall (a sell stop, a buy limit) rounds down; one reached by a rise (a buy stop, a sell limit) rounds up. Above, the long trade bought at 94.15 has its 3% stop at 91.3255, which rounds down to 91.32. The short trade sold at 91.03 has its stop at 93.7609, which rounds up to 93.77. Rounding this way means the order fills only where the unrounded one would have.
- **Inputs must be on the grid.** A price such as 100.305 with `tick=0.01` is rejected with a `ValueError` that names the input and the row, instead of being rounded silently:

```python
try:
    trend_ticked.backtest(bars)              # unrounded prices
except ValueError as e:
    print(e)
```

- **Prices are stored as whole numbers of ticks**, so additions, subtractions and comparisons of ticked prices are exact. Mixing two different tick sizes is a compile error (W0208).

Use ticked prices when your orders must match what a real broker would accept and fill. For research signals that only compute ratios, a plain `Price` is enough.

## 9. Where to go next

The [README](../README.md) is the full reference. Useful sections:

- [API](../README.md#api): every operator, grouped by kind.
- [What a mistake looks like](../README.md#what-a-mistake-looks-like): every error code and what it catches.
- [Timestamps and calendar rules](../README.md#timestamps-and-calendar-rules) and [time windows](../README.md#time-windows) such as `rolling_mean(x, "5min")`.
- [Recursive state: `scan`](../README.md#recursive-state-scan) for latches, trailing stops and counters.
- [Many instruments](../README.md#many-instruments-panels-and-cross-sections): panels and the `cs_*` operators.
- [Strategies](../README.md#strategies-orders-fills-and-costs): limit entries, market-on-close exits, break-even and sizing.
- [Command line](../README.md#command-line): `weir check` fails a CI build when a signal reads the future.

Running a compiled signal from a Rust program, with no Python: [docs/rust.md](rust.md).

Why Weir works the way it does: the design documents in [docs/design/](design/), for example [fixed-point prices](design/0002-fixed-point-prices.md), [timestamps](design/0003-timestamps.md), [cross-sections](design/0004-cross-sectional.md), the [Rust API](design/0006-rust-api.md) and the [order layer](design/0014-order-layer.md).

Runnable examples, in [`examples/`](../examples/):

| Script | What it shows |
|---|---|
| `quickstart.py` | one signal, backtest and live, with identical results |
| `mistakes.py` | five common research bugs, all reported at once |
| `demo.py` | the README's comparison with pandas: lookahead, backtest vs live, speed |
| `cross_sectional.py` | ranking 40 stocks within sectors, with a liquidity filter, listings and delistings |
| `save_and_run.py` | saving a signal and running it from Rust with `weir-run` |
