# Getting started with Weir

This guide takes about 15 minutes. You will write a signal, backtest it, run it live, see Weir reject a lookahead bug, and turn the signal into a strategy with orders and statistics. Chapter 9 then does the same on many instruments at once, in another 15 minutes.

Every code block below runs as written, in order, in one Python file or one notebook. The data is synthetic and seeded, so you get the same numbers each time and need no network access.

## 1. Install

Weir needs Python 3.11 or newer. It is published on PyPI as `weir-signals` and imported as `weir`:

```bash
pip install weir-signals                        # brings numpy and pandas with it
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

`stats['ruined']` is None unless the account's equity reached zero or below, which a short with no stop can do: without `margin=` the broker has no margin call or liquidation. Then it names the first such bar, the account counts as ruined there (that bar's return is −100%, and the Sharpe ratio, `halves` and drawdown stop at it), `max_drawdown_pct` is −100, and `stats()` warns W0910. `return_pct` is still the true final equity.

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

## 9. Many instruments

So far every example used one instrument. Weir also runs many instruments at once, as a **panel**. This chapter takes six synthetic stocks through the same steps: a backtest, a signal that compares the stocks with each other, a strategy that trades them, and a live run.

### A panel

A panel is a long DataFrame indexed by (timestamp, instrument), one row per instrument per bar. Here, `CCC` delists after 90 days, `DDD` lists on day 30, and `FFF` trades thinly:

```python
rng = np.random.default_rng(7)
days = pd.bdate_range("2024-01-01", periods=120)
spans = {"AAA": (0, 120), "BBB": (0, 120), "CCC": (0, 90),       # (first day, end) of each stock's rows
         "DDD": (30, 120), "EEE": (0, 120), "FFF": (0, 120)}
sectors = {"AAA": "tech", "BBB": "tech", "CCC": "tech", "DDD": "energy", "EEE": "energy", "FFF": "energy"}
frames = []
for name, (start, end) in spans.items():
    n = end - start
    drift = 0.004 if name == "CCC" else 0.0                         # CCC drifts up a little
    close = 50 * np.exp(np.cumsum(rng.normal(drift, 0.02, n)))
    open_ = np.r_[close[0], close[:-1]]
    frames.append(pd.DataFrame({
        "timestamp": days[start:end],
        "instrument": name,
        "open": open_,
        "high": np.maximum(open_, close) * 1.005,
        "low": np.minimum(open_, close) * 0.995,
        "close": close,
        "volume": rng.lognormal(8 if name == "FFF" else 11, 0.3, n),
        "sector": sectors[name],
    }))
panel = pd.concat(frames).set_index(["timestamp", "instrument"]).sort_index()
print(panel.reset_index().groupby("instrument")["timestamp"].agg(["first", "last", "count"]))
```

```text
                first       last  count
instrument
AAA        2024-01-01 2024-06-14    120
BBB        2024-01-01 2024-06-14    120
CCC        2024-01-01 2024-05-03     90
DDD        2024-02-12 2024-06-14     90
EEE        2024-01-01 2024-06-14    120
FFF        2024-01-01 2024-06-14    120
```

An instrument is **present** at a timestamp when it has a row there. Weir reads listings, delistings and gaps from presence alone: the universe is data, not a list.

The same panel can also be one wide DataFrame per input, timestamps × instruments. In a wide frame, a cell is present where any input has a value, so the missing rows become NaN:

```python
wide = {col: panel[col].unstack("instrument") for col in ["open", "high", "low", "close", "volume"]}
print(wide["close"].iloc[[29, 30, 89, 90]].round(2))
```

```text
instrument    AAA    BBB    CCC    DDD    EEE    FFF
timestamp
2024-02-09  39.00  43.57  46.23    NaN  48.58  51.73
2024-02-12  37.83  43.56  46.34  50.92  48.59  51.28
2024-05-03  37.37  48.03  47.42  58.36  62.91  47.86
2024-05-06  37.35  47.79    NaN  57.65  64.43  47.89
```

Any signal runs on a panel. Each instrument runs on its own rows, with its own state: `lag(close, 1)` is that instrument's previous bar, and `DDD`'s windows start filling on its first day. A signal without `cs_*` operators gives each instrument exactly what it gives on that instrument's own frame:

```python
z_long = mean_rev.backtest(panel)                     # extra columns are ignored, as before
z_wide = mean_rev.backtest(wide)                      # a dict of wide frames
assert z_long.equals(z_wide)

alone = mean_rev.backtest(panel.xs("DDD", level="instrument"))
assert np.array_equal(z_long.xs("DDD", level="instrument"), alone, equal_nan=True)
print(z_long.index.names)
```

```text
['timestamp', 'instrument']
```

### Comparing instruments: the `cs_*` operators

The `cs_*` operators compare instruments with each other at the same timestamp. That set of instruments is the **cross-section**. This signal ranks 20-day momentum, relative to each stock's sector:

```python
from weir import Category, cs_count, cs_demean, cs_rank, cs_zscore, log

@signal
def momentum(close: Price, volume: Volume, sector: Category) -> {"z": Ratio, "rank": Ratio, "n": Ratio}:
    mom = log(close / lag(close, 20))                         # each stock, its own bars
    liquid = rolling_mean(close * volume, 20) > 1_000_000     # traded value: a causal filter
    z = cs_zscore(cs_demean(mom, by=sector, among=liquid), among=liquid)
    return {"z": z, "rank": cs_rank(z), "n": cs_count(z)}

out = momentum.backtest(panel)
print(out.xs(days[60], level="timestamp").round(3))
```

```text
                z  rank    n
instrument
AAA         0.611   3.0  5.0
BBB         0.853   5.0  5.0
CCC        -1.464   1.0  5.0
DDD        -0.614   2.0  5.0
EEE         0.614   4.0  5.0
FFF           NaN   NaN  NaN
```

- **`cs_demean(mom, by=sector)`** subtracts the sector's mean momentum. `by=` takes a `Category` input. Here it holds labels, which Weir numbers for you; each sector is its own cross-section.
- **`cs_zscore`** turns the result into a z-score across the whole market, and **`cs_rank`** ranks it (1 = smallest). `cs_count` says how many stocks were ranked.
- **`among=liquid`** narrows the cross-section. `FFF` trades too little, so it is never in it and gets NaN. `among=` must be causal, like everything else.

An instrument is in a cross-section only where it is present, with a non-NaN value, a non-NaN group, and `among=` true. `CCC` drops out after it delists, and `DDD` joins once its 20-day windows fill.

### Survivorship: keep the delisted instruments

Survivorship bias is lookahead along the instrument axis. A universe chosen today, such as today's index members or the stocks that still trade, leaves out the ones that failed. A backtest on it looks better than it should.

So the data must include the instruments that delisted, and the universe must be chosen inside the signal, with a causal `among=`. Operators that know whether an instrument delists are compile errors (W0107):

```python
from weir import will_delist

try:
    @signal
    def survivors(close: Price) -> Ratio:
        return cs_rank(close, among=~will_delist(close))
except WeirError as e:
    print(e)
```

```text
error[W0107]: lookahead bias: this knows whether the instrument has a next row (survivorship)
 --> universe.py:6:38
  |
6 |         return cs_rank(close, among=~will_delist(close))
  |                                      ^^^^^^^^^^^^^^^^^^ `will_delist` reads the instrument's future
  |
  = help: whether an instrument delists is only known once it has; a universe chosen that way keeps only survivors
          filter with a causal condition instead: `cs_rank(x, among=rolling_count(~isnan(close), 20) == 20)`

weir: signal failed to compile (1 error)
```

`backtest(universe=[...])` is rejected for the same reason. Data that was already filtered to survivors can't be seen at compile time, so a panel backtest warns instead (W0901) when none of 50 or more instruments delists over 3 years or more. Here are 50 stocks over 800 days, none of which delists:

```python
import warnings
from weir import WeirWarning

big = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (800, 50)), axis=0)),
                   index=pd.bdate_range("2020-01-01", periods=800),
                   columns=[f"S{i:02d}" for i in range(50)])

@signal
def ranked(close: Price) -> Ratio:
    return cs_rank(close / lag(close, 20))

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    ranked.backtest(close=big)
print(str(caught[0].message).split(". ")[0])
```

```text
W0901: probably survivor-only data: none of the 50 instruments delists over 3.1 years
```

The full message says what to do: include the instruments that delisted. Once five of them stop trading after day 500 (NaN in a wide frame: absent), the warning goes away:

```python
big.iloc[500:, :5] = np.nan
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    ranked.backtest(close=big)
print("warnings:", len(caught))
```

```text
warnings: 0
```

### A strategy on many instruments

A `@strategy` with `sleeves=n` trades a panel. Each instrument gets its own broker and a fixed **sleeve** of `capital / n`. The **account** is the sum of the sleeves. This strategy holds the two stocks with the strongest 20-day momentum:

```python
from weir import cs_top, percent_of_equity

@strategy(size=percent_of_equity(95), costs=Costs(commission_pct=0.1), capital=60_000, sleeves=6)
def leaders(open: Price, high: Price, low: Price, close: Price) -> Orders:
    top = cs_top(close / lag(close, 20), 2)          # the 2 strongest at this close
    return Orders(entry=where(top, 1.0, 0.0), exit=~top)

res = leaders.backtest(panel)
print(res)
print(res.trades.groupby("instrument")["pnl"].agg(["count", "sum"]).round(2))
```

```text
<weir panel result leaders: 6 instruments, 24 trades, final equity 61,368.50>
            count      sum
instrument
AAA             2  -648.97
BBB             4   383.45
CCC             4  -208.36
DDD             4  -863.03
EEE             5  1205.80
FFF             5  -104.80
```

- **`sleeves=6`** is fixed when the strategy is defined, not read from the panel: the panel's count includes stocks that list later, which a live process can't know. A panel may hold at most `n` instruments. A sleeve no instrument has used yet counts as cash.
- **`res.equity`** is the account per timestamp, and `res.stats()` its statistics. **`res.trades`** has every instrument's trades, with an `instrument` column. **`res["CCC"]`** is one instrument's sleeve: a `Result`, as in chapter 7.
- **Each instrument trades on its own bars.** A sleeve gives exactly what the strategy gives alone on that instrument, with `capital / n`.

When an instrument's last row comes before the panel's end, it has delisted. A position still open on that row is closed at its close, with costs, and the exit reason is `"close"`. This happens whatever the strategy's `exit_on_close` says on that bar, even when the rule is NaN there. `CCC` was a leader on its last day:

```python
columns = ["entry_time", "exit_time", "entry_price", "exit_price", "reason"]
print(res["CCC"].trades[columns].tail(2).round({"entry_price": 2, "exit_price": 2}))
assert res["CCC"].trades["exit_price"].iloc[-1] == panel.loc[(days[89], "CCC"), "close"]
```

```text
  entry_time  exit_time  entry_price  exit_price reason
2 2024-03-15 2024-03-18        47.61       46.52   exit
3 2024-05-02 2024-05-03        45.89       47.42  close
```

To mark delistings yourself, add a boolean `_delist` column, true on an instrument's last bar.

### Live on many instruments

`live(universe=[...])` runs a panel signal live. Each `update(t, rows)` takes one cross-section: a dict of rows for the instruments present at `t`. An instrument left out is absent there and keeps its state. `add` lists a new instrument, and `remove` takes one out after it delists.

A removed instrument keeps its lane: its state stays in memory (it can be `add`-ed back and carry on), its rows stay in `live.log`, and every update does a little work for it. Memory and update time grow with every instrument the live panel has ever listed. For a universe that turns over for months, restart the live panel now and then: a new `live(universe=...)` with the instruments listed now, warmed up with `warmup` on enough recent history to fill its windows.

A `Category` takes whole-number codes live, because live can't number labels over the whole history as a backtest does. The backtest groups by labels as they are (`by=`), but refuses them where a rule compares them with a number, such as `sector == 3`. Map them to codes of your own, and both take them:

```python
codes = {"energy": 0.0, "tech": 1.0}

def row(bar):
    return dict(close=bar.close, volume=bar.volume, sector=codes[bar.sector])

live = momentum.live(universe=["AAA", "BBB", "CCC", "EEE", "FFF"])    # DDD has not listed yet
for day, today in panel.groupby(level="timestamp"):
    today = today.droplevel("timestamp")
    if day == days[30]:
        live.add("DDD")                       # a listing, announced before its first bar
    values = live.update(day, {inst: row(bar) for inst, bar in today.iterrows()})
    if day == days[89]:
        live.remove("CCC")                    # delisted after today's bar

last = out.loc[(days[-1], "EEE")].to_dict()   # the backtest's last row for EEE
assert values["EEE"] == last                  # identical, bit for bit
print({name: round(v, 6) for name, v in values["EEE"].items()})   # {output: value} per instrument
```

```text
{'z': 1.190615, 'rank': 4.0, 'n': 4.0}
```

A real feed sends one tick per instrument, in any order, and some arrive late. The **Assembler** collects ticks into cross-sections. It closes a timestamp by an explicit rule: every expected instrument has reported (`"complete"`), an instrument reports a later timestamp (`"watermark"`), or `deadline` has passed since the timestamp's first tick (`"deadline"`). The deadline reads `clock=`, so a fake clock tests it without sleeping.

A tick for a timestamp that has closed is **late**. It is dropped, so that instrument is absent there, for its own state too, and reported (W0903). Here `BBB`'s tick for day 50 arrives after the 2-second deadline:

```python
class FakeClock:
    """Seconds, moved by hand."""
    now = 0.0

    def __call__(self):
        return self.now

clock = FakeClock()
live = momentum.live(universe=["AAA", "BBB", "CCC", "EEE", "FFF"])
asm = live.assembler(expect="universe", deadline="2s", clock=clock)
steps = []
for i, (day, today) in enumerate(panel.groupby(level="timestamp")):
    today = today.droplevel("timestamp")
    clock.now = 60.0 * i                      # a new day every minute
    if i == 30:
        live.add("DDD")
    for inst, bar in today.iterrows():
        if (i, inst) != (50, "BBB"):          # BBB's day-50 tick is delayed
            steps += asm.push(inst, day, **row(bar))
    if i == 50:
        clock.now += 3                        # 3 seconds pass
        steps += asm.poll()                   # from a timer: the deadline closes day 50
        print(steps[-1].t.date(), steps[-1].reason, "missing:", steps[-1].missing)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            asm.push("BBB", day, **row(today.loc["BBB"]))     # too late
        print(caught[0].message)
    if i == 89:
        live.remove("CCC")
steps += asm.flush()                          # the end of the feed
print(asm)
print(pd.Series([reason for _, reason, _, _ in asm.closes]).value_counts().to_dict())
```

```text
2024-03-11 deadline missing: ['BBB']
W0903: late tick dropped: 'BBB' at Timestamp('2024-03-11 00:00:00') arrived after that timestamp closed, so 'BBB' is absent there (its own state too); see `Assembler.late`
<weir assembler: 120 timestamps closed, 1 late ticks, deadline 2.0>
{'complete': 119, 'deadline': 1}
```

Each step has the closed timestamp `t`, the `reason`, the `values` that `update` returned, and the `late` and `missing` instruments.

**`live.log`** records every cross-section live received: a long frame with one row per present instrument. `backtest(live.log)` reproduces every live value, bit for bit. Because the late tick was dropped, the log is the panel without that one row:

```python
replay = momentum.backtest(live.log)
for step in steps:
    for inst, v in step.values.items():
        assert np.array_equal(list(v.values()), replay.loc[(step.t, inst)].to_numpy(), equal_nan=True)

without = momentum.backtest(panel.drop((days[50], "BBB")))
print(len(panel), "rows in the panel,", len(live.log), "in the log")
print("backtest(live.log) == backtest(panel without the late tick):", replay.reindex(without.index).equals(without))
```

```text
660 rows in the panel, 659 in the log
backtest(live.log) == backtest(panel without the late tick): True
```

Strategies run live the same way. `update` returns a `PanelStep`: `step["AAA"]` is that instrument's `Step`, and `step.equity` is the account. Pass `_delist=True` in an instrument's last bar to close its position at that close; it then leaves the universe:

```python
live = leaders.live(universe=["AAA", "BBB", "CCC", "EEE", "FFF"])
for day, today in panel.groupby(level="timestamp"):
    today = today.droplevel("timestamp")
    if day == days[30]:
        live.add("DDD")
    step = live.update(day, {inst: dict(open=b.open, high=b.high, low=b.low, close=b.close,
                                        _delist=(inst == "CCC" and day == days[89]))
                             for inst, b in today.iterrows()})

print("live account:    ", round(step.equity, 2))
print("backtest account:", round(res.equity.iloc[-1], 2))
assert step.equity == res.equity.iloc[-1]
```

```text
live account:     61368.5
backtest account: 61368.5
```

### Rust and Python give the same bits

Panels run on the Rust engine by default. `engine="python"` runs the Python reference engine instead. The two agree bit for bit, for signals and strategies:

```python
def same_bits(a, b):
    return np.array_equal(np.asarray(a, dtype=np.float64).view(np.uint64),
                          np.asarray(b, dtype=np.float64).view(np.uint64))

ref = momentum.backtest(panel, engine="python")
print("signal:  ", same_bits(ref, out))
ref_res = leaders.backtest(panel, engine="python")
print("strategy:", same_bits(ref_res.equity, res.equity) and ref_res.trades.equals(res.trades))
```

```text
signal:   True
strategy: True
```

[`examples/cross_sectional.py`](../examples/cross_sectional.py) and [`examples/panel_momentum.py`](../examples/panel_momentum.py) do the same on larger panels.

## 10. Where to go next

The [README](../README.md) is the full reference. Useful sections:

- [API](../README.md#api): every operator, grouped by kind.
- [What a mistake looks like](../README.md#what-a-mistake-looks-like): the common error codes and what they catch. `weir explain CODE` explains any code.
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
| `panel_momentum.py` | a top-3 momentum strategy on 12 instruments, with sleeves and delistings |
| `save_and_run.py` | saving a signal and running it from Rust with `weir-run` |
