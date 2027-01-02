# Importing a Pine Script strategy

`weir import-pine` reads a TradingView strategy written in Pine Script and writes the same strategy as a Weir file. From then on it is an ordinary Weir strategy: you can read it, change it, backtest it, sweep its inputs and run it live.

```bash
weir import-pine my_strategy.pine            # writes my_strategy.py
weir import-pine my_strategy.pine --check    # only says what would translate
weir import-pine -                           # paste the script, then Ctrl-D
```

Copy the script's source from TradingView's Pine Editor and save it in a file. The importer downloads nothing, and it never runs the script. It reads Pine v5 and v6; convert an older script in the Pine Editor first.

**What it can't translate faithfully, it refuses.** A translation that is almost right would trade differently and never say so. So the importer names the line and the reason, and writes no file:

```text
error[P0110]: `ta.sma` runs only on some bars
 --> trend.pine:5:37
  |
5 | if trending and ta.crossover(close, ta.sma(close, 20))
  |                                     ^^^^^^^^^^^^^^^^^ on the right of `and`, which v6 runs only when it needs it, at line 5
  |
  = help: move the call to its own line above (`x = ta.crossover(...)`), as Pine's compiler also recommends; that changes what the script computes on TradingView too

weir: import refused (1 error). 1 of 2 statements that reach an order translate; 0 display statements dropped.
```

`weir explain P0110` says more about a code, and so does its [page](../reference/diagnostics/index.md).

## What you get

A file with a `make()` function. The script's `input.*` values are its arguments, so `weir.sweep(make, ...)` works at once:

```text
def make(fastLen=20, slowLen=50, riskAtr=2.0):
    @strategy(size=SIZE, costs=COSTS, capital=CAPITAL)
    def armed_crossover(open: Price, high: Price, low: Price, close: Price) -> Orders:
        fast = ta.ema(close, fastLen)  # pine:9
        ...
    return armed_crossover
```

- **The names are the script's own**, and each line says which line of the script it comes from. A name that Python or Weir already uses gets a `_` at the end.
- **Plots, labels, tables and alerts are left out**, with everything that only feeds them.
- **Size, costs and capital** come from the `strategy(...)` call. Where the script sets none, TradingView's defaults are written out: 1 unit, no costs, 1,000,000 of capital.
- **An input that chooses which code runs** (an on/off switch, the name of a moving average) is fixed at its default, and a warning says so (P0904).
- **The file is checked before it is written:** it compiles, so it passed Weir's lookahead and unit checks.

Import it again after a change to the script. The importer won't overwrite a file you have edited, or a `.map.json` or `.validation.json` it didn't write; `--force` does.

## What translates

- Arithmetic, comparisons, `and`/`or`/`not`, `?:`, history (`close[1]`), `na`, `nz` and `fixnan`.
- `if` / `else`, `for` loops over a fixed range, `var` variables, and your own functions.
- These indicators: `ta.sma`, `ema`, `rma`, `wma`, `rsi`, `atr`, `tr`, `macd`, `bb`, `kc`, `stoch`, `cci`, `dmi`, `stdev`, `dev`, `highest`, `lowest`, `change`, `mom`, `roc`, `cum`, `crossover`, `crossunder`, `cross`, `barssince`, `valuewhen` (the latest), `percentile_nearest_rank`, and `math.sum`.
- Market and limit entries, on one side or both; `strategy.close` and `strategy.close_all`; and `strategy.exit` with a stop and a limit, given either with the entry or as a percentage of the entry price.
- Four ways of looking at the position: flat, in a position, its side, and exits relative to the entry price ([P0301](../reference/diagnostics/P0301.md)).
- `request.security` for the chart's own symbol on a higher timeframe (minutes and hours that divide a day, days, weeks, months). A request that reads a day's close before the day is over is refused ([P0201](../reference/diagnostics/P0201.md)).
- `hour`, `minute`, `dayofweek` and the like, with `--tz`, and the first and last bar of the session.

Arrays, `while`, `switch`, pyramiding, partial exits, stop entries, trailing stops, exits in ticks, other symbols and indicators (`indicator(...)`) are refused. 

**An average or another window over a value that is `na` on some bars is refused** too: Pine skips those bars and Weir doesn't. That includes a division whose divisor can be 0, as in `ta.sma((close - open) / (high - low), 5)` on a bar without a range. Say what the value is there, `high == low ? 0 : (close - open) / (high - low)`, and the script translates. Change the script on TradingView too, so that both compute the same. A divisor that can't be 0 needs no check: a price, an average of prices, `high - low + 0.01`. An input counts for every value its `minval` and `maxval` allow; one that is safe only at its default is fixed there, with a warning (P0904). Prices are taken to be above 0: on data where they can be exactly 0, a Bollinger width, `(upper - lower) / middle`, can still lose its value. The smoothed stochastic, `ta.sma(ta.stoch(...), 3)`, and a smoothed `ta.cci` translate with a warning: they are `na` only while every price in their window is equal, as in a halted market. With a value for that case, `ta.sma(nz(ta.stoch(...), 50), 3)`, on TradingView too, there is nothing to warn about.

## When a script needs more than its text

Some facts are in TradingView's chart, not in the script. The importer asks for them (P0501) and doesn't guess:

| Option | What it is | Needed for |
|---|---|---|
| `--tick 0.25` | the size of a tick | slippage in ticks, `syminfo.mintick` |
| `--point-value 20` | what one point of one contract is worth; sizes in money or percent are then refused, so set a number of contracts | futures |
| `--tz America/New_York` | the exchange's time zone | `hour`, `dayofweek` and the like |
| `--bar 1h` | the chart's timeframe | higher timeframes |
| `--calendar XNYS` | the market's calendar: `24/7`, `FX` or an exchange | higher timeframes |
| `--session 09:30-16:00` | the session's hours, with `--tz`, instead of a calendar | higher timeframes, the first and last bar of the session |

The calendar matters: a stock's daily bar is the exchange's session, and a coin's is the day in UTC.

**There are limits on size,** so that a hostile or broken file fails at once: 1,000,000 characters, 5,000 statements once functions are written out, loops of 1,000 passes, and 5,000 lines of output. Ordinary scripts are far below them (P0106).

## Part of a script

`--partial` writes what translates. An order that doesn't is left out. A value that doesn't (say, a percentile over an array) becomes an input column that you compute yourself and pass to the backtest. The file's header lists what is missing. It is not the script's strategy, so don't judge the script by it.

## Check it against TradingView's own trades

If your TradingView plan can export them, you can compare the translation with TradingView trade by trade. Export the chart's bars (Export chart data, with the whole history loaded) and the Strategy Tester's list of trades, then:

```bash
weir import-pine my_strategy.pine --tick 0.25 --bars chart.csv --trades trades.csv --trades-tz America/New_York
```

Weir runs the translation on those bars. A trade dated after the last bar, or on a bar the file doesn't have, is an error: export both files from the same chart. Every trade must have the same side, the same entry and exit bar, and the same prices to half a tick. Quantities and profits are compared too, and reported apart. The answer is one of three:

- **matched:** the two make the same trades;
- **matched on timing and prices; sizes differ:** the report gives the largest difference;
- **mismatch:** the report shows the first trade that differs, both versions of it, its bar and the likely reason. The command then ends with exit code 2.

The verdict goes into the file's header, and the table of trades into `my_strategy.validation.json`. Your two files stay on your machine; only their hashes are recorded.

A match says that both make the same trades on those bars. It doesn't say the strategy makes money.

From Python: `pine.validate(t, bars="chart.csv", trades="trades.csv", tz="America/New_York")`, with `t` from `pine.translate(...)`.

**No real export has been read yet.** The format follows TradingView's help pages. A file that looks different is refused with the name of the column, and is never reported as a mismatch.

## How far to trust a translation

Every translation is compared, in the tests, with a separate interpreter written from Pine's manual: thousands of random scripts, on data with gaps, must make the same trades and hold the same values on every bar. The case study's hand-written ports match their imported versions bit for bit.

What nobody has checked yet is TradingView itself. These points follow Pine's manual and are **unverified against TradingView**:

- how conditions treat `na` on the first bars, before the indicators have values;
- the indicators' definitions, listed below;
- a size in percent of equity: TradingView computes the quantity at the close that decides the trade and rounds it to the symbol's smallest step, and Weir computes it at the fill, so quantities can differ slightly;
- an entry on the bar that also closes the position, on the same side: Weir closes and doesn't enter again;
- the bar on which `request.security` first shows a completed value;
- comparisons: Pine's manual says they round both sides to nine decimal places. Weir compares the values as they are. The two differ only when the sides are closer than about 0.000000001, as two averages can be, or a price and its average while the price stands still. `==` between calculated values, and prices that need more than nine decimal places, are the most exposed;
- division by zero, which gives infinity in Weir (and no value for `0 / 0`);
- margin: a v6 script needs the full price of a position by default, so TradingView can cut or refuse an order, or close part of a losing short. Weir does neither, and a warning says so for every v6 script that doesn't set `margin_long` and `margin_short` (P0903). Set both to 0 to compare the two without it.

### The indicators

The interpreter in the tests computes indicators with the same `weir.ta` functions as the translation, so it can't notice a wrong definition. Each definition was therefore looked up in Pine's reference manual. Only search-result excerpts of the manual could be read, not its pages, so most points stay open.

**Confirmed by an excerpt of the manual:**

- `ta.atr` averages the true range with `ta.rma`, and the first bar's true range is `high - low`;
- `ta.rma` gives this bar the weight `1 / length`;
- `ta.kc` is `ta.ema` of the source, with bands from `ta.ema` of the true range or of `high - low`;
- `ta.highest` and `ta.lowest` ignore `na`, which is one reason the importer refuses a window over a value that is `na` on some bars.

**Only other websites say so:**

- `ta.crossover` and `ta.crossunder`: touching on the bar before counts as a cross, touching on this bar doesn't;
- `ta.highest` and `ta.lowest` have no value until `length` bars have passed;
- `ta.rma` starts from the simple average of its first `length` values;
- `ta.barssince` has no value until its condition has been true once;
- `ta.stoch` isn't smoothed; `ta.cci` divides by 0.015 times the mean deviation; `ta.rsi` is built on `ta.rma`.

**Not confirmed at all:**

- `ta.ema` starts from its first value, not from a simple average. This also decides the first values of `ta.macd` and `ta.kc`;
- `ta.rsi` is 100 while the price hasn't moved. The manual's formula, as `weir.ta` records it, would give `na` there;
- `ta.cci` has no value when all prices in the window are equal;
- `ta.dmi`: the whole formula, its first values, and what it does when there is no movement;
- `ta.stdev` and `ta.bb` divide by `length`, and are exactly 0 when all prices in the window are equal;
- `ta.sma`, `ta.wma`, `ta.dev`, `math.sum`, `ta.change`, `ta.mom` and `ta.roc` on their first bars, and the weights of `ta.wma`;
- `ta.stoch` when the highest high equals the lowest low (no value here);
- `ta.percentile_nearest_rank`: how it rounds the rank;
- `ta.cross`, read as either crossing, with `ta.crossover`'s rule for ties;
- `ta.valuewhen` returns `na` if the source was `na` on the bar its condition was last true;
- `ta.cum` and `fixnan` on their first bars, and the bare `ta.tr`, which has no value on the first bar.

To check a script that depends on one of these, compare it with TradingView's own trades, as above.

If a buy and a sell come on the same bar, TradingView fills both, and Weir takes the later one (P0905).

## Licences

A translation is a copy of the script in another language, so it carries the script's licence. TradingView publishes open-source scripts under the Mozilla Public License 2.0 unless the author chose another. The importer copies the script's licence and author lines into the file's header.

Weir is not affiliated with TradingView. "Pine Script" is TradingView's trademark.
