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

Import it again after a change to the script. The importer won't overwrite a file you have edited; `--force` does.

## What translates

- Arithmetic, comparisons, `and`/`or`/`not`, `?:`, history (`close[1]`), `na`, `nz` and `fixnan`.
- `if` / `else`, `for` loops over a fixed range, `var` variables, and your own functions.
- These indicators: `ta.sma`, `ema`, `rma`, `wma`, `rsi`, `atr`, `tr`, `macd`, `bb`, `kc`, `stoch`, `cci`, `dmi`, `stdev`, `dev`, `highest`, `lowest`, `change`, `mom`, `roc`, `cum`, `crossover`, `crossunder`, `cross`, `barssince`, `valuewhen` (the latest), `percentile_nearest_rank`, and `math.sum`.
- Market and limit entries, on one side or both; `strategy.close` and `strategy.close_all`; and `strategy.exit` with a stop and a limit, given either with the entry or as a percentage of the entry price.
- Four ways of looking at the position: flat, in a position, its side, and exits relative to the entry price ([P0301](../reference/diagnostics/P0301.md)).
- `request.security` for the chart's own symbol on a higher timeframe (minutes and hours that divide a day, days, weeks, months). A request that reads a day's close before the day is over is refused ([P0201](../reference/diagnostics/P0201.md)).
- `hour`, `minute`, `dayofweek` and the like, with `--tz`, and the first and last bar of the session.

Arrays, `while`, `switch`, pyramiding, partial exits, stop entries, trailing stops, exits in ticks, other symbols and indicators (`indicator(...)`) are refused. So is an average over a value that is `na` on some bars: Pine skips those bars and Weir doesn't, so give it a value there (`nz(x)`) if that is what you mean.

## When a script needs more than its text

Some facts are in TradingView's chart, not in the script. The importer asks for them (P0501) and doesn't guess:

| Option | What it is | Needed for |
|---|---|---|
| `--tick 0.25` | the size of a tick | slippage in ticks, `syminfo.mintick` |
| `--point-value 20` | what one point of one contract is worth | futures |
| `--tz America/New_York` | the exchange's time zone | `hour`, `dayofweek` and the like |
| `--bar 1h` | the chart's timeframe | higher timeframes |
| `--calendar XNYS` | the market's calendar: `24/7`, `FX` or an exchange | higher timeframes |
| `--session 09:30-16:00` | the session's hours, with `--tz`, instead of a calendar | higher timeframes, the first and last bar of the session |

The calendar matters: a stock's daily bar is the exchange's session, and a coin's is the day in UTC.

## Part of a script

`--partial` writes what translates. An order that doesn't is left out. A value that doesn't (say, a percentile over an array) becomes an input column that you compute yourself and pass to the backtest. The file's header lists what is missing. It is not the script's strategy, so don't judge the script by it.

## Check it against TradingView's own trades

If your TradingView plan can export them, you can compare the translation with TradingView trade by trade. Export the chart's bars (Export chart data, with the whole history loaded) and the Strategy Tester's list of trades, then:

```bash
weir import-pine my_strategy.pine --tick 0.25 --bars chart.csv --trades trades.csv --trades-tz America/New_York
```

Weir runs the translation on those bars. Every trade must have the same side, the same entry and exit bar, and the same prices to half a tick. Quantities and profits are compared too, and reported apart. The answer is one of three:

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
- the indicators' first values, and what they do after a missing bar (each `weir.ta` function says which convention it follows);
- a size in percent of equity: TradingView computes the quantity at the close that decides the trade and rounds it to the symbol's smallest step, and Weir computes it at the fill, so quantities can differ slightly;
- an entry on the bar that also closes the position, on the same side: Weir closes and doesn't enter again;
- the bar on which `request.security` first shows a completed value;
- division by zero, which gives infinity in Weir (and no value for `0 / 0`);
- margin: a v6 script needs the full price of a position by default, so TradingView can cut or refuse an order for the whole account. Weir places it, and a warning says so (P0903).

If a buy and a sell come on the same bar, TradingView fills both, and Weir takes the later one (P0905).

## Licences

A translation is a copy of the script in another language, so it carries the script's licence. TradingView publishes open-source scripts under the Mozilla Public License 2.0 unless the author chose another. The importer copies the script's licence and author lines into the file's header.

Weir is not affiliated with TradingView. "Pine Script" is TradingView's trademark.
