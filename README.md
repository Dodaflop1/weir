# Weir

[![tests](https://github.com/Dodaflop1/weir/actions/workflows/ci.yml/badge.svg)](https://github.com/Dodaflop1/weir/actions/workflows/ci.yml)

**Write a trading signal once. Backtest it and run it live with the same compiled kernels, so the backtest and the live signal can never disagree. Lookahead bias and unit mistakes in the signal are compile errors.**

```python
from weir import signal, Price, Volume, Ratio, ema, rolling_mean, rolling_std

@signal
def mean_rev(close: Price, vol: Volume) -> Ratio:
    z = (close - ema(close, 20)) / rolling_std(close, 20)
    return z.where(vol > rolling_mean(vol, 50))

# df is your own data: a pandas DataFrame with the columns "close" and "vol", one row per bar
history = mean_rev.backtest(df)        # full history, column at a time
live = mean_rev.live()                 # one tick at a time, O(1) work
live.update(close=101.25, vol=300)
```

Weir is a small compiled language for streaming time-series signals. It is embedded in Python, so you write ordinary Python and need no new syntax, and it runs on a Rust engine bundled in the wheel.

**New to Weir?** Start with [the tutorial](docs/getting-started.md): a 15-minute guide from `pip install weir-signals` to a backtested strategy, then a chapter on [many instruments](docs/getting-started.md#9-many-instruments): panels, `cs_*` operators, sleeves and live panels. Every example there runs as it stands. The ones on this page show one piece each, and most need data of your own. The full documentation is at **[dodaflop1.github.io/weir](https://dodaflop1.github.io/weir/)**.

## See it in 30 seconds

[`demo.py`](examples/demo.py) reproduces everything below in a few seconds, using seeded synthetic data. To run it, install Weir with `pip install weir-signals`, save that file and [`svgplot.py`](examples/svgplot.py) in one folder, and run `python demo.py`.

### 1. The backtest that lies

The prices are a **pure random walk**, so tomorrow's move is independent of the past and no strategy can have a real edge. A mean-reversion signal built in pandas with a *centred* smoothing window (a common way to smooth a price) still shows a Sharpe ratio of **5.81** and a 750% return, because the window quietly includes the next 10 days.

<img src="docs/demo_lookahead.svg" alt="On a random walk, the pandas backtest with a centred window climbs to +750% (Sharpe 5.81, fake); the causal Weir version stays near zero (Sharpe 0.07)" width="780">

Weir refuses to compile the pandas version:

```text
error[W0104]: lookahead bias: centred window uses future ticks
  --> examples/demo.py:74:22
   |
74 |         z = (close - close.rolling(20, center=True).mean()) / close.rolling(20, center=True).std()
   |                      ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ center=True
   |
   = help: Weir windows always end at the current tick; drop `center=True`
```

The causal version the compiler steers you to scores **Sharpe 0.07**, which is the truth: there is nothing there.

### 2. Backtest vs live

Same signal, same 20 days of 1-minute data with a few missing ticks. The research backtest uses pandas defaults; the live loop is what an engineer typically writes to "do the same thing" tick by tick. They hold **different positions on 723 of 7,800 minutes (9%)**, and live P&L comes out at −3.50% against the backtest's −1.56%. With Weir, the backtest and the live updates are the same kernels, and they agree on every minute, bit for bit.

<img src="docs/demo_parity.svg" alt="Minutes where live differs from backtest: 723 for pandas plus a hand-written loop, 0 for Weir" width="780">

### 3. Speed when a new tick arrives

pandas has no incremental mode, so live code recomputes the signal on a trailing buffer every tick. Weir updates O(1) state instead: about **200× faster** through Python and over **6,000× faster** inside the Rust engine. These are the demo's own numbers, for its one-input z-score on the machine that drew the chart; `demo.py` re-measures them on yours. The [benchmarks](#benchmarks) time two other signals on another machine (37–47 ns in the engine, about 430× through Python): the size of the gap depends on the signal and the CPU, its direction doesn't.

<img src="docs/demo_speed.svg" alt="Time per tick: pandas about 176 microseconds, Weir about 0.9 microseconds from Python and 29 nanoseconds in the engine" width="780">

| | pandas | Weir |
|---|---|---|
| Sharpe ratio on a random walk (the truth is ~0) | 5.81 (lookahead bug) | 0.07, and the buggy version doesn't compile |
| Minutes where live ≠ backtest | 723 of 7,800 | 0 |
| Time to update one tick | ~176 µs | ~0.9 µs (Python), ~29 ns (engine) |

### Case study: TradingView's most popular strategies

I rebuilt four of TradingView's most-boosted community strategies in Weir and re-tested them with TradingView's own order rules, realistic costs and a random-entry control. Their published reports show profit factors of 1.4–2.9. None held up: the re-tested Sharpe ratios run from −1.41 to +1.04, and none is statistically significant. **[Read the case study →](case-studies/tradingview-strategies/)**

### Case study: momentum in crypto, delisted coins included

Does buying last week's best-performing coins work? I tested it on every Binance USDT pair since 2020, including the 203 that were delisted, using Weir's cross-sectional operators. After costs it doesn't beat random picks or buy-and-hold BTC. Leaving out the delisted coins makes every long-only version look better, and Weir's W0901 warning flags that survivors-only universe. **[Read the case study →](case-studies/crypto-momentum/)**

### Case study: the TradingView strategies on every Binance coin

Do the audited crypto strategies work beyond BTC? I ran ATR Trend, UT Bot and EWO/RSI on every Binance USDT pair since 2020, the 203 delisted ones included. Each coin traded its own sleeve of one account, using Weir's panel strategies. UT Bot and EWO ran both as published (stop-and-reverse) and long-only. None of them beats random entry times significantly. The median coin makes little or nothing with any of them, and buy-and-hold BTC beats all three. Shorting doesn't help the account: reversing EWO lost 44%, as fixed-size shorts with no stop ran far past their sleeves. Survivorship bias cut both ways: dropping the dead coins flattered ATR Trend and EWO and hurt UT Bot and buy-and-hold. **[Read the case study →](case-studies/crypto-universe/)**

### Case study: the TradingView strategies on 15-minute bars of the largest coins

The same strategies at the audited speed: 15-minute bars of the 20 most-traded Binance coins, chosen again each month from the previous month's volume, so the 36 that were later delisted are in it. Neither ATR Trend nor UT Bot makes money on the account, even before costs, and neither beats random entry times significantly. UT Bot trades about 2,200 times per coin per year, so Binance's 0.1% fee takes 65% of the account. Buy-and-hold BTC beats both. **[Read the case study →](case-studies/crypto-intraday/)**

### Case study: Ross Cameron's bull flag on small-cap gappers

This is the strategy I tried to run live on Alpaca. I built the bull flag rule for rule from Ross Cameron's video (pole, 2 to 4 red pullback candles on lighter volume, no false breakout, at most a 50% retrace, entry on the first new high) and tested it on every US small cap gapping up 10% on 5× relative volume, on 1-minute and 5-minute bars from Yahoo Finance. The textbook pattern is rare: about 50 setups per timeframe in 19 and 50 trading days. On each timeframe one squeeze makes nearly all the profit, and every positive Sharpe's interval includes zero. The 1-minute version loses without its best trade, or when the high of day ignores the pre-market; the 5-minute version only just beats random entry times on the same stocks, and a cent a share in costs turns its typical trade into a loss. A live shadow test comes next. **[Read the case study →](case-studies/bull-flag/)**

### Case study: can tomorrow's data change a decision already made today?

I planted a lookahead bug in a strategy's data preparation: one line read a daily table's local dates as UTC, so each day's close was known five hours early. On a random walk, where nothing can be predicted, it showed a Sharpe ratio of 1.79. Weir's compiler couldn't see it, because the leak was in a column built in pandas before the rule saw it. A replay check found it: change only the data after a cutoff and see whether any earlier decision moves. Earlier decisions moved only for cutoffs between 19:00 and midnight, which pointed at the clock. After the fix, the Sharpe ratio is −0.22 and none of 200 checks on fresh data moved a past decision. Four more planted leaks show which checks catch what: the compiler refuses three of them when they're written in a rule, and one, a column delivered with the future already baked in, passes everything. The check, `replay_check.py`, works on any pipeline. **[Read the case study →](case-studies/lookahead-replay/)** or **[explore it interactively →](https://dodaflop1.github.io/weir/lookahead-replay/)**

### Case study: do the splits find an edge that is there, and none where there is none?

I made up 48 small markets, half with a weak but real edge and half with none, to check Weir's tools for training models. The honest splits measured the edge at its true size and found nothing where there was nothing. The usual habits found an edge in pure noise: shuffled cross-validation called the direction of a random walk 72% of the time. **[Read the case study →](case-studies/purged-labels/)**

---

## Why I built this

I watched a video about the end of Moore's Law: new processors no longer get much faster from one generation to the next, so speed has to come from better software again. It set today's high-level languages against RollerCoaster Tycoon, a game written almost entirely in assembly, and it made me want to build a language that fixes a problem like that in a field I care about.

That field is trading. For the past year I've been building automated strategies for fun, trying to find an edge, and none of them has made money. On Topstep, a prop firm, I ran strategies I'd written on Nasdaq-100 futures (NQ and the micro contract, MNQ), and none of them passed an evaluation: each one lost money until it hit the drawdown limit. My forex bots on OANDA did no better. I also tried to automate Ross Cameron's bull flag on small-cap stocks through Alpaca, and it didn't work either. Every time, the backtest said yes and live trading said no, and I wanted to know why.

One of those forex bots won about 56% of its trades in its backtest and about 25% on a practice account. I assumed lookahead bias, but when I rebuilt its entry rule in Weir, the signal was clean: Weir's version matched it on all of the more than 100,000 hourly bars, and deleting later data changed none of the earlier signals. The gap was everything around the signal. The backtest tested a slightly different entry rule from the live bot, filled each trade at the close of the candle that signalled it, which live trading can't do, and ignored the spread. With realistic fills and the spread, over almost three years of hourly data on six currency pairs, its Sharpe ratio was −1.4. It never had an edge, and its backtest couldn't show me that.

Being more careful in pandas doesn't stop that from happening again, and pandas is slow on live data. So Weir is the tool I wanted: one definition of a strategy, so the backtest and the live signal can't disagree; fills and costs modelled the way live trading sees them; lookahead that doesn't compile; and faster than pandas where it matters. That way someone without years of experience can trust what their backtest says. It was also a way to learn by building something real. The case studies above are what I found when I used it to re-test popular strategies honestly.

---

## The problem

Quant research usually happens in pandas and production happens in C++, Rust or Java. That split causes three well-known problems:

1. **The backtest and the live code disagree.** Someone rewrites the signal for production, and the rewrite is subtly different: a different warm-up, NaN handling or EMA convention. The backtest you trusted no longer describes what is trading.
2. **Lookahead bias slips in silently.** `shift(-1)`, normalising by `x.mean()`, `bfill()` and centred windows all leak future data into the past. pandas accepts all of them without complaint, and the backtest looks great.
3. **Live updates are slow.** pandas has no incremental mode, so "the signal for this new tick" means recomputing over a trailing window on every tick.

Weir solves all three by construction rather than by discipline.

## What a mistake looks like

Weir checks every expression as you build it and reports **all** problems at once, each pointing at the exact code with a suggested fix:

```text
error[W0101]: lookahead bias: this reads data from the future
 --> examples/mistakes.py:7:16
  |
7 |     tomorrow = lag(close, -1)                 # peeks at the future
  |                ^^^^^^^^^^^^^^ value from 1 tick in the future
  |
  = help: use a positive lag for past data, e.g. `lag(x, 1)`
          to judge a signal against future returns, do it outside the signal: `weir.research.forward_returns(prices, k)`

error[W0102]: lookahead bias: `.mean()` summarises the whole history, including the future
 --> examples/mistakes.py:8:20
  |
8 |     norm = close / close.mean()               # full-sample mean: lookahead
  |                    ^^^^^^^^^^^^ full-sample statistic
  |
  = help: use a causal version: `rolling_mean(x, n)` or `expanding_mean(x)`

error[W0201]: cannot add `price` and `volume`
 --> examples/mistakes.py:9:16
  |
9 |     pressure = close + vol                    # price + volume
  |                ^^^^^^^^^^^ left is price, right is volume
  |
  = help: multiply them to get notional (`price * volume`), or divide for price per unit volume

error[W0202]: cannot compare `volume` with `price`
  --> examples/mistakes.py:10:14
   |
10 |     vol_ok = vol > close                      # compares volume with price
   |              ^^^^^^^^^^^ left is volume, right is price
   |
   = help: comparing different units is usually the wrong column; compare like with like, or normalise both sides to ratios (e.g. `vol / rolling_mean(vol, n) > 1.5`)

error[W0203]: `log` needs a dimensionless ratio, found `price`
  --> examples/mistakes.py:11:13
   |
11 |     trend = log(close)                        # log of a currency amount
   |             ^^^^^^^^^^ input is price
   |
   = help: try `log(x / lag(x, 1))` (a log return) or divide by a reference level first

weir: signal failed to compile (5 errors)
```

One broken value never causes a cascade of follow-on errors. `weir explain W0102` (or `weir.explain_error("W0102")` in Python) gives the long-form explanation of any error code.

| Code | Catches |
|---|---|
| W0101 | negative lag / `shift(-k)` / `lead` / `x[+k]`: reading the future |
| W0102 | `x.mean()`, `.std()`, `.max()`, `.rank()`…: full-sample statistics (lookahead) |
| W0103 | `bfill()`, `fillna(method="bfill")`: back-filling from the future |
| W0104 | `rolling(n, center=True)`: centred windows |
| W0105 | "the next row starts a new day": a negative lag, `shift(-k)` or `lead` on the date, a calendar field or the timestamp; use `session_close(t, "16:00", tz, bar="1h")` |
| W0107 | survivorship: `has_next`, `is_last_bar`, `will_delist`, selecting instruments by whether they have a next row |
| W0106 | `exit_on_close=` reading this bar's high, low, close or other inputs: a market-on-close order must be decided before the close |
| W0201/2 | adding or comparing different units (price + volume, price vs price²) |
| W0203 | `log`/`exp` of a quantity with a unit (e.g. `log(close)` instead of a log return) |
| W0204 | a `scan` step that changes the state's unit |
| W0205 | meaningless timestamp arithmetic (`t + t`, `t * 2`, `rolling_mean(t, 5)`, or a bare `t + 300` instead of `t + minutes(5)`) |
| W0206 | a calendar field on something other than the timestamp input, or an unknown time zone |
| W0207 | a time window (`rolling_mean(x, "5min")`, `ema(x, halflife="30s")`) in a signal with no `Time` input, or with several and no `t=` |
| W0208 | mixed price ticks, an off-grid literal, or an invalid `retick` conversion |
| W0209 | arithmetic on a `Category` (`sector + 1`, `lag(sector, 1)`); a `by=` that is not a `Category` |
| W0210 | a tick size whose numerator or denominator exceeds 2^53 (`Price(tick=1e-30)`) |
| W0211 | a stateful op whose input mixes a higher timeframe with other clocks (`rolling_mean(day.last(close) - close, 20)`) without `on=` |
| W0212 | an invalid timeframe: `"3D"`, no `bar=`, a period that isn't a whole number of bars on `"24/7"`, an unknown time zone or exchange code (or `exchange_calendars` not installed) |
| W0213 | a developing bar (`day.so_far.*`) read by an indicator on the higher timeframe, where a completed bar is meant |
| W0214 | an adjusted price compared or combined with a fixed number, a raw price or a differently adjusted price (`adjusted(close) > 5`, `adjusted(close) - close`), or ranked across instruments (`cs_*`): an adjusted price is not a price that traded; and a ratio, a logarithm, a multiple or a fixed level of a back-adjusted futures price |
| W0215 | an adjusted price or volume where one that traded is needed: a stop, target, breakeven or limit level (and `trail()` distances, `open_volume=`, `funding=`), a strategy's `open`, `high`, `low` or `close` input (or `volume` with `capacity=`), `retick` or a tick size, or a signal's output |
| W0216 | `adjusted()` of a ratio, of a value already adjusted or of a vendor's `AdjustedPrice`; `dividends=` that isn't `True` or `False`, or on a volume; `method=` that isn't `"ratio"` or `"difference"`, both in one program, or `"difference"` on a volume, with dividends or on a futures chain; `dividends=True` without a raw `close: Price` input; `as_traded()` of a value that isn't adjusted; `adjusted()` or `as_traded()` outside a signal, strategy or portfolio; a program that adjusts without exactly one `Time` input, or with an input named `actions` |
| W0217 | runtime warning: a roll took effect while a strategy or portfolio held a position or had an order waiting for that bar (an entry, a resting limit or stop entry, a portfolio's rebalance), which the broker doesn't adjust for (it rescales across splits, design 0020's phase 3), so that position's P&L and levels, or the order's size and price, are wrong from that bar |
| W0218 | runtime warning: a dividend at or above the previous close (or with no previous close), which `adjusted(close, dividends=True)` leaves out: only the return over its row is off |
| W0226 | exposures of `cs_regression` or `cs_residual` that are always collinear: a constant, the same series twice, or `y` itself |
| W0227 | more than 16 exposures |
| W0228 | a bucket of `cs_bucket` in arithmetic, or compared with a number outside 1 to `k` (`cs_bucket(x, 5) == 0`) |
| W0229 | the same `Category` as both `by=` and `absorb=` |
| W0230 | `exit_on_close=`, `open_volume=`, `funding=` or `borrow=` that reads the strategy's own trade: they are used while the bar's orders fill |
| W0231 | `Trade` outside a strategy or given twice, `trade.open_r` without a `stop=`, or a `cs_*` function between the trade and the orders |
| W0232 | an order option out of range: `expire=` outside 1 to 65536 or not a whole number, `expire=` or `cancel=` on a market entry, a constant `stop_limit(stop, limit)` with its limit on the wrong side of its stop, `exits_on_fill_bar=` that isn't `True` or `False`, a negative `trail()` distance, a `Breakeven(moves=)` that isn't `"stop"` or `"target"`, an offset with `moves="target"`, `pyramiding=` outside 1 to 16, more than 3 targets, a constant fraction in `part()` or `leg()` that isn't above 0 and at most 1, `None`, `True` or `False` as a fraction, a fraction other than 1 on the last target |
| W0233 | `lot=` that isn't a positive decimal (0, a negative number, 1/3), or that names no `Volume` input of the strategy |
| W0236–W0239 | account rules (`AccountRules`): no calendar, or one that can't be built (W0236); a rule out of range, or no rule (W0237); `sleeves=` (W0238); no `bar=`, or with `flat_by=` bars longer than the calendar's shortest session (W0239) |
| W0240–W0243 | futures chains (`futures=weir.futures.Futures(...)`): a raw price carried across rows (`lag(low, 5)`, a rolling or EMA indicator, `scan` state, a timeframe accessor), which after a roll would be the old contract's; use `as_traded(lag(adjusted(low), 5))` (W0240); a `point_value` or tick that disagrees with the contract spec (W0241); `roll_fill="spread"` without `roll_costs=` (W0242); a chain fed to a live program whose contract table it disagrees with (W0243) |
| W0245 | a percent cost out of range: `Costs(slippage_pct=, half_spread_pct=)` negative, not a finite number, or 100 and above |
| W0246 | a cost timetable (`by_time`) that can't be built: windows that overlap, more than 256 windows, an unknown time zone or calendar, a calendar range outside 1970 to 2100, a value below 0, or a percent of 100 or more |
| W0247 | `slippage_pct=` or `half_spread_pct=` on a `@portfolio`, which doesn't support them yet |
| W0248 | a warning, not an error: a percent cost above 0 and below 0.001, which looks like a fraction typed into a percent field |
| W0249 | costs given in two places: in the strategy's `costs=` and in `Orders(costs=)` |
| W0980 | a warning, not an error: the `CMES` calendar with an `exchange_calendars` older than 4.13.3, which ends the CME day at 17:00 Chicago time instead of 16:00, so daily bars close late |
| W0301 | non-integer, non-constant or too-small windows and lags; a window that is not a duration (`"5 minutes"`, `"0s"`); a function that doesn't take a series, such as `np.where(open > close, open, close)` |
| W0302 | using a condition as a number, or a number as a condition |
| W0304 | Python `if`/`and`/`or` on a series (use `where`, `&`, `|`, `~`) |
| W0305 | misuse of `scan`: non-constant initial value, wrong number of state values, state used outside its step |
| W0306 | a `cs_*` operator on a `scan`'s state, inside its step |
| W040x | missing unit annotations, wrong return unit, calling a signal with the wrong units; W0405: malformed strategy orders |

Panel backtests also raise runtime warnings (`weir.WeirWarning`): **W0901** when no instrument delists over a long history (probably survivor-only data), and **W0902** when a signal with `cs_*` ops sees cross-sections of fewer than 2 instruments on average (data on different clocks). **W0921** counts the groups with too few instruments for an operator's `min_count=`, for `cs_winsorize` to clip any, or for a regression, and **W0922** the groups where a regression's exposures are collinear. A live panel's assembler warns **W0903** for each tick it drops as late. A backtest with a timeframe warns **W0909** when base bars straddle a bucket boundary. `stats()` warns **W0910** when an account's equity reaches zero or below. `stats(benchmark=)` warns **W0940** when the benchmark covers only part of the strategy, **W0941** when some of the strategy's periods have no benchmark print paired with them, **W0942** when none of the prints in some of the benchmark's periods could be used (another calendar, for either, or prints at another time of day), and **W0943** when every benchmark print is stamped at midnight while the strategy has bars later in the day; `weir.Returns` warns **W0944** when its first return has no start to be measured from. A strategy with `capacity=` warns **W0912** when an order was due on a bar with no usable volume, **W0913** when a delisting close was forced past the cap, and **W0950** at every backtest with `Capacity(open_from="fill_bar")`, which caps fills at the open by volume traded after the open. A strategy with `margin=` warns **W0914** when initial margin cut entries and **W0916** when a margin series value was out of range, so the `Margin` constant applied on that bar instead; one with funding warns **W0951** when `bar=` differs from the data's bar spacing. A strategy with `stop_limit(stop, limit)` entries warns **W0955** when requests with the limit on the wrong side of the stop placed nothing. `weir.actions.events()`, `backtest(..., actions=)` and `live.event("actions", ...)` warn **W0911** when a split, dividend or roll was announced after it took effect; it applies from the announcement. A strategy with account rules warns **W0958** when its evaluation failed, **W0959** when entries were refused, **W0960** when entries were cut to the contract limit, **W0961** when the order of a bar's high and low decided whether a rule was hit, **W0962** when a gap in the data made the flat-by rule close a position late, and **W0963** when the data ended before the evaluation was decided. A backtest on a futures chain warns **W0964** when the backstop forced a roll, **W0965** when open interest came from a column with no publication times, **W0966** when a roll decision waited for two positive closes, and **W0969** when a roll's fill waited for an open of both contracts; a futures strategy warns **W0967** when a position was closed at its contract's expiry; `weir.futures.check_continuous` warns **W0968** when a stitched series jumps near a known expiry or roll date.

Strategy and portfolio backtests also check the bars they fill on ([design 0028](docs/design/0028-data-checks.md)). They warn **W0930** when two bars of one instrument share a timestamp, **W0931** when a high is below its low, **W0932** when an open or close lies outside [low, high], and **W0933** when a price is zero, negative or infinite. On data with a `volume` column, they warn **W0934** when fills land on bars with zero or missing volume. Each code warns once per backtest, with the count and the first bar, and never changes a result. Signal backtests skip these checks. `weir.check_data(data)` runs the same bar checks, and W0901 on a panel, before you write any program, and returns a report: `rep.ok`, `rep.codes`, `rep.rows("W0931")`, or `strict=True` to raise. With the bars' length and a calendar, `weir.check_data(data, bar="30min", calendar="XNYS")` also reports **W0935**, bars missing between an instrument's first and last row, and **W0936**, rows that are not a bar of the calendar (after an early close, on a holiday, off the bar grid). `rep.gaps` lists the missing stretches, the longest first.

Every backtest, a signal's too, and every live `warmup` also check how the table is laid out. One instrument's data that is newest first is refused with an error, and so is a panel indexed by (instrument, timestamp), unless its values leave doubt: then it warns. These warn, and never change a result: **W0937** when some rows go back in time, **W0938** when a program that compares instruments (`cs_*`) or has several sleeves gets one instrument's data, **W0939** when a column named `instrument` holds several instruments and the program doesn't read it, **W0983** when whole-number times look like seconds or milliseconds instead of microseconds, or when a strategy's or portfolio's data has dates written as text in its index and isn't daily, and **W0984** when a panel may be indexed by (instrument, timestamp), but the names of its levels don't say so or its values leave doubt. `weir.check_data` reports W0937 and W0984 too.

## Guarantees, and how they are tested

| Guarantee | How it holds | How it is tested |
|---|---|---|
| **Backtest = live, bit for bit** | Every stateful operator is one `step(x) -> y` kernel. A backtest runs each kernel over its whole column; live runs every kernel once per tick. Each kernel sees identical inputs in identical order either way. | 300 random signals (median 20 nodes, up to 236; 165 contain a `scan`, some with several state variables or nested) on random data with NaNs and ±inf: outputs compared bitwise across backtest, per-tick `update` and in-engine feeding. The same comparison runs on random strategies (orders, stops, costs), panels and panel strategies, live panels with late and missing ticks, portfolios, two-exit strategies and higher timeframes. |
| **No lookahead** | The language has no operator that can read the future; the ones that would are compile errors. | For every random signal, the data after time *k* is replaced with noise and outputs before *k* must be bitwise unchanged. Strategies, portfolios, two-exit strategies and higher timeframes have the same test; timeframes also check that the backtest of any prefix of the data equals the start of the full backtest. |
| **Two independent implementations agree** | A readable pure-Python reference engine mirrors the Rust engine operation for operation. | Rust and Python must match bit for bit on every random signal without `log`/`exp`/`pow` (libm may differ by an ulp there), and on random strategies, panels and portfolios. Planted bugs as small as one rounding step are caught. |
| **Restarts continue bit for bit** | A snapshot holds every kernel's state, and both engines write the same bytes. | A stream saved at a random tick and restored continues exactly as one that never stopped, on random programs of every kind; each engine restores the other's snapshots; every changed byte and every truncation is refused. |
| **The tick path doesn't allocate or panic** (Rust) | State is fixed-size, chosen when the program loads. | A counting allocator on random programs of every kind, and `cargo fuzz` targets run weekly. Two documented exceptions: a time window holding more points than it ever has (reserve them at start-up), and a live panel adding an instrument. |
| **Matches pandas semantics** | Same window, warm-up, `ddof` and NaN conventions as `rolling(n)`, `ewm(span=n, adjust=False, ignore_na=True)`, `shift` etc. | Every operator against pandas on data with NaNs. |
| **Numerically stable** | See below. | Rolling std at 1e6 ± 1e-3 over 200k ticks vs exact two-pass: **9e-14** relative error (pandas: **5e-3**). |

**What the guarantees don't cover:**

- **Your real fills.** "Backtest = live" means the same inputs give the same signal, the same orders and the same simulated fills. Fills on an exchange are another matter: Weir's follow a model (TradingView's order rules plus the costs you set), and real slippage, rejected orders and outages are outside it.
- **Inputs built outside Weir.** Weir checks what a signal does with its inputs, not how they were made. A column computed in pandas with future information compiles fine: a daily close joined onto intraday bars before the day has ended, a universe chosen with later data, or a price history without its delisted coins. Build such inputs with Weir's own operators where it has them (for daily bars on intraday data, [higher timeframes](#higher-timeframes)), and check the rest yourself.
- **Logic mistakes.** Units catch adding a price to a volume, not a wrong window length or a flipped sign.

## Benchmarks

Measured with `python bench/bench.py` (Windows 11, AMD Zen 4 CPU, single thread, best of 5). Every result is checked against **exact two-pass recomputation** before anything is timed. pandas is not used as the reference because it drifts.

**Live: one new tick produces one signal value**

| signal | pandas (recompute trailing buffer) | Weir via Python | Weir engine only |
|---|---:|---:|---:|
| `mean_rev` | 441 µs | 1.02 µs | 37 ns |
| `vwap_dev` | 637 µs | 1.02 µs | 47 ns |

Through the Python binding Weir is about **430× faster** per tick. Inside the engine it is over **10,000× faster**, and the remaining ~1 µs is the cost of a Python function call.

**Backtest: full history**

| signal | ticks | pandas | Weir | speed-up | pandas max rel. error | Weir max rel. error |
|---|---:|---:|---:|---:|---:|---:|
| `mean_rev` | 1,000,000 | 40.4 ms | 29.3 ms | 1.4× | 8.0e-08 | 5.9e-15 |
| `vwap_dev` | 1,000,000 | 58.7 ms | 34.4 ms | 1.7× | 1.9e-10 | 1.8e-10 |
| `mean_rev` | 10,000,000 | 416 ms | 301 ms | 1.4× | **4.5e-06** | 5.5e-15 |
| `vwap_dev` | 10,000,000 | 613 ms | 357 ms | 1.7× | 3.6e-10 | 3.3e-10 |

Honest reading: on whole-history backtests Weir is only modestly faster than pandas, whose rolling functions are already compiled C. The large win is **live updates**, plus **accuracy on long series**: pandas' rolling std error grows with series length, while Weir's stays at machine precision. The exception is a value about 10⁸ times larger than the usual spread, such as a bad tick: once it has left the window, `rolling_std`, `rolling_var`, `zscore`, `rolling_corr` and `rolling_regression` (without `x=`, only its `r2`) are typically several percent off, and far more in short windows (so is `rolling_cov`, if both series jump at once), until the next exact recompute, at most `n - 1` bars later. At 10⁶ times the error is usually below 0.01%. (`vwap_dev` errors are similar for both because they are dominated by the conditioning of the signal itself.)

**Against Polars and Numba** (six signals, including an EMA crossover, UT Bot's `scan` trailing stop and a multi-output signal; measured on a different machine): live, Weir is still about 100–450× faster per tick than recomputing a trailing buffer with pandas or Polars. But **a hand-written Numba streaming loop is faster than Weir**. Called once per tick from Python it is 2–3.5× faster. In a compiled loop it is anywhere from about the same speed to 30× faster, and the gap is largest on simple recursive signals such as `ema_cross` and `ut_bot`. On batch rolling statistics, Weir, Polars and Numba are within about 1.3× of each other. Over Numba, Weir gives you accuracy on long series, one definition for backtest and live, and lookahead and unit checks at compile time, not raw speed. Full results and the write-up are in [bench/results.md](bench/results.md).

**Panels** (a `cs_zscore` momentum signal over 100–500 instruments and up to 2,520 days, `python bench/panel_bench.py`): the Rust engine is 15–25× faster than Weir's Python engine, and on its own 2–5× faster than the equivalent pandas `groupby` code. End to end from a long DataFrame, with its checks for duplicate pairs and per-instrument time order, Weir is 1.1–2× faster than pandas. See [bench/results.md](bench/results.md#panels-a-cross-sectional-momentum-signal-design-0004-phase-3).

**Sparse panels** (`python bench/panel_memory.py`: 50,000 15-minute timestamps × 200 instruments with staggered listings, 15% present, 1.5M rows): a panel backtest's memory follows its rows, not timestamps × instruments, because the engines run on the present cells only ([design 0004, §12](docs/design/0004-cross-sectional.md#12-sparse-panels-as-built-luc-57)). A `@strategy(sleeves=200)` backtest peaks at 538 MB (2.0 GB before), a `@portfolio` at 743 MB (2.7 GB), a `cs_*` signal at 104 MB (241 MB), at the same speed. Spreading the same rows over twice the timestamps adds 2% (before: +85%).

## How it works

```text
 @signal def f(close: Price, ...)          Python, run once at decoration time
            │  trace with symbolic inputs
            ▼
 expression graph ── type check ──► diagnostics (units, lookahead, windows, bools)
            │  lower: topological sort, CSE, constant folding
            ▼
 flat IR  (text, versioned)  ── e.g.  rmean 1 0 1 50.0
            │
            ▼
 Rust engine (no deps, C ABI via ctypes)
   ├─ batch():  column schedule, node by node, tight loops, columns freed after last use
   └─ Stream:   row schedule, one pass over the nodes per tick, no allocation
            ▲ both call the same kernel `step` functions
```

`signal.explain()` prints the compiled program with the unit of every node and the size of the live state:

```text
signal mean_rev(close: price, vol: volume) -> ratio
  %0   = input vol                          : volume
  %1   = rmean(%0, 50)                      : volume
  %2   = gt(%0, %1)                         : bool
  %3   = input close                        : price
  %4   = ema(%3, 20)                        : price
  %5   = sub(%3, %4)                        : price
  %6   = rstd(%3, 20)                       : price
  %7   = div(%5, %6)                        : ratio
  %8   = const nan                          : ratio
  %9   = where(%2, %7, %8)                  : ratio
  return %9
live state: 87 floats (696 bytes), O(1) work per tick
```

**Kernel details:**

- **Rolling sum/mean**: Neumaier-compensated add/remove, plus an exact recompute each time the ring buffer wraps (amortised O(1)), so drift is bounded instead of growing with series length.
- **Rolling variance/std**: Welford add/remove on values shifted by a pivot, re-centred at each wrap. This is the step that takes the error from pandas' 5e-3 to 9e-14 on high-priced, low-volatility series.
- **Rolling min/max**: a monotonic deque, amortised O(1).
- **`scan`**: the step's state-dependent part compiles to a small nested program (the loop body) with a feedback register per state variable; everything state-free is computed outside it. A recurrence can't be computed a column at a time, so both schedules run the body row by row through the same `tick`, which is why backtest and live still agree bit for bit.
- **Units**: rational exponents over the base dimensions `price` and `volume`. `sqrt(rolling_var(close, n))` is a price again, `price * volume` is notional, and `price / price` is a ratio. Bare numbers take the unit of the other operand in `+ - < where` and are dimensionless in `* /`.

**NaN semantics.** The rules are the same in both engines and match pandas defaults, except for `ewm(span=)`, which skips a NaN as pandas does with `ignore_na=True` but is NaN on that bar, where pandas repeats the last value:
- Windowed operators return NaN until they are full, and while any NaN is inside the window. Time windows instead skip NaNs, as pandas' `rolling("5min")` does (see [Time windows](#time-windows)).
- An infinite value makes `rolling_sum`, `rolling_mean`, `rolling_var`, `rolling_std` and `zscore` over a number of bars NaN while it is in the window, and for up to `n - 1` bars after it has left. Time windows are right again as soon as it leaves.
- An infinite value makes `cumsum`, `expanding_mean` and `expanding_std` NaN for the rest of the run, from the next bar at the latest; in pandas, `cumsum()` stays infinite and `expanding()` skips the value.
- `rolling_count(cond, n)` follows the window rule above: NaN for the first `n - 1` ticks and while a NaN `cond` is in the window.
- `bars_since(cond)` is NaN until `cond` has been true once, and on a tick where `cond` is NaN. A NaN tick does not reset the count but still counts as a tick that passed: `[True, NaN, False]` gives `[0, NaN, 2]`.
- `cumsum`/`cummax`/`ema` return NaN at a NaN tick and leave their state unchanged. `scan` does the same when any state-free value its step reads is NaN, so warm-up can't poison the state.
- Comparisons involving NaN return NaN, not `False`, so `where` stays undefined during warm-up instead of silently choosing a branch. So do `&` and `|`: `a | b` is NaN while `b` is still warming up, even if `a` is true. `either(a, b)` is true as soon as one side is true and `both(a, b)` false as soon as one side is false; each is NaN only when the answer could go either way (pandas' rule for its nullable booleans).
- `crossover` and `crossunder` combine their two comparisons the same way: NaN only while the answer could be true (the first bar, if `a > b` there), where Pine gives false.
- `valuewhen(cond, x)` is NaN until `cond` has been true once (`occurrence + 1` times), NaN if `x` was NaN on that bar (never an older value), and NaN on a tick where `cond` is NaN, which records nothing.
- `vwap(price, volume)`, and `rolling_vwap` over a time window, average the bars that have both a price and a volume. A bar where either is NaN counts for nothing, so a gap in one doesn't pull the average. On such a bar `vwap` is NaN and then carries on, while `rolling_vwap` over a time window still gives the average of the window's other bars (NaN if none has both). `rolling_vwap` over a count of bars follows the window rule above.
- `highest`, `lowest`, `bars_since_highest`, `bars_since_lowest`, `rolling_skew` and `rolling_kurt` follow the window rule; Pine's `ta.highest` and `ta.lowest` may skip `na` values instead. `cumprod` is NaN on a NaN tick and carries on past it, as pandas' is.
- Every NaN a signal outputs has the same bits (`0x7FF8000000000000`, the usual `np.nan`), in backtests and live, on both engines and on every platform. Processors and compilers differ in which NaN a calculation gives (its sign, for instance), so Weir writes them all the same way: a NaN never makes raw output bytes, binary files or their hashes differ between engines or platforms. Snapshots keep the NaNs held in a signal's state exactly as they are.

## Where Weir sits

| | Open | Same code for backtest and live | Live updates in µs | Catches lookahead at compile time | Units |
|---|:-:|:-:|:-:|:-:|:-:|
| pandas / NumPy | ✓ | ✗ | ✗ | ✗ | ✗ |
| Polars | ✓ | ✗ (batch) | ✗ | ✗ | ✗ |
| kdb+/q | ✗ | ✓ | ✓ | ✗ | ✗ |
| DolphinDB reactive engine | ✗ | ✓ | ✓ | ✗ | ✗ |
| Event processing (StreamBase, Apama, Esper) | mostly ✗ | ✓ | ms | ✗ | ✗ |
| Beam / Flink / Pathway | ✓ | ✓ | ms–s | ✗ | ✗ |
| Pine Script / MQL | ✗ (one platform) | n/a | n/a | partial | ✗ |
| **Weir** | ✓ | ✓ (bit-identical) | ✓ | ✓ | ✓ |

To my knowledge, no other tool combines all five of these.

## Installation

Requires Python ≥ 3.11 (for precise error spans), numpy ≥ 1.24 and pandas ≥ 2.0; pip installs both libraries. Polars and pyarrow are optional (see [Input data](#input-data-pandas-polars-arrow)).

```bash
pip install weir-signals    # then: import weir
```

> Weir is published on PyPI as [`weir-signals`](https://pypi.org/project/weir-signals/) because the name `weir` belongs to an unrelated project: `pip install weir` does **not** install this Weir. To try unreleased changes from `main`, install from GitHub (this builds the engine, so it needs Rust; see below):
>
> ```bash
> pip install "git+https://github.com/Dodaflop1/weir"
> ```

`pip install weir-signals` picks a prebuilt wheel with the Rust engine inside, so no Rust toolchain is needed, on:

| OS | Architectures |
|---|---|
| Linux (glibc 2.28+, manylinux) | x86_64, aarch64 |
| macOS | arm64 (Apple silicon), x86_64 (Intel) |
| Windows | x86_64 |

Each wheel works on every Python ≥ 3.11. On any other platform pip falls back to the source distribution and compiles the engine, which needs a Rust toolchain with Cargo 1.78 or newer ([rustup.rs](https://rustup.rs) installs the newest; `cargo --version` shows yours). The same goes for installing from GitHub or from a checkout. To install without Rust, set `WEIR_BUILD_ENGINE=0`: Weir then uses the pure-Python reference engine, which is correct but slow.

Check which engine you got:

```bash
python -c "import weir; print(weir.engine())"   # "rust", or "python" for the reference engine
```

Set `WEIR_ENGINE=python` to force the reference engine. If the Rust engine is missing or fails to load, Weir warns once (a `weir.EngineWarning` saying why) and runs on the reference engine; `WEIR_ENGINE=python` chooses it without the warning.

Before you upgrade, see [what an upgrade may change](docs/explanation/compatibility.md).

### From a checkout

```bash
pip install -e .                   # builds the engine (needs Rust) into python/weir/_lib
# or, without installing:
python scripts/build_engine.py     # cargo build --release, copies the library into python/weir/_lib
export PYTHONPATH=python

python examples/quickstart.py
python -m unittest discover -s tests
pip install -r bench/requirements.txt && python bench/bench.py
```

### Command line

Installing Weir gives you a `weir` command (`python -m weir` also works without installing):

```bash
weir explain W0101            # long-form explanation of an error code
weir check strategy.py        # exit code 1 if any @signal in the file fails to compile
weir run strategy.py --bars bars.csv --run runs/demo   # paper trading: see the guide, docs/guides/paper-trading.md
weir replay runs/demo         # check that the run's backtest gives the same results
weir import-pine script.pine  # a TradingView strategy, translated to a Weir one
```

`weir import-pine` reads a strategy written in Pine Script v5 or v6 and writes it as a Weir file you can read, change, backtest and run live. What it can't translate faithfully it refuses, with the line and the reason. It never downloads or runs a script. See [the guide](docs/guides/pine-import.md). Weir is not affiliated with TradingView.

`weir check` makes lookahead a build failure: run it in CI or a pre-commit hook, and a signal that reads the future can't be merged. It works by importing the file, so it **runs the file's top-level code** (everything except the `if __name__ == "__main__":` block). Only check files you trust. Within a file it stops at the first failing signal, and that signal's report lists all of its errors.

Example pre-commit hook (`.pre-commit-config.yaml`):

```yaml
repos:
  - repo: local
    hooks:
      - id: weir-check
        name: weir check (no lookahead, units consistent)
        entry: weir check
        language: system
        files: ^signals/.*\.py$
```

### Lookahead in pandas code: `weir lint`

`weir lint` reads the pandas code you already have and points at common lookahead mistakes. It never runs or imports the files, so it is safe on a notebook from anywhere.

```bash
weir lint research/ notebook.ipynb                               # exit code 1 if there is a warning
weir lint research/ --format sarif --output weir-lint.sarif      # for GitHub code scanning and other CI tools
weir explain L0102                                               # what a code means, and what to write instead
```

| Code | What it finds | Gives |
|---|---|---|
| L0101 | A negative shift, such as `x.shift(-1)` | a warning; a note for a forward return, a label or a profit |
| L0105 | The next row's date, as in `date.shift(-1) != date` | a warning |
| L0102 | A full-sample statistic, such as `(close - close.mean()) / close.std()` | a note |
| L0103 | A gap filled from after it, by `bfill()` or `interpolate()` | a note |
| L0104 | A centred window, `rolling(n, center=True)` | a note |
| L0151 | A `resample` joined back onto finer rows before its bin has closed | a note |
| L0152 | `merge_asof` with `direction="forward"` or `"nearest"` | a note |
| L0153 | A scaler or model fitted before the data is split into training and test sets | a note |

A warning fails the run. A note is something to check: its rule is right less often, or we haven't seen it often enough to be sure. With `--strict`, notes fail the run too.

**A clean run doesn't mean the code has no lookahead.** The linter finds common patterns written in common ways, and `weir explain L0100` lists what it can't see. Polars code is covered where its method names are the same as pandas'. We tried it on public code and had two AI readers, not people, judge each finding separately. **Right** means that both said the code does what the finding says: it reads a later row, say. It doesn't mean that the result is spoiled. We counted that too: whether the value reaches a feature, a signal, a model or an evaluation. Otherwise it is only a label, a chart or an example.

| | Right | Matters to the result |
|---|---|---|
| L0101, a warning | 47 of 50 | 6 of 50 |
| L0105, a warning | 33 of 33 | 6 of 33 |
| L0103, a note | 55 of 60 | 33 of 60 |
| L0153, a note | 38 of 42 | 37 of 42 |
| L0104, a note | 49 of 60 | 28 of 60 |
| L0152, a note | 30 of 38 | 11 of 38 |
| L0102, a note | 19 of 23 | 10 of 23 |
| L0151, a note | 1 of 3 | 1 of 3 |

So expect most warnings to be about code that is fine where it stands. Look at where the value goes, and silence the ones you meant. The notes were measured on trading code only.

**What it misses:** it found 13 of the 45 mistakes that mattered in 97 files that were read line by line.

Silence a finding with `# weir: ignore[L0102]` on its line, or `# weir: ignore-file[L0102]` at the top of a file. `[tool.weir.lint]` in `pyproject.toml` takes `select`, `ignore`, `exclude` and `notes = false`. From Python, `weir.lint.lint_paths(["research/"])` gives the findings as objects.

## API

**Inputs and outputs** are annotated with `Price`, `Volume`, `Notional`, `Ratio` or `Bool`, or `Time` for timestamps and `Category` for group keys such as a sector.

| Category | Functions |
|---|---|
| Lags and gaps | `lag`, `diff`, `pct_change`, `log_return`, `ffill`, `fillna`, `isnan` |
| Timestamps | an input annotated `Time` (the index, or a column of that name); `t - lag(t, 1)` is a `Duration`; `seconds`, `minutes`, `hours`, `days`; calendar fields `year`, `month`, `day_of_month`, `weekday`, `hour`, `minute`, `minute_of_day`, `local_date` with an IANA `tz=`; sessions `session_open(t, "09:30", tz)`, `session_close(t, "16:00", tz, bar="1h")` (see below), or `session_close(t, bar="1h", calendar="XNYS")` to close on each session's own close, half days included |
| Rolling (window `n`) | `rolling_sum/mean/var/std/min/max`, `zscore`, `rolling_vwap`; `highest(x, n)` and `lowest(x, n)`, Pine's names for `rolling_max` and `rolling_min`; `bars_since_highest(x, n)` and `bars_since_lowest(x, n)`, how many bars ago the window's high or low was (0 on this bar, the most recent bar on a tie; Pine's `ta.highestbars` counts the same way but negative, and may differ on ties and on `na`) |
| Rolling shape | `rolling_skew(x, n)` and `rolling_kurt(x, n)`: pandas' bias-corrected skewness and excess kurtosis (`x.rolling(n).skew()`, `.kurt()`), computed in compensated passes with the mean's rounding removed, within 1e-12 of exact arithmetic (absolute below 1, relative above) even on near-flat windows, prices far from zero and extreme scales, where pandas' own drifts; never past their bounds (`|skew| ≤ √n`, kurtosis `≤ n`). NaN on a window of identical values, where pandas gives 0 and −3. Count windows |
| Rolling order statistics | `rolling_median(x, n)`, `rolling_quantile(x, n, q, interpolation=)` (pandas' `"linear"`, `"lower"`, `"higher"`, `"nearest"`, `"midpoint"`, and `"nearest_rank"`, Pine's `ta.percentile_nearest_rank`), `rolling_rank(x, n, method=, ascending=, pct=)`: the same values as pandas' `rolling(n).median()`, `.quantile()` and `.rank()`, except that an infinity stays a value where pandas reads it as NaN, and that on ARM, pandas' `"linear"` quantile can differ by rounding. Count or time windows |
| Rolling covariance and regression | `rolling_cov(x, y, n)`, `rolling_corr(x, y, n)`, and `rolling_regression(y, n, x=)` with `.slope`, `.intercept`, `.fitted`, `.residual` and `.r2` (without `x=`, x is the bar: `.fitted` is Pine's `ta.linreg(y, n, 0)`). Shifted Welford updates with an exact recompute every `n` ticks, so prices near 1e6 keep 1e-12 relative accuracy. Count or time windows |
| Moving filters | `rolling_meandev(x, n)`, the mean absolute deviation (Pine's `ta.dev`, for CCI); `rolling_weighted(x, weights)`, a fixed-weight moving sum (WMA, SWMA, ALMA, triangular). Count windows |
| Indicators (`from weir import ta`) | `ta.sma`, `ta.ema`, `ta.rma`, `ta.wma`, `ta.tr`, `ta.atr`, `ta.stdev`, `ta.bb`, `ta.kc`, `ta.rsi`, `ta.macd`, `ta.stoch`, `ta.stoch_kd`, `ta.cci`, `ta.dmi`, `ta.percentile_nearest_rank`: TradingView's `ta.*`, with Pine's parameter names and order, so a Pine script ports line for line (`mid, upper, lower = ta.bb(close, 20, 2)`; `tr`, `atr`, `kc` and `dmi` take the high, low and close that Pine reads from the chart as their first arguments). Checked against Pine's reference manual and TA-Lib, not yet against TradingView's own values; three choices depart from the manual (RSI's flat start, CCI on equal values, what a NaN input does), and each docstring names its convention, warm-up and NaN rule. They expand into ordinary operators, so they run on both engines and in `save()`d programs, and take `on=` for a higher timeframe. Golden files pin each definition, its default arguments included, so no change goes unreviewed; from the first release that ships them, a definition never changes |
| Conditions | `bars_since(cond)`: ticks since `cond` was last true (0 on the tick it holds); `rolling_count(cond, n)`: how many of the last `n` ticks had `cond` true. Both take a `Bool` series and return a `Ratio` (see NaN rules below). `crossover(a, b)` and `crossunder(a, b)`: Pine's rule, `a > b` now and `a <= b` on the bar before (a touch then a move through counts); `b` may be a number. `valuewhen(cond, x, occurrence=0)`: Pine's `ta.valuewhen`, the value `x` had the last time `cond` was true (1: the time before, and so on, up to 65,535), in `x`'s unit |
| Time windows | the same functions with a duration instead of `n`: `rolling_mean(x, "5min")`, `rolling_max(x, minutes(30))` (units `us`, `ms`, `s`, `min`, `h`, `d` and `w`, combined as in `"1h30min"`, or a `timedelta`); `ema(x, halflife="30s")`. They read the signal's `Time` input, or `t=` if it has several (see below) |
| Recursive and cumulative | `ema`, `cumsum`, `cumprod` (of a ratio: `cumprod(1 + r)` compounds returns), `cummax`, `cummin`, `expanding_mean`, `expanding_std`, `vwap` |
| Recursive state | `scan(init, step, unit=...)`: latches, trend states, trailing stops, counters (see below) |
| Element-wise | `+ - * / ** abs`, `%`, `log`, `exp`, `sqrt`, `sign`, `minimum`, `maximum`, `clip`, `where`; `floor(x)`, `ceil(x)` and `round(x, decimals)` (also `math.floor`, `math.ceil`, `x.round(d)`). `%` follows Python and pandas: the result has the divisor's sign, so `-5 % 3` is 1 (Pine gives −2), and `x % 0` is NaN. `round` follows numpy and pandas: halves go to the even neighbour, `round(2.5)` is 2 (Pine gives 3), and `round(2.675, 2)` is 2.68 as in pandas (Python's `round` of a plain float gives 2.67), and a value too large to scale, `round(1e300, 15)`, is infinite, as in numpy. A ticked price becomes a plain price in `floor`, `ceil` and `round`; to round onto another grid use `retick` |
| Logic | `> >= < <= == !=`, `&`, `|`, `~`; `either(a, b, ...)` and `both(a, b, ...)`, "or" and "and" that don't get stuck on NaN (see NaN rules below) |
| pandas-style methods | `x.shift(k)`, `x.diff()`, `x.round(d)`, `x.rolling(n).mean()`, `x.rolling(n).median()`, `.quantile(q)`, `.rank()`, `.corr(y)`, `.cov(y)`, `.skew()`, `.kurt()`, `x.rolling("5min").mean()`, `x.ewm(span=n).mean()` (pandas' `adjust=False`), `x.ewm(halflife="30s", times=t).mean()`, `x.where(c)`, `x.ffill()`. A pandas setting Weir doesn't compute is an error, never ignored: `rolling(n, min_periods=)` other than `n` (1 on a time window), `ewm(min_periods=)` other than 0 or 1, `adjust=True` with `span=`, `adjust=False` with `halflife=`, `ignore_na=False` with `span=`, `ignore_na=True` with `halflife=`, and `alpha=` or `com=`. A positional `ewm(10)` is refused too: pandas reads it as `com=10`, and Weir used to read it as `span=10`, so write `span=10` (pandas' `com=10` is `span=21`). On NaN, `ewm(span=)` is pandas' `ignore_na=True`, not its default: a NaN tick is stepped over as if it weren't there, and its own output is NaN where pandas repeats the average. `ewm(halflife=, times=)` is pandas' default, `ignore_na=False` |
| Many instruments | `cs_rank(x, pct=)`, `cs_demean`, `cs_zscore`, `cs_mean`, `cs_sum`, `cs_count`, `cs_top(x, n)`, `cs_bottom(x, n)`, `cs_quantile(x, q)`, `cs_median`, `cs_std`, `cs_winsorize(x, q)`, `cs_bucket(x, k)`, `cs_regression(y, x)`, `cs_residual(y, x)`, each with optional `by=` (a `Category`), `among=` (a `Bool` filter) and `min_count=`, on a panel of instruments (see below) |
| Adjusted prices | an adjusted price: `adjusted(close)`, `adjusted(close, dividends=True)`, `adjusted(volume)`, `adjusted(close, method="difference")`, `as_traded(x)`; `AdjustedPrice`, `AdjustedVolume` and `BackAdjustedPrice` for data a vendor already adjusted; `weir.actions.events`, `unadjust`, `from_factor` (see [Adjusted prices](#adjusted-prices-splits-dividends-and-rolls)) |
| Composition | calling a `@signal` inside another inlines it, with its units checked |
| Several outputs | `return {"z": z, "entry": z < -2}`: `backtest` returns a DataFrame and `update` a dict; work shared between outputs is computed once. Annotate with `-> {"z": Ratio, "entry": Bool}` to have the units checked |
| Portfolios | `@portfolio(capital=, costs=, fills=, long_only=, max_gross=, cash_buffer=, borrow_pct=, min_notional=)` returning `Weights(w, rebalance=, lot=)`; a `PortfolioResult`; `.live(universe=)` steps with `intents`, `expected_fills`, `delist_closes` (see [Portfolios](#portfolios-target-weights-and-shared-cash)) |
| Models | `@training_set` returning `TrainingSet(features=, labels=)`; `lead` and `weir.labels` (`fwd_return`, `triple_barrier`) for labels; `.frame(data, bar=)`, `.features`; `weir.ml`: `PurgedKFold`, `PurgedWalkForward`, `cross_validate`, `walk_forward_predict` (see [Training a model](#training-a-model-labels-that-cant-leak)) |
| Strategies | `@strategy` returning `Orders(entry=, entry_type=limit(price) / stop(price) / stop_limit(stop, limit), expire=, cancel=, exit=, exit_on_close=, stop= (a level or `trail(distance, activate=)`), target=, breakeven= (a level or `Breakeven(trigger, offset=)`), exits_on_fill_bar=, when_in_position=, frozen=, size=, pyramiding=)`; `exit=part(x)` and `target=[leg(level, x), ...]`, exits in pieces; sizing `units`, `contracts`, `notional`, `percent_of_equity`, `risk`, with `size_at="decision"` and `lot=`; a parameter `trade: Trade`, the strategy's own trade; `Costs(commission_pct=, commission_per_unit=, commission_per_order=, slippage=, half_spread=, slippage_ticks=, half_spread_ticks=, slippage_pct=, half_spread_pct=, max_age=)`, costs by time of day (`by_time`) or from a column (`Orders(costs=)`); `res.costs()`; `res.excursions(data)`; `res.trades_by_entry()`; `from_entry(r)`; `sleeves=n` for many instruments (see below); `account_rules=AccountRules(calendar=, tz=, daily_loss=DailyLoss(...), max_drawdown=MaxDrawdown(...), max_contracts=, max_trades_per_day=, flat_by=, target=, min_days=, max_day_share=, on_pass=, path=, start=)` from `weir.account_rules`, with `res.evaluation` (see [Prop-firm evaluation rules](#prop-firm-evaluation-rules)) |
| Evaluation (may look ahead) | `weir.research.forward_returns`, `weir.research.information_coefficient`, `weir.research.stats`, `weir.research.random_entry_control` (does a strategy's timing beat random entries with the same exits and costs?), `weir.research.fragility` (which small, realistic stresses break it?); overfitting statistics on a returns matrix: `deflated_sharpe`, `effective_trials`, `pbo`, `walk_forward`, `random_settings`, `ic_series`; `weir.sweep` to run the search (see [Research](#research-is-the-best-setting-luck)) |

### Input data: pandas, Polars, Arrow

`backtest`, `live().warmup` and strategies take a pandas DataFrame, a **Polars DataFrame**, a **pyarrow Table or RecordBatch**, a dict of columns (numpy arrays, pandas, Polars or Arrow columns), or keyword columns. Inputs are matched to columns by name. A name that the program reads and the data has twice is an error, in event and actions tables too.

- **No copy when there's nothing to convert.** A column that is already float64, with no nulls, in one chunk is handed to the engine in place (a NaN value is data, not a null, so it doesn't stop this). Anything else (integers, float32, booleans, nulls, several chunks) is converted once, with nulls becoming NaN.
- **Timestamps** for a `Time` input come from the column of that name: a Polars `Datetime` or Arrow `timestamp` in any unit (`s`, `ms`, `us`, `ns`) and any time zone, read as the instant it denotes (sub-microsecond parts are floored, as for pandas). A naive timestamp is taken as UTC. They are validated exactly as for pandas: a null is an error (like NaT) and they must never go backwards. Polars and Arrow frames have no index, so the timestamp must be a column.
- **Results come back in the input's own library.** A signal returns a `polars.Series` (or a `polars.DataFrame` for several outputs) for Polars input, and a `pyarrow.Array` (or `pyarrow.Table`) for Arrow input. A strategy's `Result` (`bars`, `trades`, `equity`) is **always pandas**, whatever the input, because its statistics and trade list are built on pandas; its `bars` then have a plain integer index, so `stats()` counts each bar as one period: pass `periods=`, the number of bars in a year.
- **Other kinds of times in a pandas index.** Arrow timestamps, as `pd.read_parquet(..., dtype_backend="pyarrow")` gives, Python's `date` and `datetime` objects, and periods give the same results as a `DatetimeIndex`. `datetime` objects whose offset from UTC changes, as at a clock change, become UTC times, so `stats()` then uses UTC days. A period counts from its start. The tables of a strategy or a portfolio then have a `DatetimeIndex`; a signal's output keeps the index of your data.
- **Dates written as text.** Turn them into real times first, with `df.index = pd.to_datetime(df.index)`. With text in the index, `stats()` counts every bar as one business day. For daily bars of a stock that is about right, but the Sharpe ratio of hourly bars comes out far too low, and that of weekly or monthly bars far too high. If all the dates are written like `2024-01-31` or `2024-01-31 09:30`, a strategy or a portfolio warns where that count is far off (W0983), and data that is newest first is refused. In another form, such as `31/01/2024`, neither is noticed.

Polars and pyarrow are optional: Weir never imports them itself, it only recognises their objects when you pass them. `pip install "weir-signals[polars]"` or `"weir-signals[arrow]"` installs them alongside Weir.

## Timestamps and calendar rules

Annotate an input `Time` and Weir reads it from the DataFrame's index (or a column of that name; for Polars and Arrow input, see [Input data](#input-data-pandas-polars-arrow)); in live trading, pass it to `update`. Timestamps must never go backwards (several ticks may share a microsecond), and an out-of-order tick is rejected before it touches any state.

```python
from weir import Time, Price, Ratio, Bool, signal, lag, fillna, where, local_date, weekday, minutes

@signal
def session(t: Time, close: Price) -> {"new_day": Ratio, "monday": Bool, "gap": Bool}:
    ny = "America/New_York"
    d = local_date(t, ny)
    return {
        "new_day": fillna(where(d != lag(d, 1), 1.0, 0.0), 1.0),  # first bar of each New York day
        "monday": weekday(t, ny) == 0,
        "gap": t - lag(t, 1) > minutes(5),                        # a missing bar
    }

session.backtest(df)                     # t comes from df.index
session.live().update(t=ts, close=101.5)
```

- **Calendar fields use real time zones.** They follow daylight saving time through `zoneinfo`, and both engines and the live path agree bit for bit, including on the DST transitions of 20 test zones.
- **Time has its own type.** `t - t` is a `Duration`, `t + minutes(5)` is a `Time`, and `t + t`, `t * 2` or a bare `t + 300` are compile errors (W0205).
- **Sessions come from the clock, never from the next row.** `session_open(t, "09:30", tz)` is true on the first bar of each local day at or after 09:30. `session_close(t, "16:00", tz, bar="1h")` is true on the first bar whose end (start plus the bar length) reaches 16:00, so it is known when that bar opens. The pandas habit, "the last bar is the one where the next row starts a new day", reads the future and is error W0105. A day that closes early has no bar reaching 16:00, so its session close does not fire; `session_close(t, bar="1h", calendar="XNYS")` takes each session's close from an exchange calendar instead, half days included.

### Time windows

On irregular data (ticks, or bars with gaps), a window can span a length of time instead of a number of ticks:

```python
from weir import Time, Price, Volume, Ratio, signal, rolling_mean, rolling_std, rolling_vwap, ema

@signal
def tick_z(t: Time, price: Price, size: Volume) -> Ratio:
    fair = rolling_vwap(price, size, "5min")         # the ticks of the last 5 minutes
    trend = ema(price, halflife="30s")               # weights halve every 30 seconds
    return (trend - fair) / rolling_std(price, "5min")
```

- **pandas' semantics.** A window covers `(t - 5min, t]`, closed on the right like `Series.rolling("5min")`, and skips NaNs (`min_periods=1`): it is NaN only when it holds no value (`rolling_var`/`std` need two). `ema(x, halflife=)` is `ewm(halflife=, times=t).mean()` step for step, including NaN ticks, where the average carries on. Tested against pandas on gaps, bursts of ticks in the same microsecond, ticks exactly on the window edge, and empty windows.
- **Which timestamps.** The window reads the signal's `Time` input. A signal with several passes `t=`: `rolling_mean(x, "5min", t=t_exchange)`. Without a `Time` input it is a compile error (W0207).
- **Live state** holds the ticks inside each window and evicts them as they leave, so it is bounded by the window, with amortised O(1) work per tick. Both engines and both schedules agree bit for bit.

### Higher timeframes

A 15-minute strategy filtered by the daily trend is the classic way a backtest cheats. In pandas, `df.close.resample("1D").last()` labels each day by its start, so once joined back onto the 15-minute rows the day's close appears at 00:00, a whole day before it is known. In design 0018's prototype, on BTC/USDT 15-minute bars for 2023–2025, a "daily close above its 20-day SMA" filter had a Sharpe of **+4.59** (+8,635%) with that join, and **+0.81** (+90%, below buy-and-hold's +1.43) done correctly. (These are the prototype's numbers, computed outside Weir; the case study's own run comes in a later phase.)

`timeframe` makes the correct version the only one you can write:

```python
from weir import Time, Price, Bool, signal, timeframe, rolling_mean

@signal
def daily_trend(t: Time, close: Price) -> Bool:
    day = timeframe("1D", bar="15min")          # UTC days, 00:00 to 00:00
    d_close = day.last(close)                   # the last *completed* day's close
    return d_close > rolling_mean(d_close, 20)  # a 20-day SMA: it steps once per day
```

- **A higher bar is visible only once it has closed.** A row's timestamp is its bar's start, and a day closes on the first row whose end reaches midnight (`t + bar >= end`). That is the 23:45 bar, so the day's values are in that bar's outputs, computed at 00:00, and an order decided there fills at the 00:00 open. If the 23:45 bar is missing, the day closes on the next row that arrives, before that row counts. Live works the same way: it knows from the bar's own timestamp, never by waiting for the next row.
- **Accessors:** `first`, `last`, `max`, `min`, `sum`, `count`, `ohlc(open, high, low, close)`, plus `closed` (true on the closing rows), `start`, `end` and `date`. NaNs are skipped as in pandas, a day with no rows makes no bar, and a stream that starts mid-day drops that partial first day.
- **The developing bar has its own name.** `day.so_far.max(high)` is today's high so far, including this bar. It can't pass for a completed bar: an indicator on the daily clock that reads it is error W0213.
- **Indicators on the daily clock.** Every value has a clock. `lag`, `rolling_*`, `ema`, `scan`, `bars_since` and time windows whose inputs tick on `day` step once per day: `lag(day.last(close), 1)` is the day before yesterday's close, and `rolling_mean(d_close, "30d")` spans 30 days by label. Stateless combinations (`close > d_close`) run on every bar and read the held value. A stateful op whose input mixes clocks (`rolling_mean(day.last(close) - close, 20)`: 20 of what?) is error W0211 until you write `on=day` or `on="bar"`.
- **`bar=` is a declaration about the data.** A backtest checks that no two rows are closer than `bar` and raises otherwise, and live rejects such an update. Bars that straddle a boundary (15-minute bars stamped at :07, or hourly bars at :00 on a 09:30 open) warn W0909.
- **Calendars.** The default, `"24/7"`, closes days at 00:00 UTC and weeks on Monday 00:00 UTC; `tz=` gives local days, weeks and months instead (`timeframe("1D", tz="America/New_York", bar="1h")`: 23-, 24- or 25-hour days). Exchanges come from the optional `exchange_calendars` package (`pip install "weir-signals[calendars]"`), with their holidays and half days; `"FX"` is built in; `Calendar` describes your own:

  ```python
  from weir import Calendar, timeframe

  # inside a @signal:
  rth = timeframe("1D", calendar="XNYS", bar="30min")    # 09:30-16:00 New York; a half day closes on the 12:30-13:00 bar
  nq = timeframe("1D", calendar="CMES", bar="1h")        # 17:00-16:00 Chicago; Sunday evening is Monday's session
  fx = timeframe("1W", calendar="FX", bar="1h")          # Sunday 17:00 to Friday 17:00 New York
  mine = Calendar.session("Asia/Tokyo", "09:00", "15:30", breaks=("11:30", "12:30"),
                          holidays=["2025-01-01"], early_closes={"2025-12-30": "11:30"})
  tse = timeframe("1h", calendar=mine, bar="30min")      # hours from the open, a new run after the break
  ```

  A `"1D"` bar is one session, and `day.date` is its **trading date**: for futures and FX, the date the session ends, as the exchanges label it. A fixed period (`"1h"`) cuts each session from its open, the last piece cut at the close. `"1W"` and `"month"` span the sessions of an ISO week or a month, so a week with a Friday holiday closes on Thursday's last bar. Rows outside every session (pre-market, a lunch break, the CME's 16:00-17:00 break, weekends) belong to no bar, on every timeframe, weekly and monthly included: they move the clock (a bar whose last row is missing closes on them) but count in nothing, and `so_far` is NaN there. `hours="extended"` includes the pre- and post-market of a `Calendar` that defines them (`Calendar(..., extended=...)`). A calendar compiles into a table of bucket bounds over its range (trading dates from 2000 to 2035 for an exchange code, clipped to what `exchange_calendars` supports for it; 1970-2099 by default for yours); a row outside it is an error in backtests and live, never a guess. The ranges are fixed, never relative to today, so a saved program, whose fingerprint includes its calendar, is the same program tomorrow. `Calendar.exchange("XNYS", start="2015-01-01", end="2026-12-31")` picks another range; holidays far ahead are only as good as the calendar package's rules for them.
- **Panels and `fresh`.** On a panel each instrument has its own timeframe state and steps on its own rows: one whose closing bar is missing completes its day on its next row, and one with no rows on a day has no bar for that day. `day.fresh` is true where an instrument's last completed bucket is the latest bucket of the calendar that has ended by the row's end (`t + bar`). It reads only that instrument's rows and the calendar. As a cross-section's filter, it means a cross-section never ranks one instrument's yesterday against another's day before:

  ```python
  from weir import Time, Price, Ratio, signal, timeframe, cs_rank, lag

  @signal
  def daily_rank(t: Time, close: Price) -> Ratio:
      day = timeframe("1D", bar="1h")
      d_close = day.last(close)
      return cs_rank(d_close / lag(d_close, 5) - 1.0, among=day.fresh)   # stale instruments are left out
  ```

  `fresh` is false before an instrument's first completed bucket, and from the end of a bucket in which it had no row until it completes a later one. Holidays and weekends that the calendar knows aren't buckets, so they don't make an instrument stale. A program that reads `fresh` saves as IR 13. See [`examples/daily_filter.py`](examples/daily_filter.py) (a strategy with sleeves) and [`examples/daily_portfolio.py`](examples/daily_portfolio.py) (a portfolio with `rebalance=day.closed`).
- **What's built:** every calendar above, on both engines, for single instruments and panels, `fresh` included. `engine="auto"` runs these signals on Rust, bit for bit as Python, snapshots included, and `save()` writes them as IR 12 (IR 13 with `fresh`) with their calendar tables over the calendar's whole range, compressed into runs of evenly spaced sessions (a one-minute `"FX"` calendar for 1970-2099, 49 million buckets, is 65 kB), so a Rust process runs them with no Python and no time-zone database ([design 0018](docs/design/0018-timeframes.md), §5.2, §13 and §14). The table is part of the program's fingerprint: a revised calendar makes a different program. The same goes for `session_close(..., calendar=)`, whose calendar is part of the program's identity. So an `exchange_calendars` upgrade that revises a schedule can make a live snapshot taken before it unloadable (`WrongProgramError`): restart such a stream by replaying its history (`live.warmup(log)`).
- **Tested** on both engines against `pandas.resample(label="left", closed="left")` shifted to each closing row, and against cumulative group ops for `so_far`, with causality, prefix and backtest == live checks on random programs and data with gaps and NaNs. Calendars are tested against `exchange_calendars`' own schedules (XNYS, CMES, XLON), against pandas' local time in 20 zones around every DST change from 2000 to 2030 (Lord Howe's 30-minute shift included), and on random calendars with sessions across midnight, breaks, holidays, half days and late opens. Planted bugs (the developing bar used as the completed one, a close one bar late, a schedule that repaints, a batch path that resamples and forward-fills, a futures session labelled by the day it opens, a half day closed at 16:00, DST as a fixed offset) are each caught. Rust == Python bit for bit on the random programs, saved tables decode to the calendar's buckets exactly, and golden files pin what saved programs compute on UTC, New York across DST, XNYS (a half day), CMES (Sunday evening) and XHKG (lunch breaks). `fresh` is tested on random panels against an oracle built from each instrument's rows and the calendar, with Rust == Python on the dense and the long layout, backtest == live, each instrument equal to itself run alone, prefixes, causality and snapshots, and a golden panel; planted bugs (`fresh` read from another instrument's rows, true only for the instrument that had the closing row, left out of a snapshot, held for one bucket length) are each caught.

## Event inputs: data published at a time

Much of the data beyond price bars arrives as **events**: an earnings report, a perpetual future's funding rate, the VIX's daily close. Each has two times: the period it describes (the third quarter; the eight hours before a funding payment) and the moment it became public (the press release at 16:05 on 24 October; the payment at 08:00). The usual pandas join uses the first, so the backtest trades on news before it existed. On Binance's BTC and ETH perpetuals for 2023–2025, a filter that holds the perpetual while the last funding rate is at or above 0.01% has a Sharpe of **+0.08** and **+0.30** when each rate is used from the moment it was paid, and **+1.15** and **+2.31** when each rate is labelled by the start of the eight hours it covers ([the case study](case-studies/crypto-intraday/#funding-rates-the-naive-join-design-0023); data: Binance Vision, CC BY-NC-SA 4.0).

You declare an event input in the signature and pass its table, and Weir joins each row from the moment it became known:

```python
from weir import Costs, Events, Orders, Price, Ratio, Time, fillna, percent_of_equity, strategy, where

@strategy(size=percent_of_equity(100), costs=Costs(commission_pct=0.04), bar="1h")
def funding_filter(t: Time, open: Price, high: Price, low: Price, close: Price,
                   funding: Events(rate=Ratio, mark=Price, bar="1h")) -> Orders:
    hot = funding.rate >= 0.0001                         # the last rate paid, from the moment it was paid
    return Orders(entry=where(hot, 1.0, 0.0), exit=~hot,
                  funding=fillna(funding.new_sum(funding.rate * funding.mark), 0.0))  # what each payment costs

res = funding_filter.backtest(bars, funding=payments)   # payments: known_at, rate, mark
res.events["funding"]                                    # the bar on which each payment became visible
```

- **The table** needs `known_at`, the moment each row became public, and a column for each declared field. On many instruments it also needs `instrument`, unless it applies to all of them (`scope="global"`, for a macro release).
- **When a bar sees an event.** A bar sees an event once the bar has ended at or after `known_at` (plus an optional `delay=`), and an order decided there fills at the next open. A payment at exactly 08:00 is seen by the 07:00–08:00 bar; one stamped 08:00:00.008 by the next bar. A market-on-close exit may only use events known when its bar opened (`funding.at_open`).
- **There is no way to join on the period** a report covers: it is only a value you can read.
- **Counting in events, not bars.** `lag(funding.rate, 3)` is the rate three payments ago, however many bars that spans. You can also read `age` (time since the last event), `count`, `arrived`, `new_sum` (the total of the events that arrived on this bar), and for revised reports `first`, `latest` and `period_ago`.
- **`res.events`** lists every event with the bar on which it became visible (`signal.event_rows(...)` for a signal). Check it first when a backtest looks too good.
- **Funding** for a perpetual is charged straight from the payments, as above, with exactly the result of `weir.margin.funding_per_bar`.
- It runs on both engines (`engine="auto"` picks the fast Rust one), for one instrument or many, in backtests and live, and `save()` writes it for Rust and C. Parameter sweeps don't take event inputs yet.

### Dates, time stamps and the common traps

Weir enforces the timing once the time stamps and the declaration are right. It can't tell whether a stamp is honest, so these are yours to get right:

- **A date is not a time.** `pd.to_datetime("2024-10-24")` is midnight, so a report published after that day's close is seen all day before it came out. Keep dates as dates and declare what they mean: `Events(..., dates="end", tz="America/New_York")` reads a date as the end of that day in New York. A column of dates without it is refused, and so is a column of several times all at midnight, since that is usually dates in disguise; if your data really was published at midnight, declare `real_midnights=True`.
- **A 16:00 stamp on a value published at 16:15.** The VIX and index options close at 16:15 New York time, after stocks. Stamped 16:00, the value leaks into the 16:00 bar. Stamp the real time, or use `dates="end"`.
- **Daily stock bars end at the close, not at midnight.** Declare `bar="session", calendar="XNYS"` (holidays and half days need `pip install "weir-signals[calendars]"`), and stamp each day's bar at its open with `weir.calendars.restamp_daily(bars, "XNYS")`. A report at 16:05 on day D is then seen on day D+1's bar and fills at the open of D+2, as it would live.
- **Restated figures.** A vendor's "latest" table holds revised figures stamped with the first report's date. Say which kind of table you have: `vintage="pit"` (each revision is a later row) or `vintage="restated"`, whose values can't reach an order (W0220) unless you opt in with `restated="allow"`, which marks every result as not point in time.
- Vendors' times are used as given, never rounded. `bar=` must be the bars' real length: bars closer together than `bar=` are refused, but a `bar=` shorter than the real spacing can't be detected, so getting it right is yours.

### Live

```python
live = funding_filter.live()
live.warmup(history, funding=past_payments)                       # history, with its events
live.event("funding", known_at=ts, rate=0.0001, mark=97_000.0)     # push each event as it arrives
step = live.update(t=bar_t, open=..., high=..., low=..., close=...)  # sees it if the bar ends at or after ts
```

- Call `update` once the bar has ended; if the clock says it came early, Weir warns (W0919).
- An event that arrives too late for its bar is applied at the next bar and reported (W0917), never dropped. For a strategy that reads `at_open`, an event pushed after its bar opened is late too.
- Give each event once. If a second `warmup` gets an event that the live run already had, it counts again, sometimes without a warning, or the table is refused. Only the splits, dividends and rolls in an `actions` table can be given again.
- `backtest(live.log, funding=live.event_log["funding"])` reproduces the live run exactly, and snapshots keep events still waiting.
- With a `scope="global"` input, the instruments in one live update must end their bars at the same time, and also start them at the same time if the strategy reads `at_open`; otherwise that update is refused. A backtest has no such rule.

### Signals from option markets: the VIX

Weir doesn't trade options, but numbers computed from them, such as the VIX, are event inputs like any other ([design 0041](docs/design/0041-options-scope.md)). Cboe's daily file gives one close per date:

```python
vol: Events(vix=Price, bar="session", calendar="XNYS", dates="end", tz="America/New_York")
```

Day D's VIX closes at 16:15, after day D's bar ends at 16:00, so it first appears on the next session's bar (Monday's for a Friday close): a strategy decides at D+1's close and fills at the open of D+2. Stamping the real 16:15 time gives the same trades here. [`examples/vix_regime.py`](examples/vix_regime.py) shows what leaks with a 16:00 stamp, with dates left as midnight, and with pandas' close-to-close `shift(1)` and same-day backtests, and reads a Cboe file you download (`--csv`). [`examples/earnings_drift.py`](examples/earnings_drift.py) does the same for earnings on synthetic data: Sharpe +3.64 joined correctly, +4.59 joined on the quarter's end.

### Adjusted prices: splits, dividends and rolls

When a company splits its shares, data vendors rewrite its whole price history to match. On 7 October 2026 SXTC traded between $1.87 and $9.59. After a 1-for-100 reverse split on 26 October, Yahoo shows that same day as $187 to $959. A rule such as "only stocks under $20" run on those prices skips SXTC on 7 October because of something that happened 19 days later. That is looking into the future, and it can make a backtest look better or worse than it really was.

Weir keeps two things apart: the prices that really traded, and a table of splits, dividends and futures rolls. From them it builds the adjusted prices itself, using each split, dividend or roll only from the first bar at or after both its effective date and its announcement:

```python
import pandas as pd
import weir
from weir import Orders, Price, Time, adjusted, as_traded, ema, strategy, units, where

@strategy(size=units(100))
def pullback(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
    a = adjusted(close)                         # continuous across splits
    trend = ema(a, 20) > ema(a, 50)             # compares adjusted with adjusted: fine
    cheap = (close >= 2) & (close <= 20)        # the price that really traded: fine
    return Orders(entry=where(trend & cheap, 1.0, 0.0), stop=as_traded(ema(a, 50)))

table = pd.DataFrame({"instrument": ["SXTC"], "effective": ["2026-10-26"], "kind": ["split"], "value": [0.01]})
actions = weir.actions.events(table, tz="America/New_York")   # a date means the start of that day in New York
res = pullback.backtest(bars, actions=actions)
```

The table has a row per action: `kind` is `"split"` (`value` is new shares per old: 0.01 for 1-for-100), `"dividend"` (cash per share) or `"roll"` (new contract's price over the old), and an optional `announced` column says when it became known. A table whose times are timestamps rather than dates needs no time zone, and can be passed straight as `actions=table`.

- **Daily bars without a time zone.** Weir reads their midnights as UTC, and a day in New York starts at 04:00 or 05:00 UTC. With `tz="America/New_York"`, a split dated 10 June then takes effect on the bar of 11 June, and a 2-for-1 split shows a fall of 50% on 10 June that never happened. Give such bars the exchange's zone first, with `bars.index = bars.index.tz_localize("America/New_York")`, or read the table with `tz="UTC"`.
- **What an adjusted price is good for.** Returns, ratios, trends and indicators: anything that compares adjusted prices with each other. Their answer is the same whatever day the data was adjusted to.
- **What it is refused for.** Comparing it with a fixed number (`adjusted(close) > 5`) or with a real price, ranking it across instruments, or handing it to the broker as a stop, target or limit. Each is a compile error (W0214, W0215) that says what to write instead.
- **`as_traded(x)`** turns an adjusted value back into a price in the shares trading on that bar, as a chart drawn that day would show it, so a moving average across a split can be a stop.
- **Vendor data.** Data that is already adjusted can be marked `close: AdjustedPrice`; then a fixed-price rule is refused as lookahead. `weir.actions.unadjust(bars, actions, as_of=...)` turns such data back into the prices that traded, and `weir.actions.from_factor(...)` reads a vendor's adjustment column into a table.
- **Futures rolled by price difference.** `adjusted(close, method="difference")` subtracts the price gap of each roll instead of dividing by a ratio (often called Panama or back-adjustment). Its table has rolls with `method` set to `"difference"` and `value` the new contract's price minus the old's, which can be negative. Moves in points are right across a roll, but ratios are not, and such a price can even go below zero. So it has its own type: you can subtract two of them, average them, compare them with each other and shift them by a price, and the result in points or an indicator is a normal value. A return, a logarithm or any fixed level, 0 included, is a compile error (W0214), and so is handing it to the broker (W0215); `as_traded(x)` turns it into a price of the contract trading on that bar. A vendor's back-adjusted series is marked `close: BackAdjustedPrice`. One program uses one method ([design 0020](docs/design/0020-adjusted-prices.md), §15).
- **Live.** `live.event("actions", "SXTC", known_at=..., effective=..., split=0.01)` adds a split as it is announced. One that arrives late is applied at the next bar and reported (W0917), and the replay of the live log gives the same results. You can give `warmup` the whole actions table each time: each action counts once. To correct an action you already gave, start a new live object with all the history. Weir refuses a corrected split or roll when it can tell, but not always, and it often can't tell a corrected dividend from a new one: both can then count. An action removed from the table still counts.
- **Both engines and saved programs.** Programs with adjusted prices run on the Rust engine as on the Python one, bit for bit, and `save()` writes them as IR 18 or later (the IR of the newest feature a program uses: `dividends=True` makes it IR 20), so they also run from Rust and C with no Python, in backtests and live.
- **Pending actions.** Each instrument holds up to 8 actions that are announced but not yet effective. A live update that would leave more is refused and changes nothing, and a backtest stops at the same row; `live.reserve_actions(n)` and `backtest(..., reserve_actions=n)` allow more.
- **The broker rescales across splits.** On the bar where a split of q new shares per old takes effect, a strategy or portfolio that uses the result of `adjusted()`, or has `splits=True`, holds q times the shares with its average price, stop, target and resting orders divided by q; cash and equity don't change, and trades get a `split_ratio` column. The bar's split is the input `_split`, which a backtest derives from `actions=` ([design 0020](docs/design/0020-adjusted-prices.md), §13). A futures strategy's broker rolls its own position into the next contract (see Futures below), so it never warns W0217.
- **Cash dividends in the broker.** With `@strategy(dividends="cash")` or `@portfolio(dividends="cash")`, a long is paid each dividend in cash and a short pays it, on the ex-date's bar, on the shares held before that bar's open: shares bought at that open get nothing, and shares sold at it still do. The money counts in the trade's profit, and the trade list shows it in a `dividends` column; stops, targets and resting orders don't move. The dividends come from the same `actions=` table (it also turns `splits=True` on), or from a `_cash` column. Live, two pushes of different amounts for one ex-date are two dividends, and both are paid: to correct an amount, give the right `_cash=` on the ex-date's `update` instead of pushing again. Without it a dividend pays nothing, as on TradingView: when a share falls by the $5 it pays out, an account that holds 100 shares shows a loss of $500. Either way, use `adjusted(close, dividends=True)` in your rules, so that the drop isn't read as a real fall; that alone pays the account nothing ([design 0020](docs/design/0020-adjusted-prices.md), §14).

## Recursive state: `scan`

Some rules depend on their own previous value: a latch that stays set until something resets it, a trailing stop that only ratchets one way, a count of bars since an event. `scan(init, step)` expresses them. `step` receives the previous state and returns the new one:

```python
from weir import scan, where, maximum, minimum, lag

@signal
def oversold_latch(close: Price) -> Bool:
    rsi = ...
    return scan(False, lambda zone: where(rsi < 30, True, where(rsi > 50, False, zone)))

@signal
def trailing_stop(close: Price, atr: Price) -> Price:
    up, down = close - 3 * atr, close + 3 * atr
    def step(stop, trend):                       # two state variables
        stop = where(trend > 0, maximum(stop, up), minimum(stop, down))
        flip = where(trend > 0, close < stop, close > stop)
        return where(flip, where(trend > 0, down, up), stop), where(flip, -trend, trend)
    stop, trend = scan((0.0, 1.0), step, unit=(Price, Ratio))
    return stop
```

- **It is still causal by construction.** The step only ever sees the previous state and current values, so lookahead inside it is a compile error like anywhere else.
- **The unit is checked.** The state keeps one unit for life (`unit=`, defaulting to `Bool` for `True`/`False` and `Ratio` otherwise). A step that turns a price state into a ratio is error W0204.
- **O(1) per tick.** `explain()` shows the loop body nested under the `scan` node.

The [TradingView case study](case-studies/tradingview-strategies/) uses it for EWO's oversold latch, and [`ut_bot.py`](case-studies/tradingview-strategies/ut_bot.py) ports UT Bot's self-referencing ATR trailing stop, checked bar for bar against a transcription of the Pine script.

## Many instruments: panels and cross-sections

A backtest takes many instruments at once: a DataFrame indexed by (timestamp, instrument), or one wide DataFrame per input (timestamps × instruments; a Series indexed by instrument is a per-instrument constant). Each instrument runs on its own rows with its own state, so `lag(close, 1)` is that instrument's previous bar, and a signal without `cs_*` operators gives every instrument exactly what it gives on that instrument's own frame. The result is indexed by (timestamp, instrument).

The `cs_*` operators compare instruments with each other at the same timestamp:

```python
from weir import signal, Price, Volume, Ratio, Category, cs_zscore, cs_demean, cs_top, lag, log, rolling_mean

@signal
def sector_momentum(close: Price, volume: Volume, sector: Category) -> Ratio:
    mom = log(lag(close, 21) / lag(close, 252))                 # each instrument, its own bars
    liquid = rolling_mean(close * volume, 20) > 1e6             # a causal universe filter
    return cs_zscore(cs_demean(mom, by=sector, among=liquid), among=liquid)

z = sector_momentum.backtest(df_long)                           # df indexed by (timestamp, instrument)
z = sector_momentum.backtest(close=wide_close, volume=wide_vol, sector=sector_by_ticker)
```

| Operator | Result | Unit |
|---|---|---|
| `cs_rank(x, pct=False)` | rank, 1 = smallest; ties get the average rank (pandas `method="average"`); `pct=True` gives `rank / count` | ratio |
| `cs_mean(x)`, `cs_sum(x)` | mean and sum over the cross-section | `x`'s unit |
| `cs_demean(x)` | `x - cs_mean(x)` | `x`'s unit |
| `cs_zscore(x)` | `(x - mean) / std` with the sample std (`ddof=1`, like pandas); NaN with fewer than 2 values or no spread | ratio |
| `cs_count(x)` | how many instruments are in the cross-section | ratio |
| `cs_quantile(x, q)`, `cs_median(x)` | the `q` quantile over the cross-section, as pandas; `interpolation=` as in `rolling_quantile` | `x`'s unit |
| `cs_std(x)` | the sample standard deviation `cs_zscore` divides by; 0 when all values are equal | `x`'s unit |
| `cs_winsorize(x, q=0.01)` | `x` with its `floor(q * n)` lowest and highest values pulled in to the next one (`lower=`, `upper=` for one tail each) | `x`'s unit |
| `cs_bucket(x, k=5)` | quantile bucket, 1 (lowest) to `k` (highest): `cs_bucket(x, 5) == 5` is `cs_rank(x, pct=True) > 0.8`; equal values share a bucket | category |
| `cs_residual(y, x)` | what is left of `y` after a regression with an intercept on `x`, one series or a list of up to 16; `absorb=` (a `Category`) gives each group its own intercept | `y`'s unit |
| `cs_regression(y, x)` | the same fit's `.residual`, `.fitted`, `.intercept`, `.slope` (`.slopes[i]` with several exposures) and `.r2` | `y`'s, or `y` per `x` |
| `cs_top(x, n)`, `cs_bottom(x, n)` | true for the `n` largest (smallest) values; ties go to the instrument seen first, so exactly `min(n, count)` are selected | bool |

- **Who is in the cross-section.** The instruments with a row at exactly that timestamp (the same microsecond), a non-NaN `x`, a non-NaN group, and `among=` true. Everyone else gets NaN. Instruments on different clocks have to be put on a common clock first; if the average cross-section holds fewer than 2 instruments, the backtest warns (W0902).
- **`by=`** takes a `Category` input: integer codes, or labels such as `"tech"` that Weir numbers for you. Each group is its own cross-section. A `Category` can only be compared with `==` / `!=` and passed as `by=`; arithmetic on it is W0209.
- **`min_count=n`**, on every `cs_*` operator, gives NaN in a group with fewer than `n` instruments (`cs_bucket` needs `k` unless told otherwise). A backtest counts those groups and warns once (W0921), and a live panel counts them in `live.short_groups`.
- **`among=`** takes a condition, which must be causal like everything else. The universe is data, not a list: an instrument is in the cross-section only where it has rows, so listings and delistings take care of themselves. `backtest(universe=[...])` is rejected, because a list chosen today (index members, instruments that still trade) is survivorship bias; so are `has_next`, `is_last_bar` and `will_delist` (W0107) and full-sample filters such as `close.count() > 250` (W0102). Data that was already filtered to survivors can't be seen at compile time, so a panel backtest warns (W0901) when none of 50+ instruments delists over 3+ years.
- **Deterministic arithmetic.** Instruments are ordered by their first timestamp, then by name (the order live trading will use). Every sum runs in that order with the same compensated (Neumaier) summation as the rolling windows, and ranks sort (value, instrument) pairs, so ties and `cs_top`'s tie-break never depend on the data's row order.
- **Ticked prices.** `cs_mean`, `cs_demean`, `cs_sum` and `cs_zscore` do arithmetic, so a `Price(tick=...)` input gives a plain `Price` (a mean of ticks is usually off the grid). `cs_rank`, `cs_count`, `cs_top` and `cs_bottom` only compare values and read the tick counts directly. `cs_std`, `cs_median` and the regressions do arithmetic too; `cs_winsorize` keeps the tick.
- **Tested against pandas.** Ranks, counts and `cs_top` / `cs_bottom` match `groupby(...).rank(...)` / `transform("count")` bit for bit on random panels with NaNs, ties, listings and gaps, with and without `by=` and `among=`; sums, means, demeaned values and z-scores match to 1e-12 (relative to the group's largest value) and bit for bit an oracle that sums in instrument order.
- **Both engines run panels.** `engine="auto"` runs a panel (and any program with `cs_*` operators) on the Rust engine, which gives the Python reference engine's bits exactly: each instrument is a *lane* with its own kernel state, stepped only on its own rows, and the `cs_*` kernels follow the same lane order, sort keys and NaN rules. Tests check this, and that feeding the cross-sections one at a time (Rust's `PanelStream`, lanes added as instruments list) gives the backtest's bits, on random panel programs and random panels of 1 to 12 instruments. A panel signal saves like any other (`signal.save(path)`), and runs from Rust with `Program::backtest_panel` and `PanelStream` ([Running signals from Rust](docs/rust.md#panels-many-instruments)).
- **What each bucket earned:** `weir.factor.quantile_report(buckets, prices)` takes a backtest's `cs_bucket` output and gives each bucket's return from one rebalance to the next, the top one minus the bottom one, turnover and the signal's rank correlation with the returns. An instrument that delists is kept, at its last close. The prices must be split-adjusted, or pass the splits with `actions=`: a 2-for-1 split otherwise reads as a loss of half.
- **For now** `cs_*` operators can't be used on a `scan`'s state inside its step (W0306). See [design 0004](docs/design/0004-cross-sectional.md).

### Live on many instruments

`live(universe=[...])` runs a panel signal live. Each `update` takes one cross-section, the instruments present at that timestamp:

```python
live = sector_momentum.live(universe=["AAPL", "MSFT", "XOM"])
out = live.update(t, {"AAPL": dict(close=189.2, volume=5.1e7, sector=3),
                      "MSFT": dict(close=402.1, volume=2.2e7, sector=3)})   # XOM absent: keeps its state
out["AAPL"]                                         # {instrument: value}, a dict per instrument for several outputs
live.add("NEWCO")                                   # a listing; `live.remove(inst)` after a delisting

# or per-instrument ticks, assembled into cross-sections
asm = live.assembler(expect="universe", deadline="2s")
for inst, t, row in feed:
    for step in asm.push(inst, t, **row):           # zero or more closed timestamps
        act(step.values, step.late, step.missing)
asm.poll()                                          # from a timer: closes a timestamp whose deadline passed

assert sector_momentum.backtest(live.log).equals(recorded)   # bit for bit
```

- **When is a timestamp complete?** The assembler closes *t* by an explicit rule, recorded in `asm.closes`: every expected instrument has reported *t* (`"complete"`), any instrument reports a later timestamp (`"watermark"`), or `deadline` has passed since *t*'s first tick (`"deadline"`; `poll()` checks, and so does every `push`). `flush()` closes the last one. `expect` is the live universe (so `add` and `remove` count) or a set of instruments. The deadline reads `clock=` (default `time.monotonic`), which tests replace with a fake one.
- **Late ticks are dropped and reported.** A tick for a timestamp that has closed is dropped: its instrument is absent there, for its own state (`lag`, windows, its broker) too. It is listed in `asm.late` and in the next step's `late`, passed to `on_late=`, and warned about (W0903). Nothing is silently merged into a later cross-section.
- **The log replays live.** `live.log` is a long frame indexed by (timestamp, instrument) with one row per instrument in each cross-section (a present row of NaNs is still a row), so `backtest(live.log)` reproduces every live output, and a strategy's trades, bit for bit. The engine never sees arrival times. Lanes are numbered as a backtest numbers them, by first timestamp, then name, whatever the order of `universe`. `warmup(frame)` feeds a long frame through `update`; fed an old process's log, it rebuilds that live panel's state, a restart by replay; a snapshot ([below](#restarting-without-replaying-history)) restarts without one.
- **Strategies** with `sleeves=n` run live the same way. `update` returns a `PanelStep`: `step["AAPL"]` is that instrument's `Step` (`intents`, `expected_fills`, `on_close`), `step.intents` maps each instrument to its orders, and `step.equity` / `step.cash` are the account. Pass `_delist=True` in an instrument's last bar to close its position at that close; it then leaves the universe.
- **Inputs.** A `Time` input left out of a row takes *t*. Timestamps must increase from one cross-section to the next. A `Category` takes whole-number codes live, so map labels to fixed codes, as [`examples/cross_sectional.py`](examples/cross_sectional.py) does. A backtest also takes text labels, for grouping (`by=`) and for comparing two `Category` inputs with each other. It refuses them where the program compares the input with a number or returns it: labels are numbered over the whole history, so a later label would change earlier results.
- **Tested** on both engines: live equals the backtest of the original panel and of `live.log`, bit for bit, for random panel programs and random panel strategies with listings and delistings mid-stream; random arrival orders and delays through the assembler give logs that replay their live outputs exactly, equal the panel when nothing is late, and differ from it by exactly the reported late ticks otherwise. Planted bugs (a late tick included, a deadline closing early, a log without presence, a new lane with non-fresh state) are each caught. See [design 0004, §11](docs/design/0004-cross-sectional.md#11-phase-4-as-built).

### Restarting without replaying history

A live signal, strategy or panel saves its exact state, and a new process picks it up from there, bit for bit, with no history to replay:

```python
live = mean_rev.live()
live.warmup(history)                                  # hours of history, once
live.save_state("mean_rev.weir-state")                # or live.state_bytes()

# ... after a restart (or in another process)
live = weir.load_state(mean_rev, "mean_rev.weir-state")   # continues exactly where it stopped
live.update(close=101.7, vol=310)

panel.save_state("momentum.weir-state")               # a live panel: keep its lane order too
lanes = panel.instruments
panel = weir.load_state(momentum, "momentum.weir-state", universe=universe, instruments=lanes, t=last_t)
```

- **The same bytes everywhere.** A snapshot is the Rust engine's format ([docs/rust.md](docs/rust.md#the-snapshot-format)), and both engines write the same bytes for the same state: a stream warmed up in a Python research process restores in Python on either engine (`engine=`), or in a Rust process with `Stream::restore` on the program `signal.save()` wrote, and a Rust process's snapshot restores in Python. Floats are stored as their bits, so NaN payloads and `-0.0` come back too.
- **Refusals, never a wrong stream.** A snapshot of another program (the same signal with another parameter included) raises `weir.WrongProgramError`; a live panel's state given without `universe=`, or the reverse, `WrongKindError`; a changed byte `CorruptSnapshotError` (a checksum covers every byte); a cut-short file `TruncatedSnapshotError`; a newer format `UnsupportedVersionError`. All are `weir.SnapshotError`s, and a refused restore builds nothing.
- **Live panels** number their lanes; `instruments=` names them, in the order `live.instruments` gave when the state was saved. `t=` is the last cross-section's timestamp, so later updates must come after it. Not in the snapshot: the `log` (a restored panel's log starts empty) and an assembler's open timestamp, whose rows haven't reached the engine (`flush()` before saving). `save_state` writes a path through a temporary file and a rename, so a crash never leaves half a snapshot.
- **Tested** on both engines, for random programs of every kind (signals, ticked signals, strategies, panels with listings and delistings, portfolios): a stream saved at a random tick and restored continues with the same outputs, trades and final state as one that never stopped; both engines' snapshots are byte-identical and each restores the other's; `weir-run` continues Python's snapshots in a Rust process and Python continues its; every changed byte and every truncation is refused with the same error from both engines. Planted bugs (a lost compensation term, a ring buffer restored one slot off, a lane count not restored, a NaN payload lost in a float round trip) are each caught. See [design 0006, §11](docs/design/0006-rust-api.md#11-phase-5-as-built).

### Strategies on many instruments

A `@strategy` with `sleeves=n` trades a panel. Each instrument gets its own broker and a fixed sleeve of `capital / n`, and the account is the sum of the sleeves. The fills are the single-instrument broker's, so they follow the same TradingView rules, tick rounding and guarantees.

```python
from weir import strategy, Orders, Costs, Price, cs_top, lag, percent_of_equity, where

@strategy(size=percent_of_equity(95), costs=Costs(commission_pct=0.1), capital=120_000, sleeves=12)
def top_momentum(open: Price, high: Price, low: Price, close: Price) -> Orders:
    leader = cs_top(close / lag(close, 20) - 1.0, 3)        # the 3 strongest at this close
    return Orders(entry=where(leader, 1.0, 0.0), exit=~leader)

res = top_momentum.backtest(df_long)    # or wide frames: backtest(open=..., high=..., low=..., close=...)
res.equity, res.stats()                 # the account: every sleeve summed, per timestamp
res.trades                              # every instrument's trades, with an `instrument` column
res["BTC"].trades, res["BTC"].equity    # one instrument's sleeve
```

- **Sleeves are fixed at the start.** `sleeves=n` is a parameter rather than the panel's instrument count, which would read instruments that only list later. A panel may hold at most `n` instruments. A sleeve that no instrument has used yet counts as cash.
- **Each instrument trades on its own bars.** An absent bar leaves its broker untouched, so an order placed at a close waits for the instrument's next bar, however many timestamps it misses. Each sleeve gives exactly what the strategy gives alone on that instrument with `capital / n`. An instrument that lists late starts fresh, with its own sleeve.
- **The account** at each timestamp sums every sleeve's latest equity in instrument order, with the same compensated summation as the `cs_*` operators, so it is the same bits in both engines and live.
- **Delisting.** When an instrument's last row comes before the panel's end, a position still open on that row is closed at its close, with costs (exit reason `"close"`). The delisting wins over the strategy's own `exit_on_close`: the position closes whatever the rule says on that bar, NaN included. Pass a `_delist` column to mark delistings yourself; live, pass `_delist=True` on the last bar. A reversing strategy (`when_in_position="reverse"`) can reverse at the delisting bar's open and be closed at its close: that bar's second exit is in `exit2_price`, `exit2_reason` and `exit2_pnl` ([design 0016](docs/design/0016-two-exits-per-bar.md); both engines run these).
- **Tested** like single-instrument strategies: Rust == Python, backtest == live (the cross-sections fed one at a time), and a one-instrument panel equals the plain strategy, bit for bit, on random strategies and random panels with listings, delistings and gaps. `random_entry_control` works on panels, and a panel strategy saves and runs from Rust. See [`examples/panel_momentum.py`](examples/panel_momentum.py) and [design 0004, §10](docs/design/0004-cross-sectional.md#10-phase-5-as-built).

### Portfolios: target weights and shared cash

A `@portfolio` returns `Weights`: the target fraction of the account's equity in each instrument. One account with shared cash trades toward them, so an instrument entering the top quintile can use the money its neighbour just freed. It is [design 0015](docs/design/0015-portfolio-broker.md), phases 1 to 4: the Python reference engine and the Rust engine give the same bits, `engine="auto"` runs portfolios in Rust, and a portfolio runs live ([below](#live-portfolios)).

```python
from weir import portfolio, Weights, Costs, Price, Time, cs_rank, cs_sum, lag, log, where, weekday

@portfolio(capital=100_000.0, costs=Costs(commission_pct=0.1))   # long only, max_gross=1, cash_buffer=0.01
def top_quintile(t: Time, open: Price, close: Price) -> Weights:
    mom = log(lag(close, 1) / lag(close, 8))
    top = where(cs_rank(mom, pct=True) > 0.8, 1.0, 0.0)
    return Weights(top / cs_sum(top),                    # equal weights on the top quintile
                   rebalance=weekday(t, "UTC") == 0)     # every Monday's close

res = top_quintile.backtest(df_long)    # or wide frames, as for signals
res.equity, res.cash                    # the account, per timestamp
res.weights                             # the drifted weight per (timestamp, instrument)
res.fills                               # one row per fill: time, instrument, qty, price, cost, reason
res.turnover, res.trades, res.stats(periods=365, freq="D")
```

- **Decided at the close, filled at the next open.** At a close where `rebalance` is true in any instrument, the broker marks the account, solves for the equity left after this rebalance's own costs, and sizes each order as `w * equity / close - units`. The orders fill at the next open: sells first, then buys. Between rebalances the portfolio holds its units, and the weights drift.
- **A cash account by default.** Negative weights are clipped to 0 (W0905), weights summing above `max_gross` are scaled down to it (W0904), and `cash_buffer=0.01` keeps 1% of equity in cash for the move from the close to the next open. When the buys still cost more than the cash after the sells, every buy is scaled down by one factor (W0906). `long_only=False, max_gross=2` runs a 100/100 long/short book; `borrow_pct` charges interest on shorts and negative cash, and an account whose equity reaches 0 is liquidated.
- **Missing bars and delistings.** An instrument with no bar at a decision keeps its units, and the others are sized on the whole account, within `max_gross` less the size of what is kept; one with no bar at the fill loses its order (`missed`). A position open on an instrument's last bar is closed at that close, as with sleeves, whatever `Weights(delist=...)` says there (NaN included).
- **Reproduces the [crypto study](case-studies/crypto-momentum/)'s own portfolio simulation** to relative 1e-10 on every equity row (observed: below 1e-14), with its five switches: `fills="close"` (an optimistic baseline: W0907), `cost_basis="pre_trade"`, `absent="last_close"`, no delisting closes and `cash_buffer=0`. Tested against invariants recomputed with exact fractions, an independent row schedule and causality on random portfolios; Rust == Python and backtest == live, bit for bit, on random portfolios and panels. A portfolio saves as IR 27 (with `absent="last_close"`, IR 9, or IR 11 on a tick grid) and runs from Rust (`PanelStream`, snapshots included).
- **Lots, minimum orders and ticks** (phase 3). `Weights(lot=...)` takes the exchange's lot size, a number or a `Volume` series per instrument (say an input column `lot: Volume`). Every target position is rounded **toward zero** to a whole number of lots, the lot read as an exact decimal (`0.001` is 1/1000) with design 0002's float-noise snap, so a long buys less and sells more and never spends cash it doesn't have; after a buy scaled down for a cash shortfall, the position is rounded to its lot again. A lot that can't be applied (not a decimal with at most 15 places, or beyond 2^53 lots) gives that instrument no order, and the backtest warns with the count, as for a fixed-point overflow. `min_notional=` keeps back any order whose notional at the decision's close is below it (the instrument keeps its units); a delisting close or a liquidation always trades. Open and close may be on a tick grid (`open: Price(tick=0.01)`, the same for both): fills are on the grid, `Costs(slippage_ticks=, half_spread_ticks=)` are whole ticks, and money is design 0002's `(units * (ticks * p)) / q`. So `step.intents` are whole lots above the minimum, ready to send. Tested by invariants on random portfolios (every position and rebalance fill a whole number of lots, every non-forced fill at least `min_notional`, the account to the bit), hand cases, a planted bug (lots rounded to the nearest, caught by the cash invariant), Rust == Python, backtest == live and a naive matcher that reproduces every expected fill. See [design 0015, §14](docs/design/0015-portfolio-broker.md#14-phase-3-as-built).

#### Rebalancing every month or week

This is for daily stock bars, in a table `daily` indexed by (date, stock). It decides at the close of the month's last trading day and buys at the next open:

```python
import weir
from weir import portfolio, timeframe, Weights, Price, Time, cs_count

@portfolio(capital=100_000.0)
def monthly(t: Time, open: Price, close: Price) -> Weights:
    month = timeframe("month", calendar="XNYS", bar="390min")    # "1W" instead of "month": every week
    return Weights(1.0 / cs_count(close),                        # equal weights
                   rebalance=month.closed & (t < month.end))     # only on the month's last trading day

stamped = weir.calendars.restamp_daily(daily, "XNYS")            # each day's bar at its opening time
monthly_res = monthly.backtest(stamped)
```

- **`restamp_daily` is needed.** A bar with only a date counts as midnight, when the exchange is closed, so `month.closed` is never true and the portfolio never trades. `bar="390min"` is the length of a normal trading day in New York. The calendar knows the holidays, and needs `pip install "weir-signals[calendars]"`.
- **`t < month.end` is needed too.** A stock with no row on the month's last day finishes its month on its next row. `month.closed` alone is then true again on that day, and the whole portfolio is rebalanced a second time. Comparing a row's month with that of the row before has the same problem on the first day of the month.
- **A stock with no row on the last day** keeps its shares until the next month. One with no row on the day after gets no order.
- **Skipped months.** A month in which no stock at all has a row on the last trading day is skipped, and so is the first one if your data starts in the middle of it.
- **Days that close early** give the warning W0909. It is harmless here.
- **Live,** stamp the day's rows in the same way and send them once the exchange has closed. On the last trading day, `step.intents` has the orders for the next open.

#### Live portfolios

`live(universe=[...])` runs a portfolio one closed cross-section at a time, through `update` or the [assembler](#live-on-many-instruments). At a rebalancing close each step returns the quantity to send per instrument; the next step returns the fills the backtest books for them:

```python
live = top_quintile.live(universe=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
step = live.update(t, {"BTCUSDT": dict(open=..., close=...), "ETHUSDT": dict(open=..., close=...)})
step.intents          # {"BTCUSDT": Intent(qty=+0.31, weight=0.0198, reason="rebalance"), ...}: send for the next open
step = live.update(t_next, {...})
step.expected_fills   # {"BTCUSDT": Fill(qty, price, cost, reason)}: what the backtest filled at this open
step.missed           # instruments whose intents got no fill (no bar at this open)
step.delist_closes    # positions closed at this close: pass _delist=True on an instrument's last bar
step.equity, step.cash, step.account, step["BTCUSDT"]   # the account, and every per-instrument output

top_quintile.backtest(live.log)                         # reproduces every step bit for bit, intents included
live.save_state("top_quintile.weir-state")              # pending intents included
live = weir.load_state(top_quintile, "top_quintile.weir-state", universe=universe,
                       instruments=lanes, t=last_t)     # the next step reports their fills
```

- **The quantities come from the backtest's code.** An intent is the portfolio node's `order` output (signed units, sized at the close from the solved equity) and the target weight it came from, so `backtest(live.log)` reproduces every intent bit for bit. A bust account's liquidation is an intent too (`reason="liquidation"`), for every instrument still held, absent ones included; one that can't fill is sent again. Comparing `expected_fills` with the exchange's fills measures slippage.
- **Late ticks** are absent instruments: one late at a rebalancing close gets no target (it is kept, and the others are sized on the whole account, within `max_gross`), one late at a fill loses its order (`step.missed`). Both are in the log, so its backtest does the same.
- **Refused live:** `fills="close"` and `absent="last_close"` raise a `ValueError` naming the parameter: they read a close no live process can trade at. They stay backtest switches. With `absent="last_close"`, a fill on a day the instrument has no row is in `res.fills` and in the trades, but `res.bars` has no row to show it on.
- **A history loaded in parts.** Each `warmup()` returns a result for its own rows. A position already open when a part begins is in neither `trades` nor `open_trades`, because its entry came before; `res.carried_in` lists it, with the units held at the start and, once it ends, when, at what price and why. Its gains and losses are in that part's equity, but it doesn't count in the trade statistics of `stats()`. Every other trade is the one a single backtest gives. Strategies follow the same rule.
- **Restarts.** The portfolio's state (units, marks, pending orders, cash, counters) is in the snapshot, the same bytes from both engines, in the format version every snapshot has used; older snapshots still restore. From Rust, `PanelStream::update` runs the portfolio with no Python, and `PanelStream::portfolio_orders` gives the same quantities as `step.intents`, liquidations included ([docs/rust.md](docs/rust.md)).
- **Tested** on both engines: the backtest of the log reproduces every step (outputs, intents, expected fills, delisting closes, missed intents), read independently from the backtest's bars, with random arrivals and late ticks through the assembler; Rust's and Python's live portfolios give the same steps and the same snapshot bytes; a portfolio saved at a random step and restored on the same engine, Python to Rust or Rust to Python continues bit for bit; a naive matcher written from the design reproduces every expected fill from the intents and the next opens, cash shortfalls included. The tick path allocates nothing once the lanes are reserved, except on a cross-section where an instrument lists (the documented exception for live panels). Planted bugs (intents from post-fill positions, in the live layer and in the engine's sizing; the portfolio missing from the snapshot) are each caught. See [design 0015, §13](docs/design/0015-portfolio-broker.md#13-phase-4-as-built).

## Strategies: orders, fills and costs

A `@strategy` is a signal that returns `Orders` instead of a series. The broker that fills them is one more node in the program, so the **trades**, not just the signal, are identical in a backtest and live.

```python
from weir import strategy, Orders, Costs, Price, lag, notional, from_entry, where, ema

@strategy(size=notional(10_000), costs=Costs(commission_pct=0.04, slippage=0.5), capital=10_000)
def cross(open: Price, high: Price, low: Price, close: Price) -> Orders:
    fast, slow = ema(close, 10), ema(close, 50)
    return Orders(entry=where(fast > slow, 1.0, -1.0), when_in_position="reverse",
                  stop=from_entry(-0.02))           # 2% against the fill, for either side

res = cross.backtest(df)        # .trades, .equity, .bars (every broker column), .stats()
step = cross.live().update(open=..., high=..., low=..., close=...)
step.intents                    # orders to have working from the next bar
step.expected_fills             # what the backtest filled on this bar
```

- **Fills follow TradingView's broker emulator.** Orders are read at a bar's close. Market orders fill at the next open. Stops and targets are active from the bar after the fill, unless `exits_on_fill_bar=True` (below). A gap through a level fills at the open. When one bar touches both, the path visits the extreme nearer the open first.
- **A stop given only on the signal's bar needs `frozen=True`** (or `exits_on_fill_bar=True`, below). Without it, Weir reads the stop and the target again at every close from the buying bar on, so with `stop=where(signal, level, nan)` the trade has no stop at all, and no target either. A warning tells you once such a trade has closed (W0949, once per backtest).
- **Resting limits, market-on-close and break-even.** `entry_type=limit(price)` rests from the next bar until it fills or a new entry replaces it: a buy fills at the open if the bar opens at or below the limit, else at the limit when the low reaches it. A limit placed while in a position waits and fills once flat, as TradingView keeps an entry order that pyramiding blocks. `exit_on_close=` closes the position at the bar's close; it may read only the clock, the bar's open and earlier bars (W0106). `breakeven=from_entry(-0.005)` moves the target to the entry price once a bar trades 0.5% against the trade. Limit entries need `when_in_position="ignore"`.
- **Stop and stop-limit entries, expiry and cancel** ([design 0036](docs/design/0036-order-layer-v2.md), phase 1). `entry_type=stop(price)` is a buy stop for a long entry and a sell stop for a short: a buy fills at the open if the bar opens at or above the level, else at the level when the high reaches it. `stop_limit(stop, limit)` won't pay more than `limit`: a buy that opens above its limit becomes a resting limit at `limit` until it fills, expires or is replaced. Both rest like a limit (placed even while in a position, filled once flat) and need `when_in_position="ignore"`. On a tick grid a buy stop rounds up and a sell stop down. `expire=n` lets a resting entry fill on the next `n` bars with prices only (`expire=1`: the next bar), and `cancel=` (a condition) cancels it at a close, before that close's request is placed. Live, an entry intent has `type` `"stop"` or `"stop_limit"` (with `limit`) and, with `expire=`, `expires_after`. Such a strategy saves as IR 19. [The bull flag with the video's buy-stop](case-studies/order-layer-v2/) is its validation.
- **Managing a trade: stops on the buying bar, trailing stops and breakeven** ([design 0036](docs/design/0036-order-layer-v2.md), phase 2).
  - **Stops and targets on the buying bar.** By default a stop-loss or a profit target starts working on the bar after the one that bought. With `exits_on_fill_bar=True` it works on the buying bar too, from the moment of the purchase: a breakout candle that buys and then falls straight through the stop is stopped on that same candle. Inside a bar, Weir assumes the price went from the open to the nearer of the high and the low, then to the other one, then to the close, as TradingView does, and the stop and target only react to prices after the purchase. A margin liquidation is the exception: it keeps its stricter rule, so a low from earlier in that bar can still trigger it.
  - **TradingView does this by default.** Its Strategy Tester acts on a stop or target on the buying bar (checked on TradingView itself). Weir leaves it off, so every existing strategy keeps its results; a strategy copied from TradingView should set `exits_on_fill_bar=True` to get the same trades.
  - **Live, send the stop and the target of such an entry yourself.** With `exits_on_fill_bar=True`, the step that lists an entry in `step.intents` doesn't list its stop or its target. They are listed one bar later, once the entry has filled. The backtest can be stopped out on the buying bar, but a program that only follows the intents has no stop on that bar. Work out both from the same rule, with the values of the bar that decided the entry, and send them together with it: `stop=from_entry(-0.02)`, for example, is 2% below the price you buy at.
  - **Trailing stops.** `stop=trail(1.5)` keeps the stop 1.5 below the highest price since the purchase (above the lowest, for a short). `trail(from_entry(0.02))` keeps it 2% of the purchase price behind. The stop moves only at a bar's close, and only in the trade's favour, never back. With `activate=`, there is no stop until the price has gone that far in the trade's favour.
  - **Breakeven.** `breakeven=Breakeven(from_entry(0.01))` moves the stop to the purchase price once the price has gone 1% in the trade's favour, and keeps it there for the rest of the trade, even if the strategy's own stop is lower. `offset=` puts it a little past the purchase price. The trade can still lose its costs, or more if the price jumps past the stop between bars. The older `breakeven=level` still moves the target, as before.
  - **What you see.** `bars` gains `best_price` (the best price since the purchase) and `stop_floor` (the breakeven level, once reached). Live, the stop order's price changes from bar to bar as the trail moves. These strategies run on both engines, bit for bit the same, and save as IR 22. [The bull flag case study](case-studies/order-layer-v2/) reruns its buy-stop with stops on the buying bar.
- **Sizing: a size that changes, whole shares, and knowing the size before the order goes out** ([design 0036](docs/design/0036-order-layer-v2.md), phase 3).
  - **A size that changes bar by bar.** Put the size in the rules instead of the decorator: `Orders(size=risk(where(wild, 50.0, 100.0)))` risks $50 when the market is wild and $100 otherwise. Every sizing rule takes a series there. It is read at the close that decides the entry. Where it is NaN, zero, negative or infinite, no order is placed (W0952).
  - **Whole shares or lots.** `@strategy(lot=1)` rounds every entry down to whole shares, `lot=0.001` to thousandths of a coin. For several instruments, `lot="lot_size"` names a `Volume` input with each one's lot. A size that rounds to 0 buys nothing (W0953). An entry that a volume cap or a margin limit cuts at the fill is rounded down again: with `lot=100` and room for 123 shares it buys 100, and with room for 60 nothing (W0953). An exit is never rounded. With `capacity=`, a live market order lists the quantity after the cut (`max_qty`, and `qty` with `size_at="decision"`), and isn't listed when no lot is left. A margin cut depends on the price at the fill, which no order can know.
  - **The size fixed when the order is decided.** By default Weir works out the size from the price the order fills at, which nobody knows when the order goes out. With `@strategy(size_at="decision")` it uses the deciding bar's close, or the order's own level for a limit or stop entry, and never changes it afterwards. That is what a real broker needs. Live, the entry intent carries `qty`, and `bars` has it as `entry_size`. If the price jumps before the fill, the order can cost more than the account holds (W0954). `capacity=` and `margin=` can still cut it at the fill.
  - These strategies run on both engines, bit for bit the same, and save as IR 29 at least.
- **Rules that know about the open trade** ([design 0036](docs/design/0036-order-layer-v2.md), phase 4). Add a parameter of type `Trade` and the rules can read the strategy's own trade:

  ```python
  from weir import Orders, Price, Trade, from_entry, lag, risk, rolling_max, strategy

  @strategy(size=risk(100), capital=10_000)
  def breakout(open: Price, high: Price, low: Price, close: Price, trade: Trade) -> Orders:
      return Orders(entry=close > lag(rolling_max(high, 20), 1), stop=from_entry(-0.02),
                    exit=(trade.bars >= 10) & (trade.open_r < 1.0))   # out after 10 bars, unless up 1 R
  ```

  - **What it can ask.** Which way the trade is (`side`, `position`, `in_position`), the price it was bought at (`entry_price`), how long ago (`bars`: 0 on the buying bar), what it has made so far (`open_profit` as a price, `open_pnl` in money and including any cash dividends, `open_r` in multiples of the risk), the best and worst prices since the purchase (`best`, `worst`), the levels in force (`stop`, `target`), and what happened on this bar (`filled`, `exited`, `exit_reason`). `pending` is the side of an order that was still waiting, and `entries` counts the purchases.
  - **No peeking.** The rules see the trade as it stands at the bar's close, after everything the bar filled. Whatever they decide fills on the next bar at the earliest.
  - **While flat,** prices, `bars` and the profits are NaN, and so is a comparison with them, as everywhere in Weir. For `exit=` that changes nothing. But an entry that is NaN while flat never buys: `entry=~(trade.bars >= 3.0)` never does. And a stop that is NaN when the entry is decided, such as `stop=where(trade.open_r > 1.0, a, b)`, opens the trade without a stop, and `open_r` then stays NaN, so it never gets one (with `size=risk(...)` nothing is bought). A `size=` that is NaN when the entry is decided buys nothing (W0952), and with `frozen=True` a target that is NaN then never appears. Say what should hold while flat: `entry=either(~trade.in_position, trade.bars < 3.0)` buys when flat, and `entry=where(both(trade.in_position, trade.open_profit < 0.0), 0.0, 1.0)` buys unless a trade is losing. `either()` is true as soon as one side is, and `both()` false as soon as one side is, even if the other is NaN; so `where(both(trade.in_position, trade.open_r > 1.0), a, b)` is a stop from the start. Two warnings, once per backtest, find these mistakes: W0949, `stop=` is set but a closed trade never had one, and W0957, the entry can never open a trade.
  - **R** is the distance from the purchase to the stop the trade started with. It never changes afterwards, even when the stop moves, and it needs a `stop=` (W0231).
  - **What can't read it.** `exit_on_close=`, `open_volume=`, `funding=` and `borrow=` are used while the bar's orders fill, before the trade's state at the close exists (W0230). Use `exit=`, which fills at the next open. A ranking across instruments can't sit between the trade and the orders (W0231).
  - These strategies run on both engines, bit for bit the same, live and in saved programs, and save as IR 30 at least. A backtest of one takes about 1.5 to 2 times as long ([bench/results.md](bench/results.md)), because the rules that read the trade have to run bar by bar.
- **Adding to a trade, and selling it in pieces** ([design 0036](docs/design/0036-order-layer-v2.md), phase 5).

  ```python
  from weir import Orders, Price, ema, from_entry, lag, leg, part, risk, strategy, where

  @strategy(size=risk(100), lot=1, capital=10_000)
  def pullbacks(open: Price, high: Price, low: Price, close: Price) -> Orders:
      trend = ema(close, 50)
      return Orders(entry=(close > trend) & (close < lag(close, 1)), pyramiding=3, stop=from_entry(-0.03),
                    target=[leg(from_entry(0.03), 0.5), leg(from_entry(0.06))],   # half at +3%, the rest at +6%
                    exit=part(where(close < trend, 0.5, 0.0)))                    # half of what is left, each day below
  ```

  - **Buying more.** `pyramiding=3` lets one trade buy up to three times: while it holds, a new entry on the same side adds to it. Each purchase is sized like any other, and `risk()` uses the stop in force. Profit is measured from the average price paid, and stops and targets set with `from_entry` move to the new average at the close after the purchase. An add that is still waiting when the trade closes is cancelled. If the rules ask to sell and to add at the market on the same bar, the sale wins.
  - **Several targets.** `target=[leg(level, x), ..., leg(level)]`, up to 3: each one sells the fraction `x` of the position when its price is reached, and the last sells whatever is left, so it takes no fraction. How much each sells is fixed when the trade opens, and again when it adds, rounded down to whole lots with `lot=`. A piece that rounds to nothing is joined to the next one (W0956). The stop always sells everything left.
  - **Selling part of it.** `exit=part(x)` sells the fraction `x` of what is held then, at the next open. 1 or more sells everything, 0 or NaN nothing. The stop and the targets keep working on the rest.
  - **What you see.** `res.trades` has one row per trade, from the first purchase until nothing is left, with how many purchases (`entries`) and sales (`exit_fills`) it had, and their average prices. `res.trades_by_entry()` splits the same money purchase by purchase, first in, first out, as TradingView lists trades. `res.bars` has a column set for every sale a bar can hold (`exit_price` to `exit4_price`, each with its quantity), the number of purchases, and what each target still has to sell.
  - **Live,** an add has the reason `"add"`, a partial sale its `qty`, and each target its number (`leg`) and the quantity it would sell. Beside a partial sale, the targets are for what it leaves, but the stop is for the whole position, so that nothing is without a stop if the sale is late or refused. On a real account:
    - Send every exit as reduce-only, so that it can close the position but never open another, on a venue that trims an oversized order instead of refusing it: the stop and the targets cover the same units.
    - Without reduce-only, keep the old stop until the partial sale is confirmed, then cut it to what you really hold.
    - After every fill, resize the exits to the real position. When an add fills, that means raising the stop and the targets right away: the backtest does. When flat, cancel them all.
  - Not with `capacity=` or `margin=` yet, and several targets not with `breakeven=level` (W0405). These strategies run on both engines, bit for bit the same, live and in saved programs, and save as IR 31 at least.
- **Two exits in one bar.** With `when_in_position="reverse"` and `exit_on_close=` (or sleeves, where a delisting is a market-on-close exit), a bar can reverse at the open and close the new position at the close. The broker then has three more columns, a second exit slot: `exit2_price`, `exit2_reason`, `exit2_pnl`. A bar's first exit stays in `exit_price` / `exit_reason` / `trade_pnl`, so nothing changes for any other strategy; `bars` and `Step.values` always have the three columns (empty when there is no second exit). `trades` and `step.expected_fills` list a bar's fills in time order: the reversal, the entry, the market-on-close. These strategies run on both engines and save as IR 10, where the broker has 18 outputs ([design 0016](docs/design/0016-two-exits-per-bar.md)); every other strategy keeps 15 and its IR version.
- **Capacity: volume caps and price impact** ([design 0021](docs/design/0021-capacity.md)). By default every order fills in full, at any size. With `capacity=Capacity(max_participation=0.1, impact=k)` and a `volume: Volume` input, each bar's fills together take at most 10% of a reference volume: for a fill at the open, a volume known at the decision close (`Orders(open_volume=...)`, by default the decision bar's `volume`); for a fill inside the bar or at its close, that bar's own volume. An entry fills what the cap allows and the rest is cancelled. An exit's rest is carried to the next open, with exit reason `rest`, until the position is flat. With `margin=` the rest keeps its liquidation level, so it can be liquidated on the same bar. A delisting close and a liquidation always fill in full, whatever the volume. Each fill also pays impact, `price · k · sqrt(u / V)`, where `u` is the units the bar has filled so far. A bar with no volume (NaN, 0 or negative) fills nothing. `bars` gains `entry_req`, `exit_qty`, `exit2_qty` and `impact` (empty for other strategies). A trade's exit price averages its exit fills, and `trades` gains `exit_fills`. `res.capacity` counts the capped entries, the fill rate, the carried exits, the largest participation and the impact. Live intents carry `max_qty` for orders at the next open, and `step.unfilled` lists what the model cut. These strategies run on both engines, bit for bit the same, and save as IR 15 (IR 16 with margin or financing, IR 27 with funding and a stop, target or breakeven), so they also run from Rust and C. `Capacity(open_from="fill_bar")` is for backtests only: it reads the fill bar's volume, so `live()` and `save()` refuse it.
- **Margin, liquidation and financing** ([design 0022](docs/design/0022-margin.md)). By default an account can go below zero and keep trading, and holding a position costs nothing. With `margin=Margin(initial=0.2, maintenance=0.05, liquidation_fee_pct=1.0)`, an entry is cut to what the equity supports at the initial rate (W0914 when the cut is more than the commission's room). A position whose equity falls to the maintenance requirement is liquidated in full on the bar's adverse extreme, at the exact level (or at the open on a gap), including on the bar it filled; it pays the fee, and its exit reason is `liquidation`. Each sleeve is its own margin account. A deficit from a gap stays on the account (`deficit="owe"`), or is floored at zero and counted (`"forgive"`). Financing is charged at each close and included in the trade's P&L: `borrow_pct=` a year on a short's notional, `cash_pct=` a year on a long's borrowed cash, and perpetual funding, constant (`funding_pct=0.01, funding_every="8h"`) or per bar (`Orders(funding=...)`, built from a venue's settlements by `weir.margin.funding_per_bar`), positive when longs pay, on the position after the bar's open fills. Funding needs `bar=`, the bar length. `Orders(initial_margin=, maintenance_margin=, borrow=)` take series; a NaN borrow rate means the short can't be borrowed, so a short entry is refused. `bars` gains `liq_price`, `maintenance`, `funding`, `borrow`, `carry` and per-bar counts, `res.margin` sums them, and `step.margin` shows the equity, the requirement, the level and their ratio. These strategies run on both engines, bit for bit the same, with or without `capacity=`, and save as IR 16, so they also run from Rust and C.
- **`stats()` and a ruined account.** Without `margin=`, the strategy broker has no margin call or liquidation, so equity can reach zero or go below it (a fixed-size short with no stop on a price that keeps rising). Returns mean nothing there, so `stats()` counts the account as ruined at the first bar at or below zero: that bar's return is −100% and nothing after it counts. The Sharpe ratio, its interval and `halves` stop there (a ruin that is the second half's only point joins the first half, so it always counts), `max_drawdown_pct` is −100, `ruined` names the bar (None for an account that never gets there), `return_pct` stays the true final equity, and it warns W0910.
- **Where `stats()` starts counting.** The max drawdown counts from the starting capital, so a loss on the first day shows. A later `warmup()` part counts from the equity it began with. In two cases a later part's drawdown starts at the end of its first period instead: when it began with zero or negative equity (if a bar of the part is still at or below zero, the account counts as ruined, as above), and right after `load_state` with a position open in a single-instrument strategy, where that equity isn't known. With `benchmark=`, the benchmark's own drawdown also starts at the end of its first period, so a strategy compared with itself can show two different drawdowns. The Sharpe ratio starts at the end of the first period. `by_year()` and `by_month()` start from the starting capital, also for a later `warmup()` part, so their first row counts one return more; on a later part, or a sample of a few weeks, it can differ a lot from `stats()`. `weir.research.stats()`, called directly on an equity curve, still starts the drawdown at the end of the first period.
- **How far each trade went for and against you.** `res.excursions(df)`, given the same data the backtest ran on, lists every closed trade with the worst price it reached while it was open (`mae`, how far it went against you) and the best (`mfe`, how far it went your way). Each move is also given as a percent of the price the trade filled at, and in R: multiples of the trade's initial risk, the distance from its entry to the stop it had when it was bought (or sold short; a stop that moves later doesn't change it; no stop, no R). The moves against you (`mae_pct`, `mae_r`) are zero or negative, and each comes with the bar it happened on. The prices are the market's, before slippage and other costs. Only prices while the trade was open count: on the bar it started, Weir follows the same path inside the bar that the fills use (the open, then the nearer of the high and the low, then the other, then the close) from the moment of the fill, and on the bar it ended, it stops at the exit. `res.excursion_summary(df)` compares the winners with the losers: for example, how far the winning trades typically went against you before they paid. If the data clearly doesn't match the result (its closes don't value the positions the way the result did, or a fill falls outside its bar), Weir says so instead of answering; it can't catch every difference, so pass the same data the backtest ran on. For a futures strategy, pass `res.futures.frame`, the rows it traded: a trade carried through a roll is measured in the contract it was entered in, and one closed at a roll ends at the old contract's open. Nothing about the trades or the other results changes.
- **Prop-firm evaluation rules** ([design 0037](docs/design/0037-account-rules.md), phases 1 and 2). `account_rules=AccountRules(...)` plays a strategy by a prop firm's evaluation rules: a daily loss limit, a maximum drawdown, contract and trade limits, a time to be flat by and a profit target, with `res.evaluation` saying on which day it passed or failed. See [Prop-firm evaluation rules](#prop-firm-evaluation-rules).
- **Checked like signals.** Lookahead in the rules is a compile error. A `stop` must be a price or `from_entry(ratio)`, and `entry` a ratio (+1, -1, 0). Error W0405 covers malformed orders.
- **Ticked prices.** Give all four OHLC inputs the same `Price(tick=...)` to place orders on that grid. Floating levels are put on the grid at placement the way TradingView's broker does it: a level reached by a rise (a buy stop, a sell limit) rounds up, one reached by a fall (a buy limit, a sell stop) rounds down, so the order fills only where the unrounded one would have. A level a few ulps off the grid from float arithmetic snaps to it. `round_to_tick` and `retick(..., rounding="nearest")` still round to the nearest tick, ties up. Use `Costs(slippage_ticks=1)` and `half_spread_ticks=` for whole-tick costs, or specify equivalent on-grid price amounts. Fills and live intents report prices.
- **Slippage and spread as a percent of the price** ([design 0039](docs/design/0039-costs-over-time.md), phase 1). `Costs(slippage_pct=0.1, half_spread_pct=0.05)` charges 0.1% slippage and a 0.05% half spread on every fill, on top of `slippage` and `half_spread`.
  - **Units.** Percent, like `commission_pct`: 0.1 means 0.1%, and 1 basis point is 0.01. W0245 refuses a percent out of range, and W0248 warns when one looks like a fraction typed as a percent.
  - **The price it is taken of.** The fill's price before costs: the open for a market order or a gap through a level, the stop, limit or target level when it is reached inside the bar, the close for a market-on-close, the level for a liquidation. On a negative price it is taken of the absolute value, so it is always a cost.
  - **On a tick grid.** Each fill's costs that aren't whole ticks (the percents, a `slippage` or `half_spread` off the grid, and capacity's impact) are added up and rounded up to whole ticks once per fill, against you. So a half-tick spread costs a whole tick on each side, unless it shares the round-up with slippage. With a percent, a positive `slippage` or `half_spread` off the grid is accepted (W0405 refuses it otherwise, and always refuses a negative one).
  - **New columns.** A strategy with a percent gains `entry_adverse` and `exit_adverse` in `res.bars` (and `exit2_adverse` on a broker with two exit slots): each fill's adverse move per unit as charged, impact included. With capacity it also gains `entry_impact`, `exit_impact` and `exit2_impact`, each fill's impact per unit before the round-up; the bar's `impact` column is then the money of the impact before the round-up (without a percent it stays as charged, in whole ticks on a grid), and impact is taken of the price's absolute value. `step.expected_fills` gain `adverse`.
  - **`res.costs()`** splits what each trade paid into commission, slippage, spread, impact and rounding, and on a futures strategy what it paid to roll (`roll`, both legs together), for any strategy, from `res.bars` (a capacity strategy without a percent also keeps copies of its inputs for it). `res.costs(exact=True)` gives them as fractions that add up exactly. 0022's liquidation fee isn't among them: `res.margin` reports it.
  - **Walk-forward** charges a switch between settings the percents too, of the boundary close.
  - **Limits.** A `@portfolio` refuses percent costs for now (W0247). After a live warmup that continues another, or follows `load_state`, `res.costs()` has no row for the position the warmup started with (its entry came before; `res.carried_in` lists it), and on the Rust engine it refuses one narrow case by name: a liquidation after an earlier fill on its bar that needs the rates of a margin series using `exp`, `log` or `pow` with an operator with memory. A strategy without percents builds the same program as before.
- **Costs that change over time** ([design 0039](docs/design/0039-costs-over-time.md), phase 2). Slippage and spread don't have to be one number for the whole test.
  - **By time of day.** `by_time([("09:30", "09:45", 0.03), ("09:45", "10:30", 0.02)], default=0.01, tz="America/New_York")` says: three cents in the first quarter hour after the open, two until 10:30, one the rest of the day. Use it for `slippage`, `half_spread`, `slippage_pct` or `half_spread_pct`. Times are local, daylight saving is handled, a window may cross midnight or be limited to some weekdays, and the windows may not overlap (W0246). Each trade pays the cost of the time its bar starts, which is known before the bar happens, so nothing peeks ahead. Bars must be stamped at their start: if no bar ever starts inside a window (daily bars stamped at midnight, say), Weir warns (W0973).
  - **From your data.** A cost can also be a column, such as a spread you recorded: `Orders(costs=Costs(half_spread=spread / 2))`, returned by the strategy's rules (and then every cost goes there, commission included; giving costs in both places is refused, W0249). Weir reads the column at each bar's close and charges it on the next bar's trades, so a trade never uses a number from its own bar.
  - **Gaps in the column.** If a value is missing or makes no sense (negative, or a percent of 100 or more), Weir keeps using the last good one and tells you how often and for how long (W0970). A missing cost is never treated as zero. No trade opens before the column has had a first good value (W0971). With `Costs(..., max_age=5)`, no new trade opens while the cost is more than 5 bars old (W0972). That includes a limit or stop entry placed earlier: it waits, its `expire=` still counting, and can fill once the cost is fresh again. Trades already open still close. Live, `step.intents` leaves that entry out while it waits, so cancel your order when it is no longer listed. It is listed again at the first close with a good cost, and can fill from the next bar on. A bar without prices changes nothing: its cost isn't read, and it doesn't count as a bar.
  - **What you can see.** `res.bars` gains a column per cost given this way (`cost_slippage`, `cost_half_spread`, ...) with the value the bar's trades paid, and `res.costs()`, walk-forward's switching costs and live trading charge exactly the same numbers. In walk-forward, a switch pays the old setting's costs on what it sells and the new setting's on what it buys. Saved programs are IR 23. A `@portfolio` refuses these costs for now (W0247).
- **Tested against the case study.** On synthetic data, the equity curves are bit for bit identical to the hand-written simulators for EWO and Momentum Sequence, and so are the trades.
- **Two engines, one result.** The broker runs in Rust (about 20× faster than the Python reference: 200k bars in 0.07 s) and matches the Python reference bit for bit on random strategies, including ones driven by randomly generated programs.
- **Live replays the backtest.** An independent matcher, written straight from TradingView's rules, executes the live intents bar by bar and must reproduce the backtest's trade list exactly.
  - **The exception is `exits_on_fill_bar=True`.** A stop or a target can then act on the bar that buys, and it isn't in `step.intents` yet when the entry is. Send it with the entry yourself, as described above.

### Prop-firm evaluation rules

[Design 0037](docs/design/0037-account-rules.md), phases 1 and 2. A prop firm's evaluation is a test with rules: lose too much in one day and you stop for the day; let the account fall too far below its best level and you fail; make the profit target and you pass. Many strategies that make money on average still fail these rules. With `account_rules=AccountRules(...)` (from `weir.account_rules`), Weir plays by them.

```python
from weir import strategy, Orders, Price, contracts
from weir.account_rules import AccountRules, DailyLoss, MaxDrawdown, before_close

rules = AccountRules(calendar="CMES", daily_loss=DailyLoss(1_000), max_drawdown=MaxDrawdown(2_000),
                     max_contracts=5, flat_by=before_close("50min"), target=3_000, min_days=2)

@strategy(size=contracts(1, point_value=2.0), capital=50_000, account_rules=rules, bar="1h")
def mom(open: Price, high: Price, low: Price, close: Price) -> Orders: ...

res = mom.backtest(df)
print(res.evaluation)           # e.g. failed on day 12 (2025-03-14, trailing drawdown): ...
res.evaluation.days             # one row per trading day
```

- **A day** is the exchange's trading day, from its calendar: for CME futures it runs from 5 pm to 4 pm Chicago time, so Sunday evening already counts as Monday. You must name the calendar: an exchange code such as `calendar="CMES"` (this needs `pip install "weir-signals[calendars]"`), or a `Calendar`, such as `Calendar.session("America/Chicago", "17:00", "16:00")`. `calendar="24/7"` with `tz=` makes each day run from midnight to midnight in that time zone. The strategy also needs `bar=`, the length of its bars.
- **The daily loss limit** (`daily_loss=DailyLoss(1_000)`): once the day's loss reaches $1,000, open trades included, the position is closed, waiting orders are cancelled, and no new trade starts until the next trading day. `fails=True` makes it a failure instead.
- **The maximum drawdown** (`max_drawdown=MaxDrawdown(2_000)`): the account fails if it falls $2,000 below its highest balance at a day's close (`trail="eod"`, the default), $2,000 below its highest value at any moment, open profit included (`"intraday"`), or $2,000 below the starting balance (`"none"`). By default the limit stops rising once it reaches the starting balance.
- **When a limit is hit.** As soon as the price reaches the losing level, in the middle of a bar if that is when it happens, not at the end of the bar: Weir works out the exact price at which the account would hit the limit and closes the trade there. If the price jumps past it between bars, the trade closes at the first price after the jump. Costs can take the loss a little past the limit.
- **Other limits.** `max_contracts=5` cuts bigger orders down to 5 (W0960). `max_trades_per_day=3` refuses further entries that day (W0959). `flat_by=before_close("50min")` (`before_close` also comes from `weir.account_rules`), or a time such as `flat_by="15:10"`, in the calendar's time zone, closes the position at the close of the last bar that ends at or before that time, and takes no new trade until the next day. If the data has no bar there, the position is closed at the open of the next bar, even if that is another day's, and the run warns W0962.
- **Passing.** `target=3_000, min_days=2`: the evaluation passes at the close of a day when the account has no open trade, its balance has gained $3,000, and it has traded on at least 2 days. `max_day_share=0.5` also requires that the best day made at most half of the profit. Then it stops trading, unless `on_pass="continue"`. With `start=` (a date and time), no orders are placed before it, so indicators can warm up, and the starting balance is the account's value then.
- **Which came first inside a bar.** A bar shows its high and low but not which came first. Weir assumes the one nearer the opening price came first, as TradingView does, and flags the bars where the other order would have changed whether a rule was reached (W0961), above all where Weir says you survived and the other order says you failed. It checks the bars where a trade was open from the start of the bar, and those where a limit or stop entry bought inside the bar. `path="worst"` checks those bars the pessimistic way.
- **The report.** `print(res.evaluation)` gives a one-line verdict, such as "failed on day 12 (2025-03-14, trailing drawdown): ...", and `res.evaluation.days` a table with one row per trading day: the balance, the day's result, its lowest point, where each limit stood, and what happened. A futures exit on a row without all its prices counts from the next row that has them, so if the data ends there, the report misses it, though `stats()` doesn't. `res.bars` gains the same per bar: `eval_state`, `eval_day`, `day_pnl`, `daily_floor`, `dd_threshold`, `rule_level` (the price at which the account would hit a limit), `rule_refused`, `rule_cut`, `rule_ambiguous`, `flat_gap`, `eval_event`, `eval_low`, `rule_fill`, `entry_blocked`, `flat_at` and `trades_left`.
- **Live.** A backtest and a live run give the same verdict on the same bars. In a live run:
  - **`step.evaluation` shows where you stand:** the day and its result, each limit, whether a new trade can start on the next bar, the flat-by time and the trades left.
  - **Your limit is a stop order.** The price at which the account would hit a limit is in the intents, with the reason `"account"`, and in `step.evaluation["level"]`. After a day's last bar it is the next day's stop, counted from that close.
  - **A limit hit at a bar's close** gives a market order for the next open. It stays listed until it fills, also after rows without prices.
  - **The flat-by close** is a market-on-close order in `step.on_close`, with the reason `"flat_time"`. If the last bars before that time arrive without prices, `step.intents` lists a market order for the next open instead, as soon as no other bar can end in time.
  - **Trades the rules would refuse** on the next bar are not listed, as far as Weir can know it at that moment. It decides from the time of each row, also of a row without prices.
- **When live orders can differ from the backtest.** Follow the intents and you get the backtest's trades, except in these cases, the most common first:
  - **A new trade hits a limit on the very bar it starts.** No stop is listed for it, because its price depends on your fill. Send the stop yourself as soon as you are filled. Its price is not in `step.evaluation` yet, but you can work it out:
    - Take the higher of `daily_floor` and `dd_threshold` from the last `step.evaluation`. If a new day has started since, use `step.values["cash"]` less your daily loss limit instead of `daily_floor`. If the old day's last bar was missing too, `dd_threshold` can be higher: see below.
    - Your room is `step.values["cash"]`, less the commission of the new trade, less that number.
    - For a buy, the stop is your fill price less room / (units × point value). For a sell, it is your fill price plus that.
    - With `DailyLoss(basis="realized")` leave the daily limit out: it has no stop.
  - **The drawdown limit moves inside the bar.** With `trail="intraday"` it rises as an open trade gains, but the listed stop is the one of the last close. Move your stop up with each new best price.
  - **The day's last bar is missing.** The old day's stop stays listed until the next bar arrives, but the backtest already uses the new day's. When the new day starts, work out the stop again as above, from `step.values["equity"]` of the last close:
    - For `daily_floor`, take that equity less your daily loss limit.
    - For `dd_threshold`, with `trail="eod"` (the default), take that equity less your drawdown, if it is higher than the last `dd_threshold`. It can't go above the starting balance, or your `lock_at=` instead, if you gave one; with `lock_at=None` there is no such cap. With another `trail=`, keep the last `dd_threshold`.
    - The commission is already paid, so don't take it off again.
  - **Other bars are missing and the next one comes late.** On the same day, a new trade is then allowed only on a bar that ends by `step.evaluation["flat_at"]`. Cancel a waiting entry when it is too late for that.
  - **The bars before the flat-by time never arrive.** No order to close is listed, because Weir doesn't know yet that they are missing. The backtest closes the position at the next bar's open, and you hear of it only once that bar has closed. Keep an order or an alarm of your own at the flat-by time.
  - **Rows without prices run into a new day.** An entry can be listed and then refused, because the first bar with prices is already too late for that day's flat-by time, or because the old day has just passed the evaluation. Before you send it, check the time, and whether your target is reached.
  - **A reversal hits a limit at the open.** It is listed as a reversal. The backtest closes the old position and doesn't open the new one. If the open is past your limit, send only the order that closes.
  - **A futures position, and no prices before the flat-by time.** The order to close is not listed, because the position may still roll first. Close it yourself at the next open.
  - **A stop or target acts on the buying bar** (`exits_on_fill_bar=True`). It isn't listed with the entry: work it out from your own rule and send it with the entry.
- **For now** the rules apply to one strategy trading one instrument, without `capacity=`. They run on both engines, bit for bit the same (`engine="auto"` picks Rust), and `save()` writes them as IR 25 for Rust and C. There are no ready-made settings for a named firm: fill in the numbers from your firm's current rulebook.

### Futures: rolling a position

**Futures are provisional.** `weir.futures`, `futures=` and what needs it (`roll_costs=`, `roll_fill=`, `contracts=`, `with_futures()`, `Margin.per_contract()`) may still change in a 1.x feature release, with a changelog entry. Saved futures strategies and their snapshots keep working, with the same results.

A strategy declared with `futures=weir.futures.Futures(weir.futures.NQ, bar="1h")` runs on a chain of contracts (`backtest(weir.futures.Chain(bars, weir.futures.NQ.listing(start, end)))`, [design 0038](docs/design/0038-futures-rolls.md)). When the roll rule switches contracts, the broker rolls the position at the next open: it sells the old contract at its open and buys the same number of the next one at its open (or the reverse for a short). Each leg pays the strategy's `costs`, or `roll_costs=Costs(...)` if given; `roll_fill="spread"` charges one `roll_costs` for the pair, as a calendar-spread order. The stop, the target and resting orders move with the position, multiplied by the roll's factor and put back on the tick grid, and the average price is carried the same way, so `from_entry` levels stay the same trade's. A trade spans its rolls: `res.trades` gains `rolls`, `roll_costs`, `entry_contract` and `exit_contract`, and `res.futures.fills` lists every leg. If the old contract opens through a stop, a target or a liquidation level on the roll's bar, the position is closed at that open instead, and an order that was waiting can open a new one in the next contract on the same bar: the exit comes first, in `res.trades` and in live `expected_fills`. If the new position closes on that bar too, its trade has the reason `unknown` and a blank exit price: its profit or loss is right, but the result doesn't record where it closed. Sizes are whole contracts, rounded down, and `weir.futures.Margin.per_contract(initial=..., maintenance=...)` gives margin in dollars per contract. A position that can't be rolled before its contract stops trading is closed at expiry (W0967). Live, `live.update(t, bars={"NQZ26": {...}, "NQH27": {...}})` takes each contract's bar; `step.roll` names the two legs and their contracts, and `backtest(live.log)` reproduces the live run. To restart a live futures program that has events, load its saved state (`state_bytes()`): its `warmup()` takes no event tables, so events that arrived late can't be replayed from the log.

**Live orders around a roll.** From the bar that decides a roll until the roll fills, some orders are good in one case only, depending on which contracts open on the next bar. Those are not in `step.intents`, but in `step.roll["orders"]`, a list for each case. `step.intents` holds only what is good in every case.

| Where | When to send it | What it holds |
|---|---|---|
| `step.intents` | as usual | the stop, the target and the account rules' stop in the old contract, marked `valid: "until_roll"`; an exit; the closing half of a reversal |
| `step.roll["orders"]["both_open"]` | only if both contracts open on the next bar | the roll's two legs; an entry in the new contract |
| `step.roll["orders"]["only_old_open"]` | only if the old contract opens and the new one doesn't | the same entry in the old contract; the close at the old contract's last open |
| `step.roll["orders"]["after_roll"]` | once the legs have filled | the stop, the target and the account rules' stop in the new contract |

- **Check your position on every step.** Compare what you hold, and in which contract, with `step.values["position"]` and `step.contract`, and stop if they differ. A program that reads only `step.intents` trades nothing twice and keeps its stop in the old contract on that bar, but it misses the roll, and may miss an entry or the close at an expiry. From the next step on, the orders are for a position it doesn't have.
- **Cancel the `"until_roll"` orders** once the legs have filled or the position is closed, before you place the `"after_roll"` ones. With both working, you could sell twice.
- **At the open you may not know yet which contracts open.** In a thin contract the first trade can come late in the bar. Decide beforehand how long you wait; after that, treat a contract that hasn't traded as not opened. This is a limit of following the backtest: an `"only_old_open"` market order sent after the wait can't get the old contract's open, which the backtest uses. And if the new contract still trades later in that bar, the backtest has rolled and you haven't.
- **An order for a contract that doesn't open isn't sent.** Follow each step's lists alone: what still applies is listed again on the next one.
- **The two legs** (reason `"roll"`), or one `calendar_spread` order, are for the next open. If the old contract opens through the stop or the target, that closes the position there: don't send the legs. If it opens through the account rules' stop, don't send them either, because your stop has closed the position; the backtest rolls first and closes in the new contract at its open, so its price and costs differ a little from yours. In general, never send legs for a position you don't hold.
- **Any entry** (market, limit or stop) is listed for each case, at its price in that contract. When the next bar is the old contract's last one, it is listed under `"both_open"` only, because the backtest opens nothing in a contract that is ending. Once that bar has passed, it is in `step.intents`, in the new contract.
- **An exit or a reversal** takes the roll's place: the old contract is closed at its next open, and nothing is rolled. A reversal's new position is an entry, listed as above.
- **The account rules' stop** in the new contract carries `estimate: True`, because the exact price depends on the prices and costs the roll fills at. Once both contracts have opened, a closer price is the old stop + the new contract's open - the old contract's open. When the roll has no factor (`step.roll["factor"]` is NaN), the listed `price` is `None`, and you need that sum to place the stop. The next step gives the exact price. With `margin=`, `step.margin["level"]` is the old contract's liquidation price until the roll has filled; no level is given for the new one before that.

**Live orders at an expiry.** When the next bar is the last one the held contract can trade, a market close with the reason `"expiry"` is listed. If there is no next contract, it is the only order, and no entries are listed from then on. With `exit_before=0`, it is also the only order when a roll would come too late: entries are listed again, in the next contract, from the next close on. If a roll is waiting, it is listed unless an exit, a reversal or the account rules already close the position, and it is under `"only_old_open"`: the position rolls if both contracts open, and is closed if only the old one does. If the old contract has no bar there at all, the backtest closes the position at its last close, which no order can do: close it as soon as you can.

**Other rules.** With account rules, a roll counts as one event: its costs count toward the loss limits, and a contract limit never cuts it. Futures programs save (IR 26, with their contract table) and run on the Rust engine, live and in snapshots, with the same results as the Python engine; `weir.sweep` takes a chain.

### Against a benchmark

```python
spy = prices["SPY"]                                    # a Series of closes, indexed by timestamp
res.stats(benchmark=spy)                               # stats()'s usual keys, then beta, alpha, ...
res.stats(benchmark=weir.Returns(daily_returns, name="60/40"), rf=0.04)
res.stats(benchmark=hold_result)                       # another backtest: its equity
res.by_year(benchmark=spy)                             # one row per calendar year
res.by_month(benchmark=spy).unstack()["return_pct"]    # the year x month grid
```

- **What a benchmark is.** A pandas Series of values (a price, an index, a NAV), or a Weir result, whose equity is used. Returns must be wrapped in `weir.Returns(...)`, which compounds them from 1. A series with a value at or below zero is refused, with a hint to wrap it. A price series includes dividends only if the data does: a price index without them understates the benchmark by its dividend yield, and overstates alpha by about beta times that yield.
- **What `stats(benchmark=)` adds.** `stats()`'s usual keys come first, unchanged, then: `beta` and `alpha_pct` (Jensen's alpha, annualised), each with a 95% interval; `correlation` (of the returns in excess of `rf=`, like beta and alpha); `active_return_pct` and `tracking_error_pct` (the mean and the spread of the strategy's return minus the benchmark's, annualised); `information_ratio`, with Lo's interval as for the Sharpe ratio; `up_capture_pct` and `down_capture_pct` (Morningstar's definition: a down capture above 100 means the strategy lost more than the benchmark when the benchmark fell; capture has no interval); the benchmark's own Sharpe ratio, return and max drawdown over the same periods; and the periods compared. Without `benchmark=`, `stats()` returns exactly what it did before. `rf=` (an annual rate, or a series of them) is taken off both sides' returns. It moves alpha; a constant rate leaves beta and correlation as they are, and one that varies (a series, or a return that spans several periods) moves them slightly. The default is 0, as in the Sharpe ratio. The intervals assume independent returns, like the Sharpe ratio's.
- **Alignment.** Each benchmark print is paired with the strategy's value at that moment (its last value at or before the print, never a later one), and each pair is filed under the strategy's own period on `stats()`'s grid, which `freq=` sets. A day that only one of the two trades on, such as a weekend for a weekday index against a strategy that trades every day, or for a weekday strategy against bitcoin, is merged into the next day both have, so both sides' moves over it land in the same return. Filling either side forward instead would give it a zero return on those days, which biases a daily beta of 1 down to about 0.7. W0941 and W0942 count the merged periods when they are periods of `stats()`'s grid (with `freq="D"`, for example). The relative statistics are annualised by `periods=` per period of that grid, so a return counts as every grid period it covers (with `freq="D"`, a return across a merged weekend counts as three; with the default `"B"`, Friday to Monday is one period anyway), and alpha comes out the same against a weekday index as against bitcoin. Where the benchmark starts late or ends early, only the overlap is compared, and W0940 names the stretch left out. Markets that close at different times of day share only part of each day's move: a strategy in New York against the Nikkei, or in Tokyo against the S&P 500, shows a daily beta well below the true one, with no warning. A weekly grid (`freq="W"`) leaves a smaller share of each period's move unshared, which narrows the gap. Timestamps are taken as given: a series stamped at the bar's open and one stamped at its close are a bar apart (W0943 flags daily closes stamped at midnight against a strategy with bars later in the day).
- **Years and months.** `by_year()` and `by_month()` cut the equity at its bars' own timestamps and give each calendar period's return (for an account that is never ruined, the years compound to `return_pct`), its Sharpe ratio with the interval, the drawdown within it, the trades closed in it, and whether the sample covers only part of it. With `benchmark=`, they add the strategy's and the benchmark's returns over the periods both have, and the difference between the two.
- **A ruined account** counts up to its ruin, as in `stats()`: the relative statistics include the −100% and stop there, and the tables stop at the ruin's year or month, which shows −100%. A benchmark at or below zero is refused.
- **Every result.** The same methods work on `Result`, `PanelResult` (the account; `res[name]` gives one sleeve) and `PortfolioResult`. They only read the equity, so they give the same numbers on both engines and in live ([design 0025](docs/design/0025-benchmark-results.md)).

## Research: is the best setting luck?

Every published default (an EMA length, an ATR multiple) was chosen from many tries, and the best of many backtests is biased upward. A 95% interval that excludes zero means much less after 390 settings were tried. `weir.research` has the standard corrections. They work on a plain **returns matrix**: one row per period, one column per setting, from any search, including one run in pandas.

```python
from weir.research import deflated_sharpe, pbo, walk_forward, random_settings, uniform, integers

space = {"key": uniform(0.5, 4.0), "atr_period": integers(5, 30)}
settings = random_settings(space, n=2_000, seed=1)   # a DataFrame; the same seed gives the same table
# ... run each setting; returns = DataFrame of daily returns, one column per setting

d = deflated_sharpe(returns)      # d["dsr"], d["dsr_eff"], d["p_max"], d["n"], d["n_eff"], d["best"]
p = pbo(returns)                  # p["pbo"], p["degradation"], p["p_oos_loss"]
w = walk_forward(returns, train="365D", test="90D")   # w["returns"], w["windows"], w["stats"]
```

- **`deflated_sharpe`**: the deflated Sharpe ratio of the best setting (Bailey and López de Prado 2014, as published). It is the probability that the best Sharpe ratio beats the maximum expected from N settings with no edge. It is conservative: on simulated settings with no edge, it exceeds 0.95 at most about 5% of the time, and often never. It also returns `p_max`, a max-statistic p-value (White's reality check, Gaussian-multiplier form): the probability that the best of these settings would do this well if none had an edge. `p_max` is computed from the settings' own correlations, and it rejects at its stated rate whether the settings are independent, nearly identical or in clusters. `n_eff` is the effective number of independent tries, and `dsr_eff` the DSR at that count. Pass `block=` for serially correlated returns: `p_max` then reads the dependence, and `dsr_serial` is the DSR with its error widened to match (`dsr` itself stays the published formula). With fewer than ten blocks of periods these are NaN, with W0977: so few blocks call noise significant. It refuses fewer than 30 periods.
- **`pbo`**: the probability of backtest overfitting by combinatorially symmetric cross-validation (Bailey et al. 2017). It cuts the periods into 16 blocks and tries all 12,870 ways of choosing half of them as the in-sample set. **It measures whether selection generalises, not significance:** if every setting rode the same lucky path, PBO is low with no edge at all.
- **`walk_forward`**: picks the setting with the best Sharpe in each training window (anchored, or `anchored=False` for rolling) and splices the picks' own returns over the following test windows. Ties go to the first setting. `min_trades=` with `trades=` excludes settings that barely traded, and `switch_cost=` charges each change of pick. The selection reads the training rows only, which a property test checks.
- **Identical columns count once** everywhere, and flat columns (never traded) not at all. Sharpe ratios inside these functions are per period, not annualised. Everything is deterministic for a given `seed`.
- **Fast enough for large searches:** 20,000 settings × 10 years of business days take 4.2 s for `deflated_sharpe` (10,000 draws) and 4.0 s for `pbo` (4 vCPUs).
- **For signals,** `ic_series(fwd, horizon=h)` turns a panel signal into its cross-sectional IC per timestamp, a series the statistics treat like returns. `h` is how many periods `fwd` looks ahead (`forward_returns(p, 20)` is 20). Consecutive ICs against 20-day returns share 19 of their 20 days, so a sweep uses the horizon: the Sharpe interval is Hansen–Hodrick's (5–8% false positives on no-edge signals at a nominal 5%, against 36–60% for an interval that treats the days as independent), walk-forward trains only on the periods known at each window's start, PBO leaves out the periods next to its block boundaries, and `p_max` draws its multipliers in blocks of 3h (it then reads about 8% at a nominal 5%; `dsr_serial`, which the report adds, is the conservative reading). Walk-forward doesn't compound the scores into an equity curve: `walk_forward(..., score=True)`, which a signal sweep uses, splices the picks' ICs and reads them as the sweep's table does (`sharpe`, its interval, and `score_mean`, the mean out-of-sample IC). Without a horizon the sweep warns W0977. See [design 0030 §14](docs/design/0030-labels.md#14-phase-2-as-built-luc-147).

These numbers are **not** in `stats()`, whose Sharpe ratio and interval are unadjusted for selection. They count the settings of one search: to count every search made on the same data, [track the dataset](#every-trial-on-the-data-tracked-datasets-and-a-locked-holdout). The calibration and timings are in [design 0017 §12](docs/design/0017-parameter-sweeps.md#12-phase-1-as-built).

### Running the search: `weir.sweep`

A parameter is an argument of a factory: `make(**setting)` returns a `@strategy`, `@portfolio` or `@signal`, so anything Python can vary (a window, a multiplier, the costs, the sizing, which indicator) is a parameter, and each setting compiles to the exact program it would be deployed as.

```python
def make(key=1.0, atr_period=10):          # must be a top-level function on Windows and macOS (spawn)
    @strategy(size=percent_of_equity(100), costs=Costs(commission_pct=0.04), capital=10_000.0)
    def ut_bot_trades(open: Price, high: Price, low: Price, close: Price) -> Orders:
        return Orders(entry=ut_bot(high, low, close, key, atr_period), when_in_position="reverse")
    return ut_bot_trades

sw = weir.sweep(make, btc_15m, settings=random_settings(space, n=2_000, seed=1),   # or grid={"key": [...], ...}
                reference={"key": 1.0, "atr_period": 10}, periods=365, freq="D", workers=4, keep=20)
sw.table          # one row per setting: its parameters, stats() (not adjusted for selection), fingerprint, same_as, error
sw.returns        # per-period returns, one column per setting: the input of the statistics above
sw.best(); sw.result(17); sw.program(17).save("best.weir-ir"); sw.curve(sw.best().name)
sw.report(train="365D", test="90D")   # N, distinct programs and trials, N_eff, best, reference percentile,
                                      # DSR, dsr_eff, p_max, PBO, walk-forward
```

- **Each row is its setting run alone**, bit for bit: `stats()`, the returns, the trades' P&L and the kept curves equal `make(**s).backtest(data)`'s on both engines, whatever the number of workers or the order they finish in. Settings that compile to the same program run once (`same_as`).
- **Processes, not threads:** most of a setting's time is Python around the engine. Workers fork on Linux (sharing the laid-out data) and spawn on Windows and macOS; `workers="threads:n"` and `workers=1` take any function.
- **Memory doesn't grow with settings × bars:** each setting is reduced at once to its `stats()` row, its per-period returns and its closed trades; only the `keep` best per-bar curves are kept, and any other is `sw.result(i).equity`.
- **Speed** (4 vCPUs, 4 workers; [bench/results.md](bench/results.md#parameter-sweeps-design-0017-phase-2)): 2,000 settings of UT Bot on 4 years of 15-minute bars in 12 s, with a parent process peaking at 193 MB; 5,000 settings on a 200-instrument, 10-year daily panel with sleeves in 4.3 minutes (359 MB), and 20,000 in 17 minutes (1.0 GB, 0.4 GB of it the returns).
- `settings=` also takes a list of dicts or a DataFrame; `make` may return `(program, columns)` for a setting with columns computed in Python; a signal needs `score=` (e.g. `ic_series(fwd)`). Settings whose factory or program fails get an `error` instead of statistics (`errors="raise"` stops). See [design 0017 §13](docs/design/0017-parameter-sweeps.md#13-phase-2-as-built).

### Walk-forward and the random-entry control on a sweep

```python
wf = sw.walk_forward(train="365D", test="90D")   # switching costs from the picks' holdings
wf["switch_cost_model"]                          # "holdings"; "given" with switch_cost=0.001, "none" with None
wf["windows"]                                    # per window: pick, Sharpe, switch_cost, switch_traded, switch_orders
c = sw.random_entry_control(runs=100, sample=200, seed=0)   # the best vs the best of shifted entries
c["percentile"], c["sharpe"], c["table_sharpe"], c["median"], c["p5"], c["p95"], c["backtests"]
```

- **Switching costs from holdings.** When walk-forward changes its pick, the account trades from the old setting's holdings to the new one's at the boundary close, and pays the strategy's own `Costs` on that trade (commission at the fill price, slippage and half spread). The new setting's holdings are scaled to the account's equity. A strategy's position that changes sign counts as two orders (a close and an open), as its broker fills a reversal; a portfolio fills each instrument once. Each pick is rerun once to read its holdings. A number or a function for `switch_cost=` is used as given, and `None` charges nothing. A signal's outputs are scores, which have no equity, so its sweep charges no switching cost and refuses one.
- **No lookahead.** A pick reads the training periods only, and its cost reads the holdings at the boundary close. Changing or truncating the data after a boundary leaves every earlier return and cost unchanged, bit for bit; the tests check this on single instruments and panels.
- **Best vs best.** `random_entry_control` on one strategy compares a single setting with single random runs, so on a setting picked from a sweep its percentile is biased upward. `sw.random_entry_control` draws a seeded sample of the distinct settings and reruns each on its real entries, rebuilt from its fills (each on the last bar with prices before its fill, with the side of the quantity filled). In each run, one circular shift moves every sampled setting's entries forward by the same number of bars, wrapping round at the end. The shifted settings keep their entries' sides and spacing, and nearly always their number (an entry wrapped onto a later one's bar is dropped, which is rare), and stay as alike as the real settings are; only the link to prices is gone. Each run keeps the best Sharpe ratio, and the real best of the same sample is ranked against those maxima. Under a true null this puts the real best at a mean percentile of about 50% ([design 0017 §17](docs/design/0017-parameter-sweeps.md#17-amendment-the-controls-random-entries-luc-79-approved)). The one exception measured is a strategy that is always in the market on prices whose volatility clusters, where the control is somewhat generous to the strategy. `sharpe` is the real best's rerun, the number that is ranked, and `table_sharpe` its backtest's; they differ when a limit entry rests, because its level depends on the bar it was placed on, and `report()` notes it. The control costs `runs` + 1 backtests per sampled setting (`sample=None` takes every setting). It allows at most one run fewer than the bars it shifts over, and its result doesn't depend on the number of workers. Portfolios and signals have no entries to replace and are refused.
- **W0908.** `weir.research.random_entry_control` on `sw.program(i)` warns that the setting was selected among N. The `reference=` setting doesn't warn.
- `sw.report(train=, test=)` uses the holdings costs; `control_runs=` adds the control. See [design 0017 §15](docs/design/0017-parameter-sweeps.md#15-phase-3-as-built) and [§17.7](docs/design/0017-parameter-sweeps.md#177-as-built).

### Is the result fragile? `weir.research.fragility`

A backtest assumes the costs you typed, bars that start where the vendor started them, and every trade, the lucky one included. `fragility` reruns a strategy under small, realistic stresses and says which ones break it ([design 0026](docs/design/0026-fragility.md)):

```python
from weir.research import fragility

rep = fragility(strategy, bars, base=minute_bars)   # base=: finer bars, for the shift rows
print(rep)            # a verdict per stress: breaks, weakens or holds
rep.breaks            # ["costs_x2", "shift_1/3", ...]
```

- **The stresses.** Every order one bar late (a market-on-close and a delisting are not); costs ×2 and ×3 (every cost, from the strategy or from the rules, scaled as an option on the broker, so the rules stay the same); the worst fill, where every market order and stop fills at the bar's worst price (its high for a buy, its low for a sell) and a bar that reaches both the stop and the target fills the stop; each bar's fills capped at 10% of its volume, for a strategy with a `volume: Volume` input (one with its own `capacity=` has its cap halved); one bar of delay, costs ×2 and the volume cap together (`combined`); the bars rebuilt from `base=` with their start moved by a third and two thirds of a bar; and the equity rebuilt without the best 1 and 3 trades.
- **The delay and the worst fill.** A delayed order fills at the open after next, and its stop and target move a bar late too. A market-on-close and a delisting are not late: they are placed ahead of time. Only bars with prices count, so an order that is already waiting isn't lost in a gap. The worst fill is a bound, not a rule anyone can trade, because a fill at the bar's high reads the bar's high: `rep.program("worst_fill")` runs in a backtest, and `live()` and `save()` refuse it. Limits, targets, market-on-close exits, liquidations and the exits of account rules at their level keep their prices. The rows `delay_1`, `worst_fill` and `combined` aren't run yet for a strategy with a size series, `size_at="decision"`, `lot=`, a `Trade`, `pyramiding=`, `part()` or several `leg()` targets; the report says so.
- **Verdicts.** A row *breaks* when its Sharpe reaches zero, and *weakens* when it stays positive but its 95% interval now includes zero. If the baseline's interval already includes zero, the report says that "holds" only means the point estimate stays positive.
- **With `control=300`**, each row also ranks the stressed strategy against random entries under the same stress, with the same random draws for every row. A Sharpe that crosses zero but still beats the random runs means the costs eat a real edge; one that falls to the middle means the stress removed the edge itself.
- **Warnings.** W0923 lists every stress that wasn't run (a strategy with no `volume` input), or had no effect (one with no costs), and why; W0924 says when the bars rebuilt from `base=` don't reproduce `data`'s backtest. One `@strategy`, one instrument or a panel with sleeves; portfolios, signals, futures strategies and programs with event inputs are refused for now.

### Every trial on the data: tracked datasets and a locked holdout

The statistics above count the settings of one sweep. They don't count the sweeps before it, or the ideas tried once and dropped. In a simulation with no edge anywhere, a researcher who ran up to ten sweeps and stopped at the first good p-value found one 41% of the time instead of 5%. `weir.dataset` keeps the count for you, in a directory next to the data file ([design 0027](docs/design/0027-holdout-and-ledger.md)):

```python
ds = weir.dataset("data/btc_15m.csv", track=True,    # creates data/btc_15m.csv.weir/
                  holdout="2025-04-01",              # every row from here on is locked
                  freq="D", periods=365, who="lb")   # the periods to count, as stats() takes them; your initials

def trend(fast=10, slow=50):
    @strategy(size=percent_of_equity(100), costs=Costs(commission_pct=0.04), capital=10_000.0)
    def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
        return Orders(entry=where(ema(close, fast) > ema(close, slow), 1.0, -1.0), when_in_position="reverse")
    return rules

trend(20, 100).backtest(ds)                          # recorded, and the same result as on ds.frame()
sw = weir.sweep(trend, ds, grid={"fast": [5, 10, 20], "slow": [50, 100]}, freq="D", periods=365, workers=1)
sw.report()                                          # the sweep's figures, then the ledger's: n_ledger, dsr_ledger, p_max_ledger
ds.ledger.stats()                                    # the best trial so far, against every trial on this data
ds.ledger.entries()                                  # one row per run

h = ds.unlock(sw.program(4), reason="best of the only sweep", who="lb")   # once, and it can't be undone
h.stats                                              # stats() on the holdout's periods alone
```

- **What counts as a trial.** Every backtest and every setting of a sweep on the dataset. Trials with identical returns count once, and one that never trades isn't counted. A sweep's reruns (`sw.result(i)`), the random-entry control's runs, and the stresses of `fragility` choose nothing, so they don't count.
- **`p_max_ledger` is valid for one look.** It asks whether the best of all the trials so far beats what the best of that many would do with no edge, with their correlations. Read once at the end, it rejects at its stated rate. Read after every sweep, to decide when to stop, it still finds an edge that isn't there 11 to 15% of the time. The holdout is the answer to that.
- **The holdout** is the last part of the data, from a time you declare at the start. No backtest, sweep or `ds.frame()` holds one of its rows until `ds.unlock(...)`, which tests a program (or a short list) on it once and records who, when, why and the result. Rows added to the file later are locked too. A holdout can't be moved, and is refused if a recorded run has already read any of it. When it is declared, Weir prints the smallest Sharpe ratio it could tell from zero: with one year of days, about 2.
- **Plain frames are recognised.** While the dataset is open, its rows passed to `backtest` or `weir.sweep` in another way are recorded too: the same file read with pandas or opened untracked, or its columns as a dict or keywords. One that holds locked rows warns W0927 and is recorded as an untracked look, which every later report shows. `weir.ledger.recognise(False)` turns this off, and the ledger says so. A backtest in chunks (`weir.read_parquet`, `weir.chunks`) of a tracked dataset is refused, because it can't be recorded.
- **It keeps you honest; it doesn't lock the file.** A process that never opened the dataset isn't noticed, nor is a rounded or resampled copy. You can still read the file elsewhere, edit the record or delete it. Edits show (W0926), because each line of the ledger holds the hash of the one before. Commit the directory to a private git repository for a record of when each line existed.
- **What the directory holds.** The file's name; fingerprints of the data and of the programs; each trial's Sharpe ratio, skewness, kurtosis and trade count; the settings of each sweep and the error of a setting that failed; the time of each run; the tags, the reasons and the name you give; the holdout's results, and the full program you unlock it for. It never holds your returns or the name of the machine. A setting that is a path (it starts like one, or ends in a file name after a slash) is kept as its last part: `"clients/acme/a.csv"` as `"a.csv"`. The same goes for a path in an error. Any other text is kept as you wrote it, so `"BTC/USD"` stays, and so does a folder alone, `"clients/acme"`.
- **What it says of your data.** Treat the directory as private if your data is. It holds no prices, but the results it records can give prices back to someone who knows the program, above all when it was run again and again on a file that grows day by day. Don't put it in a public repository if you may not publish the data. Of the data itself it holds the times and instruments of at most 16 rows before the holdout, each with a mark (one digit made from the row's values), too far apart to follow most prices; the names of the columns; and fingerprints (sha256) of the rows, which can confirm that someone else's data is the same as yours. Weir sends nothing anywhere.
- **Lines cut from the record show.** `ledger-last.json` holds the number of the ledger's last line. If lines are missing at the end, or that file is, or both files are, Weir says so (W0926) and refuses a new holdout.
- **Files:** Parquet, CSV with the timestamps first, or anything with `loader=`, a function that returns a pandas, Polars or Arrow frame. A `loader=` sees the whole file, the holdout included: a column it computes over all rows, such as a z-score or a back-adjusted price, carries the holdout into the rows before it, so compute each row from its own past, or in the program. `ds.between(start, end)` is part of the data. For data you can't write next to, `ledger_dir=` keeps the record elsewhere. Give it every time you open the file: without it, Weir doesn't know of that ledger and opens the whole file, holdout included.
- **Long records.** Recording a run takes a few milliseconds up to about 6,500 periods, and longer beyond (2 seconds at 30,000 periods, on 4 cores). Weir says so when tracking starts. With intraday bars, count days: `freq="D"`.

## Training a model: labels that can't leak

A model is trained on what came next: the return over the following week, or whether a price reached a target before a stop. In pandas those future values sit in the same frame as the features, and nothing stops one from slipping into the other. `@weir.training_set` keeps them apart ([design 0030](docs/design/0030-labels.md)). One function gives both, and it is the only place where `lead`, a value from the future, is allowed. What comes out of `lead` is a **label**. Anything computed from a label is one too, and a feature that reads one is a compile error:

```python
import weir
from weir import Price, TrainingSet, lag, log_return, rolling_std, training_set
from weir.labels import fwd_return, triple_barrier

@training_set
def momentum(open: Price, high: Price, low: Price, close: Price):
    vol = rolling_std(log_return(close), 20)
    return TrainingSet(
        features={"mom_20": close / lag(close, 20) - 1, "vol_20": vol},
        labels={"fwd_5": fwd_return(open, 5, skip=1),        # enter at the next open, hold 5 bars
                "tb": triple_barrier(open, high, low, upper=2 * vol, lower=2 * vol, max_bars=10).label})

ts = momentum.frame(df_long, bar="1D")   # one instrument or a panel; ts.X, ts.y, and when each label is known (ts.t1)
```

- **The features are an ordinary signal.** `momentum.features` is the program that made `ts.X`. It backtests, saves and runs live like any other, and its numbers live are those the model was trained on, bit for bit. The training set itself can't be saved or run live (W0110).
- **`ts.X` and `ts.y` are separate frames on purpose.** Joining them by hand is how a label ends up among the features, and Weir can't see it happen.
- **`triple_barrier`** labels each row with the outcome of the trade a Weir strategy would place there: entered at the next open, with its stop, target and time limit filled by the broker's own rules. With `side=`, it says whether that side's trade made money (meta-labels).
- **`bar=` is the length of a bar.** A label is known when the last bar it reads ends, and the data gives only when bars start. Weir doesn't guess it. If bars differ in length, give the longest (`"31D"` for monthly bars, `"25h"` for days that follow a clock change): a label may then count as known a little late, never early. It can be left out when the function's own timeframes or event inputs already declare it. If it looks too short for the data, such as `"1h"` for daily bars, Weir warns (W0978).
- **Delisted instruments keep their labels if the data says they delisted**: a `_delist` column that is 1 on an instrument's last row and 0 elsewhere, the one strategies read. Their last labels then end at that row's close. Rows that just stop prove nothing (a halt, a failed download, a session still to come), so without the column those labels are missing, never cut short. `ts.censored` counts the missing ones.
- **A rank waits for every instrument in it.** `cs_rank(fwd_return(close, 5))` is known only when the labels of all the instruments compared are, so that a model refitted live trains on the same ranks as a backtest. An instrument that stops without `_delist` leaves the ranks of its last rows unknown for all of them, and Weir warns (W0979).
- **A backtest differs in one way.** Without the `_delist` column, it takes an instrument whose rows stop early as delisted and closes its position.

**Splits.** A 5-day label shares most of its days with its neighbours' labels, so an ordinary cross-validation trains on part of the answer. `PurgedKFold` and `PurgedWalkForward` drop the training rows whose labels overlap the test rows. `PurgedKFold` also leaves out the rows after each test block for as long as the features and labels look back:

```python
import numpy as np
from weir.ml import PurgedKFold, PurgedWalkForward, cross_validate, walk_forward_predict

def fit(X, y):                   # any library: scikit-learn, LightGBM, PyTorch
    return np.linalg.lstsq(np.c_[np.ones(len(X)), X], y, rcond=None)[0]

def predict(model, X):
    return np.c_[np.ones(len(X)), X] @ model

res = cross_validate(ts, fit, predict, cv=PurgedKFold(5), label="fwd_5", metric="mse")   # res.scores, one row per fold
```

With scikit-learn, pass `cv=PurgedKFold(5).bind(ts)`. Its own splitters (`KFold`, `TimeSeriesSplit`) don't know when a label is known: `cross_validate` accepts them, and warns with the number of training rows that leak (W0981). K-fold trains on later data too, so use it to choose a model, never as a backtest.

**Trading on a model.** `walk_forward_predict` fits a model per window on the labels known by then, and gives its predictions as an event input. Each is visible from the end of its own row, so an order it triggers fills at the next open:

```python
from weir import Events, Orders, Ratio, Time, strategy, units, where

pred = walk_forward_predict(ts, fit, predict, cv=PurgedWalkForward("120D", "60D"), label="fwd_5")

@strategy(size=units(10), sleeves=10)
def follow(t: Time, open: Price, high: Price, low: Price, close: Price, pred: Events(p=Ratio, bar="1D")) -> Orders:
    return Orders(entry=where(pred.p > 0.001, 1.0, 0.0), exit=pred.p < 0.0)

follow.backtest(df_long, pred=pred.table)
```

Live, step `momentum.features.live()`, predict with the last window's model (`pred.models[-1]`), push the prediction with `live.event("pred", known_at=..., p=...)`, then update the strategy. The backtest predicts every row it would have predicted live, those just before a delisting included. Cross-validation's own predictions are refused as an input (W0110). A [synthetic study](case-studies/purged-labels/) checks all of this on data where the truth is known.

## Running a signal from Rust

A production system written in Rust (or C, C++ or Java through the C ABI) can run a signal with no Python in the process. Compile and check it in Python, then save it:

```python
mean_rev.save("mean_rev.weir-ir")   # IR 7 text (IR 8 for sleeves, IR 27 for a portfolio, or IR 9 with `absent="last_close"`, IR 10 for a stop-and-reverse broker with a market-on-close, IR 11 for such a portfolio on a tick grid, IR 12 with a timeframe, IR 13 with `fresh`, IR 14 with design 0019's rolling operators, IR 15 with `capacity=`, IR 16 with `margin=` or financing, IR 27 with `capacity=`, funding and a stop, target or breakeven, IR 29 with a size series, `size_at="decision"` or `lot=`, IR 30 with rules that read their `Trade`, IR 31 with `pyramiding=`, `part()` or several targets, IR 32 with `cs_bucket`, `cs_regression` or another of design 0024's cross-sectional operators, IR 33 for the fragility report's `rep.program("delay_1")`): the program, its inputs and outputs, with units
```

and load it with the [`weir-signals`](https://crates.io/crates/weir-signals) crate ([source](engine/)), which has the same version as the Python package:

```toml
[dependencies]
weir-signals = "0.9"
```

```rust
use weir_signals::Program;

let program = Program::load("mean_rev.weir-ir")?;   // or Program::from_ir(include_str!("mean_rev.weir-ir"))?
let close = program.input_index("close").unwrap();   // resolve names once, at start-up
let mut stream = program.stream();
let z: f64 = stream.update(&[101.5, 300.0])?;        // one tick (close, vol): the same bits as `backtest` and `live` in Python
```

The type, unit and lookahead checks stay in one place, the Python compiler; Rust only runs the result. Timestamp inputs are declared in the file, so a tick whose time goes backwards is a `TickError`, not a wrong value. Signals with calendar fields (`hour(t, tz)`, `session_open`, ...) save too: the file carries each time zone's UTC offsets for 1970 to 2099 (and a calendar's sessions over that calendar's own range), and Rust computes the fields from them, bit for bit as Python does within those dates. Panel signals with `cs_*` operators save like any other; Rust runs them over many instruments with `Program::backtest_panel` and `PanelStream`. To try a saved file without writing Rust, the `weir-run` example binary runs it on a file of columns:

```bash
cargo run --release --example weir-run -- --describe mean_rev.weir-ir   # inputs, outputs, fingerprint
cargo run --release --example weir-run -- mean_rev.weir-ir data.cols    # one line of output bits per tick
cargo run --release --example weir-run -- --panel momentum.weir-ir data.panel   # many instruments
```

Tests save random programs and strategies, run them through `weir-run` and require Python's bits exactly. See [Rust and C in detail](docs/rust.md) for the file format, the version policy and the error types, and [design 0006](docs/design/0006-rust-api.md).

**The tick path doesn't allocate or panic.** Once a stream exists, `update` allocates nothing and never panics, for any input bits, rejected calls included; the one exception, a time window holding more points than it ever has, moves to start-up with `stream.reserve_time_windows(n)`. A counting allocator checks this on random programs of every kind, and `cargo fuzz` targets search for panics and live/backtest mismatches. C and C++ programs use the same engine through [`weir.h`](engine-capi/include/weir.h), which CI compiles and runs against on Linux, macOS and Windows ([guarantees, the C header and fuzzing](docs/rust.md#guarantees-on-the-tick-path)).

**Restart without a replay.** `stream.snapshot()` saves a stream's exact state as bytes, and `Stream::restore(&program, &bytes)` brings it back after a restart: the restored stream continues bit for bit as if it had never stopped, so a live process needn't replay its history through `warmup`. Panel streams too, lanes included, and from C with `weir_stream_snapshot` / `weir_stream_restore`. The bytes are the ones Python's `live.save_state(path)` writes, so state warmed up in Python restores here, and the reverse ([from Python](#restarting-without-replaying-history)). A snapshot of another program, a changed byte or a cut-short file is refused with a `SnapshotError`, never a panic ([snapshots](docs/rust.md#snapshots-restarting-without-a-replay)).

**One `update` call**, from Rust, measured by `cargo bench --bench tick` ([`engine/benches/tick.rs`](engine/benches/tick.rs)): batches of 64 calls timed with `Instant`, after 20,000 warm-up ticks of one-second bars, on a cloud VM with 4 vCPUs of an Intel Xeon at 2.30 GHz (Linux, Rust 1.100). Shared machines are noisy: the p50s varied by up to 30% between runs, and the max is an occasional scheduler pause.

| Program | Inputs | Nodes | p50 | p99 | max |
|---|---:|---:|---:|---:|---:|
| z-score (20 bars) | 1 | 5 | 30 ns | 35 ns | 0.9 µs |
| ATR Trend ([case study](case-studies/tradingview-strategies/)) | 3 | 40 | 123 ns | 334 ns | 1.8 µs |
| time-window EMA (5 min half-life, 10 min std) | 2 | 6 | 102 ns | 291 ns | 3.2 µs |
| ATR Trend strategy (the broker) | 6 | 70 | 213 ns | 460 ns | 1.5 µs |

## Limitations and roadmap

**Upgrading:** before 1.0, a new release may change how things are written or what a strategy computes. [Upgrading Weir](docs/explanation/compatibility.md) says what holds today and what is promised from 1.0.

Weir 0.9 is a working core, not a finished product. The priorities below come from porting real strategies (the [TradingView case study](case-studies/tradingview-strategies/) and an audit of a forex bot). Weir's guarantees held every time, but the same missing pieces blocked strategy after strategy. Speed never did.

**Known limits**
- **Cash dividends are paid only with `dividends="cash"`.** Without it, an account that holds shares over a dividend shows the price drop as a loss, because the dividend isn't paid to it ([what to do](#adjusted-prices-splits-dividends-and-rolls)).

**Done**
- [x] **Recursive state**, `scan` ([#13](https://github.com/Dodaflop1/weir/issues/13)): latches, trend states and trailing stops (UT Bot). It was the most common blocker.
- [x] **Multiple outputs** per signal ([#5](https://github.com/Dodaflop1/weir/issues/5)).
- [x] **Order and position layer** with TradingView-compatible fills ([#14](https://github.com/Dodaflop1/weir/issues/14), [design](docs/design/0014-order-layer.md)): market and resting limit entries, stops, targets, break-even, market-on-close exits, sizing and costs, with live order intents guaranteed to replay the backtest's trades. All five case-study strategies run on it. Every case study had needed a hand-written simulator, and that's where the real backtest/live gaps came from.
- [x] **Polars and Arrow input** ([#7](https://github.com/Dodaflop1/weir/issues/7)): zero-copy for float64 columns without nulls, timestamps in any unit and time zone, results in the input's own library (see [Input data](#input-data-pandas-polars-arrow)).
- [x] **Timestamps and session logic** ([#3](https://github.com/Dodaflop1/weir/issues/3), [design](docs/design/0003-timestamps.md)): the `Time` type, time-zone-aware calendar fields, time windows (`rolling_mean(x, "5min")`) and clock-based sessions (`session_open`, `session_close`).
- [x] **Fixed-point prices** ([#2](https://github.com/Dodaflop1/weir/issues/2), [design](docs/design/0002-fixed-point-prices.md)): `Price(tick=0.01)`, so price arithmetic and the broker's levels are exact on both engines.
- [x] **Wheels on PyPI** as [`weir-signals`](https://pypi.org/project/weir-signals/), with prebuilt engines for Linux, macOS and Windows: 0.1.0, 0.2.0, 0.3.0, 0.4.0, 0.5.0, 0.6.0, 0.7.0, 0.8.0, 0.8.1, then 0.9.0.
- [x] **Many instruments at once**, released in 0.2.0 ([#4](https://github.com/Dodaflop1/weir/issues/4), [design](docs/design/0004-cross-sectional.md)): panel backtests and the `cs_*` operators run on both engines, and from Rust (see [Many instruments](#many-instruments-panels-and-cross-sections)).
- [x] **A native Rust API**, released in 0.2.0 ([#6](https://github.com/Dodaflop1/weir/issues/6), [design](docs/design/0006-rust-api.md)): `signal.save()`, `weir_signals::Program::load` and the `weir-run` example binary (see [Running a signal from Rust](#running-a-signal-from-rust)).
- [x] **Strategies on many instruments**, released in 0.3.0: `@strategy(sleeves=n)` gives each instrument its own broker and sleeve (see [Strategies on many instruments](#strategies-on-many-instruments)).
- [x] **Case studies on every Binance coin**, delisted ones included: [momentum in crypto](case-studies/crypto-momentum/) and [the TradingView strategies](case-studies/crypto-universe/).
- [x] **Live panels from Python**, released in 0.3.0: `live(universe=...)` for signals and strategies, and the assembler that decides when a timestamp is complete (see [Live on many instruments](#live-on-many-instruments)).
- [x] **Rust guarantees**, released in 0.3.0 ([#6](https://github.com/Dodaflop1/weir/issues/6), [design](docs/design/0006-rust-api.md)): no allocation and no panic on the tick path, tested with a counting allocator and fuzz targets (run weekly in CI), the `benches/tick.rs` benchmark, and a C header, [`weir.h`](engine-capi/include/weir.h), with a C smoke test in CI (see [Running a signal from Rust](#running-a-signal-from-rust)).
- [x] **Snapshots of live state from Rust and C**, released in 0.4.0 ([#6](https://github.com/Dodaflop1/weir/issues/6), [design](docs/design/0006-rust-api.md)): `Stream::snapshot` / `Stream::restore`, the same for panel streams, and `weir_stream_snapshot` / `weir_stream_restore` in C; a restored stream continues bit for bit (see [Running a signal from Rust](#running-a-signal-from-rust)).
- [x] **A portfolio broker, phases 1 and 2**, released in 0.4.0 ([design 0015](docs/design/0015-portfolio-broker.md)): `@portfolio` with target weights and shared cash, on both engines, Rust included (see [Portfolios](#portfolios-target-weights-and-shared-cash)).
- [x] **Snapshots from Python**, released in 0.4.0 ([#6](https://github.com/Dodaflop1/weir/issues/6), [design](docs/design/0006-rust-api.md)): `live.save_state(path)` and `weir.load_state(signal, path)` for live signals, strategies and live panels, on both engines, in the same bytes as Rust's snapshots: state warmed up in Python restores in a Rust process, and the reverse (see [Restarting without replaying history](#restarting-without-replaying-history)).
- [x] **On crates.io** as [`weir-signals`](https://crates.io/crates/weir-signals), from 0.4.0, released together with PyPI under the same version ([#6](https://github.com/Dodaflop1/weir/issues/6), [design](docs/design/0006-rust-api.md)).

- [x] **Higher timeframes, phase 1**, released in 0.5.0 ([design 0018](docs/design/0018-timeframes.md)): `timeframe("1D", bar="15min")`, completed and `so_far` bars, indicators on the daily clock, for the 24/7 UTC calendar on the Python engine (see [Higher timeframes](#higher-timeframes)).
- [x] **Higher timeframes, phase 2**, released in 0.5.0 ([design 0018](docs/design/0018-timeframes.md)): calendars: `"24/7"` in any time zone, `"FX"`, exchange calendars through `exchange_calendars` (`pip install "weir-signals[calendars]"`: NYSE holidays and half days, CME days labelled by the day they end), `Calendar` objects, and `"month"`, on the Python engine (see [Higher timeframes](#higher-timeframes)).
- [x] **Higher timeframes, phase 3**, released in 0.5.0 ([design 0018](docs/design/0018-timeframes.md)): the Rust engine and saved programs (IR 12): `engine="auto"` sends timeframe signals to Rust, `save()` writes their calendars, and snapshots work, on both engines (see [Higher timeframes](#higher-timeframes)).
- [x] **Higher timeframes, phase 4**, released in 0.5.0 ([design 0018](docs/design/0018-timeframes.md)): `day.fresh` for cross-sections on panels (IR 13), on both engines, with a strategy and a portfolio example (see [Higher timeframes](#higher-timeframes)).
- [x] **Higher timeframes, phase 5**, released in 0.5.0 ([design 0018](docs/design/0018-timeframes.md)): the validation in the [TradingView case study](case-studies/tradingview-strategies/#a-daily-trend-filter-the-0000-label): a daily trend filter on BTC, SPY and NQ, correct against the naive pandas join.
- [x] **Two exits in one bar, phase 1**, released in 0.5.0 ([design 0016](docs/design/0016-two-exits-per-bar.md)): stop-and-reverse strategies with `exit_on_close=` and with sleeves (delistings), on the Python engine (see [Strategies](#strategies-orders-fills-and-costs)).
- [x] **Two exits in one bar in Rust**, phase 2, released in 0.5.0 ([design 0016](docs/design/0016-two-exits-per-bar.md)): the Rust engine runs them bit for bit with Python, from Python (`engine="auto"` picks Rust) and from saved files (IR 10, 18 broker outputs), with snapshots.
- [x] **The reversing case-study strategies on the panel**, phase 3 of [design 0016](docs/design/0016-two-exits-per-bar.md), released in 0.5.0: UT Bot and EWO/RSI as published, on [case study 3](case-studies/crypto-universe/)'s 709 coins, with each sleeve bit for bit its coin run alone.
- [x] **A delisting always closes the position**, released in 0.5.0 (LUC-64): with sleeves, a position open on an instrument's delisting bar is closed at its close even when the strategy's `exit_on_close` is NaN there (it used to stay open); the same for a portfolio's `Weights(delist=...)`. Programs saved before keep their meaning. **Upgrading a live strategy:** a sleeve strategy with `exit_on_close`, or a portfolio with `delist=`, recompiled from source has a new program fingerprint, so `weir.load_state` refuses a snapshot saved before the upgrade (`WrongProgramError`; Rust's `Stream::restore` refuses it the same way): restart it by replaying its history instead (`live.warmup(log)` for a strategy).
- [x] **The portfolio broker's lots and minimum orders**, phase 3 of [design 0015](docs/design/0015-portfolio-broker.md), released in 0.5.0: `Weights(lot=...)` rounds targets toward zero to whole lots, `min_notional=` keeps back small orders, and open and close may be on a tick grid (IR 11), on both engines and live (see [Portfolios](#portfolios-target-weights-and-shared-cash)).
- [x] **Live portfolios**, phase 4 of [design 0015](docs/design/0015-portfolio-broker.md), released in 0.5.0: `@portfolio(...).live(universe=...)` with intents, expected fills and delisting closes per step, the assembler, and snapshots on both engines (see [Live portfolios](#live-portfolios)).
- [x] **Overfitting statistics**, phase 1 of [design 0017](docs/design/0017-parameter-sweeps.md), released in 0.5.0: `deflated_sharpe` (with the max-statistic p-value and the effective number of trials), `pbo`, `walk_forward`, `random_settings` and `ic_series` in `weir.research`, on a returns matrix from any search (see [Research](#research-is-the-best-setting-luck)).
- [x] **Parameter sweeps**, phase 2 of [design 0017](docs/design/0017-parameter-sweeps.md), released in 0.5.0: `weir.sweep` runs thousands of settings across worker processes (fork or spawn, so Windows too), each row bit for bit its setting run alone, with the statistics above as methods and `report()` (see [Running the search](#running-the-search-weirsweep)).

- [x] **Intraday panel sweeps**, phase 5 of [design 0017](docs/design/0017-parameter-sweeps.md#14-phase-5-as-built), released in 0.6.0: panel sweeps store only the columns their reduction reads (`backtest_panel_long_outputs` in Rust, `weir_panel_batch_long_outputs` in C); 100 settings on case study 3b's 15-minute panel of 208 coins take 82 s on 4 workers.
- [x] **Sweeps composed with the controls**, phase 3 of [design 0017](docs/design/0017-parameter-sweeps.md), released in 0.6.0: walk-forward switching costs from the picks' holdings, the best-vs-best random-entry control, and W0908 (see [Walk-forward and the random-entry control on a sweep](#walk-forward-and-the-random-entry-control-on-a-sweep)).
- [x] **The TradingView case-study rerun**, phase 4 of [design 0017](docs/design/0017-parameter-sweeps.md#16-phase-4-as-built), released in 0.6.0: the five strategies swept over grids around their published settings (874 settings in all), with the overfitting statistics and walk-forward with switching costs; and the best-vs-best random-entry control, interpreted since the fix below (see [the case study](case-studies/tradingview-strategies/#parameter-sweeps-design-0017)).
- [x] **A fair best-vs-best control**, released in 0.6.0 ([design 0017 §17](docs/design/0017-parameter-sweeps.md#17-amendment-the-controls-random-entries-luc-79-approved)): one circular shift per run, shared by every sampled setting, moves the settings' real entries, so the random settings are as alike as the real ones; on a true null the real best's mean percentile is about 50%, where phase 3's control gave 5.8% to 39.5% across the design's measurements.
- [x] **Event inputs, phase 1**, released in 0.7.0 ([design 0023](docs/design/0023-events.md)): tables of dated events, such as funding rates or earnings reports, joined to your bars only from the moment each was published, on the Python engine (see [Event inputs](#event-inputs-data-published-at-a-time)).
- [x] **Margin, liquidation and financing, phases 1 and 2**, released in 0.7.0 ([design 0022](docs/design/0022-margin.md)): `margin=Margin(initial, maintenance, liquidation_fee_pct)` for strategies and sleeves (entries cut by initial margin, liquidation on the bar's extreme at the exact level), borrow fees, carry and perpetual funding (constant or per bar, `weir.margin.funding_per_bar`), `res.margin` and `step.margin`. It runs on both engines, bit for bit the same: a strategy with `margin=` or financing saves as IR 16 (IR 27 with `capacity=`, funding and a stop, target or breakeven) and `engine="auto"` runs it in Rust, with or without `capacity=`. Snapshots taken in phase 1 restore in both engines, except a snapshot of a strategy that also uses a calendar field (`hour(t, tz)`, `session_open`, ...), which both refuse with `WrongProgramError`. Portfolios get margin in phase 3.
- [x] **Capacity and liquidity, phases 1 and 2**, released in 0.7.0 ([design 0021](docs/design/0021-capacity.md)): `capacity=Capacity(max_participation, impact=k)` caps each bar's fills by volume, cancels an entry's unfilled rest, carries an exit's rest to the next open, and charges square-root price impact; `res.capacity`, live `max_qty` and `step.unfilled`. It runs on both engines, bit for bit the same: a strategy with `capacity=` saves as IR 15 (IR 27 with funding and a stop, target or breakeven) and `engine="auto"` runs it in Rust. Snapshots taken in phase 1 restore in both engines, except a snapshot of a strategy that also uses a calendar field (`hour(t, tz)`, `session_open`, ...), which both refuse with `WrongProgramError`.
- [x] **Rolling order statistics, covariance and regression, phases 1 and 2**, released in 0.7.0 ([design 0019](docs/design/0019-indicators.md)): `rolling_median`, `rolling_quantile`, `rolling_rank`, `rolling_cov`, `rolling_corr`, `rolling_regression`, `rolling_meandev` and `rolling_weighted` on both engines, with live snapshots, bit for bit the same in each. A signal that uses them saves as IR 14 and `engine="auto"` runs it in Rust. Snapshots taken in phase 1 restore in both engines, except a snapshot of a signal that also uses a calendar field (`hour(t, tz)`, `session_open`, ...), which both refuse with `WrongProgramError`.
- [x] **Indicators, phase 3**, released in 0.7.0 ([design 0019](docs/design/0019-indicators.md)): `weir.ta`, TradingView's `ta.sma`, `ema`, `rma`, `wma`, `tr`, `atr`, `stdev`, `bb`, `kc`, `rsi`, `macd`, `stoch`, `stoch_kd`, `cci`, `dmi` and `percentile_nearest_rank`, written with Weir's own operators. Each is checked against a transcription of Pine's reference manual and, where the definitions agree, against TA-Lib. They are not yet checked against TradingView's own values: a Pine script that plots them is in the repository, and the tests compare its export when one is present. Golden files pin each definition and its default arguments; from the release that ships them, a definition found wrong keeps its output and warns W0920, and the corrected one gets a new `convention=` name.

- [x] **A fragility report**, phase 1 of [design 0026](docs/design/0026-fragility.md), released in 0.8.0: `weir.research.fragility` reruns a strategy with costs ×2 and ×3, bar boundaries moved by a third and two thirds of a bar, and its best 1 and 3 trades dropped, and says which stresses break it, with the random-entry control under each stress. Phases 2 and 4, on `main` and not yet released: every order one bar late, the worst fill, a volume cap of 10%, and the delay, costs ×2 and the cap together.
- [x] **Everyday operators**, released in 0.8.0 ([design 0040](docs/design/0040-everyday-operators.md)): `crossover`, `crossunder`, `highest`, `lowest`, `bars_since_highest`, `bars_since_lowest`, `valuewhen`, `%`, `floor`, `ceil`, `round`, `cumprod`, `rolling_skew`, `rolling_kurt`, and `either` / `both`, an "or" and an "and" that a condition still warming up can't hide. Both engines, live and backtest, bit for bit. A signal that uses `%`, rounding, `cumprod`, skew, kurtosis, bars since the high or low, or `valuewhen` saves as IR 20; the others build existing operators and keep their version.
- [x] **Event inputs live, phase 2**, released in 0.8.0 ([design 0023](docs/design/0023-events.md#13-phase-2-as-built)): the same signals, strategies and portfolios run live, with the same results as a backtest, bit for bit, late events and restarts included (see [Live](#live)).
- [x] **Event inputs in Rust, phase 3**, released in 0.8.0 ([design 0023](docs/design/0023-events.md#14-phase-3-as-built)): signals, strategies and portfolios with an event input run on the Rust engine, which `engine="auto"` now picks, with the same results as the Python engine in backtests and live, bit for bit.
  - `signal.save()` writes them as IR 17, so they also run from Rust and C with no Python: a backtest takes the event tables, and a live stream takes each event as it arrives (`Stream::push_event`, `weir_stream_push_event`).
  - Snapshots move both ways: warm up in Python and continue in a Rust process running the saved file, or restore a Rust process's snapshot with `load_state`. Snapshots taken on `main` during phase 2 are refused (`WrongProgramError`).
  - In Rust and C, a live stream holds 64 events per input between two updates until `reserve_events` makes room for more; from Python it grows as needed.
- [x] **Event inputs, phase 4**, released in 0.8.0 ([design 0023](docs/design/0023-events.md)): the validation, with the naive join beside Weir's on Binance's funding rates (real data, [case study](case-studies/crypto-intraday/#funding-rates-the-naive-join-design-0023)) and on synthetic earnings; `res.events`, the bar on which each event became visible; perpetual funding charged from an event input with `new_sum`; and the guide to [event inputs](#event-inputs-data-published-at-a-time), with the VIX as a signal ([design 0041](docs/design/0041-options-scope.md)'s phase 0).
- [x] **Stop and stop-limit entries, expiry and cancel**, phase 1 of [design 0036](docs/design/0036-order-layer-v2.md), released in 0.8.0: `Orders(entry_type=stop(price))` and `stop_limit(stop, limit)`, which fill when the price reaches a level (at the open on a gap, as a broker does), `expire=n` and `cancel=`, on both engines, live and in saved programs (IR 19), bit for bit the same in each (see [Strategies](#strategies-orders-fills-and-costs)). The [bull flag with the video's buy-stop](case-studies/order-layer-v2/) checks it against the gap the bull-flag study measured; its real-data run is still to come.
- [x] **Slippage and spread as a percent of the price**, phase 1 of [design 0039](docs/design/0039-costs-over-time.md), released in 0.8.0: `Costs(slippage_pct=, half_spread_pct=)`, rounded up to whole ticks once per fill on a tick grid, each fill's adverse move in `res.bars` and `expected_fills`, `res.costs()`, and walk-forward switches charged the same percents, on both engines, live and in saved programs (IR 21), bit for bit the same in each (see [Strategies](#strategies-orders-fills-and-costs)). Extra slippage on stops is its next phase.
- [x] **Managing a trade**, phase 2 of [design 0036](docs/design/0036-order-layer-v2.md), released in 0.8.0: stops and targets that can act on the buying bar (`exits_on_fill_bar=True`, which is what TradingView does), trailing stops (`trail()`) and a breakeven that moves the stop (`Breakeven()`), on both engines, live and in saved programs (IR 22), bit for bit the same in each (see [Strategies](#strategies-orders-fills-and-costs)).
- [x] **Costs that change over time**, phase 2 of [design 0039](docs/design/0039-costs-over-time.md), released in 0.8.0: slippage and spread by time of day (`by_time`) or from a column of your data, the last good value kept through gaps (with a report), an optional limit on how old a cost may be, on both engines, live and in saved programs (IR 23), bit for bit the same in each (see [Strategies](#strategies-orders-fills-and-costs)). The [bull flag under four cost models](case-studies/costs-over-time/) compares a cent a share, a percentage and an opening-window timetable (its numbers illustrative until real fills are measured); its real-data run is still to come.
- [x] **How far each trade went for and against you**, released in 0.8.0: `res.excursions(data)` gives each closed trade's worst and best price while it was open ([design 0036](docs/design/0036-order-layer-v2.md), §3.5), as prices, percents and R, and `res.excursion_summary(data)` compares winners with losers (see [Strategies](#strategies-orders-fills-and-costs)). Results only: no trade, output or saved program changes.
- [x] **Adjusted prices, phases 1 and 2**, released in 0.8.0 ([design 0020](docs/design/0020-adjusted-prices.md#11-phase-1-as-built-luc-141)): `adjusted(close)` builds an adjusted price from the prices that traded and a table of splits, dividends and rolls, using each one only once it took effect and was known; comparing an adjusted price with a fixed number, or giving it to the broker, is a compile error (see [Adjusted prices](#adjusted-prices-splits-dividends-and-rolls)). Backtests and live on both engines and in saved programs (IR 18 or later), bit for bit the same in each; the broker's handling of a split is phase 3, below.
- [x] **Prop-firm evaluation rules**, phases 1 and 2 of [design 0037](docs/design/0037-account-rules.md), released in 0.8.0: a daily loss limit, a maximum drawdown (fixed, or rising with the balance at each day's close or at any moment), contract and trade limits, a time to be flat by, and a profit target, enforced the moment the price reaches them, on the exchange's trading days; `res.evaluation` says on which day the evaluation passed or failed, and why. One instrument, on both engines, live and in saved programs (IR 25), bit for bit the same in each.
- [x] **Results against a benchmark**, released in 0.8.0 ([design 0025](docs/design/0025-benchmark-results.md)): `res.stats(benchmark=spy)` adds beta and alpha (each with a 95% interval), correlation, the tracking error and the information ratio, up and down capture, and the benchmark's own Sharpe ratio, return and drawdown; `res.by_year()` and `res.by_month()` give each period's return beside the benchmark's. The strategy is compared at the benchmark's own prints, never with a later value, and days that only one side trades are merged into the next common day rather than filled forward (W0940 to W0944). It works on `Result`, `PanelResult` and `PortfolioResult`, with the same numbers on both engines and live (see [Against a benchmark](#against-a-benchmark)).
- [x] **Calendar fields in Rust and C**, released in 0.8.0 ([design 0003 §8](docs/design/0003-timestamps.md)): a signal or strategy that reads `hour(t, tz)`, `weekday`, `local_date` or another calendar field, or `session_open` or `session_close`, saves as IR 24 instead of failing with W0501, and runs from Rust and C with no Python, bit for bit the same as Python. The file carries each time zone's UTC offsets for 1970 to 2099 and each calendar's sessions, so the engine needs no time-zone database; Rust refuses a row outside that range (`TickError::CalendarRange`). The saved file keeps the program's fingerprint, so live snapshots move between Python and Rust.
- [x] **Futures: rolling a position, phases 1 to 3**, released in 0.8.0 ([design 0038](docs/design/0038-futures-rolls.md)): a strategy declared with `futures=` runs on a chain of contracts, and when the roll rule switches contracts the broker rolls the position at the next open, with `roll_costs=` and `roll_fill="spread"`, its stop, target and resting orders moved by the roll's factor, whole contracts and `Margin.per_contract`; a trade spans its rolls, and `res.futures.fills` lists every leg (see [Futures](#futures-rolling-a-position)). Programs declared with `futures=` save as IR 26 with their contract table and run on the Rust engine by default, in backtests, live (`Stream::update_chain` from Rust and C) and across snapshots on either engine, with the same results as the Python engine; `weir.sweep` takes a chain.
- [x] **The broker across splits**, phase 3 of [design 0020](docs/design/0020-adjusted-prices.md), released in 0.8.0: on the bar where a split of q new shares per old takes effect, the broker holds q times the shares, with its average price, stop, target and resting entry divided by q, and a portfolio's instruments likewise (rounded to `Weights(lot=)`, the remainder paid in cash); cash and equity don't change, so a 2-for-1 split no longer shows as a 50% loss or fills a stop set the bar before. It is on for every strategy and portfolio that uses `adjusted()`, and `splits=True` turns it on for others; trades get a `split_ratio` column. Both engines, live, on panels and in saved programs (IR 18), bit for bit the same in each.
- [x] **Paper trading, phases 1 and 2**, released in 0.9.0 ([design 0034](docs/design/0034-paper-trading-and-connectors.md)): `weir run` feeds a strategy or a portfolio one closed bar at a time, from a file or a live feed, fills its orders on paper and keeps a record; a run can be stopped and continued, and `weir replay` checks that the backtest of its bars gives the same run, bit for bit. It is provisional (see [the guide](docs/guides/paper-trading.md)).
- [x] **Real fills against the model's, phases 1 to 4**, on `main`, not yet released ([design 0031](docs/design/0031-fill-reconciliation.md)): every live intent carries a client order id, and `weir.reconcile` compares a broker's executions with the backtest of the same bars: what each order cost and which didn't fill, the difference between the two accounts split exactly into its causes, and the measured slippage as a new `Costs` for you to put in the strategy. It reads files on your computer only, and is provisional (see [the guide](docs/guides/reconciliation.md)).

**On `main`, not yet released**
- [x] **Cash dividends in the broker**, phase 4 of [design 0020](docs/design/0020-adjusted-prices.md): `dividends="cash"` on a strategy or portfolio pays each dividend on the shares held into its ex-date, and charges it to a short, on both engines, live and in saved programs (IR 28), bit for bit the same in each (see [Adjusted prices](#adjusted-prices-splits-dividends-and-rolls)).
- [x] **Back-adjusted futures prices**, phase 5 of the same design: `adjusted(close, method="difference")` and the type `BackAdjustedPrice`, whose differences, averages and comparisons compile and whose ratios and fixed levels don't, on both engines, live and in saved programs (IR 28).
- [x] **Sizing**, phase 3 of [design 0036](docs/design/0036-order-layer-v2.md), on `main`: a size that changes bar by bar (`Orders(size=)`), whole shares or lots (`lot=`), and a size fixed when the order is decided (`size_at="decision"`), which live intents carry, on both engines, live and in saved programs (IR 29), bit for bit the same in each (see [Strategies](#strategies-orders-fills-and-costs)).
- [x] **Rules that know about the open trade**, phase 4 of [design 0036](docs/design/0036-order-layer-v2.md), on `main`: a `Trade` parameter gives a strategy's rules its side, entry price, bars held, profit in money and in R, best and worst price and levels, on both engines, live and in saved programs (IR 30), bit for bit the same in each (see [Strategies](#strategies-orders-fills-and-costs)).
- [x] **Adding to a trade, and selling it in pieces**, phase 5 of [design 0036](docs/design/0036-order-layer-v2.md), on `main`: up to 16 entries in one trade (`pyramiding=`), up to 3 targets that each close a part of it (`leg()`), and exits of a fraction (`part()`), on both engines, live and in saved programs (IR 31), bit for bit the same in each (see [Strategies](#strategies-orders-fills-and-costs)).

**Later**
- [ ] **Parameter sweeps'** last phase ([design 0017](docs/design/0017-parameter-sweeps.md), phase 6): shared parameter-invariant work, if a profile shows it matters.
- **Not planned: JIT compilation** with Cranelift ([#1](https://github.com/Dodaflop1/weir/issues/1), [design 0001](docs/design/0001-jit.md)): backtests are already ~1.5× pandas and live updates ~30 ns, so speed is the least-felt limitation.
- [ ] An optional standalone `.weir` syntax for non-Python deployments.

The full list, with acceptance criteria, is on the [project board](https://github.com/users/Dodaflop1/projects/1).

## License

MIT
