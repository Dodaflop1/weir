# Changelog

What changed in each release of Weir (`weir-signals` on PyPI and crates.io), written for people who use it. Design numbers point to the documents in [`docs/design/`](docs/design/).

## Unreleased

### New

- **Results against a benchmark** ([design 0025](docs/design/0025-benchmark-results.md)). `res.stats(benchmark=spy)` adds:
  - beta and alpha, each with a 95% interval;
  - correlation;
  - the tracking error, and the information ratio with Lo's interval;
  - up and down capture;
  - the benchmark's own Sharpe ratio, return and drawdown over the same periods.

  `rf=` sets a risk-free rate. A benchmark is a price or value series, another backtest's result, or `weir.Returns(returns)`. `res.by_year()` and `res.by_month()` give each calendar period's return, Sharpe ratio, drawdown and trades, and with `benchmark=` the benchmark's return beside it. They work on `Result`, `PanelResult` and `PortfolioResult`, and give the same numbers on both engines and in live.

  The strategy is compared at the benchmark's own prints, never with a later value. Days that only one side trades (weekends, holidays) are merged into the next common day rather than filled forward. Warnings W0940 to W0944 say when part of the strategy isn't covered, when periods were merged, when the benchmark is stamped at midnight, or when a `Returns` series has no start. Without `benchmark=`, `stats()` returns exactly what it did before.
- **Stop and stop-limit entries, expiry and cancel** ([design 0036](docs/design/0036-order-layer-v2.md), phase 1). `Orders(entry_type=stop(price))` places a buy stop for a long entry (a sell stop for a short): it fills at the open if the bar opens past the level, as a broker does, else at the level when the price reaches it. `stop_limit(stop, limit)` won't pay more than `limit`; a bar that opens past the limit turns it into a resting limit there. `Orders(expire=n)` lets a resting entry fill on the next `n` bars with prices only, and `Orders(cancel=...)` cancels it at a close. Both engines give the same results bit for bit, live included, and a strategy that uses them saves as IR 19 (every other strategy keeps its version and results). Live intents gain `"stop"` and `"stop_limit"` orders and `expires_after`. New checks: W0232 (an order option out of range) at compile time, W0955 (a stop-limit with its limit on the wrong side of its stop) at run time. [The bull flag with the video's buy-stop](case-studies/order-layer-v2/) is the validation; its run on real data is still to come.
- **Event inputs in live trading** ([design 0023](docs/design/0023-events.md) phase 2): event() inputs now run live with the same results as the backtest, including late events and restarts from a snapshot.
- **Everyday operators** ([design 0040](docs/design/0040-everyday-operators.md)):
  - `crossover(a, b)` and `crossunder(a, b)`, TradingView's rule: above now, at or below on the bar before;
  - `highest(x, n)` and `lowest(x, n)`, TradingView's names for `rolling_max` and `rolling_min`, and `bars_since_highest(x, n)` and `bars_since_lowest(x, n)`, how many bars ago the window's high or low was (0 on this bar, the most recent on a tie);
  - `valuewhen(cond, x, occurrence=0)`, the value `x` had the last time `cond` was true, or the time before;
  - `%`, `floor`, `ceil` and `round` (builtin `round(x, 2)`, `math.floor(x)`, `x.round(2)`), with Python's and pandas' rules: `-5 % 3` is 1, and halves round to even;
  - `cumprod`, to compound returns: `cumprod(1 + r)`;
  - `rolling_skew(x, n)` and `rolling_kurt(x, n)` (`x.rolling(n).skew()`, `.kurt()`), pandas' formulas, within 1e-12 of exact arithmetic (absolute below 1, relative above), even on near-flat windows and prices far from zero;
  - `either(a, b, ...)` and `both(a, b, ...)`, an "or" that is true as soon as one condition is, and an "and" that is false as soon as one is. Unlike `|` and `&`, a condition still warming up can't hide another that already holds.

  They run on both engines, in backtests and live, with the same results bit for bit. A signal that uses `%`, rounding, `cumprod`, skew, kurtosis, bars since the high or low, or `valuewhen` saves as IR 20; the other operators are built from existing ones and change nothing in a saved program.

### Changed

- **`ewm` with a positional argument is refused** ([design 0040](docs/design/0040-everyday-operators.md), D13). `x.ewm(10)` means `com=10` in pandas, but Weir read it as `span=10`, a different average. Write `ewm(span=10)` for Weir's old meaning; pandas' `com=10` is `span=21`. This changes source code only: a signal that wrote `ewm(10)` compiled before and is now refused until it names `span=`. Keyword use is unchanged, and programs already saved run as before.
- **`ewm(ignore_na=...)`** now compiles when it says what Weir computes, and is refused otherwise. `ewm(span=)` is pandas' `ignore_na=True`: a NaN bar is stepped over as if it weren't there. `ewm(halflife=, times=)` is pandas' default, `ignore_na=False`. Before, any `ignore_na=` was refused.
- **A window, span or count of 10^9 or more is refused when the signal compiles** (W0301): every count is now 1 to 999,999,999, the Rust engine's bound. Before, such a program compiled, then failed to load in Rust (and ran out of memory in Python).

## 0.7.0 (December 2026)

Everything merged since 0.6.0, up to 11 December 2026.

### New

- **Margin, liquidation and financing** ([design 0022](docs/design/0022-margin.md)). `@strategy(margin=Margin(initial, maintenance, liquidation_fee_pct))` cuts each entry to what the account's equity supports, and liquidates a position when its equity falls to the maintenance requirement. The liquidation happens at the price where the equity reaches that requirement, as soon as the bar's high or low touches it; if the bar opens beyond that price, it happens at the open (exit reason `liquidation`). Strategies can also pay borrow fees on shorts (`borrow_pct=`), earn or pay carry on cash (`cash_pct=`) and pay perpetual funding (`funding_pct=`, or a per-bar series with `Orders(funding=...)`; `weir.margin.funding_per_bar` builds one). `res.margin` and a live step's `step.margin` report capped entries, liquidations and costs. Works with sleeves. Portfolios get margin later.
- **Capacity and liquidity** ([design 0021](docs/design/0021-capacity.md)). `@strategy(capacity=Capacity(max_participation, impact=k))` caps each bar's fills at a share of its volume, cancels the unfilled rest of an entry, carries the unfilled rest of an exit to the next open, and charges square-root price impact. `res.capacity`, live `max_qty` and `step.unfilled` show what was cut.
- **Rolling order statistics, covariance and regression** ([design 0019](docs/design/0019-indicators.md)): `rolling_median`, `rolling_quantile`, `rolling_rank`, `rolling_cov`, `rolling_corr`, `rolling_regression`, `rolling_meandev` and `rolling_weighted`, over a number of bars or a time window, and their pandas spellings (`x.rolling(n).median()`, `.quantile(q)`, `.rank()`, `.cov(y)`, `.corr(y)`).
- **`weir.ta`: TradingView's indicators** ([design 0019](docs/design/0019-indicators.md)): `ta.sma`, `ema`, `rma`, `wma`, `tr`, `atr`, `stdev`, `bb`, `kc`, `rsi`, `macd`, `stoch`, `stoch_kd`, `cci`, `dmi` and `percentile_nearest_rank`, written with Weir's own operators, so they run live and on both engines. Each is checked against Pine's reference manual and, where the definitions agree, against TA-Lib; not yet against values exported from TradingView itself. Their definitions are pinned: if one is found wrong after this release, it keeps its output and warns W0920, and the corrected one gets a new `convention=` name.
- **`session_close(t, bar=, calendar=)`** closes each session at the calendar's own close: an exchange code such as `"XNYS"`, `"FX"` or a `Calendar`. On an NYSE half day it fires on that day's last bar, where `session_close(t, "16:00", ...)` doesn't fire at all (that form is unchanged). It also fires for a session you only saw part of, such as data or a live process that starts mid-session. A backtest warns W0244 when it can never fire on your rows (daily bars stamped at midnight, say), though they span a session close.
- **Event inputs, phase 1** ([design 0023](docs/design/0023-events.md)): a table of dated events, such as earnings reports or funding rates, joins your bars only from the moment each event became public. Declare it in the signal (`funding: Events(rate=Ratio, bar="1h")`) and pass the table to `backtest(bars, funding=table)`; each row needs `known_at`, the time it became public. A bar sees an event only once the bar has ended at or after `known_at` (plus an optional `delay=`), so there is no way to join on the period a report covers. A column of plain dates is refused unless you say what a date means (`dates="end", tz=...`), and times that are all at midnight warn W0918. Event values have their own clock (`lag(funding.rate, 3)` is three events ago), with `age`, `count`, `arrived`, `new_sum`, `at_open` (what was known when the bar opened, which a market-on-close exit may read) and revisions (`first`, `latest`, `period_ago`). A table of restated figures is refused unless you opt in with `restated="allow"`, which marks the results. **In this release, event inputs work in backtests only, on the Python engine** (for one instrument or many). Live use, parameter sweeps, the Rust engine and saving such a program come in a later release; until then they refuse an event program with a clear error.

### The Rust engine runs the new trading features

Margin and financing, capacity and the new rolling operators (and so `weir.ta`) run on both engines with the same results bit for bit, and `engine="auto"` picks Rust for them. Live snapshots work on both. Saved programs (`save()`'s file format, called IR, which has a version number): a signal with one of the new rolling operators saves as version 14, a strategy with `capacity=` as version 15, and one with `margin=` or financing as version 16. Rust and C programs load and run them like any other. Programs that use none of these keep their format version, text and fingerprint (the program's identity, which snapshots check).

### Changed

- **pandas is now installed with Weir.** Backtests need it, but it was not declared, so `pip install weir-signals` alone could fail at the first backtest.
- **A pandas setting Weir doesn't compute is now an error.** `x.rolling(n, min_periods=k)`, `x.ewm(span=n, adjust=True)`, `ewm(halflife=..., times=t, adjust=False)`, and `ewm(span=n, ...)` with `alpha=`, `com=`, `ignore_na=` or a `min_periods=` above 1 used to be accepted and ignored, so the result was not what the code asked for. They are now error W0301. A value that matches what Weir computes is still accepted: `min_periods=n` on an `n`-bar window, `min_periods=1` on a time window, `min_periods=0` or `1` on `ewm` (it has no warm-up), `adjust=False` with a span, `adjust=True` with a half-life. **Upgrading:** if a signal stops compiling with W0301 here, drop the setting; its output is the same as before. Note that `x.ewm(span=n).mean()` with `adjust` left out still computes pandas' `adjust=False` (the recursive form), while pandas' own default is `adjust=True`; write `adjust=False` to make that explicit.
- **Weir warns when the Rust engine can't be loaded.** It used to fall back to the much slower Python engine without a word. It now warns once, saying why, with a `weir.EngineWarning` (not a `WeirWarning`, so quieting a backtest's data warnings doesn't hide it). Set `WEIR_ENGINE=python` to use the Python engine on purpose without the warning; `engine="rust"` without the engine raises an error naming the reason.

### Fixed

- **Sizing at a price of 0 or below places no entry, on both engines.** `notional()` and `percent_of_equity()` divide by the entry price. At a price of 0, Python used to raise an error and Rust sized an infinite position (cash and equity then NaN for the rest of the run); at a negative price, a long entered short and a short long. An extremely small price that overflowed the division, and the same for a `risk()` stop distance, also gave an infinite position. Now each of these places nothing. `units()` and `contracts()` still enter at any price, so data with negative prices (spreads, oil in April 2020) keeps working with them.
- **A saved program with a huge window no longer reserves all its memory when it loads.** A count window longer than 4,096 bars (up to the format's limit of almost a billion) used to reserve the whole window at load, gigabytes for the largest, so loading could fail on a smaller machine. It now grows during the window's first `n` steps and never allocates after that. Windows of realistic size behave exactly as before.
- **A time-zone-aware timestamp column works.** A frame whose `t` column held time-zone-aware timestamps (for example `frame.reset_index(names="t")` on a UTC-indexed frame) raised `TypeError: index is not a valid DatetimeIndex`. It now reads the same as those timestamps in the index.
- **`percent_of_equity()` no longer flips a trade's side when the account is at or below zero.** It sizes from the account's cash, so after a loss larger than the account (a short with no stop, say) a long entry came out short, and a short one long. Such an entry now places nothing, on both engines. (With `margin=`, entries were already refused there.)
- The W0910 explanation (a ruined account) said Weir's brokers never liquidate; with `margin=` they do.

### Documentation

- A live panel never frees a lane: a removed instrument keeps its state and its rows in `live.log`, so memory and update time grow with every instrument the panel has ever listed. This is now documented, with how to restart a long-running panel.
- `docs/rust.md` covers the saved-program format up to version 16 (IR 16) and lists every strategy's broker outputs correctly; `weir.h` no longer says Python snapshots are still to come.

### Snapshots and saved programs

- A program that uses none of the new features and no calendar field keeps its saved-program format version, text and fingerprint: its saved files and its 0.6.0 snapshots load in 0.7.0.
- **0.6.0 snapshots of programs with calendar fields are refused.** A program that reads any calendar field (`hour`, `minute`, `weekday`, `session_open`, `session_close`, ..., in any time zone, UTC included) now carries which fields it reads, and their time zone or calendar, in its fingerprint. 0.6.0 couldn't tell such programs apart (an `hour(t)` program from a `minute(t)` one, or New York from London), so a sweep over them could report one setting's result for all of them, and a snapshot of one could load into another; that is fixed. Such programs can't be saved, but a live process restarting from a 0.6.0 snapshot of one gets `WrongProgramError`, with a message saying why. Restart it by replaying its history instead (`live.warmup(log)`).
- **`session_close(..., calendar=)` and `exchange_calendars` upgrades.** The calendar's schedule is part of such a program's identity, as it is for timeframes. So a new `exchange_calendars` release that revises a schedule (it happens: XNYS changed between 4.6 and 4.8) makes live snapshots taken before the upgrade unloadable (`WrongProgramError`). Restart those streams by replaying their history.
- The Rust engine reads the saved-program format versions 1 to 16.

### Designs approved, not built yet

**Adjusted prices** that can't leak later splits and dividends ([design 0020](docs/design/0020-adjusted-prices.md)) are designed and approved, but not in this release, and neither are the later phases of event inputs.

The owner also approved these designs for later releases; none of them is built: a benchmark report (0025), a fragility report (0026), a locked holdout and trial ledger (0027), data checks with `weir.check_data` (0028), `weir lint` for lookahead in pandas research (0029), live fill reconciliation (0031), chunked Parquet input (0032), importing Pine Script strategies (0033), a docs site with a browser playground (0035), cross-sectional research operators and a quantile-spread report (0024), paper trading and a broker connector interface (0034), order layer v2 with stop entries, trailing and breakeven stops, trade-aware rules, and scaling in and out (0036), and account rules for prop-firm evaluations (0037). Also approved: labels, purged cross-validation and training exports (0030), and futures as a chain of contracts with causal rolls (0038). Design 0001 was decided against a JIT compiler: recursive `scan`s will get native code for a short list of common bodies instead.
