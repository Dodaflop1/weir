# Case study: auditing TradingView's most popular strategies

TradingView's community publishes thousands of trading strategies with backtest reports. I took the most-boosted open-source strategies of the past year, rebuilt the four that Weir can express, and re-tested them with TradingView's own order rules, realistic costs, confidence intervals and a random-entry control.

**Result: none of them shows a statistically reliable edge.** That includes UT Bot, added later.

## How the strategies were chosen

- **The pool:** all 1,000 open-source strategies in TradingView's "Most popular" feed, published between 30 Dec 2025 and 1 Dec 2026, ranked by boosts (TradingView's likes). The median strategy has 35 boosts.
- **The shortlist:** of the top 15 (1,000–4,400 boosts each), these four are rules over price and volume that a signal language can express:

| Strategy | Author | Boosts | TradingView's own report |
|---|---|---:|---|
| [ATR Trend Strategy with Moving Average](https://www.tradingview.com/script/fM3YQz8i-ATR-Trend-Strategy-with-Moving-Average-Fixed-TP-SL-version/) | lahonglam | 1,161 | BTC/USD 15m: +9.6%, 53 trades, profit factor 2.61 |
| [EWO, RSI advanced Signals: Exhaustion Filter](https://www.tradingview.com/script/B7MQqWes-EWO-RSI-advanced-Signals-Strategy-Exhaustion-Filter/) | Pridarasx | 1,965 | ASX 200 1h: +12.2%, 91 trades, PF 1.44 |
| [Momentum Sequence Strategy+](https://www.tradingview.com/script/mmrInMTp-Momentum-Sequence-Strategy-Herman/) | helmans13 | 1,255 | NQ futures 1m: +23.8%, 84 trades, PF 1.37 |
| [TASC 2026.03 One Percent A Week](https://www.tradingview.com/script/nVECqIQx-TASC-2026-03-One-Percent-A-Week/) | PineCodersTASC | 1,194 | TQQQ 15m: +13.3%, 250 trades, PF 2.85 |

- **Excluded:** the rest of the top 15 rely on pending-order logic (ICT setups), intrabar volume data or self-referencing trailing stops, none of which Weir had at the time. Weir now has recursive state (`scan`), and [ut_bot.py](ut_bot.py) ports UT Bot's trailing stop. It is now traded as a strategy, and its results are below.

## Results

Sharpe ratios are annualised from daily mark-to-market returns, with 95% confidence intervals. Each test uses the script's own cost settings and TradingView's fill rules.

| Strategy | Data | Trades | Sharpe (95% CI) | Return | Max DD | Verdict |
|---|---|---:|---|---:|---:|---|
| ATR Trend + MA | BTC/USDT 15m, 1.9 yrs | 257 | **−1.41** (−2.82 to +0.01) | −7.4% | −9.9% | Loses money; −0.85 even with zero costs |
| EWO/RSI Exhaustion | SPY 1h, 2.9 yrs | 54 | **+0.06** (−1.07 to +1.19) | −1.1% | −21.7% | Flat: 65% win rate but profit factor 0.95 |
| Momentum Sequence | NQ futures 1h, 2.4 yrs | 85 | **+0.88** (−0.37 to +2.13) | +122% | −52.1% | Mostly market exposure (see below) |
| TASC 1% a Week | TQQQ 1h, 2.9 yrs | 122 | **+0.64** (−0.49 to +1.77) | +3.6% | −3.2% | Small, and gone in the second half (+1.33 → +0.04) |
| UT Bot | BTC/USDT 15m, 1.9 yrs | 8,926 | **−1.02** (−2.43 to +0.40) | −61.8% | −71.3% | Loses with zero costs; with ATR Trend's costs the account goes to zero |

The full output is in [results.txt](results.txt), from a run on 3 December 2026.

The first run was earlier. ATR Trend's data is a fixed Binance archive, and its numbers came out identical. Yahoo's intraday history is a moving window, so by the re-run EWO, Momentum Sequence and TASC covered a later period. Their numbers moved a little, and none of the verdicts changed.

**Momentum Sequence, the only one that looks good.** It is long-only on Nasdaq futures during a rising market, so I ran a control: 300 runs with the same number of trades, the same stop distances and the same 1.5R targets, but random entry times.

To run the fixed-point Momentum port on on-grid OHLC data, call `run_momentum(df, fixed_point=True, tick=0.25)`. The broker places targets on the tick grid the way TradingView's broker does, rounding each level so it is harder to reach (a long's sell-limit target rounds up), and applies one tick of slippage per fill. The published report uses the original float strategy. The [design's TradingView check](../../docs/design/0002-fixed-point-prices.md#46-tradingview) found that rule on a real chart (it is not nearest tick, ties up). At tick 0.25 with `rr=1.5` every Momentum target is on the grid or on a half-tick tie, which both rules round up, so the port's trades are the same under either.

- Random entries have a median Sharpe of **+0.55**, about the same as simply holding Nasdaq (+0.61).
- The strategy beats 81% of the random runs (92% in the first run, on an earlier window). That is not significant at 95%, and with five strategies tested, one landing there is unremarkable.
- Its second half has a Sharpe of −0.40.
- The 52% drawdown comes from the script's default of one full NQ contract on $50,000.

## Method

- **Same order rules as TradingView.** The trading runs on Weir's built-in order layer (`@strategy`, issue #14), whose broker reproduces TradingView's broker emulator:
  - Market orders fill at the next bar's open.
  - Exit orders become active on the bar after they are placed.
  - Gaps through a stop or limit fill at the open.
  - When one bar touches both the stop and the target, price is assumed to reach the extreme nearer the open first.
  - A limit entry fills at the limit, or at the open when the bar gaps through it, from the bar after it is placed (TASC).
- **Weir computes every indicator-based signal.** Each Weir signal compiled, which shows that none of the strategies' entry logic peeks at future data. Each one's live per-tick output matched its backtest bit for bit.
- **What Weir couldn't express runs in plain Python, and is labelled as such:**

| Missing in Weir | Example | Roadmap |
|---|---|---|
| Arrays and percentiles | ATR Trend's adaptive stop and target | not yet planned |

- **Recursive state is now in Weir.** When this study was first run, EWO's oversold latch and its one-signal-per-leg rule were a Python loop, fed by four conditions packed into bit flags. They are now a single `scan` (issue #13), and the bit flags are gone. On 40 synthetic series (240,000 bars, 660 signals, the latch firing 814 buys) the Weir version makes exactly the same decisions as the old loop on every bar, so the EWO results did not depend on the change.
- **TASC's calendar is in Weir.** Its Monday entry and Friday exit are clock-based session rules (`session_open`, `session_close`, issue #3), and its orders a resting limit entry, a break-even target and a market-on-close exit. The old loop found Friday's last bar by checking whether the *next* row starts a new day, which is lookahead (Weir rejects it as W0105). On synthetic data the `@strategy` reproduces the loop's equity bit for bit; the one intended difference is an early-close Friday (the day after Thanksgiving), where the loop exited at 12:30 knowing the session ended early, and the clock-based close does not fire.
- **The trading is now in Weir too.** ATR Trend, EWO, Momentum Sequence and TASC used to run on hand-written simulators. They are now `@strategy` definitions, so their trades, not just their signals, are identical in a backtest and live. The old simulators are kept in [reference_sims.py](reference_sims.py) as test oracles. On synthetic data, the built-in layer reproduces their equity curves bit for bit, and their trades as well. Run on the same synthetic data files, the old and new versions of this script print identical reports, including the 300-run random-entry control. The 3 December 2026 re-run bore this out where the data hadn't changed: ATR Trend, on the fixed Binance archive, reproduced the first run exactly.

## UT Bot: ported and traded

UT Bot's stop is defined in terms of its own previous value (`stop = max(prev_stop, close - k*atr)` while the trend holds), which is why it was left out. [ut_bot.py](ut_bot.py) writes it fully in Weir with `scan`. Its signals match a line-by-line Python transcription of the Pine script on 200,000 bars (29,384 signals), and its live output matches its backtest bit for bit.

It now trades as a `@strategy` (section 5 of [strategies.py](strategies.py)), following the script's strategy rules: a buy goes long and a sell goes short at the next open, an opposite signal reverses, and there's no stop or target. The script sets no size and no costs, so the report uses 100% of equity per trade and runs it twice: without costs, and with the ATR Trend script's BTC costs. It also runs a 300-run random-entry control (same number of entries, same sides, same reversal rule). The strategy matches an independent simulator in [reference_sims.py](reference_sims.py), whose signal is the Pine transcription rather than the Weir port, bit for bit on equity and on every trade, on both engines. On real data it loses. With no costs it makes 8,926 trades in 1.9 years, returns −61.8% and has a Sharpe of −1.02, beating only 8% of the random-entry runs. With ATR Trend's BTC costs, the account goes to zero.

## A daily trend filter: the 00:00 label

Many published strategies add a higher-timeframe filter, such as trading a 15-minute signal only while the daily trend is up. The usual way to build one in pandas looks ahead. Section 6 of [strategies.py](strategies.py) measures by how much in three markets, with Weir's `timeframe` ([design 0018](../../docs/design/0018-timeframes.md)) as the correct version. Its output is in [results.txt](results.txt), from a run on 6 December 2026 on the data fetched that day (sections 1–5 there are from 3 December). The SPY and NQ figures move with Yahoo's window, so a later run gives somewhat different numbers.

**The filter:** long while the last completed day's close is above its 20-day SMA, entering and exiting at the next bar's open, with 100% of equity. It has three versions:

- **Correct:** `day = timeframe("1D", calendar=..., bar=...)`, then `day.last(close) > rolling_mean(day.last(close), 20)`. A day counts as closed on the bar whose end reaches the day's end, and its value is held until the next day closes.
- **One bar late:** the same, acting one bar after the day closes.
- **The naive pandas join, the bug:** `close.resample("1D").last()`, a 20-day SMA on it, reindexed onto the bars with `ffill`.

**Why the naive join looks ahead.** `resample("1D")` labels each day by its start, 00:00 UTC. Reindexed onto the bars and forward-filled, day D's close lands on the first bar of day D, so every bar of day D sees the close that day D will end with. The label says when the day starts, not when its close is known. The naive filter differs from the correct one only around the days the trend flips (10–16% of bars), but on those it acts at the start of the day, on that day's close.

| Market | Data | Calendar | A day is | It closes on |
|---|---|---|---|---|
| Crypto | BTC/USDT 15m (Binance) | `"24/7"` | 00:00 to 00:00 UTC | the 23:45 bar, so its order fills at the 00:00 open |
| Stocks | SPY 1h (Yahoo) | `"XNYS"` | 09:30 to 16:00 New York time, 13:00 on half days | the 15:30 bar, so its order fills at the next session's 09:30 open |
| Futures | NQ 1h (Yahoo) | `"CMES"` | 17:00 to 16:00 Chicago time, labelled by the day it ends | the 15:00 bar (Chicago time) |

**NQ: why Sunday evening belongs to Monday.** CME Globex trades the equity index futures from 17:00 to 16:00 Chicago time, with a one-hour break. The session that opens on Sunday at 17:00 closes on Monday at 16:00, and the exchange gives it Monday's trade date, as it does every session (Monday 17:00 to Tuesday 16:00 is Tuesday). The `"CMES"` calendar, from `exchange_calendars`, follows the exchange: Sunday evening's bars are part of Monday's daily bar, and Friday's close stays the last completed day through Sunday evening and Monday, until the bar that ends at 16:00 on Monday. A UTC day, the naive join's, cuts every session at 18:00 Chicago time (19:00 in summer). On SPY the UTC day happens to contain the whole session, so only the label is wrong there.

**The filter alone** (no costs, then the study's costs for the market: BTC as ATR Trend, SPY one cent per fill, NQ $2.50 per contract and one tick):

| Market | Version | Sharpe (95% CI) | Return | With costs | Entries | In market |
|---|---|---|---:|---|---:|---:|
| BTC, Dec 2024 – Oct 2026 | Buy and hold | −0.06 (−1.48 to +1.36) | −19.7% | | 1 | 100% |
| | **Correct** | **+0.28** (−1.14 to +1.70) | +7.8% | +0.22, +4.4% | 38 | 46% |
| | One bar late | +0.28 (−1.13 to +1.70) | +8.0% | +0.22, +4.6% | 38 | 46% |
| | **Naive join (bug)** | **+3.99** (+2.56 to +5.43) | +616.6% | +3.94, +594.4% | 38 | 46% |
| BTC, 2023 – 2025 (the design's prototype window) | Buy and hold | +1.42 (+0.29 to +2.55) | +430.5% | | 1 | 100% |
| | **Correct** | **+0.72** (−0.41 to +1.85) | +73.9% | +0.66, +64.0% | 66 | 54% |
| | One bar late | +0.73 (−0.40 to +1.87) | +76.7% | +0.68, +66.7% | 66 | 54% |
| | **Naive join (bug)** | **+4.54** (+3.39 to +5.68) | +8,362% | +4.49, +7,893% | 66 | 54% |
| SPY, Jan 2024 – Dec 2026 | Buy and hold | +0.99 (−0.14 to +2.13) | +53.4% | | 1 | 100% |
| | **Correct** | **+0.60** (−0.53 to +1.73) | +16.4% | +0.59, +16.2% | 42 | 66% |
| | One bar late | +0.68 (−0.45 to +1.81) | +19.3% | +0.67, +19.2% | 42 | 66% |
| | **Naive join (bug)** | **+2.18** (+1.04 to +3.31) | +70.1% | +2.17, +69.8% | 42 | 66% |
| NQ, Jul 2024 – Dec 2026 | Buy and hold | +0.62 (−0.63 to +1.86) | +31.2% | | 1 | 100% |
| | **Correct** | **+0.14** (−1.10 to +1.39) | +2.6% | +0.14, +2.5% | 42 | 60% |
| | One bar late | +0.11 (−1.14 to +1.36) | +1.5% | +0.11, +1.3% | 42 | 60% |
| | **Naive join (bug)** | **+4.12** (+2.86 to +5.39) | +331.8% | +4.12, +331.2% | 49 | 60% |

- **In every market the bug alone produces a significant-looking filter.** The correct filter's Sharpe is between +0.14 and +0.72, with every interval spanning zero, and in three of the four rows it trails buy-and-hold. The naive join reports between +2.18 and +4.54, with every interval above +1.
- **One bar late changes little:** within 0.08 of the correct Sharpe everywhere, sometimes above it.

**With ATR Trend and UT Bot** (BTC/USDT 15m, Dec 2024 – Oct 2026, the daily filter on long entries only, with each script's settings from sections 1 and 5, and the 300-run random-entry control):

| Strategy | Version | Sharpe (95% CI) | Return | Trades | Beats random entries |
|---|---|---|---:|---:|---:|
| ATR Trend + MA, script's costs | Correct | −1.13 (−2.54 to +0.29) | −5.1% | 201 | 11% |
| | Naive join (bug) | −0.62 (−2.03 to +0.80) | −3.1% | 214 | 24% |
| UT Bot, no costs | Correct | −0.47 (−1.88 to +0.95) | −36.9% | 4,120 | 22% |
| | Naive join (bug) | **+1.87** (+0.45 to +3.29) | +221.7% | 4,126 | **100%** |

The filter doesn't rescue either strategy: unfiltered, ATR Trend has a Sharpe of −1.41 and UT Bot −1.02. With the naive join, UT Bot turns into a strategy that beats every random-entry run, from the bias alone.

**Checks.** On the real data in each market, the filter from `timeframe` equals a pandas oracle bit for bit: days grouped as UTC days or as `exchange_calendars`' own sessions, a partial first day dropped, the SMA over the days, and each bar joined to the latest day whose end is at or before the bar's end. Its live output equals its backtest. [tests/test_timeframes_validation.py](../../tests/test_timeframes_validation.py) repeats the oracle check on synthetic data in each market, on both engines, and shows that the naive join differs and fails the prefix test (a backtest of the first *k* bars must equal the first *k* outputs of the whole). Yahoo's last SPY bar of the day, 15:30 to 16:00, is half as long as the others, and NQ's last bar on a half day runs from 11:30 to the 12:00 close. Both raise warning W0909 (a bar straddling a session's close). Each still closes its day, as it should. [filter_timing.py](filter_timing.py) reproduces the design prototype's BTC figures, which held each day's position from the open of the bar that decided it, one bar early, next to the same calculation timed as the orders fill. Its output is in [filter_timing.txt](filter_timing.txt).

## Parameter sweeps (design 0017)

Each published setting is one point, chosen by someone's search. [sweeps.py](sweeps.py) runs each strategy over a grid around it with `weir.sweep` (one backtest per setting, each row bit for bit that setting run alone) and reports [design 0017](../../docs/design/0017-parameter-sweeps.md)'s overfitting statistics. Everything else is as in the results above: the same costs, sizing and Sharpe annualisation, on the same Binance data and on Yahoo data fetched later (see **Windows** below).

**The grids, fixed in the code and committed before the first full run:**

| Strategy | Data | Grid | Settings |
|---|---|---|---:|
| UT Bot | BTC/USDT 15m | key 0.5 to 4.0 by 0.25 × ATR period 5 to 30 | 390 |
| ATR Trend + MA | BTC/USDT 15m | EMA 50 to 200 by 25 × ATR band 2.0 to 4.0 by 0.5 × ATR length 5 to 14 | 350 |
| EWO/RSI Exhaustion | SPY 1h | RSI cross levels 35/65, 40/60, 45/55 × fast/slow EWO 3/21, 5/34, 8/55 × volume factor 0.6 to 1.0 by 0.1 | 45 |
| Momentum Sequence | NQ futures 1h | sequence length 3 to 7 × reward/risk 1.0 to 3.0 by 0.5 | 25 |
| TASC 1% a Week | TQQQ 1h | limit offset, target and break-even: 0.5% to 2%, 0.5% to 2% and 0.25% to 1%, 4 steps each | 64 |

At the published settings the factories are strategies.py's own programs, text for text. Each published row equals the study's backtest on the data the sweep ran on: the same `stats()`, the same equity bit for bit, and the same trade P&L.

| | UT Bot | ATR Trend + MA | EWO/RSI | Momentum Sequence | TASC |
|---|---|---|---|---|---|
| Published setting: Sharpe (95% CI) | −1.02 (−2.43 to +0.40) | −1.41 (−2.82 to +0.01) | +0.10 (−1.03 to +1.23) | +0.80 (−0.44 to +2.05) | +0.70 (−0.43 to +1.84) |
| Its percentile among the other settings | 12% | 8% | 30% | 17% | 92% |
| Median setting's Sharpe | −0.34 | −0.88 | +0.24 | +0.98 | +0.24 |
| Settings whose interval is above zero / below zero | 0 / 28 of 390 | 3 / 28 of 350 | 0 / 0 of 45 | 1 / 0 of 25 | 0 / 0 of 64 |
| **Best setting** | key 2.75, ATR period 20 | EMA 125, band 4.0, ATR length 8 | 40/60, EWO 3/21, volume 0.8 | length 4, 1.5R | limit 1%, target 2%, break-even 0.25% |
| Best: Sharpe (95% CI, not adjusted for selection) | +1.34 (−0.08 to +2.76) | +1.80 (+0.38 to +3.22) | +0.60 (−0.53 to +1.74) | +1.38 (+0.13 to +2.62) | +0.90 (−0.23 to +2.03) |
| Trials N, effective N_eff | 390, 10.6 | 350, 14.9 | 45, 33.1 | 25, 25.0 (saturated¹) | 64, 64.0 (saturated¹) |
| **Deflated Sharpe ratio** (DSR / `dsr_eff`²) | **0.14** / 0.61 | **0.22** / 0.71 | **0.36** / 0.38 | **0.93** / 0.82 | **0.67** / 0.63 |
| **Max-statistic p-value** | **0.36** | **0.23** | **0.64** | **0.13** | **0.33** |
| PBO (16 blocks) | 0.13 | 0.04 | 0.82 | 0.91 | 0.61 |
| Walk-forward out of sample: Sharpe (95% CI), windows | +0.95 (−1.10 to +3.00), 4 | +0.46 (−1.59 to +2.50), 4 | −0.48 (−1.87 to +0.92), 8 | −0.65 (−2.29 to +0.99), 6 | +0.70 (−0.69 to +2.10), 8 |
| **Best vs best random entries³:** the sample's best on its rebuilt entries, and its percentile among 100 shifted runs' best | +1.34, **55%** | +1.41, **75%** | +0.60, **56%** | +1.38, **74%** | +0.50 (backtest +0.54), 32%⁴ |

¹ N_eff is capped at N when the null's expected maximum is at or above √V·e(N), the expected maximum of N independent trials scaled by the observed spread of the settings' Sharpe ratios. A saturated N_eff does not mean the settings are independent.

² `dsr_eff` is measured against the null's expected maximum from the multiplier draws (design 0017 §4.3). Where N_eff is saturated, it is not the DSR formula at N_eff, which is why it can be below DSR there.

³ Up to 200 sampled settings (UT Bot and ATR Trend are sampled, so their sample's best need not be the grid's best), each rerun on its own entries rebuilt from its fills. In each of 100 runs one circular shift, shared by every setting, moves all their entries by the same number of bars after the first 50, and the run keeps the best Sharpe ([design 0017 §17](../../docs/design/0017-parameter-sweeps.md#17-amendment-the-controls-random-entries-luc-79-approved)). For the first four strategies the best's rerun is its backtest exactly.

⁴ Not informative for TASC: its limit entries rest for several bars, so a rerun on entries rebuilt from the fills places different limits and is a different strategy. Every one of the 64 settings' reruns differs from its backtest, and the two Sharpe ratios correlate at only 0.14 across the grid; the table's best (+0.90) reruns at −0.10 (both checked separately, not in sweep_results.txt).

Walk-forward is anchored, with one year of first training and quarterly (90-day) tests. Each quarter it picks the setting with the best training Sharpe among those with at least 10 trades in the window, and charges the cost of switching from the old pick's holdings to the new one's (design 0017's default). The full output is in [sweep_results.txt](sweep_results.txt), from a run on 8 December 2026.

**What the numbers say:**

- **No setting of any strategy shows an edge once the search is counted.** Every best setting has a DSR below 0.95 (the highest is Momentum's 0.93), and every max-statistic p-value is above 0.05 (the lowest is Momentum's 0.13).
- **Two best settings look significant on their own and aren't.** ATR Trend's best (+1.80, interval +0.38 to +3.22) and Momentum's best (+1.38, +0.13 to +2.62) are what a search of 350 and 25 settings finds. Their DSRs are 0.22 and 0.93, and their max-statistic p-values 0.23 and 0.13.
- **Walk-forward agrees.** Choosing a setting each quarter from the past gives no interval that excludes zero. On EWO and Momentum it loses out of sample.
- **PBO ranges from 0.04 to 0.91.** On UT Bot and ATR Trend it is low: their Sharpe ratios move with one parameter (the key value and the band; the medians by parameter are in [sweep_results.txt](sweep_results.txt)), so the in-sample winner stays near the top out of sample. Design 0017 (D10) warns that PBO measures whether a selection generalises, not whether anything is significant. On Momentum (0.91) and EWO (0.82) the in-sample winner usually falls below the median out of sample.
- **The published settings are not special.** Their percentiles range from 8% (ATR Trend) to 92% (TASC). The study's verdicts on them stand.

- **The best timing is not distinguishable from the best shifted timing.** The best-vs-best control asks whether the best setting's entry times beat those of equally many, equally alike settings whose entries have been moved to random places in time. The real best beats 55% (UT Bot), 75% (ATR Trend), 56% (EWO) and 74% (Momentum) of the shifted runs' best. A strong timing edge would tend to put it near the top (95% is the usual line); with no edge it lands anywhere, at 50% on average. None is near 95%, which agrees with the DSRs and max-statistic p-values. UT Bot and EWO reverse on every signal with no stops, so they are always in the market, on BTC and SPY, whose volatility clusters. That is the one case where design 0017 measured the control to be somewhat generous to the strategy (§17.4), and both bests still sit in the middle. TASC's 32% is not informative (footnote 4).
- **The earlier control was biased against the strategies.** Phase 3's version gave each setting independent random entries, so its random maxima were over many more effective trials than the real best, and it put the real best at 0%, 15%, 1%, 50% and 3%. It was printed but not interpreted. Its replacement keeps the settings' real entry patterns and moves them all together ([design 0017 §17](../../docs/design/0017-parameter-sweeps.md#17-amendment-the-controls-random-entries-luc-79-approved)).

**Windows.** UT Bot and ATR Trend run on the fixed Binance archive, so their published rows reproduce [results.txt](results.txt) exactly: −1.02 (−2.43 to +0.40) with 8,926 trades, and −1.41 (−2.82 to +0.01) with 257 trades. Every one of their figures other than the control's is the same as in the first run of these sweeps, on 7 December. The archive's 1.9 years leave 4 quarterly walk-forward windows after the first year. The SPY, NQ and TQQQ rows use Yahoo's hourly data as fetched on 8 December 2026: SPY and TQQQ from 12 January 2024, NQ from 19 July 2024, all to 8 December 2026. That is a later window than results.txt's, so the published rows differ from it (EWO +0.10 against +0.06, Momentum +0.80 against +0.88, TASC +0.70 against +0.64). results.txt is unchanged. The window is also one day later than the 7 December run's, which moved these three strategies' figures a little (Momentum's DSR from 0.92 to 0.93, EWO's PBO from 0.75 to 0.82) and changed no conclusion. Yahoo served 2.4 to 2.9 years here, so walk-forward gets 6 (NQ) and 8 (SPY, TQQQ) quarterly windows. With so few windows, its intervals are wide. The Yahoo rows' statistics move with the window, and Momentum's (DSR 0.93, max-statistic p 0.13) is the closest to the line, so a different window could move it across.

**Limits.** Each sweep counts its own settings, not the five strategies or the other studies (design 0017 §10).

## Caveats

- **The ports are faithful readings of the published Pine source**, but they have not been verified trade by trade against TradingView. Pine can't be run outside TradingView.
- **The data differs from TradingView's:**
  - Binance instead of Bitstamp for BTC.
  - SPY instead of the ASX 200 CFD, because Yahoo reports no volume for the index and the strategy requires volume.
  - Hourly bars instead of 1-minute (NQ) and 15-minute (TQQQ), the finest data with more than two months of free history. Coarser bars change some intrabar exit ordering.
- **TradingView's reports cover different periods on different charts**, and several rest on fewer than 100 trades. A profit factor from 53 trades has a very wide error bar.
- **This tests four strategies over two to three years.** It says these specific rules show no reliable edge on this data. It doesn't say no rule-based strategy works.

## Reproduce

```bash
pip install yfinance pandas numpy exchange_calendars
python fetch_data.py     # ~20 MB into ./data (git-ignored)
python strategies.py
python sweeps.py         # the parameter sweeps, about 5 minutes on 4 cores; writes sweep_results.txt
```

Yahoo serves only recent intraday history, so a later run covers a later window and the numbers will differ slightly.

## Licence

[strategies.py](strategies.py) and [sweeps.py](sweeps.py) reimplement logic from scripts published on TradingView under the Mozilla Public License 2.0, so those files are MPL-2.0. The rest of Weir is MIT. Credit for the strategies goes to their authors, linked above.
