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
pip install yfinance pandas numpy
python fetch_data.py     # ~15 MB into ./data (git-ignored)
python strategies.py
```

Yahoo serves only recent intraday history, so a later run covers a later window and the numbers will differ slightly.

## Licence

[strategies.py](strategies.py) reimplements logic from scripts published on TradingView under the Mozilla Public License 2.0, so that file is MPL-2.0. The rest of Weir is MIT. Credit for the strategies goes to their authors, linked above.
