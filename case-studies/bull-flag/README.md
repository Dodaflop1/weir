# Case study: Ross Cameron's bull flag on small-cap gappers

Ross Cameron (Warrior Trading) teaches the bull flag as his bread-and-butter setup in the video ["the bull flag"](https://www.youtube.com/watch?v=UNoPqBWuLC0). This study builds the pattern exactly as the video defines it, in Weir, and tests it on the stocks he trades: **US small caps gapping up on heavy volume, on 1-minute and 5-minute bars from Yahoo Finance.** This is phase 1, the backtest; phase 2 runs the same strategy live in shadow mode.

**Result: the bull flag, built rule for rule from the video, is rare and doesn't show an edge.** On the stocks that pass the gapper filter, across the whole US market, there are about 3 textbook setups a day on 1-minute bars and 1 a day on 5-minute bars. Before costs both versions make a little money, but neither is distinguishable from zero or from entering at random times on the same stocks, and on both a single trade makes most of the profit. After realistic costs, the typical trade is a loss of more than 1 R.

- **Setups are rare.** 53 setups in 19 days on 1-minute bars (578 eligible stock-days), 46 in 50 days on 5-minute bars (1,320 stock-days). The 50% retrace rule and the "no false breakout" rule remove most candidate flags.
- **1-minute bars:** Sharpe +2.18 (95% CI −5.19 to +9.55), win rate 23%, average R +0.28 but median −1.00. **One trade (CCTG, +41 R) makes the whole profit;** without it the strategy loses $3,807. At 1 cent a share the average R is −0.48.
- **5-minute bars:** Sharpe +1.03 (−3.42 to +5.48), win rate 37%, average R −0.08. At 1 cent a share the Sharpe is −0.51 and the average R −0.55.
- **Random entries do about as well.** The strategy beats 71% (1-minute) and 72% (5-minute) of 300 random-entry runs on the same stock-days, well short of the 95% needed to call it timing skill. No variant reaches 95%.
- **Costs are large in R.** The flag's low is close: the median stop is 1.0% (1-minute) and 1.4% (5-minute) below the entry, so 1 cent a share each way costs about half an R per trade.
- **The 9 EMA and doji filters** remove 13-28% of the setups and change little; no variant is significant.
- **Weir can't place the video's buy-stop entry.** Entering at the next open instead costs a median 0.21 R per trade on 1-minute bars and 0.08 R on 5-minute bars, measured against the buy-stop's fill.

The sample is small: 19 and 50 trading days, because Yahoo keeps only 30 days of 1-minute and 60 days of 5-minute bars. These results can't show that the pattern loses money, only that this test finds no edge and that a few outsized winners decide the total. Phase 2 (the shadow live run) adds days.

## The pattern

The rules, from the video's transcript, and how [pattern.py](pattern.py) states each one. Every number is a named parameter.

| The video | In the code |
|---|---|
| **Pole:** green candles moving up, ideally 3 or more with rising volume; "one huge green candle" can also form it. | A run of candles that close green and above the previous close. It needs 3 candles (`POLE_MIN`), or one whose body is at least 3× (`HUGE_BODY`) the average body of the 20 candles before it. Rising volume is "ideally", so it isn't required. The pole starts at its first candle's low; its top is its highest high. |
| **Flag:** then 2 or more red candles pulling back, at most 4 pullback candles: "when you get to five, six pullback candles traders are just not interested". | The 2 to 4 candles after the pole (`FLAG_MIN`, `FLAG_MAX`), at least 2 of them red (`FLAG_MIN_RED`). After the first, none makes a high above the candle before it: that candle would be the entry. A fifth pullback candle leaves no pole right before the flag, so the setup is gone. |
| Pullback volume lighter than the pole's. | The flag's average volume per candle is below the pole's. |
| No pullback candle may make a **false breakout** above the pole's high. | No flag candle's high is above the pole's top. |
| The pullback must not retrace more than 50% of the move, "measured from where it started and the top". | The flag's lowest low is at least the pole's top − 50% × (top − start) (`RETRACE_MAX`). |
| **Ideal:** "a perfect five minute bull flag would pull back to the nine ema". | Optional variant `+9 EMA`: every flag candle closes at or above the 9-period EMA. |
| **Red flag:** a doji or shooting star at the top of the pole. | Optional variant `+no doji`: neither the pole's last candle nor the first flag candle is a doji (body ≤ 10% of its range) or a shooting star (upper wick ≥ 2× body, lower wick ≤ body). |
| **Entry:** "the first candle to make a new high" after the pullback. | The breakout candle: its high is above the previous candle's high. |
| **Stop:** the low of the pullback. **Target:** the high of the day (the video's example is about 2:1). | Stop: the flag's lowest low. Target: the high of the day before the breakout candle, pre-market included. Both are fixed at the setup. |
| "It could be on any time frame." | 1-minute and 5-minute bars. |

Every rule reads the current candle and earlier ones only, so a setup is known at the breakout candle's close. The rules compile as one Weir program; lookahead would be a compile error.

**The entry, as Weir can place it.** The video buys with a buy-stop at the previous candle's high: the order fills the moment price trades through it, inside the breakout candle. Weir's order layer has market entries and resting limit entries, but no stop entries. So here a setup seen at the breakout candle's close buys at the **next candle's open**. That is later, and usually at a higher price; the report measures the difference. A setup is skipped when the breakout candle closed at or above the target or at or below the stop, as no trader would buy there.

## The stocks

The video gives no numbers, only "the price of the stock, the relative volume, is the stock a leading gainer today, does it have news". The numbers are Ross Cameron's published criteria, each a named parameter in [study.py](study.py):

| Criterion | Value | At each bar, computed from |
|---|---|---|
| Price | $2 to $20 (`PRICE_MIN`, `PRICE_MAX`) | the bar's close |
| Gain | at least 10% (`GAIN_MIN`) | the close against the previous regular-session close |
| Relative volume | at least 5× (`RVOL_MIN`) | today's regular-session volume so far, against the average of the previous 10 sessions' volume up to the same time of day (`RVOL_DAYS`). The baseline comes from 5-minute bars: a 1-minute bar gets the baseline at the end of its 5-minute slot, a little more than at its own end, so its relative volume is never overstated |
| Float, news | left out | not available from Yahoo for past dates |

Every filter is causal: today's gain and volume are measured up to that bar, and the volume baseline comes from earlier days only. The tests check both.

- **No pre-market volume.** Yahoo reports a volume of 0 on every pre-market bar of these stocks (after-hours bars do have volume). So relative volume, and the pole's and flag's volumes, can only be measured from 09:30. **Entries are allowed from 09:30 to 15:30 New York time**, and anything open is sold at the last bar before 16:00. Pre-market bars still count for prices: the pattern can use them, and the high of the day includes them. Ross Cameron trades a lot from 07:00, so this misses his pre-market trades.
- **Float and news are left out**, so the filter passes more stocks than his scanners would.

## Data

Everything comes from Yahoo Finance without an account or key, through [fetch_data.py](fetch_data.py) (about 75 minutes, cached under the git-ignored `data/`). The run recorded here fetched on 6 December 2026.

- **Universe:** Yahoo's equity screener (`query2.finance.yahoo.com/v1/finance/screener`) for every stock on Nasdaq, NYSE or NYSE American priced $0.50-$50 today: 5,263 listings. Dropping preferred shares, units, warrants and rights leaves **4,635 common stocks**. The screener needs a "crumb", which Yahoo issues only with a cookie set by **`fc.yahoo.com`**: the one host used besides `query1`/`query2`.
- **5-minute bars**, pre- and post-market included, for all of them (4,614 returned bars): 16.2M bars from 11 September to 4 December 2026. The first 10 sessions only serve as the relative-volume baseline, so **5-minute trading runs 25 September to 4 December, 50 trading days**.
- **1-minute bars** for the last 30 days, 7 days per request, for the 997 stocks that could pass the filter on some day in that window (judged loosely from their 5-minute bars: a strict superset, see `candidate_days`). 2.9M bars. The first day is cut short by the 30-day limit and is skipped, so **1-minute trading runs 9 November to 4 December, 19 trading days**.
- **Prices are split-adjusted.** Yahoo reports 52 splits in the window (mostly reverse splits, up to 1:60), and on the ones checked the previous close and the next open line up.

| | 1-minute | 5-minute |
|---|---:|---:|
| Trading days | 19 | 50 |
| Candidate stock-days (price and gain pass on some bar) | 2,011 | 5,738 |
| **Eligible stock-days** (relative volume too) | **578** (454 stocks) | **1,320** (891 stocks) |
| Eligible stock-days per day: median, most | 31, 42 | 23, 50 |
| Bars in the backtest | 140,501 | 102,141 |

**Survivorship.** The universe is today's list, so stocks that were delisted during the window are missing. Small caps in this price range are exactly the ones that reverse-split, fail listing rules and get delisted. An estimate of how much that matters:

- 126 of the 4,614 stocks began trading during the window (their first bar comes after its first week). The number of listed US stocks is roughly steady, so about as many, ~125, were probably delisted in the same ~10 weeks: about 3% of the universe.
- Across the universe there are 0.29 eligible 5-minute stock-days per stock. If delisted stocks gapped two to three times as often as the average stock, ~35-110 eligible stock-days are missing: 3-8% of the 1,320.
- At the observed rate of 3.5 setups per 100 eligible stock-days, that is about **1 to 4 missing trades on 5-minute bars and 1 or 2 on 1-minute bars**. That is small, but so is the sample: a single trade decides the 1-minute total. Whether delisted stocks' flags would have won or lost can't be known from this data.

## Method

**One sleeve per stock-day.**

- A stock-day (one stock on one day, 04:00 to 16:00 New York time) is **eligible** if the stock filter passes on at least one bar of the entry window.
- Every eligible stock-day is one instrument of a Weir panel strategy, `@strategy(sleeves=n)`, with $10,000 per sleeve (`SLEEVE`). Each trade buys with 100% of the sleeve. A stock-day can trade several flags, one at a time.
- Each stock-day's position is closed at its last bar, with costs, by Weir's delisting close (a `_delist` flag on that bar).
- **One backtest.** The stock-days are stacked on one shared intraday clock: each keeps its own bars and wall-clock times, and the date is dropped. Sleeves never interact, so this is the same as running each day alone, and a test checks that, bit for bit. It also lets the 300-run controls finish in minutes.

Why sleeves: the setups are rare and short, and Ross Cameron trades one or a few stocks at a time. A fixed amount per stock-day measures the pattern itself, without a compounding account whose result depends on the order of trades. A shared-cash version (Weir's `@portfolio`) needs target weights, not entry/stop/target orders, so it doesn't fit this strategy.

**The account** adds each stock-day's P&L to its real date: equity = K + cumulative P&L, where K = $10,000 × the most eligible stock-days on any one day, so every eligible stock-day could have been funded. The Sharpe ratio comes from these daily returns (252 trading days a year, Lo 2002 95% interval). It doesn't depend on K; the percentage return does.

**Costs** per side:

| Label | Costs | Weir |
|---|---|---|
| none | the "as advertised" row | `Costs()` |
| 1c/share | 1 cent per share per side, roughly the spread plus commission on a liquid $2-$20 gapper | `Costs(commission_per_unit=0.01)` |
| 0.2% | 0.2% of price per side, for wider spreads and slippage in fast moves | `Costs(commission_pct=0.2)` |

**R** is a trade's net P&L over the money at risk: (entry fill − stop) × shares. A trade whose fill is already at or below its stop (the next open gapped under the flag's low) has no R; it is counted in the P&L but not in the average R.

**The random-entry control**, 300 runs per timeframe and variant, as `weir.research.random_entry_control` does:

- Each stock-day the strategy traded gets as many entries as it really had, at random bars of **the same stock-day** where the stock filter passes and a stop and target would have room (the same `eligible` rule as the real entries).
- Exits, sizing and costs are the strategy's own: the target is the high of the day so far, and the stop, where there is no flag, is the low of the last 3 candles (`CONTROL_STOP_BARS`), about a flag's length.
- The account's Sharpe and the average R of each run are compared with the strategy's.

## Results

The full output is in [results.txt](results.txt), from a run on 6 December 2026 (6 minutes, including 2,400 control backtests).

**The headline** ($10,000 per eligible stock-day, Sharpe from daily account returns with its 95% interval):

| Bars | Variant | Setups | Win rate | Avg R (median) | Sharpe, no costs (95% CI) | 1c/share | 0.2% | Beats random |
|---|---|---:|---:|---:|---|---:|---:|---:|
| 1-minute | pattern | 53 | 23% | +0.28 (−1.00) | **+2.18** (−5.19 to +9.55) | +0.86 | +1.15 | 71% |
| | +9 EMA | 45 | 20% | +0.13 (−1.00) | +2.15 (−5.22 to +9.51) | +1.10 | +1.30 | 70% |
| | +no doji | 46 | 24% | +0.79 (−1.00) | +2.59 (−4.79 to +9.97) | +1.41 | +1.70 | 70% |
| | +9 EMA +no doji | 39 | 21% | +0.68 (−1.00) | +2.46 (−4.92 to +9.84) | +1.52 | +1.73 | 76% |
| 5-minute | pattern | 46 | 37% | −0.08 (−1.00) | **+1.03** (−3.42 to +5.48) | −0.51 | −0.41 | 72% |
| | +9 EMA | 39 | 41% | +0.09 (−1.00) | +1.36 (−3.10 to +5.81) | +0.02 | +0.15 | 69% |
| | +no doji | 39 | 36% | −0.37 (−1.00) | +1.15 (−3.30 to +5.61) | −0.40 | −0.25 | 83% |
| | +9 EMA +no doji | 33 | 39% | −0.26 (−1.00) | +1.37 (−3.09 to +5.82) | +0.05 | +0.21 | 78% |

Every setup became a trade (setups never overlapped an open position). "Beats random" is the share of 300 random-entry runs whose Sharpe the strategy beats, with no costs.

**The rules one after another.** How many bars of the eligible stock-days pass each rule and all the ones before it (any flag length), and how many of those also pass the stock filter at that bar:

| Rule | 1-minute | 5-minute |
|---|---:|---:|
| A pole ends | 22,798 / 9,260 | 16,436 / 7,153 |
| The flag starts after it | 19,882 / 7,957 | 13,575 / 5,807 |
| 2+ red candles | 8,778 / 3,857 | 7,877 / 3,435 |
| No new high inside the flag | 4,552 / 1,980 | 4,059 / 1,692 |
| No false breakout above the pole | 2,973 / 1,301 | 2,494 / 975 |
| **Retrace ≤ 50%** | **425** / 176 | **349** / 152 |
| Lighter pullback volume | 286 / 157 | 232 / 135 |
| Breakout candle | 97 / 56 | 94 / 58 |
| Room for the stop and the target | 53 | 46 |

The retrace rule removes six out of seven flags that got that far: on these stocks, pullbacks are usually deep. The last rule drops setups whose breakout candle closed at or above the high of the day (the target was already reached) or under the flag's low.

**What the numbers say:**

- **No edge shows up.** Every interval includes zero, on both timeframes, in every variant. Against random entries on the same stock-days, with the same stops, targets and sizing, the strategy sits at the 69th to 83rd percentile; 95% would be needed, and with eight variants tested, more than that.
- **A few big winners decide the total.** Most trades lose 1 R (the median R is −1.00 in every row), and 12 of 53 (1-minute) and 14 of 46 (5-minute) reach the target.
  - On 1-minute bars, the best trade (CCTG on 3 December: it spiked to $14.48 at 05:03 pre-market, fell back to about $8, then ran back to the pre-market high) makes +$7,509, or 41 R. Without it the account loses $3,807 and the average R is −0.51.
  - On 5-minute bars, the best trade (JEM, +$1,661) is 78% of the total; without it the account makes $469.
- **The 1-minute chart wins less often** (23% against 37%) because its flags are tighter: a median stop 1.0% under the entry, against 1.4%. Small caps' 1-minute noise reaches a stop that close easily.
- **Costs turn both negative per trade.** 1 cent a share each way is 2 cents on a $3.93 stock (the median entry price on 1-minute bars) with a 4-cent stop: half an R. 0.2% per side is similar. In dollars the costs are about $50 a round trip on a $10,000 sleeve; the 1-minute account stays positive at 1 cent a share only because of CCTG.
- **The filters don't help.** The 9 EMA and no-doji filters each remove 7 or 8 setups, and 13 or 14 together. On 1-minute bars the no-doji filter raises the average R from +0.28 to +0.79, mostly by dropping two trades that lost 5 R and 13 R (stops a few cents wide that the price went straight through); its Sharpe moves from +2.18 to +2.59, well inside the noise.
- **The missing buy-stop costs something.** Against the video's buy-stop at the previous candle's high, the next-open fill is a median 0.21 R worse on 1-minute bars (0.18% of price) and 0.08 R on 5-minute bars. The mean is about zero, because some breakout candles fall back and the next open is cheaper: a buy-stop would have filled those failures too.

**The random-entry controls** (300 runs each, no costs):

| Bars | Variant | Random Sharpe: median (middle 90%) | Beaten | Random avg R: median (middle 90%) | Beaten |
|---|---|---|---:|---|---:|
| 1-minute | pattern | +0.01 (−8.72 to +4.09) | 71% | −0.24 (−2.45 to +1.04) | 80% |
| | +9 EMA | +0.25 (−9.93 to +4.24) | 70% | −0.26 (−1.86 to +1.44) | 70% |
| | +no doji | +0.93 (−9.24 to +4.68) | 70% | −0.22 (−2.28 to +1.34) | 90% |
| | +9 EMA +no doji | −0.24 (−9.82 to +4.43) | 76% | −0.23 (−1.52 to +1.28) | 87% |
| 5-minute | pattern | −0.11 (−4.20 to +2.79) | 72% | −0.16 (−0.85 to +0.85) | 57% |
| | +9 EMA | +0.53 (−3.45 to +2.97) | 69% | −0.05 (−0.90 to +1.27) | 58% |
| | +no doji | −0.74 (−5.41 to +1.98) | 83% | −0.28 (−0.91 to +0.70) | 41% |
| | +9 EMA +no doji | −0.32 (−5.96 to +2.54) | 78% | −0.21 (−1.01 to +1.12) | 46% |

Random entries with the strategy's exits lose a little on average (their median R is about −0.2), so the exits themselves (a tight stop and a high-of-day target) have no edge on these stocks either. The flags do somewhat better than random, but by amounts that 300 random runs produce 10-30% of the time.

## Weir checks

- **Python == Rust on the full run.** The base pattern with no costs, on both timeframes, ran on `engine="python"` and on Rust: every broker and account column of all 140,501 (1-minute) and 102,141 (5-minute) rows matched bit for bit.
- **No lookahead:** the pattern, the stock filter and the strategy compiled. A setup is known at the breakout candle's close; the tests cut the data there and find the same setup.
- **No runtime warnings** from Weir on any run.

**Gaps in Weir found by this study** (described, not fixed here: other work is changing the engines):

- **No stop entry.** The order layer has market entries and resting limit entries. A buy-stop ("buy when price trades above X") is what the video uses, and is the usual breakout entry; `Orders(entry_type=stop(price))`, mirroring `limit()`, would express it. The workaround here, the next open, costs a median 0.08-0.21 R per trade.
- **"So far today" on a stock's own session.** The study needs the high of the day, the volume so far today and the previous regular close, each reset at the New York day. `timeframe()` has `so_far`, but only on the 24/7 UTC calendar and the Python engine. Here each stock-day is a separate instrument, so `cummax` and `cumsum` reset on their own; a single stock traded across days would need a session reset (`cumsum(x, reset=session_open(...))`, or `timeframe("1D", calendar="NYSE")` in Rust).
- **NaN in logic.** Weir's documented rule is that a comparison with NaN is NaN. Two consequences caught this study out, and the tests now cover both: `a | b` is NaN when `b` is NaN even if `a` is true, so one flag length that is still warming up hid a valid setup of another length; and `x == x` is NaN rather than False for a NaN `x`, so "the first non-NaN value" written that way stays NaN. `fillna(cond, False)` and `isnan` fix them. A Kleene `|` (true if either side is true) or a compile-time note on `x == x` would prevent the first mistake for others.
- **Stops are active from the bar after the fill** (TradingView's rule). A breakout candle that reverses through the flag's low on the fill bar itself is stopped one bar later, at that bar's open. This follows the documented broker; it is mentioned because 1-minute flags are only a few candles long.

## Caveats

- **No pre-market trading.** Yahoo has no pre-market volume for these stocks, so relative volume and the volume rules can't be measured before 09:30. Ross Cameron takes many of his trades from 07:00, the most active time for gappers with news.
- **No float and no news filter.** His scanners want a low float (under about 20 million shares) and a news catalyst. Without them this filter passes more stocks, some of which move for no reason a trader would act on. A news filter may well be where the edge is, if there is one.
- **Fills at the next open with no spread** in the "none" row. The cost rows stand in for spread and slippage; a fast small cap can slip more than 0.2%.
- **Sleeves are fixed at $10,000 per stock-day, 100% per trade.** Ross Cameron sizes by risk; with stops 1% away, risk sizing would mean far larger positions, which a small cap's liquidity may not allow.
- **One study period.** 19 and 50 trading days in the autumn of 2026. Small-cap momentum comes in waves, and this sample can't say whether it was a good or bad period for it.
- **The pattern is one reading of the video.** Each rule is a named parameter, and the video leaves room: whether "where it started" is the first pole candle's low (used here) or its open, whether a doji inside the flag counts as a pullback candle (it does here, if it doesn't make a new high), and how big a "huge" candle is.

## Phase 2: the shadow live run

The same `@strategy` runs live with `live(universe=[...])`: each eligible stock-day joins the universe when its filter first passes, gets one sleeve, and leaves at 16:00. Left open for it:

- **A live feed.** Yahoo has no streaming API; polling the chart endpoint every minute gives the same 1-minute bars a few seconds late. The relative-volume baseline needs each candidate's previous 10 sessions of 5-minute bars, fetched before the open.
- **The universe during the day.** Here the stock-days are chosen after the fact from all bars of the day (only for efficiency: entries need the filter at that bar). Live, a stock enters the universe the first time the filter passes, so the scanner must run over the whole market every minute, or over a pre-market watch list.
- **The buy-stop.** Live intents can be read as a stop order at the previous candle's high, and compared with the next-open fill the backtest uses, if Weir gains a stop entry.
- **Delistings and new listings** are seen as they happen, which removes the survivorship gap.

## Reproduce

```bash
pip install numpy pandas requests
python scripts/build_engine.py      # the Rust engine (from the repository root)
cd case-studies/bull-flag
python fetch_data.py                # about 1.5 hours; data/ is git-ignored
python study.py                     # writes results.txt
```

Yahoo serves 1-minute bars for the last 30 days and 5-minute bars for about the last 60 trading days, so a later run covers later dates. The tests run on synthetic candles and need no download (`python -m pytest tests/test_bull_flag.py`). They check that:

- a valid flag is accepted on its breakout candle only, with 2, 3 or 4 pullback candles, and its stop is the flag's low
- a five-candle pullback, a retrace of more than half the pole, a false breakout above the pole, fewer than two red candles, heavy pullback volume and a new high inside the flag are each rejected; a short pole needs a huge candle
- the 9 EMA and doji filters reject what they should
- the relative-volume baseline reads earlier sessions only, and the stock filter at every bar is unchanged when the day is cut there
- an entry fills at the open after the breakout candle, and the setup is already there when the data stops at the breakout candle's close
- every position is closed at the stock-day's last bar
- the stacked panel equals each day run alone, and the Python and Rust engines agree bit for bit
- the random entries fall on eligible bars of the traded stock-days

## Credit

The pattern and the stock criteria are Ross Cameron's (Warrior Trading). This study only tests them as stated; it isn't affiliated with or endorsed by him.
