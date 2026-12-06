# Case study: Ross Cameron's bull flag on small-cap gappers

Ross Cameron (Warrior Trading) teaches the bull flag as his bread-and-butter setup in the video ["the bull flag"](https://www.youtube.com/watch?v=UNoPqBWuLC0). This study builds the pattern exactly as the video defines it, in Weir, and tests it on the stocks he trades: **US small caps gapping up on heavy volume, on 1-minute and 5-minute bars from Yahoo Finance.** This is phase 1, the backtest; phase 2 runs the same strategy live in shadow mode.

**Result: the bull flag, built rule for rule from the video, is rare, and this test finds no reliable edge in it.** Across the whole US market, the stocks that pass the gapper filter show about 3 textbook setups a day on 1-minute bars and 1 a day on 5-minute bars. With the video's target, both timeframes make money before costs, but on each a single squeeze makes almost all of it, and every positive Sharpe's interval includes zero. The only intervals that exclude zero are negative: the 1-minute strategy with a regular-hours target, after costs.

- **Setups are rare.** 53 in 19 days on 1-minute bars (592 eligible stock-days), 45 in 50 days on 5-minute bars (1,246 stock-days). The 50% retrace rule removes about six in seven of the flags that reach it.
- **1-minute bars:** Sharpe +2.04 (95% CI −5.13 to +9.20; bootstrap over days −13.25 to +6.16), win rate 23%, average R +0.28, median −1.00. **One trade makes all of the profit:** CCTG on 3 December, +41 R, whose target was a pre-market high. Without it the strategy loses $3,807. Taking the high of day from regular hours only, the 1-minute strategy loses $2,214 (Sharpe −4.99) and does worse than 81% of random entries.
- **5-minute bars:** Sharpe +2.57 (−1.86 to +6.99; bootstrap −1.06 to +5.11), win rate 40%, average R +0.43, median −1.00. **One trade (SXTC on 7 October, +20 R) makes $20,043 of the $22,837.** Without it the strategy makes $2,794. With a regular-hours target: Sharpe +3.21 (−1.23 to +7.66), $7,386, of which the best trade is $4,550.
- **Against random entries** on the same stock-days, with the same exits and stops at the real trades' distances, the 5-minute strategy beats 88-96% of 300 runs, at or just past the 95% line in four of its five variants; the 1-minute strategy beats 74% (19% with the regular-hours target). Ten variants were tested, and with ten independent tests a 95th-percentile result somewhere would turn up 40% of the time with no edge at all (these are correlated, which lowers that, but not to 5%). The average R beats random only 57-63% of the time on 5-minute bars.
- **Costs are large in R.** The flag's low is close: the median stop is 4 cents (1.0%) under the entry on 1-minute bars and 8 cents (1.3%) on 5-minute bars, so 1 cent a share each way costs 0.50 R and 0.25 R per trade. The average R after 1 cent a share is −0.48 (1-minute) and −0.05 (5-minute).
- **The 9 EMA and doji filters** remove 13-29% of the setups, change little, and on 5-minute bars drop SXTC.
- **Weir can't place the video's buy-stop entry.** Entering at the next open instead costs a median 0.21 R per trade on 1-minute bars and 0.08 R on 5-minute bars, against the buy-stop's fill.

The sample is small: 19 and 50 trading days, because Yahoo keeps only 30 days of 1-minute and 60 days of 5-minute bars, and the totals depend on one or two trades. The 5-minute result is worth watching in the shadow live run (phase 2); it isn't evidence of an edge yet.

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
| **Stop:** the low of the pullback. **Target:** the high of the day (the video's example is about 2:1). | Stop: the flag's lowest low. Target: the high of the day before the breakout candle, pre-market included (variant `regular-hours target`: regular session only). Both are fixed at the setup. |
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
- **Prices are the ones that traded that day.** Yahoo adjusts intraday prices for later splits but leaves volumes as they traded. Without undoing that, a stock that traded at $0.10 and later did a 1-for-60 reverse split would show as $6 and pass the $2-$20 filter, and 1 cent a share would be charged on the wrong number of shares. So each stock-day's prices are multiplied back by its splits (`Splits`), and the 10 sessions of the volume baseline are converted to that day's shares.

## Data

Everything comes from Yahoo Finance without an account or key, through [fetch_data.py](fetch_data.py) (about 75 minutes, cached under the git-ignored `data/`). The run recorded here fetched on 6 December 2026.

- **Universe:** Yahoo's equity screener (`query2.finance.yahoo.com/v1/finance/screener`) for every stock on Nasdaq, NYSE or NYSE American priced $0.50-$50 **today**: 5,263 listings. So the universe is chosen by today's price, not only by survival: a stock that was in the range in October but trades under $0.50 or over $50 now is missing too. Dropping preferred shares, units, warrants and rights leaves **4,635 common stocks**. The screener needs a "crumb", which Yahoo issues only with a cookie set by **`fc.yahoo.com`**: the one host used besides `query1`/`query2`.
- **5-minute bars**, pre- and post-market included, for all of them (4,614 returned bars): 16.2M bars from 11 September to 4 December 2026. The first 10 sessions only serve as the relative-volume baseline, so **5-minute trading runs 25 September to 4 December, 50 trading days**.
- **1-minute bars** for the last 30 days, 7 days per request, for the 997 stocks that could pass the filter on some day in that window (judged loosely from their 5-minute bars: a strict superset, see `candidate_days`). 2.9M bars. The first day is cut short by the 30-day limit and is skipped, so **1-minute trading runs 9 November to 4 December, 19 trading days**.
- **Splits.** Yahoo reports 188 splits in 176 of these stocks over the window, mostly reverse splits (the largest 1-for-200, AXG on 29 October, printed). Its intraday prices are adjusted for them and its intraday volumes are not; the study undoes the price adjustment (see above). The evidence, printed by study.py: before each of 169 splits, (5-minute volume / daily volume) × (5-minute close / daily close) × the day's price factor has median 0.95, and lies within 0.5-2 for 99% of them. It would be 1 if intraday volumes are raw shares and the price factor (0.05 for a 1-for-20 split) if they were adjusted; the close ratio cancels Yahoo's daily bars, which are adjusted for some recent splits and not yet for others. Ten stocks split more than once in the window: GMEX, HUBC, JAGX, NCT, PARA, SOS, TRUG and VIVK twice, NIVF and WHLR three times. SOS's two 1-for-20 splits fall on consecutive days (19 and 20 November) and may be one event reported twice, but Yahoo's adjusted prices apply both (its prices before 19 November are 400 times what traded), so undoing both gives the traded prices: regular-session closes of $0.21 on both 18 and 19 November, too low for the filter either way (all printed in results.txt). That changes the 5-minute run: 20 eligible stock-days come before a split of their stock, 134 stock-days and 2 setups drop out against Yahoo's adjusted prices, and 60 stock-days and 1 setup come in. The setup that comes in is SXTC on 7 October, the 5-minute run's best trade: it traded between $1.87 and $9.59 that day (previous close $1.23), which Yahoo shows as $187-$959 after its 1-for-100 reverse split on 26 October (hand-checked from the bars). On 1-minute bars no eligible stock-day comes before a split; converting the volume baseline adds 20 stock-days and removes 6, with no change in setups.

| | 1-minute | 5-minute |
|---|---:|---:|
| Trading days | 19 | 50 |
| Candidate stock-days (price and gain pass on some bar) | 1,998 | 5,370 |
| **Eligible stock-days** (relative volume too) | **592** (459 stocks) | **1,246** (865 stocks) |
| Eligible stock-days per day: median, most | 31, 44 | 22, 45 |
| Bars in the backtest | 142,179 | 93,100 |

**Survivorship.** The universe is today's list, so stocks that were delisted during the window are missing. Small caps in this price range are exactly the ones that reverse-split, fail listing rules and get delisted. An estimate of how much that matters:

- 126 of the 4,614 stocks began trading during the window (their first bar comes after its first week). The number of listed US stocks is roughly steady, so about as many, ~125, were probably delisted in the same ~10 weeks: about 3% of the universe.
- Across the universe there are 0.27 eligible 5-minute stock-days per stock. If delisted stocks gapped two to three times as often as the average stock, ~70-100 eligible stock-days are missing: 5-8% of the 1,246.
- At the observed rate of 3.6 setups per 100 eligible stock-days, that is about **2 to 4 missing trades on 5-minute bars and 1 or 2 on 1-minute bars** (9 setups per 100 stock-days, over a quarter of the window). That is small, but so is the sample: a single trade decides each total. Whether delisted stocks' flags would have won or lost can't be known from this data.
- These are hand-worked estimates from the printed counts (126 new listings, the stock-day and setup counts), not outputs of study.py.

## Method

**One sleeve per stock-day.**

- A stock-day (one stock on one day, 04:00 to 16:00 New York time) is **eligible** if the stock filter passes on at least one bar of the entry window.
- Every eligible stock-day is one instrument of a Weir panel strategy, `@strategy(sleeves=n)`, with $10,000 per sleeve (`SLEEVE`). Each trade buys with 100% of the sleeve. A stock-day can trade several flags, one at a time.
- Each stock-day's position is closed at its last bar, with costs, by Weir's delisting close (a `_delist` flag on that bar).
- **One backtest.** The stock-days are stacked on one shared intraday clock: each keeps its own bars and wall-clock times, and the date is dropped. Sleeves never interact, so this is the same as running each day alone, and a test checks that, bit for bit. It also lets the 300-run controls finish in minutes.

Why sleeves: the setups are rare and short, and Ross Cameron trades one or a few stocks at a time. A fixed amount per stock-day measures the pattern itself, without a compounding account whose result depends on the order of trades. A shared-cash version (Weir's `@portfolio`) needs target weights, not entry/stop/target orders, so it doesn't fit this strategy.

**The account** adds each stock-day's P&L to its real date: equity = K + cumulative P&L, starting at K on the day before the first trading day, where K = $10,000 × the most eligible stock-days on any one day, so every eligible stock-day could have been funded. The Sharpe ratio comes from these daily returns (252 trading days a year), with two 95% intervals: Lo's (2002) formula, and a bootstrap that resamples the days (10,000 draws), which is wider and lopsided when one day carries the result. The Sharpe hardly depends on K; the percentage return does.

**Costs** per side:

| Label | Costs | Weir |
|---|---|---|
| none | the "as advertised" row | `Costs()` |
| 1c/share | 1 cent per share per side, roughly the spread plus commission on a liquid $2-$20 gapper | `Costs(commission_per_unit=0.01)` |
| 0.2% | 0.2% of price per side, for wider spreads and slippage in fast moves | `Costs(commission_pct=0.2)` |

**R** is a trade's net P&L over the money at risk: (entry fill − stop) × shares. A trade whose fill is already at or below its stop (the next open gapped under the flag's low) has no R; it is counted in the P&L but not in the average R.

**The random-entry control**, 300 runs per timeframe and variant, as `weir.research.random_entry_control` does:

- Each stock-day the strategy traded gets as many entries as it really had, at random bars of **the same stock-day** where the stock filter passes and the close is under the target.
- Exits, sizing and costs are the strategy's own: the target is the high of the day so far (from regular hours in that variant). Each random entry's stop is a real trade's stop distance, drawn at random from the variant's trades and set that far under the random bar's close, so the random trades risk what the flags risk.
- The account's Sharpe and the average R of each run are compared with the strategy's.

## Results

The full output is in [results.txt](results.txt), from a run on 6 December 2026 (9 minutes, including 3,000 control backtests). Every number below is printed there, except where marked.

**The headline** ($10,000 per eligible stock-day; Sharpe from daily account returns, with Lo's 95% interval and a bootstrap over days):

| Bars | Variant | Setups | Win | Avg R (median) | P&L | Sharpe, no costs (Lo; bootstrap) | 1c/share | 0.2% | Beats random |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| 1-minute | pattern | 53 | 23% | +0.28 (−1.00) | +$3,702 | **+2.04** (−5.13 to +9.20; −13.25 to +6.16) | +0.66 | +0.89 | 74% |
| | +9 EMA | 45 | 20% | +0.13 (−1.00) | +$3,131 | +1.65 (−5.51 to +8.81; −15.56 to +5.92) | +0.60 | +0.72 | 74% |
| | +no doji | 46 | 24% | +0.79 (−1.00) | +$4,374 | +2.43 (−4.75 to +9.61; −13.18 to +6.34) | +1.20 | +1.45 | 74% |
| | +9 EMA +no doji | 39 | 21% | +0.68 (−1.00) | +$3,675 | +1.95 (−5.21 to +9.12; −15.93 to +6.04) | +1.00 | +1.14 | 74% |
| | regular-hours target | 51 | 25% | −0.29 (−1.00) | −$2,214 | **−4.99** (−12.30 to +2.32; −12.76 to +1.95) | −9.67 | −9.54 | 19% |
| 5-minute | pattern | 45 | 40% | +0.43 (−1.00) | +$22,837 | **+2.57** (−1.86 to +6.99; −1.06 to +5.11) | +2.36 | +2.37 | 95% |
| | +9 EMA | 37 | 43% | +0.15 (−1.00) | +$3,225 | +2.30 (−2.12 to +6.72; −2.47 to +5.78) | +1.11 | +1.24 | 88% |
| | +no doji | 38 | 37% | −0.35 (−1.00) | +$2,312 | +2.02 (−2.39 to +6.44; −3.92 to +5.02) | +0.55 | +0.70 | 95% |
| | +9 EMA +no doji | 32 | 41% | −0.24 (−1.00) | +$2,581 | +2.21 (−2.22 to +6.63; −3.55 to +5.16) | +0.96 | +1.11 | 96% |
| | regular-hours target | 45 | 42% | +0.12 (−1.00) | +$7,386 | **+3.21** (−1.23 to +7.66; −0.96 to +5.89) | +2.38 | +2.45 | 96% |

Every setup became a trade (setups never overlapped an open position). "Beats random" is the share of 300 random-entry runs whose Sharpe the strategy beats, with no costs.

**The rules one after another.** How many bars of the eligible stock-days pass each rule and all the ones before it (any flag length), and how many of those also pass the stock filter at that bar:

| Rule | 1-minute | 5-minute |
|---|---:|---:|
| A pole ends | 23,096 / 9,501 | 14,855 / 6,591 |
| The flag starts after it | 20,130 / 8,167 | 12,211 / 5,334 |
| 2+ red candles | 8,891 / 3,937 | 6,976 / 3,127 |
| No new high inside the flag | 4,599 / 2,023 | 3,531 / 1,512 |
| No false breakout above the pole | 2,992 / 1,327 | 2,163 / 868 |
| **Retrace ≤ 50%** | **425** / 180 | **336** / 149 |
| Lighter pullback volume | 287 / 161 | 225 / 133 |
| Breakout candle | 98 / 57 | 92 / 56 |
| Room for the stop and the target | 53 | 45 |

The retrace rule removes about six in seven of the flags that get that far (84-86%): on these stocks, pullbacks are usually deep. The last rule drops setups whose breakout candle closed at or above the high of the day (the target was already reached) or under the flag's low.

**What the numbers say:**

- **One squeeze per timeframe makes the profit.** Most trades lose 1 R (the median R is −1.00 in every row); 12 of 53 (1-minute) and 15 of 45 (5-minute) reach the target.
  - **1-minute: CCTG on 3 December**, entry $8.27, stop $8.12, exit at the $14.48 target: +$7,509, +41.4 R. The target was the day's pre-market high, set at 05:03. Yahoo reports volume 0 on every pre-market bar of these stocks (all 288 of CCTG's that day), so zero volume doesn't mark a bad print; CCTG's pre-market bars around then trade between $12 and $14 for several minutes (checked by hand), so the high looks real. Still, without that trade the 1-minute account loses $3,807 (average R −0.51, win rate 21%), and with the high of day taken from regular hours only it loses $2,214. **The 1-minute profit depends on that one pre-market high.**
  - **5-minute: SXTC on 7 October**, entry $2.33, stop $2.10, exit at the $7.00 target (also a pre-market high, at 08:15): +$20,043, +20.3 R, on a stock that ran from a $1.23 previous close to $9.59 that day (hand-checked from the bars). Without it the account makes $2,794 (average R −0.03). With the regular-hours target the account makes $7,386, and $2,836 without its best trade.
- **The 5-minute result is the only one near significance, and it isn't robust.** Its Sharpe beats 95-96% of random runs in four of five variants, but both its intervals include zero in every variant, ten variants were tested (40% chance of one such result among ten independent tests), and the random runs' average R is beaten only 57-63% of the time: the Sharpe's edge comes from where SXTC's flag sat on its day, not from the typical trade.
- **The 1-minute chart wins less often** (23% against 40%) because its flags are tighter: a median stop 4 cents (1.0%) under the entry, against 8 cents (1.3%). Small caps' 1-minute noise reaches a stop that close easily. Two trades lost 5 R and 13 R (INHD and ALTG) when the price went straight through their stops.
- **Costs turn the typical trade into a loss.** On the median 1-minute trade (a $3.93 stock with a 4-cent stop), 1 cent a share each way is 0.50 R; on the median 5-minute trade, 0.25 R. 0.2% per side costs about the same. The account Sharpes fall less, because in dollars the costs are about $50 a round trip on a $10,000 sleeve (about 2,500 shares × 2 cents) and the big winners pay for them.
- **The filters don't help.** The 9 EMA and no-doji filters each remove 7 or 8 setups, and 13 or 14 together. On 1-minute bars the no-doji filter drops the two −5 R and −13 R trades, so its average R rises to +0.79, but its Sharpe moves only from +2.04 to +2.43. On 5-minute bars both filters drop SXTC.
- **The missing buy-stop costs something.** Against the video's buy-stop at the previous candle's high, the next-open fill is a median 0.21 R worse on 1-minute bars (0.18% of price) and 0.08 R on 5-minute bars. The mean is about zero, because some breakout candles fall back and the next open is cheaper: a buy-stop would have filled those failures too.

**The random-entry controls** (300 runs each, no costs):

| Bars | Variant | Random Sharpe: median (middle 90%) | Beaten | Random avg R: median (middle 90%) | Beaten |
|---|---|---|---:|---|---:|
| 1-minute | pattern | −0.25 (−10.07 to +4.07) | 74% | −0.25 (−1.83 to +2.52) | 70% |
| | +9 EMA | −1.27 (−9.51 to +3.82) | 74% | −0.38 (−1.82 to +2.95) | 68% |
| | +no doji | −0.34 (−10.26 to +4.54) | 74% | −0.36 (−1.63 to +3.14) | 80% |
| | +9 EMA +no doji | −0.54 (−10.44 to +3.68) | 74% | −0.37 (−1.80 to +2.76) | 78% |
| | regular-hours target | −0.18 (−9.80 to +4.80) | 19% | −0.29 (−3.10 to +2.25) | 50% |
| 5-minute | pattern | +0.40 (−5.44 to +2.58) | 95% | −0.01 (−2.16 to +4.40) | 63% |
| | +9 EMA | +0.14 (−5.22 to +2.68) | 88% | −0.12 (−1.44 to +1.93) | 63% |
| | +no doji | −1.49 (−7.52 to +2.00) | 95% | −0.46 (−1.52 to +1.29) | 59% |
| | +9 EMA +no doji | −1.03 (−6.76 to +1.98) | 96% | −0.32 (−1.42 to +1.42) | 57% |
| | regular-hours target | +0.14 (−4.90 to +3.05) | 96% | −0.05 (−1.51 to +4.16) | 59% |

Random entries with the strategy's exits lose a little on average (their median R is −0.01 to −0.46), so the exits themselves (a tight stop and a high-of-day target) have no edge on these stocks either.

## Weir checks

- **Python == Rust on the full run.** The base pattern with no costs, on both timeframes, ran on `engine="python"` and on Rust: every broker and account column of all 142,179 (1-minute) and 93,100 (5-minute) rows matched bit for bit.
- **No lookahead:** the pattern, the stock filter and the strategy compiled. A setup is known at the breakout candle's close; the tests cut the data there and find the same setup.
- **No runtime warnings** from Weir on any run.

**Gaps in Weir found by this study** (described, not fixed here: other work is changing the engines):

- **No stop entry.** The order layer has market entries and resting limit entries. A buy-stop ("buy when price trades above X") is what the video uses, and is the usual breakout entry; `Orders(entry_type=stop(price))`, mirroring `limit()`, would express it. The workaround here, the next open, costs a median 0.08-0.21 R per trade.
- **"So far today" on a stock's own session, in Rust.** The study needs the high of the day, the volume so far today and the previous regular close, each reset at the New York day. Since #89, `timeframe("1D", calendar="XNYS")` (with `hours="extended"` for the pre-market) gives `day.so_far.max(high)` and the like, but on the Python engine only. This study runs on Rust and sidesteps it: each stock-day is a separate instrument, so `cummax` and `cumsum` reset on their own. A single stock traded across days on Rust needs the calendar phase of design 0018 in the Rust engine.
- **NaN in logic.** Weir's documented rule is that a comparison with NaN is NaN. Two consequences caught this study out, and the tests now cover both: `a | b` is NaN when `b` is NaN even if `a` is true, so one flag length that is still warming up hid a valid setup of another length; and `x == x` is NaN rather than False for a NaN `x`, so "the first non-NaN value" written that way stays NaN. `fillna(cond, False)` and `isnan` fix them. A Kleene `|` (true if either side is true) or a compile-time note on `x == x` would prevent the first mistake for others.
- **Stops are active from the bar after the fill** (TradingView's rule). A breakout candle that reverses through the flag's low on the fill bar itself is stopped one bar later, at that bar's open. This follows the documented broker; it is mentioned because 1-minute flags are only a few candles long.

## Caveats

- **No pre-market trading.** Yahoo has no pre-market volume for these stocks, so relative volume and the volume rules can't be measured before 09:30. Ross Cameron takes many of his trades from 07:00, the most active time for gappers with news.
- **No float and no news filter.** His scanners want a low float (under about 20 million shares) and a news catalyst. Without them this filter passes more stocks, some of which move for no reason a trader would act on. A news filter may well be where the edge is, if there is one.
- **Fills at the next open with no spread** in the "none" row. The cost rows stand in for spread and slippage; a fast small cap can slip more than 0.2%.
- **Sleeves are fixed at $10,000 per stock-day, 100% per trade.** Ross Cameron sizes by risk; with stops 1% away, risk sizing would mean far larger positions, which a small cap's liquidity may not allow.
- **The universe is today's list, chosen by today's price** ($0.50-$50 on 6 December): stocks delisted since, and stocks now outside that band, are missing (see Survivorship).
- **One study period.** 19 and 50 trading days in the autumn of 2026. Small-cap momentum comes in waves, and this sample can't say whether it was a good or bad period for it.
- **The pattern is one reading of the video.** Each rule is a named parameter, and the video leaves room: whether "where it started" is the first pole candle's low (used here) or its open, whether a doji inside the flag counts as a pullback candle (it does here, if it doesn't make a new high), and how big a "huge" candle is.

## Phase 2: the shadow run

[shadow.py](shadow.py) runs the frozen strategy forward, one session at a time, on days the backtest never saw. There is no broker and no key: after the close it downloads the day's bars from Yahoo and sends them through Weir's **live** API one bar at a time, in the order they happened, and writes every trade to a ledger. Every rule, filter and number comes from study.py and pattern.py, imported, not copied.

```bash
python shadow.py                     # today's session, run after the close
python shadow.py --day 2026-12-04    # one session, within Yahoo's 30 days of 1-minute bars
python shadow.py --report            # the ledger so far, against the pre-registered judgement
```

Without `--day`, a run on a weekend or a holiday prints "not a session" and exits 0, and a run on a session day takes the latest session that has closed (today's, after 16:00 New York; the day before, earlier). The calendar is Weir's `Calendar.exchange("XNYS")`, which needs `exchange_calendars`. Each day:

1. **The universe: a superset, with a 5% margin, of the stocks the filter could pass that day.** One pass of Yahoo's screener over every listing on Nasdaq, NYSE and NYSE American (about 30 requests, no price band), with fetch_data.py's symbol filter, keeps the stocks whose regular-session high reached 5% over Yahoo's previous close, with a range touching $1-$25 (`QUICK_GAIN`, `QUICK_PRICE`). The filter needs a close in the entry window 10% over the previous close at $2-$20, and a close is never above the day's high; the 5% margin is for the gap between Yahoo's official previous close and the study's (the last regular 5-minute bar's close), which is not bounded, so this is a superset in practice, not by proof. Checked on 4 December 2026 against the full scan of the study's download (5-minute bars of all 4,617 stocks): its 96 candidate stocks, and every eligible stock-day on both timeframes, are among the screener's 511. A screener answer with fewer listings than it reports fails the run. The screener only knows the latest session: when any of its quotes is from a later session than the day (a run after the next open), or most are from an earlier one, the run falls back to the full scan and says why in `days.csv`'s `scan` column (`--full-scan` forces it). The full scan reads every stock's 5-minute bars, about 40 minutes (the study's download took 38 for them), and starts from today's listing at $0.50-$50, as the study does, so a stock delisted or now outside that band since the day is missing from it (the screener path has no such gap).
2. **Bars and splits as in the study.** For each candidate: the day's 1-minute bars and 5-minute bars from 59 days before the day (as in the study; never before Yahoo's limit of 60 days back: a thinly traded stock needs that long for 10 sessions with bars), pre-market included. The 5-minute bars give the previous close and the 10-session relative-volume baseline (`Sessions`), and the splits Yahoo reports through today turn its adjusted prices back into the ones that traded, with volumes left raw (`Splits`, the ex-date rule). Then `stock_days` and the stock filter, unchanged.
3. **Live.** Each headline variant runs through `strategy.live(universe=[...])`, one `update` per bar timestamp with the stock-days that have a bar there, and `_delist` on each stock-day's last bar (the position closes at its close). The trades are assembled from the fills live reports.
4. **Equality check.** The same bars through Weir's backtest must give the same result **bit for bit**, twice: a backtest of the live log (every broker column on every bar, the account and the trades), and study.py's own pipeline (`eligible_panel`, `backtest` on the stacked clock, `trade_table`). A difference is a Weir bug: the run prints it loudly, exits 2 and writes nothing.
5. **The random-entry control** of the study, on the same day: 300 runs of random entries on the day's traded stock-days, with stops at the day's real trades' distances. Each run's P&L and R are kept, so the report can compare the whole shadow period with 300 random periods. A random run whose Sharpe or average R is undefined (NaN: no spread, or no trades) counts as not beaten.
6. **The ledger** in [shadow/](shadow/), append-only: `ledger.csv` (one row per trade: date, variant, symbol, entry and exit times and prices, shares, stop, target, exit reason, R and P&L net of costs, and both before costs), `days.csv` (one row per session: the run's id, the scan and why, stocks scanned, the day's screener quotes without a high, low or previous close (more than 25 send the run to the full scan), candidates, candidates that came back without bars, stock-days and eligible stock-days per timeframe, setups, trades and P&L per variant, the equality check, the rules fingerprint, the run's time and whether it ran late, after the next session's close, and what the fingerprint leaves out: Weir's version, a hash of the Rust engine library, a hash of weir/research.py and Python's version) and `control.csv`.
   - **One commit per day.** Every row a run writes carries its run id. The three files are written to temporary files first (mode 0644) and then replaced, `days.csv` last: it is the commit record, and a ledger or control row counts only when `days.csv` records its run for that date. So a run killed half-way, a new day or a re-run, leaves the ledger as it was; the next run drops the stray rows and any temporary files.
   - **One run at a time.** An OS lock on `shadow/.lock` (`flock`; `msvcrt.locking` on Windows) is held for the whole run: a second run stops at once (exit 6), and the lock goes with the process however it dies, so it never goes stale. The file is never committed.
   - **Re-runs.** Running a day again replaces its rows and says so; the replaced ledger, days and control rows are kept in `revisions.csv` (append-only) with the reason (`--reason`), and `--report` lists the revisions of counted days.

**The daily schedule** runs `bash case-studies/bull-flag/shadow_daily.sh` from the repository root of a fresh checkout of main, after the close (weekdays, 17:17 New York). The script:

1. Installs `numpy pandas requests exchange_calendars` and builds the Rust engine; if the build fails, the Python engine runs, and the summary names the engine.
2. Restores the ledger from the data branch `bull-flag-shadow-ledger` into a separate git worktree. The first run starts empty, and the ledger never goes to main.
3. Runs `shadow.py --daily`: the latest completed session, then every session from `COUNT_FROM` without a ledger row that Yahoo still serves, oldest first. Older ones stay lost. A session already in the ledger isn't run again, so a second run is a no-op; `--day D --reason ...` re-runs one as a recorded revision. A network or data failure (exit 3) is usually transient, so the script tries again after 2 and then 5 minutes; a retry only redoes what failed, and the summary lists the attempts.
4. Commits the ledger's CSVs and the day's markdown summary (`shadow/summaries/YYYY-MM-DD.md`) to the data branch in one plain commit and pushes, retrying network errors.
5. Prints the summary, ending with the commit sha. The same text is in `$SHADOW_SUMMARY` (default `/tmp/bull-flag-shadow-summary.md`).

Exit codes are 0 (ok, or not a session), 2 (a Weir bug), 3 (network or data) and anything else for an unexpected error. On a failure the summary still says what failed. `--dry-run` uses the scratch branch `bull-flag-shadow-ledger-dryrun` instead (or `--branch NAME`).

It runs unattended: no prompts, and a failure is a non-zero exit with one clear line: 2 live != backtest (a Weir bug), 3 a network or data failure (Yahoo unreachable, a screener answer cut short, more than 1% of the candidates without bars, the session not closed yet, a day past Yahoo's 30 days), 4 a missing package, 5 refused (the rules differ from the pre-registered fingerprint, or from the ledger's), 6 the ledger is locked. Exit code 1 is left to Python (an unexpected error). The daily schedule is set up separately.

What the shadow run is not: it replays each day after the close, with the bars Yahoo serves then, rather than polling during the day (Yahoo has no streaming API; a process polling every minute would get the same bars a few seconds late, unless Yahoo revises them). Its universe is chosen from the day's own high, which only a replay can know; this doesn't change any trade, because sleeves never interact and a stock that can't pass the filter never trades. Unlike the backtest, the screener path's universe is the day's real listing, so it has no survivorship gap (the full-scan fallback has the study's: it starts from today's listing). The buy-stop is still missing (see Gaps in Weir).

**The first run, Friday 4 December 2026** (before `COUNT_FROM`, so it doesn't count). Runs of the same day earlier on 6 December found 35 and 36 eligible 1-minute stock-days with the same trades: Yahoo's bars for a few thin stocks differ slightly from one request to the next.

```
BULL FLAG SHADOW RUN, 2026-12-04 (rules fingerprint 8ba095ba62282b60)
screener: 7283 listings (7283 reported)
   universe: 6,213 common stocks listed; 510 with a high 5% over the previous close and a range touching $1-$25
   data: screener, 6,213 stocks scanned, 510 candidates fetched [286 s]
   1m pattern: 101 candidate stock-days, 34 eligible, 3 setups, 3 trades, P&L $-481.80 (1c/share)
      CHPT   09:36 $12.09 (stop $11.57, target $12.59) -> 09:38 $12.59 target +0.93 R $+401.08
      EHGO   11:35 $3.32 (stop $3.23, target $5.29) -> 11:36 $3.23 stop   -1.22 R $-329.82
      SXTC   12:57 $4.9 (stop $4.649, target $6.44) -> 13:09 $4.649 stop   -1.08 R $-553.06
   5m pattern: 93 candidate stock-days, 30 eligible, 1 setups, 1 trades, P&L $-324.67 (1c/share)
      OFAL   13:00 $2.31 (stop $2.3, target $3.89) -> 13:05 $2.255 stop   -7.50 R $-324.67
   live == backtest, bit for bit: every broker column on every bar, the account and the trades (Weir's backtest of the live log, and study.py's pipeline)
   written to a scratch ledger, not shadow/ [308 s]
```

### Pre-registration

**Status: approved by the owner on 6 December 2026; sessions count from Monday 7 December 2026 (`COUNT_FROM`).** Sessions before that, like the first run above, are shown by `--report` and never counted. Every number below is in the fingerprint, so none of them can change once results exist without the run refusing to go on.

- **Variants:** the base pattern (no 9 EMA or doji filter, the target the high of the day before the breakout candle, pre-market included) on **1-minute** and on **5-minute** bars, exactly as in the backtest's headline rows: the $2-$20, 10% gain and 5× relative volume filter, entries from 09:30 to 15:30 at the next candle's open, the stop at the flag's low, $10,000 per stock-day and 100% of it per trade, flat at the stock-day's last bar before 16:00.
- **Costs:** 1 cent a share per side (`Costs(commission_per_unit=0.01)`). R and P&L are judged after costs; the ledger keeps them before costs too.
- **Pre-registered fingerprint: `8ba095ba62282b60`** (`python shadow.py --fingerprint`; `PINNED_FINGERPRINT` in shadow.py). It is a sha256 over:
  - the whole of pattern.py, study.py, fetch_data.py and shadow.py (all but the line that pins it), and the source of `weir.research.stats` (the Sharpe and Lo's interval). Comments, trailing spaces and blank lines are dropped, using the positions of tokenize's comment tokens, which no Python version reads differently: it is the same on Python 3.11, 3.12 and 3.13 (checked);
  - every number as the running process holds it: pattern.py's, the filter's, the sleeve, the variants, the cost's numbers (not only its label), the seed, `COUNT_FROM`, `STOP_SESSIONS`, `STOP_SETUPS`, `CONTROL_PCT`, `CONTROL_RUNS`, `HISTORY_DAYS`, `QUICK_GAIN`, `QUICK_PRICE`, `QUICK_MISSING_MAX`, `EMPTY_MAX` and the bootstrap's draws.
  
  It is stored on every ledger day. A run under any other fingerprint refuses to append, and the report refuses a verdict when the current rules or any counted ledger day differ from it. Weir's engine is left out, so a fix to it doesn't stop the run; but live and backtest share it, so the parity check can't guard it. So every `days.csv` row records Weir's version, a hash of the engine library and of weir/research.py, and Python's version, and `--report` lists any change across counted sessions.
- **Stopping rule: each variant stops at 60 sessions or 100 setups, whichever comes first**, counted from `COUNT_FROM`. At the backtest's rates (2.8 setups a session on 1-minute bars, 0.9 on 5-minute bars), the 1-minute variant reaches 100 setups after about 35 sessions and the 5-minute one stops at 60 sessions with about 55. There is no early stop and no verdict before a variant stops; `--report` shows interim numbers labelled as such. **A variant is judged on its sessions up to and including the one where its rule is met**; sessions after that are in the ledger (the other variant may still be running) but never in its numbers, its control or its verdict.
- **Lost sessions.** The report checks every NYSE session from `COUNT_FROM` to the latest one that has closed. A session with no ledger row is listed as lost and counts toward the 60 as a session with no setups and no trades, so a failure can't push the stop back. A lost session may be re-run while Yahoo still serves its 1-minute bars (30 days); it is then marked as run late.
- **The judgement, per variant, once it stops:** **edge** only if all three hold, otherwise **no edge**:
  1. the average R after costs is above 0;
  2. the lower end of Lo's 95% interval for the Sharpe (daily account returns, K = $10,000 × the most eligible stock-days on any one session, as in the backtest) is above 0;
  3. the Sharpe beats at least 97.5% of the 300 random-entry runs on the same days (5% split between the two variants); a random run with an undefined (NaN) Sharpe counts as not beaten.
- **Against the backtest** (described, not part of the verdict): the shadow's average R is placed among the averages of as many trades drawn at random from the backtest's trades at the same costs ([shadow/backtest_R.csv](shadow/backtest_R.csv): every trade of the backtest's two headline rows at 1 cent a share, from a fresh download on 6 December 2026. On 5-minute bars, 45 trades on 50 sessions, average R −0.05, the study's numbers. On 1-minute bars, 34 trades on 15 sessions, average R −0.13: Yahoo served only about half the bars of 9-12 November this time (the first request of its 30-day window came back short), so those four days are left out, and the reference has fewer trades than the study's 53). Below that range's 2.5% means the backtest overstated the pattern; inside it, the shadow run agrees with it.

At 1 cent a share the backtest's average R is already negative on both timeframes, so the expected verdict, if nothing has changed, is "no edge"; the shadow run tests that on days chosen by the calendar, not by the study.

## Reproduce

```bash
pip install numpy pandas requests exchange_calendars
python scripts/build_engine.py      # the Rust engine (from the repository root)
cd case-studies/bull-flag
python fetch_data.py                # about 75 minutes; data/ is git-ignored
python study.py                     # writes results.txt
python shadow.py --backtest-reference   # shadow/backtest_R.csv, from data/
python shadow.py                    # the shadow run's latest session (about 2 minutes)
```

Yahoo serves 1-minute bars for the last 30 days and 5-minute bars for about the last 60 trading days, so a later run covers later dates. The tests run on synthetic candles and need no download (`python -m pytest tests/test_bull_flag.py`). They check that:

- a valid flag is accepted on its breakout candle only, with 2, 3 or 4 pullback candles, and its stop is the flag's low
- a five-candle pullback, a retrace of more than half the pole, a false breakout above the pole, fewer than two red candles, heavy pullback volume and a new high inside the flag are each rejected; a short pole needs a huge candle
- the 9 EMA and doji filters reject what they should
- the relative-volume baseline reads earlier sessions only, and the stock filter at every bar is unchanged when the day is cut there
- split-adjusted prices are turned back into the prices that traded, the volume baseline into that day's shares, and a stock that traded under $2 before a reverse split is left out; a split stamped at midnight UTC or after the close takes effect the next day
- an entry fills at the open after the breakout candle, and the setup is already there when the data stops at the breakout candle's close
- the target is the high of the day before the breakout candle, even when the breakout candle makes a new high of day, and the regular-hours variant ignores pre-market highs
- the account starts at K the day before the first trading day, so a single winning day gives a positive return and Sharpe
- every position is closed at the stock-day's last bar
- the stacked panel equals each day run alone, and the Python and Rust engines agree bit for bit
- the random entries fall on eligible bars of the traded stock-days, and their stops are at real trades' distances

The shadow run's tests (`python -m pytest tests/test_bull_flag_shadow.py`) use injected fetchers, no network. They check that:

- the live API, bar by bar, equals Weir's backtest of the live log and study.py's pipeline, bit for bit, for every variant and cost on both timeframes, and that a one-bit difference is caught (exit 1, nothing written)
- a past day replayed through shadow.py gives study.py's trades for that day, to the last digit in the CSV
- weekends and NYSE holidays (Thanksgiving, Christmas, New Year's Day, 3 July 2026) are skipped without a download; the default day is the latest session that has closed, early closes included
- re-running a day leaves the ledger byte for byte the same, and says so; the replaced rows, control included, go to revisions.csv
- a change to a rule's parameter or the costs changes the fingerprint and is refused before any download; comments don't change it
- a network failure exits 3; a missing package exits 4; a held lock exits 6 without a download, and a lock held by a process killed with SIGKILL doesn't block the next run; files are 0644 and no temporary file is left
- a run killed before days.csv (a new day, or a re-run) leaves rows the report ignores, because their run id doesn't match, and the next run drops them
- days.csv records setups, not trades
- the fingerprint is the pinned one; it covers every line of code in the four files and research.stats, but not comments; the stripped sources are the same on every Python found (3.11 to 3.13); it changes with any change to every pre-registered number; and a run under unpinned rules is refused
- the universe, with a fake screener and fetcher: the screener keeps highs 5% up inside $1-$25 (by the high, not the low), quotes from a later session send it to the full scan, quotes without a high, low or previous close are counted and more than 25 send it to the full scan, a screener answer cut short fails, the 5-minute history counts back from the day, the full scan finds the gappers from their 5-minute bars, and more than 1% of candidates without bars fails the run
- a one-bit difference in any broker column, the account, or against study.py's trades exits 2
- the report's numbers (trades, win rate, R, P&L, K, the Sharpe and Lo's interval recomputed by hand, the control with NaN runs not beaten), no verdict from sessions after the stopping point, the setups limit, lost sessions listed and counted (also the ones after the last run), engine changes and revisions of counted days listed, a verdict refused under other rules, and "edge" only with all three conditions; sessions before `COUNT_FROM` don't count
- with the study's download in data/, every day of both timeframes runs through the live API with the equality check, and the ledger holds exactly the study's trades at 1 cent a share (skipped without data/)

## Credit

The pattern and the stock criteria are Ross Cameron's (Warrior Trading). This study only tests them as stated; it isn't affiliated with or endorsed by him.
