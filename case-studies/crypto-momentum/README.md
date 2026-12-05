# Case study: does cross-sectional momentum work in crypto?

"Buy the coins that went up most last week, avoid (or short) the ones that went down most" is one of the most repeated ideas in crypto trading, and several published studies report it works. Most of those tests use today's coin list, so the coins that collapsed and were delisted are missing. I tested the idea on every Binance USDT spot pair since 2020, **the 203 delisted ones included**, with costs, confidence intervals and a random control.

**Result: no.** Weekly momentum doesn't beat random coin picks or a plain equal-weight basket, and buy-and-hold BTC beat all of it.

- **The tradable long-only version loses money over the period:** −16% to −24% a year, depending on the lookback. Its picks did worse than 94–100% of random picks from the same liquid coins.
- **The long/short factor loses money after costs** (Sharpe −0.52 to −0.09). Before costs it is roughly zero (−0.16 to +0.10).
- **Buy-and-hold BTC** had a Sharpe of +0.85 and returned 38% a year over the same period.

## The question

At the close of each Monday, rank the liquid coins by their past return, buy the top fifth, and (in the theoretical version) short the bottom fifth. Hold for a week and repeat. Does that earn more than random picks, after costs, on a universe that includes the coins that later died?

## Data

[fetch_data.py](fetch_data.py) downloads Binance's public archive ([data.binance.vision](https://data.binance.vision)), which keeps the files of pairs that have since been delisted. LUNAUSDT is there up to its collapse.

- **Universe:** every `*USDT` spot pair, January 2020 to October 2026. October 2026 is the archive's last published month; November 2026 wasn't up yet when the data was downloaded on 5 December 2026.
  - That gives 697 symbols, 26,148 monthly files and 784,024 coin-days.
  - Symbols are listed with the archive's S3 API, following its pagination.
- **Excluded pairs.** The full list is in `fetch_data.py`.
  - Stablecoin and fiat bases, whose "returns" are peg noise or FX: USDC, BUSD, TUSD, FDUSD, DAI, USDP, PAX, USDS, UST/USTC, USDD, PYUSD, USD1, USDE, EUR, GBP, AUD, TRY, BRL, RUB, UAH, NGN, ZAR, BIDR, IDRT, JPY, ARS, PLN, RON and similar.
  - Gold tokens (PAXG, XAUT).
  - Binance's leveraged tokens (`*UP`, `*DOWN`, `*BULL`, `*BEAR`). Real coins that happen to end that way, such as JUP, are kept.
- **Delisting:** a pair is delisted if its data ends before the archive's last month. 203 of 709 instruments delisted. `data/universe.csv` records each one's first and last date.
- **One symbol, two coins.** A symbol is split into separate instruments in two cases. 12 instruments start this way; each is named with a `#2` suffix, and the earlier one "delists" at its last close.
  - **Reuse:** the data stops for more than 7 days and then resumes. LUNAUSDT is Terra's LUNA until 13 May 2022, and LUNA 2.0 from 31 May.
  - **Token swap:** trading halts for 2 or more days and the price comes back more than 10× higher or lower. COCOS (price ×1,300 across the halt), DREP (×107), SUN, QUICK and BNX all did this. A holder's tokens are exchanged at the swap ratio, so leaving at the last pre-swap close keeps the right value.
  - The largest move across a halt that wasn't a swap was BTCST's −87%. LUNA's −99.97% day had no halt, so it counts as a real crash.
- **Timestamps:** Binance switched some files from millisecond to microsecond timestamps in 2025. Each value's unit is detected separately.
- **Downloading:** at most 4 requests at a time, retries with backoff, and files are only kept once they're complete. A re-run downloads nothing: it found "26148 cached, 0 to download".

## Method

**The signal is a Weir `@signal`** on the long `(timestamp, instrument)` panel, in [study.py](study.py):

```python
@signal
def momentum(close: Price, quote_volume: Notional) -> {"liquid": Bool, "rank7": Ratio, "rank14": Ratio, "rank28": Ratio}:
    liquid = (rolling_mean(quote_volume, 30) > 1e6) & ~isnan(lag(close, 59))
    out = {"liquid": liquid}
    for n in (7, 14, 28):
        mom = log(lag(close, 1) / lag(close, 1 + n))        # skip the latest day
        out[f"rank{n}"] = cs_rank(mom, pct=True, among=liquid)
    return out
```

- **Liquidity filter (`among=`):** a pair counts as liquid when its 30-day mean daily quote volume is above $1M and it has at least 60 days of history. Both use only data up to today's close, and each instrument's `lag` counts its own rows.
  - The filter leaves a median of 254 liquid pairs per week (at least 34, at most 366).
  - The 60-day rule keeps out brand-new listings, whose first weeks are mostly listing hype.
- **Momentum:** the log return over the past 7, 14 or 28 days, skipping the most recent day. Short-horizon crypto returns tend to reverse the next day, and the skip keeps that reversal out of the momentum measure, as the standard "12-1" equity momentum does.
- **Weir's checks:**
  - The signal compiles, so it has no time-axis lookahead.
  - The survivor-only warning **W0901 is quiet on the full universe and fires on the survivors-only one.** Both are shown in [results.txt](results.txt).
  - Weir ran on its **Python reference engine**: `engine="auto"` picks Python for programs with `cs_*` operators until Rust support lands. It took 5 s for 784,024 coin-days.

**Portfolios are a short pandas/numpy step** (`simulate` in study.py). It is the only code that looks forward, and it does so explicitly:

- **Timing:** ranks computed at the close of Monday *t* set target weights at that close. The positions then earn the price path from that close to the next Monday's close. Bars are Binance's UTC days, so "Monday's close" is 23:59:59 UTC on Monday.
- **Portfolios:**
  - **Long/short:** equal-weight top quintile (`rank > 0.8`) minus equal-weight bottom quintile (`rank ≤ 0.2`), with a gross exposure of 2. This is the theoretical factor: Binance spot can't short, and many of these coins couldn't be borrowed anywhere.
  - **Long-only:** the top quintile, equal-weight. This is the version you can trade.
  - **Benchmarks:** the equal-weight liquid universe, rebalanced weekly, and buy-and-hold BTC.
- **Costs:** 0.1% per side (Binance's spot taker fee), charged on turnover, which is the sum of |target − current weight| at each rebalance. The zero-cost results are shown too.
- **Delisting while held:** the coin is valued at its last available close until the next rebalance, then sold. LUNA's last close was $0.00005, against a peak of $116, and that loss is booked. 25–36 long-only holdings and 127–141 long/short holdings delisted during their week.
- **Statistics:** these reuse `weir.research.stats`, the same code as the [TradingView case study](../tradingview-strategies/). It gives:
  - the Sharpe ratio, annualised from daily mark-to-market returns (365 days), with a 95% interval from Lo's (2002) standard error
  - total return and maximum drawdown
  - the Sharpe of each half of the sample

  The study adds annual return (CAGR) and weekly turnover.
- **Random control:** 300 runs that keep everything except the ranking. Each run uses random ranks among the same liquid pairs, on the same Mondays, with the same quintiles and costs.
- **Survivorship test:** everything is re-run on only the 503 pairs still trading on the archive's last day. That is the universe you get by downloading the pairs an exchange lists today.

## Results

Weekly rebalancing, March 2020 to October 2026 (6.7 years), with 0.1% per side costs. The full output is in [results.txt](results.txt), from a run on 5 December 2026.

| Portfolio | Lookback | Sharpe (95% CI) | No costs | Annual return | Max DD | Turnover / wk | Halves | Beats random |
|---|---:|---|---:|---:|---:|---:|---|---:|
| Long/short (theoretical) | 7d | **−0.52** (−1.28 to +0.24) | −0.16 | −30% | −92% | 324% | −0.77 / −0.19 | 54% |
| | 14d | **−0.43** (−1.19 to +0.33) | −0.16 | −27% | −92% | 242% | −0.71 / −0.07 | 64% |
| | 28d | **−0.09** (−0.85 to +0.66) | +0.10 | −15% | −86% | 184% | −0.07 / −0.15 | 91% |
| Long-only top quintile | 7d | **+0.12** (−0.64 to +0.88) | +0.22 | −24% | −99% | 156% | +0.63 / −0.63 | 0% |
| | 14d | **+0.19** (−0.56 to +0.95) | +0.26 | −19% | −99% | 111% | +0.69 / −0.51 | 2% |
| | 28d | **+0.23** (−0.53 to +0.99) | +0.28 | −16% | −99% | 81% | +0.78 / −0.58 | 6% |
| Equal-weight liquid universe | | +0.45 (−0.31 to +1.21) | +0.46 | +1% | −95% | 15% | +0.94 / −0.22 | |
| Buy-and-hold BTC | | +0.85 (+0.09 to +1.61) | | +38% | −77% | | +0.89 / +0.84 | |

A positive Sharpe next to a negative annual return isn't a mistake. These portfolios swing so much that the average daily return is positive while the compounded return is negative: a −99% drawdown takes a 100× rise to recover.

**What the numbers say:**

- **Long-only momentum is worse than picking at random.** Random top-fifth baskets have a median Sharpe of +0.36, and the momentum picks beat only 0–6% of them, at every lookback. Last week's best coins did *worse* over the next week than a random liquid coin, which is short-term reversal, not momentum.
- **The long/short factor is noise, then costs.** The 28-day version beats 91% of the random long/short runs. Those runs are negative on average (median −0.56), because a random long/short book pays the same heavy costs. Before costs the factor's Sharpe is +0.10, with an interval from −0.65 to +0.86. Long/short trades 184–324% of the book every week, so 0.1% per side costs 10–17% a year.
- **It doesn't hold up over time.** Every long-only version is positive in the first half (the 2020–21 bull market, when everything rose) and negative in the second.
- **Buy-and-hold BTC is the only one whose confidence interval excludes zero.**

## Survivorship bias

Sharpe ratio (and annual return) with costs, on the full universe and on the 503 pairs still trading at the end:

| Portfolio | Full universe | Survivors only |
|---|---|---|
| Long-only top quintile, 7d | +0.12 (−24%/yr) | +0.23 (−18%/yr) |
| Long-only top quintile, 14d | +0.19 (−19%/yr) | +0.31 (−12%/yr) |
| Long-only top quintile, 28d | +0.23 (−16%/yr) | +0.39 (−6%/yr) |
| Equal-weight liquid universe | +0.45 (+1%/yr) | +0.55 (+9%/yr) |
| Long/short, 7d / 14d / 28d | −0.52 / −0.43 / −0.09 | −0.58 / −0.54 / −0.07 |

- **Dropping the dead coins makes every long portfolio look better.** The Sharpe rises by 0.1 to 0.16, and annual returns improve by 6 to 10 percentage points. For the equal-weight basket, the annual return goes from +1% to +9%: a buy-everything strategy that broke even becomes one that looks worth doing.
- **For long/short, survivorship hides a cost rather than adding a gain.** The coins that later delist are mostly in the losers' quintile, so in the full universe the short side profits from their collapse. Removing them takes that away, so the long/short factor looks slightly *worse* on survivors at 7 and 14 days.
  - The general lesson is that survivorship bias doesn't always point the same way. It distorts any result that depends on which coins die.
- **Weir flags the biased universe without being told.** W0901 fires on the survivors-only panel ("none of the 503 instruments delists over 6.8 years") and stays quiet on the full one.

## Caveats

- **Data cleaning mattered more than survivorship.** In the first run, two token swaps (COCOS and DREP) were still booked as one-day gains of +129,000% and +10,600%.
  - In that run the equal-weight universe returned +47% a year instead of +1%.
  - The 28-day long/short factor returned +77% a year (Sharpe +0.40) instead of −15%.
  - A momentum backtest that hasn't looked at its biggest daily returns shouldn't be trusted. The swap rule now in `fetch_data.py` is a heuristic: it catches the swaps in this archive, but it is not a complete corporate-actions record.
- **Weekly momentum only.** This doesn't test monthly or longer lookbacks, time-series (trend) momentum, or volatility-scaled weights. Those can behave differently, and the 28-day version is the least bad of the three tested here.
- **Execution is assumed at the daily close,** with no slippage beyond the 0.1% fee. Many of the coins near the $1M liquidity floor would cost more to trade than that.
- **Shorting is theoretical.** Most of the bottom-quintile coins couldn't be borrowed, and margin-account liquidations are ignored. A short book can lose more than its equity, and the simulation stops at zero.
- **Delisted coins exit at their last archive close.** In reality, trading on a delisting coin often thins out before the last day, and withdrawals can stay open after it. Real exits could be better or worse than that close.
- **One exchange.** Binance lists coins later and delists them more readily than smaller exchanges, which shapes the universe.

## Reproduce

```bash
pip install numpy pandas
python fetch_data.py     # ~26,000 small files into ./dl_binance, then ./data (both git-ignored); about an hour
python study.py          # about 40 s
```

Past months in the archive don't change, but `fetch_data.py` always runs to the last published month, so a later run adds newer months and its numbers will differ.

The tests run on synthetic panels and need no data (`python -m pytest tests/test_crypto_momentum.py`). They check that:

- a planted momentum effect is detected
- a random walk gives a Sharpe near zero
- dropping delisted coins raises the equal-weight result
- W0901 fires only on the survivor panel
- a coin that crashes and delists is booked at its last close
- the portfolio step matches small examples computed by hand
- the latest day is skipped
- reuse and token swaps are split, while a real crash is not
