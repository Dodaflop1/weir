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

- **Universe:** every `*USDT` spot pair, January 2020 to October 2026. October 2026 is the archive's last published month; November 2026 wasn't up yet when the data was first downloaded, on 5 December 2026. It was downloaded again on 25 December 2026, stopped at October so that the period is the same, and every number of the first run came out the same (proposed wording).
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
def momentum(close: Price, quote_volume: Notional) -> {"liquid": Bool, "q7": Category, "q14": Category, "q28": Category}:
    liquid = (rolling_mean(quote_volume, 30) > 1e6) & ~isnan(lag(close, 59))
    out = {"liquid": liquid}
    for n in (7, 14, 28):
        mom = log(lag(close, 1) / lag(close, 1 + n))        # skip the latest day
        out[f"q{n}"] = cs_bucket(mom, 5, among=liquid, min_count=1)   # quintiles: 5 is the top fifth
    return out
```

- **Liquidity filter (`among=`):** a pair counts as liquid when its 30-day mean daily quote volume is above $1M and it has at least 60 days of history. Both use only data up to today's close, and each instrument's `lag` counts its own rows.
  - The filter leaves a median of 254 liquid pairs per week (at least 34, at most 366).
  - The 60-day rule keeps out brand-new listings, whose first weeks are mostly listing hype.
- **Momentum:** the log return over the past 7, 14 or 28 days, skipping the most recent day. Short-horizon crypto returns tend to reverse the next day, and the skip keeps that reversal out of the momentum measure, as the standard "12-1" equity momentum does.
- **Quintiles:** `cs_bucket` cuts the liquid pairs into fifths by momentum. The first version of the study compared `cs_rank(pct=True)` with 0.8 and 0.2; the two give the same portfolios, bit for bit, on all 79,872 equity rows of this data (both sets of rules, with and without costs) (proposed wording).
- **Weir's checks:**
  - The signal compiles, so it has no time-axis lookahead.
  - The survivor-only warning **W0901 is quiet on the full universe and fires on the survivors-only one.** Both are shown in [results.txt](results.txt).
  - Weir runs the signal and the portfolios on its **Rust engine** (`engine="auto"`); the first published run used the Python reference engine, which gives the same results.

**Portfolios are Weir `@portfolio` strategies** ([design 0015](../../docs/design/0015-portfolio-broker.md)), also in [study.py](study.py). The `momentum` signal is called inside them, so Weir's compiler checks the whole pipeline, weights and schedule included, for lookahead. The long-only 7-day version, simplified (study.py builds every portfolio from one function):

```python
@portfolio(capital=1.0, costs=Costs(commission_pct=0.1))   # plus the rules below
def momentum_portfolio(t: Time, open: Price, close: Price, quote_volume: Notional) -> Weights:
    m = momentum(close, quote_volume)
    liquid = m["liquid"]
    top = where(m["q7"] == 5, 1.0, 0.0)
    return Weights(top / cs_sum(top),                         # equal weights on the top quintile
                   rebalance=(weekday(t, "UTC") == 0) & (cs_count(where(liquid, 1.0, NAN)) >= 20))
```

- **Timing:** ranks computed at the close of Monday *t* set target weights at that close. Bars are Binance's UTC days, so "Monday's close" is 23:59:59 UTC on Monday.
- **Two sets of rules.** The published results use the rules the study was first run with, in pandas: the positions are bought at the same Monday close the ranks read and earn the price path from there to the next Monday's close. Weir's own defaults are more realistic, and [their row](#weirs-default-rules) is shown next to them. The difference is five switches of the `@portfolio` decorator:

  | | Published rules (`PUBLISHED` in study.py) | Weir's defaults (`DEFAULTS`) |
  |---|---|---|
  | Fills | at the decision close (`fills="close"`, an optimistic baseline that Weir flags with W0907) | at the next open, Tuesday 00:00 UTC |
  | Fees | 0.1% of the turnover measured at the pre-trade equity (`cost_basis="pre_trade"`) | 0.1% of each fill's own notional |
  | A coin with no row on a Monday | traded at its last close, as a forward-filled price would be (`absent="last_close"`) | doesn't trade |
  | A coin that delists while held | held at its last close until the next Monday, sold there (`_delist` off) | closed at its last close |
  | Cash | fully invested (`cash_buffer=0`) | 1% of equity kept in cash at each rebalance |

  Under the published rules the `@portfolio` versions reproduce the pandas simulation the study was published with (now `tests/crypto_momentum_oracle.py`) to within float noise (below 1e-14 relative on every equity row on the test panels).
- **Portfolios:**
  - **Long/short:** equal-weight top quintile (bucket 5) minus equal-weight bottom quintile (bucket 1), with a gross exposure of 2 (`long_only=False, max_gross=2`). This is the theoretical factor: Binance spot can't short, and many of these coins couldn't be borrowed anywhere.
  - **Long-only:** the top quintile, equal-weight. This is the version you can trade.
  - **Benchmarks:** the equal-weight liquid universe, rebalanced weekly, and buy-and-hold BTC (bought on the first rebalance).
- **Costs:** 0.1% per side (Binance's spot taker fee). Under the published rules it is charged on turnover, which is the sum of |target − current weight| at each rebalance. The zero-cost results are shown too.
- **Delisting while held:** under the published rules the coin is valued at its last available close until the next rebalance, then sold; under Weir's defaults it is sold at that close. Either way LUNA's last close was $0.00005, against a peak of $116, and that loss is booked. 30–36 long-only holdings and 132–141 long/short holdings delisted during their week.
- **Statistics:** these reuse `weir.research.stats`, the same code as the [TradingView case study](../tradingview-strategies/). It gives:
  - the Sharpe ratio, annualised from daily mark-to-market returns (365 days), with a 95% interval from Lo's (2002) standard error
  - total return and maximum drawdown
  - the Sharpe of each half of the sample

  The study adds annual return (CAGR) and weekly turnover.
- **Random control:** 300 runs that keep everything except the ranking. Each run is the same `@portfolio` on random ranks among the same liquid pairs, on the same Mondays, with the same quintiles, costs and (published) rules.
- **Survivorship test:** everything is re-run on only the 503 pairs still trading on the archive's last day. That is the universe you get by downloading the pairs an exchange lists today.

## Results

Weekly rebalancing, March 2020 to October 2026 (6.7 years), with 0.1% per side costs. The full output is in [results.txt](results.txt), from a run on 25 December 2026.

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

## Weir's default rules

The table above uses the published rules: fills at Monday's close, the fee on the pre-trade turnover, delisted coins held to the next Monday, fully invested. The same portfolios under Weir's defaults (filled at Tuesday's 00:00 UTC open, each fill paying the fee on its own notional, a coin with no bar left alone, a delisting closed at its last close, 1% of equity kept in cash), at 0.1% per side, on the full universe. The full output is section C of [results.txt](results.txt), from the same run.

| Portfolio | Lookback | Sharpe, published → defaults | Annual return, published → defaults | Positions closed at a delisting |
|---|---:|---|---|---:|
| Long/short (theoretical) | 7d | −0.52 → **−0.52** | −30% → −30% | 138 |
| | 14d | −0.43 → **−0.43** | −27% → −27% | 130 |
| | 28d | −0.09 → **−0.09** | −15% → −14% | 125 |
| Long-only top quintile | 7d | +0.12 → **+0.12** | −24% → −24% | 39 |
| | 14d | +0.19 → **+0.20** | −19% → −18% | 32 |
| | 28d | +0.23 → **+0.24** | −16% → −15% | 30 |
| Equal-weight liquid universe | | +0.45 → **+0.45** | +1% → +1% | 160 |
| Buy-and-hold BTC | | +0.85 → **+0.85** | +38% → +38% | |

**Nothing changes the conclusions.** Every Sharpe ratio moves by less than 0.01. The effect of each default alone, on top of the published rules (change in final equity, relative; the Sharpe moves by at most 0.003 for any of them):

| Default | Long/short 7d / 14d / 28d | Long-only 7d / 14d / 28d | Equal weight | BTC |
|---|---|---|---|---|
| Next-open fills | +0.49% / +0.93% / +0.59% | +0.47% / +0.91% / +0.44% | −0.02% | +0.01% |
| Fees on the fills | +0.18% / +0.10% / +0.06% | +0.03% / +0.02% / +0.01% | +0.00% | +0.00% |
| Delisting closes | +0.14% / +0.14% / +0.11% | +0.05% / +0.05% / +0.04% | +0.02% | 0 |
| Absent coins held (with delisting closes) | the same as delisting closes alone | | | |
| 1% cash buffer | +3.40% / +2.94% / +2.00% | +4.46% / +3.89% / +3.61% | +2.51% | −0.88% |
| **All defaults** | **+4.23% / +4.12% / +5.11%** | **+5.07% / +4.97% / +6.43%** | **+2.97%** | **−0.88%** |

- **Next-open fills barely matter here.** Binance trades 24/7, so Tuesday's 00:00 open is a second after Monday's close. The study's Monday-close weights earn almost the same path either way.
- **Fees on the fills** instead of the pre-trade estimate: at most 0.18% of final equity over 6.7 years, the size design 0015 predicted (0.04–0.18%).
- **Delisting closes** book the same last close a few days earlier, so only the fee's timing moves: at most 0.14%. Under the defaults, 125–138 long/short positions, 30–39 long-only ones and 160 equal-weight ones are closed this way (a count of the closing fills; it includes coins whose last row is a Monday, which the published rules' count of holdings that delisted during the week leaves out).
- **Absent coins held** adds nothing to the delisting closes on this data: the final equity is identical to the last digit shown, so no traded coin was missing at a rebalance or at its fill except after delisting. On its own (without delisting closes) it would never sell a delisted coin, so it is measured with them.
- **The 1% cash buffer is the largest effect,** and it helps the losing books: 1% less exposure to a portfolio that loses 15–30% a year. For BTC, which rose, it costs 0.88%. Without it, a fully invested cash account is short of cash at the next open on 155–165 of the 348 rebalances (W0906), because quantities are fixed at Monday's close; with it, on none.

## What each quintile earned

*(Proposed wording, this whole section.)*

The portfolios above only trade the outer quintiles. Section D of [results.txt](results.txt) looks at all five, with `weir.factor.quantile_report`: the mean return of each quintile from one Monday's close to the next, delisted coins included. It also tests two common refinements:

- **Residual momentum:** the momentum left after a regression across the liquid pairs, each Monday, on beta (60 days, against the equal-weighted market) and size (30-day quote volume). It asks whether a coin rose more than its market exposure and its size explain.
- **Winsorised:** the 2% most extreme coins on each side pulled in to the next value before the regression, so that one coin's jump doesn't set the fit. Winsorising momentum alone changes nothing here, since it doesn't move a coin to another quintile, so it has no rows of its own.

Mean weekly return, without costs, except where stated:

| Signal | Lookback | Q1 (lowest) | Q2 | Q3 | Q4 | Q5 (highest) | Q5−Q1 (t) | After costs | Long/short beats random |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Momentum | 7d | +0.43% | +0.79% | +1.12% | +1.02% | +0.31% | −0.11% (−0.31) | −0.44% | 54% |
| | 14d | +0.54% | +0.90% | +0.92% | +0.91% | +0.38% | −0.16% (−0.49) | −0.40% | 64% |
| | 28d | +0.30% | +0.82% | +0.92% | +1.19% | +0.42% | +0.12% (+0.31) | −0.07% | 91% |
| Residual | 7d | +0.32% | +0.85% | +0.91% | +1.22% | +0.35% | +0.03% (+0.10) | −0.29% | 70% |
| | 14d | +0.27% | +0.90% | +0.95% | +1.12% | +0.41% | +0.14% (+0.51) | −0.10% | 91% |
| | 28d | +0.08% | +0.96% | +1.02% | +1.01% | +0.56% | +0.48% (+1.42) | +0.30% | 99% |
| Residual, winsorised | 7d | +0.34% | +0.83% | +0.99% | +1.17% | +0.32% | −0.03% (−0.09) | −0.35% | 60% |
| | 14d | +0.27% | +0.94% | +0.98% | +1.04% | +0.41% | +0.15% (+0.52) | −0.09% | 91% |
| | 28d | +0.13% | +0.88% | +1.15% | +1.00% | +0.49% | +0.36% (+1.08) | +0.18% | 98% |

- **Both ends earn the least.** In every row the coins that rose most and the coins that fell most did worse than the three quintiles between them. A momentum effect would rise from Q1 to Q5.
- **No spread is distinguishable from zero.** The largest t-statistic is 1.42.
- **28-day residual momentum is the best of the nine, not a finding.** Its long/short book has a Sharpe of +0.35 after costs and beats 99% of the random books, but those lose money themselves (median −0.56). Before costs, the 95% interval of the spread's Sharpe is −0.21 to +1.31, and the best of nine tries looks better than it is. It is also the version that can't be traded on spot: long-only, it has a Sharpe of +0.30, below the random picks' median of +0.36.
- **The rank correlation points to reversal.** Between the signal and the next week's return it is −0.025 to −0.041 on average, with t-statistics of −3.4 to −5.3: coins that rose more tended to rank slightly lower the week after. That fits the long-only picks doing worse than random ones.
- **The report and the portfolios agree.** Compounding the report's top quintile and spread gives the equity of the zero-cost portfolios above to within 2e-14, relative.

There are no sectors in this study: the archive has none, so Weir's regressions within sectors aren't tried here.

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
- **No slippage beyond the 0.1% fee.** The published results also fill at the daily close; [Weir's default rules](#weirs-default-rules) fill at the next open instead. Many of the coins near the $1M liquidity floor would cost more to trade than either.
- **Shorting is theoretical.** Most of the bottom-quintile coins couldn't be borrowed, and margin-account liquidations are ignored. A short book can lose more than its equity; Weir liquidates it at zero (no run comes close: the worst drawdown is −92%).
- **Delisted coins exit at their last archive close.** In reality, trading on a delisting coin often thins out before the last day, and withdrawals can stay open after it. Real exits could be better or worse than that close.
- **One exchange.** Binance lists coins later and delists them more readily than smaller exchanges, which shapes the universe.

## Reproduce

```bash
pip install numpy pandas
python fetch_data.py     # ~26,000 small files into ./dl_binance, then ./data (both git-ignored); about an hour
python study.py          # about 5 minutes on 4 cores, most of it the 300-run random control on both universes
```

Past months in the archive don't change, but `fetch_data.py` always runs to the last published month, so a later run adds newer months and its numbers will differ.

`study.py` needs the Rust engine (`python scripts/build_engine.py` from the repository root); without it Weir falls back to its Python engine, which gives the same bits about ten times slower.

The tests run on synthetic panels and need no data (`python -m pytest tests/test_crypto_momentum.py`). They check that:

- a planted momentum effect is detected
- a random walk gives a Sharpe near zero
- dropping delisted coins raises the equal-weight result
- W0901 fires only on the survivor panel
- a coin that crashes and delists is booked at its last close
- the pandas portfolio step the study was published with (`tests/crypto_momentum_oracle.py`) matches small examples computed by hand
- the `@portfolio` strategies, under the published rules, reproduce that pandas step on panels with delistings while held, late listings, gaps and a crash: every equity row to 1e-10 relative and every turnover to 1e-12 (observed: about 1e-14), with the same counts of delisted holdings
- the random control's `@portfolio` runs reproduce the published random draws
- Weir's default rules keep a cash account's cash above zero and close delisted coins at their last close
- the latest day is skipped
- the quintiles are the ones the study was published with, bit for bit
- the quintile report compounds to the zero-cost portfolios' equity
- reuse and token swaps are split, while a real crash is not
