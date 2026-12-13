# Case study: the TradingView strategies on 15-minute bars of the largest coins

[Case study 3](../crypto-universe/) ran the audited crypto strategies on every Binance coin, but on daily bars. The [audit](../tradingview-strategies/) ran them on 15-minute bars of BTC alone. This study runs them at the audited speed on a wider universe: **15-minute bars of the 20 most-traded Binance coins, chosen again each month**, from February 2020 to October 2026, with coins that were later delisted included.

**Result: on 15-minute bars neither strategy makes money on the account, neither beats random entry times significantly, and at Binance's 0.1% fee UT Bot loses 65% of the account; buy-and-hold BTC beats both.**

- **ATR Trend + MA** loses a little: Sharpe −0.74 (95% CI −1.49 to +0.01) at its published 0.04% commission, and −1.25 at 0.1%. Even before costs it loses (−0.40). On daily bars it broke even (+0.18).
- **UT Bot (long-only)** is flat before costs: Sharpe −0.07 (−0.82 to +0.68), −0.8% a year. It trades about **2,200 times per coin per year**, so at 0.1% per side it loses 65% of the account (Sharpe −7.84). Three quarters of coins lose money with it even before costs.
- **UT Bot as published (reversing, one coin at a time)** loses even more: the median coin loses 40% before costs, and BTC alone loses 94%.
- **Buy-and-hold BTC** has a Sharpe of +0.89 (+0.14 to +1.64), the only interval that excludes zero.
- The audit's BTC-only numbers reproduce exactly on this panel's BTC bars.
- **Swept over grids around their published settings** (390 UT Bot settings, 70 ATR Trend settings; [below](#parameter-sweeps-design-0017)), no setting of either strategy has an interval that excludes zero, and the overfitting statistics find nothing: the deflated Sharpe ratio of the best setting is 0.40 (UT Bot) and 0.01 (ATR Trend), and the max-statistic p-value 0.48 and 0.94.

## The question

Case study 3 found no edge on daily bars, but daily bars weren't what the scripts were published for. Here are the same rules at their own speed, on the coins with enough volume to trade 15-minute bars:

- Does either strategy make money on the account, and on the typical coin?
- Is it better than entering at random times, and than holding BTC?
- How much of it do costs take, when a strategy trades thousands of times a year?

## Data

**The universe is chosen causally, month by month.**

- Each calendar month, the members are the 20 USDT pairs with the highest quote volume summed over the **previous** calendar month.
- The ranking comes from the daily panel of the [momentum study](../crypto-momentum/): every Binance USDT spot pair, delisted ones included, with stablecoins, fiat, gold tokens and leveraged tokens excluded.
- The previous month is complete before the new one starts, so a month's members are known at its first bar. Membership is a column of the data (`member`), and the strategy reads it like a price.

That gives 81 months (2020-02 to 2026-10) and **208 distinct coins that were ever members**:

- BNB, BTC, ETH and XRP were members every month.
- The median coin was a member for 2 months, and 91 coins for one month only.
- **36 were later delisted** (their USDT pair stopped trading before the archive's last month). They include LUNA (11 member months), MATIC (37), FTM (19), EOS (19), TON (4), FTT, WAVES and XMR. The full list is in [results.txt](results.txt).
- Some "delistings" are renames: MATIC became POL, FTM became S, RNDR became RENDER. The archive ends the old symbol, so its last close is where the position exits.

**15-minute bars** come from data.binance.vision's monthly kline files:

- They cover every member over its membership episodes (runs of consecutive member months). Each episode gets 60 days of warm-up before it and one month after it, so a position opened late in a month can exit by its own rules.
- 2,649 monthly files, **350 MB zipped, downloaded in 7 minutes**, give 7,527,026 bars.
- The daily ranking panel is another 26,148 small files (about an hour, shared with the earlier studies).
- [fetch_data.py](fetch_data.py) builds the panel. It imports the momentum study's downloader, which now takes an `interval` argument, rather than copying it. Everything is cached under git-ignored folders.

**Gaps between episodes.** A coin that leaves the top 20 and comes back later has a hole in its bars. A `seg_exit` flag on the next-to-last bar before each hole closes any open position at the hole's edge, so no position is held across missing data.

## Method

**One account, one sleeve per coin.** Each strategy is a Weir `@strategy(sleeves=208)`, one sleeve for every coin that was ever a member.

- Capital is 208 × $10,000 = $2.08M, so each sleeve is the scripts' own $10,000 account. The account is the sum of the sleeves.
- **Entries only in a member month, exits always.** The entry rule is ANDed with `member`. Stops, targets and opposite signals still close a position after the coin drops out.
- **Delisting:** Weir closes an open position at the coin's last close, with costs.

**The strategies** are case study 3's, with the signals imported from [strategies.py](../tradingview-strategies/strategies.py) and [ut_bot.py](../tradingview-strategies/ut_bot.py):

| Strategy | Rules | Sizing | Costs as published | Also run at |
|---|---|---|---|---|
| ATR Trend + MA | Long and short on a confirmed break of the 100-EMA ± 3 ATR; stop and target at the 70th percentiles of past trends | 10% of the sleeve's equity | 0.04% commission | 0.1% per side, and no costs |
| UT Bot | **Long-only** on the panel: a buy goes long, a sell goes flat | 100% of the sleeve's equity | none | 0.1% per side |
| UT Bot, reversing | As published: always in, an opposite signal flips the position. **One coin at a time.** | 100% | none | |

- UT Bot is long-only on the panel because Weir refuses reversals with sleeves (W0405). The reversing original runs one coin at a time, over the same bars and with the same membership gate.
- ATR Trend's 2-point slippage is in BTC price units, so it is left out on the panel, as in case study 3. It is kept for the re-run of the audit's BTC numbers.

**What is reported**, as in case study 3:

- **The account:**
  - Sharpe with a 95% interval, annualised from daily equity over 365 days (Lo 2002), plus return, max drawdown, and the Sharpe of each half.
  - **Average exposure:** the sum of |position| × close over account equity, averaged over 15-minute bars.
  - **Return on capital deployed:** total P&L over the sum of each bar's opening exposure, annualised over 35,040 bars a year.
- **Per coin:** each sleeve's Sharpe and return over the coin's bars, and its trades per year of membership.
- **Cost drag:** the published costs and 0.1% per side, against the same run with no costs.
- **Random-entry control**, 300 runs, the same as `weir.research.random_entry_control`:
  - Each coin gets as many entries as it really had, with the same sides, at random bars of **its member months**, where the strategy itself could enter.
  - Exits, sizing and costs are the strategy's own.
  - The account's Sharpe is compared with the 300 random runs.
- **Buy-and-hold BTC** on the same 15-minute grid.
- **Comparisons** with case study 3's daily results, and with the audit's BTC-only 15-minute results, which are re-run here with the audit's own code on this panel's BTC bars.

**One panel.** Each strategy runs as a single 208-coin panel backtest. The grid is 239,464 timestamps × 208 coins, but only 15% of its cells hold a bar, and Weir runs a panel on its bars alone ([design 0004, §12](../../docs/design/0004-cross-sectional.md#12-sparse-panels-as-built-luc-57)), so one backtest of ATR Trend peaks at 3.7 GB for the whole process (the backtest itself adds 3.0 GB) instead of 12.7 GB, and takes about 8 s.

- Before that change, [study.py](study.py) ran each strategy in 4 groups of 52 coins and rebuilt the account from them (each group with `sleeves=208`, the whole panel's delisting flags, and the account as the sum of the groups' accounts minus 3 × capital).
- The tests keep that grouped run as a check: one panel run equals it on every bar exactly, and on the account to 1e-12. On this study's data, both strategies' one-panel runs gave every sleeve's bars bit for bit and the same trades (16,555 and 296,336) as the 4-group runs, and the account to within 1.1e-15.

## Results

The full output is in [results.txt](results.txt), from a run on 6 December 2026 (one panel per backtest; the earlier run in groups of coins gave the same results to the last printed digit). The account runs from January 2020 to October 2026. Entries start in February 2020.

**The account** (208 sleeves, $2.08M):

| Strategy | Costs | Sharpe (95% CI) | Return (per year) | Max DD | Avg exposure | Return on deployed | Halves | Beats random |
|---|---|---|---:|---:|---:|---:|---|---:|
| ATR Trend + MA | 0.04% | **−0.74** (−1.49 to +0.01) | −1.3% (−0.2%) | −1.3% | 0.5% | −39.4%/yr | −0.58 / −0.93 | 25% |
| | 0.1% | −1.25 (−2.00 to −0.50) | −2.2% (−0.3%) | −2.2% | 0.5% | −67.1%/yr | −1.06 / −1.48 | |
| | none | −0.40 (−1.15 to +0.35) | −0.7% (−0.1%) | −1.0% | 0.5% | −21.0%/yr | −0.26 / −0.56 | |
| UT Bot, long-only | none | **−0.07** (−0.82 to +0.68) | −5.3% (−0.8%) | −14.5% | 8.5% | −9.5%/yr | −0.43 / +0.18 | 90% |
| | 0.1% | −7.84 (−8.62 to −7.06) | −65.3% (−14.3%) | −65.3% | 1.4% | see below | −7.23 / −8.43 | |
| Buy-and-hold BTC | | **+0.89** (+0.14 to +1.64) | +980% (+41.7%) | −77% | 100% | | +0.91 / +0.90 | |

**Per coin** (at the published costs; 206 of the 208 coins traded, the other two are BULL and BEAR, which delisted before their member month):

| Strategy | Median Sharpe (quartiles) | Sharpe > 0 | Median return (quartiles) | Return > 0 | Trades per coin per member-year |
|---|---|---:|---|---:|---:|
| ATR Trend + MA | −0.16 (−0.82 to +0.71) | 44% | −0.5% (−3.1% to +1.7%) | 42% | 123 |
| UT Bot, long-only | −0.89 (−1.85 to −0.05) | 25% | −28.6% (−48.0% to −8.7%) | 18% | 2,204 |
| UT Bot, reversing (one coin at a time) | −0.90 (−2.07 to +0.03) | 26% | −40.2% (−75.4% to −14.5%) | 19% | 4,408 |

**Costs.** Against the same runs with no costs:

| Strategy | Costs | Return per year | Sharpe |
|---|---|---:|---:|
| ATR Trend + MA | 0.04% | −0.1 pts | −0.35 |
| | 0.1% | −0.2 pts | −0.86 |
| UT Bot, long-only | 0.1% | **−13.5 pts** | **−7.76** |

**What the numbers say:**

- **Neither strategy makes money on 15-minute bars, even before costs.** ATR Trend's Sharpe is −0.40 with no costs, and UT Bot's −0.07.
- **The typical coin loses.**
  - With UT Bot, three quarters of coins have a negative Sharpe and the median coin loses 29% before costs.
  - The account does better than the median coin because a few coins carry it: ETH (+2,578%), RUNE (+881%), TRX (+593%), BNB (+468%).
- **Timing adds nothing significant.**
  - ATR Trend's entries beat only 25% of 300 random-entry runs. Random entries with its exits have a median Sharpe of −0.46 (middle 90%: −1.16 to +0.18), so its −0.74 is ordinary.
  - UT Bot's entries beat 90% of random runs, short of the 95% needed for significance. Random entries with its exits have a median Sharpe of −0.30 (middle 90%: −0.61 to −0.01), so its entries do help a little. But they still don't make the account positive.
- **Costs decide UT Bot.**
  - At 2,200 round trips per coin per year, 0.1% per side is about 440% of a sleeve a year in fees.
  - The account ends 65% down, with a Sharpe of −7.84.
  - Its "return on deployed capital" at 0.1% (−1,087% a year) only says that each trade's fees are a large share of the capital it uses, over and over. It isn't a useful number.
- **ATR Trend is mostly in cash.** It risks 10% of a sleeve and is in a trade about 0.5% of the time, so the account barely moves (max drawdown −1.3%). Its −39% a year on deployed capital is the fairer view of the rule.
- **ATR Trend is worse in the second half** (−0.58 then −0.93). UT Bot before costs is better (−0.43 then +0.18), but neither half is far from zero.
- **Buy-and-hold BTC beats them all.**

**The reversing original, one coin at a time** (as published, no costs, each coin alone with $10,000, entries only while a member):

- It trades twice as often as the long-only version (4,408 trades per coin per member-year).
- The median coin's Sharpe is about the same: −0.90 against −0.89 long-only.
- Its median coin loses more: 40% against 29%.
- **On BTC** it loses 94% over 29,189 trades. The long-only version on BTC makes +19% (Sharpe +0.26).
- There is no account or control for it, because reversals can't run in sleeves.

### Against the earlier studies

**The audit's BTC-only 15-minute results**, re-run with the audit's own code on this panel's BTC bars over the audit's window (December 2024 to October 2026, 67,200 bars):

| | Here | Audit |
|---|---|---|
| ATR Trend, 0.04% + 2 points of slippage | Sharpe −1.41 (−2.82 to +0.01), −7.4%, 257 trades | −1.41, −7.4%, 257 |
| UT Bot reversing, no costs | Sharpe −1.02 (−2.43 to +0.40), −61.8%, 8,926 trades | −1.02, −61.8%, 8,926 |

They match exactly. So the panel's BTC bars are the audit's bars.

**Case study 3** (daily bars, every coin, liquidity filter) against this study (15-minute bars, top 20), at the published costs:

| | ATR Trend + MA | UT Bot, long-only |
|---|---|---|
| Account Sharpe | +0.18 → −0.74 | +0.40 → −0.07 |
| Return per year | +0.1% → −0.2% | +6.3% → −0.8% |
| Average exposure | 1.3% → 0.5% | 19.2% → 8.5% |
| Return on deployed capital | +8.4% → −39.4% | +23.7% → −9.5% |

The faster clock makes both strategies worse, on fewer but much more liquid coins.

## Parameter sweeps (design 0017)

The published settings are one point each. [sweeps.py](sweeps.py) runs each strategy over a grid around it, one 208-coin panel backtest per setting with `weir.sweep` (each row is bit for bit that setting run alone; the engine stores only the columns the sweep reads, [design 0017 §14](../../docs/design/0017-parameter-sweeps.md#14-phase-5-as-built)), and reports [design 0017](../../docs/design/0017-parameter-sweeps.md)'s overfitting statistics. Everything else is the study's: the same panel, sleeves, member gate, costs as published, and Sharpe from daily equity over 365 days.

**The grids, fixed in the code before the first run:**

- **UT Bot** (long-only, no costs): key value 0.5 to 4.0 by 0.25 × ATR period 5 to 30: **390 settings**, the grid design 0017 §7.3 sets for the BTC audit.
- **ATR Trend + MA** (0.04% commission): EMA length 50 to 200 by 25 × ATR band 2.0 to 4.0 by 0.5 × ATR length 7 and 14: **70 settings**. Only two ATR lengths, because each setting's stop and target percentiles are a Python loop over all 7.5 million bars (about 10 s), done twice per setting.

At the published settings the factories are the study's own programs, text for text, and their rows reproduce the study's account numbers above.

| | UT Bot | ATR Trend + MA |
|---|---|---|
| Settings (all distinct) | 390 | 70 |
| Published setting: Sharpe (95% CI) | −0.07 (−0.82 to +0.68) | −0.74 (−1.49 to +0.01) |
| Its percentile among the other settings | 51% | 36% |
| Median setting's Sharpe | −0.08 | −0.64 |
| Settings with a positive Sharpe | 35% | none |
| Settings whose interval excludes zero | none | none |
| **Best setting** | key 4.0, ATR period 9 | EMA 200, band 4.0, ATR 7 |
| Best: Sharpe (95% CI, not adjusted for selection) | +0.36 (−0.39 to +1.11) | −0.00 (−0.75 to +0.75) |
| Best: return, trades | +22.9%, 36,274 | −0.0%, 8,591 |
| Effective number of trials, N_eff | 45.9 of 390 | 6.2 of 70 |
| **Deflated Sharpe ratio** (DSR / at N_eff) | **0.40** / 0.52 | **0.01** / 0.11 |
| **Max-statistic p-value** | **0.48** | **0.94** |
| PBO (16 blocks) | 0.32 | 0.09 |
| Walk-forward, anchored, 1-year first training, quarterly tests: out-of-sample Sharpe (95% CI) | +0.36 (−0.45 to +1.17), 24 windows, 3 distinct picks | −0.43 (−1.24 to +0.38), 24 windows, 5 distinct picks |

**What the numbers say:**

- **No edge, before or after counting the search.** Not one of the 460 settings has a 95% interval above zero, so even the naive reading finds nothing; the selection-adjusted statistics agree (DSR far below 0.95, max-statistic p far above 0.05). The best UT Bot setting's `dsr_eff` of 0.52 puts its +0.36 at about the expected maximum of 46 independent tries with no edge.
- **Both best settings sit at the edge of their grids, where a strategy trades least.** UT Bot's median Sharpe is highest at the largest key values (+0.19 at key 3.75, +0.26 at key 4.0, against −0.14 at the published key 1; the medians by parameter are in [sweep_results.txt](sweep_results.txt)), where its trades fall from about 296,000 to 37,000. ATR Trend's improves with a slower EMA and a wider band, and its best setting trades half as often as the published one and only gets to zero. The search mostly finds "trade less", which with costs charged (ATR Trend) means "lose less".
- **PBO is low (0.32 and 0.09), and that is not evidence of an edge.** The settings' ranking is driven by how often they trade, which is the same in every period, so the in-sample winner stays near the top out of sample. Design 0017 (D10) warns that PBO measures whether a selection generalises, not whether anything is significant.
- **Walk-forward**, picking each quarter the setting with the best Sharpe so far, earns +0.36 (−0.45 to +1.17) out of sample on UT Bot and −0.43 (−1.24 to +0.38) on ATR Trend: neither interval excludes zero. It charges no cost for switching between settings: that is design 0017's phase 3, not built yet. The best-vs-best random-entry control is phase 3's too and is not run here.
- **The settings are highly correlated:** N_eff is 46 of 390 for UT Bot and 6 of 70 for ATR Trend.
- **This is one search per strategy, on one panel.** The statistics count the settings of each sweep, not the other studies' searches (design 0017 §10).

## Funding rates: the naive join (design 0023)

A perpetual future's funding rate is the clearest case of data with two times. Binance settles it every eight hours (00:00, 08:00 and 16:00 UTC), and the rate is the average premium of the perpetual over the eight hours *before* the settlement. The common pandas mistake labels each settlement with the start of the interval it covers, the way a resampled table is labelled: the 08:00 rate lands on the 00:00 bar, and at 00:00 a strategy "knows" whether the next eight hours will rally. [`funding.py`](funding.py) measures what that is worth, as design 0023's validation (§7.1).

**The rule:** long the BTCUSDT or ETHUSDT perpetual from the next hourly open while the last settled funding rate is at or above the 0.01% base rate, flat otherwise, 0.04% per side. Each settlement's funding is charged on the position held across it, at its mark price, by the broker (`Orders(funding=fillna(funding.new_sum(funding.rate * funding.mark), 0.0))`). The data is Binance's public USD-M archive for 2023–2025: 26,304 hourly bars and 3,288 settlements per symbol, with the mark from the 1-hour mark-price klines.

| Symbol | Join | Sharpe (95% CI) | Return |
|---|---|---|---:|
| BTC | buy and hold, paying funding | +1.20 (+0.07 to +2.34) | +333% |
| BTC | **Weir: each rate from its settlement** | **+0.08** (−1.06 to +1.21) | −8% |
| BTC | Weir, `at_open` (one bar later) | +0.05 (−1.09 to +1.18) | −11% |
| BTC | **naive: labelled by the period it covers** | **+1.15** (+0.02 to +2.28) | +168% |
| ETH | buy and hold, paying funding | +0.65 (−0.48 to +1.78) | +87% |
| ETH | **Weir: each rate from its settlement** | **+0.30** (−0.83 to +1.43) | +14% |
| ETH | Weir, `at_open` | +0.38 (−0.76 to +1.51) | +24% |
| ETH | **naive: labelled by the period it covers** | **+2.31** (+1.17 to +3.44) | +1,352% |

- **Correctly timed, the filter is worth nothing.** It is in the market about 41% of the time with about 190 entries, and loses to holding on both coins. Joined on the period, ETH's interval excludes zero and BTC's almost does: the naive join turns a useless filter into a strategy that looks good.
- **The numbers match design 0023's prototype,** which estimated them outside Weir in return space (BTC +0.08, +0.05 and +1.09; ETH +0.31, +0.39 and +2.20; data: Binance Vision, CC BY-NC-SA 4.0). The small differences come from the broker: it charges each settlement at its mark price and compounds.
- **About a third of Binance's settlement times are a few milliseconds after the hour** (08:00:00.008). Weir uses them as published: such a settlement is seen by the 08:00–09:00 bar, one bar after a settlement at exactly 08:00, and `res.events["funding"]` shows the bar for each one. That is why `at_open`, which waits for the next bar's open, differs only slightly.
- **The funding charged from the event input equals `weir.margin.funding_per_bar`** on every bar of both symbols, bit for bit: the check design 0022 set for the switch to events.

Data: Binance Vision (data.binance.vision), CC BY-NC-SA 4.0. The table and [funding_results.txt](funding_results.txt), the full output, are derived from it, so they are under CC BY-NC-SA 4.0 too; the code is under the repository's licence. Binance's terms don't allow hosting the files, so they aren't in the repository: `python funding.py fetch` downloads them (216 files, about 5 MB) and `python funding.py` reruns the study in a few seconds. [`examples/funding_filter.py`](../../examples/funding_filter.py) is the same study on synthetic data, which runs with no download.

## Survivorship

- **208 coins were ever members, and 36 of them were later delisted.** All 36 are in the panel, with their bars up to their last trade, and any position still open there is closed at the last close.
- **34 of the dead coins traded.** Their sleeves' P&L, at the published costs:
  - ATR Trend: −$4,708
  - UT Bot long-only: −$75,200, out of the account's −$110,000
  - UT Bot at 0.1%: −$201,135
- **Few positions were still open at a delisting:** 2 for each strategy. Most dead coins left the top 20 long before they delisted, and the strategies can't enter a coin that isn't a member.
- **The monthly ranking itself limits survivorship bias.** A survivors-only top 20 chosen from today's list would miss the coins that were large then and are gone now: LUNA, FTT, MATIC, FTM, EOS, WAVES. Here they are members in the months they really were.

## Weir checks

- **The panel's plumbing:** each strategy's BTC sleeve equals the strategy run alone on BTC's 15-minute bars with `capital / n` = $10,000, bit for bit. This holds at both costs. BTC is a member every month, so every bar counts.
- **The two engines:** every run used `engine="auto"` (Rust), about 6–8 s per 7.5M-row backtest as one panel. The UT Bot panel also ran on `engine="python"`, in 94 s. **Every broker and account column of all 7,527,026 rows matched bit for bit.**
- **No lookahead:** every strategy compiled. Membership is an input column known at the month's first bar.
- **No runtime warnings** from Weir on any run.

**A problem found in Weir, since fixed:**

- **The dense panel grid.** Weir laid a panel out as (outputs × instruments × timestamps) float64 arrays. A 208-coin 15-minute panel is 239,464 timestamps × 208 instruments, of which 15% hold a bar, and one backtest needed about 12.7 GB, so the study first ran in groups of coins. LUC-57 made panel backtests run on the bars alone: one backtest now peaks at 3.7 GB, and the study runs each strategy as one panel.

**Small fixes made with this study**, all in the case-study code, not Weir:

- The momentum study's `fetch_data.py` downloads any kline interval, not just daily.
- Case study 3's exposure and return on deployed capital take the number of bars per year.
- ATR Trend's percentile stop and target now cache their result between trends. The output is identical and about 25× faster: 16 s for 7.5M bars.

## Caveats

- **The top 20 by last month's volume is a liquid universe, not a tradable one by every measure.** Volume on Binance includes wash trading on some coins. Execution is at the next 15-minute open with only the fee, and no spread or slippage. For UT Bot, which trades thousands of times a year, a spread of even a few basis points would add a lot of cost.
- **Long-only UT Bot on the panel.** The reversing original is shown per coin but not as an account.
- **Sleeves are fixed at $10,000 per coin for the whole period.** A coin that is a member for one month leaves its sleeve in cash for the other 80. That is why exposure is low and why return on deployed capital is reported. A portfolio that moved cash to the current members would trade differently; that needs Weir's portfolio broker (phase 6).
- **Shorting (ATR Trend) is theoretical** on Binance spot.
- **The control's random entries are limited to member months** but not to the strategy's own signal conditions. That is the point of the control.
- **A month of tail after each episode** lets positions close on their own rules. A position still open when a coin's data ends is closed at the last bar; this happened to none here except at real delistings.

## Reproduce

Needs about 8 GB of memory (one panel backtest peaks at 3.7 GB; the random-entry control runs two at a time).

```bash
pip install numpy pandas
python scripts/build_engine.py                  # the Rust engine (from the repository root)
cd case-studies/crypto-intraday
python ../crypto-momentum/fetch_data.py         # the daily panel for the ranking: ~26,000 small files, about an hour
python fetch_data.py                            # membership and 2,649 monthly 15m files (350 MB), about 8 minutes
python study.py                                 # about 35 minutes (most of it the two 300-run controls); writes results.txt
python sweeps.py                                # the parameter sweeps, about 25 minutes; writes sweep_results.txt
python funding.py fetch                         # the funding study's perpetual files (216, about 5 MB)
python funding.py                               # a few seconds; writes funding_results.txt
```

The sweeps need about 12 GB: UT Bot's runs on 4 worker processes of about 3 GB each (the data is shared between them), ATR Trend's on 2 of about 4.6 GB (each setting has its own columns, so its own layout).

The tests run on synthetic data and need no download (`python -m pytest tests/test_crypto_intraday.py`). They check that:

- each month's members are the previous month's top N, and changing a month's volume never changes that month's or earlier months' membership
- warm-up, tails and merged episodes are cut correctly, and the `member` and `seg_exit` flags land on the right bars
- entries happen only in member months, a coin that is never a member never trades, and no position is held across a gap
- the BTC sleeve equals BTC run alone, bit for bit, and the Python and Rust engines agree bit for bit
- one panel run equals the same panel run in groups of coins (how the study ran before LUC-57), with a delisting coin in it
- the random-entry control enters only in member months, and gives the same result with one or two worker processes
- the sweeps' factories give the study's programs at the published settings, text for text, ATR Trend's stop and target columns are the study's, and a small sweep's published row equals the study's backtest

## Licence

[study.py](study.py) and [sweeps.py](sweeps.py) restate the TradingView scripts' order rules for the panel (sweeps.py also their signals, with the constants as parameters) and import signals and helpers from [strategies.py](../tradingview-strategies/strategies.py), which is MPL-2.0, so study.py and sweeps.py are MPL-2.0 too. Credit for the strategies goes to their authors; see the [TradingView case study](../tradingview-strategies/).
