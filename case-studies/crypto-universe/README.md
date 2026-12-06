# Case study: do the audited TradingView strategies work on every Binance coin?

The [TradingView case study](../tradingview-strategies/) audited five popular strategies, each on one market; the two crypto ones were tested on BTC only. A strategy that has an edge should show it on more than one coin. I ran the three that aren't tied to an index or an ETF on **every Binance USDT spot pair from 2020 to 2026, the 203 delisted ones included**, with each coin trading in its own sleeve of one account.

**Result: no. None of the three strategies beats random entry times significantly, in either version of UT Bot and EWO. The median coin makes little or nothing with any of them, and buy-and-hold BTC beats all of them.**

- **ATR Trend + MA** breaks even. The account's Sharpe is +0.18 (95% CI −0.57 to +0.93) and the median coin's is +0.04. It beats 71% of random-entry runs.
- **UT Bot (long-only)** has the best account, with a Sharpe of +0.40 (−0.35 to +1.15) and +6.3% a year before costs. That comes from a few large winners: the median coin lost 48%. It beats 85% of random-entry runs, which isn't significant.
- **EWO/RSI Exhaustion (long-only)** loses: Sharpe −0.10, −1.9% a year. Its entries did worse than **every one** of 300 random-entry runs. Its buy signal fires on oversold dips and it has no stop, so it held 121 coins into their delisting, losing 54% of a sleeve on average. It buys a fixed $10,000 even after a sleeve has lost money, so 149 sleeves borrowed their way to zero or below.
- **UT Bot and EWO/RSI as published** (stop-and-reverse, long and short) do no better:
  - **UT Bot reversing** has a Sharpe of +0.29 (−0.46 to +1.04) and makes +4.3% a year. It beats 61% of random-entry runs. 42% of its profit is shorts still open when a coin delisted, closed at the coin's last close; without them it makes +2.6% a year.
  - **EWO/RSI reversing** loses 44% of the account (−8.1% a year), with an 87% drawdown, although its Sharpe is +0.31. Its shorts are a fixed $10,000 with no stop, so a short on a coin that kept rising lost many times its sleeve: 244 of its 549 sleeves were ruined (their equity reached zero or below), and 110 end below zero. Its entries beat 87% of random ones, which isn't significant.
- **Buy-and-hold BTC** has a Sharpe of +0.89 (+0.14 to +1.64). It is the only result whose interval excludes zero.

## The question

Take the strategies exactly as published and run each one on every coin that Binance listed against USDT. Each coin trades its own slice of the account, and coins that collapsed and were delisted are included. Does the strategy make money on the account, and on the typical coin? Is it better than entering at random times? And does it beat simply holding the coins, or BTC?

## Data

The data is the [momentum study's](../crypto-momentum/) panel, built by its [fetch_data.py](../crypto-momentum/fetch_data.py) from Binance's public archive. That script is imported here, not copied, and its data stays git-ignored.

- Every `*USDT` spot pair, January 2020 to October 2026: 709 instruments, 784,024 coin-days. It took 26,148 monthly files, downloaded on 6 December 2026 for the run in [results.txt](results.txt). The first run's download, on 5 December, had the same files and rows.
- **Excluded:** stablecoins, fiat, gold tokens and Binance's leveraged tokens.
- **Splits:** a reused symbol (LUNA) and token swaps (COCOS, DREP and others) are split into separate instruments.
- **Delistings:** 203 instruments delisted before the archive's last month. The panel counts 206: three more (EPIC, QUICK#2, STG) stop trading during October 2026, before its last day. Weir closes those at their last close too.

**Daily bars, not 15-minute.** The audit ran ATR Trend and UT Bot on 15-minute BTC bars, and here they run on daily bars. The archive's daily files cover every pair in one download, while 15-minute bars for 709 pairs would be about 96 times as many rows. Each strategy's settings are its published defaults, so on daily bars every indicator looks back over days instead of hours. These are the same rules on a slower clock, not the audited setup. I didn't add an intraday section for the largest coins: it would need a second large download and a different universe filter. That is done in a [follow-up study](../crypto-intraday/).

## Method

**Panel strategies, one sleeve per coin** (Weir's design 0004, phase 5). Each strategy is a Weir `@strategy(sleeves=n)`, with n the number of instruments in the universe (709).

- **Sleeves:** each coin gets its own broker with TradingView's fill rules and a fixed sleeve of `capital / n`. Capital is `n × $10,000`, so every sleeve is the scripts' own $10,000 account. The account is the sum of the sleeves.
- **Unused sleeves:** a sleeve whose coin hasn't listed yet, or isn't trading, is cash.
- **Delisting:** a coin that delists has any open position closed at its last close, with costs.

**The universe filter** is the momentum study's causal rule. A coin is liquid on a bar if its 30-day mean daily quote volume is above $1M and it has at least 60 days of history. Entries are gated on it (`entry & liquid`), and exits always run.

**The strategies.** The code is in [study.py](study.py), which imports the signals from [strategies.py](../tradingview-strategies/strategies.py) and [ut_bot.py](../tradingview-strategies/ut_bot.py).

| Strategy | Rules | Sizing | Costs as published |
|---|---|---|---|
| ATR Trend + MA | Long and short on a confirmed break of the 100-EMA ± 3 ATR. The stop and target are the 70th percentiles of past trends' excursions. | 10% of the sleeve's equity | 0.04% commission |
| UT Bot, reversing | **As published:** a buy goes long, a sell goes short (stop-and-reverse) | 100% of the sleeve's equity | none |
| UT Bot, long-only | a buy goes long, a sell goes flat | 100% of the sleeve's equity | none |
| EWO/RSI Exhaustion, reversing | **As published:** a buy goes long, a sell goes short (stop-and-reverse) | a fixed $10,000 per entry | none |
| EWO/RSI Exhaustion, long-only | a buy goes long, a sell goes flat | a fixed $10,000 per entry | none |

- **Why UT Bot and EWO also run long-only.** Both are published as stop-and-reverse strategies: always in the market, and an opposite signal flips the position. The study runs each of them twice:
  - **as published**, `when_in_position="reverse"`. While a coin is illiquid, an opposite signal only closes the position (exits always run). Weir refused reversals with sleeves (W0405) when this study was first run, because a reversal at the open and a delisting close at the close could fall on the same bar; [design 0016](../../docs/design/0016-two-exits-per-bar.md) records that bar's second exit in its own columns (`exit2_price`, `exit2_reason`, `exit2_pnl`) and lifted the refusal;
  - **long-only**, a buy goes long and a sell goes flat. That is the only version Binance spot can trade, so it stays as the tradable version.

  Shorting helps the typical coin a little and the account not at all. See [Reversing against long-only](#reversing-against-long-only).
- **ATR Trend's slippage** of 2 points is in BTC price units. On BTC that is about 0.003% per fill, and it has no meaning on a coin priced at $0.001, so it is left out.
- **Binance's fee:** every strategy is also run with Binance's 0.1% spot taker fee per side.
- **Left out:** Momentum Sequence is sized in NQ futures contracts, and TASC 1% a Week trades a New York session calendar on TQQQ. Neither carries over to 24/7 spot coins.

**What is reported:**

- **The account:**
  - Sharpe with a 95% interval (annualised from daily equity over 365 days, Lo 2002), return and max drawdown. This uses the same `weir.research.stats` code as both earlier case studies.
  - **Average exposure:** the sum of |position| × close over account equity, averaged over days. Most sleeves are idle most of the time, so this is low.
  - **Return on capital deployed:** the account's total P&L over the sum of each day's opening exposure, annualised.
- **Per coin:** each sleeve's Sharpe and total return over the coin's own life, with medians, quartiles and the share positive. The number of coins that traded at all is reported too.
  - **Ruined sleeves:** a sleeve whose equity reached zero or below is counted as ruined. Its Sharpe stops at that bar (`weir.research.stats`, W0910), because returns mean nothing below zero.
  - **Which coins each median covers:** the per-coin Sharpe medians are over the sleeves never ruined, and the return medians are over every coin that traded, ruined ones at their true loss.
  - **The bias:** the sleeves never ruined are the better ones, so where many are ruined (both EWO versions) the Sharpe medians flatter the strategy. Read the return column too.
- **Controls:**
  - `weir.research.random_entry_control` on the panel: 300 runs, each giving every coin as many entries as it really had, with the same sides, at random bars after its first 60. Exits, sizing and costs stay the same, and the account's Sharpe is compared. The random entries aren't gated on liquidity, so some land on illiquid days.
  - Buy-and-hold BTC.
  - Buy-and-hold of each coin in its own sleeve, bought with the whole sleeve on the first day it is liquid.
- **Survivorship:** everything is re-run on the 503 coins still trading on the archive's last day.

## Results

The account runs from January 2020 to October 2026 (6.8 years). No coin can be entered in the first 60 days, so trading starts in March 2020. The full output is in [results.txt](results.txt), from a run on 6 December 2026 (data downloaded the same day; the long-only account results are identical to the first run on 5 December; the per-coin Sharpe lines moved slightly because ruined sleeves are now left out of them, see below).

**The account** (709 sleeves, $7.09M):

| Strategy | Costs | Sharpe (95% CI) | Return (per year) | Max DD | Avg exposure | Return on deployed | Halves | Beats random |
|---|---|---|---:|---:|---:|---:|---|---:|
| ATR Trend + MA | 0.04% | **+0.18** (−0.57 to +0.93) | +0.8% (+0.1%) | −1.4% | 1.3% | +8.4%/yr | −0.33 / +0.54 | 71% |
| | 0.1% | +0.17 (−0.58 to +0.92) | +0.7% (+0.1%) | −1.4% | 1.3% | +8.0%/yr | | |
| UT Bot, reversing (as published) | none | **+0.29** (−0.46 to +1.04) | +33.1% (+4.3%) | −33.7% | 39.1% | +9.9%/yr | +0.36 / +0.24 | 61% |
| | 0.1% | +0.18 (−0.56 to +0.93) | +10.3% (+1.4%) | −35.6% | 37.9% | +3.5%/yr | | |
| UT Bot, long-only | none | **+0.40** (−0.35 to +1.15) | +51.5% (+6.3%) | −44.6% | 19.2% | +23.7%/yr | +0.63 / +0.18 | 85% |
| | 0.1% | +0.31 (−0.44 to +1.06) | +33.5% (+4.3%) | −45.1% | 18.7% | +16.9%/yr | | |
| EWO/RSI, reversing (as published) | none | **+0.31** (−0.44 to +1.06) | −43.6% (−8.1%) | −87.0% | 72.2% | −17.5%/yr | +0.36 / +0.26 | 87% |
| | 0.1% | +0.31 (−0.43 to +1.06) | −44.4% (−8.2%) | −87.0% | 72.9% | −17.8%/yr | | |
| EWO/RSI, long-only | none | **−0.10** (−0.85 to +0.65) | −12.1% (−1.9%) | −36.9% | 13.9% | −11.8%/yr | +0.23 / −0.37 | 0% |
| | 0.1% | −0.10 (−0.85 to +0.65) | −12.5% (−1.9%) | −37.2% | 14.0% | −12.2%/yr | | |
| Buy-and-hold each coin | 0.1% | +0.21 (−0.54 to +0.96) | −10.2% (−1.6%) | −81.3% | 52.7% | −1.6%/yr | +0.38 / −0.03 | |
| Buy-and-hold BTC | | **+0.89** (+0.14 to +1.64) | +977% | −77% | 100% | | +0.91 / +0.90 | |

**Per coin** (at the published costs):

| Strategy | Coins that traded | Sleeves ruined | Median Sharpe, never ruined (quartiles) | Sharpe > 0 | Median return, all (quartiles) | Return > 0 |
|---|---:|---:|---|---:|---|---:|
| ATR Trend + MA | 545 of 709 | 0 | +0.04 (−0.36 to +0.45) | 53% | +0.1% (−5.6% to +6.9%) | 50% |
| UT Bot, reversing | 620 | 28 | +0.10 (−0.28 to +0.49) | 57% | −56.9% (−89.8% to −1.3%) | 25% |
| UT Bot, long-only | 615 | 0 | −0.04 (−0.58 to +0.32) | 47% | −48.5% (−75.3% to −4.6%) | 22% |
| EWO/RSI, reversing | 549 | 244 | +0.44 (−0.01 to +0.69) | 74% | −28.5% (−91.1% to +44.3%) | 37% |
| EWO/RSI, long-only | 524 | 149 | +0.14 (−0.23 to +0.46) | 60% | −58.7% (−94.9% to +0.4%) | 26% |
| Buy-and-hold each coin | 625 | 3 | +0.00 (−0.45 to +0.39) | 50% | −82.9% (−95.4% to −41.9%) | 14% |

- **EWO's Sharpe medians cover only the sleeves never ruined:** 305 of reversing EWO's 549 and 375 of long-only EWO's 524. Those are its better coins, so these two medians are biased upward.
- **Buy-and-hold's three ruined sleeves** ended a few dollars below zero (the worst, LUNA, at −$9): the 0.1% fee on selling a coin worth almost nothing.

A positive median Sharpe next to a negative median return isn't a mistake. These coins swing so much that the average daily return can be positive while the compounded return is negative.

**What the numbers say:**

- **The typical coin doesn't make money with any of these strategies.**
  - **Median Sharpe:** for ATR Trend and the long-only versions it is between −0.04 and +0.14, about the same as buying and holding the coin (+0.00). Reversing EWO's +0.44 counts only its 305 sleeves never ruined.
  - **Coins that end ahead:** apart from ATR Trend, which barely trades, at most 37% of coins end up ahead with any version of UT Bot or EWO.
- **The account looks better than the typical coin because the returns are skewed.** Long-only UT Bot's account returned +51% while its median coin lost 48%: a handful of coins that rose many times over carry the whole account.
- **Timing adds nothing reliable:**
  - Long-only UT Bot's entries beat 85% of random ones, short of the 95% needed for significance. Random entries with its exits already have a median Sharpe of +0.26, so most of its account Sharpe comes from its exit rule and from being in the market.
  - Reversing UT Bot beats 61% of random runs, and reversing EWO 87%.
  - ATR Trend beats 71% of random runs.
  - Long-only EWO's entries did worse than every random run. Its oversold "exhaustion" buys catch falling coins.
- **Costs barely matter on daily bars.**
  - **UT Bot:** at 0.1% per side, long-only UT Bot's Sharpe drops from +0.40 to +0.31. Reversing UT Bot trades twice as often (57,564 trades against 28,831), and its Sharpe drops from +0.29 to +0.18.
  - **The rest** hardly move.
  - **Daily against 15-minute bars:** on 15-minute bars, UT Bot's 8,926 BTC trades in 1.9 years made costs fatal. On daily bars, long-only UT Bot trades about 47 times per coin over six years.
- **The account mostly sits in cash.** ATR Trend risks 10% of a sleeve per trade and is rarely in a trend, so its average exposure is 1.3%. Its +8.4% a year on deployed capital is a fairer view of the rule, and it is still below what BTC returned.
- **Every strategy is weaker in the second half than in the first, except ATR Trend.**
- **Reversing EWO's Sharpe of +0.31 doesn't describe an account that lost 44%.** The Sharpe ratio is the mean of daily returns over their spread. This account is at times heavily levered (its exposure peaked at 1,065% of equity), so its daily returns swing widely, and they can average above zero while compounding to a loss. Its return and drawdown are the numbers to read.
- **Buy-and-hold BTC beats them all**, and its interval is the only one that excludes zero.

### Reversing against long-only

No costs; section C of [results.txt](results.txt).

| | UT Bot, reversing | UT Bot, long-only | EWO/RSI, reversing | EWO/RSI, long-only |
|---|---|---|---|---|
| Account Sharpe | +0.29 | +0.40 | +0.31 | −0.10 |
| Account return per year | +4.3% | +6.3% | −8.1% | −1.9% |
| Sleeves ruined | 28 | 0 | 244 | 149 |
| Median coin Sharpe, on the coins both versions traded and neither ruined | +0.10 | −0.04 | +0.45 | +0.02 |
| Coins where reversing has the higher Sharpe | 67% of 587 | | 65% of 245 | |
| BTC sleeve: Sharpe, return | +0.46, +107% | +0.84, +501% | ruined, −110% | +0.88, +187% |
| Positions open at a delisting (short) | 147 (108) | 36 (0) | 145 (24) | 121 (0) |

- **Shorting lifts the typical coin a little.**
  - **UT Bot:** the median coin's Sharpe rises from −0.04 to +0.10, on the 587 coins both versions traded without being ruined.
  - **EWO:** the comparison covers only 245 coins, because so many sleeves were ruined, so it says little.
  - **Returns:** the median coin's return stays deeply negative for both strategies.
- **It doesn't lift the account.** UT Bot's account does worse reversing than long-only, and EWO's goes from losing 12% to losing 44%.
- **UT Bot's shorts earn on the coins that die.**
  - Its 108 shorts still open at a delisting made $978,113. That is 42% of the account's $2,343,678 profit.
  - Without those shorts' P&L, the account returns +2.6% a year instead of +4.3%. That is closer to the +1.5% it makes on the survivors only, where nothing delists.
  - That profit rests on a fill at a dying coin's last close, which a real short would rarely get (see [Caveats](#caveats)).
- **One sleeve shows how 100%-of-equity sizing compounds.**
  - **HIFI:** a long made $789,474 between 11 and 15 September 2025. The sleeve then reversed into a short with all of that, and the short made $646,747 when HIFI delisted on 17 September.
  - **VTHO:** the largest single loss went the other way, a short that lost $1,406,247 in two days in January 2025. VTHO is the worst of the 24 UT Bot sleeves that end below zero, at −$267,254.
- **EWO's shorts lose.**
  - Its 1,279 closed shorts lost $2,135,566, against −$131,020 for its longs. EWO sizes every entry at a fixed $10,000, has no stop, and holds a short until the next buy signal, which can take most of a year on a coin that keeps rising.
  - Its largest losses were DOGE (−$574,920) and MATIC (−$491,897), both short from November 2020 to July 2021.
  - Its worst position open at a delisting lost 14.4 times its sleeve.
  - In all, 244 sleeves were ruined and 110 end below zero, DOGE the worst at −$560,670. A real account would have been closed out long before.
- **On BTC, shorting a rising coin costs both of them a lot.** Reversing EWO's BTC sleeve was ruined.

## Survivorship

Each number on the full universe and on the 503 coins still trading at the end, at the published costs:

| | ATR Trend + MA | UT Bot, reversing | UT Bot, long-only | EWO/RSI, reversing | EWO/RSI, long-only | Buy-and-hold each coin |
|---|---|---|---|---|---|---|
| Account Sharpe | +0.18 → +0.31 | +0.29 → +0.20 | +0.40 → +0.25 | +0.31 → +0.34 | −0.10 → +0.01 | +0.21 → +0.21 |
| Account return per year | +0.1% → +0.2% | +4.3% → +1.5% | +6.3% → +3.1% | −8.1% → −5.7% | −1.9% → −0.5% | −1.6% → −2.3% |
| Return on deployed capital | +8.4% → +14.7% | +9.9% → +2.9% | +23.7% → +10.6% | −17.5% → −14.3% | −11.8% → −3.2% | −1.6% → −2.2% |
| Median coin Sharpe, never ruined | +0.04 → +0.05 | +0.10 → +0.09 | −0.04 → −0.08 | +0.44 → +0.43 | +0.14 → +0.16 | +0.00 → −0.02 |
| Sleeves ruined | 0 → 0 | 28 → 16 | 0 → 0 | 244 → 151 | 149 → 97 | 3 → 0 |
| Median coin return | +0.1% → +0.4% | −56.9% → −48.5% | −48.5% → −46.2% | −28.5% → −23.9% | −58.7% → −54.9% | −82.9% → −80.0% |

**Positions open at a delisting:**

| Strategy | Positions | Average P&L, % of a sleeve | Losers | Total |
|---|---:|---:|---:|---:|
| ATR Trend + MA | 59 (43 short) | +3.3% | 11 | +$19,378 |
| UT Bot, reversing | 147 (108 short) | **+68.0%** | 28 | **+$999,061** |
| UT Bot, long-only | 36 | +12.5% | 14 | +$45,134 |
| EWO/RSI, reversing | 145 (24 short) | −54.3% (worst −1,442%) | 112 | −$787,997 |
| EWO/RSI, long-only | 121 | **−54.1%** | 104 | **−$654,524** |
| Buy-and-hold | 201 | +0.0% (median −90%) | 167 | +$898 |

- **Dropping the dead coins flatters EWO and ATR Trend.**
  - Long-only EWO's account goes from −1.9% to −0.5% a year, and its return on deployed capital from −11.8% to −3.2%. Its biggest losses were coins it held into a delisting.
  - ATR Trend's Sharpe rises from +0.18 to +0.31. Its 43 shorts still open at a delisting made $18,400 as those coins died, but all its trades on coins that later delisted lost $12,700 in total, against +$40,200 on the survivors.
- **It flatters reversing EWO too**, from −8.1% to −5.7% a year, for the same reason as long-only EWO: 121 of its positions open at a delisting were longs on dying coins.
- **It makes UT Bot (both versions) and buy-and-hold look worse.** Reversing UT Bot drops from +4.3% to +1.5% a year: without the dead coins, its shorts have nothing to profit from. On the full universe, its shorts still open at a delisting account for most of that gap (+2.6% a year without them).
- **Why long-only UT Bot and buy-and-hold get worse** isn't obvious. There are two causes:
  - **A trend follower gets out of dying coins.** Long-only UT Bot's sell signal fires on the way down, so it was mostly flat when coins delisted. The positions it did hold at a delisting made +12.5% on average.
  - **"Delisted" includes renamed winners.** The archive ends a symbol when a token migrates to a new name, and the panel treats that as a delisting at the last close:
    - FTM (to S): +5,389% from its first liquid day
    - MATIC (to POL): +1,781%
    - NPXS (to PUNDIX): +1,532%
    - ERD (to EGLD): +1,132%
    - BTT (to BTTC): +677%
    - MKR (to SKY): +281%

    Exiting at the last close is the right P&L for a holder. But a survivors-only list built from today's symbols loses these coins' pre-migration history, so buy-and-hold looks *worse* without them. For buy-and-hold, these winners exactly offset the coins that went to zero: the median delisted holding lost 90%, but the average is +0.0%.
- **Weir flags the biased universe without being told.** W0901 fires on the survivors-only panel ("none of the 503 instruments delists over 6.8 years") and stays quiet on the full one.

The general lesson is the momentum study's: survivorship bias doesn't point the same way for every strategy. It depends on whether a strategy holds coins as they die, and here also on how the data source records a token's rename.

## Weir checks

- **The panel's plumbing:** each strategy's BTC sleeve equals the strategy run alone on BTC's daily bars with `capital / n` = $10,000, bit for bit. BTC never delists, so every bar is covered.
- **The reversing panels against the per-coin runs** (design 0016, §7). With a $10,000 sleeve and no costs, each sleeve of the reversing UT Bot and EWO/RSI equals the same strategy run on its coin alone, bit for bit, equity included. A delisting close at the last close with no costs books exactly the amount the per-coin run marks there, so the only difference is the trade list: a trade still open at the end of a per-coin run is a closed `close` trade on the panel. The check (`sleeves_match_per_coin`) compares every coin. On the real data all 709 sleeves match for both strategies. 147 (UT Bot) and 145 (EWO) trades still open at a delisting became `close` trades. Nine of UT Bot's were on a bar where it also reversed at the open, so those bars had two exits. EWO had none.
- **The two engines:** every panel ran on `engine="auto"` (Rust), the reversing ones included ([design 0016](../../docs/design/0016-two-exits-per-bar.md), phase 2), in about 1 s per backtest. Both UT Bot panels, long-only and reversing, also ran on `engine="python"`, and every broker and account column of all 784,024 rows matched bit for bit.
- **No lookahead:** every strategy compiled, so none of their rules reads a future bar.

**Problems found in Weir:**
- **Reversals weren't supported with sleeves** (W0405) when this study was first run, so UT Bot and EWO couldn't run as published on a panel. [Design 0016](../../docs/design/0016-two-exits-per-bar.md) lifted that, and the study now runs them. The re-run found that `weir.research.stats` reported a positive Sharpe for a sleeve whose equity had gone below zero, since returns computed below zero mean nothing. It now counts such an account as ruined at that bar (LUC-69, W0910).
- **Panel results were slow to build.** About 80% of a 709-coin backtest went into building the `PanelResult` in Python. That was fixed with this study, taking a 700-instrument panel backtest from 12.5 s to 4.6 s.

## Caveats

- **Daily bars, not the audited 15-minute bars.** The rules and settings are the published ones, but every indicator now spans days. That changes how often they trade (far less) and what they respond to.
- **Two versions of the stop-and-reverse strategies.** The published, reversing versions short, which Binance spot can't do; the long-only versions are what it can trade. Shorting lifts the median coin a little but not the account.
- **A sleeve can go below zero.** The broker has no margin call, liquidation or borrow limit. So a short can lose more than its sleeve, and a fixed $10,000 entry into a sleeve that has lost money borrows the difference.
  - **How many:** 28 reversing UT Bot sleeves were ruined (equity at zero or below), 244 reversing EWO sleeves and 149 long-only EWO sleeves. The account keeps their losses.
  - **Their Sharpe ratios** count only up to the ruin.
  - **A real broker** would have closed those positions much earlier.
- **Shorts held into a delisting fill at the coin's last close.**
  - **Why they stay open:** a short on a dying coin stays open until the next buy signal, which a coin falling to its delisting rarely gives. While the coin is illiquid, the strategy can't reverse into it again.
  - **Why the fill flatters:** the archive's last close of a dying coin is thin, and a lender would usually have recalled the borrow long before.
  - **What depends on it:** reversing UT Bot's lead over its survivors-only run (+4.3% against +1.5% a year) mostly comes from this fill. Without the P&L of its 108 shorts still open at a delisting, it returns +2.6% a year.
- **Sleeves fix each coin's capital at `capital / n` for the whole period.** A coin that lists in 2025 has its $10,000 in cash for five years, and capital never moves from idle coins to active ones. This is why exposure is low. A portfolio with shared cash would trade differently; that needs Weir's portfolio broker (phase 6).
- **Execution at the next daily open,** with no slippage beyond the fee. Many coins near the $1M liquidity floor would cost more to trade than that.
- **Shorting (ATR Trend and the reversing UT Bot and EWO) is theoretical.** Binance spot can't short, and many of these coins couldn't be borrowed anywhere.
- **Delisted coins exit at their last archive close.** That includes renames and token migrations, where the last close is a fair exit but the coin lives on under another symbol.
- **One exchange.** Binance lists coins later and delists them more readily than smaller exchanges, which shapes the universe.

## Reproduce

```bash
pip install numpy pandas
python scripts/build_engine.py                  # the Rust engine (from the repository root)
cd case-studies/crypto-universe
python ../crypto-momentum/fetch_data.py         # ~26,000 small files into ../crypto-momentum/data (git-ignored); about an hour
python study.py                                 # about 30 minutes; writes results.txt
```

Most of the time goes into the five random-entry controls, 300 panel backtests each, about 5 minutes each on the Rust engine. The run took 26 minutes, with a peak of 4.4 GB of memory.

The tests run on synthetic panels and need no data (`python -m pytest tests/test_crypto_universe.py`). They check that:

- entries happen only while a coin is liquid
- the survivors-only universe drops every delisted coin, and dropping crashed coins raises buy-and-hold
- a position open at a delisting closes at the last close
- the BTC sleeve equals BTC run alone, bit for bit
- the Python and Rust engines agree bit for bit
- the account is the sum of its sleeves
- exposure and the return on deployed capital match a small example computed by hand
- the panel random-entry control runs
- the reversing panels run, and each sleeve equals its coin run alone, bit for bit, except for the delisting closes, including a coin that delists on a bar where it reverses (two exits in one bar); the check fails when it should (with costs)
- the whole report (`run_universe`, the comparison and the checks) runs

## Licence

[study.py](study.py) restates the TradingView scripts' order rules for the panel and imports their signals from [strategies.py](../tradingview-strategies/strategies.py), which is MPL-2.0, so study.py is MPL-2.0 too. Credit for the strategies goes to their authors; see the [TradingView case study](../tradingview-strategies/).
