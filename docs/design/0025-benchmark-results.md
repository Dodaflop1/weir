# Design: results against a benchmark, and a report page (LUC-86)

Status: **Approved (owner, 11 Dec 2026)** (LUC-86), D1–D15 as proposed, with every recommended answer in §13 accepted. Nothing is built. Revised the same day after a review: ruin on the page and in the tables (§3.4), CAGR and volatility defined, the year table's excess on one grid, the drawdown chart on `stats()`'s grid, no engine in the header, the module renamed `_report.py`, and `alpha_pct_lo`/`_hi`. The measurements in §9 come from throwaway scripts run in a cloud VM on synthetic data. They are described there and are not committed.

## 1. Problem

`stats()` describes a strategy on its own: Sharpe with Lo's interval, return, max drawdown, trades, win rate, profit factor, the two halves, and `ruined`. Most readers want to compare it with holding the market. Did it beat buy-and-hold? How much of its return is market exposure (beta), and how much is left over (alpha)? How far does it stray from the market (tracking error), and is that worth it (information ratio)? What share of up-moves and down-moves does it take (capture)? How did it do year by year?

Every case study answers some of these by hand, each in its own way:

- **crypto-intraday** `btc_buy_and_hold` calls `stats()` on `btc / btc.iloc[0] * SLEEVE` and computes its own CAGR.
- **crypto-momentum** backtests a `hold_portfolio` (BTC bought at the first rebalance) as another result, and its `summary` computes CAGR, halves and turnover.
- **crypto-universe** backtests `buy_and_hold_panel` (each coin held from its first liquid day) and also has its own `btc_buy_and_hold`.
- **bull-flag** computes its own CAGR per account.

None of them reports beta, alpha, tracking error, the information ratio or capture. None has a table by year or month. And despite the issue's wording, **no case study has plotting code**. Each writes text tables to `results.txt`. Nobody can see an equity curve or a drawdown without writing the plot themselves. That is the gap a report page fills.

The proposal adds:

- a `benchmark=` option on every result's `stats()`, with the relative statistics and their intervals;
- tables by year and by month;
- `weir.report(...)`, one self-contained HTML page per result, with the sweep's overfitting statistics when the result came from a sweep.

It needs **no IR change, no engine change and no Rust**. All of it is post-processing of `res.equity`, which is already identical across engines and between backtest and live.

### 1.1 Conventions this builds on

- **`stats()`'s drawdown (LUC-199, 25 December 2026).** The results' `stats()`, sweeps and `fragility()` count `max_drawdown_pct` from the opening equity, as the year tables do: `relative.from_opening` corrects what `research.stats` returns, since that file can't be changed while the shadow run hashes it. The Sharpe ratio keeps its grid below.
- **`stats()`'s period grid.** `weir.research.stats` resamples a timestamped equity to `freq` with `.last()`, forward-fills, takes `pct_change`, and annualises with `periods` (`252, "B"` for stocks; `365, "D"` for crypto; 0017 D6). Every relative statistic uses the same `periods` and `freq`.
- **Ruin (LUC-69, PR #93).** An account is ruined at the first bar whose equity is zero or below. That bar's return is −100%, and nothing after it counts. `ruined` names the bar, the Sharpe and the halves stop there, the max drawdown is −100%, and W0910 warns. `return_pct` stays the true final equity against capital. Design 0022 (margin, approved today) liquidates most accounts before they get there, but a gap past the bankruptcy price, or funding charged after a liquidation, can still reach zero. So the rule stays.
- **Lo's interval.** `stats()` reports `sharpe_lo`/`sharpe_hi` = SR ± 1.96 · √((1 + SR²/2)/n), annualised. This assumes IID returns.
- **The sweep's report (0017 D5, §13).** `SweepResult.report()` returns one `pd.Series`: settings, programs, N_eff, the best setting and its interval, the reference's percentile, DSR, `dsr_eff`, `p_max`, PBO, walk-forward's out-of-sample Sharpe and switching cost, and the best-vs-best control (0017 §17, approved today). It is a table and has no pictures.
- **Adjusted prices (0020, approved today).** Weir works on raw prices plus an actions table. Total-return prices are `adjusted(close, dividends=True)` inside a program. A benchmark is not a program, but it can use the same actions table (D1, phase 4).
- **The live shadow run hashes `python/weir/research.py` and `case-studies/bull-flag/`.** This design changes neither (D13).

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | How is a benchmark given? | **A value series or another result.** A `pd.Series` of positive levels (a price, an index, a NAV) is read as values. A Weir result (`Result`, `PanelResult`, `PortfolioResult`) gives its `equity`. Returns must be wrapped explicitly: `weir.Returns(series)` compounds them into a value from 1. A level at or below zero is refused, and the error suggests `Returns(...)`. That catches most returns series passed by mistake, since almost any real one has a zero or negative value, but not all: a short or all-positive returns series passes as prices, which is why returns must be wrapped rather than guessed. DataFrames and bare arrays are refused because they have no single series or index to align. The benchmark's name comes from the series' `name`, the result's strategy name, or `Returns(..., name=)`. **Dividends:** a plain price series is a price index. The report labels a plain series "price series: dividends included only if the data includes them", and a result or a `Returns` "as given". The phase 4 helper `weir.total_return(close, actions)` compounds 0020's dividend factors into a total-return value and is labelled "total return". A price index with no dividends understates the benchmark by its dividend yield, so the alpha is overstated by about β times that yield. The README says so. | **A returns series accepted as-is, detected by its values:** a series of prices near 1 and a series of returns are told apart only by guesswork, and a wrong guess silently produces nonsense. **Prices only:** every case study that backtests its benchmark (crypto-momentum, crypto-universe) would have to extract the equity itself, and lose the benchmark's own trading costs if it did it wrong. **Silently total-return:** Weir can't know whether a vendor's series includes dividends. |
| D2 | Where does `benchmark=` go? | **On the result's methods, not on the backtest:** `res.stats(benchmark=b)`, `res.by_year(benchmark=b)`, `res.by_month(benchmark=b)`, `weir.report(res, benchmark=b)`. Without `benchmark=`, `stats()` returns exactly today's dict, bit for bit, with the same keys. With it, the dict gains the keys of D5 after today's. | **`strategy.backtest(data, benchmark=b)`, stored on the result:** a benchmark is not an input of the program. Putting it there would tie evaluation to the engine call, and would raise the question of what live does with it. **A `RelativeResult` wrapper (`res.against(b)`):** a second object to learn, for the same numbers. The sweep's table and every caller already consume a flat `stats()` dict. |
| D3 | Alignment and missing periods | **Sample the strategy at the benchmark's own prints, then use `stats()`'s grid.** (1) Take the strategy's equity *as of* each benchmark timestamp: its last value at or before that time, never a later one. (2) Resample both series to `freq` with `.last()`, as `stats()` does. (3) Keep the periods where both have a value. A period where the benchmark has no print is merged into the next one: its move is in the next return, never zero-filled. (4) Use the overlap only. If the benchmark starts after the strategy's first period or ends before its last, **W0940** names the dropped stretch. If the benchmark has no print in some periods inside the overlap (a weekday index against a 7-day crypto strategy), **W0941** gives the count and says those periods were merged into the next one. Without a `DatetimeIndex`, the two index labels must match exactly, with the same W0940/W0941. Time zones: both are converted to UTC. A naive index against an aware one is refused. Years and months (D8) are cut in the strategy's own time zone. | **Forward-fill the benchmark on the strategy's grid** (what `reindex(...).ffill()` does): a 7-day crypto strategy against a weekday index gets a zero benchmark return every weekend, and all the weekend's move on Monday. Measured in §9.2, this biases daily beta from 1.0 to **0.70**. Sampling at the benchmark's prints gives 0.995. **Inner join on the grid labels without the as-of step:** `resample("W").last()` labels Friday's close as Sunday. The bins look complete but sit at different instants, which biased weekly beta to 0.65 in the same test. **Interpolation:** it invents values. |
| D4 | Ruin | **The strategy's ruin truncates the relative statistics exactly as it truncates the Sharpe:** the ruin bar's return is −100%, and periods after it are dropped. The relative code reads `ruined` from `stats()` and cuts there, so the two can't disagree. A **benchmark** that reaches zero or below is refused with an error naming the timestamp. A benchmark is meant to be something to hold, and an account that can be ruined isn't one. | **Keep the strategy's periods after the ruin:** returns on negative equity are meaningless (LUC-69's +3.43 Sharpe on an account that went from $10,000 to −$20,000). **Treat a ruined benchmark like a ruined strategy:** every relative statistic after that point would be dominated by one −100% period. |
| D5 | Which statistics | All per-period, on D3's grid, annualised with `periods`. **`beta`**: the OLS slope of strategy returns on benchmark returns. **`alpha_pct`**: the intercept, mean(r_p − r_f) − β · mean(r_b − r_f), times `periods`, times 100 (Jensen's alpha, arithmetic). **`correlation`**. **`tracking_error_pct`**: the standard deviation of active returns a = r_p − r_b (ddof=1), times √periods. **`information_ratio`**: mean(a)/sd(a), times √periods. **`active_return_pct`**: mean(a), times `periods`. **`up_capture_pct`/`down_capture_pct`**: Morningstar's definition on the periods where r_b > 0 (or < 0): the strategy's geometric mean return over those periods, divided by the benchmark's, times 100. Periods where r_b = 0 count in neither. **The benchmark's own `stats()` on the overlap:** `benchmark_sharpe` (with `_lo`/`_hi`), `benchmark_return_pct`, `benchmark_max_drawdown_pct`. **The overlap itself:** `benchmark_periods`, `benchmark_first`, `benchmark_last`, `benchmark_name`. Keys are flat, so a sweep's table can take them as columns later (phase 4). | **The information ratio on residual returns (α/σ_ε, Grinold–Kahn's "appraisal ratio"):** this pairs with alpha, not with tracking error. The issue asks for the IR and the TE together, and the active-return IR is what most tools report under that name. Alpha's own interval (D6) already answers the residual question: α/se(α) is the appraisal ratio times √n. **Capture as a ratio of arithmetic means:** this isn't the published definition readers will compare against. **Sortino, Calmar, Omega and others:** out of scope (§11). One `stats()` row should stay readable. |
| D6 | Intervals | **The same convention as `stats()`: IID returns, ±1.96 standard errors, annualised.** **Information ratio: Lo's interval**, IR ± 1.96 · √((1 + IR²/2)/n), with IR per period and n periods, then annualised (`information_ratio_lo`/`_hi`). **Beta and alpha: OLS standard errors**, se(β) = s/√Sxx and se(α) = s · √(1/n + m_b²/Sxx), where s² is the residual variance over n − 2 (`beta_lo`/`_hi`, `alpha_pct_lo`/`_hi`). **Capture: no interval.** No closed form exists, and the report says so. All intervals need n ≥ 3 periods. Below that they are NaN. A zero denominator (a constant active return, a flat benchmark) gives NaN, as `stats()` does for a zero spread. | **Newey–West (HAC) errors:** more honest for autocorrelated returns, but then the IR's interval would follow a different rule from the Sharpe's on the same row, and Lo's interval is what the issue asks for. Kept for later as `hac=True` (§11), together with a HAC Sharpe interval, so that both change together. **Student-t quantiles:** `stats()` uses 1.96, and the samples here are hundreds of periods. **Bootstrap for capture:** costs a resampling loop per call. Out of scope. |
| D7 | Risk-free rate | **`rf=0.0` by default**, as today's Sharpe has none. `rf=` takes an annual rate (a float) or a series of annual rates (sampled as of each period, like the benchmark), converted to per period as rf/`periods`. It affects only `alpha_pct` and its interval. Beta, TE, IR and capture are unchanged by rf in excess form, or defined on raw returns (capture). The report prints the rf used. | **Always subtract a rate:** that changes the meaning of every Sharpe already published. **No `rf` at all:** with rf = 0, alpha absorbs (1 − β) · rf. At β = 0.3 and a 4% rate that is 2.8 points a year credited to the strategy for holding cash, which a reader should be able to remove. |
| D8 | Tables by year and by month | **`res.by_year(benchmark=None, periods=, freq=)`** returns a DataFrame indexed by calendar year (in the strategy's time zone) with: `return_pct` (the year's last equity over the previous year's, and over `capital` for the first year, so the years compound to `stats()`'s `return_pct`), `sharpe`, `sharpe_lo`, `sharpe_hi`, `max_drawdown_pct` (within the year, from the year's opening value), `trades` (closed in the year, by exit time), `periods`, and `partial` (the sample starts or ends inside the year). With a benchmark, it adds three columns, all on D3's common periods P so that both sides are measured over the same instants: `compared_pct` (the strategy's return over the year on P), `benchmark_pct` (the benchmark's), and `excess_pct` = `compared_pct` − `benchmark_pct`. `return_pct` stays on the strategy's own grid. The two differ only when the calendars differ, and W0941 has then already said so. **`res.by_month(...)`** returns the same columns indexed by (year, month). `.unstack()` gives the familiar year × month grid, which the report draws. After a ruin, rows stop at the ruin's year, which shows −100% (§3.4). | **A year × month grid as the only form:** it can't hold the benchmark, the Sharpe or `partial` without a second table. The long form holds everything, and one `unstack` gives the grid. **Rolling 12-month windows:** they overlap and their intervals mean little. A calendar table is what readers compare. **Geometric excess (1 + r_p)/(1 + r_b) − 1:** less readable, and a year's arithmetic difference is what a reader checks by eye. |
| D9 | The report's format | **One self-contained static HTML file: inline SVG drawn by Weir, inline CSS, no JavaScript, no network.** It makes no requests (no CDN, fonts or images) and opens offline in any browser. It can be attached to a PR, and `git diff` shows what changed. **The same inputs give the same bytes**: no timestamp unless the caller passes `generated=`, and numbers are formatted with fixed rules. Charts are drawn on `stats()`'s grid, so the picture and the table agree: the drawdown chart's lowest point is `max_drawdown_pct`. When the grid has more points than the chart has pixel columns, each column keeps the minimum of the grid points it covers, so the worst period survives downsampling. Drawdowns between grid points (inside a day, on a daily grid) can be deeper. A note under the chart says so, and gives the bar-level figure beside it (§9.3). `Report` has `.html`, `.save(path)` and `_repr_html_` (it shows inline in a notebook). It needs pandas, as `stats()` already does, and nothing more. | **A Matplotlib figure:** Matplotlib is not a dependency (`pyproject.toml` lists only numpy, with pandas as an extra), and it is a large one. Its output changes with its version and the installed fonts, so a golden-file test would be fragile. Its tables are images that can't be copied or searched. A `to_figure()` export can come later if wanted (§11). **Plotly or another JS chart library:** a network fetch or a megabyte inlined, for zoom that the user didn't ask for. **Markdown:** no charts. |
| D10 | What the report contains | In order: (1) **header**: strategy name, data range, `periods`/`freq`, Weir version, the program's fingerprint (`snapshot.fingerprint` of `res.strategy.program_text()`, which is the same on both engines and in live; omitted when there is no IR text, as for 0018's phase-1 timeframes), its parameters, the benchmark and whether it includes dividends, and rf. **No engine name:** a `Result` doesn't record which engine made it, and the page must be the same bytes from either (§6.5); (2) **summary**: strategy and benchmark side by side: Sharpe with its interval, return, CAGR and volatility (§3.4), max drawdown, and `ruined`; (3) **relative statistics**: D5 with D6's intervals; (4) **equity**: the strategy and the benchmark rebased to `capital`, log scale; (5) **drawdown**: both, underwater; (6) **monthly returns**: the year × month grid with a year column, and the benchmark's year beneath each year; (7) **by year**: D8's table; (8) **trades**: count, win rate, profit factor, average and median P&L, average holding time, and the exit reasons, over the trades closed up to the ruin when there is one (§3.4); (9) **warnings**: every Weir warning raised while computing the page (W0910, W0940, W0941, W0908 and so on), with its text; (10) **the sweep** (D11), if given; (11) **sleeves** (D12), for a panel. Each chart has its numbers in a table nearby, so nothing is shown only as a picture. | **Rolling Sharpe or beta charts:** deferred (§11). They are easy to add, but every window choice invites reading noise. **A trade list:** thousands of rows. The trades table is a summary, and `res.trades` has the list. |
| D11 | The sweep's statistics on the page | **`weir.report(res, sweep=sw, setting=i, **report_kwargs)`** adds a section from `sw.report(**report_kwargs)` (train/test windows, control runs, and so on), shown as-is: N, programs, N_eff, the setting's percentile, DSR, `dsr_eff`, `p_max`, PBO, walk-forward's out-of-sample Sharpe and switching cost, the control's percentile, and the `notes`. It adds a histogram of the settings' Sharpe ratios with this setting and the reference marked. When walk-forward ran, it adds the out-of-sample equity on the equity chart. A banner says whether `setting` is the `reference` (fixed before the sweep) or was selected among N. A result whose strategy carries `_selected_among` (from `sw.program(i)`), reported without `sweep=`, gets the banner "selected among N settings; pass `sweep=` to show the overfitting statistics". | **Recompute the statistics in the report:** 0017's code is the one implementation, and the report only formats it. **`SweepResult.report_page(i)`:** that would edit `sweep.py`, which other work is changing now. It can be added as a one-line convenience after phase 3 (§8). |
| D12 | Panels and portfolios | **Everything is computed on the account:** `PanelResult.stats(benchmark=)` and `PortfolioResult.stats(benchmark=)` use `self.equity`, as `stats()` does today. `res[name].stats(benchmark=)` gives one sleeve against the benchmark, since a sleeve is a `Result`. **The panel report adds a sleeves table:** each instrument's trades, P&L, return on its sleeve, Sharpe, `ruined`, and beta to the benchmark when one is given. It shows the 10 best and 10 worst by P&L, with the full table in a `<details>` element (no JavaScript). **The portfolio report** adds average turnover from `res.turnover`. A panel or portfolio result is also a valid benchmark (D1), which is what crypto-universe's buy-and-hold-each-coin already is. | **A per-sleeve benchmark (each coin against holding that coin):** useful, but it needs each instrument's price, which a result doesn't keep. It can be done today with `res[name].stats(benchmark=close_of[name])`. A helper is out of scope (§11). **Aggregating sleeve-level alphas into an account alpha:** not equal to the account's alpha unless the weights are constant. The account is the one honest number. |
| D13 | Where the code goes, and compatibility | **Two new modules:** `python/weir/relative.py` (alignment, D5–D8) and `python/weir/_report.py` (D9–D12). The page's module is private because `weir.report` is the function: a submodule `weir/report.py` would rebind the package attribute `weir.report` to the module the first time anything imported it, and hide the function. **Methods are added** in `orders.py` (`Result`, `PanelResult`: the `benchmark=`/`rf=` arguments, `by_year`, `by_month`, `report`) and `portfolio.py` (`PortfolioResult`, the same). `__init__.py` exports `report`, `Returns` and, in phase 4, `total_return`. **`research.py` is not changed:** the new code calls `research.stats` and reads its `ruined`, so the shadow run's hash is unaffected. **Today's `stats()` dict is unchanged** when `benchmark=` is absent: same keys, same values, same order, so 0017's sweep equality tests keep passing. **No IR, engine, Rust or FFI change.** The warning codes **W0940–W0941** go in `diagnostics.py` with `EXPLANATIONS` entries, like W0910. | **A public `weir/report.py`:** the attribute clash above, which depends on import order. **Put the relative statistics in `research.py` next to `stats()`:** that would change a file the shadow run hashes, for no gain. **Make `stats()` always return the benchmark keys (NaN without a benchmark):** that changes every sweep table and every equality test for nothing. |
| D14 | Tests | **Hand-computed values first** (§6.1): a six-period case worked out in exact fractions, with every D5 statistic and D6 interval written in the test as a literal. Then **identities** (§6.2), **alignment and ruin cases** (§6.3), **planted bugs that the hand case must catch** (§6.4), **both engines** (§6.5), and **the report as a golden file** (§6.6). | **Compare against another library only** (empyrical, quantstats): they differ among themselves on capture, annualisation and ddof. A literal hand value says what Weir means. |
| D15 | Validation | **The case studies' hand-written benchmarks move to `benchmark=`** (phase 3): crypto-intraday's `btc_buy_and_hold`, crypto-momentum's BTC `hold_portfolio` result, and crypto-universe's `buy_and_hold_panel` and `btc_buy_and_hold`. Each study writes a `report.html` next to `results.txt`, and its README links it. The numbers they print today (Sharpe, return, drawdown) must come out the same through the new path, to 1e-12. **bull-flag is not touched**, because the shadow run hashes it. The tradingview-strategies sweeps get one report with `sweep=` for UT Bot's published setting. | **New case studies for this feature:** the existing ones already need it, and they are where a wrong number would show. |

## 3. Semantics

### 3.1 Alignment, exactly (D3)

Let `E` be the strategy's equity (`res.equity`, cut at `ruined` if there is one, with 0 at the ruin bar), and `B` the benchmark's values.

1. **As of.** `E_B(t)` = the last value of `E` at a timestamp ≤ t, for each timestamp t of `B`. A benchmark print before the strategy's first bar has no `E_B` and is dropped.
2. **Grid.** With a `DatetimeIndex` and `freq`, `E_B` and `B` are each resampled to `freq` with `.last()`. Without one, the labels must match exactly, and `E_B` is `E` at `B`'s labels.
3. **Common periods.** P = the periods where both resampled series are finite. A period with a strategy value but no benchmark print is not in P, so its move lands in the next period of P. Returns are `pct_change` over P.
4. **Overlap.** If `B`'s first print falls after `E`'s first period, or its last before `E`'s last, the periods outside it are dropped and **W0940** says so, for example: "the benchmark covers 2021-03-01 to 2026-10-31; the strategy's 2020-01-01 to 2021-02-26 (292 periods) is not compared". Inside the overlap, periods of `stats()`'s grid not in P raise **W0941**, for example: "the benchmark has no print in 818 of 2,860 periods (another calendar?); each was merged into the next print, so the relative statistics use 2,042 periods".
5. **`stats()` is not resampled again.** Its own Sharpe and drawdown stay on its own grid. Only the relative keys and the `benchmark_*` keys use P. The report prints both period counts when they differ.

This alignment never uses a strategy value from after a benchmark print. Evaluation code may look ahead (`research.py`'s own docstring says so), but this alignment has no reason to. A planted bug that does is caught (§6.4).

**Bar stamps.** The as-of join uses the timestamps as given. If one series stamps a bar at its open and the other at its close, they are a bar apart, and Weir can't tell. The docstring says so, and the report prints both series' first and last timestamps so that a mismatch is visible. Design 0023 D3 defines a row's end through `bar=`. When results carry that (they don't today), the join can use row ends (§11).

### 3.2 The statistics (D5, D6, D7)

With n = |P| − 1 returns r_p, r_b, per-period risk-free rate f = rf/`periods`, x = r_b − f, y = r_p − f, m_x = mean(x), Sxx = Σ(x − m_x)², Sxy = Σ(x − m_x)(y − m_y):

| Key | Definition |
|---|---|
| `beta` | Sxy / Sxx |
| `alpha_pct` | (m_y − β · m_x) · `periods` · 100 |
| `beta_lo`, `beta_hi` | β ∓ 1.96 · s / √Sxx, with s² = Σ e² / (n − 2), e = y − α − βx |
| `alpha_pct_lo`, `alpha_pct_hi` | alpha ∓ 1.96 · s · √(1/n + m_x²/Sxx) · `periods` · 100 |
| `correlation` | Sxy / √(Sxx · Syy) |
| `active_return_pct` | mean(a) · `periods` · 100, with a = r_p − r_b |
| `tracking_error_pct` | sd(a, ddof=1) · √`periods` · 100 |
| `information_ratio` | mean(a) / sd(a) · √`periods` |
| `information_ratio_lo`, `_hi` | (IR₁ ∓ 1.96 · √((1 + IR₁²/2)/n)) · √`periods`, IR₁ per period |
| `up_capture_pct` | (Π(1 + r_p)^(1/k) − 1) / (Π(1 + r_b)^(1/k) − 1) · 100 over the k periods with r_b > 0 |
| `down_capture_pct` | the same over the periods with r_b < 0 |
| `benchmark_sharpe` (`_lo`, `_hi`), `benchmark_return_pct`, `benchmark_max_drawdown_pct` | `research.stats` on the benchmark's values over P, with capital = its first value in P |
| `benchmark_periods`, `benchmark_first`, `benchmark_last`, `benchmark_name` | n, the first and last periods of P, and D1's name |

A capture with k = 0, or with a benchmark geometric mean of exactly 0, is NaN. A capture above 100 on the downside means the strategy lost more than the benchmark in down periods. The report says so beside the number, because the sign convention trips readers up.

### 3.3 The year and month tables (D8)

On `stats()`'s grid (the strategy's own, not P), in the strategy's time zone:

- A year's `return_pct` = V_end / V_open − 1, where V_open is the previous year's last value, or `capital` for the first year. For an account that is never ruined, Π(1 + r_y) = final / capital, the same identity `return_pct` satisfies. A ruined account has no such identity: its rows stop at −100%, while `return_pct` (true final equity against capital) can be −300% (§3.4). Months are the same.
- `max_drawdown_pct` within a year runs over V_open followed by the year's values, with a running maximum that starts at V_open. A year that opens underwater shows only its own further drop. The full-sample drawdown is in the summary.
- `sharpe` and its interval use the year's returns, with V_open as the starting value. A year with fewer than 2 returns gets NaN.
- With a benchmark, `compared_pct` and `benchmark_pct` both use P restricted to the year: each side's V_open is its own last value in P before the year (for the first year in P, its first value in P), and `excess_pct` = `compared_pct` − `benchmark_pct`. A year outside the overlap has NaN in all three.
- `partial` is true when the sample's first or last bar falls inside the year (or month), rather than covering it from its first to its last period.
- **Ruin:** the ruin's year shows −100% and its drawdown −100%. Later rows are omitted.

### 3.4 CAGR, volatility and ruin on the page

Let `E*` be the equity that counts: `E` cut at `ruined`, with 0 at the ruin bar (LUC-69's rule), resampled to `stats()`'s grid.

- **CAGR** = (V_last / `capital`)^(1/y) − 1, times 100, where V_last is the last value of `E*` and y = (last timestamp − first timestamp) / 365.25 days, a calendar-time year as the case studies use today. A ruined account's CAGR is −100% (V_last = 0). Without a `DatetimeIndex`, y = (number of grid periods) / `periods`. With y = 0, it is NaN. For the benchmark, the same applies over P, with its first value in P in place of `capital`.
- **Volatility** = sd(returns of `E*`, ddof=1) · √`periods` · 100: the same returns that `stats()`'s Sharpe uses, so it stops at the ruin with the −100% included. The benchmark's uses its returns over P.
- **The equity chart** (log scale) draws `E*` up to the last bar before the ruin. A log scale can't show zero, and LUC-69 says nothing after the ruin counts. The line ends there, with a marker at the ruin bar labelled "ruined at <timestamp>: equity <value>" (the true equity, which may be negative). The benchmark's line continues to its end.
- **The drawdown chart** reaches −100% at the ruin and ends there. The monthly grid and the year table stop at the ruin's month and year.
- **The trades section** counts only the trades closed at or before the ruin bar, and says how many closed after it. `stats()`'s own `trades`, `win_rate_pct` and `profit_factor` count every trade, as LUC-69 left them. The summary table prints `stats()`'s value with a note, so the two never silently disagree.
- **`return_pct`** is printed as `stats()` gives it (the true final equity), beside `ruined`.

## 4. API sketch

```python
import weir

res = strategy.backtest(data)                       # Result, PanelResult or PortfolioResult

spy = prices["SPY"]                                 # a pd.Series of closes: a price index (no dividends)
res.stats(benchmark=spy)                            # today's keys, then (illustrative values):
# {..., "beta": 0.41, "beta_lo": 0.35, "beta_hi": 0.47,
#  "alpha_pct": 3.2, "alpha_pct_lo": -1.9, "alpha_pct_hi": 8.3, "correlation": 0.55,
#  "active_return_pct": -4.1, "tracking_error_pct": 14.8,
#  "information_ratio": -0.28, "information_ratio_lo": -0.97, "information_ratio_hi": 0.41,
#  "up_capture_pct": 38.0, "down_capture_pct": 31.5,
#  "benchmark_sharpe": 0.81, "benchmark_sharpe_lo": 0.12, "benchmark_sharpe_hi": 1.50,
#  "benchmark_return_pct": 112.0, "benchmark_max_drawdown_pct": -33.9,
#  "benchmark_periods": 1763, "benchmark_first": Timestamp(...), "benchmark_last": Timestamp(...),
#  "benchmark_name": "SPY"}

res.stats(benchmark=weir.Returns(daily_returns, name="60/40"), rf=0.04)
res.stats(benchmark=hold_result)                    # another backtest: its equity
res.stats(benchmark=weir.total_return(spy_close, actions))   # phase 4: 0020's dividends compounded

res.by_year(benchmark=spy)          # DataFrame by year: return_pct, compared_pct, benchmark_pct, excess_pct, ...
res.by_month(benchmark=spy).unstack()["return_pct"]   # the year x month grid

page = weir.report(res, benchmark=spy, title="UT Bot, BTC 15m")   # a Report
page.save("report.html")                            # one file, no network
page                                                # in a notebook: shown inline

sw = weir.sweep(make, data, grid=grid, reference=ref)
weir.report(sw.result(i), benchmark=spy, sweep=sw, setting=i, train=..., test=...).save("best.html")

panel = strategy.backtest(long)                     # PanelResult: account-level, plus the sleeves table
weir.report(panel, benchmark=equal_weight_hold_result).save("panel.html")
```

Signatures:

```python
Result.stats(periods=252, freq="B", benchmark=None, rf=0.0) -> dict
Result.by_year(benchmark=None, periods=252, freq="B", rf=0.0) -> pd.DataFrame
Result.by_month(benchmark=None, periods=252, freq="B", rf=0.0) -> pd.DataFrame
Result.report(benchmark=None, **kw) -> Report     # = weir.report(self, benchmark, **kw)
# the same on PanelResult and PortfolioResult

weir.Returns(series, name=None)
weir.report(res, benchmark=None, *, periods=252, freq="B", rf=0.0, sweep=None, setting=None,
            title=None, generated=None, **sweep_report_kwargs) -> Report
Report.html: str;  Report.save(path) -> None;  Report._repr_html_() -> str
weir.total_return(close, actions, name=None) -> pd.Series    # phase 4
```

**Errors:** a benchmark of the wrong type (DataFrame, array, list); a level at or below zero, naming the timestamp and suggesting `Returns`; a `Returns` value at or below −1; no common period; a naive index against an aware one; integer labels that don't match. **Warnings:** W0940 and W0941 (§3.1), pointed at the user's call (the first frame outside the package, as W0910 is).

## 5. Implementation plan

- **`relative.py`** (about 300 lines): `Returns`; `_values(benchmark)` (D1: a series, a result's `equity`, or a compounded `Returns`, validated); `_align(E, B, freq)` (§3.1, returning both value series on P and the counts for W0940/W0941); `_relative(...)` (§3.2, numpy on two float arrays); `by_year`/`by_month` (§3.3); `_warn` (W0940/W0941 with the stack walk W0910 uses, copied rather than imported from `research.py`'s private code).
- **`orders.py`, `portfolio.py`:** each `stats()` gains `benchmark=None, rf=0.0`. It calls `research.stats` as now, returns that dict untouched when `benchmark is None`, and otherwise updates it with `relative.stats(self.equity, base["ruined"], benchmark, ...)`. Plus `by_year`, `by_month` and `report`. These are a few lines per class. They don't touch the classes' constructors or `bars`.
- **`_report.py`** (about 500 lines): a small SVG writer (polyline paths, axes with round ticks, a log scale, a per-pixel-column minimum of the grid's points for drawdowns, a ruin marker, a histogram), HTML tables from DataFrames with fixed number formats, and a stylesheet of a few dozen lines that follows `prefers-color-scheme`. Numbers are formatted with explicit format strings, never `repr`, so output doesn't depend on numpy's print options. Floats in SVG coordinates are rounded to 0.1 px.
- **`diagnostics.py`:** W0940 and W0941 explanations. **`__init__.py`:** exports.
- **Docs:** the README's `stats()` section gains a "Against a benchmark" subsection and a "Report" subsection. This doc's §12 onwards records each phase as built, as 0017 and 0018 do.

No hot-path code is touched, so the no-allocation and no-panic guarantees on the tick path are unaffected. Backtest == live holds because `LiveStrategy.warmup` returns the same `Result`, whose methods are the same.

## 6. Testing

### 6.1 The hand case (D14)

Six periods, written in the test as exact decimals; benchmark returns r_b and strategy returns r_p in percent:

| period | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| r_b | +2 | −1 | +3 | +1 | −2 | +4 |
| r_p | +3 | −2 | +4 | 0 | −1 | +5 |
| a = r_p − r_b | +1 | −1 | +1 | −1 | +1 | +1 |

The benchmark is 100 compounded by r_b (it ends at 107.0664442848), and the strategy's equity is 10,000 compounded by r_p (it ends at 10,912.42152), on six business days plus a start. `periods = 252`, rf = 0. Worked in `fractions.Fraction` (§9.1), and written in the test as literals:

- m_b = 7/600, m_p = 3/200, Sxx = 161/60000, Sxy = 63/20000. **beta = 27/23 = 1.1739130434782608.**
- alpha per period = 3/2300. **`alpha_pct` = 32.869565217391305.**
- s² = 13/115000. se(β) = 0.20525107629637648, so **`beta_lo`/`_hi` = 0.7716209339373631 / 1.576205153019159**. se(α) annualised = 124.9235683152099 points, so **`alpha_pct_lo`/`_hi` = −211.98062868042004 / 277.71975911520263** (six periods: the interval is honest about it).
- **`correlation` = 0.9439504386311461.**
- mean(a) = 1/300, var(a) = 1/9375. **`active_return_pct` = 84.0; `tracking_error_pct` = 16.39512122553536; `information_ratio` = 5.1234753829798; Lo's interval = −7.9053657013223635 / 18.152316467281963.**
- Up periods (r_b > 0): 1, 3, 4, 6. Π(1 + r_p) = 28119/25000, Π(1 + r_b) = 6897189/6250000. **`up_capture_pct` = 119.60630421942781.** Down periods: 2, 5. Π(1 + r_p) = Π(1 + r_b) = 4851/5000, so **`down_capture_pct` = 100 exactly**, although the two down periods were −1/−2 for one and −2/−1 for the other: capture compares the two sides' totals over the down periods, not period by period. Arithmetic means also give exactly 100 here (−1.5% each), so the down capture does **not** catch an arithmetic-mean bug. The up capture does: arithmetic means give 3.0/2.5 = 120, not 119.606…

Tolerance: 1e-12 relative (the floats come through `pct_change` of compounded values; the prototype's beta was off by 2.2e-16).

The year table gets its own hand case: 3 years of 4 quarterly values each, with a ruin in a fourth year's second quarter. The test checks each `return_pct` by hand, the compounding identity against `return_pct`, the within-year drawdown of a year that opens underwater, `partial` on the first and last year, and that the rows stop at the ruin's year with −100%.

### 6.2 Identities

- The benchmark is the strategy's own equity: beta 1, alpha 0, correlation 1, TE 0, IR NaN (zero spread), capture 100/100.
- r_p = 2 · r_b: beta 2, correlation 1, alpha 0.
- r_p = r_b + c: beta 1, alpha c · periods, TE 0, IR NaN, active return c · periods.
- A benchmark scaled by any positive constant, or given as `Returns` of its own `pct_change`, gives the same statistics bit for bit.
- A `Result` benchmark and its `equity` series give the same statistics.
- `stats()` without `benchmark=` equals today's `stats()` bit for bit on the existing fixtures, with keys in the same order. With `benchmark=`, the first keys are still exactly today's.
- rf moves `alpha_pct` by exactly (1 − β) · rf · 100 per year, and leaves beta, correlation, TE, IR, active return and capture unchanged. The alpha interval moves too, but not by a pure shift: se(α) depends on m_x = mean(r_b − f), so its width changes with rf. The test checks the interval against the §3.2 formula with the shifted m_x, not against a shift.

### 6.3 Alignment and ruin

- **Weekends:** a 7-day strategy against a weekday-only benchmark, on synthetic data with a known beta of 1 (§9.2): daily beta within 0.05 of 1, W0941 with the right count. The same data through a forward-fill (the planted bug) gives about 0.7.
- **Late start, early end:** W0940 with the right dates and counts. The statistics equal those computed on the truncated strategy by hand.
- **As of, never after:** a benchmark stamped one second after each strategy bar must pair with that bar's value, not the next one's. A planted `method="bfill"` fails.
- **Intraday strategy, daily benchmark:** 15-minute equity against a 16:00 New York close. The strategy is sampled at 16:00 New York, which the test checks against a hand join.
- **No `DatetimeIndex`:** matching integer labels work, and mismatched ones raise.
- **Time zones:** an aware NY benchmark against an aware UTC strategy gives the same result as both in UTC. A naive one raises.
- **Ruin:** a strategy ruined in the middle: the relative statistics equal those computed on its returns up to the ruin, with −100% there, and W0910 is raised once (by `stats()`), not twice. A benchmark at or below zero raises with its timestamp. The year table of a ruined account stops at −100% in the ruin's year, and the test checks that it is **not** expected to compound to `return_pct`. CAGR is −100%, and volatility equals the one computed from the Sharpe's own returns.
- **Too short:** 2 common periods give NaN intervals and finite point estimates where defined. 0 common periods raise.

### 6.4 Planted bugs

Each is applied in a throwaway patch during development, and the named test must fail. This is the convention of LUC-69 and 0017. The list goes into the PR:

- `ddof=0` in the tracking error (the hand case);
- capture by arithmetic means (the hand case's up capture becomes 120; the down capture stays 100, so it doesn't catch this);
- forward-filled alignment (the weekend test);
- `bfill` in the as-of join (the as-of test);
- ignoring `ruined` (the ruin test);
- alpha not annualised, or annualised by √periods (the hand case);
- Lo's interval with n + 1 instead of n (the hand case);
- the first year's return measured from its first value instead of `capital` (the year hand case);
- `excess_pct` from the strategy's own-grid return instead of `compared_pct` (the weekend test's year table);
- trades after the ruin counted in the report's trades section (the ruined golden file).

### 6.5 Both engines, and live

Every test that runs a backtest runs on the Python and the Rust engine, and the `stats(benchmark=)` dicts, the year tables and the report's bytes must be equal. One test runs `LiveStrategy.warmup` on a fixture and checks that its result's report equals the backtest's byte for byte.

### 6.6 The report

- **Golden files:** two fixed synthetic results give pages whose SHA-256 is checked in. One has a benchmark, a sweep and a panel. The other is a **ruined account** (equity crosses zero mid-sample and goes on to −300% of capital, with trades after the ruin). Its page must end the equity line at the ruin with the marker, take the drawdown to −100%, stop the monthly grid and the year table at the ruin, and count trades to the ruin only. A diff of the HTML shows what changed when it is updated on purpose.
- **Determinism:** two runs give equal bytes, and so do runs on both engines. No timestamp appears unless `generated=` is passed.
- **No network:** the page contains no `http:`, `https:` or `//` URL, no `<script>`, no `<link>`, no `@import` and no `url(`.
- **Well formed:** a check built on `html.parser` finds every opened tag closed, in order. Every `<svg>` has a `viewBox` and a `<title>`.
- **Numbers agree:** each number in the summary table equals `stats()`'s, formatted. The drawdown chart's lowest point equals `max_drawdown_pct` to 0.1 px. CAGR and volatility equal §3.4's formulas.
- **Size:** at most 1 MB for 10 years of 15-minute bars with 700 sleeves. §9.3 measured 73 KB for one account over 7 years.

## 7. Validation (D15)

Phase 3 reruns crypto-intraday, crypto-momentum and crypto-universe with `benchmark=` in place of their own buy-and-hold code. The acceptance check is that each benchmark line in their `results.txt` is unchanged (Sharpe, its interval, return and drawdown to 1e-12; CAGR, by §3.4's formula, which is the one the studies use today, to the printed digits). Then each study adds a line with beta, alpha, IR and capture, and writes `report.html`. The tradingview-strategies study gets one report for UT Bot's published setting with `sweep=`. bull-flag keeps its own code (the shadow run hashes it), and its README links nothing new.

The crypto studies' benchmarks are 7-day (BTC). The stock study (bull-flag) is the one whose benchmark would have weekends missing, and it stays unchanged. W0941 is therefore validated on synthetic data only (§6.3), until a stock study uses it.

## 8. Phases

1. **The statistics:** `relative.py`, `Returns`, `stats(benchmark=, rf=)`, `by_year`, `by_month` on all three result classes, W0940/W0941, and §6.1–§6.5. README section.
2. **The report:** `_report.py`, `weir.report`, `Result.report`, D10's sections without the sweep, the panel sleeves table, the portfolio turnover, and §6.6.
3. **The sweep section and the case studies:** D11, then D15's reruns, reports and README links.
4. **Later, each on its own if wanted:** `weir.total_return(close, actions)` on 0020's action table once 0020's phase 4 (dividends) is built; `benchmark=` columns in `weir.sweep`'s table (it would add the relative keys per setting; to be agreed with whoever owns `sweep.py` then); `SweepResult.report_page(i)` as a one-line convenience.

## 9. The prototypes (not committed)

Three throwaway scripts in a scratch directory, on pandas 3.0.5 and numpy 2.5.3.

### 9.1 The hand case

`fractions.Fraction` arithmetic gave every value in §6.1. The same returns, compounded into float equity and passed through `pct_change` and `np.cov`, reproduced beta to 2.2e-16.

### 9.2 Alignment against another calendar

A common factor f moved on every calendar day for 2019–2026. The strategy was f + independent noise of the same size (a true beta of 1, trading every day). The benchmark was f compounded, with a value on weekdays only, so a weekend's move shows up in Monday's print. Mean beta over 20 seeds:

| Grid | Forward-fill the benchmark on the strategy's grid | Strategy sampled at the benchmark's prints (D3) |
|---|---|---|
| daily (`"D"`) | 0.702 (sd 0.024) | **0.995** (sd 0.026) |
| month end (`"ME"`) | 0.930 (sd 0.118) | 0.953 (sd 0.119) |

On one seed, the weekly grid (`"W"`, bins labelled Sunday) gave 0.646 even with an inner join on the labels, because the benchmark's "Sunday" value is Friday's. The as-of step gave 0.984. Forward-filling looks harmless at monthly frequency only because a month has few weekends at its edges. Daily, it is badly wrong, and it is the default a user would write.

### 9.3 A report page

A synthetic 15-minute equity and benchmark from 2020-01-01 to 2026-10-31 (239,616 bars), drawn as SVG on a daily grid, with the drawdown kept as each pixel column's minimum over the raw bars, plus a year × month table:

- **73 KB, 0.06 s, and the same SHA-256 on a rerun.** No URL in the output.
- **The deepest drawdown** was −49.2% bar by bar and −48.5% on the daily grid. The prototype's per-pixel minimum was taken over the raw bars, so it drew −49.2%. **The design does not do that** (D9). The chart takes the minimum over the grid's points, so it shows −48.5%, which is `stats()`'s `max_drawdown_pct`. The note under the chart gives the bar-level −49.2% as text. Drawing the bar-level figure would make the chart disagree with the table beside it.

## 10. Live

Nothing changes in live trading. `LiveStrategy.warmup` returns a `Result`, so a live strategy's history can be reported and compared with a benchmark like any backtest (§6.5). Nothing here runs per tick.

## 11. Out of scope

- **HAC (Newey–West) intervals** for alpha, beta, the IR and the Sharpe together, as `hac=True` (D6).
- **Bootstrap intervals** for capture and the year table (D6).
- **More ratios:** Sortino, Calmar, Omega, Treynor, the appraisal ratio as its own key (D5).
- **Factor models** (Fama–French, momentum) and **several benchmarks at once.** Call `stats()` once per benchmark.
- **Rolling windows** (rolling Sharpe, beta, correlation) on the page (D10).
- **A per-sleeve buy-and-hold helper** for panels (D12).
- **Row-end alignment** through 0023's `bar=` when results carry it (§3.1).
- **A benchmark in another currency,** or FX-converted returns. The user converts the series first.
- **Interactive charts, PDF export, a Matplotlib `to_figure()`** (D9).
- **Performance attribution** (Brinson, by instrument, by signal).

## 12. References

- Lo, A. (2002). The statistics of Sharpe ratios. *Financial Analysts Journal* 58(4).
- Jensen, M. (1968). The performance of mutual funds in the period 1945–1964. *Journal of Finance* 23(2).
- Grinold, R. and Kahn, R. (2000). *Active Portfolio Management*, 2nd ed. McGraw-Hill. (The information ratio, residual and active.)
- Morningstar. Upside and downside capture ratio methodology.
- Newey, W. and West, K. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica* 55(3).

## 13. Owner's decisions, 11 Dec 2026

The owner accepted every recommended answer. The design is approved as written.

1. **Q1, D1, the benchmark's form: accepted as recommended.** A benchmark is a value series or a result, and returns must be wrapped in `weir.Returns(...)` rather than guessed. A plain price series raises no warning about dividends. The page and the README say it.
2. **Q2, D3, alignment: accepted as recommended.** The strategy is sampled at the benchmark's own prints, and periods the benchmark lacks merge into the next one, with W0940/W0941. No forward-fill.
3. **Q3, D5/D6, the statistics and intervals: accepted as recommended.** The information ratio is on active returns, with Lo's interval. Alpha and beta get OLS intervals. Capture follows Morningstar and has no interval. Everything is IID, like today's Sharpe, and HAC is left for later, for all of them at once.
4. **Q4, D7, the risk-free rate: accepted as recommended.** The default is 0, as in today's Sharpe, and `rf=` affects alpha only.
5. **Q5, D9, the page: accepted as recommended.** Static HTML with inline SVG, no JavaScript and no network, the same bytes on every run. Not a Matplotlib figure.
6. **Q6, D15, validation: accepted as recommended.** crypto-intraday, crypto-momentum and crypto-universe move to `benchmark=` with their printed numbers unchanged, and each gets a report. bull-flag is left alone.

## 14. Phase 1 as built

Built in LUC-125: `python/weir/relative.py` (`Returns`, the alignment, the statistics and the calendar tables), `stats(benchmark=, rf=)`, `by_year` and `by_month` on `Result`, `PanelResult` and `PortfolioResult`, the warnings W0940 to W0944 in `diagnostics.py`, `weir.Returns`, `tests/test_relative.py`, and a README section. `research.py` is unchanged. No IR, engine, Rust or FFI change. Every §6.1 literal is reproduced to 1e-12 relative, most to the last bit or two. Five reviews by the coordinator (PR #148) changed the first version; each point below that they changed says so.

The three result classes inherit one small class, `relative.Tables`, which holds `by_year` and `by_month`. It is also how D1 recognises a result given as a benchmark. Each class's `stats()` gained two arguments and one line: it passes `research.stats`'s dict through `relative.extend`, which returns the dict untouched when there is no benchmark.

### The alignment, as built (a change to D3)

D3 samples the strategy at the benchmark's prints, resamples both to `freq`, and keeps the periods where both have a value. Two cases broke that. Where the strategy has no bar of its own in a period (a weekday strategy against bitcoin, or two exchanges with different holidays), it was filled forward with zero returns, and a true beta of 1 read 0.72 with no warning. Where the benchmark prints at a different time of day (New York against the Nikkei, or Tokyo against SPY), its prints fell in other calendar periods than the strategy's bars. As built:

1. **Each print is paired with the strategy as of that print**, its last bar at or before it, never a later one (unchanged).
2. **A print counts only if the strategy has a new bar since the previous print.** Of several prints that see the same strategy bar, the first, the nearest to the bar, is kept. The others are merged into the next pair that counts, on both sides.
3. **Each pair is filed under the strategy's period of the bar it was sampled from**, on `stats()`'s grid: so a New York close at 06:00 the next morning in Tokyo is filed under the Tokyo strategy's day, and bitcoin's Saturday print under the stock's Friday. When a period holds several pairs (an intraday strategy against an intraday benchmark), its last is kept. P's labels are therefore the strategy's own periods.
4. **Without `freq`** (each bar or print is its own period), the pairs keep their prints' labels.

So under the default `freq="B"`, a weekday strategy against bitcoin compares Friday with Friday and puts bitcoin's weekend in Monday's return, where the stock's weekend move is (beta 1 on true-beta-1 data, tested with `"B"` and `"D"`). New York against the Nikkei and Tokyo against SPY compare every day, under `"B"` and `"D"`, with no W0941 or W0942 (tested). Pairing doesn't make two markets that close at different hours share a day's move. The review measured a daily beta of 0.43 for New York against the Nikkei and 0.57 for Tokyo against SPY, where the true beta was 1, and 0.68 and 0.89 weekly. The README says so, and no warning fires. An exchange-hours strategy against daily closes stamped at midnight compares, and W0943 says the closes are a day off (tested).

### Annualising merged periods (a change to D5)

D5 annualises by `periods`. A merged return spans more than one period, so there are fewer returns per year, and annualising by `periods` overstated alpha and the active return by the ratio (1.40 for a weekday strategy against bitcoin with `freq="D"`), and the tracking error, the information ratio and the benchmark's Sharpe ratio by its square root. As built, each return's **span** is the number of periods of `stats()`'s grid it covers (with `freq`, the grid's periods from the previous pair's to its own; without `freq`, the strategy's bars, the unit `periods=` counts there), at least 1. The relative statistics and the benchmark's own `stats()` are annualised by `periods` × (returns) / (sum of spans). A merged return's risk-free rate is the rate for its whole span: span × rf / `periods`. With nothing merged, every span is 1 and the numbers are those of D5 exactly. `stats()`'s own keys are unaffected. The same moves give the same alpha whatever the two calendars: a strategy that is the benchmark plus 0.02% a calendar day shows 7.30% a year with `freq="D"` against a 7-day benchmark, a weekday one, or a weekday strategy against either (tested). *(Review 3: the second version counted the periods either series had, which left out grid days neither had, and overstated alpha by 1.40 for two weekday series under `"D"`.)*

### What else the design left open

1. **Time zones.** The benchmark is converted to the strategy's time zone, not to UTC. The as-of join compares instants, so the zone doesn't matter there, but the periods do: `stats()` resamples in the strategy's own zone, and P is on that grid. A UTC strategy against a New York benchmark gives the same result as both in UTC (tested).
2. **Where P ends.** A print after the strategy's last bar counts only within the period after the strategy's last period (its last bar's close, say). A benchmark that runs on for months would otherwise compare itself with a strategy that has stopped. A ruin is counted at the first benchmark print at or after the ruin bar, and filed under the ruin's period. For example, a strategy ruined at 20:00 against 16:00 closes shows its −100% from the next day's print, filed under the ruin's day (tested). Integer labels behave the same: a ruin between two benchmark labels counts at the next one (tested). If the benchmark has no print at or after the ruin, the ruin is not in the relative statistics, and no warning beyond W0910 says so. Without a ruin, a print after the strategy's last bar stands in for its last period only when that period has no pair of its own: an hourly strategy against a benchmark fixed daily at 12:00 that runs on keeps the last day's own 12:00 print (tested). *(Changed by the first, second and fourth reviews.)*
3. **W0940's leading stretch** is the strategy's periods before P's first label. Without `freq`, it is the periods before the bar P's first print was sampled from.
4. **`freq=None` with timestamps.** Each print is a period. W0941's count is the difference between the strategy's bars and the common periods in the overlap, which is exact only when the benchmark prints at most once per bar.
5. **The benchmark's index** must be increasing with no repeated label (a `ValueError` otherwise). NaN prints are dropped: a NaN is no print.
6. **`Returns`.** Leading NaNs (`pct_change`'s first row) are the start, at 1. A NaN after the first return, or a return at or below −1, is refused. When the series has no leading NaN, its first return has no earlier print to start from, so it is not compared, and **W0944** says so when the `Returns` is made. *(Review 1.)*
7. **"Bit for bit" for a scaled benchmark (§6.2)** holds for a power of two only, because float division is not scale-invariant. Any other positive constant, and `Returns` of the benchmark's own `pct_change`, agree to 1e-12 (tested).
8. **`rf=`.** Passing `rf=` without `benchmark=` raises, since it changes nothing else. Anything other than a number or a pandas Series raises a `TypeError` that names the two accepted forms. A series of rates is taken as of the print that opens each return, the rate known when it starts. Alpha falls by (1 − β) · rf when rf rises: with rf = 0, alpha credits the strategy with (1 − β) · rf for holding cash (D7). *(Review 1: the first version took the rate at the period's end, a lookahead.)*
9. **`by_year` and `by_month` take no `rf=`**, unlike §4's sketch: none of D8's columns depends on it.
10. **Trades in the ruin's year or month** count only those closed at or before the ruin bar, as the report's trades section will (§3.4). Rows after the ruin don't exist.
11. **`partial`.** The first row is partial when the sample starts after its unit does, and the last row when the sample ends before its unit does. How that is measured depends on the data's density, read from the median gap between consecutive bars' dates.
    - **Daily or denser data** (median gap under 7 days) counts the unit's trading days before the sample's first bar and after its last, whole, by date.
      - *Trading days* are the days of the week with at least half as many bar dates as the busiest day of the week. That gives weekdays for stocks, Sunday to Friday for FX and CME futures, and every day for crypto. A stray Saturday bar doesn't make Saturday one, and a long gap in the data, which thins every weekday alike, doesn't unmake one.
      - *The threshold.* A row is partial when the missing trading days reach the data's typical spacing (its median gap between dates, in trading days, at least 1). It is at least 2 when the trading days aren't all seven days of the week: without an exchange calendar, one missing day can't be told from a holiday.
    - **Sparser data** asks whether a bar one median gap before the first bar, or after the last, would still fall inside the unit. If it would, the row is partial.
      - *Monthly or sparser data* (median gap of 28 days or more) is counted in whole months, with the gap rounded to whole months (1 for monthly, 3 for quarterly). So bars dated at each period's start (pandas `MS`, `BMS`, `QS`, Yahoo's monthly bars) and bars dated at its end (`ME`, `BME`, `QE`) both work, whatever the months' lengths.
      - *Weekly data* (7 to 27 days) is counted in calendar days, with the same `>=` rule as daily data, so the two agree at the 7-day boundary: bars every 6, 7 or 8 days that start one gap after 1 January are all partial, and those that start on 1 January are all whole.
      - A year of month-start or month-end business days is whole, and so is one of Friday bars from 7 January. A year missing its first or last month, quarter or week is partial, however the bars are dated.
    - A sample of one bar is partial.

    Tested:
    - a month-long halt doesn't hide a partial first month, and a gap of six or seven months leaves a whole year whole;
    - intraday bars from 4 January 2023 (3 January missing, 2 January a holiday) are partial;
    - weekdays of 2021 from Monday 4 January (1 January a Friday holiday) are not;
    - a year of exchange days from 3 January 2023 is not, with or without one stray Saturday bar;
    - a month from the 15th is;
    - every day of 2022 is whole from 1 January and partial from 2 January;
    - hourly FX bars from Sunday 17:00 to Friday 16:00 New York, through 2022, are whole by year and in January and December;
    - month-end business days for 2019–2023 are whole, and a year of them starting in February or ending in November is partial;
    - Friday bars from 14 January are partial;
    - start-dated data: month-start business days for 2021 and for 2022 are whole; quarter starts for 2019–2022 are whole, and from 1 April 2019 the first year is partial; month starts from February 2019 make 2019 partial; Monday weeks of 2024 from 8 January (crypto, first week missing) are partial; a by-month table of month starts from February 2022 has a whole December;
    - bars every 6, 7 and 8 days are partial when they start one gap after 1 January, and whole when they start on 1 January.

    The limit: a single missing trading day next to a weekend or a holiday reads as a holiday. So intraday bars from 4 January 2022, with only 3 January missing, are not partial. *(Changed by all four reviews: first calendar periods of `freq`, then the sample's widest gap, then weekdays fixed in advance, which misread FX's Sunday sessions, then a share of the weeks spanned, which a long gap in the data broke, and a count in calendar days for monthly data that missed month-end business days by a day, then that count's fit to end-dated data only, which misread start-dated months and quarters.)*
12. **The tables need timestamps:** `by_year()` on equity without a `DatetimeIndex` raises a `TypeError`.
13. **Too few periods.** No common period raises. With fewer than 3 common returns, every relative statistic is NaN, the point estimates included. The benchmark's own `stats()` keys are still given. *(Review 1.)*
14. **The ruin in the tables.** `by_year` and `by_month` find the ruin with LUC-69's rule (the first bar at or below zero) rather than running all of `stats()`. The same helper in `relative.py` also cuts the equity for `stats(benchmark=)`, from `stats()`'s own `ruined`. `research.py` holds the rule too, and can't be changed because the live shadow run hashes it. The tables raise no W0910: the row of −100% shows the ruin. *(Review 1.)*
15. **W0941 counts the strategy's own periods** (those where it has a bar) that no pair is filed under, and says so in those words. `stats()`'s grid fills exchange holidays forward, and counting those filled periods made a stock strategy against an index on the same calendar warn (11 of 282 periods in the review's example). Now it warns nothing (tested). *(Review 1.)*
16. **W0942** counts the benchmark's periods none of whose prints is in the comparison, between the first pair and the last; prints before the first pair are merged into nothing and not counted. Its message says what happened: each such print shared the strategy's bar, or its period, with another print that was used. The first wording, "the strategy has no bar of its own", was untrue when a print came just before the strategy's first bar of the day and was paired with the day before (an intraday strategy whose data starts at 13:00 one day, against a benchmark fixed at 12:00); W0941's "the benchmark has no print" was untrue there too. Both are reworded and tested on that case, and both agree in number ("1 of 60 periods has"). *(All four reviews.)*
17. **W0943** warns when every benchmark print is at midnight and the strategy has bars later in the day. Daily closes stamped with their date are then compared with the strategy's value at the start of the day, so they are a day off, and beta reads near zero. *(Review 1.)*
18. **Rounding is not a spread.** A sum of squares of deviations, for the benchmark's excess returns, the strategy's, or the active returns, counts as zero when it is smaller than (10⁻⁹ times the returns' root mean square)² times n. Beta and correlation are then NaN, and the information ratio is NaN with a tracking error of 0. The covariance is not floored on its own: it keeps its sign, and is zero only when one of the two spreads is. A cash-like benchmark gives NaN beta and correlation; a benchmark that is the equity times 3, and r_p = r_b + c, give a NaN information ratio. All three are tested. So are a short strategy's negative beta, and 200 random cases, about half of them with a negative beta, against an independent least-squares computation in numpy. *(Review 1 asked for the floor. Review 2 found that the first floor zeroed every negative covariance.)*
19. **Rows are cut at the bars' own timestamps.** Each row is built from the bars stamped in its year or month, resampled to `freq` within it for the Sharpe ratio and the drawdown. Each row's Sharpe ratio, interval, return and drawdown come from `research.stats` on the row's own values. The benchmark columns place each pair by the instant of its print. *(Review 1: the first version cut `stats()`'s grid, where `freq="B"` puts Saturday and Sunday into Friday's bin, so a jump on Saturday 1 January showed in the previous year.)*

### 14.1 Planted bugs (§6.4)

Each was applied as a throwaway patch to the code as it now stands, and the named test failed:

| Planted bug | Failing test |
|---|---|
| `ddof=0` in the tracking error | `HandCase.test_every_statistic` |
| capture by arithmetic means | `HandCase.test_every_statistic` (up capture 120) |
| the benchmark forward-filled onto the strategy's bars | `Alignment.test_weekends_merge_into_monday` |
| a pair kept where the strategy has no new bar | `Calendars.test_a_weekday_strategy_against_a_daily_benchmark` |
| `bfill` in the as-of join | `Alignment.test_as_of_never_after` |
| `ruined` ignored | `Ruin.test_counts_up_to_the_ruin` |
| alpha not annualised, or annualised by √periods | `HandCase.test_every_statistic` |
| Lo's interval with n + 1 | `HandCase.test_every_statistic` |
| the first year measured from its first value, not `capital` | `YearTable.test_by_hand` |
| `excess_pct` from the strategy's own-grid return | `Alignment.test_the_year_table_compares_on_common_periods` |
| rf taken at the period's end | `RiskFree.test_the_rate_known_when_the_period_starts` |
| no rounding floor | `Rounding.test_a_cash_like_benchmark_has_no_beta` |
| the floor applied to the signed covariance | `Rounding.test_a_short_has_a_negative_beta`, `Rounding.test_against_numpy` |
| rows cut on `stats()`'s grid | `Calendars.test_weekend_moves_land_in_their_own_year_and_month` |
| pairs filed under the print's period | `Calendars.test_a_benchmark_from_another_time_zone` |
| merged returns annualised by `periods` | `Calendars.test_merged_periods_are_annualised_by_the_returns_compared` |
| a merged return given one period's rf | `Calendars.test_merged_periods_are_annualised_by_the_returns_compared` |
| spans counted in either series' periods, not the grid's | `Annualisation.test_alpha_is_the_same_against_any_calendar` |
| trading days fixed as weekdays, or every day when any weekend bar is seen | `Partial.test_partial_on_a_sunday_session`, `Partial.test_partial_with_a_stray_weekend_bar` |
| trading days as a share of the weeks spanned | `Partial.test_a_long_gap_in_the_data` |
| monthly and weekly data counted like daily data | `Partial.test_monthly_and_weekly_bars` |
| sparse data measured from the unit's start and end in days (end-dated only) | `Partial.test_bars_dated_at_the_start_of_each_period`, `Partial.test_the_rule_is_the_same_either_side_of_a_week` |
| a print after the strategy's end replacing its last period's own | `Warnings.test_a_benchmark_that_runs_past_the_strategy` |

The last item of §6.4 (trades after a ruin in the report's trades section) belongs to phase 2.
