# Design: parameter sweeps and overfitting statistics

Status: **approved** (LUC-58, 5 December 2026), D1–D16 as proposed. **Phase 1 built** (LUC-62): the statistics of §4.2–§4.5 in `weir.research`; see [§12](#12-phase-1-as-built). **Phase 2 built** (LUC-68): `weir.sweep` and `SweepResult`; see [§13](#13-phase-2-as-built). **Phase 3 built** (LUC-76): walk-forward switching costs from holdings, the best-vs-best random-entry control and W0908; see [§15](#15-phase-3-as-built). **Phase 5 built** (LUC-77): the output selection on the long entry point, and intraday panel sweeps; see [§14](#14-phase-5-as-built). **Phase 4 built** (LUC-78): the TradingView case study's five strategies swept on real data; see [§16](#16-phase-4-as-built). Phase 6 is not built. **The best-vs-best control (D12) is miscalibrated on correlated settings** (LUC-79): §17 confirms it and proposes a fix for the owner. Revised after the owner's answer on scale (thousands to tens of thousands of settings, all market types): D2 (processes), D4, D12 (sampled best-vs-best), D16 (what is kept per setting), and the estimates in §5. The measurements quoted in §5.1 and §7.2 come from throwaway scripts run on the current `main` (Rust engine, a 4-vCPU cloud VM); the scripts are described where they are used and are not committed.

## 1. Problem

Weir tests one idea honestly: rules that can't read the future (W0101 and friends), universes that keep their dead instruments (0004 D4), the order rules a live broker will follow (0014), Sharpe ratios with Lo's (2002) confidence interval, and a random-entry control (`weir.research.random_entry_control`). Every case study reports those.

But nobody tests one setting. ATR Trend's 100-bar EMA and 3-ATR band, UT Bot's key value 1 and ATR period 10, TASC's 1% limit and 0.5% break-even: each published default is the survivor of someone's search, and the next user will run their own. **The best of many backtests is biased upward**, and none of Weir's controls knows how many were run. A 95% interval that excludes zero after 390 settings were tried means much less than it says (§7.2 shows one on a random walk).

Two things are missing:

- **Sweeps:** many parameter settings of a signal, strategy or portfolio, run in one call, on both engines, fast enough for a grid of hundreds over a panel, with every setting's result bit for bit what that setting gives alone.
- **Overfitting statistics** reported next to the existing controls: walk-forward testing, the deflated Sharpe ratio (Bailey and López de Prado 2014), the probability of backtest overfitting by combinatorially symmetric cross-validation (Bailey, Borwein, López de Prado and Zhu 2017), and the effective number of independent trials when settings are correlated.

**Scale.** The owner's searches are large random searches of **thousands to tens of thousands of settings**, on crypto, stocks, futures and FX. So the sizes this design is built and measured for are 5,000 settings × 200 instruments × 10 years of daily bars, 2,000 settings × one instrument × several years of 15-minute bars, and 20,000 settings for the statistics. At that count, nothing proportional to settings × bars may be held in memory, the per-setting overhead around the engine matters more than the engine, and every statistic must cost seconds, not hours.

**Goal:** both, with every guarantee kept and tested: **Rust == Python**, **backtest == live bit for bit** for every setting, **no lookahead** (including in walk-forward selection), **no allocation or panic on the tick path** (0006 D6), and **old saved programs keep their exact outputs** (0006 D2).

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | What is a parameter? | **An argument of a factory function.** `make(**setting)` returns a `@signal`, `@strategy` or `@portfolio`; the sweep calls it once per setting, and each setting compiles to its own ordinary program, the exact program that setting would be deployed as. Anything Python can vary is a parameter: a multiplier, a window length, a choice between two indicators, `when_in_position`, the sizing, the costs. Parameters that change the program's structure need no special handling, because no two settings are assumed to share a structure. Compiling costs 2.0 ms per setting (UT Bot, measured: 500 settings in 1.0 s), under 1% of running them. The case studies already build strategies this way (`atr_trend_strategy(slip=, comm=)`, `ut_bot_panel(n, comm_pct=)`). | (a) **A `Param` input, a per-lane constant.** It reaches only values used in arithmetic: a window length is a kernel's buffer size and an `ema` span a kernel parameter, so both would need per-lane kernel configuration, and decorator arguments (`Costs`, `percent_of_equity`, `when_in_position`) can't be inputs at all. It needs a new input kind and IR, and what it buys, work shared between settings, is small (D2). (b) **Marking sweepable literals** (`param("key", 1.0)`): the same reach problem, plus a change to the user's code to optimise something §5.1 measures as cheap. |
| D2 | How does a sweep run? | **Settings are an outer axis, run by worker processes.** Each distinct program runs through the existing batch entry points (the blocked single-instrument schedule, or the panel schedule), on input columns laid out once per worker process and shared by every setting it runs (with `fork`, the parent's layout is shared copy-on-write). Each setting's outputs are reduced at once to its per-period returns, its trade P&L and its `stats()` row, then dropped (D16). Settings that compile to the same program (the same fingerprint, 0006 §5.1) run once. **Processes, not threads:** measured on 200 settings × 140,000 bars (§5.1), 4 processes ran 3.6× faster than one, while 4 threads were slower than 2, because the engine is only 16 ms of a 60 ms setting and the rest is Python holding the GIL. The `"threads"` option stays for the Python engine's tests and for small sweeps. | (a) **Settings as lanes of one panel** (the issue's first idea). Measured on UT Bot, 100 settings × 66,000 bars (§5.1): 5.3 s and 2.3 GB as one 100-lane panel against 0.98 s as 100 runs. The engine alone is 2.7× slower per bar (the panel schedule is not blocked in time, 0004 §9), the inputs are copied per setting, and every `cs_*` op and account would have to be partitioned by setting. (b) **A third lane axis with shared parameter-invariant nodes** (compute the ATR once, vary only the multiplier): it saves only the invariant share, 5% of UT Bot's time (the ATR) and at most a third for a strategy whose whole signal is invariant, for a new IR op, a new FFI and a new schedule to prove equal. Kept as a later phase, gated on a profile (§9, phase 6). |
| D3 | A sweep over a panel | **A setting runs the whole panel.** Instruments are lanes as today; settings stay outside them. A cross-section, a sleeve account or a portfolio's shared cash is always one setting's instruments, so `cs_*` ops, `cs_account` and `portfolio` need nothing new. | Lanes as (instrument, setting) pairs: every cross-lane op needs a `by=setting` partition with the standalone lane order inside it, and 500 settings × 200 instruments × 10 years is 252 M cells, with 12 GB of copied inputs and 34 GB of outputs. |
| D4 | Memory, and LUC-57 (sparse panels) | **Daily sweeps fit today; intraday panel sweeps wait for LUC-57.** Peak memory is the shared inputs plus one setting's outputs per worker, independent of the number of settings, plus the kept per-period returns (D16), which grow with settings × periods only (§5.2): about 1.1 GB for 5,000 settings × 200 instruments × 10 years of daily bars on 4 workers. A 15-minute panel shaped like case study 3b (240,000 timestamps × 208 coins, 15% present) needs 6.8 GB of dense outputs per setting per worker; LUC-57's long layout brings that to 1.0 GB, and an output selection (only the columns the reduction reads) to about 0.25 GB. Phases 1–4 don't depend on LUC-57; phase 5 does. | Wait for LUC-57 before any sweep: single-instrument and daily panel sweeps, the common case, don't need it. |
| D5 | API | **`weir.sweep(make, data, grid=... or settings=..., reference=...)` returns a `SweepResult`**: `table` (one row per setting: its parameters, the `stats()` columns, the trade count, its program's fingerprint and `same_as` for duplicates), `returns` (per-period returns, periods × settings), `result(i)` (setting *i* rerun alone, a full `Result` on demand), `program(i)` (to `save()` or run `live()`), `best()`, and the statistics of D7–D12 as methods. **Grid search** is a dict of lists (the Cartesian product); **random search** is `weir.research.random_settings(space, n, seed)`. `reference=` names the published setting, reported with its percentile among the settings. Signals need `score=` (a per-period performance series, e.g. `ic_series`). | `signal.sweep(grid=...)` as a method: a decorated signal has already been traced with its values, so it can't vary a window or a decorator argument without a factory anyway. Bayesian and other optimisers: out of scope (§10). |
| D6 | The performance measure | **The per-period return of each setting's equity (the account's for panels), resampled to `freq` exactly as `stats()` resamples it.** It is the input of every statistic below. `periods` and `freq` are `stats()`'s own and follow the market: `365, "D"` for crypto, `252, "B"` for stocks, `260, "B"` for 24/5 futures and FX. Each row's Sharpe and interval are `stats()`'s own numbers, labelled in the table and the README as **not adjusted for selection**. | Per-bar returns: 15-minute bars make the statistics' cost grow 96-fold for no gain, and every existing report is on daily returns. |
| D7 | The deflated Sharpe ratio | **Bailey and López de Prado (2014), as published:** the probabilistic Sharpe ratio of the best setting against the expected maximum Sharpe of N trials, with N the number of distinct return series and V the observed variance of the settings' Sharpe ratios (§4.2). It is the headline overfitting number, because it is the standard one and it errs on the safe side: on simulated settings with no edge, its rate of "significant at 95%" was 0% (independent settings), 5.5% (equicorrelated, ρ = 0.9) and 0% (correlated blocks), each at most the nominal 5% (§7.1). Reported with `dsr_eff`, the same formula at the effective number of trials (D8). | A re-derived or "improved" deflation as the headline: not citable, and the published formula's conservatism is the right default for a tool whose purpose is not to fool its user. |
| D8 | The effective number of independent trials | **N_eff is defined to be consistent with D7's formula:** the number of independent trials whose expected maximum, scaled by the observed √V, equals the expected maximum of these settings' Sharpe ratios under the null. That expectation is computed from the settings' own return correlations by Gaussian multiplier draws with a fixed seed (§4.3), so it is deterministic. Reported as a diagnostic and used for `dsr_eff`. | (a) **An eigenvalue count** (Nyholt 2004; Li and Ji 2005) **paired with the observed V:** it double-counts the correlation, because V already shrinks as settings become correlated. Measured with ρ = 0.9 (§7.1): Li–Ji gives N_eff ≈ 11 of 100, and the resulting DSR is "significant" 7.0% of the time at a nominal 5%. (b) **Clustering the trials** (López de Prado 2019, ONC): k-means with random restarts and a silhouette rule, harder to make deterministic and to test. A later option. |
| D9 | A calibrated test for "the best setting is not luck" | **Add the max-statistic p-value** from the same multiplier draws: the probability that the best of the settings' Sharpe ratios under the null reaches the observed best (White's 2000 reality check, in the Gaussian-multiplier form; Hansen 2005 and Romano and Wolf 2005 refine it). It reads correctly at its stated rate, which DSR doesn't: on no-edge settings it rejected 5.5%, 7.5% and 5.8% of the time at a nominal 5% (§7.1). The phase that builds it must get all three structures within binomial tolerance (a block multiplier for serially dependent returns, studentisation if needed). | DSR alone: it can't be read as a probability of error, only as an upper bound on one. |
| D10 | The probability of backtest overfitting | **CSCV as published** (Bailey et al. 2017): the period grid cut into S = 16 blocks, all 12,870 half/half splits, the in-sample best's relative out-of-sample rank, PBO = the share of splits where it falls at or below the median, plus the degradation slope and the probability of an out-of-sample loss (§4.4). Documented as **a measure of whether selection generalises, not a significance test**: on a random walk with a lucky path it reported 0.10 (§7.2). | PBO as a verdict on its own: a low PBO only says the in-sample winner stays near the top out of sample, which a path-wide fluke also does. |
| D11 | Walk-forward | **Anchored by default, rolling as an option, windows in calendar time on D6's period grid.** In each training window the setting with the highest Sharpe is selected (ties to the first setting in the table; settings below `min_trades` excluded). The out-of-sample series is the selected settings' own returns over their test windows, taken from their full-history runs, minus a **switching cost** wherever the selection changes: the strategy's own costs on the notional traded from the old setting's holdings to the new one's at the boundary close. By Weir's guarantees that is exactly what deploying the selected setting at the boundary, after `warmup` on the history before it, would trade. Reported: the out-of-sample `stats()` with its interval, and per window the pick, its training and test Sharpe and its test rank among all settings, next to the same windows for the median setting and the `reference=` setting. | (a) **Restart each selected setting cold at the test window:** the indicators are warming up during the test, and the result depends on where windows start; it isn't what a deployment does. (b) **Splice with no switching cost:** free switching flatters strategies whose settings hold different positions. (c) **Simulate the switch as a portfolio of settings** (0015's broker with settings as instruments): exact fills at the next open, but a second simulation to validate. A later refinement. |
| D12 | Composition with `random_entry_control` | **Compare the best with the best, on a sample of settings when the sweep is large:** `SweepResult.random_entry_control(runs=100, sample=200)` draws (seeded) a sample of *m* settings (all of them when there are fewer than `sample`). In each run every sampled setting gets random entries with its own count and sides (as `random_entry_control` does for one strategy), and the run records the best Sharpe among the *m*. The real best **among the same *m*** is ranked against those maxima, so both sides are a maximum over the same *m* settings. At 5,000 settings, the full comparison would be 500,000 panel backtests, about 5 hours of engine time on 4 processes; a sample of 200 costs 20,000. The whole search's luck is answered by D9's p-value, which costs seconds. `random_entry_control` on one setting picked from a sweep warns, **W0908**: "this setting was selected among N; its percentile is biased upward". | (a) The existing control on the best setting: it compares a maximum with single draws, the bias this design exists to remove. (b) The full best-vs-best over every setting: right, but infeasible at the owner's scale; allowed with `sample=None`. (c) The real best of all N against random bests of a sample: compares a maximum over N with maxima over *m* < N, which flatters the strategy. |
| D13 | Guarantees | **Each row is its setting run alone**, bit for bit: the sweep calls the same compiled program through the same batch entry point as `make(**s).backtest(data)` and reduces the outputs with the same `stats()` code, so its returns, trades and statistics are the standalone ones, on both engines, whatever the number of workers. Batch == live then follows from the existing guarantee for that program, and is tested directly on sampled rows. **No lookahead in walk-forward:** the selection function receives only the training rows, and a property test truncates the data (§6). CSCV is not causal by design and is documented so. | A sweep-specific schedule (D2a, D2b): the equality would become a theorem to prove for a new schedule instead of an identity. |
| D14 | IR and compatibility | **No new IR version, op, input kind or FFI function in phases 1–4.** The sweep is Python orchestration over today's entry points. A chosen setting saves as the ordinary program it is (`sw.program(i).save(path)`), at whatever version it needs (7, 8, 9 for 0015's portfolio, or 10 for 0016's two-exit broker). Old saved programs are untouched. Phase 5 adds an output selection to LUC-57's long entry point (additive, no bit changes). Phase 6, if it happens, would take the next free version (11 at the earliest) for internal templates that `save()` refuses. | An IR version now for templates or parameter tables: nothing in phases 1–5 needs one, and it would collide with 9 and 10, which are being taken. |
| D16 | What is kept per setting | **Only what the statistics need, streamed as each setting finishes:** its parameters and `stats()` row (about 15 numbers), its per-period returns on D6's grid (2,520 floats for 10 years of business days, 20 KB), and its closed trades' exit periods and P&L (for walk-forward's `min_trades`, in compact arrays). The per-bar outputs, the per-instrument columns and the equity curve at bar resolution are dropped as soon as they are reduced. **The per-bar equity of the top `keep=20` settings by Sharpe** is kept as the sweep runs (a bounded heap per worker, merged in the parent), because those are the curves people look at; any other setting's full `Result` is `result(i)`, a rerun that gives the same bits (D13). Memory for 5,000 daily settings: 100 MB of returns; for 20,000 settings on 4 years of daily periods, 230 MB. | (a) Keep every setting's per-bar equity: 5,000 settings × 140,000 15-minute bars is 5.6 GB, for curves nobody reads. (b) Keep only the stats rows: the overfitting statistics need the per-period returns (D7–D11), and a sweep that can't compute them is the unadjusted kind this design replaces. |
| D15 | Validation | **The TradingView case study gets a sweep section:** UT Bot and ATR Trend on BTC 15-minute (the fixed Binance archive, so it reproduces), and EWO, TASC and Momentum Sequence on their Yahoo data, each on a grid around its published defaults (§7.3), reporting the published setting's percentile, the best setting, DSR and `dsr_eff`, the max-statistic p-value, PBO, walk-forward and the best-vs-best random-entry control. The real-data run needs the owner's machine; the tests and the synthetic preview (§7.2) need no data. | Validate on synthetic data only: the point of the case studies is to show what these numbers say about strategies people actually use. |

## 3. API sketch

```python
import weir
from weir import strategy, Orders, Costs, Price, percent_of_equity
from weir.research import random_settings, uniform, integers, choice

def make(key=1.0, atr_period=10, comm_pct=0.0):          # the parameters are the factory's arguments (D1)
    @strategy(size=percent_of_equity(100), costs=Costs(commission_pct=comm_pct), capital=10_000.0)
    def ut_bot_trades(open: Price, high: Price, low: Price, close: Price) -> Orders:
        return Orders(entry=ut_bot(high, low, close, key=key, atr_period=atr_period),   # ut_bot: plain Weir ops
                      when_in_position="reverse")
    return ut_bot_trades

sw = weir.sweep(make, btc_15m,
                grid={"key": [0.5, 0.75, ..., 4.0], "atr_period": range(5, 31)},   # 15 × 26 = 390 settings
                reference={"key": 1.0, "atr_period": 10},                         # the published setting
                periods=365, freq="D",
                workers=4,                  # processes (D2); workers="threads:4" for small sweeps
                keep=20)                    # per-bar equity kept for the top 20 by Sharpe (D16)

sw.table            # one row per setting: key, atr_period, sharpe, sharpe_lo, sharpe_hi, return_pct,
                    # max_drawdown_pct, trades, win_rate_pct, profit_factor, halves, ruined (LUC-69: the bar a
                    # setting's equity reached zero or below, or None), fingerprint, same_as
sw.returns          # DataFrame: one row per day, one column per setting
sw.best()           # the row with the highest Sharpe (ties: the first in the table)
sw.result(17)       # setting 17 rerun alone: a full Result (bars, trades, equity), the sweep's bits
sw.program(17)      # its compiled strategy: .save(path), .live(), .backtest(other_data)

sw.report()         # one table: N, distinct, N_eff, best, reference percentile, DSR, dsr_eff,
                    # max-statistic p, PBO, walk-forward OOS Sharpe (CI), best-vs-best control
sw.deflated_sharpe()                                       # D7–D9
sw.pbo(blocks=16)                                          # D10
sw.walk_forward(train="365D", test="90D", anchored=True, min_trades=10)   # D11
sw.random_entry_control(runs=100, sample=200, seed=0)      # D12: best vs best over a seeded sample of 200
sw.curve(3)         # per-bar equity of a kept top setting; others: sw.result(i).equity
```

**Random search** draws settings from a seeded generator; the table records the exact values drawn:

```python
space = {"key": uniform(0.5, 4.0), "atr_period": integers(5, 30), "comm_pct": choice([0.0, 0.1])}
sw = weir.sweep(make, btc_15m, settings=random_settings(space, n=5_000, seed=1))
```

In a random search over continuous ranges almost every setting is distinct, so N is close to the number drawn; N_eff (D8) is what says how many of them were really different tries.

`settings=` also takes a list of dicts or a DataFrame, for any other search the user runs themselves.

**Panels** need nothing new: `data` is a long or wide panel, `make` returns a strategy with `sleeves=n` or a `@portfolio`, and each row is the account (D3).

**Signals** need a score, a function from the signal's output to a per-period performance series:

```python
from weir.research import ic_series

def make(n=14):
    @signal
    def mom(close: Price, quote_volume: Notional) -> Ratio:
        return cs_rank(log(lag(close, 1) / lag(close, 1 + n)), pct=True, among=liquid(close, quote_volume))
    return mom

sw = weir.sweep(make, panel, grid={"n": [7, 14, 21, 28, 42, 56]}, score=ic_series(fwd_7d, method="spearman"))
```

`ic_series` returns one cross-sectional IC per timestamp; the statistics treat it as a return series (the IC's Sharpe is its information ratio).

**Per-setting inputs.** `make` may return `(program, columns)` when a setting needs columns computed in Python, as ATR Trend's percentile levels are today (`trend_targets`). The columns are added to that setting's data; they are inputs like any other, so the user is responsible for their causality, as today.

**Errors.** A setting whose factory raises or whose program fails to compile (a window of 0, say) gets an `error` column instead of statistics, and is excluded from N; `errors="raise"` stops at the first one. A setting whose equity never moves (it never trades) has a NaN Sharpe; it is reported and excluded from N and V.

**`weir.research`** gets the statistics as plain functions on a returns matrix (periods × settings), so they apply to any sweep, including one run in pandas:

| Function | Inputs | Output |
|---|---|---|
| `deflated_sharpe(returns, *, draws=10_000, block=1, seed=0)` | per-period returns; settings with identical columns are counted once | `dsr`, `sr0`, `n`, `n_eff`, `dsr_eff`, `p_max`, `best` (column), `sharpe_best`, `skew`, `kurtosis` |
| `effective_trials(returns, *, draws, block, seed)` | the same | `n_eff`, the null's expected maximum, its draws |
| `pbo(returns, *, blocks=16, metric="sharpe")` | the same | `pbo`, `logits` (one per split), `degradation` (slope, intercept), `p_oos_loss` |
| `walk_forward(returns, *, train, test, anchored=True, select="sharpe", min_trades=0, trades=None, switch_cost=None)` | the same, with a `DatetimeIndex`; optional trades per period per setting; an optional cost per boundary | `returns` (the out-of-sample series), `windows` (a DataFrame, one row per window), `stats` |
| `random_settings(space, n, seed)` | a dict of `uniform`, `loguniform`, `integers`, `choice` | a DataFrame of settings |
| `ic_series(fwd, method="spearman")` | forward returns, aligned with a panel signal | a function: signal values → per-timestamp IC |

## 4. Semantics

### 4.1 What a sweep computes

1. **Settings.** The grid's Cartesian product in the dict's key order (the last key varies fastest), or `settings=` as given. Row *i* is setting *i*, whatever order the workers finish in.
2. **Programs.** `make(**setting)` for each; programs with the same fingerprint (0006 §5.1: FNV-1a over the node lines and declarations) are run once, and the later rows get `same_as`. Equal fingerprints mean equal text, so equal outputs; the sweep also compares the texts, so a hash collision can't merge two programs.
3. **Runs.** Each distinct program runs on the shared layout through the batch entry point that `backtest` uses for it: single-instrument `batch`, `batch_panel` for panels, the portfolio's path for `@portfolio`.
4. **Reduction.** From the raw output arrays, without building a `Result` or `PanelResult`: the equity per timestamp (the broker's `equity`, or `account_equity` with sleeves, or the portfolio's `equity`), each closed trade's P&L (the exit columns, including 0016's `exit2_pnl` when present; a portfolio's episodes), and the `stats()` row computed by `weir.research.stats` with the same `capital`, `periods` and `freq` that `Result.stats()` passes. The per-period returns are `equity.resample(freq).last().ffill().pct_change()`, the series `stats()` takes its Sharpe from.
5. **Distinct trials.** N counts distinct return columns: two programs can differ and still trade identically (a parameter that only feeds a branch never taken). Identical columns are counted once in every statistic, and the table says which.

### 4.2 The deflated Sharpe ratio (D7)

Per-period Sharpe ratios, not annualised: for setting *n* with returns *r₁ … r_T*, ŜRₙ = mean(r) / sd(r) (`ddof=1`). With the best setting's skewness γ̂₃ and kurtosis γ̂₄ (not excess: 3 for a normal distribution), the probabilistic Sharpe ratio against a benchmark SR\* is

```text
PSR(SR*) = Φ( (ŜR − SR*) · √(T − 1) / √(1 − γ̂₃·ŜR + (γ̂₄ − 1)/4 · ŜR²) )
```

With γ̂₃ = 0 and γ̂₄ = 3 the denominator is √(1 + ŜR²/2), Lo's standard error, which `stats()` already uses for its interval, so PSR(0) and `stats()`'s interval agree on normal returns (a test).

The expected maximum of N independent estimates under the null, with V the variance of the N estimated Sharpe ratios and γ ≈ 0.5772 the Euler–Mascheroni constant:

```text
SR₀ = √V · e(N),     e(N) = (1 − γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e))
DSR = PSR(SR₀)
```

`dsr` uses N = the distinct non-flat settings and V their sample variance (`ddof=1`). `dsr_eff` uses SR₀ = the null's expected maximum from §4.3, which is the same formula at N_eff.

**Why the observed V matters.** Settings that share a common component have Sharpe ratios that move together; their spread V is smaller than the spread of independent ones. For N settings with pairwise correlation ρ, V ≈ (1 − ρ)/T and the expected maximum is ≈ √((1 − ρ)/T) · e(N), so the formula with the raw N is right as it stands. For clusters of nearly identical settings it over-counts the trials and is conservative. That is why a count of "independent" trials must not be combined with the observed V (D8a).

### 4.3 The null's maximum, N_eff and the max-statistic p-value (D8, D9)

Standardise each distinct setting's returns after removing its mean, Zₜₙ = (rₜₙ − r̄ₙ)/sₙ, which imposes the null (every true Sharpe ratio zero) while keeping the settings' correlations. For draw *b* = 1 … B (B = 10,000, `seed` fixed), with multipliers gₜ ~ N(0, 1), equal within blocks of `block` periods and independent between blocks:

```text
Mᵦ = maxₙ  Σₜ gₜ·Zₜₙ / √(T·(T − 1))
```

Each component has variance 1/T, the null variance of an estimated Sharpe ratio, and the components have the settings' correlation. Then:

- the null's expected maximum is mean(Mᵦ), and `dsr_eff` = PSR(mean(Mᵦ));
- **N_eff** solves √V · e(N_eff) = mean(Mᵦ) on [2, N] (reported as 1 when mean(Mᵦ) is below √V · e(2));
- **p_max** = (1 + #{Mᵦ ≥ ŜR_best}) / (B + 1).

The draws cost O(B · T · N), computed as a matrix product in chunks of 500 draws, so no N × N correlation matrix is ever formed. Measured with numpy on 4 vCPUs: 0.5 s for 2,000 settings × 1,460 periods, 1.5 s for 5,000 × 2,520, and 5.0 s for 20,000 × 2,520 (§5.1). `deflated_sharpe` returns the draws so the report doesn't redraw. The default `block=1` suits daily returns of most strategies; `block=` takes a length for serially dependent ones (§6 tests both).

### 4.4 The probability of backtest overfitting (D10)

On the period grid (D6), cut the T periods into S contiguous blocks of nearly equal length (S even, default 16; `np.array_split`'s rule). For each of the C(S, S/2) subsets J of S/2 blocks:

1. ŜR in-sample on the periods of J, ŜR out-of-sample on the rest, for every setting.
2. n\* = the setting with the highest in-sample ŜR (ties: the first in the table).
3. ω̄ = the rank of n\*'s out-of-sample ŜR among all settings' (1 = the worst; ties take the average rank), divided by N + 1.
4. λ = ln(ω̄ / (1 − ω̄)).

**PBO** = #{λ ≤ 0} / C(S, S/2): how often the in-sample winner is at or below the median out of sample. Also reported: the least-squares slope and intercept of n\*'s out-of-sample ŜR on its in-sample ŜR across splits (performance degradation), and the share of splits where n\*'s out-of-sample ŜR is negative. The sums of r and r² per block and setting are computed once, and the splits are a 0/1 matrix (12,870 × 16) multiplied into them in chunks of 1,000 splits, so the cost is O(C(S, S/2) · S · N) and nothing per period is touched again. Measured: 0.6 s for 2,000 settings, 2.3 s for 5,000, and 8.8 s for 20,000 (§5.1). The cost does not grow with the number of periods, so `blocks=16` stays the default at any scale.

**CSCV is not a causal simulation.** A split trains on blocks that come after its test blocks, by design: it measures the stability of the selection rule, not the performance of a tradable process. The returns themselves come from causal runs. Walk-forward (§4.5) is the causal counterpart.

### 4.5 Walk-forward (D11)

On the period grid, with `train` and `test` as durations (`"365D"`, `"90D"`) or numbers of periods:

- **Test windows** are consecutive and cover the grid from `first_test` (default: the end of the first training window) to the end; the last may be shorter.
- **Training windows:** anchored, every period before the test window; rolling, the `train` periods immediately before it. A period belongs to a window if its end (the resampled timestamp) falls in it, so a period never straddles a boundary.
- **Selection:** n_k = the setting with the highest training-window ŜR among settings with at least `min_trades` trades closed in the window (from the trade list's exit times; ties to the first in the table). A window where no setting qualifies stays in cash (return 0) and is reported.
- **Out-of-sample returns:** rₜ,n_k for every period *t* of test window *k*, from setting n_k's full-history run. At the first period of window *k*, if n_k ≠ n_{k−1}, the switching cost is subtracted: Σᵢ cost(|uᵢ(n_k) − uᵢ(n_{k−1})| · closeᵢ) / equity, over instruments *i*, with *u* the units each setting holds at the boundary close and `cost` the strategy's own `Costs` (commission, slippage and half spread on the traded notional, 0014). The holdings come from rerunning the selected settings, at most one per window, so the sweep doesn't keep holdings for every setting.
- **Reported:** the out-of-sample series and its `stats()` (Sharpe, interval, return, drawdown), the number of distinct picks, and per window: dates, pick, training ŜR, test ŜR, the pick's test rank among all settings, and the switching cost. The same windows are reported for the median setting and for `reference=`.

**Why the splice is the deployment.** Deploying setting n_k at the boundary means `live()`, `warmup` on every bar before it, then trading. By the existing guarantees, the warmed-up state equals n_k's full run at that bar, and every later bar gives n_k's bits. The only difference is the position: the warmed-up strategy believes it holds n_k's position, which the account must first trade into from n_{k−1}'s. The switching cost charges that trade at the boundary close.

**Causality.** The selection at window *k* reads the returns and trade counts of training periods only (the function receives that slice, not the matrix), and each of those returns is causal by the engine's guarantee. So the out-of-sample return at period *t* depends on data up to *t* only.

### 4.6 The best-vs-best random-entry control (D12)

First the sample: *m* = min(`sample`, N) distinct settings drawn with `seed` (all of them with `sample=None`), and the real best among them. Then for run *j* = 1 … `runs` and each sampled setting *n* that has entries: draw as many random entries as *n* really had, with the same sides, at random bars after `start` and never the last (on panels, per instrument, as `_random_entry_control_panel` does), from a generator seeded by (`seed`, *j*, *n*), so the draws don't depend on the number of workers. Run `n.with_entries()` on them and take its Sharpe. The run's statistic is the maximum over settings. The report is the real best Sharpe's percentile among the `runs` maxima, with their median and 5th/95th percentiles, as `random_entry_control` reports for one strategy. `@portfolio` settings have no entries to replace (they have no `with_entries`, so `random_entry_control` doesn't apply to them today either); the sweep refuses them with an error that says so.

**Cost.** A run is a sweep of the *m* sampled settings: 100 runs × 200 is 20,000 backtests, about 5 minutes for single-instrument 15-minute strategies on 4 processes (14 ms per setting, §5.1), and about 13 minutes for 200-instrument daily panels (0.15 s of engine time each). The full comparison over 5,000 panel settings would be 500,000 backtests, about 5 hours; it stays available as `sample=None`. The docstring prints the estimate before starting. The default is 100 runs, and the docstring prints the estimate.

## 5. Engine plan

### 5.1 Measurements (throwaway scripts, not committed)

UT Bot's strategy (a `scan` trailing stop, reversals, 0.04% commission) on synthetic OHLC random walks, Rust engine, best of three:

| What | Size | Time | Note |
|---|---|---:|---|
| Compiling one setting (`make(**s)`) | 500 settings | 1.02 s | 2.0 ms each; 50 nodes |
| One `backtest` per setting | 100 settings × 66,000 bars | 0.98 s | 148 ns per bar, `Result` included |
| The same 100 settings as lanes of one panel (`k` a per-lane constant column, `sleeves=100`) | 6.6 M lane-bars | 5.27 s, 2.33 GB | engine 2.68 s (406 ns per lane-bar), pandas layout and `PanelResult` the rest; every lane equal to its run alone, bit for bit |
| Strategy, one instrument | 2 M bars | 146 ns per bar | engine ≈ 145 ns of it |
| Its parameter-invariant part (the ATR) | 2 M bars | 7 ns per bar | what a shared-node template could save (D2b) |
| Its whole signal (ATR and the `scan`) | 2 M bars | 47 ns per bar | the most a template could save when only exit parameters vary |
| Panel with sleeves | 200 instruments × 2,520 days | 1.2 s, 178 MB peak | engine 0.15 s (302 ns per bar); most of the rest builds `PanelResult` |
| One setting, stage by stage | 140,000 bars (4 years of 15-minute) | compile 2–17 ms, `backtest` 60 ms | of the 60 ms, the engine is 16 ms; the rest builds the `Result` |
| 200 settings, today's `backtest` per setting, **threads** | 140,000 bars each | 1 / 2 / 4 workers: 61 / 35 / 44 ms per setting | the GIL: 4 threads are slower than 2 |
| The same, **processes** (`fork`) | 140,000 bars each | 1 / 2 / 4 workers: 50 / 26 / 14 ms per setting | 3.6× on 4 vCPUs |
| D8–D9's multiplier draws (B = 10,000) | 2,000 / 5,000 / 20,000 settings | 0.5 / 1.5 / 5.0 s | 1,460, 2,520 and 2,520 periods |
| CSCV, S = 16 (12,870 splits) | 2,000 / 5,000 / 20,000 settings | 0.6 / 2.3 / 8.8 s | independent of the number of periods |

Four conclusions: interleaving settings as lanes is slower, not faster; the shareable work is small; parallelism must be processes; and the cost of a large sweep is set by the Python around the engine, which is why the reduction (§4.1 step 4) reads the raw arrays and keeps only D16's per-setting data. The statistics are not a bottleneck at any count the owner runs.

### 5.2 Time and memory at realistic sizes

Times are §5.1's measured costs per bar or per setting, scaled; "4 workers" is 4 processes at §5.1's measured 3.6× (the engine part is independent per setting and scales the same way). Per-setting Python overhead is taken as today's (the `Result` built), which is an upper bound: phase 2's raw reduction removes most of it, and phase 2 must measure and record the real numbers.

| Sweep | Bars per setting | Time, 1 worker / 4 | Memory (4 workers) |
|---|---:|---|---|
| **2,000 settings × 1 instrument × 4 years of 15-minute bars** | 140,000 | 100 s / **28 s** with today's per-setting cost (measured 50 and 14 ms per setting); about 40 s / 11 s with the engine's 16 ms and a lean reduction | each worker: inputs 4.5 MB, one setting's outputs 19 MB; kept returns 2,000 × 1,460 days = 23 MB; 20 kept curves 22 MB. **Under 200 MB** |
| 100 settings × BTC 15-minute, 1.9 years | 66,000 | about 1 s (measured, 0.98 s) | under 100 MB |
| **5,000 settings × 200 instruments × 10 years daily**, sleeves | 504,000 | 13 min / **about 3.5 min** of engine time (0.15 s per setting); today's `PanelResult` would add about 1 s per setting, which is why D16 reduces from the raw arrays | inputs 504,000 × 6 columns = 24 MB, shared; per worker about 70 MB of outputs (17 columns) plus the engine's buffers (one backtest peaks at 178 MB, frames included); kept returns 5,000 × 2,520 = 100 MB. **About 1.1 GB** |
| 20,000 settings, the same panel | 504,000 | 50 min / about 14 min | as above, with 400 MB of kept returns. **About 1.4 GB** |
| 100 settings × 208 coins × 15-minute (case study 3b's shape: 240,000 timestamps, 15% present) | 7.5 M | 230 s / about 65 s | **today:** dense inputs 240,000 × 208 × 6 = 2.4 GB shared, dense outputs 6.8 GB per worker: doesn't fit. **With LUC-57:** inputs 0.36 GB, outputs 1.0 GB per worker; **with phase 5's output selection** (equity, the trade P&L columns and position: 4 columns), 0.24 GB per worker |

Add the statistics (§5.1: under 15 s at 20,000 settings) and the sampled control (§4.6). Memory never holds settings × bars: only settings × periods (D16), and the bars of one setting per worker.

For comparison, the 5,000 × 200 × 10-year sweep as (instrument, setting) lanes (D3's alternative) would hold 2.5 billion cells: 121 GB of copied inputs and 343 GB of outputs.

### 5.3 What is built where

- **`python/weir/sweep.py`** (new): `sweep`, `SweepResult`, settings expansion, fingerprint dedupe, the worker pool, the shared layout, the reduction, the top-`keep` heap, `result(i)` and `program(i)`.
- **The worker pool** is a `ProcessPoolExecutor`. With the `fork` start method (Linux, and macOS when asked for), the parent lays the data out once and the children share it copy-on-write; with `spawn` (Windows, and macOS's default), each worker lays it out once from arrays the parent writes to shared memory (`multiprocessing.shared_memory`). Settings go to workers in chunks (about 10 per task, so the per-task overhead stays small), each worker compiles its settings (`make` must be importable, or picklable under `spawn`; the error says so), runs and reduces them, and returns D16's compact data. The parent writes each result into row *i*, so the table doesn't depend on which worker finished first. `workers="threads:n"` is a `ThreadPoolExecutor` for small sweeps and for the Python engine's tests.
- **Shared layout.** Today `backtest` lays out its data on every call (`panel.grid()` for panels, column conversion for frames). The sweep lays out once per worker and distinct input set and passes the prepared arrays to the engine call. This is an internal refactor of `Signal.backtest` / `Strategy.backtest` into "prepare" and "run" steps, with `backtest` = prepare + run, so a plain backtest runs the code it runs today.
- **Reduction** (`sweep.reduce_outputs`): from the raw output array to the equity series, trade P&L and the `stats()` row, without `Result` or `PanelResult`. It is the same arithmetic `Result.stats()` performs, on the same arrays, and §6 tests it bit for bit against `Result.stats()`.
- **`python/weir/research.py`:** §4.2–§4.5's functions, `random_settings` and its distributions, `ic_series`.
- **Diagnostics:** W0908 (D12) in `diagnostics.py`, with an explanation for `weir explain`.
- **Rust and the C ABI: nothing in phases 1–4.** Each setting is an ordinary program through `weir_batch` / `weir_panel_batch`. `Program` is `Send + Sync` (0006), so workers share nothing mutable. **Phase 5** adds an output selection to LUC-57's long entry point (a list of output indices to write; the others are computed but not stored), additive in `weir-signals`, `weir-capi` and `weir.h`, changing no bits.
- **The tick path** is untouched: sweeps are batch only. Live, a chosen setting runs as the ordinary program it is.

## 6. Testing

- **Each row is its setting alone (D13).** On random factories built from the existing generators (random signals and strategies from the 0014 phase 3 and 0004 phase 5 generators, portfolios from 0015's, two-exit brokers from 0016's once built), with random numbers substituted into windows, multipliers, costs and sizing, on single instruments and random panels (listings, delistings, gaps, NaN bars, coarse ticks): every row's returns, trade P&L and `stats()` row equal `make(**s).backtest(data)` and its `stats()`, bit for bit, on both engines. Rust's table equals Python's, bit for bit. The table is identical with 1, 2 and 7 worker processes, with threads, under both `fork` and `spawn`, and with the settings shuffled (then unshuffled by row). The kept top curves equal `result(i).equity` for their settings, bit for bit.
- **Batch == live for sampled rows:** for a few rows per run, `sw.program(i).live()` fed bar by bar (or cross-section by cross-section) reproduces the row's equity, bit for bit.
- **Dedupe:** settings compiling to the same program run once and get `same_as`; programs that differ but trade identically are counted once in N; a planted fingerprint collision (two texts forced to one hash) is not merged.
- **Statistics on known distributions:**
  - PSR with normal moments against Lo's interval from `stats()`; e(N) against the expected maximum of N independent normals by numerical integration, for N from 2 to 10⁵, to the tolerance the phase measures and records;
  - a published worked example of DSR and of PBO reproduced to its printed precision;
  - the multiplier draws' covariance against corr / T on a fixed matrix.
- **No edge must come out not significant at the stated rate.** Simulated settings with zero true Sharpe, T = 1,000 periods, N = 100, in three structures (independent; equicorrelated ρ = 0.9; 10 blocks of 10 nearly identical settings), at least 1,000 repetitions each, and again with AR(1) returns (φ = 0.2) and `block=` set:
  - DSR > 0.95 at most 5% of the time plus three binomial standard errors (it may be far below: §7.1 measured 0%, 5.5% and 0% on 200 repetitions);
  - p_max < 0.05 within three binomial standard errors of 5% (§7.1: 5.5%, 7.5% and 5.8% on 400; the phase adjusts the method until all six cases pass);
  - PBO's mean within a tolerance of 0.5 on independent settings (§7.1: 0.46 over 20);
  - walk-forward's out-of-sample Sharpe interval excludes zero at most 5% (plus tolerance) of the time.
- **Power,** so the tests can't pass by never rejecting: one setting with a per-period Sharpe of 0.1 among 99 with none is detected by p_max at 5% in at least 40% of repetitions (§7.1 measured 41%), and with a strong edge DSR > 0.95 and PBO below 0.05 (§7.1: 0.996 and 0.004).
- **No lookahead in walk-forward:** for random sweeps and random window choices, changing every return after the end of training window *k* leaves picks 1 … *k* unchanged, and truncating the data at any period leaves every out-of-sample return before it unchanged. The selection function is also called through a wrapper that fails if it is handed a row outside its training window.
- **Random search and seeds:** `random_settings` with the same seed gives the same table on every platform; the best-vs-best control gives the same result with any number of workers.
- **Planted bugs,** each caught and then reverted:
  - the training window including the first test period (off by one at the boundary): the no-lookahead tests;
  - ties in the selection broken by the larger value instead of the first setting: a hand case with tied Sharpes;
  - CSCV's training and test halves swapped: PBO with a planted edge rises to about 1;
  - annualised Sharpe ratios put into PSR: the comparison with Lo's interval;
  - excess kurtosis (γ₄ − 3) in place of kurtosis: the normal-moments test;
  - duplicates counted in N: the dedupe test;
  - rows assembled in completion order: the shuffled-workers test;
  - a layout shared between settings with different inputs: the equality test with factories whose settings add a column;
  - the switching cost charged at the end of the test window instead of the start: a hand case with two settings holding opposite positions.

## 7. Validation

### 7.1 The statistics on simulated settings (throwaway, not committed)

Settings with no edge, normal returns, T = 1,000 periods, N = 100, the rate of a "significant" result at a nominal 5%:

| Structure | DSR (raw N, observed V) > 0.95 | DSR at an eigenvalue N_eff (Li–Ji) > 0.95 | p_max < 0.05 | Matched N_eff (D8) |
|---|---:|---:|---:|---:|
| Independent | 0.0% | 0.0% (N_eff ≈ 100) | 5.5% | ≈ 95 |
| Equicorrelated, ρ = 0.9 | 5.5% | **7.0%** (N_eff ≈ 11) | 7.5% | ≈ 99 |
| 10 blocks of 10, ρ = 0.98 inside | 0.0% | | 5.8% | ≈ 23 (Li–Ji: 18) |

200 repetitions per cell for DSR, 400 for p_max. PBO (S = 10) averaged 0.46 over 20 independent no-edge panels of 50 settings, and was 0.004 with one setting given a strong edge (DSR 0.996). With one edge of a per-period Sharpe of 0.1 among 99 noise settings, p_max detected it 41% of the time.

### 7.2 A preview on synthetic data with no edge (throwaway, not committed)

UT Bot as published (reversing, 0.04% commission, 100% of equity), on a driftless 15-minute random walk of 66,000 bars (1.9 years, the BTC study's length), 390 settings (key 0.5 to 4.0 in steps of 0.25, ATR period 5 to 30), daily returns, 365 periods a year. 7 to 9 s per sweep, one `backtest` per setting.

| | Path 1 | Path 2 |
|---|---|---|
| Published setting (1, 10): Sharpe, percentile among settings | −0.38, 18% | −1.93, 12% |
| Median setting | +0.28 | −1.43 |
| **Best setting: Sharpe (naive 95% interval)** | **+1.92 (+0.49 to +3.35)** | −0.06 (−1.48 to +1.37) |
| DSR (raw N) / at N_eff | 0.02 / 0.88 | 0.00 / 0.06 |
| Max-statistic p | 0.08 | 0.99 |
| PBO (S = 16) | 0.10 | 0.36 |
| Walk-forward, anchored, 180-day training, 60-day tests (9 windows) | +1.66 (−0.01 to +3.33), 5 distinct picks | −0.86 (−2.52 to +0.81) |

On path 1 the best of 390 settings has an interval that excludes zero, which on a random walk is exactly the selection bias of §1. DSR and the max-statistic test both decline to call it significant. The low PBO and the strong walk-forward show what D10 warns about: all settings shared one lucky path (the walk-forward interval only just reaches zero), so the in-sample winner stayed near the top out of sample. Selection generalising and an edge existing are different questions. The raw-N DSR (0.02) is far below `dsr_eff` (0.88) here because the settings' Sharpe ratios differ systematically (their trade counts, hence their commissions, differ), which inflates V; that is the conservatism D7 accepts.

### 7.3 The case-study rerun (phase 4)

In `case-studies/tradingview-strategies/`, a new section of `strategies.py` and the README, each grid centred on the published defaults:

| Strategy | Data | Grid | Settings |
|---|---|---|---:|
| UT Bot | BTC/USDT 15m (Binance archive) | key 0.5–4.0 by 0.25 × ATR period 5–30 | 390 |
| ATR Trend + MA | BTC/USDT 15m | EMA 50–200 by 25 × ATR band 2.0–4.0 by 0.5 × ATR length 5–14 | 350 |
| EWO/RSI Exhaustion | SPY 1h | RSI cross levels (35/65, 40/60, 45/55) × fast/slow EWO (3/21, 5/34, 8/55) × volume factor 0.6–1.0 | 45 |
| Momentum Sequence | NQ 1h | sequence length 3–7 × reward/risk 1.0–3.0 by 0.5 | 25 |
| TASC 1% a Week | TQQQ 1h | limit offset 0.5–2% × target 0.5–2% × break-even 0.25–1% | 64 |

Reported per strategy: the published setting's Sharpe and percentile, the best setting and its naive interval, N, N_eff, DSR, `dsr_eff`, the max-statistic p, PBO, walk-forward (anchored, one year of training, quarterly tests, with switching costs), and the best-vs-best random-entry control (100 runs). Grids and step sizes are fixed in the code before the first run, and the README states them, so the search itself can't be tuned to the result. The study's verdicts on the published settings don't change; what the section adds is whether *any* setting nearby shows an edge once the search is counted. The Binance-archive rows reproduce exactly; the Yahoo rows move with Yahoo's window, as the study already notes. The run needs the owner's machine.

Case studies 2 and 3 can follow the same pattern (momentum lookbacks and quintiles; the three strategies on every coin) once their sizes fit: case study 3's 709-coin daily panel does today (§5.2), its 15-minute version after LUC-57.

## 8. Live

Nothing new. A sweep is research. The deployment path is `sw.program(i).live()`, the ordinary live strategy of that setting, whose bits the sweep's row already equals (D13). Running many settings live side by side (paper-trading a grid) is out of scope (§10).

## 9. Phases

Each phase is a PR that leaves main green.

1. **`weir.research` statistics** on plain returns matrices: `deflated_sharpe`, `effective_trials`, `pbo`, `walk_forward` (without holdings: `switch_cost=` given or zero), `random_settings`, `ic_series`; the known-distribution, calibration, power and no-lookahead tests; their planted bugs. No engine involvement.
2. **`weir.sweep`:** factories, grids and random settings, fingerprint dedupe, the prepare/run split of `backtest`, the shared layout, the process pool, the raw-array reduction, D16's kept data and the top-`keep` curves, `SweepResult` with `table`, `returns`, `result(i)`, `program(i)`, `curve(i)`, `best()`, `report()`; the equality tests on both engines; the time and memory of §5.2's first, third and fourth rows (2,000 × 15-minute, 5,000 and 20,000 × the daily panel) measured and recorded in `bench/results.md`.
3. **Composition:** walk-forward switching costs from the selected settings' holdings, the best-vs-best `random_entry_control`, W0908, the README section on sweeps.
4. **Case study:** §7.3 on the TradingView strategies (the real-data run on the owner's machine).
5. **After LUC-57:** intraday panel sweeps: the output selection on the long entry point (Rust, C, `weir.h`), §5.2's third row measured, and case study 3b's strategies swept.
6. **Later, only if a profile of real sweeps shows the shared work matters:** templates with per-lane parameter tables and parameter-invariant nodes computed once per instrument (D2b), on the next free IR version, never saved.

## 10. Out of scope

- **Optimisers beyond grid and random search:** Bayesian optimisation, genetic algorithms, successive halving. `settings=` takes any list, so an external optimiser can drive the sweep; built-in ones are later, and each would need its own account of how many trials it effectively made.
- **Distributed runs** across machines. Worker processes on one machine only. (`settings=` takes any slice of a table, so a user can split a search across machines by hand and concatenate the `returns`; the statistics then need the whole matrix in one place.)
- **Live sweeps:** running many settings live at once.
- **Multiple-testing corrections across strategies or across studies** (the five TradingView strategies are themselves five trials): the statistics count the settings of one sweep. The README's caveats say so.
- **Romano–Wolf stepdown** for "which settings beat zero", rather than "does the best": a later addition on the same multiplier draws.
- **Combinatorial purged cross-validation** for machine-learned signals (purging and embargo around labels with horizons): Weir's signals don't train on labels.
- **Clustering-based trial counts** (ONC, D8b) and other estimates of N_eff.

## 11. References

- D. H. Bailey and M. López de Prado (2014), "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality", *Journal of Portfolio Management* 40(5).
- D. H. Bailey, J. M. Borwein, M. López de Prado and Q. J. Zhu (2017), "The Probability of Backtest Overfitting", *Journal of Computational Finance* 20(4).
- A. W. Lo (2002), "The Statistics of Sharpe Ratios", *Financial Analysts Journal* 58(4).
- H. White (2000), "A Reality Check for Data Snooping", *Econometrica* 68(5).
- P. R. Hansen (2005), "A Test for Superior Predictive Ability", *Journal of Business & Economic Statistics* 23(4).
- J. P. Romano and M. Wolf (2005), "Stepwise Multiple Testing as Formalized Data Snooping", *Econometrica* 73(4).
- D. R. Nyholt (2004), "A Simple Correction for Multiple Testing for Single-Nucleotide Polymorphisms in Linkage Disequilibrium with Each Other", *American Journal of Human Genetics* 74(4); J. Li and L. Ji (2005), "Adjusting Multiple Testing in Multilocus Analyses Using the Eigenvalues of a Correlation Matrix", *Heredity* 95.
- M. López de Prado (2019), "A Data Science Solution to the Multiple-Testing Crisis in Financial Research", *Journal of Financial Data Science* 1(1).
- R. Pardo (2008), *The Evaluation and Optimization of Trading Strategies*, 2nd ed., Wiley (walk-forward analysis).

## 12. Phase 1 as built

LUC-62. The statistics live in `python/weir/overfitting.py` and are re-exported from `weir.research`: `deflated_sharpe`, `effective_trials`, `pbo`, `walk_forward`, `random_settings` with `uniform`, `loguniform`, `integers` and `choice`, and `ic_series`. They take a returns matrix (a DataFrame or a 2-D array, periods × settings). Nothing in the engine changed. The tests are `tests/test_overfitting.py`. By default they run a reduced calibration, about 18 s in all. `WEIR_SLOW=1` runs §6's sizes and the timings and prints what it measured (2 min 53 s).

**As specified:** §4.2's DSR as published, with N the distinct non-flat columns and V their sample variance (`ddof=1`). §4.3's multiplier draws, with the null's expected maximum, N_eff and p_max. §4.4's CSCV with S = 16 and all 12,870 splits. §4.5's walk-forward without holdings: `switch_cost=` is a fraction of equity or a function `(k, old, new, boundary)`, or None.

**Choices the design left open, or that differ from it:**

- **Inputs.** A NaN is a zero return (no position). Rows that are NaN in every column are dropped, such as the first row of a `pct_change`. Identical columns are detected by an exact integer fingerprint of their bits. Fingerprint matches are then compared value by value, so a collision never merges two columns (tested by forcing every fingerprint equal). They count once in `deflated_sharpe`, `effective_trials` and `pbo`. In `walk_forward`, ties go to the first column anyway, and the test rank is among the distinct columns.
- **`dsr` and `dsr_eff` are exactly the published PSR at any `block`.** `block` changes only the multiplier draws, and so `p_max`, `n_eff` and `dsr_eff`'s benchmark. **As-built addition: `dsr_serial`.** It is `dsr` with PSR's variance multiplied by the best setting's long-run variance ratio, estimated from the same block sums the multipliers use (Lo 2002). At `block=1` it equals `dsr`. The published PSR assumes i.i.d. periods. On AR(1) equicorrelated settings with no edge (φ = 0.2, ρ = 0.9), `dsr` was "significant" 6.6% of the time at a nominal 5%: inside §6's limit (5% + 3 se = 7.1%), but above 5%. `dsr_serial` was 3.6% (1,000 repetitions each). p_max needed no change: the Gaussian multiplier as specified, with a block multiplier for serial dependence, passes every case below. Studentisation was not needed.
- **Minimum length.** `deflated_sharpe` and `effective_trials` refuse fewer than 30 periods: below that, the skewness and kurtosis PSR reads are noise (2 periods gave a DSR of 0.89). A column whose sd is at most 10⁻¹² of its mean is flat: a constant return's rounding noise is not variance.
- **N_eff reads lower than §7.1.** Its median over 20 seeds (T = 1,000, N = 100, no edge) is about 80 for independent settings (quartiles 69 to 96), 81 equicorrelated, and 12 for 10 blocks of 10. §7.1 reported about 95, 99 and 23 from a throwaway script, and those figures don't reproduce. The code is right by the definition in D8. N_eff matches √V · e(N) to the null's expected maximum, and e(N) grows slowly, so a 1% change in the expected maximum moves N_eff by about 7% at N = 100. For independent settings, the expected maximum over √V comes out at 2.453, against e(100) = 2.531. Two effects add up to that gap. e(N) overstates the exact expected maximum of 100 normals (2.508) by 0.9%. The sample V runs about 5% above the null's 1/T (median V·T = 1.05), so √V is about 2.4% high. For the blocks, 10 clusters with a little spread inside each give about 12, and a rough calculation gives 13. A loose test holds the three medians (55–100, 55–100, 7–25).
- **`walk_forward` refuses `train` and `test` given one as a duration and the other as a number of periods.**
- **float32 draws.** The multiplier products run in float32, which doubles their speed. Their rounding (about 10⁻⁷ relative) is far below the draws' own noise. They are deterministic for a given seed, input layout and BLAS build. The matrix's layout is kept as given: converting a 20,000-column matrix between C and Fortran order cost more than the draws.
- **CSCV symmetry.** Every split's complement is another split. So each half-sample's statistics are computed once and serve as one split's in-sample set and its mirror's out-of-sample set, which halves the work. A half with zero variance (no trades in it) has a Sharpe ratio of 0, not NaN. `metric="mean"` is also accepted.
- **The switching cost compounds:** the first period of a window returns (1 − c)(1 + r) − 1, the cost being paid at the boundary close. It is charged from the second window on, whenever the pick changes, and cash counts as a pick.
- **Walk-forward also takes** `first_test=`, `reference=` (a column label), `periods=` (for annualising the windows' Sharpe ratios and the `stats()` of the series), and `select=` as a function of the training rows. Window boundaries are set from the first period and the window lengths, never from the last period, so truncating the data can't move them. Empty test windows are skipped.
- **The published DSR example** (Bailey and López de Prado 2014: 100 trials, annualised SR 2.5, V = ½, 1,250 days, skewness −3, kurtosis 10) gives SR₀ = 0.1132 and DSR = 0.9004, as printed. No printed CSCV example exists in a form that can be reproduced. Instead, `pbo` is checked against a plain loop-per-split reference implementation, split by split.
- **e(N)'s error,** against the expected maximum of N normals by numerical integration: −7.9% at N = 2, at most 2.6% for 3 ≤ N < 100, under 1% from N = 100 and 0.15% at 10⁵. The tests hold these bounds.

**Calibration** (`WEIR_SLOW=1`; no edge, T = 1,000, N = 100, 1,000 repetitions per case, 2,000 draws; the binomial tolerance at 5% is ±2.1 points):

| Structure | `block` | DSR > 0.95 | `dsr_eff` > 0.95 | `dsr_serial` > 0.95 | p_max < 0.05 |
|---|---:|---:|---:|---:|---:|
| Independent | 1 | 0.0% | 0.1% | 0.0% | 5.0% |
| Equicorrelated, ρ = 0.9 | 1 | 3.6% | 3.7% | 3.6% | 4.4% |
| 10 blocks of 10, ρ = 0.98 inside | 1 | 0.0% | 0.9% | 0.0% | 4.3% |
| Independent, AR(1) φ = 0.2 | 10 | 0.3% | 0.7% | 0.1% | 6.7% |
| Equicorrelated, AR(1) | 10 | 6.6% | 6.8% | 3.6% | 3.9% |
| Blocks, AR(1) | 10 | 0.0% | 2.4% | 0.0% | 6.5% |

With AR(1) returns and `block=1`, p_max rejects well above 5%. A test keeps that so: it is why `block=` exists. The AR(1) rates at `block=10` sit above 5%, though within tolerance. The non-overlapping block sums slightly understate the long-run variance, about 1.44 against 1.5 at φ = 0.2, and a longer block reduces this. Other calibration results:

- **PBO** averaged within 0.12 of 0.5 over independent no-edge matrices (20 by default, 40 slow).
- **Walk-forward's** out-of-sample interval excluded zero 3.7% of the time (400 repetitions).
- **Power:** one setting with a per-period Sharpe of 0.1 among 100 was found by p_max at 5% in 47.2% of 400 repetitions (§7.1: 41%). With a strong edge (0.3 per period), DSR > 0.95, p_max < 0.01 and PBO < 0.05.

**Timings** (a 4-vCPU cloud VM, numpy with OpenBLAS, 2,520 periods, 10,000 draws):

| Settings | Multiplier draws | `deflated_sharpe` in all | `pbo` (12,870 splits) |
|---:|---:|---:|---:|
| 5,000 | 0.9 s (design: 1.5 s) | 1.4 s | 0.9 s (design: 2.3 s) |
| 20,000 | 3.5 s (design: 5.0 s) | 4.2 s | 4.0 s (design: 8.8 s) |

**Planted bugs, each caught and then reverted** (§6's list, then mutants a review found surviving):

| Planted bug | Caught by |
|---|---|
| The training window includes the first test period | the no-lookahead tests (picks unchanged by later returns; the selection sees training rows only) |
| Ties broken by the last setting | the hand case with tied Sharpe ratios |
| CSCV's halves swapped | the reference implementation, split by split. PBO itself doesn't move: by symmetry, swapping the halves only permutes the splits. So §6's expectation (PBO rising to about 1) belongs to the next bug. |
| The out-of-sample rank inverted (1 = best) | the reference implementation, and the planted edge (PBO rises to about 1) |
| Annualised Sharpe ratios put into PSR | the comparison with `stats()`'s Lo interval, the known-answer DSR test and the calibration |
| Excess kurtosis in place of kurtosis | the normal-moments test and the known-answer DSR test |
| Duplicates counted in N | the dedupe tests and the known-answer DSR test |
| The switching cost charged at the end of the test window | the hand case with two settings holding opposite positions |
| e(N − 1) or e(N + 1) in SR₀ | the known-answer DSR test, through `deflated_sharpe` with duplicate and flat columns |
| p_max without the +1 | the known-answer DSR test, and a strong edge whose p_max must be exactly 1/(B + 1) |
| `np.polyfit`'s axes swapped in the degradation fit | the reference implementation's slope and intercept |
| `walk_forward`'s `stats` ignoring `periods=` | the reported Sharpe against the series' own, annualised |
| √(T·T) in place of √(T(T − 1)) in the draws | the first chunk of draws recomputed from the generator |
| The serial correction applied to `dsr` | the known-answer DSR test (`dsr` doesn't change with `block`) |
| A duration mixed with a number of periods accepted | the refusal test |

§6's other planted bugs (rows in completion order, a layout shared between settings) belong to phase 2's sweep.

## 13. Phase 2 as built

LUC-68. `weir.sweep` and `SweepResult` live in `python/weir/sweep.py`, exported as `weir.sweep` and `weir.SweepResult`. Nothing in the IR, the Rust engine or the C ABI changed (D14). The tests are `tests/test_sweep.py`, with the factories in `tests/sweep_factories.py` (a module of their own so that `spawn` workers can import them); they run in about 10 s. The benchmark is `bench/sweep_bench.py`, its results in [`bench/results.md`](../../bench/results.md#parameter-sweeps-design-0017-phase-2).

**As specified:** D1's factories, §4.1's grid order (the last key varies fastest) and row order, the fingerprint dedupe with `same_as`, D2's worker processes with `"threads:n"` for small sweeps, D6's per-period returns, D13's equality, D16's kept data with the top-`keep` curves, and `table`, `returns`, `result(i)`, `program(i)`, `curve(i)`, `best()` and `report()`.

```python
weir.sweep(make, data=None, *, grid=None, settings=None, reference=None, score=None, periods=252, freq="B",
           workers=None, start_method=None, chunk=None, keep=20, engine=None, errors="record", columns=None)
```

**Choices the design left open, or that differ from it:**

- **The prepare/run split.** `compiler.Layout` holds the data as the engine reads it: one instrument's columns, or a panel's columns in LUC-57's long layout (present rows only, timestamp-major, with `to_engine`'s rows), never a dense grid. `Signal._prepare(data, cols)` lays it out, and `Signal._run(layout, engine)` returns the engine's raw outputs. `Signal.backtest`, `Strategy.backtest` and every panel backtest are now prepare + run, with the same checks in the same order (the program is still compiled before the data is read) and the same warning stack levels. `Portfolio.backtest` is untouched, to stay out of LUC-47's way. It only gained a `_columns` override that adds the single-instrument delisting default, which `_backtest_one` already added.
- **Extra columns** for every setting go in `columns=` (a dict), not as keyword arguments, because a column named `keep` or `freq` would collide with the sweep's own arguments.
- **Workers.** The default is one process per CPU. `workers=1` runs every setting in this process, with no pool. **The start method is `fork` only on Linux.** macOS and Windows use `spawn`: macOS's system libraries are not fork-safe, which is why Python made spawn its default there, and Windows has no fork. Under `spawn`, `make`, `score`, the data and `columns` are pickled. They are checked before the pool starts, and the error says the factory must be a top-level function or the sweep should use threads or `workers=1`. Under `fork` any function works.
- **The data under `spawn` is pickled once per worker** (the pool's initializer), not written to `multiprocessing.shared_memory`. Each worker then lays it out once. So under spawn the data is held once per worker: 4.5 MB for §5.2's 15-minute row and 24 MB for the daily panel, small next to one setting's outputs. Shared memory buys little until phase 5's intraday panels (2.4 GB of dense inputs today), and its segments behave differently on Windows (a segment disappears when its last handle closes). Phase 5 revisits it with LUC-57's long layout. Under `fork` the parent lays out the first setting's data before the pool starts, and the workers share it copy-on-write.
- **Each setting is compiled twice:** in the parent, because the dedupe needs the program text before anything runs, and again in the worker, because a compiled program holds the user's function (usually a closure) and can't be sent to a process. This costs 2–4 ms per setting, and the parent's compiling overlaps with the workers' running: distinct settings are dispatched as they are found. With threads, and with `workers=1`, the parent's compiled program is used and nothing is compiled twice.
- **The dedupe key** is the program's fingerprint, the SHA-256 of its text, the fields the results read from outside the text (the kind, `capital`, `sleeves`, `fills`: they are in the text too, unless a factory changes one after compiling, which a test does), and the digest of the setting's own columns (a SHA-256 of their pickle). So a collision of the 64-bit fingerprint can't merge two programs. This is tested by forcing every fingerprint equal. Two settings with equal programs but different columns are not merged. A program with a timeframe has no IR text yet (design 0018, phase 1) and is never merged. `same_as` names the first row with the program. That row's results, returns and kept curve are copied to the later rows.
- **The shared layout** is cached per process, at most 4 at a time (least recently used). The cache key is the sweep, the program's input names, kinds and ticks, its calendar fields, its class (whose defaults, such as the delisting flags, the layout includes), and the digest of the setting's own columns. Every setting whose program reads the same inputs shares one layout. A setting with columns of its own gets its own layout.
- **Dispatch.** Distinct settings are buffered into windows of 4 tasks per worker, and each window is cut into tasks strided over it, so slow and fast regions of a grid spread over the workers. Tasks hold up to 10 settings (`chunk=`; fewer for a small sweep). At most 2 tasks per worker are in flight. Each result is written into row *i*, never in arrival order, and the strided tasks make arrival order differ from row order even with a single worker process, so the shuffled-workers test catches that bug deterministically.
- **The reduction.**
  - A strategy is reduced from the raw output arrays. `sweep.closed_trades` pairs the broker's events exactly as `trades_from_bars` does. For a panel, it reads every lane's cells lane by lane and orders the trades by entry time, then lane, as `PanelResult.trades` does. The order matters: `stats()`'s profit factor sums the P&L, and floating-point sums depend on order. The check that a trade closes within its own instrument can never fire, because each lane's first event is an entry. It stays as a guard, and the mutant that removes it is equivalent.
  - A portfolio is reduced through `PortfolioResult` itself, built on only the 15 columns it reads. Its episodes depend on its fill ordering, and one implementation of that is better than two. Its runtime warnings (W0904–W0906, and W0907 for `fills="close"`, which `Portfolio.backtest` raises) are raised as a backtest would, and then gathered like every other warning (below).
  - A signal's row comes from its score: `score(backtest output)` is the setting's return column, as given (not resampled), and the table has `sharpe`, `sharpe_lo`, `sharpe_hi` (Lo's interval, annualised with `periods`), `score_mean` and `periods`.
- **`stats()` is called as is, with a faster resample.** Profiling the daily panel showed pandas spending 10 ms per `resample("B")` building business-day bins one date at a time. `stats()` resamples three times per setting and the returns once more, so the bins cost more than the rest of the reduction. `weir.research.stats` is now a wrapper around `research._stats`, which takes an optional `last=` in place of `e.resample(freq).last()`. The sweep passes `sweep._Last`, which gets each index's bins from pandas once and then picks the same element `last()` picks (the bin's last non-NaN value). The resampled series is therefore the same, bit for bit, and so is everything `stats()` computes from it. An index out of time order goes to pandas every time. The public `stats()` didn't change, and the row tests compare against the plain `Result.stats()`.
- **Kept data (D16).**
  - Each setting's `stats()` row is kept.
  - Its per-period returns are written into one periods × settings float64 matrix (column-major) as results arrive, so returns are never held twice. A setting whose own columns change the timestamps is aligned on the union of the grids, and its trade counts move with it.
  - **Differs from D16: the closed trades themselves are not kept, only how many closed in each period.** They are stored sparse, as int32 pairs of (period, count), and `trade_counts()` builds `walk_forward`'s `trades=` matrix from them. The first full measurement kept each trade's exit period and P&L as D16 says. On the daily panel, UT Bot closes tens of thousands of trades per setting over 200 instruments, about 0.5 MB, and the parent reached 3.7 GB at 5,000 settings (20,000 would have needed about 10 GB). Nothing in phases 2 and 3 reads a trade's P&L after `stats()` (D11's `min_trades` reads counts per window), and `result(i).trades` reruns any setting's trades bit for bit.
- **The top `keep` curves** are ranked by Sharpe, ties to the first row. A NaN Sharpe is never kept. Each task carries the parent's current threshold, and each worker process keeps its own bounded heap of keys, so a curve is sent only if it can still make the top. The parent merges them and drops the curves that fall out. A duplicate's `curve(i)` is its original's. `kept` lists the rows, best first.
- **Errors.**
  - A factory that raises, a program that fails to compile, or a setting whose kind differs from the first is recorded in the parent.
  - A run-time error, such as more instruments than sleeves, is recorded in the worker as text.
  - With `errors="raise"`, the parent reruns the failing setting alone to raise its own exception.
  - A signal sweep without `score=` and a parameter named like a table column are the sweep's own mistakes, and raise at once.
- **Warnings** are collected per setting in worker processes and in `workers=1`. They are shown once per code at the end of the sweep (once per text for a message without a code), with the first setting that gave it and how many did: "W0910: … [setting 3, and 41 more of the sweep's settings]". W0901 and W0902 read the program as well as the data, so each program checks them even on a shared layout. Threads leave warnings to Python's filters, because `warnings.catch_warnings` is process-wide.
- **A ruined setting** (LUC-69: equity at or below zero; `stats()`'s `ruined` is that bar's label) has its row from `stats()` as it is: Sharpe, its interval and `halves` up to the ruin, and a drawdown of −100%. Its `ruined` column holds the label (an object column, None when not ruined). **In `returns`, its ruin period is −1.0 (−100%) and every later period 0.0**, because the account is gone and earns nothing. DSR, PBO and walk-forward read that series, so a Sharpe ratio computed from the column can differ from the table's, which stops at the ruin. Kept equity curves are the per-bar equity, unchanged. The cached resample bins are bounded (16 indexes per layout), because each ruin truncates the equity at its own bar.
- **A script without `if __name__ == "__main__":`.** Under `spawn` each worker imports the main script, so an unguarded script starts the sweep again inside the worker. The worker refuses at once, before making a pool of its own: it checks `multiprocessing`'s own flag for a process still importing the main script (`current_process()._inheriting`). That makes the worker die, and the parent raises a `RuntimeError` that names the guard.
- **The worker's context is not sent through the pipe the worker is started with.** Starting a spawned worker writes its process object (the pool's initializer and its arguments) into a pipe, and the worker reads it only after importing the main script. On Windows and on Python 3.11, the parent still holds that pipe's read end while it writes. So when the object is larger than the pipe's buffer and the worker dies first, the write never fails; the parent blocks for ever. That was the hang CI saw on Windows, and that Linux showed on Python 3.11 once the test's data outgrew the buffer. Under `spawn`, the parent therefore pickles the context (`make`, `score`, the data, `columns`) to a temporary file once. The initializer gets only the file's path, and each worker reads the file and closes it in the pool's initializer. The file (created by `mkstemp`, readable by its owner only) is removed when the pool closes, by `_start` itself if writing it or starting the pool fails (Windows refuses more than 61 workers, say), and by a `weakref.finalize` if the sweep is collected without closing. Windows doesn't clean its temporary directory, so all three matter. Under `fork` nothing is pickled.
- **A dead worker** (a `BrokenProcessPool`, or an `OSError` such as a broken pipe at submit) raises the same `RuntimeError`, and on any failure the pool is shut down without waiting and its live workers are terminated. The test runs an unguarded script under `spawn` with data larger than a pipe's buffer and a 60-second limit. It checks the worker's refusal and the parent's message, and it hung on Python 3.11 before the context moved to a file. Any other dead worker raises a `RuntimeError` saying it may have run out of memory.
- **`reference=`** is a dict matched by equality against the settings. A reference that is not among them is appended as the last row: it was tried, so it counts as a trial. `percentile(i)` is the share of the other settings with a lower Sharpe, as `random_entry_control` reports.
- **The table** has the parameters, `stats()`'s keys (`halves` as a tuple, `trades` as nullable integers), `fingerprint` as 16 hex digits, `same_as` (nullable integers) and `error` (text or None).
- **Phase 3's switching cost** (D11, §4.5) needs each selected setting's holdings at the window boundaries. The sweep doesn't keep holdings, so phase 3 reruns the selected settings (at most one per window), as §4.5 plans, or keeps per-setting holdings at the boundaries, which a sweep doesn't know until walk-forward's windows are chosen.
- **`report()`** returns a pandas Series. Walk-forward is included when `train=` and `test=` are given, with no switching cost yet; phase 3 derives it from the settings' holdings. The best-vs-best random-entry control is phase 3's too. A statistic that can't be computed, such as one with fewer than 30 periods, is NaN, with the reason under `notes`. `deflated_sharpe()`, `pbo()` and `walk_forward()` are the `weir.research` functions on the rows that ran. `walk_forward` gets `trade_counts()` for `min_trades` and the reference as its `reference=`.

**Measurements** (bench/sweep_bench.py, Rust engine, a 4-vCPU cloud VM, 4 workers forked; synthetic random walks shaped like §5.2's rows; UT Bot's strategy, reversing, 0.04% commission, 100% of equity, over a random search of its key and ATR period):

| Sweep (§5.2's row) | Time, 4 workers | Per setting | Design's estimate | Parent's peak: sweep / with `report()` | Largest worker |
|---|---:|---:|---|---:|---:|
| 2,000 settings × 1 instrument × 4 years of 15-minute bars (140,256 bars) | **11.9 s** | 6.0 ms | 11 s with a lean reduction | **193 MB** / 282 MB | 110 MB |
| 5,000 settings × 200 instruments × 10 years daily, sleeves (484,375 rows) | **257 s** | 51.5 ms | about 3.5 min | **359 MB** / 584 MB | 325 MB |
| 20,000 settings, the same panel | **1,042 s** | 52.1 ms | about 14 min | **1,046 MB** / 1,967 MB | 332 MB |

The panel rows run on LUC-57's long layout (merged before this phase): the present rows only, through `batch_panel_long`, with no timestamps × instruments grid in the layout or the outputs. On the dense layout, before LUC-57 merged, they took 213 s and 834 s, with workers peaking at 340 and 347 MB. The long entry point costs this panel about 165 ms of engine time per setting against the dense one's 130 ms, which is where the difference comes from. The daily panel is 92% present, so the long layout saves little memory here; it is what makes phase 5's intraday panels (15% present) possible.

The design estimated memory for the whole machine: under 200 MB, about 1.1 GB and about 1.4 GB. The parent's 1,046 MB at 20,000 settings includes 398 MB of returns. The four forked workers share the parent's pages copy-on-write, so each worker's resident set (325–332 MB on the panel) overstates what it adds. `report()` adds about two copies of the returns matrix, because the phase-1 statistics copy it (NaN read as zero, duplicate columns dropped). `SweepResult` itself no longer copies it when every row ran.

§5.2's last row, 100 settings on the 15-minute panel of case study 3b, is phase 5's (LUC-57's long layout is now in, its output selection is not) and was not run. Per setting, profiled on one process:
- **15-minute bars:** the engine takes 10 ms, the reduction 12 ms (8.5 ms of it `stats()`'s three resamples, before the cached bins), and compiling 3.5 ms (twice under processes).
- **Daily panel:** the engine takes about 165 ms on the long layout (130 ms on the dense one). The reduction took 66 ms before the cached bins (40 ms of it pandas building business-day bins) and takes 31 ms now. On the long layout, a panel's trades are read from its fill rows only, put in lane order: reading six whole columns lane by lane cost 19 ms per setting.

**Planted bugs, each caught and then reverted** (planted in `sweep.py`, then run against `tests/test_sweep.py`):

| Planted bug | Caught by |
|---|---|
| Rows assembled in completion order (§6) | the shuffled-workers test (2 processes; also the inline row tests, where duplicates shift the arrival order) |
| A layout shared between settings with different inputs (§6) | the row test of settings with their own columns |
| Panel trades in lane order instead of entry-time order | the panel row tests (trade P&L, profit factor) |
| A bin's first value instead of its last in the cached resample | the panel row tests |
| A single instrument with sleeves reduced with `capital` instead of `capital / sleeves` | the single-instrument sleeves row test |
| A duplicate's returns not copied from its original | the panel row tests |
| The dedupe ignoring the setting's own columns | the row test of settings with their own columns |
| The dedupe by fingerprint alone | the row test of settings with their own columns (same text, different columns); the forced-collision test |
| The layout key without the input set (the same columns in another order share one layout) | the row test of settings whose programs read the same columns in another order, or fewer of them |
| A ruined setting's returns left as computed, or not zeroed after the ruin | the ruined-settings row test |
| Some rows turned into errors | the row tests, which check that a row fails in the sweep exactly when it fails alone |
| A trade closing across instruments (the lane check removed) | not caught: an equivalent mutant, since each lane's first event is an entry |

The first two are also kept as tests (`PlantedBugs`), planted with `mock`.

## 14. Phase 5 as built

LUC-77. The output selection on LUC-57's long entry point, `weir.sweep` using it for panels, §5.2's fifth row measured, and case study 3b's strategies swept. The Rust engine's run is unchanged: the selection only decides which columns the scatter at the end writes. Nothing in the IR changed (D14), and no saved program's outputs moved.

**Code.**

- **Rust** (`weir-signals`): `Program::backtest_panel_long_outputs(inputs, row, lane, lanes, rows, outputs, out)`, with `TickError::OutputIndex` for an index that is not an output. `backtest_panel_long` keeps its signature and its code path: both call one private `panel_long`, the existing function with no selection. `panel::run_long` takes the selection, and `execute` (the node loop) doesn't see it.
- **C** (`weir-capi`, `weir.h`): `weir_panel_batch_long_outputs(program, columns, n_columns, row, lane, cells, lanes, rows, outputs, n_outputs, out, err, err_len, overflow)`, a new function; `weir_panel_batch_long` is unchanged. Documented in the header's comments and in `docs/rust.md`.
- **Python:** `batch_panel_long(..., outputs=None)` on both engines (`PyProgram` computes every output and returns the selected rows; `RustProgram` calls the new C function), checked by one `engine_py.output_selection` with the Rust engine's message. `Signal._run(layout, eng, outputs=None)`: a panel stores only the selected rows, one instrument is sliced from the full run. Without `outputs=`, `_run` makes exactly the call it made before.
- **The sweep** (`sweep.py`, kept to the selection): `_outputs(prog, layout)` names the columns `reduce_outputs` reads, `_run_one` passes them to `_run`, and `reduce_outputs(..., outputs=)` finds each column by its place in the selection (`_positions`). Nothing else in the sweep, and nothing `weir.research.stats` calls, changed.
- **Bench:** `bench/intraday_panel_sweep_bench.py`. **Case study:** `case-studies/crypto-intraday/sweeps.py`, `sweep_results.txt` and a README section.

**Choices the design left open, or that differ from it:**

- **What is kept is D16's, so the columns are the reduction's, not §5.2's four.** For a panel strategy: `account_equity` (the per-period returns, `stats()` and the kept curves) and `entry_price`, `exit_price`, `exit_reason`, `trade_pnl`, from which `closed_trades` pairs the trades (`stats()`'s trade count, win rate and profit factor, and the trades closed per period that walk-forward's `min_trades` reads). A reversing strategy's broker (design 0016) adds `exit2_price` and `exit2_pnl`. So 5 columns of a non-reversing strategy's 17 and 7 of a reversing one's 20. §5.2 named position among the four: nothing D16 keeps reads it, so it is not stored.
- **Portfolios are selected too:** the 15 columns `PortfolioResult` reads, of the portfolio's 25.
- **Not selected:** one instrument (it doesn't run through the long entry point, and its outputs are 140,000 rows, not 7.5 million) and signals (the score receives the signal's whole output). A strategy without sleeves on a panel gets no selection, so the reduction raises its own error, as before.
- **The run's working memory is not reduced.** "Computed but not stored" is what was built. A version that also handed an unselected output's column back for reuse after its last reader (a selection-aware buffer plan) was built, tested and dropped: on case study 3b's UT Bot it saved nothing measurable, because the run peaks at the broker node, which writes its 15 columns at once. The worker's peak is the engine's working set (see the measurements), and only a panel schedule blocked in time (0004 §9) would bring that down.
- **Spawned workers** (macOS, Windows) still get the data pickled once each, as phase 2 decided; §13 left shared memory for this phase to revisit. On 3b's panel the data is 579 MB in pandas and the layout 190 MB, so under `spawn` each worker holds its own copy, about 0.8 GB more per worker than under `fork`. Shared memory would remove that, at the cost of the Windows behaviour §13 describes; it was not built.
- **The selection is checked before the run, on both engines, with the same message:** an index outside the outputs is refused (`ValueError` in Python, `TickError::OutputIndex` in Rust, `WEIR_REJECTED` in C). An index may repeat, and an empty selection runs everything and stores nothing.

**Tests.**

- **Rust** (`panel_tests.rs`, `portfolio_tests.rs`): random selections (one output, the last, every output reversed, repeats, random subsets in random order) on the golden panels, the `cs` programs and the plain programs on random panels, the panel strategy with sleeves at 100%, 92%, 50% and 15% presence, and random portfolios at every presence. Every selected column equals, bit for bit, the same output of `backtest_panel_long` on the same cells and of `backtest_panel` on the dense grid, and the overflow reports are equal. The sweep's own columns are checked on 40 panels, the account alone (the brokers unselected, but read by `cs_account`) on 20, and the refusals with their order. A doctest in `lib.rs`.
- **C** (`smoke.c`, as CI runs it): random long panels (6 lanes listing and delisting at random, a fifth of bars missing, lanes shuffled within each row) for the golden sleeve strategy and the golden `cs` program, 40 each, with random selections: every stored value equals the full call's, bit for bit, the overflow report is the same, and an index past the outputs and a NULL selection are rejected.
- **Python** (`tests/test_output_selection.py`): the same comparison through both engines' `batch_panel_long` and through `_run`, on every corpus of the long layout's tests (random panel signals, every `cs_*` op, strategies with sleeves, delistings and gaps, portfolios, reversing strategies), on sparse and dense panels; Rust's selected columns equal Python's. The sweep's table, returns, trade counts and kept curves are identical with and without the selection (`sweep._outputs` returning None) on long and wide panels, strategies, two-exit strategies and portfolios, on both engines and in worker processes; each row still equals its setting alone (D13); and the columns selected are the reduction's. `tests/test_sweep.py` runs unchanged with the selection on. `tests/test_crypto_intraday.py`: the case study's factories give the study's programs at the published settings, text for text, and ATR Trend's per-setting columns are the study's.

**Planted bugs, each caught and then reverted:**

| Planted bug | Caught by |
|---|---|
| A selected output written to the next selected output's column (`Bug::SelectedOutputShifted`, kept as a test) | the Rust selection tests: random programs, portfolios and the sweep's columns |
| An unselected output's node not run, its state skipped (planted by hand in `execute`) | the account alone, which reads the unselected brokers' equity; the random selections on strategies and portfolios |
| The selection ignored by the run when the buffer could hold every output | the random selections (every output reversed is as long as the full run) |
| The index check off by one (`>` for `>=`) | the refusal test |
| The C call rotating the selection by one | the C smoke test (77 failed checks) |
| An engine ignoring the selection (Python and Rust, planted with `mock`, kept as a test) | the engine comparisons and the sweep's table |
| The sweep selecting a sleeve's `equity` for the account's (kept as a test) | the sweep's table with and without the selection |
| The reduction reading a selected output by its index instead of its place (kept as a test) | the sweep's table, on strategies and on portfolios |
| An unselected output's column handed back for reuse before its last reader (in the dropped buffer plan) | the random programs' selections; not the golden strategy alone, whose next node took a column nobody read later |

**Measurements** (`bench/intraday_panel_sweep_bench.py`, [`bench/results.md`](../../bench/results.md#intraday-panel-sweeps-design-0017-phase-5); a 4-vCPU cloud VM with 15 GB, Rust engine, forked workers). §5.2's fifth row on case study 3b's own panel: 7,527,026 bars, 239,464 timestamps × 208 coins, 15.1% present. 100 settings of the study's UT Bot (long-only, sleeves), a random search of key and ATR period.

| Sweep | Time | Per setting | Design's estimate | Parent's peak (data) | Largest worker |
|---|---:|---:|---|---:|---:|
| 100 settings, 1 worker | **281 s** | 2.81 s | 230 s | 3,030 MB (760 MB) | |
| 100 settings, 4 workers | **82 s** | 0.82 s | about 65 s | 854 MB (760 MB) | **2,998 MB** |
| Without the selection, 1 worker (10 settings) | 33 s | 3.34 s | | 3,685 MB | |
| Without the selection, 4 workers (20 settings) | 18 s | 0.88 s | | 853 MB | 3,676 MB |

- **Time:** 22% and 26% over the design's estimate, which scaled the single-instrument cost per bar. The panel's engine call takes 2.6 s per setting (350 ns per bar, the daily panel's rate on the long layout); the reduction adds about 1 s. Four workers run 3.4× faster than one.
- **Memory:** the design estimated 1.0 GB of outputs per worker on the long layout and 0.24 GB with the selection. Those are what the outputs take: 976 MB for UT Bot's 17 columns, 287 MB for the 5 selected. But a worker's peak is set by the engine's working set, 1.72 GB whatever is stored (the bench's `--stages`: the engine call's peak minus the stored outputs; by the sizes `run_long` allocates, the 7 inputs gathered lane by lane, the layout's indices, and a 57 MB column for each live node, the broker's 15 at once). So one setting peaks at 2.0 GB above the shared layout with the selection, against 2.7 GB without: the selection saves a quarter, not three quarters. With 4 workers the machine stays near 10 GB, within this VM; without the selection it would need about 2.7 GB more.

**Case study 3b swept** (`case-studies/crypto-intraday/sweeps.py`):

The study's two strategies on the whole 208-coin panel, each over a grid around its published setting fixed before the first run: UT Bot (long-only, no costs) on key 0.5–4.0 by 0.25 × ATR period 5–30 (§7.3's 390 settings), and ATR Trend + MA (0.04% commission) on EMA 50–200 by 25 × band 2.0–4.0 by 0.5 × ATR length 7 and 14 (70 settings; §7.3's ten ATR lengths would be 350, and each setting's stop and target columns are a 10 s Python loop over the 7.5 million bars, run twice per setting). Walk-forward anchored, 365 days of first training, 90-day tests, at least 10 trades, no switching cost (phase 3). The factories give the study's programs at the published settings, text for text, and the published rows reproduce the study's account numbers.

| | UT Bot | ATR Trend + MA |
|---|---|---|
| Published setting: Sharpe (95% CI), percentile | −0.07 (−0.82 to +0.68), 51% | −0.74 (−1.49 to +0.01), 36% |
| Best setting: Sharpe (naive 95% CI) | +0.36 (−0.39 to +1.11), key 4.0, ATR 9 | −0.00 (−0.75 to +0.75), EMA 200, band 4.0, ATR 7 |
| N, N_eff | 390, 45.9 | 70, 6.2 |
| DSR / `dsr_eff` | 0.40 / 0.52 | 0.01 / 0.11 |
| Max-statistic p | 0.48 | 0.94 |
| PBO (S = 16) | 0.32 | 0.09 |
| Walk-forward out of sample (24 windows) | +0.36 (−0.45 to +1.17), 3 distinct picks | −0.43 (−1.24 to +0.38), 5 distinct picks |
| Sweep time | 5.0 min on 4 workers | 19.4 min on 2 workers |

No setting of either strategy has an interval above zero, and every selection-adjusted statistic agrees. Both best settings sit at the edge of their grids, where the strategy trades least (UT Bot's trades fall from about 296,000 at the published key to 37,000 at key 4). The low PBOs are D10's caveat in practice: the ranking follows trade frequency, which persists across periods, so the in-sample winner stays near the top out of sample without having an edge. ATR Trend's sweep took 19 minutes for 70 settings, against UT Bot's 5 for 390: its time is the per-setting columns (computed in the parent for the dedupe and again in a worker), and each of those settings has its own layout, which is why it ran on 2 workers (4.6 GB each) instead of 4.

## 15. Phase 3 as built

LUC-76. The composition lives in `python/weir/sweep.py`: `SweepResult.walk_forward` with switching costs from holdings (`_cost_spec`, `_Holdings`, `_SwitchCost`), `SweepResult.random_entry_control`, and `program(i)` marking its program for W0908. `weir.research.random_entry_control` was split into `_entry_plan`, `_entry_column` and `_ranked` so the sweep's control draws its entries with the same code; its runs are unchanged, bit for bit (checked on single instruments, long and wide panels before and after the split). W0908 is raised in `weir.research` and explained in `diagnostics.py`. `weir.research.walk_forward` now says which switching cost it used. Nothing in the IR, the Rust engine or the C ABI changed (D14). The tests are `tests/test_sweep_composition.py` (32 tests, about 15 s), with the hand-case factories in `tests/sweep_factories.py`.

```python
sw.walk_forward(train, test, min_trades=0, switch_cost=<holdings; none for a signal>, **walk_forward's options)
sw.random_entry_control(runs=100, sample=200, *, seed=0, start=0, workers=None, start_method=None)
sw.report(..., switch_cost=<as walk_forward>, control_runs=None, control_sample=200, workers=None)
```

**As specified:** §4.5's switching cost from the units each pick holds at the boundary close, with the strategy's own `Costs`, the picks rerun alone (at most once each per `walk_forward` call). §4.6's control: a seeded sample of *m* = min(`sample`, N) settings (`sample=None` for all), random entries per sampled setting with its own count and sides, a generator per (`seed`, run, setting), each run's maximum over the sample, and the real best among the same sample ranked against those maxima. Portfolios and signals are refused. W0908 on `random_entry_control` of a setting taken from a sweep.

**Choices the design left open, or that differ from it:**

- **Which account switches, and at what size.** §4.5's formula, Σᵢ cost(|uᵢ(n_k) − uᵢ(n_{k−1})| · closeᵢ) / equity, subtracts the units of two different accounts: each setting's full run has its own equity at the boundary. As built, the account that switches is the old pick's, since the spliced series is its returns up to the boundary. The new pick's units are scaled to that account's equity, u(n_k) · E(n_{k−1}) / E(n_k), and the cost is divided by E(n_{k−1}). That is the position whose percentage returns the splice uses after the boundary, so the cost and the series describe one account. From cash, the account is the new pick's own (nothing to scale). To cash, the old pick's units are sold. **The design is ambiguous here, and the owner may prefer another convention** (for example, the new pick's units unscaled, which would be what `units(n)` sizing literally holds, but would not match the spliced returns).
- **Units of different point values** are compared as exposure (units × point value), and the trade is in the deployed strategy's contracts.
- **Whose costs.** The new pick's (the strategy deployed at the boundary); the old pick's when switching to cash. "The strategy's own costs" is the same for every setting unless the costs are a swept parameter, which the design doesn't address.
- **The cost of the trade** is what the broker charges a fill: the commission (rate × notional at the fill price, per unit, per order) with the fill price the close moved by the adverse move against the trade, plus the adverse move (slippage + half spread) on every unit. The numbers are read from the compiled program's broker or portfolio node, so a tick grid and a point value are the engine's own. **Orders:** one per instrument whose units change. When a strategy's position changes sign it is two, a close and an open, as the strategy broker fills a reversal. A portfolio's is one, because the portfolio broker fills each instrument once per row whatever the sign. The design doesn't say how many orders a switch is.
- **The boundary close** is the last bar whose period comes before the test window's first period (the bar whose equity the window's first return starts from). Each instrument's price is its last finite close up to that bar (a portfolio's `mark`), its units those after that bar's close, and the equity the last finite one. An account at or below zero equity (ruined, LUC-69) holds nothing.
- **The holdings are read from raw outputs**, by `_prepare` and `_run` (no `Result`), once per distinct pick per call. On 140,256 15-minute bars, 10 picks took 0.28 s (about 27 ms each) against 0.011 s without costs. A panel's outputs are in the long table's row order and its input columns in the engine's (timestamp-major), so the close is read with the engine's own rows; reading it in the outputs' order was a real bug, caught while building by the no-lookahead test (a close from after the boundary leaked in).
- **The default.** `SweepResult.walk_forward` and `report()` now charge holdings costs by default for strategies and portfolios, so their walk-forward numbers differ from phase 2's for the same call. A signal has no holdings: its default is no cost, and `switch_cost="holdings"` is refused. A number or a function is used as given, and None charges nothing. The result's `switch_cost_model` is `"holdings"`, `"given"` or `"none"`, in both `SweepResult.walk_forward` and `weir.research.walk_forward`, which refuses `"holdings"` (it has no runs to read). With holdings, `windows` also has `switch_traded` (the notional traded over equity) and `switch_orders`.
- **The control's sample** is drawn from the distinct programs that ran (no `error`, no `same_as`), with `np.random.default_rng(seed).choice(..., replace=False)`, and sorted into table order. The design says "distinct settings". Two programs that differ but trade identically are both kept: they are different programs, so their random runs can differ.
- **The control's draws** use `random_entry_control`'s own statement, `entry[rng.choice(rows)] = rng.permutation(sides)`, so per instrument the sides' order is drawn before the rows (Python evaluates the right side first). The generator for run *j* and setting *n* is `default_rng([seed, j, n])`, with *n* the setting's row in the table, so the draws depend on neither the workers nor which other settings were sampled.
- **Each random run is a full `with_entries().backtest()` and `stats()`**, exactly what `random_entry_control` does, not the sweep's raw reduction, so a run's Sharpe ratio is the existing control's for the same entries. Measured on 140,256 15-minute bars (one instrument, test_orders' strategies): 30.7 ms per backtest on one process, 9.7 ms on four. §4.6 estimated 14 ms on four, so 100 runs × 200 settings take about 3.2 minutes here. A run where every sampled Sharpe ratio is NaN is dropped, as `random_entry_control` drops NaN runs. Sampled settings without entries are skipped (`with_entries` counts the others), and `backtests` counts the backtests run.
- **Workers** are the sweep's: processes (fork on Linux; spawn elsewhere, with the context in a temporary file as in phase 2), `"threads:n"`, or 1. A task is one sampled setting with all its runs. In processes and in `workers=1`, warnings are gathered and shown once per code, as the sweep shows them. Threads leave warnings to Python's filters, as the sweep's threads do: `warnings.catch_warnings` changes process-wide state, and threads entering it at once left a filter behind and the display pointing at a dead list, which silenced every later warning in the process (found in review, now a test). The first failing task stops the rest: queued tasks are cancelled, live worker processes are terminated, and then the workers and the pool's management thread are joined (`_stop_pool`, which phase 2's dispatcher now uses too). On threads, the queued tasks are cancelled and the running ones, at most one setting per thread, are waited for: a thread can't be stopped, and one left running when a later pool forks is the same deadlock (Python warns "this process is multi-threaded, use of fork() may lead to deadlocks"). Shutting a pool down without waiting leaves that thread running, and a later `fork` can copy a lock it holds: in review, a forked control after failed ones hung in 3 of 4 long loops, and here 3 of 5 loops of 200 hung. A failed pool's workers could also still be listed as alive just after the call. Both were found in review.
- **"The docstring prints the estimate before starting"** (§4.6) is ambiguous: a docstring can't print, and the sentence appears twice. As built, the docstring states the cost (`runs` backtests per sampled setting with entries, and §4.6's estimates), the result counts `backtests`, and nothing is printed.
- **`report()`** includes the control only with `control_runs=`: the design lists it in the report, but it is thousands of backtests, so it is off by default.
- **W0908** is raised by `weir.research.random_entry_control` when its strategy came from `sw.program(i)` and the sweep ran more than one distinct program. N in the message is that number. `sw.program(reference)` doesn't warn: the published setting was fixed before the sweep, so its percentile isn't biased by the selection. This reading of "one setting picked from a sweep" is a choice. A program built again by calling the factory can't be recognised and doesn't warn. `sw.random_entry_control` never warns. The warning points at the user's call.

**Tests** (`tests/test_sweep_composition.py`):

- **Known answers.** Hand-built settings that enter at the first bar and hold (long, short, several sizes, contracts with point values 5 and 20, prices on a 0.25 tick grid with whole-tick costs), on bars whose prices are known, with picks forced window by window through `select=`: every switching cost is computed in the test from the prices alone, including one switch written out in numbers (long 2 to short 1 at a close of 105). The same for panel strategies and portfolios, from the full results (`sw.result(i)`'s units, closes or marks, and equity), on both engines. A portfolio switching instruments from long to short pays one per-order commission for each. Switches from and to a ruined account, whose broker still reports a position, trade only the healthy pick's units.
- **When the cost is charged.** The first period of a window returns (1 − c)(1 + r) − 1 and every other period is the pick's own return, exactly.
- **No lookahead.** Truncating the data, or moving every price after a cut by a random walk, leaves every earlier out-of-sample return and switching cost unchanged, bit for bit, on single instruments and on a panel, on both engines. A panel is perturbed, not truncated: truncating it would delist an instrument that has a gap, and the delisting rule (LUC-64) would then trade it. The holdings a switch reads equal the full `Result`'s and `PanelResult`'s at the boundary bar.
- **Given costs and models.** A given fraction equals `weir.research.walk_forward`'s series, bit for bit. Zero costs give the no-cost series, bit for bit, with units still traded. Signals charge nothing by default and refuse `"holdings"`.
- **The control.** The sample against the seeded draw, never a repeated program; each run's maximum recomputed independently (single instrument, long and wide panels, both engines); the real best among the sample even when the sweep's best is outside it; the same result with 1 worker, threads, and 2 forked and spawned processes; the single-instrument runs on both engines; settings without entries skipped; refusals. After a threaded control, `warnings.filters` and the display are unchanged and a warning is still shown. A failing setting raises with the pool's workers and management thread gone when the call returns (the control's processes and threads, and the sweep's own failure path). On one thread the queued tasks never start. On processes, one setting failing at once raises in under 3 s while the others would take at least 6 s. 200 failing forked controls and 20 failing forked sweeps, then working ones, run in a child process with a time limit.
- **W0908**, its explanation, the frame it points at, and the cases that don't warn.
- **Rust == Python**, bit for bit, for the out-of-sample series, the windows (costs included) and the control's runs.

**Planted bugs, each caught and then reverted** (planted in the source, then run against `tests/test_sweep_composition.py` and `tests/test_overfitting.py` with `python -B`: a mutant with the same byte size as the original, restored within the same second, otherwise runs again from a stale `.pyc`):

| Planted bug | Caught by |
|---|---|
| The cost charged on the old pick's last period, one period before the switch | the known answers; phase 1's start-of-window test |
| The holdings read at the close of the window's first bar, not the boundary's (kept as a test) | the known answers, the panel and portfolio answers, the holdings test |
| The new pick's holdings used for the old one's (kept as a test) | the known answers |
| The new pick's units not scaled to the switching account | the known answers, the panel and portfolio answers |
| The switching account's equity taken from the new pick | the known answers, the panel and portfolio answers |
| A reversal counted as one order | the known answers |
| The commission at the close, not the fill price | the known answers, the panel and portfolio answers |
| The old pick's costs used for a switch between settings | the point-value and tick answers |
| The adverse move left in ticks | the tick answers |
| A panel's closes read in the outputs' row order (found while building) | the holdings test, the panel answers (first found by the no-lookahead test) |
| Each run compared with one setting's random run, not the sample's best (kept as a test) | the independent recomputation of the runs |
| The run's statistic a mean over the sample, not the maximum | the independent recomputation (single instrument and panels) |
| The real best taken over every setting, not the sample (D12c) | the sample test, the best-vs-best test |
| The generator seeded without the setting, or without the run | the independent recomputation |
| Repeated programs sampled | the sample test |
| The sample drawn unseeded | the sample test, the report test |
| W0908 not raised; or raised for the reference setting too | the W0908 tests |
| A portfolio's reversal charged as two orders (found in review) | the portfolio reversal answer |
| A strategy's reversal charged as one order | the known answers |
| A ruined account's reported units traded at a switch (found in review: no test caught it) | the ruined-account answer |
| Warnings captured on threads (found in review) | the threads test (5 runs of 5) |
| A failure waiting for every queued task (threads) | the cancellation test |
| A threaded failure returning while a thread still runs its setting (found while fixing the review) | the workers test and the cancellation test (no thread left) |
| A failure waiting for every queued task (processes; found in review: no test caught it) | the slow-tasks test |
| A failed pool's management thread and workers not joined (found in review: flaky test, fork deadlock) | the workers test (3 of 3), the slow-tasks test, the fork loop |
| The same in phase 2's dispatcher | the workers test's sweep case (3 of 3) |

Three of them are also kept as tests (`PlantedBugs`), planted with `mock`. The last nine were planted after two reviews, which also found the portfolio's order count, the threads' warnings, and the fork deadlock after a failed pool.

## 16. Phase 4 as built

LUC-78. §7.3 on the TradingView case study: `case-studies/tradingview-strategies/sweeps.py`, its output `sweep_results.txt`, and a README section. Nothing in `python/weir/`, the Rust engine or the C ABI changed. `strategies.trend_targets` takes the trend signal as an optional argument (the script's by default), so each ATR Trend setting gets the stop and target columns of its own trend. The study's own results are unchanged. The tests are `tests/test_tradingview_sweeps.py`, on synthetic data (about 2 s).

**As specified:** §7.3's five grids, written in the code and committed before the full run (874 settings), each centred on the published setting. Reported per strategy: the published setting's Sharpe and percentile, the best setting and its naive interval, N, N_eff, DSR, `dsr_eff`, the max-statistic p-value, PBO (S = 16), walk-forward (anchored, a first training window of 365 days, 90-day tests, switching costs from holdings, phase 3's default), and the best-vs-best random-entry control with 100 runs (run and printed, but not interpreted: see below).

**Choices the design left open, or that differ from it:**

- **The code is in a separate `sweeps.py`**, not a new section of `strategies.py` as §7.3 says, so the study's own script and its output are untouched; `sweep_results.txt` is its output.
- **The factories restate the study's programs** with their constants as parameters, as case study 3b's sweeps do (§14). At the published settings each gives strategies.py's own program, text for text. The script checks that before it runs, and the tests check it too. Other settings give other programs. TASC's limit is written `(100 − offset) / 100`, so 1% gives the same double as the study's literal 0.99.
- **The published rows are checked against the study's backtest after each sweep**, on the same data: the row's `stats()` against the study program's own `backtest().stats()` (every key equal), its rerun equity against strategies.py's run bit for bit, and its trade P&L. strategies.py's own report (its `stats()`) on that data is printed next to them. All five matched on the real data, and the tests repeat it on synthetic data.
- **EWO's paired parameters are strings** (`"40/60"`, `"5/34"`), so the table shows the pairs the grid names.
- **Walk-forward's minimum is 10 trades** in the training window, as in case study 3b. The design doesn't set one.
- **The control's `start` is 50 bars**, the study's own controls' warm-up skip, and its seed 0. The sample is 200 settings, so UT Bot and ATR Trend are sampled (200 of 390 and of 350) and the others are run in full.
- **Each strategy is swept at the costs its own report uses:** UT Bot, EWO and TASC with no costs as published, ATR Trend and Momentum with the scripts' costs. Annualisation is the study's: 365 daily periods for BTC, 252 business days for SPY, NQ and TQQQ.
- **The Yahoo windows.** SPY and TQQQ run from 11 January 2024 and NQ from 18 July 2024, all to 7 December 2026, as fetched on 7 December. That is later than `results.txt`'s window, so their published rows differ from it slightly; `results.txt` is unchanged. Yahoo served 2.4 to 2.9 years of hourly bars, more than its nominal 730 days, so walk-forward gets 6 (NQ) and 8 (SPY, TQQQ) test windows. The Binance archive's 1.9 years give 4. The Binance rows reproduce `results.txt` exactly.
- **"The run needs the owner's machine"** (§7.3) no longer holds: the data comes from the Binance archive and Yahoo in a cloud session, and the whole run takes about 4 minutes on 4 vCPUs (2 s to 30 s per sweep, the rest the statistics and the controls; 20,000 control backtests each for UT Bot and ATR Trend).

**Results** (`sweep_results.txt`):

| | UT Bot | ATR Trend + MA | EWO/RSI | Momentum Sequence | TASC |
|---|---|---|---|---|---|
| Published: Sharpe (95% CI), percentile | −1.02 (−2.43 to +0.40), 12% | −1.41 (−2.82 to +0.01), 8% | +0.10 (−1.03 to +1.23), 32% | +0.74 (−0.51 to +1.99), 8% | +0.67 (−0.46 to +1.80), 92% |
| Best: Sharpe (naive 95% CI) | +1.34 (−0.08 to +2.76) | +1.80 (+0.38 to +3.22) | +0.64 (−0.49 to +1.77) | +1.31 (+0.06 to +2.56) | +0.90 (−0.23 to +2.03) |
| N, N_eff | 390, 10.6 | 350, 14.9 | 45, 31.2 | 25, 25.0 (saturated) | 64, 64.0 (saturated) |
| DSR / `dsr_eff` | 0.14 / 0.61 | 0.22 / 0.71 | 0.37 / 0.41 | 0.92 / 0.80 | 0.68 / 0.64 |
| Max-statistic p | 0.36 | 0.23 | 0.60 | 0.15 | 0.33 |
| PBO | 0.13 | 0.04 | 0.75 | 0.95 | 0.61 |
| Walk-forward out of sample (windows) | +0.95 (−1.10 to +3.00), 4 | +0.46 (−1.59 to +2.50), 4 | −0.36 (−1.75 to +1.04), 8 | −0.69 (−2.33 to +0.95), 6 | +0.68 (−0.72 to +2.08), 8 |

No best setting passes once the search is counted: every DSR is below 0.95 and every max-statistic p-value above 0.05. ATR Trend's and Momentum's best settings have naive intervals above zero, which is §1's bias in practice. N_eff is small for the two BTC grids (10.6 of 390, 14.9 of 350). For Momentum and TASC it is saturated: `_solve_n_eff` returns N when the null's expected maximum is at or above √V · e(N), so N_eff = N there does not mean the settings are independent. For the same reason, `dsr_eff` (PSR against the null's expected maximum, §4.3) is not the DSR formula at N_eff there, and it falls below DSR. The Yahoo rows' statistics move with Yahoo's window, and Momentum's is the closest to the line. PBO again behaves as D10 warns: low (0.04 and 0.13) where the ranking follows one parameter, with no edge behind it.

**The best-vs-best control is not interpreted.** Its figures are in `sweep_results.txt`, with a caveat line. Phase 3's control seeds each setting's random entries separately, by (seed, run, row), so within a run the sampled settings' random returns are nearly independent of each other. The real settings are strongly correlated (N_eff of 10.6 and 14.9 on the BTC grids). The control therefore compares the real best with the best of many more effective trials, which is biased against the real best. That is a flaw in phase 3's design (§15); see the open items below. `python/weir/` is unchanged here.

**Tests** (`tests/test_tradingview_sweeps.py`, about 3 s):

- The factories against strategies.py's programs at the published settings, text for text.
- Momentum's factory against strategies.py's at every setting of its grid (`N_SEQ` set to each length).
- The five grids and published settings, value for value.
- Walk-forward's and the control's settings as constants, and as `run_one` passes them, captured with `mock`: anchored, `"365D"`, `"90D"`, 10 trades and `"holdings"`; 100 runs, a sample of 200, seed 0, start 50. The returned windows are anchored (one training start), and the first test starts a year in.
- Every setting of the EWO, Momentum and TASC grids is a distinct program, and so are samples of UT Bot's and ATR Trend's.
- ATR Trend's per-setting columns equal `trend_targets` at the published setting and differ elsewhere.
- For all five strategies, a sweep's published row equals the study's backtest: `stats()`, equity bit for bit, trade P&L, and strategies.py's own report.
- The script's whole report with the published setting in the middle of the grid (row 4 of 9), found by its parameters.
- `check_row` fails when the study's equity moves by one ulp, when a trade's P&L differs, or when the study's program is another setting's.
- The control is the same with one worker and with two threads.

**Planted bugs, each caught and then reverted** (planted in `sweeps.py`, run with `python -B`; the 11 a review found surviving the first version of the tests):

| Planted bug | Caught by |
|---|---|
| Momentum's stop hard-coded to `lag(low, 5)` (equal at the published setting) | Momentum's factory at every setting |
| TASC's break-even grid 0.25 to 1.25 (right size) | the grid literals |
| Momentum's reward/risk ending at 3.5 | the grid literals |
| EWO's volume factor 0.5 to 0.9 | the grid literals |
| Walk-forward with `switch_cost=None` | the report test (arguments captured, `switch_cost_model`) |
| Rolling walk-forward instead of anchored | the report test (arguments, one training start) |
| A 180-day first training window | the constants, the report test |
| A control sample of 20 | the constants, the report test |
| `check_row` reading row 0 as the published row | the report test (published row 4), the negative test |
| The report printing row 0 as the published setting | the report test |
| `check_row`'s equity check always true | the negative test |

**Open items.**

- **The best-vs-best control's trial-count asymmetry** (LUC-79). Phase 3's control (§4.6, §15) compares the real best of correlated settings with the best of nearly independent random runs, so the two maxima are over different effective numbers of trials. Options for the owner:
  - common random numbers, the same random entry times across the sampled settings within a run, so the random settings are as correlated as the real ones;
  - matching the random maximum's trial count to the real settings' N_eff;
  - per-setting percentiles in place of a maximum.

  Until it is decided, the case study prints the control's figures with a caveat and does not interpret them. §17 confirms the bias on synthetic data, measures these options and two more, and proposes a common rotation of the real entries.

## 17. The best-vs-best control's calibration (LUC-79): a proposal

**Status: a proposal for the owner. Nothing in `python/weir/` has changed.** What is committed: the calibration tests below (`tests/test_control_calibration.py`, with two expected failures that mark the bias) and their factory (`sweep_factories.planted_entries_factory`). The throwaway scripts behind §17.3 are described where they are used and are not committed.

### 17.1 The problem

D12 ranks the real best among *m* sampled settings against the best among the same *m* given random entries, "so both sides are a maximum over the same *m* settings". Being the same *m* settings doesn't make it the same number of trials. The maximum depends on how the settings vary together, and §4.6 only fixes each random setting on its own (its count, its sides, uniform bars). Phase 3 seeds each setting's draws by (seed, run, row) (§15), so within a run the *m* random settings are independent. The real settings of a grid aren't: neighbouring parameters trade almost alike. The control therefore compares the best of a few effective real trials with the best of *m* independent random ones, and it is biased against any strategy whose grid is correlated. That is every grid of a real strategy.

The review of PR #109 measured it on UT Bot (BTC/USDT 15m, the Binance archive; 200 of 390 settings sampled, seed 0, start 50):

| | Value |
|---|---|
| Real Sharpe ratios over the sample: mean, sd, max | −0.30, 0.74, +1.34 |
| Real sample's N_eff (D8); the null's expected maximum, annualised | 8.4; +1.10 |
| Random-entry Sharpe ratios: mean, sd across settings | −0.01, 0.70 |
| Mean correlation of two settings' random Sharpe ratios across runs | 0.001 |
| Runs' maxima over the 200 settings: median | +1.79 |
| The real best beats, against maxima over all 200 (as built) | 0% of runs |
| The real best beats, against maxima over 10 or 20 random settings | 75% or 65% of runs |

So the "0%" in `sweep_results.txt` comes from how the control is built. It says nothing about the entry rule. Read as "the entry rule picks the best setting worse than chance", it would be wrong. The study prints it with a caveat and doesn't interpret it (§16).

### 17.2 Confirmed on synthetic data (committed)

`tests/test_control_calibration.py` builds settings with no edge whose real entries are themselves random. `planted_entries_factory` enters on a per-setting column of ±1 at bars drawn as the control draws them, from `start` to the last bar but one. It exits at the next open, on a driftless daily random walk (`walk_data`). Each real Sharpe ratio is then a draw from the control's own null. A calibrated control ranks the real best at a uniform percentile, 50 on average. Settings can share some of their entries (the same bars and sides). Sharing 18 of 20 correlates their returns about 0.9. A `tag` parameter changes the program's text and nothing it trades, which gives distinct programs that trade identically.

| Test (default size: 6 settings, 12 runs, 20 random walks of 300 bars) | Measured, the control as built | Calibrated | Result |
|---|---|---|---|
| Independent settings: mean percentile of the real best | 48.8 | 50 ± 19.4 (3 se) | passes |
| Correlated settings (18 of 20 entries shared): the same | **12.5** | 50 ± 19.4 | expected failure |
| 8 identical settings, against `random_entry_control` on one of them (2 walks, 40 runs): runs' median minus the single control's, in its sd | **+1.31, +1.38** | 0 ± 0.7 | expected failure |
| The same two walks: the real best's percentile, sweep control / single control | **0% / 28%, 0% / 42%** | equal | (reported) |

With `WEIR_SLOW=1` (10 settings, 30 runs, 100 walks; 3 walks of 100 runs for the identical settings): see §17.6. The computations run in `setUpClass`, so an error is reported as an error and not taken for the expected failure. The suite takes about 27 s. A correct fix makes the two expected failures pass. Python's `unittest` then reports an unexpected success as a failure, so the markers have to come off with the fix.

### 17.3 The options, measured (throwaway)

The fix is a choice of how the random settings depend on each other within a run. Each setting's own null is the same in all of them. Six candidates were run on the same no-edge settings: 16 settings, 40 runs, 1,000 daily bars, 100 random walks per structure (60 for long-only). The script, `calib.py`, used `weir.sweep` and the control's own `_entry_plan` and `_entry_column`. Its rebuild of the current control was checked against `SweepResult.random_entry_control` bit for bit on 3 walks per structure. The structures:

- **independent:** 30 entries each, own bars and sides;
- **equicorrelated:** 27 of 30 entries shared, returns correlated 0.90;
- **blocks:** 4 blocks of 4 settings, 27 of 30 shared within a block, none between (mean correlation 0.18);
- **nested:** each setting takes the first *k* bars of one shared random order, *k* from 10 to 60, as a threshold parameter does (0.74);
- **counts:** *k* from 10 to 60, independent timing (0.00);
- **long-only:** 120 long entries each, independent timing (0.11).

The candidates:

- **current:** as built;
- **crn:** common random numbers. One random order of the bars per run, each setting taking its first *k* (its own count). Longs go to the chosen bars with the smallest shared uniform, so a bar two settings share gets one side for both when their counts of longs allow;
- **rotate:** one circular shift per run, the same for every setting, applied to each setting's **real** entry bars (sides kept), within its room from `start` to the last bar but one;
- **neff_d8:** each run's maximum over a random subset of round(D8's N_eff) settings' current random runs;
- **neff_unit:** the same over *m\** settings, where e(*m\**) = √T × the null's expected maximum. That is the count of independent unit-variance trials, from the real returns' correlation alone, without D8's √V;
- **copula:** a Gaussian copula. Each setting's random Sharpe ratio is taken as N(mean, sd) of its current runs, coupled by the real returns' correlation through §4.3's multiplier draws (2,000).

Each cell: the mean percentile of the real best / the share of walks at or below 5 / at or above 95. With 40 runs a calibrated control gives 50 / 7.3% / 7.3% (3 of 41 ranks each). Three standard errors over 100 walks are ±8.7 on the mean and ±7.8 points on each tail (±11.2 and ±10.1 over long-only's 60). **Bold** is outside them.

| | independent | equicorrelated | blocks | nested | counts | long-only |
|---|---|---|---|---|---|---|
| D8's N_eff; *m\** | 13.0; 14.8 | 14.6; 2.1 | 10.2; 6.3 | 12.1; 2.9 | 12.9; 14.9 | 13.5; 12.1 |
| current | 51.1 / 11 / 9 | **13.0 / 69** / 2 | **33.4 / 31** / 1 | **21.3 / 51** / 4 | 53.6 / 7 / 9 | 47.5 / 8 / 3 |
| crn | **81.4** / 0 / **29** | 56.2 / 1 / 7 | **73.2** / 0 / 15 | 49.7 / 10 / 8 | **76.3** / 0 / **17** | **90.9** / 0 / **45** |
| **rotate** | 50.6 / 12 / 12 | 51.5 / 4 / 10 | 52.1 / 10 / 5 | 54.2 / 5 / 8 | 52.9 / 9 / 9 | 47.2 / 5 / 3 |
| neff_d8 | 55.0 / 10 / **17** | **14.4 / 68** / 2 | 46.0 / **26** / 12 | **27.9 / 43** / 5 | **58.8** / 7 / 13 | 51.8 / 8 / 3 |
| neff_unit | 52.6 / 9 / 11 | 48.9 / 11 / 8 | 53.9 / 10 / 11 | 55.2 / 11 / 11 | 55.8 / 6 / 9 | 54.8 / 0 / 5 |
| copula | 49.1 / 11 / 2 | 47.2 / 7 / 3 | 49.8 / 5 / 1 | 52.6 / 4 / 5 | 51.4 / 5 / 1 | 50.0 / 2 / 2 |

The long-only settings above hold for one bar, so their returns are only 0.11 correlated. A second throwaway check, in plain numpy, used long-only settings held 10 bars (exposure about 0.5, independent timing, returns correlated 0.39; 16 settings, 40 runs, 300 walks). It gave: current 50.1 / 5.7 / 6.3, **copula 64.8 / 0.0** / 4.7, rotate 50.6 / 8.0 / 5.7.

What the numbers say:

- **current** is calibrated only when the settings are independent.
- **crn** couples the random settings by their trade counts alone: settings with similar counts get nearly the same random entries (their random Sharpe ratios correlated 0.76 for independent settings, 0.98 long-only). It is right when the real settings' overlap comes from their counts (nested). It flatters the strategy whenever settings with similar counts trade at different times (independent, blocks, counts, long-only). That is the opposite bias, and as large.
- **neff_d8** doesn't fix it. D8's N_eff is scaled by the observed √V, which already shrinks as settings become correlated (§4.2), so for equicorrelated settings it is close to N. It is the wrong count for a maximum of random settings whose spread isn't shrunk. It came close on UT Bot (§17.1) only because there the real Sharpe ratios' spread (0.74) happens to match the random ones' (0.70).
- **neff_unit** gets the mean about right but not the shape. The real best has a common component the subset maximum lacks, and its ≤ 5 tail runs high in three structures (10 to 11%, against 7.3%; inside this tolerance, but consistently). The count is a whole number, and it rests on the real returns' correlation, which is the copula's weakness below.
- **copula** is close in the main table, but it takes the dependence from the real returns' correlation over time. That correlation includes the overlap of two settings' exposures that happens by chance: long-only settings with independent timing have returns correlated about their exposure. Random settings with independent timing are independent across runs, though (the path is fixed). So the copula over-couples them and flatters long-only strategies (64.8, never ≤ 5). It also replaces the runs by a parametric fit.
- **rotate** is within tolerance everywhere, including the high-exposure check. A common shift keeps exactly how the settings' entries line up with each other, so the random settings depend on each other as the real ones do, whatever made them so. Under the null that the entry pattern is unrelated to the prices and its law doesn't depend on the date, the real entries and their shifted copies are exchangeable, up to the wrap at the room's ends. It needs no estimate of N_eff or of a correlation.

### 17.4 Recommendation: rotate every sampled setting's real entries by one shift per run (D17, to approve)

In run *j* = 1 … `runs`, draw one shift *s_j* and move every sampled setting's real entry bars forward by *s_j* bars, circularly within its room (`start` to the last bar but one), keeping each entry's side. The run's statistic is the maximum Sharpe ratio over the sample, as now. The sample, the real best among it, `start`, the result's keys, `backtests` and the cost (`runs` backtests per sampled setting with entries) are unchanged. So is the signature of `SweepResult.random_entry_control`.

What it keeps that the uniform draw throws away: each setting's exact count, its sides in their real order, its spacing and clustering of entries, and how every setting's entries line up with every other's. What it throws away is the same as now: where the entries sit relative to the prices.

Decisions for the owner:

| # | Question | Recommendation | Alternative |
|---|---|---|---|
| D17a | The coupling | **Common rotation** (above). | (a) **Common random numbers** (LUC-79's option 1): flatters whenever settings with similar counts trade at different times (§17.3). (b) **Maximum over N_eff random settings** (option 2): D8's N_eff is the wrong count; the unit-variance count gets the mean but not the tails. (c) **Gaussian copula:** over-couples long-only strategies. (d) **Per-setting percentiles** (option 3): calibrated per setting, but no longer accounts for the selection, which is D12's purpose. |
| D17b | The single-setting control | **Add `method="uniform"` (default) or `"rotate"` to `weir.research.random_entry_control`** (an API change). Then on identical settings the sweep's control equals `random_entry_control(method="rotate")` bit for bit, as LUC-79 asks. The default stays uniform, so every published control (the case studies' 300-run controls) is unchanged. | Leave it alone. The sweep's control then agrees with the single control on identical settings only in distribution, and only roughly: a shifted pattern and a uniform one are different nulls. Or switch its default to `"rotate"`, which moves every published control's numbers. |
| D17c | The shifts | **Stratified:** *s_j* = ⌊(*u* + *j* − 1)/`runs` × *L*⌋, with *u* uniform from `default_rng(seed)` and *L* the room's length. The shifts are spread evenly, so neighbouring runs aren't near-duplicates. They depend on (seed, *j*) only, never on the row or the workers. For intraday data, an option rounds them to whole sessions, so entries tied to a time of day stay at that time of day. | Independent uniform shifts: simpler, but nearby shifts give nearly the same run when they're closer than a holding period. |
| D17d | Panels | **One shift in timestamps on the panel's grid.** Each instrument's entries move by that many timestamps and wrap within its own listed rows (its room, as `_entry_plan` defines it), so instruments listed over the same span stay in step with each other. That matters for cross-sectional strategies, which enter many instruments at once. | One shift per instrument: breaks a setting's cross-instrument timing, which the real strategy has. |
| D17e | What is shifted | **The bar before each real fill** (the signal bar of a market entry). Shift 0 then gives the real entries back, bit for bit, for market entries. A limit entry is placed as a market signal, as the current control already does, so shift 0 doesn't reproduce a limit strategy. | Shifting the strategy's own signal column: it isn't in the outputs, and reading it would mean a second traced output. |

**Limits, stated in the docstring.** (1) The number of distinct runs is about *L* divided by the holding period: plenty for UT Bot (66,000 bars), about 30 for a daily strategy with 20-day holds over 600 days. The percentile stays unbiased, but more runs than that don't sharpen it. (2) At the room's ends, entries wrap from the end to the start. (3) The null is "the entry pattern, moved in time, does as well". A strategy whose edge is its pattern alone, with no relation to prices (say, trading less often), is not credited for it. That is intended. The uniform null credits the pattern instead.

**Tests for the build** (with §15's machinery):

- the two expected failures in `test_control_calibration.py` pass, and their markers come off;
- identical settings equal `random_entry_control(method="rotate")` bit for bit;
- shift 0 reproduces each setting's real run bit for bit (market entries);
- the result is the same with any number of workers, threads or processes, and with any sample containing a setting (its runs don't depend on the others);
- panels: the shifted entries of two instruments listed over the same span stay in step;
- Rust == Python.

Planted bugs to catch: a shift seeded with the row (the current coupling: the calibration tests); sides permuted (shift 0); no wrap (the room test); one shift per instrument on panels (the panel test); shifts not stratified (a test of the schedule).

**After the build:** rerun the TradingView study's control rows (UT Bot, ATR Trend, EWO, Momentum, TASC) and interpret them (LUC-79's last item). Case study 3b's sweeps (`case-studies/crypto-intraday/sweeps.py`) don't run the control today, so LUC-79's "crypto case studies' control rows" would be new rows there. On UT Bot, §17.1's figures suggest the real best will sit in the middle of the runs, not at 0%. That is a guess, not a measurement.

### 17.5 What changed now

`tests/sweep_factories.py` gains `walk_data`, `planted_entries` and `planted_entries_factory`, and `tests/test_control_calibration.py` is new. D12, §4.6 and §15 describe the control as built and are not edited, apart from a pointer here from §16's open item. `python/weir/` is unchanged.

### 17.6 `WEIR_SLOW=1`

10 settings, 30 runs and 100 random walks for the calibration, and 3 walks of 100 runs for the identical settings. It gives the same picture as the default size:

| | The control as built | Calibrated |
|---|---|---|
| Independent: mean percentile; share ≤ 5 / ≥ 95 | 48.0; 5% / 3% | 50 ± 8.7; 6.5% each (2 of 31 ranks) |
| Correlated (18 of 20 shared): the same | **12.5; 67%** / 3% | 50 ± 8.7 |
| Identical: runs' median minus the single control's, in its sd | **+1.24, +1.31, +1.15** | 0 ± 0.7 |
| Identical: the real best's percentile, sweep / single | **0 / 21, 0 / 40, 0 / 16** | equal |

On correlated settings with no edge, two thirds of the sweeps put the real best at or below the 5th percentile: a rejection rate of 67% at a nominal 5%.
