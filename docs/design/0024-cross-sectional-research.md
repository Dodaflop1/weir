# Design: cross-sectional research operators and a quantile-spread report (LUC-85)

Status: **Approved (owner, 11 Dec 2026)**, with every recommended answer to §8's questions accepted; the answers are recorded there. Proposed in LUC-85 (8 December 2026) and revised the same day after review. **Phases 1 to 3 are built** (IR 28; [§11](#11-phases-1-to-3-as-built)), and phase 4, the report and case study 2 ([§12](#12-phase-4-as-built)). A throwaway prototype (§9, not committed) checked the bucket rule against case study 2 and pandas, compared three winsorising rules on outliers, and measured the regression solve against exact arithmetic.

It extends [design 0004](0004-cross-sectional.md) (`cs_*`, `Category`, `by=`, `among=`), feeds [design 0015](0015-portfolio-broker.md)'s `@portfolio`, and shares the regression conventions of the approved [design 0019](0019-indicators.md) (§3.2 there; on branch `luc-80-indicators-design` until it merges).

## 1. Problem

Factor research on a panel follows the same steps every time:

1. Neutralise the raw signal within a sector or another group.
2. Winsorise it across instruments.
3. Take out the market or size effect with a cross-sectional regression.
4. Sort the instruments into quantile buckets.
5. Compare the top bucket's returns with the bottom bucket's.

Weir has the first part of step 1 (`cs_demean`, `cs_zscore` and `cs_rank` with `by=`) and nothing else. Today:

- **Steps 2–5 happen in pandas, after the signal.** Weir's checks don't see that code: lookahead on the time axis (W0101), lookahead on the instrument axis (W0107), and backtest == live. [Case study 2](../../case-studies/crypto-momentum/) is careful about this. Its weights are Weir expressions, and its quintiles are `cs_rank(mom, pct=True) > 0.8` and `<= 0.2`. A study that wanted residual momentum, or a winsorised signal, would have had to leave Weir to get it.
- **The pandas idioms have traps of their own** (§9):
  - `pd.qcut(x, 5)` raised on a third of the prototype's cross-sections with tied values. Its usual workaround, `qcut(x.rank(method="first"))`, splits ties by row order.
  - `x.clip(x.quantile(.01), x.quantile(.99))` moves a single huge outlier to 81% of its size when there are 20 instruments.
  - Clipping at 3 standard deviations leaves it at 72%, because the outlier inflates the standard deviation it is measured with.
- **0004 deferred this work explicitly.** Its §7 lists "cross-sectional regression and neutralisation against several factors (`cs_residual`)" as a later addition on the same `Cs` node.

**Goal:**

- New `cs_*` operators for group neutralisation with a minimum group size, winsorising, quantile buckets and cross-sectional regression residuals.
- A quantile-spread report that turns their output into returns per bucket, the top-minus-bottom spread, turnover and an information coefficient.

Every guarantee holds and is tested:

- **backtest == live, bit for bit**;
- **Rust == Python**;
- **no lookahead**;
- **no allocation or panic on the tick path** (0006 D6);
- **old saved programs keep their exact outputs** (0006 D2).

### 1.1 Conventions this builds on

- **Membership (0004 D3, §8).** An instrument (lane) is in a cross-section at *t* when it is present, its value is not NaN, its `by` group is not NaN, and `among` is neither NaN nor 0. Every other lane gets NaN.
- **Groups.** Groups are the distinct `by` values, with −0.0 and +0.0 as one group.
- **Order.** Sums run over a group's members **in lane order**, with Neumaier compensation. Sorts compare `(value, lane)` pairs.
- **Ranks (0004 D5).** `cs_rank` averages ties, and `pct=True` is `rank / count`. `cs_zscore` is the two-pass sample z-score with ddof = 1. Zero spread, tested exactly, gives NaN.
- **Quantiles (0019 D3).** Pandas' five interpolation modes plus `nearest_rank`. Positions use the "snap" rule, the same in both engines. Selecting modes keep a ticked price on its tick grid; `linear`, `midpoint` and the median always return a plain `Price`.
- **Regression (0019 D6, §3.2).** Ordinary least squares with an intercept, on complete pairs only. The moments are computed in two passes from values shifted by a pivot. The outputs come from the moments, with fixed expressions:
  - `slope = Cxy / Cxx`, NaN if `Cxx ≤ 0`;
  - `fitted = ȳ + slope · dx`;
  - `residual = y − fitted`;
  - `r2 = Cxy² / (Cxx·Cyy)`.
  
  Units: the slope is y/x; the intercept, fitted value and residual are in y's unit; r² is a `Ratio`.
- **Adjusted prices (0020).** Every `cs_*` op needs exponent 0, so an adjusted *level* is W0214 and a ratio of adjusted prices is fine.
- **Versions (0006 D2).** A new op means a new IR version. Programs that don't use the new ops keep their IR version and their fingerprint.
- **Research code may look ahead.** `weir.research` (forward returns, IC, `stats`) works on numpy arrays after the signal, outside `@signal`. The report goes in the same layer, in a new module, because `weir/research.py` is hashed by the bull-flag shadow run and stays untouched (0017 §17.5).

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | Which operations are engine primitives | **Five new kernels on the existing `Cs` node:** `cs_quantile` (with `cs_median` as `q = 0.5`), `cs_std`, `cs_winsorize`, `cs_bucket` and `cs_regression` (the residual has the alias `cs_residual`, the name 0004 §7 reserved). **Everything else is a composition at compile time.** That covers `min_count=` (D2), pandas-style clipping at quantiles (`clip(x, cs_quantile(x, .01), cs_quantile(x, .99))`), clipping at z standard deviations, and median ± z·MAD. The compositions add no IR and no kernels, and both engines already agree on them. | (a) **Buckets as a composition, `ceil(k · cs_rank(x) / cs_count(x))`:** Weir has no `ceil`, and adding one is a new op anyway. The primitive also gives buckets their own type (D4). (b) **Winsorising as `clip` around `cs_quantile`:** this is the pandas idiom that leaks outliers on small cross-sections (D3, §9). It stays available as a composition. (c) **A `cs_neutralize` op:** with one Category, neutralising is `cs_demean(x, by=g)`, which already exists. With factors it is `cs_residual` (D5). A third name would add nothing. |
| D2 | Group neutralisation: `by=` on every `cs_*` | **Every new op takes `by=` and `among=` with 0004's membership rule, as every existing op does.** Two additions. (1) **`min_count=` on every `cs_*`, old and new.** A group with fewer members gets NaN in every lane. For a single-input op the compiler writes `where(cs_count(x, by=, among=) >= min_count, op, NAN)`, so the existing ops gain the option with no IR change. `cs_regression` takes it as a parameter, because its members also need every exposure to be non-NaN (D5). **Defaults:** `k` for `cs_bucket`; for every other op, no minimum beyond its arithmetic floor (2 for `cs_zscore` and `cs_std`, *p* + 1 for a regression on *p* exposures, *G* + *p* with *G* absorb groups). The backtest counts the groups that `min_count` set to NaN and warns once (**W0921**). (2) **`absorb=` on `cs_regression` only:** sector fixed effects with slopes shared across sectors (D6). | (a) **Pool a group that is too small into the whole cross-section:** the lanes would then be ranked on a different scale from their neighbours. NaN is honest, and a `fillna` that chooses otherwise is one line. (b) **No `min_count`:** a sector with a single coin gets `cs_rank(pct=True, by=sector) = 1.0`, which puts it in the top quintile. `cs_zscore` already returns NaN there; `cs_rank` doesn't. (c) **`by=` with several Categories (`by=(sector, country)`):** this needs a new argument count on every cs node, or an exact pairing of codes. It is left out (§10). A joint category built in the data works today, and a bucket is a Category (D4), so a conditional double sort, `cs_bucket(mom, 5, by=cs_bucket(size, 3))`, already works. |
| D3 | Winsorising: by quantile or by standard deviations | **By count: `cs_winsorize(x, q=0.01)` clips the `c = ⌊q·n⌋` lowest members up to the next value, and the `c` highest down to the one before**, where *n* is the group's size. This is `scipy.stats.mstats.winsorize(limits=(q, q))`'s rule, with one deliberate difference: the product `q·n` is snapped up to a whole number when it falls within a few ulps below it (§3.2), so `0.29 × 100 = 28.999999999999996` clips 29 values, as written, where scipy's `int()` clips 28. `lower=` and `upper=` set the two tails separately. Each is a fraction of its tail in [0, 0.5), and the two must sum to less than 1. **Both bounds are member values.** So an outlier can't leak into a bound, and a ticked price stays on its grid. When `q·n < 1` nothing is clipped: you can't clip 1% of 20 values. That case is counted and warned (W0921). It is not turned into NaN. **Standard deviations are not an option of the op.** They are a documented composition, `clip(x, m − 3·s, m + 3·s)` with `m = cs_mean(x)` and `s = cs_std(x)`, and its docstring explains masking. | (a) **Clipping at interpolated quantiles** (pandas `x.clip(x.quantile(q), x.quantile(1 − q))`, linear): this is the usual pandas code, but with an outlier of 1e6 among 20 normal values and q = 0.01, the bound interpolates to **8.1e5**. At 50 values it is 5.1e5 (§9). It stays available as a composition with `cs_quantile`. (b) **Mean ± z standard deviations:** masking. One outlier among *n* values can never be more than (n−1)/√n sample standard deviations from the mean, and the bound grows with the outlier. Clipped at 3 sd, the 1e6 outlier is still **7.2e5** at n = 20 and **1.9e5** at n = 250 (§9). (c) **Iterated sd clipping until nothing moves:** the masking gets smaller, but the result depends on an iteration count. (d) **Median ± z·MAD as the default:** robust, but there is no reference everyone agrees on for its scale constant or for ties. It is a two-line composition over `cs_median`. |
| D4 | Quantile buckets: ties and small cross-sections | **`cs_bucket(x, k)` returns the bucket number 1 … k, with k the highest: `b = ⌈k · r / n⌉`.** Here *r* is the average rank (0004 D5) and *n* the group's size. It is computed in integers from `R = 2r`, which is a whole number: `b = (k·R + 2n − 1) div 2n`, so no float rounding is involved. **Ties always share a bucket.** Without ties, bucket sizes differ by at most 1. **Bucket *b* is exactly the lanes with `cs_rank(pct=True)` in ((b − 1)/k, b/k]**, so in any group of at least k members `cs_bucket(mom, 5) == 5` is case study 2's `rank > 0.8`, and `== 1` is its `rank <= 0.2`. The prototype found no disagreement on 4.03M tied lanes (§9). In smaller groups the default `min_count = k` makes the bucket NaN where the rank still selects names; with `min_count=1` the two agree in every group (D10). **Small cross-sections:** `min_count` defaults to `k`, so a group with fewer members than buckets is NaN (W0921). With ties a bucket can still be empty (all values equal puts everything in one bucket). The report shows empty buckets rather than hiding them. **Type:** a bucket is an ordinal Category. It can be used in `by=` and compared with whole constants in 1 … k (`== 5`, `>= 4`). Arithmetic on it, and a constant outside 1 … k, such as `== 0` (pandas' `qcut(labels=False)` counts from 0), are **W0228**. | (a) **pandas `qcut` (value breakpoints at linear quantiles):** it raises when two breakpoints are equal. That happened on 6,527 of the prototype's 20,000 tied cross-sections. `duplicates="drop"` fixes that by renumbering the buckets, so "5" no longer means the top fifth. On distinct values it disagrees with the rank rule on 1.0% of lanes, all at bucket boundaries, and it gives the extra member to the *bottom* bucket. (b) **`qcut(rank(method="first"))`:** splits tied values across buckets in lane order, which here means alphabetical order (0015 D1's objection). (c) **The symmetric midpoint rule `⌈k·(r − ½)/n⌉`:** the top and bottom buckets get equal sizes except where a boundary falls exactly on a rank. But it is not case study 2's rule, and it is not "`cs_rank(pct=True)` cut into k equal intervals". **The asymmetry of the recommendation:** when `n mod k ≠ 0` the top bucket can hold one more member than the bottom one. That happened in 79% of the prototype's cross-sections of distinct values, for example sizes 1, 1, 1, 1, 2 at n = 6. In a long/short book each leg's weights still sum to ±1, so only the number of names differs (§8, question 1). |
| D5 | Cross-sectional regression: one or several exposures, and the residual | **`cs_regression(y, x, by=, among=, absorb=, min_count=)`, with `x` one series or a list of up to 16.** It returns a handle with `.residual`, `.fitted`, `.intercept`, `.r2`, `.slope` (one exposure) and `.slopes[i]` (several); `cs_residual(y, x, …)` is `.residual`. **Ordinary least squares with an intercept on the group's complete cases** (y and every exposure non-NaN, plus 0004's membership rule). Lanes outside the fit get NaN. **One exposure:** 0019 §3.2's moments and expressions, unchanged, with the first member in lane order as the pivot, so a cross-section gives the same bits as `rolling_regression`'s recompute on the same pairs. **Several exposures:** the same centred two-pass moments, solved by **LDLᵀ without square roots** in a fixed order (§3.4), which reduces to `Cxy / Cxx` for *p* = 1. **Collinear exposures:** a pivot `Dⱼ ≤ 2⁻²⁶·Cⱼⱼ` makes the group's outputs NaN (**W0922**); for *p* = 1 this is 0019's `Cxx ≤ 0`. **Units:** residual and fitted in y's unit, slope *i* in y/xᵢ, r² a `Ratio`. | (a) **Householder QR or modified Gram–Schmidt:** more robust on badly conditioned exposures, but *p* = 1 would no longer give 0019's bits. In the prototype LDLᵀ stayed within 1e-12 of exact arithmetic up to a correlation of 0.99999 (numpy's `lstsq`: 1.6e-13), and its error times the smallest `Dⱼ/Cⱼⱼ` never exceeded 3.1e-15 (§9); the pivot test turns anything much worse into NaN. (b) **Normal equations on raw, uncentred sums:** log market caps around 20 square to 400 and cancel, the error 0019 D1 (c) rejects. (c) **Cholesky:** square roots in the pivots, so *p* = 1 is `(Cxy/√Cxx)/√Cxx`, not `Cxy/Cxx`. (d) **No-intercept option:** the cross-sectional mean leaks into the slopes; a parameter can come later. (e) **Residuals for lanes outside `among=`** (fit on liquid names, apply to all): breaks "outside the cross-section is NaN" (§10). |
| D6 | Sector fixed effects in a regression | **`absorb=g` on `cs_regression`: one intercept per `g` group, slopes shared** (Frisch–Waugh–Lovell). Each absorb group is shifted by its first member in lane order, then demeaned by its own Neumaier mean, so an exposure constant within every group demeans to **exact zeros** and is caught as collinear (W0922) instead of being fitted to rounding noise. The floor is **n ≥ G + p**, where G is the number of absorb groups among the members: each group uses one degree of freedom. A group below it is NaN and counted under W0921, not W0922. `by=` gives each group its own slopes; `absorb=` its own intercept. `.intercept` with `absorb=` is W0301. | (a) **Category exposures as dummy columns:** with 30 sectors that is 30 more columns, past the 16-exposure bound and badly conditioned; `absorb=` computes the same fit by demeaning. A Category exposure stays W0209. (b) **Demeaning without the shift:** the Neumaier mean of `[0.1, 0.1, 0.1]` is `0.10000000000000002`, which leaves residues of about 1e-17 that pass a pivot test relative to `Cⱼⱼ`; review reproduced a finite slope of 0.328 fitted to noise. (c) **Leave it for later:** it is the standard way to make a factor sector-neutral (§8, question 3). |
| D7 | The quantile-spread report | **`weir.factor.quantile_report(buckets, prices, rebalance=, entry="next_open", signal=None, cost=0.0, k=None, periods=None)`**, Python only, in a new module next to `weir.research`. **Its buckets must come from Weir:** a `cs_bucket` output of a backtest, or of `backtest(live.log)`. So the assignment the report scores is the one Weir checked for lookahead. **Periods** run from one rebalance to the next, so they don't overlap. **A member's period return** runs from its entry price to its exit price, where both are the close at the rebalance (`entry="close"`) or the open of the next grid row (`"next_open"`, 0015 D3's default). A member with no row there is not entered and is counted as `missed` (0015 D10). A member that delists during the period exits at its last close (0015 D9); it is **not dropped**, which would be survivorship. A member that is absent at the exit point is marked at its last price before it. **Bucket return:** the equal-weighted mean over the period, which is exactly an equal-weight portfolio held for the period. **Outputs:** returns per period and bucket, counts, the spread (k minus 1), name turnover per bucket (the share of names new to the bucket), the spread book's turnover (Σ\|target − drifted weight\|, case study 2's definition), the rank IC per period if `signal=` is given, and `summary()`. The summary gives each bucket's mean, annualised return and t-statistic, monotonicity, and the spread's Sharpe ratio with Lo's interval through `weir.research.stats`, imported and not changed. `cost=` gives a net-of-cost spread estimate from the turnover. The real costs come from a `@portfolio`. | (a) **Overlapping horizons (alphalens' 1, 5 and 21 days on every date):** these need Newey–West standard errors and give a period return that no held portfolio earns. Left for later (§10). (b) **The report computes buckets itself from a raw signal:** that is the pandas step this design removes, and its rule would drift from `cs_bucket`'s. (c) **Dropping delisted names from the period:** survivorship along the instrument axis, exactly what W0901 and W0107 guard against. (d) **Returns on each instrument's own next *k* rows (0004 D2):** instruments with gaps would then measure different calendar periods inside one bucket mean. (e) **Putting it in `weir/research.py`:** that file is hashed by the shadow run. |
| D8 | IR | **One new IR version: the next free IR version when it is built (19 or later; design 0026 also needs one, and whichever is built first takes the lower).** This document calls it **IR N**. New ops `cs_quantile`, `cs_std`, `cs_winsorize` and `cs_bucket` have 0004 §8's three arguments `(x, by, among)` plus their parameters. `cs_reg` has arguments `(y, by, among, absorb, x₁ … xₚ)` and parameters `(kind, i, p, min)`. Every accessor is one node, as 0019 D6 does with its regression handle. `min_count` on single-input ops and every composition (D1, D3) use existing ops only. A program without the new ops keeps its version and fingerprint. | (a) **One op per regression output** (`cs_resid`, `cs_slope`, …): the same kernel under more names. 0018's `tf` and 0019's `rco` set the precedent of one op with a `kind`. (b) **Adding `min_count` to existing ops as a parameter:** it would rewrite their IR lines and need a version for an option that compiles to existing ops anyway. |
| D9 | Rust == Python, batch == live, no allocation | **Each kernel is written once per engine, line for line, as `cs_row` is (0004 §9), and both schedules call it.** The batch schedule calls it row by row through `CsBlock`; `PanelStream` calls it once per update. So batch == live and dense == long (0004 §12) hold for the same reasons they hold today. **Fixed orders:** sorts on `(value, lane)` with 0019's total order (−0.0 before +0.0); sums in lane order; the LDLᵀ loops in index order; group means for `absorb=` in lane order. **No allocation:** a regression's scratch has a fixed size, at most 16 exposures (**W0227** above that): a 16×16 matrix and vectors on the stack (the intercept is handled by centring, not as a column). Lane-sized scratch (the sort key array, demeaned copies for `absorb=`: N × (p + 1) floats) is sized at load and by `reserve_lanes`, as `members` is today. **No new state:** every new op is stateless, so snapshots gain no tags. **Diagnostics without engine counters:** W0921 and W0922 come from hidden outputs (a `cs_count` node and a `cs_reg` *status* node, kind 5), which the backtest and `live` read and then drop. | (a) **Counters in the engine for the warnings:** these would be extra state to keep identical and to snapshot, for a number Python can count from outputs. (b) **A heap-allocated scratch for any *p*:** the no-allocation promise would then depend on *p*. 16 exposures is far more than factor research neutralises against. |
| D10 | Validation on case study 2 | **Three checks, in the last phase (§7).** (1) **Bit for bit:** the study's quintiles rewritten as `cs_bucket(mom, 5, among=liquid, min_count=1) == 5` and `== 1`. `min_count=1` makes the bucket equal to the rank rule in every group, small ones included (D4), so no W0921 fires. Every published and default equity row must stay identical. (2) **Report == portfolio:** with `entry="close"`, `cost=0`, the study's `PUBLISHED` switches and its schedule, the report's compounded top bucket must equal the zero-cost long-only top-quintile `@portfolio`'s equity, and its compounded spread the zero-cost long/short one's, to 1e-10 relative (0015 D14's tolerance). (3) **New results:** momentum against residual momentum (`cs_residual` on log quote volume as size, and a 60-day `rolling_regression` beta on the equal-weighted market return), with and without `cs_winsorize`. For each, the report gives bucket returns, spread, turnover and IC at 7, 14 and 28 days, next to the study's random control. They are published whatever they show. The study has no sector data, so `by=` and `absorb=` are validated on synthetic panels (§6), and the README says so. | (a) **Validation on synthetic data only:** check (2) is the one that ties the report to an independent simulator, and the study is the only real panel with delistings and a published oracle. (b) **Adding point-in-time crypto sectors to the study:** there is no free point-in-time source, and today's labels applied to the past would be universe lookahead (0004 D4). |
| D11 | Diagnostics | **Compile time** (W0226–W0229): **W0226**, exposures collinear by construction (the same expression twice, a constant exposure, `y` among its own exposures); **W0227**, more than 16 exposures; **W0228**, a bucket compared with a constant outside 1 … k, or used in arithmetic (more specific than W0209, with the `qcut` hint); **W0229**, the same Category given as both `by=` and `absorb=` (within a `by` group the absorb group is a single group, so it does nothing). Argument ranges (q, k, tails, `min_count` below the floor, `.intercept` with `absorb=`) are W0301, as in 0019. **Runtime** (W0921–W0922, `WeirWarning`, once per backtest with the first timestamp and a count, as W0904): **W0921**, too few members for an op to do what it says, with one message per case: groups below `min_count` or below a regression's floor (*p* + 1, or *G* + *p* with `absorb=`) set to NaN; winsorised groups where `q·n < 1` clipped nothing; and, from the report, a bucket empty in more than 5% of periods; **W0922**, collinear exposures on a cross-section (the pivot test), never a group that is merely too small. A live panel keeps the counts as `live.short_groups` and `live.collinear`. | Errors instead of warnings at runtime: a live update can't usefully raise in the middle of a session, and the two must behave the same (0002 D6, 0015 D4). |

## 3. Semantics

Every op below runs per group of the cross-section at *t* (D2), on the group's *members* in lane order. Letters throughout: *n* is the group's size (its number of members), *k* the number of buckets, *p* the number of exposures, *G* the number of absorb groups. Non-members get NaN.

### 3.1 `cs_quantile`, `cs_median`, `cs_std`

```python
cs_quantile(x, q, interpolation="linear", *, by=None, among=None, min_count=None)
cs_median(x, *, by=None, among=None, min_count=None)            # cs_quantile(x, 0.5)
cs_std(x, *, by=None, among=None, min_count=None)               # ddof = 1
```

- **Quantile.** Sort the members by `(value, lane)` in 0019's total order, then select or interpolate with 0019 D3's expressions and snap. These are the same code paths as `rolling_quantile`, called on a sorted slice. `q` is a constant in [0, 1], and the interpolation modes are 0019 D3's six. The result is equal bit for bit to `groupby(level=0).quantile(q, interpolation=…)`, with ±0 compared as equal (0019 D3).
- **Std.** The two-pass sample standard deviation that `cs_zscore` already computes, exposed: NaN for *n* < 2, and **exactly 0.0 when every member is equal** (tested exactly, as 0004 §8 does for z-scores). `cs_zscore(x) == (x − cs_mean(x)) / cs_std(x)` bit for bit wherever the z-score is defined, because the expressions are the same.
- **Units and ticks.** A quantile keeps the unit, and the tick follows 0019 D3. `cs_std` keeps the unit and converts a ticked `Price` to a plain one first (0004 §8). A Category or `Bool` input is W0209 or W0302.

### 3.2 `cs_winsorize`

```python
cs_winsorize(x, q=0.01, *, lower=None, upper=None, by=None, among=None, min_count=None)
```

- **Rule.** `cl = snapfloor(lower·n)` and `cu = snapfloor(upper·n)`. `snapfloor(v)` borrows 0019 D3's tolerance but not its fallback: with `r = floor(v + 0.5)`, it is `r` if `|v − r| ≤ 8·2⁻⁵²·max(v, 1)`, and `floor(v)` otherwise (0019 falls back to `ceil`). It matters only just below a whole number: `0.29 × 100` is `28.999999999999996` and gives 29, where scipy's `int()` gives 28; `0.07 × 100` is `7.000000000000001` and gives 7 either way. With the members sorted by `(value, lane)`, the bounds are `lo = sorted[cl]` and `hi = sorted[n − 1 − cu]`. Each member's output is `min(max(x, lo), hi)`, written as `clip` writes it. Ties don't matter, because the bounds are values.
- **Defaults and ranges.** `q` sets both tails unless `lower=` or `upper=` is given. Each tail is in [0, 0.5) and `lower + upper < 1`; otherwise W0301. A tail of 0 clips nothing on that side.
- **Too few members to clip.** When `lower·n < 1` (or `upper·n < 1`) and the tail is non-zero, that side clips nothing. The value passes through, and the group is counted for W0921.
- **Units and ticks.** The bounds are member values, so the unit and the tick are kept, as `rolling_max` keeps them.
- **The compositions it replaces** are documented in its docstring, with the numbers from §9:
  - `clip(x, cs_quantile(x, q), cs_quantile(x, 1 − q))` is pandas' idiom;
  - `clip(x, m − z·s, m + z·s)` is clipping at z standard deviations;
  - `clip(x, med − z·mad, med + z·mad)`, with `med = cs_median(x)` and `mad = cs_median(abs(x − med))`, is median ± z·MAD.

### 3.3 `cs_bucket`

```python
cs_bucket(x, k=5, *, by=None, among=None, min_count=None)      # 1 … k, k the highest; min_count defaults to k
```

- **Rule.** Compute the average ranks as `cs_rank` does: sort by `(value, lane)`, then find tie runs with `==`, so −0.0 and +0.0 are one run even though the total order sorts −0.0 first, but keep `R = 2r` as an integer: `R = i + 1 + j` for the tie run covering sorted positions `i … j−1`. The bucket is `(k·R + 2n − 1) div (2n)`, computed in 64-bit integers. It can't overflow for `n < 2³¹`, and it is exactly `⌈k·r/n⌉`.
- **Properties, each tested:**
  - Ties share a bucket.
  - The bucket is monotone in the value.
  - Without ties, every bucket is non-empty when `n ≥ k`, and sizes differ by at most one.
  - `cs_bucket(x, k) == b` exactly when `cs_rank(x, pct=True)` is in `((b−1)/k, b/k]`. In floats, `r/n > 0.8` is exact here, because `r/n` lands on the double 0.8 only when it equals 4/5 exactly, and is otherwise at least `1/(2kn)` from it.
- **Case study 2's rule.** `cs_bucket(x, k) == k` is `cs_rank(x, pct=True) > 1 − 1/k` in every group of at least *k* members. In a smaller group the default `min_count = k` gives NaN; `min_count=1` restores the equality there too.
- **Descending order** is `cs_bucket(-x, k)`. There is no separate option for it.
- **The type** is `Category(ordinal=k)`. It is allowed in `by=`, in `==` and `!=`, and in `<`, `<=`, `>` and `>=` against whole constants in 1 … k. A constant outside that range is W0228. Arithmetic is W0228, with the hint "a bucket is a label: use `cs_rank(x, pct=True)` for a number". `k` is a constant from 2 to 1,000 (W0301 otherwise). A sweep (0017) can vary it, since every value compiles to the same type.

### 3.4 `cs_regression` and `cs_residual`

```python
reg = cs_regression(y, x, *, by=None, among=None, absorb=None, min_count=None)   # x: a series or a list of ≤ 16
reg.residual, reg.fitted, reg.intercept, reg.r2
reg.slope            # one exposure
reg.slopes[i]        # several, in the order given
cs_residual(y, x, *, by=None, among=None, absorb=None, min_count=None)           # == reg.residual
```

**Members.** Members follow 0004's rule, with y and every xᵢ non-NaN (complete cases, as 0019 D7 does for pairs). Infinite values make the group's outputs NaN, as 0019 D7 does for co-moments.

**The floor.** `n ≥ p + 1` without `absorb=`, and `n ≥ G + p` with it, where *G* counts the absorb groups among the members (each uses one degree of freedom). `min_count` can only raise the floor. A group below it is NaN and counted under W0921, not W0922. A singleton absorb group has a residual of exactly 0; that is FWL's answer, and the docstring says so.

**Per group**, in this order, in both engines:

1. **Pivot and shift.** Without `absorb=`, the pivot `(py, px₁ … pxₚ)` is the first member's values. Each member's values are shifted, `ys = y − py` and `xsᵢ = xᵢ − pxᵢ`. The means `my` and `mxᵢ` are Neumaier sums in lane order divided by *n*. The centred values are `yc = ys − my` and `xcᵢ = xsᵢ − mxᵢ`. With `absorb=g`, the members are grouped by `g` (sorted by `(g, lane)` as `by=` is). Each absorb group is shifted by **its own first member in lane order**, then its Neumaier means of the shifted values are subtracted. Those demeaned values are the centred ones, and `my = mxᵢ = 0`. The shift matters: without it the Neumaier mean of `[0.1, 0.1, 0.1]` is `0.10000000000000002`, an exposure constant within every group demeans to residues of about 1e-17, and the pivot test, relative to `Cⱼⱼ`, would let the solve fit rounding noise. With it the shifted values are exact zeros, `Cⱼⱼ = 0`, and the group is collinear (W0922), which it is.
2. **Moments.** `Cᵢⱼ = Σ xcᵢ·xcⱼ` for i ≥ j, `cᵢ = Σ xcᵢ·yc` and `Cyy = Σ yc²`. Each is a Neumaier sum in lane order. The matrix is mirrored, not summed twice.
3. **LDLᵀ.** For j = 0 … p−1:
   - `Dⱼ = Cⱼⱼ − Σₖ<ⱼ Lⱼₖ²·Dₖ`;
   - **if not `Dⱼ > 2⁻²⁶·Cⱼⱼ`**, the group is singular: every output is NaN and the status is 0;
   - `Lᵢⱼ = (Cᵢⱼ − Σₖ<ⱼ Lᵢₖ·Lⱼₖ·Dₖ) / Dⱼ` for i > j.
   
   The inner sums are plain, in k order. *p* ≤ 16 keeps them short, and their order is fixed.
4. **Solve.** Forward, `zᵢ = cᵢ − Σₖ<ᵢ Lᵢₖ·zₖ`. Then `βᵢ = zᵢ / Dᵢ`. Back, `βᵢ −= Σₖ>ᵢ Lₖᵢ·βₖ` for i = p−1 … 0.
5. **Outputs** for each member:
   - `dxᵢ = (xᵢ − pxᵢ) − mxᵢ` (with `absorb=`, the demeaned value);
   - `fitted = ȳ + N(β₀·dx₀, …)`, where `ȳ = my + py`, or the member's absorb-group mean of y, and `N` is a Neumaier sum in exposure order;
   - `residual = y − fitted`;
   - `intercept = ȳ − N(βᵢ·(mxᵢ + pxᵢ))`, the line at x = 0 (W0301 with `absorb=`);
   - `r2 = Cxy² / (Cxx·Cyy)` for p = 1, otherwise `clamp(N(βᵢ·cᵢ) / Cyy, 0, 1)`, NaN if `Cyy ≤ 0`;
   - `slopes[i] = βᵢ`;
   - status 1.

**For p = 1 without `absorb=`,** steps 1–5 are 0019 §3.2's recompute and output expressions. `D₀ = C₀₀ = Cxx`, `β₀ = Cxy / Cxx`, and the singular test is `Cxx > 0`. A test pins this bit for bit (§6.1).

**Units:** each exposure may have any unit. The slopes are in y/xᵢ, `fitted` and `residual` in y's unit (ticked prices are converted first), and r² is a `Ratio`. A Category exposure is W0209. A `Bool` exposure is allowed: it is a 0/1 dummy, which is how a single "is large cap" exposure is written.

**Market and size, the motivating case:**

```python
ret  = log(close / lag(close, 1))
mkt  = cs_mean(ret)                                         # equal-weighted market return, every lane
beta = rolling_regression(ret, 60, x=mkt).slope             # 0019: per instrument, its own bars (0004 D2)
size = log(rolling_mean(quote_volume, 30))
resid_mom = cs_residual(mom, [beta, size], among=liquid)    # momentum with market and size taken out
```

### 3.5 Lookahead

Every new op reads the cross-section at *t* and nothing else, so 0004's argument applies unchanged. The cross-section at *t* is fair game once *t* is complete (D6 there). The report is the one place that reads the future, and it sits outside `@signal`, like `weir.research`. Two traps are worth naming:

| Pattern | Result |
|---|---|
| `cs_bucket(lag(mom, -1), 5)` | W0101, as today |
| a sector or index-membership column that is today's labels applied to all of history | not detectable at compile time. It is universe lookahead (0004 D4), and the docstrings of `by=` and `absorb=` say so |
| buckets computed in pandas from the signal and passed to the report | the report accepts any 1 … k column, and its docstring says the buckets must be Weir's. Case study 2 checks this with a test |
| `cs_bucket(x, 5) == 0`, `cs_bucket(x, 5) * 0.2` | W0228 |
| `cs_residual(y, [x, x])`, `cs_residual(y, [x, 1.0])`, `cs_residual(y, [y])` | W0226 |
| `cs_regression(y, xs)` with 17 exposures | W0227 |
| `cs_residual(y, x, by=sector, absorb=sector)` | W0229 |
| `cs_residual(y, sector)` with `sector: Category` | W0209: use `absorb=sector` |
| `cs_winsorize(x, 1)` or `cs_winsorize(x, 99)` | W0301: a tail fraction in [0, 0.5) |
| `cs_rank(adjusted(close), by=sector)`, `cs_bucket(adjusted(close), 5)` | W0214 (0020) |
| `cs_*` of the new kinds inside a `scan` step | W0306, as for every `cs_*` |

### 3.6 The quantile-spread report

```python
quantile_report(buckets, prices, *, rebalance=None, entry="next_open", signal=None, cost=0.0, k=None, periods=None)
```

- **`buckets`:** a Series indexed by (timestamp, instrument) with values 1 … k or NaN, from a Weir backtest. `k` is inferred from the maximum unless given. A non-integer value raises.
- **`prices`:** the long panel with `close`, and `open` for `"next_open"`. It is usually the frame the backtest ran on.
- **`rebalance`:** a Bool Series per timestamp, or per (timestamp, instrument) reduced with "any present lane", as in 0015 D2. A Weir output works directly. The default is every timestamp with at least one bucket.
- **Periods.** For consecutive rebalances *t* and *t′*, a member of bucket b at *t* has an entry price E and an exit price X:
  - E is the close at *t*, or the open of the first grid row after *t* if that row has the instrument. Otherwise the member is `missed` for this period.
  - X is the same price at *t′*. If the instrument's last row comes before that point, X is its last close (delisted). If it is absent there but trades later, X is its last price before that point.
  - The member's return is `X / E − 1`. The bucket's return is the mean over its entered members, and NaN for an empty bucket.
  - The last period ends at the panel's last timestamp.
- **`signal`:** the raw signal, for a Spearman rank IC per period between the signal at *t* and the members' period returns. It uses the same per-period masking as `weir.research.information_coefficient`, but is computed in the report, since that file stays as it is.
- **The result, `QuantileReport`:**
  - `returns` (periods × buckets), `counts`, `missed` and `delisted`;
  - `spread` (bucket k minus bucket 1) and `cumulative()`;
  - `turnover` (per bucket, the share of members at *t* that were not in the bucket at the previous rebalance);
  - `spread_turnover` (Σ\|w_target − w_drifted\| of the equal-weight long/short book, w = ±1/count, drifted by each member's period return);
  - `net_spread` (spread − cost × spread_turnover);
  - `ic`;
  - `summary()`, a DataFrame with, per bucket and for the spread, the mean period return, the annualised return, the t-statistic (non-overlapping periods, so the plain standard error), and, for the spread, its Sharpe ratio with Lo's 95% interval from `weir.research.stats` on the compounded spread, plus the Spearman correlation between bucket number and mean return (monotonicity).
- **Statistics.** The spread's Sharpe ratio comes from `weir.research.stats(equity, trade_pnl=[], capital=1.0, periods=periods, freq=None)`. `equity` is the compounded spread starting at 1.0, one point per rebalance, indexed by the rebalance timestamps. `freq=None` keeps one point per period (no resampling to business days). `periods` is the number of rebalances per year: by default `round(365.25 days / the median period length)`, 52 for weekly rebalances, and the argument overrides it. There are no trades, so `trade_pnl` is empty. A long/short spread whose compounded value reaches 0 is a ruin under `stats`' rules (W0910), and the summary shows it.
- **Warnings.** An empty bucket in more than 5% of periods is W0921's report message (D11).

## 4. API sketch

```python
from weir import signal, portfolio, Weights, Costs, Price, Notional, Ratio, Bool, Category, Time
from weir import cs_bucket, cs_winsorize, cs_residual, cs_zscore, cs_rank, cs_sum, cs_mean, \
    rolling_mean, rolling_regression, lag, log, isnan, where, weekday
from weir.factor import quantile_report

@signal
def factor(t: Time, close: Price, quote_volume: Notional, sector: Category) -> {"q": Category, "score": Ratio,
                                                                                "rebalance": Bool}:
    liquid = (rolling_mean(quote_volume, 30) > 1e6) & ~isnan(lag(close, 59))
    ret = log(close / lag(close, 1))
    beta = rolling_regression(ret, 60, x=cs_mean(ret, among=liquid)).slope
    size = log(rolling_mean(quote_volume, 30))
    mom = log(lag(close, 1) / lag(close, 8))
    raw = cs_winsorize(mom, 0.02, among=liquid)                           # D3
    resid = cs_residual(raw, [beta, size], absorb=sector, among=liquid)   # D6: sector intercepts, shared slopes
    score = cs_zscore(resid, by=sector, among=liquid, min_count=5)        # D2: NaN in sectors under 5 names
    return {"q": cs_bucket(score, 5, among=liquid), "score": score,                 # D4
            "rebalance": weekday(t, "UTC") == 0}

out = factor.backtest(panel)
rep = quantile_report(out["q"], panel, rebalance=out["rebalance"], signal=out["score"], cost=0.001)
rep.summary()            # Q1 … Q5 and Q5−Q1: mean, annualised, t, Sharpe (CI), monotonicity
rep.cumulative().plot()

@portfolio(capital=1.0, costs=Costs(commission_pct=0.1), long_only=False, max_gross=2.0)
def long_short(t: Time, close: Price, quote_volume: Notional, sector: Category) -> Weights:
    f = factor(t, close, quote_volume, sector)
    top = where(f["q"] == 5, 1.0, 0.0)                       # a bucket compared with a label
    bot = where(f["q"] == 1, 1.0, 0.0)
    return Weights(top / cs_sum(top) - bot / cs_sum(bot), rebalance=weekday(t, "UTC") == 0)
```

- **Exports:** `cs_quantile`, `cs_median`, `cs_std`, `cs_winsorize`, `cs_bucket`, `cs_regression` and `cs_residual` in `weir` and `__all__`, and `min_count=` on every `cs_*`. `weir.factor` is a submodule.
- **Live:** nothing new. `live(universe=...)` and the Assembler run the new ops as they run every `cs_*`. The report runs on `backtest(live.log)` like on any backtest.

## 5. Engine plan

### 5.1 Python (`expr.py`, `compiler.py`, `engine_py.py`, new `factor.py`)

These are files other threads are building in today. Nothing here touches them until the build is approved, and the build then follows their changes.

- **`expr.py`:**
  - the seven functions, and their argument checks (W0301, W0302, W0226–W0229);
  - units (§3);
  - `Category(ordinal=k)` and its comparison rules;
  - the `CsRegression` handle, a small class whose accessors build `cs_reg` nodes, like 0019's `Regression`;
  - `min_count=` compiled to `where(cs_count(…) >= min_count, op, NAN)`;
  - the hidden diagnostic outputs (D9).
- **`engine_py.py`:** `_cs_group` gains the five kernels, line by line as Rust. Quantile, winsorise and bucket share one sort of `(value, lane)` with 0019's total-order key `(x, copysign(1, x))`. `cs_reg` has its own row function, because it reads p + 1 value arrays and an `absorb` array.
- **`compiler.py`:** the new op names, their parameters and IR spelling, and the version (IR N).
- **`factor.py`:** the report (§3.6). It uses numpy and pandas, imports `weir.research.stats`, and changes nothing there.

### 5.2 IR

| Op | Args | Params |
|---|---|---|
| `cs_quantile` | `x by among` | `q interp` (interp 0–5, as 0019's `rord`) |
| `cs_std` | `x by among` | `ddof` (always 1) |
| `cs_winsorize` | `x by among` | `lower upper` |
| `cs_bucket` | `x by among` | `k` |
| `cs_reg` | `y by among absorb x1 … xp` | `kind i p min` |

- **`cs_reg`'s parameters.** `kind` is 0 slope, 1 intercept, 2 fitted, 3 residual, 4 r², 5 status. `i` is the exposure index for slopes. `min` is the member floor.
- **Empty slots** are constant NaN, as in 0004 §8. That applies to `absorb` as well as `by` and `among`.
- **The parser checks ranges** and names the failing line: `0 ≤ q ≤ 1`, tails in [0, 0.5) summing to less than 1, `2 ≤ k ≤ 1000`, `1 ≤ p ≤ 16`, `i < p`, `min ≥ p + 1` (with `absorb=`, the *G* + *p* floor depends on the data and is checked per group at run time), and a known kind. It also checks that the argument count is `4 + p`.
- **Versions.** New ops are accepted only in IR N and only in panel programs (with a `lanes 1` line). `vN_future` moves up one. The compatibility fixture checks the fingerprints of programs without the new ops.

### 5.3 Rust (`cs.rs`, `panel.rs`, `ir.rs`)

- **`CsOp` gains** `Quantile { q, interp }`, `Std`, `Winsorize { lower, upper }`, `Bucket(k)` and `Reg { kind, i, p, min }`. The floats are stored as bits, as `Account`'s `sleeve` is, so the enum stays `Eq`. The `Cs` struct gains an `absorb` slot and an exposure range into the node's argument list.
- **Shared code.** The sorted selection reuses 0019's interpolation functions (`kernels.rs`), so cross-sectional and rolling quantiles call the same code. A `cfg(test)` check pins this.
- **Scratch.** One `f64` scratch slice of N lanes for sort keys, next to `members`. For `absorb=`, an N × (p + 1) slice. The LDLᵀ arrays are fixed-size stack arrays (`[[f64; 16]; 16]`). All of it is sized at load and by `reserve_lanes`, so `update` never allocates, and the no-allocation test covers each new op. No `unwrap`, `panic` or out-of-range indexing under `cs.rs`'s lints. Every index is bounded by *p* ≤ 16, which the parser checks.
- **Schedules.** The batch schedule's `CsBlock` already transposes each argument of a `cs` node into a row-major block of 64 rows, so `cs_reg`'s p + 4 arguments ride the same code. `PanelStream` calls the same row function. Dense and long layouts are unchanged (0004 §12).
- **C ABI and FFI:** unchanged. The new ops travel inside programs.

## 6. Testing

### 6.1 The operators

- **The guarantees.** The random panel-program generator (0004 §5, §9) draws the new ops with random `by=`, `among=`, `absorb=`, `min_count=`, q, k, tails and 1–4 exposures. The panels have 1–12 instruments with listings, delistings, gaps, NaNs and coarse rounding, so ties are common, plus ±0, ±inf, constant groups and exactly collinear exposures. The checks:
  - Rust == Python bit for bit;
  - batch == live (`PanelStream`, an independent Python row schedule, `live(universe=)` with lanes added as instruments list);
  - dense == long;
  - causality on both axes;
  - the counting allocator;
  - the `from_ir`, `panel_update` and `restore` fuzz targets.
  
  Programs with `log`, `exp` or `pow` are left out of the cross-engine comparison, as today.
- **Oracles:**
  - **`cs_quantile`:** pandas' `groupby(level=0).quantile(q, interpolation=)`, bit for bit with ±0 compared as equal, and `nearest_rank` against exact decimal selection (0019 §6.1's oracle).
  - **`cs_std`:** pandas' `groupby().std()` to 1e-12 relative, and bit for bit against a lane-order Neumaier oracle (0004 §8's split).
  - **`cs_winsorize`:** a numpy transcription of `scipy.stats.mstats.winsorize`'s count rule with the snap of §3.2, bit for bit. Scipy itself where it is installed (optional, skipped otherwise), on every case where the snap doesn't fire. The snap's own cases: `0.29 × 100` (29 clipped, scipy 28, the stated divergence), `0.07 × 100` (7 both ways) and every two-decimal tail with n from 1 to 1,000, against `floor(Decimal(repr(q)) · n)`.
  - **`cs_bucket`:** the `Fraction` formula `⌈k·r/n⌉` bit for bit. The case study's `rank > 0.8` / `<= 0.2` on the prototype's 20,000 tied cross-sections. `pd.qcut` on distinct values, where the two rules may differ only at boundaries: every differing lane must sit where `(n−1)·b/k` is a whole number or `k·r/n` crosses one.
  - **`cs_regression`:** exact `Fraction` least squares (with dummies for `absorb=`). The tolerance scales with conditioning: the residual error, relative to the group's largest \|residual\|, must be at most `1e-13 / min(Dⱼ/Cⱼⱼ)`. The prototype's worst error × min(Dⱼ/Cⱼⱼ) was 3.1e-15 (§9), so the bound has 30× headroom, and a fixed 1e-12 would fail at ρ = 1 − 1e-6 (measured 1.0e-11), a case the pivot test solves. numpy `lstsq` to the same scaled bound. FWL: `absorb=g` equals the dummy regression, to the same bound.
  - **p = 1 against 0019:** `cs_regression(y, x)` on one cross-section equals `rolling_regression(y, m, x=x)` run over the same m pairs in lane order, bit for bit (slope, intercept, fitted, residual, r²). This needs 0019 phase 1. Until then the test runs against 0019 §3.2's expressions transcribed in the test.
- **Hand cases:**
  - a singleton sector under every op;
  - `min_count` at its boundary;
  - all values equal (rank, bucket and std);
  - `n < k` buckets;
  - a tie run straddling a bucket boundary;
  - `q·n` just below and just above 1;
  - an outlier of 1e6 at n = 20 and 250 (§9's table, pinned);
  - a constant exposure, two identical exposures at runtime, and exposures collinear to 1 − 1e-9 (W0922) and to 1 − 1e-6 (solved);
  - a singleton absorb group (residual 0);
  - `absorb=sector` with an exposure constant within every sector, at values such as 0.1 whose Neumaier mean isn't exact: demeaned to exact zeros, NaN and W0922, never a finite slope (the review reproduced 0.328 fitted to noise without the shift);
  - a group with `G + p − 1` members under `absorb=`: NaN and W0921, not W0922;
  - +inf in y (NaN group);
  - each W0226–W0229 and W0921–W0922 pattern, and its silence on the near-miss.
- **Accuracy:** exposures at 20 ± 2 (log size) and 1 ± 0.3 (beta) over 1,000 random cross-sections against exact arithmetic. This is the companion of 0019's 1e6 ± 1e-3 test, and it is the one that catches uncentred moments.

### 6.2 The report

- **Against an independent pandas oracle** written in the test, on random panels with gaps, listings and delistings, both `entry` modes: returns, counts, `missed`, `delisted`, turnover, spread turnover and IC, to 1e-12.
- **Against `@portfolio`:** with `entry="close"` and zero costs, on random panels, the compounded bucket k and spread equal the equity of the corresponding zero-cost portfolios run with `fills="close"`, `cash_buffer=0`, `absent="last_close"` and `_delist` off, to 1e-10 relative. This is D10 (2) on synthetic data.
- **No survivorship:** removing a delisted instrument from the panel changes the report. Keeping it, its last close is the exit.
- **Rust == Python:** the same report from both engines' backtests, identical. Also live: the report on `backtest(live.log)` equals the report on the panel.

### 6.3 Planted bugs

Each is caught, then reverted. Rust bugs sit behind `cfg(test)` (`cs::plant`); Python bugs are patched in.

| Planted bug | What catches it |
|---|---|
| bucket by `floor` instead of `ceil` | the case-study rule test |
| ties split by lane | the `Fraction` oracle |
| winsorise count from present lanes instead of members (NaN lanes counted) | the oracle |
| winsorise bounds interpolated | the outlier hand case |
| quantile with `(1 − f)·a + f·b` | the pandas bit-for-bit oracle |
| `cs_std` returning NaN at zero spread | the hand case |
| uncentred moments | the accuracy test |
| no pivot test | the collinear hand case returns huge slopes, not NaN |
| `absorb` demeaned by the pooled mean | FWL |
| a residual written for a lane outside `among` | 0004's membership test |
| members summed in value order | Rust == Python on 0004's order-dependent cross-section |
| `min_count` compared with `>` | the boundary case |
| report: delisted members dropped | the survivorship test and `@portfolio` parity |
| report: `next_open` entering at the decision close | the hand case |
| report: turnover without drift | the oracle |

## 7. Phases

Each phase is a PR that leaves main green.

1. **Python: quantile, std, winsorise, buckets.** The new ops in `engine_py.py`, `min_count=` on every `cs_*`, `Category(ordinal=k)`, W0228, W0301 ranges, W0921, the oracles, hand cases and Python planted bugs. `engine="auto"` sends programs with the new ops to Python, as 0004 phase 2 did.
2. **Python: regression.** `cs_regression` and `cs_residual`, `absorb=`, the status output, W0226, W0227, W0229, W0922, the exact-arithmetic and FWL oracles, and the p = 1 test against 0019's expressions.
3. **Rust and IR N.** The kernels and parser, goldens (`vN_panel_cs_research.panel-golden` with every new op, through both schedules), the compatibility fixture, Rust == Python, batch == live, dense == long, no allocation, fuzzing and Rust planted bugs. A line in `bench/panel_bench.py` times `cs_bucket` and `cs_residual` with *p* = 3 over 500 instruments × 2,520 days against pandas `groupby` with `qcut` and `lstsq`. `engine="auto"` sends them to Rust.
4. **The report and case study 2.** `weir/factor.py` and its tests. Then the study: the quintiles rewritten with `cs_bucket` (D10 (1)), the report section and its parity with the portfolios (D10 (2)), and residual and winsorised momentum (D10 (3)), re-run on the downloaded archive. The README and `results.txt` are updated. The README's wording goes to the owner before merge, as for 0017 §17.

## 8. Owner's decisions (11 Dec 2026)

The owner accepted the recommended answer to each of the four questions the proposal asked.

1. **The bucket rule (D4): Q1 accepted as recommended.** `cs_bucket` keeps `⌈k·r/n⌉`. It matches case study 2's quintiles exactly, keeps ties together and is "`cs_rank(pct=True)` cut into k equal intervals". The top bucket may hold one more member than the bottom one when `n mod k ≠ 0` (79% of the prototype's cross-sections); the symmetric midpoint rule is not adopted.
2. **Winsorising (D3): Q2 accepted as recommended.** `cs_winsorize` has the count rule only, with the snap of §3.2. It clips nothing when `q·n < 1` and differs from scipy just below whole products (`0.29 × 100` clips 29, scipy 28). There is no `method="quantile"`; pandas-style interpolated clipping stays a composition with `cs_quantile`.
3. **`absorb=` (D6): Q3 accepted as recommended.** It is built in phase 2, with the regression, and validated on synthetic panels, since case study 2 has no sector data.
4. **The report's default entry (D7): Q4 accepted as recommended.** `quantile_report` defaults to `entry="next_open"`, `@portfolio`'s default and what a live process can trade. `entry="close"` stays available for comparison with published research and case study 2's published rules.

## 9. The prototype (not committed)

Three throwaway scripts (numpy 2.5.3, pandas 3.0.5), outside the repository, on synthetic data. The case study's archive was not downloaded for this design; it is used in phase 4.

**Buckets.** 20,000 random cross-sections of 5–399 values from N(0, 1), rounded to 0, 1 or 2 decimals so that ties are common: 4,033,915 lanes, k = 5.

- `⌈k·r/n⌉` against the case study's `pct > 0.8` / `<= 0.2`: **0 disagreements**.
- `pd.qcut(x, 5)` **raised on 6,527 of the 20,000** (duplicate edges). Where it ran, it disagreed on 129,874 lanes, at tie runs and boundaries.
- On 5,000 cross-sections of distinct values (1,009,570 lanes), `qcut` disagreed on 10,126 lanes (1.0%), all at boundaries.
- The top and bottom bucket sizes differed in 1,584 of 2,000 cross-sections of distinct values.

Sizes per bucket for 0 … n−1:

| n | `⌈k·r/n⌉` | `qcut` |
|---:|---|---|
| 5 | 1 1 1 1 1 | 1 1 1 1 1 |
| 6 | 1 1 1 1 2 | 2 1 1 1 1 |
| 7 | 1 1 2 1 2 | 2 1 1 1 2 |
| 11 | 2 2 2 2 3 | 3 2 2 2 2 |
| 23 | 4 5 4 5 5 | 5 4 5 4 5 |

**Winsorising.** One value of 1e6 among n − 1 values from N(0, 1). The table gives what that value is clipped to, as the median over 200 draws:

| n | tail | pandas `clip(quantile)`, linear | count rule (scipy's) | mean ± 3 sd |
|---:|---:|---:|---:|---:|
| 20 | 0.01 | 8.1e5 | 1e6 (nothing clipped: 0.2 < 1) | 7.2e5 |
| 20 | 0.05 | 5.0e4 | 1.84 | 7.2e5 |
| 50 | 0.01 | 5.1e5 | 1e6 (0.5 < 1) | 4.4e5 |
| 50 | 0.05 | 1.68 | 1.81 | 4.4e5 |
| 100 | 0.01 | 1.0e4 | 2.46 | 3.1e5 |
| 250 | 0.01 | 2.39 | 2.45 | 1.9e5 |

The sd rule never removes the outlier: (n−1)/√n caps its z-score, and the bound grows with it. Interpolated quantiles leak it whenever the tail position falls between the outlier and its neighbour. The count rule either clips it fully or, when `q·n < 1`, says it clipped nothing.

**Regression.** Three exposures (a beta-like 1 ± 0.3, a correlated second exposure, log size 20 ± 2) over 200 members, 20 draws per row. The table gives the largest error of the residual against exact `Fraction` least squares, relative to the largest \|residual\|, and that error times the draw's smallest `Dⱼ/Cⱼⱼ` (the scale §6.1's tolerance uses). Different random draws move these numbers by tens of percent; a reviewer's rerun saw 1.4e-12 at 0.99999 and 2.3e-12 at 1 − 1e-6:

| Correlation of exposures 1 and 2 | LDLᵀ on centred moments (§3.4) | numpy `lstsq` | smallest Dⱼ/Cⱼⱼ | LDLᵀ error × that |
|---|---:|---:|---:|---:|
| 0 | 3.3e-15 | 4.6e-14 | 9.5e-1 | 3.1e-15 |
| 0.9 | 3.1e-15 | 1.6e-13 | 1.5e-1 | 7.2e-16 |
| 0.999 | 2.3e-14 | 2.9e-13 | 1.5e-3 | 4.5e-17 |
| 0.99999 | 9.9e-13 | 1.6e-13 | 1.6e-5 | 2.4e-17 |
| 1 − 1e-6 | 1.0e-11 | 1.0e-12 | 1.6e-6 | 2.1e-17 |

The error grows like 1 / min(Dⱼ/Cⱼⱼ), as the last column shows. The pivot threshold 2⁻²⁶ triggers beyond about 1 − ρ² < 1.5e-8, before the error grows past roughly 1e-8. For *p* = 1, the LDLᵀ path gave the same slope and residual bits as 0019 §3.2's expressions on the same data.

**Not measured:** speed. The kernels are O(m log m) (sorts) and O(m·p² + p³) (regression) per group per row, against `cs_rank`'s O(m log m) today. Phase 3's benchmark measures them.

## 10. Out of scope

- **`by=` with several Categories** (D2). A joint category in the data, or a bucket as a Category, covers the common double sort.
- **Applying a fit outside its universe:** residuals for lanes outside `among=` (D5 (e)), and regression without an intercept.
- **Overlapping report horizons** with Newey–West errors, value-weighted or signal-weighted buckets, and a random control inside the report. Case study 2 keeps its own control.
- **Fama–MacBeth regressions of future returns on several signals, risk models, covariance estimation, and optimiser-built neutral portfolios.** They need the future (research) or a solver over portfolios, not a cross-sectional operator.
- **Pooled panel regressions over a rolling window** (time × instruments).
- **Point-in-time sector or index-membership data.** Weir takes it as an input and doesn't supply it (0004 §7).
- **`cs_*` inside `scan` steps** (W0306, as today), and "as of" cross-sections with stale values (0004 D3).

## 11. Phases 1 to 3 as built

The operators, the regression, their Rust kernels and IR 28. IR N is 28 (provisional: the final number is taken at the merge), and the codes are the ones §2's D11 names. What the text above left open, or what the build made concrete:

- **The hidden outputs (D9)** come after the signal's own, in the program and so in a saved file: a Rust or C user sees them, named `_cs_check0`, `_cs_check1`, and so on. *(Approved by the owner, 31 December 2026.)* A program has them when it uses `min_count=` above 1, `cs_bucket`, `cs_winsorize` with a tail above 0, or a regression, and an output reads the result. `min_count=1` compiles to the operator alone.
- **Groups are counted from their members' rows.** Every member's row holds its group's size *n*, so the rows holding *n*, over *n*, are the number of groups. No group key is needed.
- **A group below a regression's floor has the status NaN**, a collinear one 0, a fitted one 1. That is how W0921 and W0922 are told apart.
- **An infinite exposure fails the pivot test** (its variation is NaN), so its group is counted under W0922, whose message says so. *(Approved by the owner, 31 December 2026.)* An infinite *y* gives NaN outputs with status 1, and no warning.
- **An exposure that is constant up to rounding is collinear too.** §3.4's pivot is a share of the exposure's own variation, which rounding alone can make: a constant 0.1 computed row by row gave slopes of about 1e16. So a variation at or below 2⁻⁸⁰ of the exposure's sum of squares, about 1e-12 of its size, gives NaN and W0922. For one exposure this is stricter than 0019's `Cxx ≤ 0`; every fit it lets through keeps 0019's bits. With `absorb=`, a group in which the exposure is constant (one member, say) is left out of the sum: it adds no variation. *(Approved by the owner, 31 December 2026.)*
- **`"nearest"` halfway between two values** takes the even position, as pandas' `Series.quantile` and `rolling().quantile` do in every version. Before pandas 3, its `groupby(...).quantile` takes the odd one, so §6.1's oracle for this mode is written in the test and compared with `Series.quantile`.
- **W0938 names the function the signal calls** (`cs_bucket`), not the op it compiles to.
- **An output can't be named `_cs_check0`,** or as any other hidden output of its program (W0401). A program without hidden outputs may use the name, so none that ran before stops.
- **r² with one exposure is clamped to at most 1**, as design 0019's amendment does for `rolling_regression`: on an exact fit the unclamped value can be 1 + 1 ulp.
- **`cs_std` of members that are all the same infinity is NaN,** as in pandas: an infinity has no distance to itself (`inf - inf`). "Exactly 0.0 when every member is equal" (§3.1) holds for finite values. *(Approved by the owner, 31 December 2026.)*
- **`absorb=` takes text labels, as `by=` does:** both only ask which instruments share a group, so a backtest reads a column of names.
- **W0228 also covers a bucket passed to any function that takes numbers** (`rolling_mean(bucket, 3)`, a branch of `where`), and an ordering against a series. A bucket's type equals `Category`, so it can be returned as one and a sweep can vary `k`.
- **`live.short_groups` and `live.collinear`** are on a live panel and start at 0 again after a restore: they are not in the snapshot. Live doesn't warn.
- **The regression's oracle** (§6.1) scales its tolerance by the group's largest residual. A group with as many members as the fit has coefficients has none, so there the spread of *y* is the scale.
- **Planted bugs** also cover the shift of an absorbed group, the r² clamp and the floor with groups. "Members summed in value order" is caught by cross-sections made for `cs_std`'s squares and the regression's moments, in the golden panel and in the Python tests.
- **Speed** is in [`bench/results.md`](../../bench/results.md).

## 12. Phase 4 as built

`quantile_report` and `QuantileReport` in `weir/factor.py`, and case study 2 rewritten on `cs_bucket`. What §3.6 left open, or what the build made concrete:

- **The last period** ends at the panel's last close in both `entry` modes: there is no open after it. A rebalance on the panel's last timestamp starts no period.
- **An empty bucket's return is NaN,** and the period is cash in `cumulative()`. So is a spread with an empty side, and the book behind `spread_turnover` holds nothing then.
- **Rebalances per year** are counted: the periods between the first and the last rebalance, over the years between them, rounded from 1 up. §3.6's median gap gives 365 for weekdays, which have 261, and 8,766 for the hourly bars of a session.
- **The spread's mean, t, Sharpe ratio and `periods` cover the same periods,** those in which both its buckets held something. `cumulative()` still holds cash in the others, so the Sharpe ratio is of the compounded spread without them.
- **Splits:** the prices must be split-adjusted, or `actions=` takes the table that `backtest(actions=)` does and puts the prices on the first row's shares with `weir.actions.split_column`. The table's dividends and rolls are ignored, and so is W0911, which is about what a signal knew. *(Approved by the owner, 31 December 2026.)*
- **An entry price must be finite and above 0.** Otherwise the instrument is `missed`, and is left out of `ic`.
- **A panel indexed (instrument, time)** is refused, or warned of where it isn't certain (W0984), as in the functions of 0.9.0.
- **An instrument in `buckets` that `prices` doesn't have** is `missed`.
- **`QuantileReport` also holds** `k`, `entry` and `periods`, the rebalances per year it used.
- **The study's size exposure is `log(volume / cs_mean(volume))`,** with *volume* the 30-day mean quote volume. The logarithm of the volume itself, as §4 sketches it, is an amount of money and doesn't compile (W0203). Dividing by the cross-section's mean adds the same constant to every member's logarithm, which the regression's intercept absorbs, so the residual is the same.
- **Winsorising the momentum alone can't change its quintiles.** It keeps the order, and the values it makes equal, 2% on each side, lie inside the outer quintiles. The study winsorises before the regression, where it changes the fit, and shows both.
- **Sectors aren't in the study.** The archive has none, so `by=` and `absorb=` on real groups are covered by synthetic panels only (§8, question 3).
