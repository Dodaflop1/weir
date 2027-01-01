# Design: labels, purged cross-validation and training exports (LUC-90)

Status: **Approved (owner, 11 Dec 2026)**, with every recommended answer to the open questions (§2.1). **All four phases are built: 1 (labels and splits, §16), 2 (scores, LUC-147, §14), 3 (triple barrier, §17) and 4 (predictions and the §7 study, §18).** Phase 2's warning is **W0977**, not W0944: design 0025 took W0940–W0944 first, and the coordinator allocated W0977 instead. For the same reason W0942 and W0943, as written below, are built as **W0981** and **W0982**. The decorator is `@weir.training_set`, returning `weir.TrainingSet`, so as not to clash with design 0027's `weir.dataset` and `weir.Dataset` (a tracked data file); the export it produces is a `TrainingFrame`. Throwaway prototypes (§10, not committed) measured the leaks this design closes on pure noise: shuffled k-fold, unpurged k-fold, walk-forward trained on labels not yet known, and the interval of an information coefficient against overlapping forward returns. Codes follow the coordinator's allocation for this design: compile errors **W0108–W0110**, runtime warnings **W0942–W0944**. **No new IR version** is needed (D14). Revised after the coordinator's review (§13): lead of a label, cross-sectional labels, predictions on every row, the rewrite at a lane's start, the broker equivalence, the embargo in time, the score calibration, and questions for the owner (§2.1). If the build finds one is needed after all, it takes the next free version after 18, which the coordinator assigns.

## 1. Problem

Training a model on market data needs values that look forward: the next five days' return, or whether a price reached a profit target before a stop (López de Prado's triple-barrier label, *AFML* ch. 3). Those are exactly the values Weir exists to keep out of signals. Today `lead` is always an error (W0101), so this work happens in pandas, where three leaks are routine:

- **A label in the feature frame.** Features and labels sit in one DataFrame: `df["fwd"] = df.close.shift(-5) / df.close - 1` next to `df["mom"]`. One column built from `fwd` (a "surprise" ratio, a z-score over a window that includes it), or `df.drop(columns="fwd")` forgotten, and the model is trained on the answer. Nothing marks `fwd` as different from `mom`.
- **Cross-validation that ignores overlapping labels** (*AFML* ch. 7). A 5-day label at row *t* covers the prices of rows *t*+1 to *t*+5, so it shares four fifths of its prices with the labels of the rows on either side. Shuffled k-fold puts those neighbours on both sides of the split. Contiguous k-fold still does at each fold boundary. Walk-forward without a gap trains on the last rows before the test window, whose labels end inside it.
- **Scores that assume independent periods.** 0017 scores a signal sweep with `score=ic_series(fwd)`, and treats the daily information coefficient (IC) as a return series with an interval that assumes independent days. With a 20-day `fwd`, consecutive ICs share 19 of 20 days of returns. On a signal with no edge, that interval excludes zero **58%** of the time at a nominal 5% (§10.3).

How big the first two are, on pure noise (§10.1, §10.2): k-fold with shuffled rows reports **74–76%** accuracy on a random walk; contiguous k-fold with 30 folds reports 52.1% where the honest number is 50.5%; walk-forward without a gap reports 52.8% against 50.2%. On the test rows next to a fold boundary, a model that just copies the label of the nearest training row in time scores **65%** unpurged and 50% purged.

**Goal.** Labels Weir can compute with `lead`, score and export for training, but can never feed a signal or an order; purged and embargoed splits for k-fold and walk-forward; an export of features and labels to any training library; and a way to bring a trained model's predictions back as an input that is causal by construction. Every guarantee holds and is tested: **backtest == live bit for bit**, **Rust == Python**, **no lookahead**, **no allocation or panic on the tick path** (0006 D6), and **old saved programs keep their exact outputs** (0006 D2).

### 1.1 Conventions this builds on

- **A row's timestamp is its start; its outputs are computed at its end, `end(t) = t + bar`** (0003, 0018 §1.1). An order decided at `end(t)` fills at the next row's open (0014 §4).
- **"Known at": a value with time `known_at` is visible on the first row whose end reaches it, `end(t) >= known_at`** (0018 D4 for timeframes, 0023 D3 for events). This design gives every label a `known_at` and uses the same inequality for it (D7). Walk-forward's training set is exactly the labels visible at the test window's first row (D9).
- **A lane steps only on its own rows** (0004 D2). "*h* rows later" is on the instrument's own rows. A delisting closes at the last close (0004 §5, LUC-64).
- **Brackets** fill per 0014 §3: active from the bar after they are placed, a gap fills at the open, and when one bar touches both the stop and the target, the extreme nearer the open is reached first.
- **Taint types**: 0023 D6 marks values from a restated table as `Restated[...]`, a type that spreads through every op and is refused where it would reach a signal's output or an order. `Label` is the same mechanism.
- **0017** runs sweeps, scores signals with `score=`, and does walk-forward selection (D11). Its §10 left purged cross-validation out of scope "because Weir's signals don't train on labels". This design is that case.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | The type | **`Label[unit, H]`: a taint type that carries the label's horizon *H*, in rows.** `lead(x, k)` is legal only inside a `@training_set` (D2) and returns a label of horizon **`H(x) + k`**, where `H(x)` is 0 for an ordinary value: a lead of a label looks further ahead than either. Every other op on a label returns a label whose horizon is the maximum of its inputs' horizons, so `rolling_mean(lead(r, 1), 5)` is `Label[·, 1]` and `lead(c, 5) / lead(c, 1)` is `Label[·, 5]`. **`lag(label, k)` lowers the horizon by *k*. At zero or below, the value is known on its own row and becomes an ordinary value:** `lag(lead(close, 5) / close - 1, 5)` is the past 5-row return, bit for bit `close / lag(close, 5) - 1` (§3.1). That is the "known at" rule in the type system. **A cross-sectional label never lowers** (§3.3): its horizon counts other lanes' rows, which `lag` on this lane doesn't. | (a) **A boolean taint with no horizon:** purging and walk-forward need the horizon, and `lag(label, h)` would stay tainted although it is known. (b) **Labels as plain columns built outside Weir** (today): no check at all. (c) **A separate "future" unit:** units are about what a number measures (0002); a label measured in returns is still a return. |
| D2 | Where labels live | **One decorated function returns both, and the compiler keeps them apart:** `@training_set` returns `TrainingSet(features={...}, labels={...})`. Features may not depend on a label (W0108). `ds.features` is an ordinary multi-output `Signal`: the exact program that runs live next to the model, on either engine, that `save()` writes. The labels are never saved or run live (W0110). Intermediate values are shared: the volatility that is a feature is also the barrier width of a label. | **Two functions: a `@signal` of features and a `@labels` of labels.** Safe by separation, but every shared value (a volatility used both as a feature and as a barrier width) is written twice, and the user joins the two outputs into one frame by hand, which is where the pandas leak came from. The one-function form is the pandas habit, made safe. |
| D3 | The compile errors | **W0108**: a label reaches anything that must be known on its own row: a feature, a signal's output, an order field, a condition (`among=`, `where`'s mask inside a feature), a barrier width (D6), `on=`, or a `scan` state that a feature reads. The message names the label and its horizon and suggests `lag(x, H)`. **W0109**: a label whose horizon isn't a fixed number of rows: `lead` with a `k` that isn't a positive integer constant, `lead` on the event clock (0023 D4: "the next event" has no bound) or on a higher timeframe's own clock (0018), a lead feeding a higher timeframe's aggregation (it buckets by time, so the rewrite of D4 doesn't hold), and `triple_barrier` with no `max_bars`. Purging can't bound a label with no horizon. **W0110**: a value that can't exist live is used where live needs it: `save()`, `live()` or `warmup()` of a training set with labels, a training set passed to `weir.sweep` as a strategy, and out-of-fold predictions (D10) given as an input. `lead` in a `@signal` stays W0101; its help gains a line pointing at `@training_set`. | (a) **One code for everything:** W0108's fix (lag it, or make it a label) and W0110's (use `ds.features`) differ. (b) **Warn instead of refusing:** a leak that compiles with a warning is the pandas experience. |
| D4 | How a label is computed | **A label is a causal program evaluated on the row where it becomes known, then moved back *H* rows on its own lane.** **The label is defined as this rewrite:** `f(lead(x, k), y)` at row *t* is `f(lag(x, H − k), lag(y, H))` at row *t* + *H*. Away from a lane's start that is the same value as shifting the leads, through `rolling_*`, `ema` and `scan`. At a lane's start the two differ, and the rewrite is the definition (§3.2). A lead that feeds a higher timeframe's aggregation (0018), which buckets by time and not by rows, is W0109. The rewritten program is an ordinary causal signal, compiled and run on either engine, so **Rust == Python holds for labels with no new kernel**; the move back is an index operation in Python that copies bits. Cross-sectional ops on labels (`cs_rank(fwd)`) run after the move, at row *t*'s timestamp, once the label of every lane compared is settled (§3.3, as amended). | (a) **A non-causal kernel** (`out[t] = x[t + k]`) in both engines: a kernel that reads ahead in the engines whose whole design is that nothing does, for values that never run live. (b) **Labels in pandas only, as a helper:** labels would not get the type checks of D1 and D3. |
| D5 | Fixed-horizon labels | **Written with `lead`, with one helper: `fwd_return(price, h, skip=0, log=False)` = `lead(price, skip + h) / lead(price, skip) − 1`, horizon `skip + h`.** Two forms are documented: **`fwd_return(open, h, skip=1)`** is the return a Weir strategy would earn by entering on the signal (the next open) and holding *h* bars, so it is the recommended training label; **`fwd_return(close, h)`** is the close-to-close return of the IC literature and of `weir.research.forward_returns`. **A delisting within the horizon ends the label at the delisting bar's close** (LUC-64's rule), known at the end of that bar, so delisted instruments keep their labels. **A label whose horizon runs past the end of the data is unknown (NaN), never truncated**, and the number of such rows is reported. | (a) **Close-to-close only:** a model trained on close-to-close returns learns a trade that can't be placed (an order decided at the close fills at the next open). (b) **Drop labels of instruments that delist:** survivorship bias in the training set (0004 D4). (c) **Truncate at the data end** (the return to the last price): a label of a different length looks like the others. |
| D6 | Triple-barrier labels | **`triple_barrier(open, high, low, *, upper, lower, max_bars, side=None, costs=None)`, with the broker's fill rules, so the label is the outcome of the trade Weir would place:** entry at the next open; a target at `entry × (1 + upper)` and a stop at `entry × (1 − lower)` (for a long; mirrored for `side=-1`), active from the bar after the fill; a gap through a barrier fills at the open; a bar touching both goes to the extreme nearer the open first (0014 §3); with no touch, a market exit at the open after `max_bars` bars. Widths are features known at row *t* (a label there is W0108). Outputs: `label` (+1 target, −1 stop, and the sign of the return at the vertical barrier, or 0 with `vertical="zero"`), `ret` (the trade's return, after `costs` if given), `bars` and `barrier` (which one ended it). **Meta-labels** (*AFML* §3.6): with `side=` (a feature: +1, −1 or 0), `label` is 1 when that side's trade returns more than 0, else 0, and NaN where the side is 0. Delisting and the data end as in D5. **The horizon is `max_bars + 1`.** Levels are **frozen at the signal row** (the widths read at row *t*, as `Orders(frozen=True)`), **anchored on the fill** (the next open, after `costs`' slippage when given, as the broker anchors on the slipped fill), and **on a ticked price rounded by direction** as the broker rounds them (0002 D7). When the time exit and a gap through a barrier fall on the same open, the time exit, a market exit pending at the open, fills there and `barrier` is `"time"`, as the broker does exactly one thing at the open (0016 §1). One implementation (numpy), tested against the broker (§6). | (a) **López de Prado's code as published:** barriers from the row's close, checked from the next bar, and closes only, not highs and lows. It labels a trade Weir can't place, and a model trained on it is judged by a backtest of a different trade. Available as `entry="close", path="close"` for replication. (b) **Run the broker itself, one position per row:** the broker holds one position per lane, and a label starts on every row. The equivalence test gets the same guarantee. |
| D7 | Horizon and "known at" | **Each label row has a span `[end(t), known_at]`.** For a fixed horizon, `known_at = end(row t + H)` on the lane. For a triple barrier, the end of the row whose data ended it: the touch row for a barrier, the vertical exit's row for the time limit, so `known_at` varies by row and never exceeds `end(t + max_bars + 1)`. A label is visible at row *s* when `end(s) >= known_at`: 0023's rule with `known_at` for the event's time. The training export carries `t0 = end(t)` and `t1 = known_at` per row (*AFML*'s `t1`), which D8 and D9 read. | (a) **The touch time inside the bar:** bar data has no time inside the bar; the row's end is when Weir knows it, as for every other value. (b) **The vertical barrier for every triple-barrier row** (`end(t + max_bars + 1)`): simpler, but it purges far more rows than needed when most labels end early. |
| D8 | Purged k-fold | **`PurgedKFold(n_splits=5, embargo="auto")`: contiguous folds in time, purged and embargoed per *AFML* ch. 7, with Weir's spans.** On a panel the folds are cut on timestamps, so all instruments at a timestamp are on one side. For each test fold, a training row is **purged** if its span `[t0, t1]` overlaps the test fold's `[min t0, max t1]`, and **embargoed** if its `t0` falls within the embargo after the test fold's last `t1`. **The default embargo is the features' lookback**, which Weir knows from the compiled program: the longest window over every feature, converted to time on each lane (gaps and higher timeframes included) and the largest taken (§3.5); features with unbounded memory (`ema`, `scan`, expanding ops) use the rows until an `ema`'s weight falls below 1%, or an explicit `embargo=`, and warn **W0943**. k-fold trains on the future by design: it is for choosing models and settings, and its results say so; its predictions can't come back in as an input (D10). | (a) **The embargo as a fraction of the sample** (*AFML*'s 1%): a number with no link to the features. The prototype found no measurable effect of the embargo beyond purging (0.09 ± 0.09 points, §10.1), so this is the cheaper conservative choice, not a measured one: the owner may prefer `embargo=0`. (b) **Shuffled k-fold:** 74–76% accuracy on a random walk (§10.1). (c) **Folds by instrument on a panel:** instruments at the same timestamp share the market's move, so the test fold's labels are in the training set. |
| D9 | Purged walk-forward | **`PurgedWalkForward(train=, test=, anchored=True, fit_delay="bar")`, windows in calendar time as 0017 D11. The training set for a test window starting at row *s₀* is every earlier row whose label is visible at *s₀*: `t1 + fit_delay <= end(s₀)`.** That is 0023's visibility rule, so a model deployed at *s₀* is trained only on labels that existed then. The default `fit_delay` is one bar: the model is fitted on labels known by the end of the row before *s₀*, so it exists before its first prediction is due. `fit_delay="0s"` assumes fitting takes no time (§2.1). No embargo: nothing in the training set follows the test window. The same rule applies to **0017's walk-forward on scored signals**: a score period built from a label of horizon *H* is known *H* rows later, so selection reads only the periods known at the test window's start (D12). | (a) **Walk-forward with no gap** (today's pandas habit and today's `walk_forward` on an IC score): 52.8% against 50.2% on noise (§10.2). (b) **A fixed gap of *H* rows:** right for fixed horizons, too wide for triple barriers whose labels mostly end early, and wrong on panels whose lanes have gaps. |
| D10 | Predictions back as an input | **Walk-forward predictions come back as a 0023 event input, so their join is causal by construction.** `weir.ml.walk_forward_predict(ts, fit, predict, cv=PurgedWalkForward(...))` returns `Predictions`: **one row per (instrument, test row) for every row of the test window whose features are warm**, whether or not its label is known, with `known_at = end(t) + delay`, the value(s), the window's model id and `trained_through` (the latest `t1` in its training set). Construction checks `trained_through + fit_delay <= end(s₀) <= known_at` on every row. A strategy declares `pred: Events(p=Ratio, bar="1D")` and gets `pred.table`; 0023 D3 makes each prediction visible on its own row. **Live**, the same features program runs (`ds.features.live()`), the model predicts in Python, and the prediction is pushed with `live.event("pred", known_at=end(t), p=...)` before the strategy's `update(t)`, so `backtest(live.log, pred=live.event_log["pred"])` reproduces live (0023 D10). Out-of-fold k-fold predictions are a different type (`OutOfFold`) that no input accepts (W0110). **Labels filter only the training rows, never the rows predicted:** a row whose label is unknown, in the *H* rows before a delisting or at the data end, still gets its prediction, as it would live. Otherwise the backtest would have no prediction (or 0023's held, stale one) exactly where a delisting is coming, which is lookahead. | (a) **A plain column** (`backtest(df.assign(p=preds))`): no `known_at`, nothing to check. Weir can't stop it, and the README says why not to. (b) **Model inference in the engine** (ONNX, trees in Rust): a model format, allocation on the tick path, and a second implementation to keep equal. Out of scope (§11). (c) **"Lag predictions one bar" as a convention:** one bar late, and still unchecked. |
| D11 | The export | **`ds.frame(data, engine=...)` returns a `TrainingFrame`: `X` (features, one column each), `y` (labels, a separate frame), `t0`, `t1`, `instrument`, and the row's timestamp, in time order then lane order (0004), never shuffled.** `X` is the features program's batch output, so a row of `X` is bit for bit what that program gives live. `to_numpy()` and `to_arrow()` keep `X` and `y` apart. `ts.X` and `ts.y` hold the rows where every feature is warm and the label is known (the rows dropped are counted). `ts.X_all` holds every row whose features are warm, which is what `walk_forward_predict` predicts on (D10). The splitters (D8, D9) follow scikit-learn's splitter protocol (`split(X, y, groups)`, `get_n_splits()`) without importing it, so `cross_val_score(model, ts.X, ts.y["tb"], cv=PurgedKFold(...).bind(ts))` works, and so do LightGBM, XGBoost and PyTorch, which take arrays. A foreign splitter passed to `weir.ml.cross_validate` or `walk_forward_predict` is checked against `t0`/`t1` and warns **W0942** with the number of leaking training rows. Weir depends on no training library. | (a) **One frame with label columns** (pandas): the leak D2 exists to stop. (b) **Integrations with specific libraries:** a dependency to keep current for an export that arrays already serve. (c) **Refuse foreign splitters:** people already have `TimeSeriesSplit` code; counting its leak is more useful than refusing it. |
| D12 | Scores from labels (0017) | **A score built from a label inherits its horizon, and the sweep uses it.** `ic_series(ts.y["fwd_20"])`, or `ic_series(fwd, horizon=20)` for a plain array, carries *H*. The sweep's interval for that score uses the **Hansen–Hodrick variance with *H* − 1 lags** (5.0% false positives at a nominal 5% on no-edge signals, against 58% today; §10.3), and its walk-forward drops training periods not yet known at the test window's start (D9). A score from overlapping forward returns whose horizon is unknown, or an interval forced to `"iid"`, warns **W0977** (W0944 in the draft; §14). DSR, the max-statistic p-value and PBO read the same series. Their calibration under overlap is a test of the phase that builds this (§6). | (a) **Score only every *H*-th period** (5.7%, §10.3): calibrated, but it discards *H* − 1 of every *H* periods. Offered as `overlap="skip"`. (b) **Newey–West with *H* lags:** 8.7%, still too many false positives. With 2*H* lags, 6.7%. (c) **Leave 0017 alone:** its intervals on 20-day ICs are wrong more often than right on no-edge signals. |
| D13 | Testing | **Every protection has a planted leak that a test catches** (§6). The central one is an adversary that copies the label of the training row nearest in time. On noise it can beat 50% only through overlapping labels: 65.1% on the rows next to a fold boundary unpurged, 49.8% purged (§10.1). Plus: the D1 taint through every op, the D4 rewrite against a pandas `shift(-k)` oracle, the triple barrier against the broker, truncation tests for walk-forward predictions, and the D12 calibration. | Tests of the split indices alone: they check the rule as written, not that the rule removes the leak. |
| D14 | IR and compatibility | **No new IR version, op, input kind or FFI function.** Labels never reach `save()` (W0110), `ds.features` is an ordinary signal at whatever version it needs, and predictions use 0023's event inputs (IR 17 in 0023's allocation). Every saved program, golden file and fingerprint is unchanged. `lead` in a `@signal` is still W0101 with the same span; only its help text grows. | A version for label programs: nothing saves one. |

## 2.1 Owner's decisions, 11 Dec 2026

The draft asked the owner three questions, each with a recommendation. All three were accepted as recommended.

1. **Q1, an embargo by default for k-fold: accepted as recommended.** `PurgedKFold` defaults to `embargo="auto"`: after each test fold, it drops training rows for as long as the features look back (§3.5). In the prototype the embargo changed nothing measurable once purging was on (§10.1). It is kept because it costs one lookback of rows per fold, which is small next to a fold, and because it guards against features that carry information across the boundary in ways the prototype's features didn't. `embargo=0` stays available.
2. **Q2, build phase 2 (scores) first: accepted as recommended.** Phase 2 is built before phases 1, 3 and 4 (§9). Today's sweeps give a signal scored on overlapping forward returns an interval with 58% false positives at a nominal 5% (§10.3). Phase 2 fixes that without the rest of this design.
3. **Q3, the default `fit_delay` for walk-forward: accepted as recommended, one bar.** A walk-forward model is fitted on labels known by the end of the row before its first prediction (D9), so it exists before that prediction is due, as it would live. This costs one row of training data per window. `fit_delay="0s"` (fitting takes no time) stays available.

## 3. Semantics

### 3.1 The type

```
Label[unit, H]        unit: the value's unit (0002); H: rows until it is known (H >= 1)
```

- **Constructors:** `lead(x, k)` with `k` a positive integer constant, inside `@training_set` only, of horizon `H(x) + k` (`H` is 0 for an ordinary value). `lag(lead(fwd_return(close, 5), 1), 1)` is therefore a label of horizon 5, not an ordinary value: it is `close[t+5] / close[t] − 1`. `fwd_return` and `triple_barrier` are built on `lead`.
- **Spread:** any op other than `lead` and `lag` with a label input returns a label. The unit follows the op's ordinary rule. The horizon is the maximum of the inputs' horizons. That includes stateful ops (`rolling_*`, `ema`, `scan`), `where`, `ffill`, `cs_*` (§3.3) and comparisons: `fwd > 0` is a `Label[Bool, H]`.
- **Lowering:** `lag(x, k)` of a `Label[u, H]` is a `Label[u, H − k]`, or an ordinary `u` when `k >= H`. Only `lag` lowers a horizon: `diff(x, k)` keeps *H*, because it also reads `x` itself. **A label that has passed through a `cs_*` op is marked cross-sectional and never lowers:** `lag` keeps it a label at its full horizon (§3.3).
- **Where a label may go:** a training set's `labels=`, a score (D12), and other labels. **Where it may not** (W0108): a training set's `features=`, a `@signal`'s output, any `Orders` field, a `@portfolio`'s weights, `among=`, `on=`, the widths of `triple_barrier`, and the `side=` of a meta-label.
- **A label's own warm-up.** `fwd_return(close, 5)` is NaN on the first row only if `close` is. A label that reads a feature still warming up is NaN where that feature is.

A lowered label is the causal value the rewrite produces (§3.2) and needs no special case: `lag(lead(close, 5) / close − 1, 5)` compiles to `close / lag(close, 5) − 1`, with the same ops in the same order, so the bits are equal (tested, §6).

### 3.2 The rewrite

Let *H* be a label's horizon. Replace every `lead(x, k)` by `lag(x, H − k)` and every other leaf `y` (an input or a feature) by `lag(y, H)`. The result *g* is a causal expression. The label at row *t* is *g* at row *t* + *H* on the same lane:

```
label[t] = g[t + H]            (NaN when the lane has fewer than H rows after t, see below)
```

**This is the definition of a label, not a derivation from "shift the leads".** The two agree wherever every op has the same history to read. They differ at a lane's start: shifting the leads drops the lane's first *k* rows, while the rewrite still reads them. `ema(lead(r, 1))` shifted seeds on `r[1]`, but the rewrite `ema(r)` read one row later seeds on `r[0]`, because `Ema` seeds on its first non-NaN input. A `rolling_mean(lead(r, 1), 5)` warms up one row earlier under the rewrite. The rewrite is the better definition: the label at row *t* is what a causal program knows at row *t* + *H*, which is what D7's `known_at` says, and it uses no data the lane doesn't have. The tests' oracle is built the same way (§6). **The leaves are lagged, not the result**: `rolling_mean(lead(r, 1), 5)` becomes `rolling_mean(r, 5)`, read one row later. *g* compiles as an ordinary signal, and the move back `out[t] = g[t + H]` happens in Python, per lane. A lead that feeds a higher timeframe's aggregation (0018) is refused (W0109), because a bucket is a span of time, and shifting rows moves rows across bucket edges.

**The end of a lane.** If the lane delists at row *d* < *t* + *H*, the label is *g* evaluated with the delisting close carried to the horizon: for `fwd_return` the return to the delisting close, known at `end(d)`. Only `fwd_return` and `triple_barrier` define this. A general `lead` expression on a delisting lane is NaN past the delisting, and the count of such rows is reported, so a user who writes `lead(close, 5)` directly sees how many delisted rows lost their label. If the data ends (the last timestamp of the data, not a delisting), the label is NaN, never truncated (D5).

### 3.3 Panels and cross-sectional labels

`cs_rank(fwd_return(open, 5, skip=1))`, a cross-sectional rank of forward returns, is the usual label for a panel model. The per-lane part is moved back first (§3.2). The cross-sectional op then runs at row *t*'s timestamp, over the lanes present at *t*, with the same `among=` rules as a feature (the condition must be a feature, not a label). Its horizon is the largest horizon among its inputs. **It is known when the label of every lane it compares is settled** (the owner's decision, 29 Dec 2026): known, or missing for good, as past a delisting that `_delist` marks. Its `known_at` is the latest of those times, because a rank changes when any of them does, and it is unknown while one is pending. (As first approved it ranked the lanes whose label was known by the end of the data, so more data could change a rank already counted as known.)

**A cross-sectional label never becomes an ordinary value.** *H* rows on one lane aren't *H* rows on another: `lag` counts the reading lane's rows (0004 §12). On a sparse panel where lane B trades every other day, `lag(cs_rank(fwd_return(close, 5)), 5)` on lane A, which trades daily, still holds B's return up to 10 days ahead of A's row. So `lag` of a cross-sectional label keeps it a label at its full horizon, and W0108 refuses it as a feature. A past cross-sectional rank is written as `cs_rank` of a past return (`cs_rank(close / lag(close, 5) − 1)`), which is causal on every lane. Lowering by time (a known_at per row, compared with the reading row's end) would be sound, but it is a new kind of value in the type system for a case the direct form already covers.

### 3.4 Spans and visibility

Each row of a `TrainingFrame` has `t0 = end(t)`, the time its features are known and its trade would be decided, and `t1 = known_at`, the time its label is known (D7). Two rows **overlap** when their spans `[t0, t1]` intersect. Under 0023's rule a label is **visible** at row *s* when `end(s) >= t1`, plus `fit_delay` when a model is fitted on it.

### 3.5 The splits, exactly

**`PurgedKFold`** on rows ordered by (`t0`, lane):

1. Cut the distinct timestamps into `n_splits` contiguous blocks of near-equal size. A block's rows are its test fold.
2. For a test fold with `a = min t0` and `b = max t1`: a training row is **purged** if `t0 <= b` and `t1 >= a`.
3. It is **embargoed** if `b < t0 <= b + embargo`, the embargo a duration (`embargo="5D"`, or the `"auto"` duration below).
4. The training set is every other row.

The rule is *AFML* §7.4 with Weir's spans: purge on both sides, embargo after the test fold only.

**`PurgedWalkForward`**: test windows as 0017 D11 (calendar durations, anchored or rolling, the last window may be shorter). For the window whose first row is *s₀*, the training rows are those with `t0` in the training window and `t1 + fit_delay <= end(s₀)`. The model fitted on them predicts every test row of the window.

**`embargo="auto"`** is the features' lookback, **in time, per lane**. From the compiled program, each feature reads *L* past rows of its own clock: a `rolling_mean(x, 20)` of a `lag(y, 5)` reads 24. On each lane, that becomes the time from the earliest row read to the row itself, the largest over the lane's rows, and the embargo is the largest over lanes. A count of rows on the panel's grid would understate it twice over: on a lane with gaps, 24 of its rows span more than 24 grid rows, and on a higher timeframe 20 weekly rows are about 100 daily ones. For unbounded memory, an `ema` of span *n* counts as the rows until its weight falls below 1% (about 2.3*n*), and `scan` and expanding ops have no such number: they need an explicit `embargo=` and otherwise get the lookback of their other inputs and warn W0943.

### 3.6 Predictions, exactly

`walk_forward_predict(ts, fit, predict, cv, label, delay="0s")`:

- `fit(X_train, y_train) -> model` is called once per window, on that window's training rows only. A scikit-learn `Pipeline` with its scaler inside is fitted per window too, so full-sample scaling can't happen inside `fit`.
- `predict(model, X_test) -> array` gives one value, or a fixed number of values, per test row. The test rows are every row of the window in `ts.X_all`, those with unknown labels included: a label decides whether a row is trained on, never whether it is predicted.
- Each prediction row has `known_at = end(t) + delay`, `trained_through = max t1` of the window's training rows, and the window's id.
- A deterministic `fit` gives predictions that depend only on the data up to each window's start and on the test row's features, and the set of rows predicted depends only on the features. The truncation test checks both (§6).

As an event input (0023), a prediction with `known_at = end(t)` is visible on row *t* itself: the strategy decides at `end(t)` with the prediction for row *t*'s features, and its order fills at the next open. `delay=` models inference time. With `delay` greater than 0 the prediction is visible from the first row whose end reaches it, so a slow model trades a bar later, as it would live.

### 3.7 Mistakes and what happens

| Mistake | What happens |
|---|---|
| `features={"surprise": fwd / vol}` (a feature from a label) | **W0108**, pointing at `fwd / vol`: "reads `fwd`, known 6 rows later". Help: `lag(fwd, 6)` is known now |
| `lead(close, 5)` in a `@signal` | **W0101**, as today, with a help line: "to train on future values, make them labels in a `@training_set`" |
| `lead(close, n)` with `n` a runtime value or `lead(x, 0)` | **W0109**: the horizon must be a positive integer constant |
| `features={"x": lag(lead(fwd_return(close, 5), 1), 1)}` | **W0108**: `lead` of a label adds horizons, so this is a label of horizon 5 (`close[t+5] / close[t] − 1`) |
| `features={"r": lag(cs_rank(fwd), 5)}` | **W0108**: a cross-sectional label never lowers. Help: `cs_rank(close / lag(close, 5) − 1)` |
| `resample`/a higher timeframe's aggregation over a lead | **W0109**: buckets are spans of time, not rows |
| `lead(eps.actual, 1)` on an event field | **W0109**: "the next event" has no horizon in rows |
| `triple_barrier(..., max_bars=None)` | **W0109**: a label must end; give a vertical barrier |
| barrier widths from a label (`upper=2 * fwd_vol`) | **W0108** |
| `ds.save(path)`, `ds.live()`, `ds.warmup(...)` | **W0110**: labels don't exist live. Help: `ds.features.save(path)` |
| a k-fold `OutOfFold` given as an event input | **W0110**: those predictions come from models trained on later data |
| sklearn `KFold`/`TimeSeriesSplit` given to `weir.ml.cross_validate` | **W0942**: "N training rows in fold k have labels that overlap the test fold" (the run continues) |
| `PurgedKFold(embargo="auto")` on features with an `ema` or a `scan` | **W0943**, naming the feature and the embargo used |
| `weir.sweep(..., score=ic_series(fwd_20))` with `fwd_20` a plain array | **W0977** (as built, §14): "the score's horizon is unknown; its interval assumes independent periods". Fix: `horizon=20` or a label |
| a label whose horizon runs past the data end | NaN, and `ts.censored` counts it |
| `pd.concat([ts.X, ts.y], axis=1)` done by hand | Weir can't see it. The README's ML section says why `X` and `y` are separate |

## 4. API sketch

```python
import weir
from weir import training_set, TrainingSet, strategy, Orders, Events, Price, Ratio, lag, rolling_std, log_return, where
from weir.labels import fwd_return, triple_barrier
from weir.ml import PurgedKFold, PurgedWalkForward, cross_validate, walk_forward_predict

@training_set
def momentum(open: Price, high: Price, low: Price, close: Price) -> TrainingSet:
    vol = rolling_std(log_return(close), 20)                    # a feature, and the barrier width
    return TrainingSet(
        features={"mom_20": close / lag(close, 20) - 1.0,
                  "mom_5": close / lag(close, 5) - 1.0,
                  "vol_20": vol},
        labels={"fwd_5": fwd_return(open, 5, skip=1),          # Label[Ratio, 6] (D5)
                "tb": triple_barrier(open, high, low, upper=2 * vol, lower=2 * vol, max_bars=10).label},
    )

ts = momentum.frame(panel)          # TrainingFrame: X, y, t0, t1, instrument, timestamp, censored
ts.X                                # features only; momentum.features is the Signal that made them
ts.y["tb"]                          # labels, a separate frame

cv = PurgedKFold(n_splits=5, embargo="auto")                   # D8
res = cross_validate(ts, fit, predict, cv=cv, label="tb", metric="accuracy")   # per-fold scores; non-causal

wf = PurgedWalkForward(train="730D", test="90D", anchored=True)               # D9; fit_delay one bar
pred = walk_forward_predict(ts, fit, predict, cv=wf, label="fwd_5")          # Predictions (D10)

@strategy(...)
def follow(open: Price, close: Price, pred: Events(p=Ratio, bar="1D")) -> Orders:
    return Orders(entry=where(pred.p > 0.01, 1.0, 0.0), exit=pred.p < 0.0)

follow.backtest(panel, pred=pred.table)    # visible on its own row by 0023 D3

# Live: the same features program, the last window's model, then the strategy.
feat, live = momentum.features.live(), follow.live()
# each bar, once it has ended:
#   x = feat.update(t, open=o, high=h, low=l, close=c)
#   live.event("pred", known_at=t + bar, p=predict(model, x))
#   live.update(t, open=o, close=c)
```

An sklearn user who wants nothing else:

```python
from sklearn.model_selection import cross_val_score
cross_val_score(model, ts.X, ts.y["tb"], cv=PurgedKFold(n_splits=5).bind(ts))
```

A sweep scored on a label (D12):

```python
from weir.research import ic_series
sw = weir.sweep(make, panel, grid=..., score=ic_series(ts.y["fwd_20"]))    # a label: carries H = 20
sw.report()          # the interval uses Hansen–Hodrick with 19 lags; walk-forward purges 20 periods
```

The diagnostic the first mistake in §3.7 produces:

```
error[W0108]: label leak: a feature is computed from a label
  --> research/momentum.py:12:31
   |
12 |                   "surprise": fwd / vol,
   |                               ^^^^^^^^^ reads `fwd`, a label known 6 rows later
   |
   = help: features must be known when their row ends; a label is known only after its horizon
           `lag(fwd, 6)` is known on this row, if the past return is what you meant
```

## 5. Engine plan

### 5.1 Python

- **`expr.py`:** `Label` as a type flag with a horizon, spread and lowered as in §3.1. `lead` is legal when a training set is being traced and returns a label, and is W0101 otherwise. W0108 at the points that already check W0101-class rules (outputs, `Orders`, `among=`, `on=`). W0109 in `lead` and `triple_barrier`. The `Restated` taint (0023 D6) is the model. This file is being changed by other threads, so the build rebases onto them.
- **`compiler.py`:** `@training_set` and `TrainingSet`. Tracing builds two programs: `features` (an ordinary `Signal`) and the rewritten label program *g* (§3.2). W0110 on `save`, `live`, `warmup` of a training set.
- **New `labels.py`:** the rewrite, `fwd_return`, `triple_barrier` (numpy, one implementation, run on the outputs of either engine), the move back per lane, cross-sectional labels after the move, the delisting and data-end rules.
- **New `ml.py`:** `TrainingFrame`, `PurgedKFold`, `PurgedWalkForward` (with `bind(ts)` for scikit-learn), `cross_validate`, `walk_forward_predict`, `Predictions`, `OutOfFold`, the W0942 check of foreign splitters.
- **`overfitting.py` and `sweep.py`:** a horizon on `ic_series`; the Hansen–Hodrick interval in `_score_stats` when the score carries one (with Newey–West as the fallback when the Hansen–Hodrick variance comes out negative, which it can); walk-forward's purge of unknown score periods; W0977 (§14). **`research.py` stays as it is**: a live shadow run hashes it, and `ic_series` lives in `overfitting.py`, which `research.py` re-exports.
- **`diagnostics.py`:** W0108–W0110 and W0942–W0944 with long explanations for `weir explain` (as built, phase 2's is W0977, and W0942–W0943 need new codes; see the status line).

### 5.2 IR and Rust

Nothing (D14). The label program *g* and `ds.features` are ordinary signals. Predictions are 0023 event inputs. Rust == Python for labels follows from *g* being an ordinary program. The move back and the barrier walk are one Python implementation, applied to either engine's outputs.

### 5.3 Cost

The rewrite runs one extra program per training set, the size of the label expressions. The barrier walk is O(rows × `max_bars`) in the worst case, vectorised by bar offset. A daily panel of 200 instruments × 10 years with `max_bars=20` is 10 million comparisons. Splits are index arithmetic on `t0`/`t1`: O(rows log rows) per fold.

## 6. Testing

- **The type (D1, D3).** For every op in the random program generator, a label passed through that op into a feature, an output, `Orders`, `among=` and `on=` gives W0108 at the right span. `lag(label, k)` with `k >= H` compiles and equals the hand-written causal expression bit for bit (`lag(fwd_return(close, 5), 5) == close / lag(close, 5) − 1`). With `k < H` it stays a label of horizon `H − k`. `lead` of a label adds horizons (`lag(lead(fwd_return(close, 5), 1), 1)` is W0108 as a feature). `lag` of a cross-sectional label by any *k* stays a label, and a sparse-panel case shows why (lane B every other day). Every row of §3.7.
- **The rewrite (D4).** Random label expressions with several leads, stateful ops and warm-up NaNs: the moved-back output equals an independent pandas oracle, bit for bit. The oracle follows the definition: per lane, each lead replaced by `shift(H − k)` and each other leaf by `shift(H)`, the ops in pandas (`rolling`, `ewm(adjust=False)` seeded on the first non-NaN, a loop for `scan`), then `shift(-H)`. A hand case at a lane's start (`ema(lead(r, 1))` seeding on `r[0]`) pins the definition; **Rust == Python** on *g*, on single instruments and dense and long panels.
- **Horizons are tight and honest (D7).** For random labels: replacing every value after `known_at(t)` leaves the label at *t* unchanged (no lookahead beyond the horizon). For fixed horizons, changing the row at *t* + *H* changes it (the horizon is not over-stated).
- **Features stay causal.** `ds.features` passes the existing causality, prefix, batch == live and Rust == Python tests, because it is an ordinary signal.
- **Triple barrier (D6) against the broker.** For random widths and random OHLC with gaps, ticked and unticked, with and without slippage: for rows whose trades wouldn't overlap, the label's exit price, exit bar and `ret` equal a Weir strategy entering on that row with `Orders(frozen=True, stop=from_entry(−lower), target=from_entry(upper))` (the widths read at the signal row, the levels anchored on the slipped fill and rounded by direction on ticks) and a market exit decided at the end of the `max_bars`-th bar held, bit for bit. Without `frozen=True` the broker re-reads `from_entry` levels every bar, which is a different trade. Hand cases: a gap through the stop, both barriers in one bar on either side of the open, a touch on the fill bar (not counted), the time exit and a gap through a barrier on the same open (the time exit), a delisting inside the horizon, the data end, a NaN width, meta-labels with side 0.
- **Splits (D8, D9).** For every split: no training span overlaps the test fold's `[a, b]`; embargoed rows are exactly those of §3.5; panels split on timestamps; walk-forward training rows all have `t1 + fit_delay <= end(s₀)`.
- **The leaks, on noise.** Each test fails if the protection is removed:
  - **the time-nearest-neighbour adversary** on a random walk with 20-row labels and 10 folds, scored on the test rows within *H* of a fold boundary: purged must be within binomial tolerance of 50% (the prototype: 49.8%), and the same test with purging turned off must exceed it (65.1%);
  - **walk-forward with a slow-feature nearest-neighbour model**: within tolerance of 50% with D9's rule (prototype: 50.2%), and measurably above it without (52.8%, a paired difference of 2.6 ± 0.3 points);
  - **the score interval (D12)**: no-edge signals with *H* ∈ {5, 20}, on independent, autocorrelated (AR(1)) and volatility-clustered (GARCH) returns: rejection within binomial tolerance of 5% (the prototype: 3.0–5.0% at *H* = 20), and above it with the iid interval;
  - **DSR, the max-statistic p-value and PBO on overlapping scores**: their no-edge rates are measured and reported. If one is off, the phase fixes it or documents it, as 0017 §7.1 did.
- **Predictions (D10).** Truncation: with a deterministic `fit`, replacing the data after any row's end leaves every prediction up to that row unchanged, bit for bit, **and leaves unchanged which rows up to it have a prediction**. Every row of a test window with warm features has one, including the *H* rows before a delisting and the rows at the data end. Construction refuses a table whose `trained_through` passes its window's start. As event inputs, they pass 0023's batch == live with the event log, and Rust == Python.
- **Export (D11).** `X` equals `ds.features.backtest(data)` on the kept rows, bit for bit, on both engines; `X` and `y` share no column; row order is time then lane order; `bind(ts)` passes scikit-learn's splitter checks when scikit-learn is installed (an optional test dependency).
- **Planted bugs,** each caught and then reverted:

| Planted bug | Caught by |
|---|---|
| the `Label` flag dropped by one op (one test per op) | the W0108 tests over every op |
| `lag` lowering the horizon by `k + 1` | the lowering tests (`k = H − 1` must stay a label) |
| `lead` of a label given horizon `k` or `max(H, k)` instead of `H + k` | the `lag(lead(fwd_return(close, 5), 1), 1)` test (W0108 as a feature) |
| a cross-sectional label lowered by `lag` | the sparse-panel W0108 test |
| the oracle built with `shift(-k)` on the leads (not the definition) | the lane-start hand case, which then fails: proof the test reads the definition |
| a lead allowed into a higher timeframe's aggregation | the W0109 tests |
| the rewrite lagging the result instead of the leaves | the pandas oracle, on any stateful label |
| `known_at = end(t + H − 1)` (one row early) | the horizon tightness test, and the walk-forward adversary |
| no purge, or a purge on one side only | the time-nearest-neighbour adversary |
| folds cut by instrument on a panel | the panel split test |
| the embargo before the test fold instead of after | the split tests |
| walk-forward training on `t0 < s₀` instead of `t1 <= end(s₀)` | the walk-forward adversary and the split tests |
| triple-barrier brackets active on the fill bar | the broker equivalence test |
| both barriers in one bar resolved stop-first | the broker equivalence test and its hand cases |
| labels truncated at the data end | the data-end hand case |
| delisted rows' labels dropped | the delisting hand case and the `censored` count |
| predictions stamped `known_at = t` (the row's start) | the truncation test and 0023's causality test |
| predictions only on rows whose label is known | the truncation test's comparison of predicted rows, and the delisting hand case |
| triple-barrier levels re-read every bar (not frozen), or anchored on the raw open under slippage | the broker equivalence test |
| the embargo counted in grid rows | the embargo tests on a gappy lane and a weekly feature |
| the iid interval used for a score with a horizon | the calibration test |
| a feature column copied into `y`, or a label into `X` | the export tests |

## 7. Validation

A synthetic study, committed with the phase that builds D10: a panel with a planted edge (a feature that predicts 5-day returns with a known IC of 0.03) and a panel with none. For each: purged k-fold, purged walk-forward, the walk-forward predictions traded through a strategy as an event input, and a random-entry control (0017 §17). Next to each, the pandas habits this design replaces: shuffled k-fold, walk-forward with no gap, and the iid IC interval. It passes when the honest methods recover the planted edge, find none on noise, and the pandas habits report an edge on noise. A real-data example (case study 3's coin panel) can follow once phase 3 is built.

## 8. Live

Labels never run live (W0110). What runs live is `ds.features`, an ordinary saved program with the usual guarantees, and the strategy with its prediction event input. The model runs between them, in the user's Python process. Its latency is what 0023's `delay=` and the live timing contract (`update(t)` at or after `end(t)`) are for. Retraining is a new walk-forward window: a new model from the labels known at its start, swapped in between updates. Weir doesn't schedule it.

## 9. Phases

1. **Labels and splits:** `Label`, `@training_set`, `lead` in training sets, the rewrite, `fwd_return`, W0108–W0110, `TrainingFrame` and the export, `PurgedKFold`, `PurgedWalkForward`, `cross_validate`, W0942 and W0943, and their tests and planted bugs. No engine changes.
2. **Scores (D12), built (§14):** the horizon on `ic_series`, the Hansen–Hodrick interval, walk-forward's purge of unknown score periods, W0977, and the calibration of DSR, the max-statistic p-value and PBO under overlap. This phase fixes a wrong interval in today's sweeps. It doesn't depend on phase 1 (`horizon=` works on plain arrays), so the owner may want it first.
3. **Triple barrier and meta-labels (D6)** and the broker equivalence test.
4. **Predictions (D10):** `walk_forward_predict`, `Predictions`, `OutOfFold`, the live recipe and the §7 study. Needs 0023's event inputs built.

## 10. The prototypes (not committed)

Four numpy scripts in a scratch directory, run on a 4-vCPU cloud VM. scikit-learn wasn't installed, so the nearest-neighbour model was written in numpy.

### 10.1 k-fold on noise

A Gaussian random walk of 3,000 rows. Features: the price minus its 50-row mean, the 50-row return, and the 50-row mean (a slow feature, so rows near in time are near in feature space). Label: the sign of the next 20 rows' return (*H* = 20). Model: 5-nearest-neighbours (L1). Mean accuracy over 40 paths (5 folds) and 60 paths (30 folds):

| Split | 5 folds | 30 folds |
|---|---|---|
| shuffled k-fold | 74.4% (se 0.3) | 75.5% (se 0.3) |
| contiguous k-fold | 51.0% (0.6) | 52.1% (0.5) |
| purged | 50.8% (0.6) | 50.5% (0.5) |
| purged + embargo (50 rows) | 50.7% (0.6) | 50.5% (0.6) |

At 30 folds, the paired difference between contiguous and purged is 1.62 points (se 0.12), and between purged and purged with embargo 0.09 (se 0.09): no measurable effect of the embargo here (D8 (a)). The leak of contiguous k-fold is in the rows next to each boundary, so it grows with the number of folds.

**The time-nearest-neighbour adversary** (D13): each test row gets the label of the training row nearest in time, which on noise can only help through overlap. 200 paths, 10 folds, scored on the test rows within 20 rows of a fold boundary: unpurged 65.1% (se 0.5), purged 49.8% (0.7), purged with embargo 49.9% (0.5).

### 10.2 Walk-forward on noise

The same data and model, anchored, the first 600 rows to train, then test windows of 60 rows. 40 paths:

| Training rows | Accuracy |
|---|---|
| every row before the window (no purge) | 52.8% (se 0.4) |
| rows whose label is visible at the window's start (D9) | 50.2% (se 0.5) |

Paired difference 2.57 points (se 0.27).

### 10.3 An IC score with overlapping labels

50 instruments, 2,000 days of independent Gaussian returns. The signal is a 20-day sum of independent noise (persistent, no edge). The score is the daily Spearman IC against the 20-day forward return, as `ic_series(fwd_20)` computes it. 300 panels; the share whose 95% interval on the mean IC excludes zero:

| Interval | False positives at a nominal 5% |
|---|---|
| iid (0017's `_score_stats` today) | **58.3%** |
| every 20th day only | 5.7% |
| Newey–West, 20 lags | 8.7% |
| Newey–West, 40 lags | 6.7% |
| Newey–West, 60 lags | 7.0% |
| Hansen–Hodrick, 19 lags | **5.0%** |

Why *H* − 1 lags: with no edge and serially independent returns, two ICs *H* or more days apart use disjoint, independent forward returns, so their covariance is zero, however persistent the signal. What can break the calibration is dependence in the returns themselves. A second run (300 panels each, different seeds, Hansen–Hodrick with 19 lags against the iid interval) varied that and the signal's persistence:

| Returns | Signal persistence 20 days | Signal persistence 100 days |
|---|---|---|
| independent | 3.3% (iid: 54.3%) | 4.3% (iid: 59.3%) |
| AR(1), φ = 0.1 | 3.0% (iid: 54.7%) | 4.3% (iid: 60.3%) |
| GARCH(1,1), α 0.10, β 0.85 | 4.3% (iid: 55.7%) | 4.0% (iid: 57.3%) |

With 300 panels the standard error at 5% is about 1.3 points. Every case is within two of 5% or below it, and the first table's 5.0% on other seeds is consistent with them. Phase 2's calibration test varies return autocorrelation and volatility clustering, not the signal's persistence (§6).

## 11. Out of scope

- **Model inference inside the engine** (ONNX, gradient-boosted trees, linear models in Rust). A refit-per-window linear model could later be written as Weir expressions with weights as event inputs; not here.
- **Sample weights by label uniqueness and sequential bootstrap** (*AFML* ch. 4). `t0` and `t1` are exported, so users can compute them.
- **Combinatorial purged cross-validation** (*AFML* ch. 12). The splits of D8 are its building block, and 0017's CSCV covers selection among settings.
- **Fractional differencing, bet sizing, feature importance** (*AFML* chs. 5, 10, 8).
- **Labels live** (a delayed stream of realised labels, for monitoring a model's decay). They could be a 0023 event input stamped `known_at`, but nothing here needs it.
- **Scaling fitted on the whole sample outside Weir.** Weir can't see a `StandardScaler` fitted before the split. Causal scaling belongs in the features (`rolling_*`, expanding), and anything else inside `fit` (§3.6).

## 12. References

- M. López de Prado (2018), *Advances in Financial Machine Learning*, Wiley: ch. 3 (labeling: fixed horizon, triple barrier, meta-labeling), ch. 7 (cross-validation: purging and embargo).
- L. P. Hansen and R. J. Hodrick (1980), "Forward exchange rates as optimal predictors of future spot rates", *Journal of Political Economy* 88(5).
- W. K. Newey and K. D. West (1987), "A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix", *Econometrica* 55(3).
- A. W. Lo (2002), "The statistics of Sharpe ratios", *Financial Analysts Journal* 58(4).
- Weir designs 0004 (panels, delistings), 0014 (fills and brackets), 0017 (sweeps, `score=`, walk-forward), 0018 (timeframes, "known at" for bars), 0023 (events, "known at" for events, `Restated`).

## 13. Revisions after review

The coordinator's review of the first draft (9 December 2026):

1. **`lead` of a label** had horizon `k`, so `lag(lead(fwd_return(close, 5), 1), 1)` lowered to an ordinary value that is a 5-row lookahead. Now `H(x) + k` (D1, §3.1), with a §3.7 row and a planted bug.
2. **Cross-sectional labels** lowered by `lag`, which counts only the reading lane's rows. On a sparse panel that leaks another lane's future. Now they never lower (D1, §3.3).
3. **Predictions** existed only on rows with a known label, so the backtest had none in the *H* rows before a delisting, which is lookahead. Now every row with warm features is predicted, and labels filter only training (D10, D11, §3.6), and the truncation test compares the rows predicted.
4. **The rewrite at a lane's start** isn't the same as shifting the leads (`ema` seeds on the first non-NaN input, windows warm up earlier). The rewrite is now the definition and the oracle follows it. Leads into a higher timeframe's aggregation are W0109 (D4, §3.2, §6).
5. **The broker equivalence** now specifies frozen levels, the slipped-fill anchor, tick rounding by direction, the time exit against a gap on the same open, and `H = max_bars + 1` (D6, §6).
6. **Questions for the owner** added (§2.1), with `fit_delay` now one bar by default (D9).
7. **The embargo** is computed in time, per lane (D8, §3.5).
8. **§10.3's caveat** was wrong: the signal's persistence doesn't matter beyond *H* − 1 lags. It is replaced by a calibration over return dependence, which was run.

## 14. Phase 2 as built (LUC-147)

The owner approved the ten answers below on 18 Dec 2026, each as recommended. Everything is in `overfitting.py`, `sweep.py` and `diagnostics.py`. **`research.py` is byte for byte unchanged.** It re-exports `ic_series`, `walk_forward`, `pbo` and `deflated_sharpe` from `overfitting.py`, so they gain their new keywords without any edit to it. No IR, engine, Rust or FFI change.

| # | Question | As built |
|---|---|---|
| 1 | Where the horizon lives | `ic_series(fwd, horizon=20)` returns its score function with the attributes `horizon` and `overlap`. The sweep reads them and keeps them as `SweepResult.horizon` and `.overlap`. A score function of the user's own may set the same attributes. |
| 2 | What it counts | A whole number of periods of the score series, at least 1. `horizon=1` says the periods don't overlap. Durations are refused. |
| 3 | When W0977 fires | Once per sweep: when the score is `ic_series` with no horizon, or when `overlap="iid"` is forced with a horizon above 1 or with none. A score of the user's own with no `horizon` doesn't warn: Weir can't tell whether it reads forward returns. |
| 4 | Choosing the interval | `ic_series(..., overlap=)`: `"hansen_hodrick"` (the default), `"skip"` (the sweep's row, its Sharpe ratio, mean, period count and interval, from every *H*-th period alone, counted from the first finite one; its interval is NaN, with W0977, when fewer than two of those are finite) or `"iid"` (today's interval, which warns). `"skip"` changes only the row: DSR, PBO and walk-forward read every period. |
| 5 | The table's interval | Lo's interval, `se = sqrt((q + sr²/2) / n)`, where `q` is the Hansen–Hodrick long-run variance ratio over *H* − 1 lags with equal weights. When that ratio is zero or negative, Newey–West with Bartlett weights over *H* lags is used (`_overlap_ratio` says which). **Amended by the owner, 18 Dec 2026, after review:** `q` is divided by `1 − (2H − 1)/n`, the critical value is Student's t with `n/H − 1` degrees of freedom (`_t_quantile`, pure Python), and below 2*H* finite periods the interval is NaN with W0977. See "Short scores" below. Missing periods pair by position: a lag joins two periods only when both are finite. Without a horizon, or with `horizon=1`, the row is bit for bit what it was. |
| 6 | Walk-forward's purge | `walk_forward(..., horizon=H)`: for a test window starting at period *a*, the training rows are those before *a* − *H*. A period's score is known *H* periods later, and the pick must exist by the end of the period before the window (D9's one-bar `fit_delay`). Positions count the input's periods, including those NaN in every column, which the matrix drops. `windows` gains `purged_periods`, the training rows left out. `SweepResult.walk_forward` passes the score's horizon. |
| 7 | Walk-forward's interval | With a horizon above 1, the out-of-sample Sharpe ratio's interval in `stats` is Hansen–Hodrick's too, so the report's `walk_forward_ci` is as well. |
| 8 | DSR and the max statistic | With a horizon, `SweepResult.deflated_sharpe` and `report` default to `block = 3H`, so `p_max`, `n_eff`, `dsr_eff`'s benchmark and `dsr_serial` read the overlap. `report` adds `horizon` and `dsr_serial` rows (only with a horizon: a sweep without one reports today's rows). `dsr` stays the published, i.i.d. one. The rule approved was "the smallest multiple of *H* that holds 5%", but no multiple does; see below. |
| 9 | PBO | `pbo(..., horizon=H)` leaves the last *H* − 1 periods of every block but the last out of both halves, so no in-sample period shares a forward return with an out-of-sample one. The mirror-split shortcut still holds. `SweepResult.pbo` passes the horizon. |
| 10 | Existing results | No change. Without a horizon every table, statistic and report is bit for bit as before. The only difference is W0977 on a sweep scored by `ic_series(fwd)` with no horizon. No test in the suite sweeps with `ic_series`, so none changed. |

**Measured no-edge rates** (`tests/test_overlap_intervals.py` with `WEIR_SLOW=1`, every draw seeded). The scores are daily Spearman ICs of persistent no-edge signals against *H*-day forward returns, on 30–50 instruments.

| Statistic, nominal 5% | *H* = 5 | *H* = 20 |
|---|---|---|
| table interval, Hansen–Hodrick as amended (independent / AR(1) / GARCH returns; 300 panels of 2,000 days) | 4.7% / 7.7% / 5.7% | 4.3% / 5.7% / 7.7% |
| table interval, iid (today) | 35.7% / 39.0% / 38.7% | 55.7% / 54.0% / 60.0% |
| `p_max`, block 3*H* (10 correlated settings, 1,000 days, 400 sweeps; other seeds 6–10%) | 8.5% | 9.8% |
| `p_max`, block 1 (today) | 43.5% | 60.8% |
| `dsr_serial` > 0.95 at block 3*H* | 2.2% | 2.8% |
| `dsr` (published, iid) > 0.95, reported | 15.0% | 27.8% |

- **`p_max` reads about 8% at a nominal 5% under overlap**, against 41–61% before. Longer blocks don't help: at 4*H*, 5*H*, 6*H* and 8*H* it stayed at 7–10%, because longer blocks leave too few of them for the multiplier's null. Computing `p_max` from every *H*-th period alone held 3.8–5.5%. But that is a different statistic (the best setting on the subsample), and with *H* = 20 it leaves too few periods for most sweeps. So block 3*H* is the default and the rate is documented here and in the docstrings. `dsr_serial` is the conservative reading. **With more data it improves:** at *H* = 20, 400 no-edge sweeps of 10 settings each, `p_max` at block 3*H* read **7.5% at 1,000 periods, 8.2% at 2,000 and 5.2% at 5,000** (binomial se about 1.2 points; `test_no_edge_rate_by_length`, under `WEIR_SLOW=1`). The excess shrinks as the number of 3*H* blocks grows. *Since 25 December 2026, `p_max`, `n_eff`, `dsr_eff` and `dsr_serial` are NaN, with W0977, on fewer than ten blocks (30 horizons of periods). On overlapping scores with no edge, `p_max` was below 5% in 31 to 46% of 400 simulated tests with two blocks, 15 to 22% with four. In 2,000 tests each, with horizons of 5 and 20 and with 5 and 30 settings, it was 11 to 13% with ten blocks, 9 to 11% with fifteen or twenty and 8 to 10% with forty.*
- **PBO** on no-edge scores with the overlap of an IC against 20-period returns (moving sums of 20 independent draws, 50 settings, 12 blocks of 40 periods, 1,000 matrices) averaged **0.413 unpurged and 0.495 purged**. The overlap at the block boundaries makes selection look better than it is, and the purge removes that.
- **Walk-forward** with a `select` that picks the setting with the best IC over its last *H* training periods (an adversary that can gain only through overlap), *H* = 10, 40 panels: mean out-of-sample IC **0.088 unpurged** (se 0.002) and **−0.002 purged** (se 0.002).
- **The interval's calibration** is a little above §10.3's on some cells (7.7% with GARCH at *H* = 20, where §10.3 had 4.3%). These are smaller panels (50 instruments, 2,000 days, a 20-day signal), and every cell is within three binomial standard errors of 5%.
- **Short scores** (found in review). For a demeaned series the sample autocovariances over all lags sum to −γ₀/2, so with *n* ≤ *H* periods the Hansen–Hodrick sum is 0 up to rounding, and the interval collapsed: 15 no-edge ICs at *H* = 20 excluded zero 57% of the time. Above *H* the same downward bias, about a factor `1 − (2H − 1)/n`, made short scores over-reject. On the worst case for overlap (each period the sum of *H* independent draws), 4,000 scores per cell, the share of no-edge intervals that exclude zero:

  | *n* | 2*H* | 3*H* | 5*H* | 10*H* | 20*H* |
  |---|---|---|---|---|---|
  | *H* = 20, as first built | 49.8% | 33.8% | 21.4% | 12.4% | 8.5% |
  | *H* = 20, as amended | 0.0% | 3.4% | 6.6% | 5.9% | 5.3% |
  | *H* = 5, as first built | 42.1% | 28.8% | 17.2% | 11.1% | 8.2% |
  | *H* = 5, as amended | 0.0% | 1.3% | 3.8% | 5.6% | 5.5% |

  A floor of 1 on `q` didn't help (48% at 2*H*). The every-*H*-th-period estimator held 5–8% but uses 1/*H* of the periods. The owner approved the correction with the t critical value. Below 2*H* the correction is undefined, so there is no interval: NaN, and W0977 once per sweep ("fewer than two horizons of periods"). The same applies to walk-forward's out-of-sample interval and to `"skip"`.

**Tests** (`tests/test_overlap_intervals.py`): the variance ratio against a direct formula, the Newey–West fallback, and missing periods; `_t_quantile` against a t table; short scores (NaN at *n* = 2, at *n* ≤ *H*, at *H* + 1 and 2*H* − 1, finite at 2*H*, the walk-forward case, one W0977 per sweep) and the calibration by length above, with the uncorrected interval as the planted bug; `ic_series`'s checks; the row bit for bit without a horizon, the Hansen–Hodrick width, and `"skip"`; the interval's calibration over *H* ∈ {5, 20} and three kinds of returns, with the iid interval as the planted bug; walk-forward's training end at *a* − *H* − 1, a lure placed in the purged periods that the purge ignores and that no purge takes, the horizon counted in input periods, its interval, and the adversary above; PBO unchanged when the left-out periods change, and its no-edge rate; `p_max` and `dsr_serial` under overlap, with block 1 as the planted bug; and the sweep: W0977 once per sweep and only when it should fire, and every statistic of a `SweepResult` equal to the function it wraps with the horizon. The default run uses smaller sizes and finishes in seconds; `WEIR_SLOW=1` runs the sizes above.

**Not done here:** phase 1's labels, which would carry *H* into `ic_series(ts.y["fwd_20"])` by themselves. Until then the horizon is given by hand.

## 15. Walk-forward on scores (LUC-149)

The owner approved the five answers below on 18 Dec 2026, each as recommended. The change is in `overfitting.py` and `sweep.py`. `research.py` is unchanged. Before this change, `walk_forward` compounded the spliced test-window scores into an equity curve (`cumprod(1 + s)`) and ran `stats()` on it. For an IC that produced a meaningless return, drawdown and ruin, and one IC of −1 zeroed the curve. On such a matrix the out-of-sample Sharpe ratio read 1.19 where the sweep's own reading of the same series is 2.65, with a −100% "return" and W0910. §14 item 7's interval is now the table's (below) rather than one computed from that curve.

| # | Question | As built |
|---|---|---|
| 1 | How walk-forward knows | `walk_forward(..., score=True)`. The flag is explicit, not inferred from `horizon=`. `SweepResult.walk_forward` passes it for every signal sweep (a signal sweep always has `score=`), along with the score's `overlap`. |
| 2 | Switching cost | It is a fraction of equity, and a score has none. With `score=True`, any `switch_cost` other than None raises a ValueError, and so does a signal sweep's (a number, a function or `"holdings"`). |
| 3 | Missing scores | A pick's NaN scores stay NaN in the spliced series and are left out of `stats`, as in the table. **So do the periods NaN in every setting (amended after review):** the matrix drops them for selection, but the spliced series is cut from the input's own timeline, so they stay in place and the Hansen–Hodrick lags and `"skip"`'s stride count them by position, as `_overlap_ratio` and `_skip_periods` do for the table. Before the fix, a sweep whose forward returns were blank on 3 timestamps had a walk-forward `sharpe_lo` of −26.90 under Hansen–Hodrick, where the table's reading of the same periods and pick is −26.66. Under `"skip"` it was −31.2 over 4 periods, where the table's is −128.3 over 3. Selection and `windows` read the matrix as before (NaN as 0), so the picks don't change. A cash window scores 0, so a failure to pick counts against the procedure instead of being hidden, and NaN where no setting has a score. Nothing at a change of pick touches a score: the switch-cost step `(1 − c)(1 + s) − 1` doesn't run, because with c = 0 it still rounds (a relative error of 9e-5 at 1e-12). |
| 4 | The result | `stats` is `_score_stats` of the spliced series: `sharpe` (the information ratio for an IC), `sharpe_lo`, `sharpe_hi`, `score_mean` (the mean out-of-sample score: a mean, not a sum, so it doesn't grow with length) and `periods`. The interval follows `overlap=`, with W0977 below two horizons as in §14. Nothing is compounded and there is no equity curve. The series keeps the key `returns`. Every result gains `kind` (`"score"` or `"returns"`). `report()` adds `walk_forward_score_mean` for a signal. |
| 5 | Returns | With `score=False`, the default, every output is bit for bit as before: eight recorded cases (durations, rolling windows, fixed and functional switching costs, horizons 1 and 5, a reference column, a NaN) compared byte for byte before and after the change. |

**Tests** (`tests/test_walk_forward_scores.py`): the IC of −1 that ruins the returns reading, against score mode with no warning; the spliced series and `score_mean` by hand; the same picks and windows in both modes; NaN kept out; periods NaN in every setting kept in place, standalone and in a sweep with blanked forward returns, against `_score_stats` of a series built by hand on the input's timeline (with the gap-closed reading as the planted bug); a cash window over a gap; scores of 1e-12 passed bit for bit through changes of pick; a cash window at 0; `overlap` (including `"skip"`) and W0977; the refusals; and the sweep's walk-forward and report equal to `walk_forward(score=True)`. `test_overlap_intervals.py`'s sweep test now compares against `score=True`. Its old reference compounded the ICs, reached zero equity and reported a NaN interval.

## 16. Phase 1 as built

Two new public modules, `weir.labels` and `weir.ml`, and `weir.training_set` and `weir.TrainingSet`. Small additions in `expr.py` (the label's fields on `Expr`, `lead`), `compiler.py`, `sweep.py`, `live.py`, `frames.py` and `overfitting.py` call into them. No IR, engine, Rust or FFI change, and `research.py` is byte for byte unchanged. Where the design left a choice, or the code it builds on had moved, the smallest reading that keeps its guarantees was taken:

| # | Point | As built |
|---|---|---|
| 1 | The rewrite (§3.2) | A label is computed in two steps. The largest causal parts of its expression are the leaves; an ordinary `Signal` computes them on the data's rows. The rest, the rewritten *g*, reads them as columns, lagged as §3.2 says, on each instrument's own rows, and its output is moved back *H* rows. Both run on the engine chosen. The step between them is what lets a delisted instrument have *H* more rows (next point) without inventing timestamps that its events, timeframes or cross-sections would see. |
| 2 | A delisting (D5) | Each instrument's rows are padded by *H* for *g*. Only the exit price of `fwd_return` reads the delisting close there. Every other lead past the last row is unknown, and so is every label computed from one, even through `fillna` or a comparison. `fwd_return(open, ...)` takes the close from the training set's `close` input, adjusted as the price is. Without a usable one, data in which an instrument delists raises a `ValueError` that says to add it. A trade that would enter after the last row has no label. **Only the data says that an instrument delisted:** a `_delist` column, 1 on its last row, the input strategies already have (0004 §5); on an earlier row it is an error. As first built, rows that ended before the panel's last timestamp counted as a delisting, as they do for a strategy's backtest. That made labels depend on where the data is cut: with one row of B missing on the newest day, B's last five labels became shorter returns marked as known, and a panel with coins that ended on a Sunday gave every stock's Friday row a return of 0. Without the column those labels are unknown, as at the data's end. |
| 3 | `known_at` (D7) | Computed per row, by the same recursion as the value: the end of the last row it reads, infinite where the data ends first. For a stateful op it is the latest over the rows its state still holds: its window for `rolling_sum`, `rolling_mean`, `rolling_max`, `rolling_min`, `rolling_median`, `rolling_rank`, `rolling_skew` and `rolling_count`; for `ffill`, the row whose value it holds and those after it; every row before for `ema`, `cumsum`, `scan` and the expanding ops. (As first built it was every row before for all of them. Once a comparison could stay unknown in mid-data, that lost 900 of 1,000 rows of a 3-row mean of a rank.) **`rolling_std`, `rolling_var`, `zscore`, `rolling_corr`, `rolling_cov` and `rolling_regression` wait for every row before as well.** Both engines update them from row to row, which leaves a rounding residue of the rows that left the window. Reading their window alone was tried and dropped: the residue is at most 5e-13 of the value on ordinary data, but a comparison on top of it can break a tie, and a rank of 1.5 that counted as known became 2 with more data. A known label must not change. Sums and means keep a compensated sum, and were exact in every test on ordinary data (13.9 million known labels on 600 random panels, comparisons on top of them included). They moved, by up to 4e-15 of their value, only after values a billion times larger had left the window. A cross-section's is the latest among the instruments it compares, within their `by=` group and `among=`, those whose label turns out missing included. The same recursion runs a second time for when a label is **settled**: there, what a delisting leaves unknown for good (a plain `lead` past it, a trade that would enter after it) is settled at the end of the delisting bar, and an instrument whose rows just stop never is. An instrument that stops without `_delist` so leaves the comparisons of its last *H* rows unknown for every instrument, and `frame()` warns **W0979**, once, with how many do and at how many timestamps each final label is lost to them (against the same labels with those instruments taken as ended). An instrument counts as stopped when the data goes on after its last row for at least as long as it usually pauses: the 99th percentile, over its days, of the longest gap that ends on each. Over all gaps, the nights and weekends of intraday bars would not show. |
| 4 | Labels carried out of a training set | A label stored in a global and returned from a `@signal`, put in an `Orders` field or a portfolio's weights is W0108, checked on every compiled program's outputs. So is a lowered one, whose inputs belong to another program. |
| 5 | Labels given as data | `ts.y`, or a column of it, passed to `backtest`, `warmup` or a live panel is W0110: the frame's `attrs` name its horizons. pandas drops `attrs` in most joins, so a frame assembled by hand (`df.assign(p=ts.y["fwd"])`) is still not caught, as D10 (a) says. |
| 6 | The live program | `features` is an ordinary signal whose text and fingerprint don't depend on the labels. `adjusted()` used in the labels alone gives it no `actions` input. |
| 7 | The bar's length | The spans need `end(t)`, and nothing in D2 gives it. `frame(data, bar=)` takes it, and needs it unless the function's own timeframes or event inputs declare one (the owner's decision, 25 Dec 2026). As first built it was read from the shortest spacing between rows, which ends the longer bars too early where lengths differ: a panel with a daily and an hourly instrument trained on labels not yet known, and monthly predictions were stamped up to 3 days before their month ended. No check can tell daily bars followed by hourly ones from hourly data with gaps, so nothing is guessed. Where lengths differ, `bar` is the longest one. That makes `t1` and a prediction's `known_at` late, never early. **Nothing in the data bounds how early a bar ends:** the row after a session's last hour is a night or a weekend away, and an instrument with one row a day may have one-hour bars. (The gap to the next row, as built before, let 122 of 356 k-fold runs leak in the review.) So a span opens at the row's **start**: `t0 = start(t)`, compared strictly. D8's `t1 >= a` with `a = min end` is `t1 > min start`, `t0 <= b` is `start < b`, and the embargo drops `b <= start < b + embargo`. With bars of one length these are the same rows as §3.5's. Walk-forward likewise can't read `end(s₀)`: the training rows are those with `t1 + fit_delay <= start(s₀)`. The default, `"bar"`, is the time the first row's own bar takes, so its rule is `t1 <= start(s₀)`, the same rows as before with bars of one length. `"0s"` is now the same, one row stricter than D9's, and a duration is counted from `start(s₀)`. `ready_by` in `Predictions.windows` is `start(s₀)`. A `bar=` that doesn't match the spacing isn't refused: a longer one is what mixed lengths need, and a shorter one is right for data with gaps. It warns **W0978** when the bar looks too short (the owner's decision, 27 Dec 2026): at least 90% of an instrument's rows, and 10 of them, are followed by a longer gap, and one length of gap makes up at least 20% of them. The second condition keeps a stock that trades in under a tenth of its minutes quiet, whose gaps have many lengths. Daily bars stamped at the open with their session's length (`"390min"`) are exempt: 3 to 24 hours, rows a day apart, none at midnight in the data's own time zone (UTC without one). Rows of one instrument that repeat whole, time and values, give W0930, as a strategy's do. |
| 8 | `X`, `y` and several labels (D11) | `X` and `y` hold the rows where every feature and **every** label is known, and `t1` has a column per label. A splitter bound with `bind(ts)` uses the latest of them. (`bind(ts, "fwd")`, which used that label's, was taken out after the review: a row is in `ts.X` only if the other labels came to be known too, which may have been after the test rows began.) `cross_validate(label=)` uses every row where that label is known, and that label's spans. |
| 9 | `censored` | A table: for each label, the rows it is unknown on because the instrument's rows end (`data_end`) or it delists (`delisted`, from `_delist`). A comparison that waits for another instrument counts under `data_end`. `dropped` counts the rows left out of `X`. |
| 10 | The automatic embargo (§3.5) | Read from the features' compiled program, row by row on each instrument, on the clock each op steps on. `ffill`, `valuewhen`, `bars_since` and event inputs also have no end to their memory, so they warn W0982 with `ema`, `scan` and the expanding ops. The factors of `adjusted()` don't count: they cancel in every feature. **The labels' lookback counts too** (the largest of both): `fwd_return(close, 5) / rolling_std(log_return(close), 20)` on a row after the test block reads the bars the test labels end on, and changing them moved 804 of 12,564 training labels in the review. It is read from the labels' programs in the same way, with a triple barrier's widths, and W0982 names labels as well as features. `bind(ts)` counts every label, `cross_validate(label=)` its own. |
| 11 | W0981 | Counts a training row when its span meets that of any test row, which for shuffled folds is the exact form of D8's rule. |
| 12 | `ic_series(ts.y["fwd_20"])` | Brings the label's horizon, in rows. On a panel whose instruments have gaps, *H* rows can be more than *H* periods; give `horizon=` there. |
| 13 | The index | Read as everywhere in Weir (`clock.time_index`, and a panel's order by the same check), and `X`, `y` and the spans keep the data's own, as a signal's output does. `fwd_return(close, k)` is `weir.research.forward_returns(close, k)` as corrected in 0.9.0, bit for bit, and scores a signal the same in `ic_series`. One instrument's rows indexed by (date, time of day), or a wide table of dates by times, are refused, told apart by `forward_returns`' own test: laid out as a panel, the next row was the same time a day later, and a prediction for 15:30 was stamped 01:00. The error gives the line that makes the index, once that line has worked on the data. So is one instrument whose bars, shorter than a day, repeat timestamps that are all dates alone: each would count as known one bar after midnight. Other repeated timestamps, as ticks have, are allowed. Whole-number dates in a panel's index warn W0983 whatever the function reads, since `frame()` always reads the rows' times. |

**Tests** (`tests/test_labels.py`, `tests/test_ml.py`): a label through every op of the compiler's own list, into a feature and out into a signal; random labels against the same expression written as a causal signal and moved back with pandas, bit for bit, on both engines, with gaps, missing values and a delisting; labels with a pandas spelling; the lane-start case; every row of §3.7 that phase 1 covers; `known_at` from both sides (nothing after it matters, and the row it ends on does); the splits against their rule written as loops; the embargo against hand counts, and against features recomputed with everything before it changed. On noise, the time-nearest adversary and the slow-feature walk-forward score 50% within three standard errors, and fail to without the purge. The planted bugs of §6 that this phase covers run in the suite, each required to fail the test named for it.

**The leak detector** (`tests/test_label_leaks.py`) knows the splits' rule as little as it can. Random panels mix daily, hourly-session, 4-hour and once-a-day bars whose real lengths only the test knows, with instruments that end, pause, miss rows, miss their newest rows or delist, and labels that look back. For each split, every price that comes to be known while the test labels do is changed, and no training row's features or label may move. For random cuts of the data, no label or prediction there may differ from the whole data's. On the code before the review it finds each of the three leaks above, and each is also planted back, one at a time. Labels that compare instruments, in 40 forms, are cut at random as well, with an instrument that stops or pauses in mid-data: none known at a cut may change its `known_at`, or its value, with the rest of the data. Every value is compared bit for bit, with comparisons on top of rolling means, sums and deviations among them.

## 17. Phase 3 as built

`weir.labels.triple_barrier` returns a `TripleBarrier` of four labels: `label`, `ret`, `bars` and `barrier`. One numpy walk computes them (`labels._walk`), one bar at a time for every open trade together, whichever engine computed its inputs. No IR, engine or Rust change.

| # | Point | As built |
|---|---|---|
| 1 | `barrier` | Labels are numbers, so its values are 1 (target), −1 (stop), 0 (time limit) and 2 (a delisting's close), not strings. `bars` counts from the entry's bar to the exit's, `max_bars` at the time limit. |
| 2 | A lagged outcome | `lag` never turns a triple-barrier label into an ordinary value, as for a cross-section (D1): the walk is Python code apart from the program that runs live, so a feature read from it could not run there. It is W0108, and its help says to use a past return. |
| 3 | The time limit | The exit is decided at the end of the last bar held. When that bar, the entry's or the time limit's has no prices, the broker would act on another bar, so the label is missing. A bar without prices in between is skipped, as in the broker. |
| 4 | A delisting | Closes at the delisting bar's close, after that bar's levels, with `barrier` 2 (the broker's reason `close`). As for the time limit, `label` is the return's sign, or 0 with `vertical="zero"`. It needs the `close` input, as `fwd_return` does. |
| 5 | Widths | A number must be above 0; `float("inf")` leaves that barrier out. A width missing on a row gives no label there. |
| 6 | `side=` | A series, or the constant 1 or −1. With it, `label` is the meta-label. |
| 7 | `costs=` | Constants only. `commission_per_order` is refused: it depends on a size, which a label doesn't have. So are amounts per unit on adjusted prices. |
| 8 | `entry="close", path="close"` | Taken together or not at all; the horizon is then `max_bars`. |

**Tests** (`tests/test_triple_barrier.py`): random bars with gaps, missing rows, random widths and sides, on and off a tick grid, with three kinds of costs, `max_bars` from 1 to 13, ending at the data's end or in a delisting. For every row, the label's entry price, exit price, bars held, reason, return and `known_at` equal the trade that `Orders(frozen=True, stop=from_entry(-lower), target=from_entry(upper))` makes through the broker, bit for bit, on both engines. Thirteen planted bugs (the brackets on the fill bar, the stop first, a gap filled at the level, levels anchored on the raw open, a gap before the time limit, rounding the wrong way and others) each fail that comparison. A hand case for each rule of §6, `known_at` from both sides, and what is computed from an outcome: leads, windows, cross-sections.

## 18. Phase 4 as built

`weir.ml.walk_forward_predict`, `Predictions` and `OutOfFold`, and the study of §7 in [`case-studies/purged-labels/`](../../case-studies/purged-labels/). One line in `events.py` refuses out-of-fold predictions. No IR, engine or Rust change.

| # | Point | As built |
|---|---|---|
| 1 | The columns | One value per row is `p`; several are `p0`, `p1`, .... The table also has `window` and `trained_through`, and `instrument` on a panel. `Predictions` keeps each window's model in `models`, for the live run. |
| 2 | Midnights | The bars of daily data end at midnight, and design 0023 refuses a `known_at` that is always at midnight, since it is usually a date. The table therefore has the event log's own column, `reported_known_at`, which says that these are times. `pred.table` works as `pred: Events(p=Ratio, bar="1D")` with nothing more to declare. |
| 3 | Every warm row | As D10 says, with one limit: a window that starts before any label is known has no model, so it has no predictions. |
| 4 | Other splitters | They are checked as in `cross_validate` (W0981). A fold whose model needed labels not known when its first test row begins is then refused, because `Predictions` holds only what could have existed. `PurgedKFold` is refused at once. |
| 5 | `OutOfFold` | `cross_validate(...).predictions`. Walk-forward's are out-of-fold too when they come from `cross_validate`, which predicts only the rows whose label came to be known. The object, its table and a column of it are all W0110 as an event input or as data, while pandas keeps their `attrs`. |
| 6 | The study (§7) | On 24 panels with a planted correlation of 0.03 and 24 with none, averaged. A single panel can't decide the comparison with random entries: the model leans the same way on many instruments at once, so its results spread wider than the random runs' do (over 36 other panels with no edge, its percentile averaged 50, but 7 of them were at 97 or above, or 3 or below). |

**Tests** (`tests/test_predictions.py`): changing or removing everything after a row leaves every earlier prediction, and which rows have one, the same to the bit, for a fixed-horizon label and a triple barrier, on a panel with gaps, a delisting and a late listing; each model's training rows are exactly those known in time; the design's three planted bugs; `Predictions`' own refusals; out-of-fold predictions refused in five forms; and the live recipe of §4, bar by bar with the model changing at each window, against the backtest, on both engines.
