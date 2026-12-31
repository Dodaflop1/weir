# Design: a fragility report (`weir.research.fragility`)

Status: **Approved (owner, 11 Dec 2026)**, with every recommended answer to §11's questions accepted. **Phase 1 built** (LUC-148: the report with no engine change; the owner's answers for it in §12, as built in §13). **Phase 2 built** (the delay and the worst fill, IR 33; as built in §14). **Phase 4 built** (the volume cap, §15). Proposed in LUC-87 (8 December 2026). Revised the same day after review: the delay moved to the broker (D3, D4), the shift rows' baseline, drop-best after a ruin, `prepare=` for derived inputs, and the validation candidates. The measurements in §7.1 come from a throwaway prototype run on the current `main` (Rust engine, a cloud VM), described there and not committed.

## 1. Problem

A backtest makes assumptions it never states. An order fills at the very next open. Costs are what the user typed. Bars start where the data vendor started them. Every trade happened, including the one lucky trade. The market could take any size. A result that only works under all of these at once is fragile. It will not survive a slow order router, a wider spread, or a vendor that cuts bars five minutes later.

The case studies already show it. The bull flag's 1-minute profit is one trade: without CCTG on 3 December it loses $3,807. UT Bot on BTC goes from a Sharpe of −1.02 with no costs to −9.89 at ATR Trend's costs. Each case study found this by hand, with a rerun written for that case.

**Goal:** one call reruns a strategy under a fixed set of small, realistic stresses and shows which ones break it:

- an extra bar of delay on every order;
- doubled and tripled costs;
- a worse fill rule (the next bar's worst price);
- shifted bar boundaries;
- dropping the best few trades;
- a volume cap.

This document proposes `weir.research.fragility(strategy, data)` and its report. Every stress is applied **without changing the user's rules**. A stress is an option on the broker, a change to the data's bar grid, or a change to the finished equity curve. It is never an edit to the program the user wrote. Every Weir guarantee holds for every stressed run: **backtest == live bit for bit** (for the stresses that can run live), **Rust == Python**, **no lookahead** in the rules, and **no allocation or panic on the tick path**.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | Where the code lives, given that `research.py` must not change | **A new module, `python/weir/fragility.py`, re-exported as `weir.research.fragility` by `weir/__init__.py`**, which sets the attribute on the `research` module object after importing it (§5.1). `research.py` stays byte for byte the same, so the bull-flag shadow run's `research_py` hash and its `research_sources()` fingerprint don't move. `from weir.research import fragility`, `weir.research.fragility(...)` and `from weir.research import *` all work, because importing `weir.research` always runs `weir/__init__.py` first (checked on a copy of the package, §7.1). | (a) **Add it to `research.py`:** the shadow run would refuse to run. (b) **Only `weir.fragility.fragility`:** works, but the issue and the docs name `weir.research.fragility`, next to `random_entry_control`. (c) **Also a top-level `weir.fragility()` function:** it would shadow the `weir.fragility` submodule's attribute, and which one wins depends on import order. 0021's `weir.capacity` has the same clash, which its build should check. |
| D2 | The stresses and their defaults | **Eleven rows: the baseline, nine single stresses and one combined row.** `baseline`; `delay_1` (one extra bar on every order); `costs_x2` and `costs_x3`; `worst_fill`; `shift_1/3` and `shift_2/3` (bar boundaries moved by a third and two thirds of a bar); `drop_best_1` and `drop_best_3`; `volume_cap_10pct` (at most 10% of each bar's volume); and `combined` (delay 1 + costs ×2 + the volume cap when it can run). Every default can be changed or turned off by argument (§4). | (a) **A score per stress, or one fragility number:** it hides which assumption the result depends on, and that is the useful answer. (b) **More severe defaults** (costs ×5, three bars of delay): almost everything breaks, so the report stops telling strategies apart. The defaults are the size of a realistic mistake in an assumption. |
| D3 | How a stress is applied without changing the user's rules | **Only through the broker's params and flag bits, never through the rule nodes.** `Strategy._stressed(delay=, costs_x=, capacity=, worst_fill=)` returns a new `Strategy` built from the same `fn`, as `with_entries()` does today. The function is traced again, and **the stressed program's rule nodes are the baseline's, node for node**. Only the broker line differs (its cost params, and the delay, worst-fill and capacity blocks), so its fingerprint differs from the baseline's, and nothing else does. A test checks this (§6). These options **survive `with_entries()`**, which the control needs (D13). Shifts change the data, and dropping trades changes the finished equity curve, so neither touches the program. | (a) **Wrap the decided `Orders` fields in `lag()` in the compiler** (this document's first draft, and the prototype): it needs no engine change, and it is bit for bit the same as D4's broker delay. But the stressed program then gains lag nodes, so it is no longer the user's rules plus broker options. That is the line the brief draws. It stays as the test oracle for D4; the owner chose the broker delay (§11, Q1). (b) **A user-written factory, as `weir.capacity` takes:** delay and costs need no factory, because `Strategy` already holds `fn`, `costs` and `size`. Asking for one would stop people from running the report on the strategy they already have. |
| D4 | Delay: what exactly is late, and where | **A broker-side delay: a `delay` block on the broker (bit 6 of 0022's flag word, one param `d`, 1 ≤ d ≤ 64).** Every order the rules decide at a close reaches the broker `d` bars later. The broker keeps the last `d` values of its order args in a ring buffer allocated when the program is built, and reads its order args from bar *t − d*: `entry` (0 before the first decision), `exit` (false), `stop`, `target` and `breakeven` levels including `from_entry(r)` ratios, and the `limit()` price (NaN before the first decision, which keeps no level and places no limit, by 0014's rules). **Not delayed:** `exit_on_close` (a market-on-close is placed ahead of time from the clock, and W0106 already keeps it from reading the bar); a sleeve's delisting close (forced, 0004 §10); 0021's `open_volume` (it is the broker's view of the market, not a decision); and OHLC and `volume`. A delayed market entry therefore fills at `open[t+2]`, a trailing stop moves a bar late, and `frozen` levels are those decided with the delayed signal. It is causal, so it runs live, saves, and snapshots (the buffer is state). **It shares the engine phase and the IR version with the worst fill (D6, D15).** It is tested bit for bit against the rules lagged in the compiler (D3a), which the prototype already checked against rules lagged by hand. | (a) **Lagged `Orders` fields in the compiler** (D3a): no engine change and available in phase 1, but the stressed program gains lag nodes. Not taken: the brief asks for broker options, and the owner chose the broker delay (§11, Q1). (b) **Delay market-on-close too:** an intraday strategy's 15:55 close would become the next day's first bar, which tests overnight risk rather than latency. (c) **An unbounded `d`:** the buffer would have to grow; 64 bars bounds it at construction, and the tick path never allocates. |
| D5 | Costs ×2 and ×3 | **Every field of `Costs` multiplied:** `commission_pct`, `commission_per_unit`, `commission_per_order`, `slippage`, `half_spread`, and the `*_ticks` fields (whole ticks stay whole). Not scaled: 0021's impact `k` and 0022's financing (borrow, funding), which are market rates, not execution costs. **A strategy with no costs gets the same program**, and the sweep's fingerprint deduplication (0017 §4.1) marks the row `same_as` baseline. The report then says "no effect: the strategy has no costs" and warns W0923. A strategy backtested at zero cost hasn't passed a cost stress. | Add a floor (say 5 bp a side) when costs are zero: a number Weir would invent for every market. The user sets realistic costs. |
| D6 | The worse fill rule | **`worst_fill`: every fill that the TradingView model prices at the open or at a stop level is priced at the bar's worst price instead.** A buy fills at the bar's high and a sell at its low. This covers market entries and exits, both legs of a reversal, 0021's carried rests, and triggered stops, gapped or not. Limit entries and targets keep their level, since a limit never fills worse than its price. Market-on-close keeps the close, an auction price. When a bar touches both stop and target, the stop fills first, which is the pessimistic path. Slippage and spread still apply on top. **It is a bound, not a tradable rule:** a fill at the bar's high reads the bar's high. So it is **backtest only**: `live()` refuses it, as it refuses 0021's `open_from="fill_bar"`, and `save()` refuses it too (unlike `fill_bar`, which saves), so a saved program can never carry the bound into a deployment. 0021's intra-bar causality test runs without it. **It needs an engine change** (§5.3): bit 5 of 0022's broker flag word, with no params, args or outputs, at **the next free IR version when it is built (19 or later; design 0024 also needs one, and whichever is built first takes the lower)**. | (a) **Emulate it with data or slippage:** the worst price depends on the order's side, and the data has one `open` column. A constant slippage can't be "the high for buys, the low for sells". (b) **Require limits and targets to trade through their level by a tick:** a separate optimism (queue position) that belongs to a fill model of its own (0021 §10). (c) **Leave it out:** the issue asks for it, and of all six stresses it is the only hard upper bound on fill optimism. |
| D7 | Shifted bar boundaries | **The bars are rebuilt from finer data (`base=`) with their start moved by ⅓ and ⅔ of a bar**, rounded down to a whole number of base steps. For example, 15-minute bars from 1-minute data are shifted by 5 and 10 minutes, and 24/7 daily bars from hourly data by 8 and 16 hours. The OHLCV aggregation is first open, highest high, lowest low, last close and summed volume. Only whole buckets are kept. Any other input needs `aggregate={"col": "last" or "first" or "sum" or "max" or "min"}`, or **`prepare=`, a function from the rebuilt bars to the extra input columns**, for inputs computed from the bars that no first/last/sum rule reproduces on a shifted grid (the bull flag's `prev_close` and `base_vol`: the previous session's close and a volume baseline to the same time of day). `prepare` is applied to the offset-0 rebuild too, so the shift rows and their baseline are computed the same way. Without either, the stress is not run (W0923). **The shifted rows are compared with the offset-0 rebuild, not with `data`:** their verdicts use the rebuild's Sharpe and lower bound (§3.5), and the rebuild is its own row, `shift_0`. If its backtest is not `data`'s backtest bit for bit (a vendor's own bar conventions, a session filter, or `base` covering a shorter window), the report shows both baselines and warns W0924. **Without `base=`, or with daily bars of a session market, the stress is not run** (W0923). Moving a session's daily bar would change which auction the close is. | (a) **Shift by dropping the first k rows:** that moves the sample, not the bar boundaries. (b) **Resample `data` itself to coarser bars:** a different strategy, at another timeframe. (c) **Every offset (14 for 15-minute bars):** costs scale with the count, and a third and two thirds already show whether results depend on where bars start. `shifts=` takes any list. |
| D8 | Dropping the best few trades | **Post-processing of the baseline's equity, with no rerun.** Each bar's equity change is split between the trades open on it (§3.4). On a reversal bar, the closing trade gets its P&L less what it had already earned, and the opening trade gets the rest. This attribution is exact by construction: in the prototype each trade's increments summed to its P&L within 7e−15. The *k* trades with the highest P&L are removed, as if the account were flat on their bars. **With compounding sizing** (`percent_of_equity`) the removal is multiplicative: those bars' returns become 0 and later sizes scale with the smaller equity. **With fixed sizing** (`units`, `contracts`, `notional`, `risk`, whose sizes don't depend on equity) the money is subtracted. **Defaults: k = 1 and k = 3.** The report also gives the best trade's and the best three's share of net P&L. | (a) **Subtract the money under compounding:** wrong. In the prototype it drove a 100%-of-equity account to −608% (ruined, W0910), because later trades were sized from equity that included the dropped profits (§7.1). (b) **Rerun without those entries:** with `when_in_position="reverse"` the previous position then stays open, which creates a new trade instead of removing one. (c) **Drop a share (5%) by default:** it punishes positive skew, not luck. The prototype's robust trend follower (trade P&L skew +4.6) breaks when its best 5% are removed, and so does the fragile strategy. With k = 1 and 3, the trend follower holds, then weakens, and the fragile strategy holds. |
| D9 | The volume cap | **0021's capacity broker (approved), `Capacity(max_participation=0.10, impact=0.0)`**, at the strategy's own capital. If the strategy already has `capacity=`, the stress halves its `max_participation` and keeps its `k`. It needs a `volume: Volume` input (0021 D2). A strategy without one is not run, with W0923 and 0021's hint. It **can't run until 0021's phases 1 and 2 are built** (the capacity broker in both engines). Until then the row is "not run: needs design 0021" (W0923). | (a) **Add a `volume` input behind the user's back:** the strategy would read a column it never declared. (b) **Run 0021's capacity report here:** capital levels are a separate question (`weir.capacity`). This stress asks only whether the strategy survives a cap at the size it was tested at. |
| D10 | The combined row | **One row with the realistic stresses together: delay 1, costs ×2, and the volume cap when it can run.** Frictions interact: one bar of delay on a strategy with a thin edge per trade turns small costs into large ones. The worst fill, shifts and dropped trades stay out of it, because each is already a bound or a test of the sample. | (a) **No combined row:** the prototype's robust strategy holds under delay and weakens under costs ×2. The two together take its Sharpe from +2.66 to +1.61, which neither row shows. (b) **All the stresses combined:** it almost always breaks, so it tells nothing apart. |
| D11 | The machinery | **`weir.sweep` (0017), unchanged.** The stresses that change the program are the settings of a factory, `make(stress=name)` → `strategy._stressed(...)`, passed as `settings=`. Each row is that program run alone, bit for bit (0017 D13), on both engines, in parallel (`workers=`). Rows that compile to the same program are run once (`same_as`), which is how D5 detects "no effect". Each shift is a sweep of the baseline setting over the shifted data. Dropping trades works on `sw.result(0)`, the baseline rerun alone (the same bits). | (a) **A loop of backtests:** loses the workers, the deduplication and the per-setting reduction that 0017 built and tested. (b) **Settings as lanes of one panel:** 0017 D2 measured it slower. |
| D12 | What is reported | **One row per stress:** its status (`ran`, `no effect` or `not run: reason`), Sharpe with Lo's 95% interval (`stats()`'s own), the trade count, return, max drawdown and `ruined`, and the change from the baseline Sharpe with the share kept. A **verdict**: `breaks` if the stressed Sharpe is ≤ 0 (it crosses zero); `weakens` if it stays above 0 but its interval now includes zero while its baseline's didn't; `holds` otherwise. A row's baseline is `baseline`, except for the shift rows, whose baseline is `shift_0` (D7). `rep.breaks` lists the stresses that cross zero, and `rep.worst` is the lowest row. **If the baseline's interval already includes zero**, the header says so. `holds` then only means the point estimate stays positive, and the report can't make the result more credible than it was. A baseline Sharpe ≤ 0 gets verdict `n/a` throughout. | (a) **A paired test of each Sharpe difference** (Jobson–Korkie with Memmel's correction): it asks whether the stress *changed* the Sharpe, which it nearly always does. The question here is whether the result *survives* it. Left for later (§10). (b) **Multiple-comparison corrections across stresses:** the worst of eleven rows is biased *downward*. That is the conservative direction for a fragility test, and it is said in the header. |
| D13 | Combining it with the random-entry control | **Opt-in, `control=runs` (default 0). The control runs under the baseline and under every stress that changes the program, with common random numbers.** The random entry columns are drawn once from `seed`, in `random_entry_control`'s order, and the same columns are used for every stress. Each stressed probe is `strategy._stressed(...).with_entries()`, so delay delays the random entries too, and costs and caps apply to them too. Dropped trades are dropped from each random run by the same rule. Each row then shows the stressed Sharpe's percentile among the stressed random runs. **The baseline row equals `random_entry_control(strategy, data, runs=, seed=)` exactly** (a test). This tells two failures apart (§3.6). If a stressed Sharpe crosses zero but still beats the random runs, the timing edge is real and the frictions eat it. If its percentile falls to the middle, the stress removed the edge itself. In the prototype, the fragile strategy beat 100% of random runs at costs ×2 (Sharpe −8.42 against their median −21.03), but only 59% under one bar of delay. A strategy taken from a sweep warns W0908 as `random_entry_control` does. | (a) **The control on the baseline only:** it can't tell "costs eat a real edge" from "the edge was the fill". (b) **Fresh draws per stress:** the differences between rows would then mix the stress with the draws. (c) **0017 §17's circular shift:** that fixes a best-vs-best maximum over correlated settings. A single strategy has no such maximum, and the uniform draw keeps the baseline equal to the control people already run. |
| D14 | Warnings | **W0923: a stress in the report was not run, or had no effect**, once per call, listing each one with its reason (no `base=`, a session's daily bars, no `volume` input, no costs, an input with no aggregation rule, a stress whose engine phase isn't built). A report with a silent gap reads as a pass. **W0924: the offset-0 rebuild from `base=` doesn't reproduce `data`'s backtest** (D7): the shift rows are compared with the rebuild, and the warning says by how much the two baselines differ. A stressed run that ruins the account doesn't repeat W0910 per row: `stats()` warns on every call, so the report suppresses those warnings while it computes the rows, records each ruin in the row's `ruined` column, and re-emits one W0910 naming the ruined rows. | One warning per skipped stress: on a strategy without volume and without `base=`, every call would print three warnings that say one thing. |
| D15 | Engine and IR | **Nothing new for costs, shifts, dropped trades or the volume cap** beyond what exists or 0021 builds: costs are existing params, and the cap uses 0021's broker at 0021's IR version. **One engine change, two broker blocks, one IR version**, the next free IR version when it is built (19 or later; design 0024 also needs one, and whichever is built first takes the lower): **bit 5, worst fill** (no params, args, outputs or state; it changes the raw price of the fills D6 lists), and **bit 6, delay** (one param `d`; no args or outputs; state: a ring buffer of `d` rows of the 7 order args, allocated when the program is built). Both in `Broker.step` (Python) and `broker.rs` (Rust). A program without the bits keeps its text, fingerprint, outputs and goldens. Nothing allocates or panics on the tick path. | (a) **A separate `fills="worst"` fill model:** 0014 §4 leaves room for one, but it would be a second broker to keep equal across engines, for one price rule. (b) **Delay in the compiler, no engine change** (D3a, Q1). |
| D16 | Scope: which programs | **`@strategy`, single instrument and panels with sleeves.** With sleeves, the options apply to every lane, dropped trades are attributed per lane and summed into the account, and shifts rebuild each instrument's bars. **`@portfolio` is refused in v1** (0015's broker has no `with_entries`, no trade list of the same kind, and no worst-fill or delay path yet). So are signals, which have no trades. | Include portfolios now: costs and delay would carry over (lagged weights), but dropping trades and the worst fill need 0015's own rules. That is a phase of its own if the owner wants it. |
| D17 | Validation | **The robust case is synthetic; the real data shows fragility.** No case-study strategy has a Sharpe interval above zero, so none is a credible robust case, and on real data `weakens` can't occur (§3.5). (1) **Synthetic, with known answers, in CI:** a strategy robust by construction (an EMA crossover on drift regimes: a planted edge) and one fragile by construction (a next-open bounce after a drop in a bar's last minute). This is the prototype of §7.1, which already gives the expected verdicts. (2) **Real data, in `case-studies/fragility/`, importing the studies read-only:** **the bull flag on 5-minute bars at its 1c/share cost row** (Sharpe +2.36, interval −2.07 to +6.78; one trade is most of the profit), expected fragile; and **Momentum Sequence on NQ 1h** at the script's costs (+0.88, −0.37 to +2.13), which its own study calls mostly market exposure, run as **a demonstration of the report on a real strategy, not as a robust case** (§7.2). | (a) **Momentum Sequence as the robust case** (this document's first draft): its interval includes zero and its study attributes it to market exposure. (b) **Synthetic only:** the point of the report is what it says about strategies people really run. (c) **The bull flag's zero-cost row** (+2.57): its cost rows would show no effect (D5). |

## 3. Semantics

### 3.1 The rows

For a strategy `s` with `Costs` `c`, on `data`, in this order:

| Row | Program | Data | Equity |
|---|---|---|---|
| `baseline` | `s` | `data` | as run |
| `delay_1` | `s._stressed(delay=1)` (broker bit 6) | `data` | as run |
| `costs_x2`, `costs_x3` | `s._stressed(costs_x=2)`, `(costs_x=3)` | `data` | as run |
| `worst_fill` | `s._stressed(worst_fill=True)` (broker bit 5) | `data` | as run |
| `volume_cap_10pct` | `s._stressed(capacity=Capacity(0.10, impact=0.0))` | `data` | as run |
| `combined` | `s._stressed(delay=1, costs_x=2, capacity=...)` | `data` | as run |
| `shift_0` | `s` | `base` rebuilt at offset 0 (then `prepare`) | as run; the shift rows' baseline |
| `shift_1/3`, `shift_2/3` | `s` | `base` rebuilt at the offset (then `prepare`) | as run; compared with `shift_0` |
| `drop_best_1`, `drop_best_3` | `s` | `data` | the baseline's, with the best *k* trades removed (§3.4) |

Each row's statistics are `weir.research.stats` with the call's `periods` and `freq`, exactly as `Result.stats()` computes them. Only the stress differs between rows: capital, sizing and annualisation are the same, and the data window too, except that the shift rows and `shift_0` cover `base`'s window.

### 3.2 Delay (D4)

For `delay=d` (default 1), the compiler builds the broker node from the user's `Orders` exactly as today and sets bit 6 with param `d`. At each bar *t*, before 0014 §4's steps, the broker pushes this bar's order args into its ring buffer and reads the ones from bar *t − d*:

```text
entry, exit, stop, target, limit, breakeven     → their values at bar t − d
                                                  (before bar d: entry 0, exit false, the rest NaN)
from_entry(r)                                   → r at bar t − d (the ratio is an arg like the levels)
exit_on_close, delist, open_volume, OHLC, volume → their values at bar t (not delayed)
```

Everything else in the step is today's. The result equals the same broker without the bit, fed with the order args lagged by `d` (with `fillna(·, 0)` for `entry` and `fillna(·, false)` for `exit`). That equality is the test oracle (§6), and the prototype checked the lagged form against rules lagged by hand, bit for bit, on both engines (§7.1). `with_entries()` replaces `entry` with the `_entry` input before the broker node is built (as `_run_fn` does today), so a delayed probe delays the random entries as well.

### 3.3 The worst fill (D6)

With the flag bit set, the broker's step changes only the raw price (`raw`) of these fills. Slippage, half spread, 0021's impact and commission are then applied as today.

| Fill | Today | Worst |
|---|---|---|
| Market entry, market exit, either leg of a reversal, 0021's `rest` | `open[t]` | `high[t]` for a buy, `low[t]` for a sell |
| Stop, crossed intrabar | the level | `low[t]` for a sell stop, `high[t]` for a buy stop |
| Stop, gapped through at the open | `open[t]` | the same extreme |
| Limit entry, target | the level, or the open on a gap | unchanged |
| Market-on-close, delisting close | `close[t]` | unchanged |
| Stop and target both touched on one bar | the extreme nearer the open first (`tv_exit_fill`) | the stop first |

The trade list, sizing (from `raw ± adv`) and the P&L identity are unchanged. On a tick grid, the high and low are already on the grid, so no new rounding is needed.

### 3.4 Dropping the best trades (D8)

From the baseline's bars (one instrument; per lane with sleeves):

1. `prev[t]` is the equity before bar *t* (capital at *t* = 0), and `Δ[t] = equity[t] − prev[t]`.
2. **Attribution.** Walk the bars. A trade opens on its entry-fill bar and closes on its exit bar. Each bar's `Δ` belongs to the open trade, if there is one. If a bar closes one trade and opens another (a reversal, or 0016's second exit), the closing trade gets `pnl − (what it has earned so far)` and the opening trade gets the rest. Bars with no open trade belong to no trade. A trade still open at the end is not in the trade list and is never dropped.
3. **Drop.** Take the *k* trades with the highest P&L (ties: the earlier trade) and let `drop[t]` be their attributed part of `Δ[t]`.
4. **Rebuild.** With compounding sizing (`percent_of_equity`): `e'[t] = e'[t−1] · (1 + (Δ[t] − drop[t]) / prev[t])`. With fixed sizing (every other mode): `e'[t] = e'[t−1] + Δ[t] − drop[t]`. Both start from capital. With sleeves, each lane is rebuilt this way and the lanes are summed into the account.
   A bar with no close has no equity (since 0.9.0): it changes nothing, the next bar with an equity takes the whole change since, and a trade that opened or closed there does so on that bar. The rebuilt equity is blank on the same bars.
5. **Ruin.** The rebuild stops at the first bar where the baseline's equity or the rebuilt equity is at or below zero, as `stats()` stops there, and later bars keep that value. So the division by `prev[t]` only ever sees positive equity: before the baseline's ruin, `prev[t] > 0`. A rebuilt curve that reaches zero is ruined, and `stats()` reports it as for any run (W0910, once for the report, D14).
6. `stats(e', pnl without those k)`.

With *k* = 0, the row is the baseline's own statistics (short-circuited, not rebuilt). The rebuilt curve is a counterfactual, "flat on those bars". It is not a rerun: with "ignore", a signal that fired during a dropped trade and was ignored stays ignored. The README says so.

### 3.5 Verdicts (D12)

With the row's baseline Sharpe `S₀` and lower bound `L₀` (`baseline`'s; for the shift rows, `shift_0`'s), and the row's `S` and `L`:

```text
if S₀ ≤ 0:        n/a              # nothing to break
elif S ≤ 0:       breaks           # crosses zero
elif L₀ > 0 ≥ L:  weakens          # still positive, no longer significant
else:             holds
```

A row that was not run has no verdict. The header line reads, for example: *"Baseline Sharpe +3.67 (+1.69 to +5.65). Breaks under: delay_1, costs_x2, costs_x3, combined, shift_1/3, shift_2/3. Weakens under: none. Not run: worst_fill (needs the worst-fill engine phase), volume_cap_10pct (no volume input)."*

### 3.6 The control under stress (D13)

For `control=R`:

1. The entry plan (`research._entry_plan(baseline result, start)`) and a generator `default_rng(seed)`. Draw the *R* random entry columns in `random_entry_control`'s order (`research._entry_column`), once.
2. For each row that changes the program, run `s._stressed(...).with_entries()` on each of the *R* columns. For the drop rows, apply §3.4 to each random run of the baseline probe. The random runs drop their own best *k* trades.
3. The row's `control_pct` is `research._ranked(row Sharpe, random Sharpes)["percentile"]`, with the random median.

Shift rows have no control column in v1, because the shifted data has another bar grid and its own entry plan. `research._entry_plan`, `_entry_column` and `_ranked` are read by `fragility.py`, not changed.

How to read the two numbers together:

| Stressed Sharpe | Percentile under the stress | Reading |
|---|---|---|
| > 0 | high | the result survives the stress |
| ≤ 0 | high | the timing is real, but this friction eats it: the strategy needs cheaper execution, not better signals |
| any | falls to the middle | the stress removed the edge itself (the edge was in the fill, the boundary or a few trades) |

## 4. API sketch

```python
from weir.research import fragility

rep = fragility(strategy, data,
                base=minute_bars,          # finer bars for the shift stress (D7); None: not run
                prepare=None,              # rebuilt bars -> extra input columns (D7)
                periods=365, freq="D",     # as stats()
                delay=1,                   # bars; 0 turns the row off
                costs=(2, 3),              # multipliers; () turns the rows off
                worst_fill=True,           # D6, once its phase is built
                shifts=(1/3, 2/3),         # fractions of a bar
                drop_best=(1, 3),          # trade counts
                max_participation=0.10, impact=0.0,   # D9, once 0021 is built
                combined=True,             # D10
                control=0, seed=0, start=0,           # D13: random runs per row
                aggregate=None,            # rules for inputs other than OHLCV (D7)
                workers=None, engine=None) # passed to weir.sweep

rep.table       # one row per stress (and shift_0): stress, status, sharpe, sharpe_lo, sharpe_hi, trades, return_pct,
                #   max_drawdown_pct, ruined, d_sharpe, kept, verdict, control_pct, control_median
rep.breaks      # ["delay_1", "costs_x2", ...]: the stresses whose Sharpe crosses zero
rep.worst       # the row with the lowest Sharpe
rep.best_share  # the best trade's and the best three's share of net P&L
rep.result("delay_1")    # that row's program run alone: a full Result
rep.program("delay_1")   # its Strategy (save(), live(); refused for worst_fill)
rep.sweep       # the underlying SweepResult (0017)
print(rep)      # the text report (§7.1 shows its shape)
```

- **Inputs:** `strategy` is a `@strategy` (single instrument or with sleeves). `data` and `**cols` are what `backtest` takes.
- **Cost:** 7 programs on `data` (the baseline, delay, two cost rows, worst fill, cap, combined) plus 3 on the rebuilt bars (`shift_0` and two shifts): about 10 backtests. Dropped trades need none. With `control=R`, add *R* × 6 (the rows that change the program, the baseline's being `random_entry_control`'s own *R*). The prototype's 35,040-bar strategies took 2.5 s each, including 300 control backtests (§7.1).
- **Errors:** a portfolio or a signal is refused (D16). So is a `base` that isn't finer than `data`'s bars, or that doesn't divide them.

## 5. Implementation plan

### 5.1 The module and its re-export (D1)

- **`python/weir/fragility.py`** (new): `fragility`, `FragilityReport`, the row definitions, `_shift_bars` (D7), `_drop_best` with the attribution of §3.4, the verdicts, the control under stress (§3.6), the text report, W0923 and W0924. It imports `weir.research` (`stats`, `_entry_plan`, `_entry_column`, `_ranked`, `_warn_selected`) and `weir.sweep`, and changes neither.
- **`python/weir/__init__.py`**, right after `from . import research`:

  ```python
  from .fragility import fragility as _fragility
  research.fragility = _fragility   # research.py stays byte for byte the same: the bull-flag shadow run hashes it
  del _fragility
  ```

  Why it is safe: `import weir.research` and `from weir.research import fragility` both run the package's `__init__` before the name is looked up, so the attribute is always there. The shadow run's `research_sources()` walks only functions whose `__module__` is `weir.research`, and `fragility.__module__` is `weir.fragility`. So neither the file hash (`research_py`) nor the source fingerprint moves. Static type checkers won't see `research.fragility`. The docs import it as `from weir.research import fragility`, which runs fine. When the shadow run is retired, the import can move into `research.py`.
- **`python/weir/orders.py`:** `Strategy` gains private stress options (`_delay`, `_worst_fill`), carried through `with_entries()`, and `_stressed(delay=0, costs_x=1, capacity=None, worst_fill=False)`. It returns `Strategy(self.fn, ...)` with the scaled `Costs` and options, as `with_entries` builds its probe. `_broker` sets the delay block (bit 6, `d`) and the worst-fill bit (5) when asked; the rule nodes are built exactly as for the baseline. `live()` and `save()` refuse a strategy with `_worst_fill`.
- **`python/weir/diagnostics.py`:** W0923 and W0924, with explanations for `weir explain`.
- **Not touched:** `research.py`; `sweep.py` (only its public API is used); `case-studies/bull-flag/`.

### 5.2 Costs, shifts, dropped trades (no engine change)

These are Python orchestration over existing programs and entry points. Each stressed program runs through `weir.sweep` on whichever engine `engine=` picks, so Rust == Python holds by the engines' existing guarantee and is tested directly (§6).

### 5.3 Delay and the worst fill (one engine change, D4, D6, D15)

- **Python (`engine_py.Broker`):**
  - worst fill: with bit 5, the raw price of each fill in §3.3's table comes from the bar's high or low by side, and the both-touched rule picks the stop. One branch where the raw price is chosen; nothing else moves;
  - delay: with bit 6, `__init__` allocates a `d × 7` buffer and a cursor; `step` writes this bar's order args and reads bar *t − d*'s (the defaults before bar `d`), then runs today's step on them.
- **Rust (`engine/src/broker.rs`, `ir.rs`):** the same two branches. The flag word is read as 0022 §5.1 specifies: bit 5 with no params, bit 6 with one param `d` (a whole number, 1 ≤ d ≤ 64, checked at load; a `Parse` error otherwise). The buffer is a fixed array of 64 × 7 `f64` in the broker's state, used up to `d` rows, so nothing allocates after construction. No panic: the cursor is taken modulo `d`, which the parser has checked is at least 1. The version check refuses either bit below its IR.
- **IR:** the next free IR version when it is built (19 or later; design 0024 also needs one, and whichever is built first takes the lower). Bits 5 and 6 are claimed in `main`'s `FLAG_BITS` (`engine/src/broker.rs`), with their first IR version not yet assigned.
- **Snapshots:** a delayed broker writes its buffer and cursor after today's state. Only programs with bit 6 have the longer layout, and their fingerprint differs, so the snapshot format stays at version 1 (0021 §5.2's argument). The worst fill adds no state, and is never snapshotted (`live()` refuses it).
- **C ABI:** nothing new.

### 5.4 The volume cap (after 0021)

No code of its own beyond `_stressed(capacity=...)`. The row turns on when 0021's phases 1 and 2 are built.

## 6. Testing

- **Each row is its program run alone** (0017 D13): every row's statistics equal `rep.program(row).backtest(data).stats()` bit for bit, on both engines. Rust's table equals Python's. The table is the same with 1 and 4 workers.
- **The stressed program is the user's rules plus broker options (D3):** for every stress, the program text equals the baseline's on every line except the broker's, and the broker line differs only in its cost params and flag-word blocks.
- **The broker delay equals the order args lagged in the compiler:** on every structure of `tests/sweep_factories.orders_factory` (both policies, limit entries, market-on-close, frozen, break-even, `from_entry`, ticks) and on panels with sleeves, a broker with bit 6 and `d` ∈ {1, 2, 5} equals the same broker without the bit fed with §3.2's lagged args, bit for bit, on all outputs, on both engines; and equals a factory variant with the lags written into its `Orders` by hand. **Batch == live** (`Stream`, `PanelStream`), and **snapshots** split at random bars, including inside the first `d` bars. Hand checks: a market-on-close is not delayed; a delisting close is not delayed; the first `d` bars place nothing; `d` = 0 and `d` = 65 are refused at load. The no-allocation, robustness and fuzz generators draw delayed brokers.
- **Costs:** ×1 equals the strategy bit for bit (the prototype checked this); ×*k* equals `Costs` scaled by hand; zero costs give `same_as` and W0923.
- **Dropped trades:**
  - the attribution identity: each trade's attributed increments sum to its P&L, and all attributions plus the flat bars sum to the final equity, within 1e−9 relative;
  - hand cases: a reversal bar, a 0016 two-exit bar, a trade open at the end (never dropped), ties, sleeves;
  - *k* = 0 is the baseline exactly;
  - ruin: a baseline ruined mid-sample (the rebuild stops there), and a rebuild that reaches zero on its own (fixed sizing), each against `stats()`'s handling;
  - on compounding sizing, the multiplicative rebuild against a hand computation; a fixed-sizing case where the additive rebuild is exact.
- **Shifts:**
  - offset 0 rebuilt from 1-minute data equals the backtest of 15-minute `data` that was built independently (by pandas, in the test), bit for bit;
  - W0924 when `base` covers a shorter window or uses another convention;
  - hand-made aggregation;
  - refusals: a session's daily bars; a `base` that doesn't divide the bar; an unaggregated input.
- **The control:**
  - the baseline row's percentile, median and run Sharpe ratios equal `random_entry_control(strategy, data, runs=R, seed=, start=)` exactly;
  - the random columns are the same object for every row, captured with `mock`;
  - the result doesn't depend on the number of workers;
  - W0908 fires for a strategy from a sweep.
- **Verdicts and warnings:** the hand cases of §3.5, including a baseline whose interval includes zero, a baseline ≤ 0, and shift rows judged against a `shift_0` that differs from `baseline`. W0923 lists each skipped stress once. With two ruined rows, exactly one W0910 is emitted, naming both.
- **`prepare`:** a hand case where a derived input (a previous-session close) differs between the shifted grid's first/last rule and `prepare`'s recomputation, and `prepare` is applied to `shift_0` as well.
- **The re-export:**
  - `weir.research.fragility is weir.fragility.fragility`, from a fresh interpreter, under three import forms;
  - `research.py`'s sha256 and the bull-flag shadow run's `research_sources()` are unchanged (the existing shadow tests);
  - `inspect.getmodule(weir.research.fragility)` is `weir.fragility`.
- **Known answers (synthetic, D17):** the prototype's two strategies as fixtures, with their expected verdicts:
  - robust holds under delay and both shifts;
  - fragile breaks under delay, costs ×2 and both shifts;
  - fragile holds under drop-best 1 and 3;
  - under delay, the fragile strategy's control percentile falls from ≥ 95% to the middle.
- **The worst fill (its phase):**
  - hand cases for every row of §3.3, on a tick grid and off it;
  - Rust == Python on the random corpus with the bit;
  - `live()` and `save()` refuse it;
  - with the bit, the 0021 intra-bar causality test fails (it is known to see the bound), and it runs without the bit;
  - old programs keep text, fingerprint and goldens;
  - one new golden at the new IR.
- **Planted bugs, each caught and then reverted:**

  | Planted bug | Caught by |
  |---|---|
  | The delay not carried through `with_entries()` | the control known answer: the percentile under delay stays high |
  | The delay buffer read at *t − d + 1* | the equality with the lagged args |
  | The delayed `open_volume` | the hand check with 0021's cap |
  | Drop-best rebuilt past the baseline's ruin | the ruin hand case |
  | Shift rows judged against `baseline` | the verdict hand case with a different `shift_0` |
  | Market-on-close delayed | the hand check |
  | `exit` filled with true before the first decision | the first-bar check |
  | Slippage not scaled | the hand-scaled `Costs` |
  | Subtracting the money under compounding | the multiplicative hand case; the robust fixture's drop row |
  | Dropping the worst trades | the hand case |
  | A reversal bar given wholly to one trade | the attribution identity |
  | A shift applied to the bar labels only | the offset-0 identity; the shifted aggregation hand case |
  | A new generator per row in the control | the captured-columns test |
  | Worst fill on a target | its hand case |
  | Both-touched still nearer-the-open | its hand case |

## 7. Validation

### 7.1 The prototype (throwaway, not committed)

**What it was:** a 250-line script in the session's scratch directory, run on the current `main` with the Rust engine. It is not committed.

- **Data:** synthetic 1-minute OHLCV for 365 days, cut into 15-minute bars with pandas (whole buckets only).
- **Stresses it implemented:** delay as a `Strategy` subclass whose `_broker` lags the `Orders` fields (the compiler form, D3a, which D4's broker delay must equal bit for bit); costs by rebuilding `Strategy(fn, costs=scaled)`; shifts by resampling the 1-minute bars with an offset; drop-best with §3.4's attribution, both multiplicative and additive.
- **The control:** under three rows, with one generator drawn once, using `research._entry_plan`, `_entry_column` and `_ranked`.
- **Not prototyped:** the worst fill (it needs the engine change) and the volume cap (0021 isn't built).

**The two strategies:**

- **Robust by construction:** an EMA(12)/EMA(48) crossover with reversals, on a random walk with drift regimes of 6,000 minutes.
- **Fragile by construction:** buy at the next open after a 15-minute bar that falls 0.3%, exit at the following open. In 5% of buckets a 0.4% drop in the last minute is followed by a 0.11% rebound in the next bucket's first minute, so the edge exists only at that boundary and at that open.
- Both use `percent_of_equity(100)`, 0.02% commission and 0.005 slippage. Sharpe is annualised from daily equity (365).

**Checks:**

- the delayed program equals the rules lagged by hand: equity bit for bit;
- the delayed and cost-scaled programs give Rust == Python on every output;
- costs ×1 equals the strategy;
- each trade's attributed increments sum to its P&L within 7.1e−15 (robust, with reversals) and 3.6e−15 (fragile);
- the re-export (D1), on a copy of the package with §5.1's three lines and a stub `fragility.py`: `from weir.research import fragility`, `import weir.research as r; r.fragility`, `weir.research.fragility` and `from weir.research import *` all reach it from a fresh interpreter, and `research.py` is byte for byte the original (`cmp`).

**Results** (verdicts by §3.5):

| Row | Robust: Sharpe (95% CI), trades | Verdict | Fragile: Sharpe (95% CI), trades | Verdict |
|---|---|---|---|---|
| baseline | +2.66 (+0.69 to +4.63), 814 | | +3.67 (+1.69 to +5.65), 1,807 | |
| delay 1 bar | +2.43 (+0.46 to +4.40), 814 | holds | −11.28 (−13.41 to −9.15), 1,807 | **breaks** |
| costs ×2 | +1.82 (−0.15 to +3.78), 814 | weakens | −8.42 (−10.47 to −6.36), 1,807 | **breaks** |
| costs ×3 | +1.01 (−0.95 to +2.98), 814 | weakens | −19.14 (−21.55 to −16.73), 1,807 | **breaks** |
| delay 1 + costs ×2 | +1.61 (−0.36 to +3.58), 814 | weakens | −20.95 (−23.43 to −18.46), 1,807 | **breaks** |
| shift ⅓ (5 min) | +2.26 (+0.29 to +4.23), 842 | holds | −10.97 (−13.09 to −8.85), 1,435 | **breaks** |
| shift ⅔ (10 min) | +2.46 (+0.48 to +4.43), 834 | holds | −11.40 (−13.53 to −9.27), 1,400 | **breaks** |
| drop best 1 | +2.36 (+0.39 to +4.33), 813 | holds | +3.59 (+1.61 to +5.57), 1,806 | holds |
| drop best 3 | +1.91 (−0.06 to +3.88), 811 | weakens | +3.48 (+1.50 to +5.46), 1,804 | holds |
| drop best 1% | +0.92 (−1.05 to +2.88), 805 | weakens | +2.65 (+0.68 to +4.62), 1,788 | holds |
| drop best 5% | −3.64 (−5.62 to −1.66), 773 | breaks | −0.75 (−2.71 to +1.21), 1,716 | breaks |
| best trade / best 3, share of net P&L; trade skew | 24% / 59%; +4.62 | | 2% / 6%; −0.54 | |

**The control** (100 runs, the same draws for every row):

| Row | Robust | Fragile |
|---|---|---|
| baseline | beats 100% (random median −0.47) | beats 100% (median −11.52) |
| delay 1 bar | beats 100% (median −0.47) | **beats 59%** (median −11.55) |
| costs ×2 | beats 100% (median −0.88) | **beats 100%** (median −21.03) |

**What the prototype settled:**

- **Delay is the most telling stress.** Its lagged form is exact and runs on both engines, so it is the oracle for D4's broker delay. It separates the two strategies sharply. The robust one loses 0.23 of Sharpe, and the fragile one goes from +3.67 to −11.28.
- **Shifting the bars finds a boundary edge** that no other stress isolates. The robust strategy barely moves (+2.26, +2.46). The fragile one breaks at both offsets.
- **Dropping trades must be multiplicative under compounding.** The additive version is wrong at 100% of equity. On the robust strategy's 5% row it ended at −608% of capital (ruined, W0910), and a first run with stronger synthetic edges ruined both strategies' additive rows.
- **A share-based default for dropped trades is wrong** (D8). The 5% row breaks both strategies, because it punishes positive skew: the trend follower's best 3 trades are 59% of its P&L, which is what trend following looks like. With k = 1 and 3, the fragile strategy holds (its edge is spread over 1,800 small trades, and dropping trades is not its weakness), and the trend follower holds, then weakens. That is the honest reading.
- **The control tells the two failures apart** (D13). At costs ×2 the fragile strategy's Sharpe is −8.42 but still beats every random run: its timing is real and costs eat it. Under one bar of delay it beats only 59%: the edge itself is gone.
- **Cost:** 2.5 s per strategy for all rows, plus 300 control backtests, on 35,040 bars.

### 7.2 Real data: what it can and can't show (phase 3)

A new folder, `case-studies/fragility/`, with `study.py`, `results.txt` and a README. It imports the TradingView and bull-flag studies' functions and data loaders **read-only**. None of their files changes, so the bull-flag shadow run's fingerprint and `research.py`'s hash stay as they are. This is the same arrangement as 0021's `case-studies/capacity/`.

**The limits, said first.** No case-study strategy has a Sharpe interval above zero. So on real data `weakens` can't occur (§3.5), `holds` only means the point estimate stays positive, and the report's header says so. The robust case with a known answer is the synthetic one (§7.1, D17). The real data shows what the report says about strategies people run.

- **Expected fragile: the bull flag on 5-minute bars, at its 1c/share cost row.** Sharpe +2.36 (−2.07 to +6.78), P&L $20,834, 45 trades. Its zero-cost row (+2.57) is not used: its cost rows would show no effect (D5).
  - **Drop best 1 and 3:** the study's own figure without its best trade (SXTC on 7 October) is +$877 at this cost row, so drop best 1 may stay barely positive and drop best 3 is the likelier break.
  - **Shifts:** 5-minute bars rebuilt from the study's 1-minute bars, shifted by ⅓ and ⅔ of a bar rounded down to whole minutes (1 and 3 minutes), over the 19 days the 1-minute data covers; SXTC is outside them. `prev_close` and `base_vol` are recomputed by `prepare=`, from the study's own functions. W0924 states the shorter window, and `shift_0` is their baseline.
  - **Volume cap:** once 0021 is built, at the study's real size.
  - **Cross-check:** the study's "without the best trade" figure is additive. The script prints it next to `drop_best_1`, which is multiplicative within each stock-day's sleeve. The two must agree on direction, and the README explains the gap.
- **A demonstration: Momentum Sequence on NQ futures, 1-hour bars, 2.4 years, at the script's own costs** ($2.50 a contract plus a tick). Sharpe +0.88 (−0.37 to +2.13), 85 trades. Its own study calls it mostly market exposure (long-only Nasdaq futures in a rising market). It is not offered as a robust case. It shows the report on a strategy whose interval includes zero, and whether its point estimate survives.
  - **Shifts:** Yahoo has 5-minute NQ bars for only 60 days, so `shift_0` and the shifts (20 and 40 minutes) are 1-hour bars rebuilt from them over those 60 days. That window is too short for a precise Sharpe, and the README says so.
- **Both,** with `control=300`, seed 0, and the studies' own `start`.
- **Reported:** the full table for each, the header verdicts, and the control column.
- **What the run must not do is guess.** The README reports whatever the rows say. If the owner wants a real robust case, one needs a strategy whose interval is above zero first; none of the case studies has one.
- **Data:** Yahoo's and Binance's data were fetched in a cloud session for 0017 phase 4. If a host is blocked, the run moves to the owner's machine.

## 8. Phases

Each phase is a PR that leaves `main` green.

1. **The report, with no engine change:**
   - stresses: costs, shifts (with `prepare`), drop-best; the delay, worst-fill, cap and combined rows show "not run" (W0923) until their phases;
   - the report itself: verdicts, the control under stress, W0923 and W0924;
   - code: `fragility.py`, `Strategy._stressed`, and the re-export in `__init__.py`;
   - tests: everything in §6 except the delay, worst-fill and cap items; the synthetic known answers for the rows that run;
   - runs on both engines.
2. **Delay and the worst fill,** the one engine change (D4, D6, D15):
   - Python, then Rust, in the same phase;
   - bits 5 and 6 and the next free IR version when it is built (19 or later; design 0024 also needs one, and whichever is built first takes the lower);
   - the delay's equality with the lagged args, batch == live, snapshots, goldens, hand cases, planted bugs;
   - the combined row turns on (without the cap), and the synthetic known answers for delay.
3. **Validation on real data:** `case-studies/fragility/` (§7.2). The cap row shows "not run" until phase 4.
4. **The volume cap,** once 0021's phases 1 and 2 are on `main`: `_stressed(capacity=...)`, its tests, and the case study rerun.
5. **Later, if wanted:** `@portfolio` (D16), and the control on shift rows.

## 9. Where this meets other designs

- **0014 (fill rules):** `worst_fill` is a pessimistic variant of §4's TradingView model. It is backtest-only, and the `"tradingview"` model stays the only tradable one.
- **0017 (sweeps):** the stresses are a sweep of one strategy's options (D11). `weir.sweep` is used as it is. §17's shift control is for best-vs-best over a sweep, and this report uses the single-strategy control on purpose (D13). A setting taken from a sweep carries `_selected_among`, and its fragility report says so in the header (and warns W0908 with `control=`). Running the report on a sweep's top settings (`sw.fragility(i)`) is left for later.
- **0021 (capacity, approved):** the volume cap is 0021's broker with its defaults (D9). This report asks one question at one size. 0021's `weir.capacity` asks how results scale with capital.
- **0022 (margin):** costs ×*k* don't scale financing. A stressed run that hits a margin call is liquidated by 0022's rules like any run. Bits 5 (worst fill) and 6 (delay) of 0022's flag word are requested.
- **Warning codes:** W0923 and W0924 are this design's.
- **IR:** only delay and the worst fill need a version, one between them: the next free IR version when it is built (19 or later; design 0024 also needs one, and whichever is built first takes the lower). The cap uses 0021's version.

## 10. Out of scope

- **Parameter perturbation** (does a neighbouring setting work?). That is a sweep around the setting (0017), and its statistics already answer it.
- **Noise added to prices**, bootstrapped trade orders, and Monte Carlo resampling of the equity curve. These test the sample, not the execution assumptions.
- **A paired test of each stress's Sharpe difference** (D12a).
- **Portfolios and signals** (D16). Capital levels are `weir.capacity` (0021).
- **Limits and targets that must trade through their level** (D6b), queue position, and intrabar paths.
- **Fragility of a sweep's top settings in one call,** and the control on shift rows.
- **Live:** nothing new. The delayed, cost-scaled and capped programs are ordinary programs and run live; the worst fill is refused live.

## 11. Owner's decisions, 11 Dec 2026

The owner accepted every recommended answer, Q1 to Q7. Every other decision in §2 follows from these or is detail.

1. **Q1 (D3, D4): where does the delay live?** **Accepted as recommended: a broker-side delay block** (bit 6, param `d`), so a stressed program is the user's rules node for node plus broker options, as the brief asks. It costs an engine change, shared with the worst fill (one phase, one IR version). The alternative, lagging the decided `Orders` fields in the compiler, is not taken; it stays the test oracle (D3a).
2. **Q2 (D1): is the re-export acceptable?** **Accepted as recommended:** `weir/__init__.py` sets `research.fragility` from `weir/fragility.py`, keeping `research.py` byte for byte the same for the shadow run. Static type checkers won't see the name until the shadow run is retired and the import can move into `research.py`.
3. **Q3 (D2, D8): the defaults.** **Accepted as recommended:** one bar of delay; costs ×2 and ×3; the worst fill; shifts of ⅓ and ⅔ of a bar; the best 1 and 3 trades dropped (counts, not shares: a share punishes positive skew, §7.1); a 10% volume cap; and one combined row (delay + costs ×2 + cap).
4. **Q4 (D6, D15): the worst fill as an engine change.** **Accepted as recommended:** yes, as bit 5, backtest-only (refused by `live()` and `save()`), since nothing short of the engine can price buys at the high and sells at the low. 
5. **Q5 (D13): the control under stress.** **Accepted as recommended:** opt-in (`control=runs`), under every stress that changes the program, with the same random draws for every row, and the baseline row equal to today's `random_entry_control`. It is what tells "frictions eat a real edge" from "the stress removed the edge".
6. **Q6 (D16): scope.** **Accepted as recommended:** `@strategy` only, single instrument and sleeves; `@portfolio` and signals refused in v1, portfolios a later phase if wanted.
7. **Q7 (D17): validation.** **Accepted as recommended:** the robust case is the synthetic planted-edge strategy; the real data is the bull flag at 1c/share (expected fragile) and Momentum Sequence as a demonstration, not a robust case, since no case-study strategy has an interval above zero. A real robust case would need a strategy whose interval first clears zero.

## 12. Owner's decisions for phase 1, 18 Dec 2026

Before phase 1 was built, the questions it left open were put to the owner (LUC-148). The owner accepted every recommended answer:

1. **Futures strategies are refused** in phase 1, with a plain error: every row runs through `weir.sweep`, which doesn't take futures programs yet (W0501). Once it does, the report follows these rules: costs ×*k* also scale `roll_costs` (design 0038, D5: an execution cost); drop-best treats a trade that spans rolls as one trade, as the trade table does (0038 §4.2); and the shift rows are "not run" for a chain (W0923), since rebuilding a chain's bars changes when the roll is decided.
2. **Programs with event inputs (design 0023) are refused** the same way, for the same reason.
3. **The costs the broker actually charges are scaled:** the decorator's `costs=`, or the rules' own `Orders(costs=)` (design 0039). Constants are rebuilt from `Costs._values()`, series and timetables are scaled through the series block's `scale`. Either way the rule nodes are the baseline's.
4. **The volume-cap row stays "not run" until phase 4**, although design 0021 is now on `main`.
5. **`periods=252` and `freq="B"`** are the defaults, as for `stats()`, `random_entry_control` and `weir.sweep`.
6. **`shift_0` has no verdict:** it is the shift rows' reference, and W0924 says how far it is from `baseline`.
7. **Daily or longer bars are shifted only when `base=` has no missing steps** (a 24/7 market); otherwise the shift rows are "not run" (W0923).
8. **W0923 and W0924** are the codes, as §2 names them.

## 13. Phase 1 as built (LUC-148)

- **Code.** `python/weir/fragility.py` (new): `fragility`, `FragilityReport`, the drop-best attribution and rebuild (`attribute`, `best`, `rebuild`, `without_best`), the bar rebuild (`rebuild_bars`), the verdicts (`verdict`) and the text report. `weir/__init__.py` sets `research.fragility` (§5.1, three lines); `research.py` is unchanged. `orders.py`: `Costs._scaled(k)`, `Strategy._stressed(costs_x=)`, a private `_costs_x` that scales the rules' own `Orders(costs=)` constants where `_run_fn` reads them, and `with_entries()` now carries the cost scale (`_cost_scale`, `_costs_x`), which it dropped before, so a stressed probe keeps its stress. `diagnostics.py`: W0923 and W0924 with their explanations. `sweep.py` isn't touched; only `weir.sweep`, `SweepResult.table` and `SweepResult.result` are used.
- **The rows.** In order: `baseline`, `delay_1`, `costs_x2`, `costs_x3`, `worst_fill`, `volume_cap_10pct`, `combined`, `shift_0`, `shift_1/3`, `shift_2/3`, `drop_best_1`, `drop_best_3`. `delay_1`, `worst_fill` and `combined` are "not run: needs the delay (or worst-fill) engine phase (design 0026, phase 2)", and `volume_cap_10pct` "needs the volume-cap phase (design 0026, phase 4)" (§12, 4). Every argument of §4 is accepted, so turning a row off works now and later.
- **The table** is indexed by the stress's name. Its columns: `status` (`ran`, `no effect` or `not run`), `note` (the reason a row wasn't run or had no effect, which §4's `status` string would have carried), then §4's columns. `verdict`, `note` and `ruined` are object columns (pandas would make a missing ruin NaT or NaN). `verdict` is None for `baseline`, `shift_0`, a row that wasn't run and a row with no effect (it tested nothing). A ruined row's verdict is `breaks` even when its Sharpe is NaN (ruined on its first periods); a NaN Sharpe without a ruin is `n/a`.
- **The report object** also has `weakens`, `not_run` (row → reason), `control` (row → its random runs' Sharpe ratios), `header()` and `curve(name)` (a drop row's rebuilt equity; for a run, its result's equity). `result(name)` refuses a drop row, which isn't a run. `program(name)` gives the stressed `Strategy` itself, not `SweepResult.program`, so it carries no `_selected_among`.
- **Costs.** `Costs._scaled(k)` multiplies, exactly in decimal and then rounded once to a float (`decimal_fraction(v) × decimal_fraction(k)`, so `0.07 × 3` is `0.21`, on a 0.01 grid, not `0.21000000000000002`), `commission_pct`, `commission_per_unit`, `commission_per_order`, and `slippage`, `half_spread`, `slippage_pct`, `half_spread_pct` when they are constants; `slippage_ticks` and `half_spread_ticks` stay integers and a multiplier that would make them fractional raises; a constant percent reaching 100 raises; `max_age` is kept. The stressed `Strategy` gets the scaled `Costs`, `_cost_scale × k` (the series block's `scale`, design 0039 §14) and `_costs_x × k`. A `_stressed` that raises (a fractional tick count, a percent at 100, a compile error) makes its row "not run" with the error as its note. A strategy with no costs compiles to the baseline's program, the sweep marks the row `same_as` the baseline, and the row is `no effect`, "the strategy has no costs". Design 0039's stop-slippage fields (its phase 3) aren't on `main`, so there is nothing more to scale.
- **Shifts.** The bar length is the most common gap between `data`'s timestamps, the base step the most common gap in `base=`. A `base` whose step isn't finer than the bar, or doesn't divide it, raises (§4). The grid's origin is `data`'s first timestamp, so offset 0 is `data`'s own grid; offsets are rounded down to whole base steps, and a fraction that rounds to 0 is "not run". Buckets are cut by `floor((t − origin − offset) / bar)` and kept only when every base step is present; OHLCV is aggregated by position (first, max, min, last, sum: NumPy's `reduceat`, so a NaN in a bucket gives NaN). Inputs are the strategy's data inputs (not hidden ones, not times read from the index); OHLCV takes the default rules, any other input needs `aggregate=` (a column of `base`) or `prepare=`, which gets each rebuilt frame and returns a dict or a frame on its index, and is called for `shift_0` too. `**cols` aren't carried onto the rebuilt bars. Each shift row is a one-setting sweep on its rebuilt data. A long panel's `base=` is rebuilt per instrument and joined again; **wide panels are not supported** (the shift rows are "not run" with that reason), since a wide panel's inputs come as separate frames. W0924 compares `shift_0`'s statistics with `baseline`'s value by value.
- **Dropped trades.** §3.4 as written: the attribution walks the closed trades by entry bar; each bar between a trade's entry and exit is its own; its exit bar gets its P&L less what it has earned; the bar it opens on gets that bar's change less what the trades closing there take (so a reversal bar is split, and a trade that opens and closes on one bar gets its P&L). The best *k* are taken by P&L, ties to the earlier trade in the trade table. The rebuild is `cumprod` (compounding, `percent_of_equity`) or `cumsum` (every other size) from capital, which equal the sequential loops bit for bit, frozen after the first bar at or below zero of either curve. With sleeves, the best *k* are taken over every instrument's trades, each touched lane is rebuilt with its sleeve as capital, and the account is the baseline account less each touched lane's change, both forward-filled onto the account's timestamps (a lane before its first row counts as its sleeve).
- **Worker processes.** The sweeps' `make` (`_Programs`) holds the stressed programs, which forked and threaded workers use. A `Strategy` can't be pickled (its decorated function is replaced by the strategy at its module's top level), so under `start_method="spawn"`, the default on Windows and macOS, `_Programs` pickles a recipe instead: the strategy's module and name, its program text and input names, and each row's multiplier and whether it is the control's probe. Each spawned worker imports the strategy, checks that it compiles to the same text and reads the same input names (two programs can have the same text and read columns of other names), and rebuilds the programs with `_stressed(costs_x=k)` and `with_entries()`. A strategy that isn't at a module's top level (built inside a function, or taken from a sweep), one in a `__main__` without a file (a notebook, `python -c`), or one whose name now refers to another object is refused under spawn with a `TypeError` that says to define it at the top level or to run `workers=1` or `workers="threads:n"`. `fragility()` takes `start_method=` and passes it to `weir.sweep`.
- **The control.** The entry columns are drawn once, in `random_entry_control`'s order, from one `default_rng(seed)`. The baseline's random runs are `random_entry_control`'s own loop, in this process, so the baseline row equals it exactly; the drop rows reuse those runs, each dropping its own best *k*. The costs rows' probes (`_stressed(...).with_entries()`) run as one sweep, a setting per (row, run), with the run's column as the setting's `_entry` column, so `workers=` applies. A row with no effect shares the baseline's runs. Shift rows have no control (§3.6).
- **Warnings.** Every warning the rows give is recorded and re-emitted once per distinct (category, message), however many rows and control runs gave it, except W0910; then W0923 once (every row not run or with no effect, with its reason), W0924, and one W0910 naming every ruined row.
- **Tests** (`tests/test_fragility.py`, 49 tests, Rust and Python where it applies): the re-export under three import forms and `import *` from a fresh interpreter, and `research.py` not naming `fragility`; the stressed program's text differing from the baseline's on the broker line alone; ×1 equal to the strategy; ×3 equal to costs scaled by hand (dyadic values, so the products are exact); non-dyadic amounts on a 0.01 grid at ×2 and ×3 (the decorator's and the rules' own costs); whole ticks; the rules' own constants and a cost series against the rules written at twice the cost; the scale through `with_entries()`; the hand reversal with a gapped open (each part by value, the rebuilt curve, dropping both trades); ties; a trade open at the end; the attribution identity on random entries, reversals and exits at two sizes; k = 0; the multiplicative and additive rebuilds by hand and against a loop on a real run; ruin (the baseline's, the rebuilt curve's, and a baseline ruin the rebuilt curve doesn't share); a panel with sleeves against a hand composition; the best share; the hand aggregation; offset 0 equal to bars resampled by pandas and offset ⅓ equal to pandas' bars at a 5-minute offset, on both engines; W0924 with a shorter `base` and the shift rows judged against `shift_0`; no `base`, a `base` that doesn't divide, daily bars on a 24/7 market and with sessions; `aggregate=` and `prepare=` (a previous close that `"last"` doesn't reproduce); a long panel; the verdict hand cases; the row order, W0923 once, `d_sharpe` and `kept`; no costs (no effect); a percent pushed to 100; one W0910 naming the ruined rows; `ruined` None on every row but the ruined one, and only its line printed as ruined; a warning every backtest gives emitted once per distinct message; the refusals (portfolio, signal, futures, events, a probe); each row equal to its program run alone on both engines; the table equal with 1 and 2 workers and on both engines, and with 2 spawned workers (forced on Linux) and the recipe's pickle round trip, a strategy built inside a function refused under spawn; the baseline control equal to `random_entry_control`; one generator for every row, the costs row's runs equal to its probes run by hand, and the drop row's equal to the random runs with their best trade dropped; W0908 for a setting from a sweep; the known answers (D17): the planted-edge EMA crossover holds or weakens under costs ×2, both shifts and drop-best 1, and the boundary bounce breaks under costs ×2 and ×3 and both shifts, holds under drop-best 1 and 3, and beats at least 95% of the random runs under costs ×2 (the costs eat a real edge). Inputs are drawn with `Generator.random` and built with +, − and × only.
- **Planted bugs**, each caught by the test named, then reverted: slippage not scaled (the hand-scaled costs); the rules' constants not scaled (the rules' own costs); the cost scale not carried through `with_entries()` (that test); drop-best rebuilt past the baseline's ruin (the ruin case); shift rows judged against `baseline` (the `shift_0` case); the money subtracted under compounding (the compounding cases); the worst trades dropped (ties, the hand reversal); a reversal bar given wholly to the opening trade (the hand reversal, the identity); a shift applied to the labels only (the hand aggregation, the pandas offsets); a new generator for the costs rows' control (the one-draw test). After review: costs scaled by a float product (the tick-grid case), `ruined` left to pandas' dtype (the ruined-row cases), warnings not de-duplicated (the warnings-once case); the programs pickled themselves instead of a recipe (the spawned-workers case, which failed on Windows CI); the worker's check on the text alone (a module edited mid-run to swap two inputs' names); `__main__` without a file let through (the `python -c` case). §6's planted bugs for the delay, the worst fill and the cap belong to their phases.
- **After merging design 0038's phase 2** (futures rolls in the broker): `_stressed` carries `roll_costs` and `roll_fill`, and scales `roll_costs` with the other costs (§12, 1), so the stressed copy is ready for futures; `fragility()` still refuses futures strategies until `weir.sweep` takes them. The diagnostics reference has an example for each code, `docs/reference/diagnostics/W0923.py` and `W0924.py`; the README's example is in `tests/test_docs.py`'s skip list, since it reads the reader's strategy and data.
- **Not built in phase 1** (§8): the delay and worst-fill engine change (phase 2), the case study (phase 3), the volume cap (phase 4), and the control on shift rows.

## 14. Phase 2 as built: the delay and the worst fill

- **IR 33, flag bits 5 and 6.** Both bits were still free. IR 28 is held for another design, so the engine refuses it (`ir::RESERVED_VERSIONS`), and `v28_future.weir-ir` stays a refused file beside the new `v34_future`. A stressed program is IR 33 by `save()` and `to_text()` alike, whatever else it has. Every other program keeps its text, version, fingerprint and goldens.
- **The delay's args.** §5.3 counts 7 order args. The broker has 6 without optional blocks (entry, exit, stop, target, limit, break-even), and since then design 0036 added four: the entry's stop level and `cancel` (bit 7), and a trail's activation level and a breakeven's offset (bit 9). All are decided by the rules at a close, so all are delayed, as 0036 §6 says ("its width is the broker's placement-arg count, not 7"). Not delayed: the market-on-close, a delisting, `open_volume`, cost series (0039 §3.3), margin, borrow and funding series, the clock and the split. The line is a boxed array of `d` rows, allocated when the program is built.
- **Bars with prices count.** *(Changed on 31 December 2026 after the review; approved by the owner, 31 December 2026.)* The line moves only on a row with all four prices. As first built it moved on every row, so an order whose turn came on a row without prices was lost: not "one bar late". Now an order waits for `d` bars with prices, as an entry's `expire` counts them (0036 §3.3). An order the rules give on a row without prices is never placed, with a delay or without one. So no two rows fall due together, and nothing has to be merged: a delayed strategy on data with such rows is itself on the data without them, as far as a broker without a delay is: account rules still read the time of such a row, and its funding is carried to the next bar with prices. §3.2's oracle lags over the bars with prices.
- **Splits (design 0020).** The lagged rules can't say what happens to a level that waits across a split, since they lag a number in the old shares. The broker divides the waiting prices by the split, and rounds them back on a tick grid by direction, exactly as it does the pending order's (0020 §6.3). The direction needs a side: a waiting row's is its own entry's, unless the policy will ignore that entry, else that of the trade its levels will act on, worked out from the orders ahead of it in turn (the position; a pending or waiting market entry, unless the policy ignores it; an exit, which leaves the account flat; a resting entry, once flat). Without splits the broker is the lagged rules bit for bit.
- **The snapshot** adds the place of the line's next row, then its rows with the args the broker has, after every other block's state.
- **The worst fill** changes the price in the six places §3.3 lists and nothing else. Where a bar's path reaches an order, which order fills and which volume it reads are today's. Four readings where the table is silent:
  - a stop entry (0036) is a stop: a buy fills at the high. A stop-limit filled as a stop fills at the high or at its limit, whichever is lower, since "a limit never fills worse than its price" (D6). Once its gap has triggered it, it is a limit;
  - a target the open has already passed fills at the open, as today: the stop can't have come before it. Otherwise a bar whose path reaches both fills the stop;
  - a liquidation keeps 0022's price (§9), and is first when the bar also reaches the target;
  - under account rules (0037 §9), a flatten due at the open is a market order and fills at the worst price, an exit at the account's level keeps that level, and the checks follow the fills.
- **Futures.** Bits 5 and 6 with a futures roll block (0038, bit 12) are refused by both engines: §3 doesn't say what a roll's legs or a waiting level do, and `fragility()` refuses futures strategies anyway (§12, 1).
- **What reads a result's bars.** `res.costs()` prices a worst fill from the high and low it keeps. `res.excursions()` of a delayed strategy reads the args the broker read (the same delay line, from the live state for a warmup that continues another). `res.excursions()` of a worst-fill run raises: its prices are a bound, not points of the bar's path.
- **The report.** `combined` is one bar of delay and costs ×2 whatever `delay=` and `costs=` are (§3.1), without the cap until phase 4 (§15). A row whose program is another stress's, such as `combined` on a strategy without costs, is `ran`, with a note; only the baseline's program is `no effect`. The spawned workers' recipe is `_stressed`'s arguments.
- **Not built:** 0037 §9 also says that the report of an account strategy "gains the verdict and the day per row". No phase of this design has it.
- **Tests** (`tests/test_stressed_broker.py`, and the Rust unit tests in `broker.rs`): the broker's delay against the same rules lagged in the compiler, on 54 single strategies (0014's structures, two-exit brokers, capacity, margin, percent costs, entry orders, trade management), 14 panels and 24 account strategies, `d` of 1, 2 and 5, both engines, bit for bit; by hand, the first bars, the market-on-close, the delisting, the volume reference; a delay of 0 and 65 refused at load; levels across splits, equal to the unsplit run on seven kinds of order; §3.3's table by hand on and off a tick grid, and a reference written apart from the broker on the random strategies; a carried rest; a liquidation; account rules; Rust == Python on every corpus with each stress and both together; batch == live, panels, `backtest(live.log)`, causality, snapshots inside the first `d` bars and after, across engines; 0021's intra-bar causality holds with the delay and fails with the worst fill; `live()` and `save()` refuse it; the generators of the no-allocation, robustness, snapshot and fuzz tests draw stressed brokers. Three goldens: `v33_delay`, `v33_delay_panel`, `v33_worst_fill`.
- **Known answers (D17).** The robust strategy holds or weakens under the delay; the fragile one breaks under the delay, the worst fill and `combined`. The control's percentile under the delay is tested on the prototype's own fragile strategy (out at the open after the entry's), over five samples: 100% at the baseline and at costs ×2 in each, and a mean of 60% under one bar of delay. A single 40-day sample ranges from 12% to 97%.
- **Planted bugs**, each caught, then reverted: the line read at *t − d + 1*; the market-on-close delayed; `exit` true before the first decision (no output can show it, since the account is flat then, so the args themselves are checked); the waiting prices left in the old shares; the line not saved; the delay lost by `with_entries()`; the worst fill on a target; the bracket nearer the open filled first.

## 15. Phase 4 as built: the volume cap

- **No engine change** (D9, D15): `_stressed(capacity=)` puts a `Capacity` in place of the strategy's own, and the row is design 0021's broker at its own IR version (IR 33 in `combined`, for the delay).
- **The cap.** A strategy without `capacity=` gets `Capacity(max_participation, impact)`, 10% and 0 by default. One with its own gets half its `max_participation`, and keeps its impact and `open_from`. One with impact and no cap (`max_participation=None`) has nothing to halve, so it gets the row's `max_participation` and keeps its own impact. The row keeps the name §3.1 gives it, and its `note` says which cap ran.
- **D3 with a new cap.** A strategy that has a cap already differs from the baseline on the broker line alone. One that hadn't keeps every rule node, in order, and gains what 0021's broker reads (the open reference latched at the decision close) and the volume among its outputs.
- **Not run** (W0923): without a `volume` input, with 0021's hint; and where the broker refuses a cap (account rules, 0037; fill-bar brackets with "reverse", 0036 D6), with the compile error in one line. `combined` then runs without the cap, and its `note` says why.
- **Tests** (`tests/test_fragility.py`): the row equal to the strategy written with `Capacity(0.10, impact=0.0)`, on both engines, with entries the cap cuts; `combined` with the delay, the costs and the cap; `max_participation=` and `impact=` and their ranges; the halved cap and the impact without a cap; the rule nodes under a new cap; no `volume` input; account rules; the control's runs under the cap; the recipe.
- **Not built:** the case study's rerun (§8, phase 4), since phase 3 isn't built. The bull-flag study's bars are not in the repository, and Yahoo no longer serves its 1-minute window.

## 16. Brought up to 0.9.0

`main`'s fixes before 0.9.0 were merged in on 30 December 2026. Where they met this design:

- **What the volume cap leaves of a stop is liquidated on the same bar** (0022 §13). Under the worst fill the stop fills at the bar's worst price, and the check of what is left starts where the bar's path reached the stop, at 0022's own level and price.
- **A stop-limit's limit takes its stop's rounding across a split** (0020). An order waiting in the delay does the same, so the rounding can't get it refused (W0955).
- **An account rule's flatten on the next day's first row** (0037) is due at the open, so it fills at the worst price.
- **The volume-cap row's name** is worked out exactly: 7% is `volume_cap_7pct`.

New tests: the delay against the lagged rules, and Rust == Python under each stress, on 0022's random strategies, with a volume cap among them; a matcher that knows only a live step's intents and the next bar makes the delayed strategy's fills; a stop-limit waiting across a split, in each form its two levels can have.

## 17. After the independent review

- **Rows without prices** don't count towards the delay (§14, "Bars with prices count"). `v33_delay`'s recorded outputs were written again, since its data has such a row; no released golden changed.
- **The side of a waiting level across a split** (§14, "Splits"). Only the row's own entry and the position were read before, so a short's stop of 110.00 whose entry was still waiting or pending went to 36.66 after a 3:1 split, not 36.67. A pending reversal had the same fault. So had a row whose own entry the policy will ignore ("ignore", a position held): its levels are the held position's. Frozen levels are read with an entry only, so they keep that entry's side, for a position that closes before the row's turn.
- **A delay over 64 bars** is listed as not run, as `fragility(delay=)` took any whole number in 0.8.0; the docstring says so.

New tests: §3.2's oracle on every corpus with gaps in the data; random orders on rows with and without prices against the same data without those rows; both findings by hand; every stop of random reversing rules across random splits, against exact fractions.
