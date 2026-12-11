# Design: account rules for prop-firm evaluations (daily loss, trailing drawdown, limits, pass/fail)

Status: **Proposed** in LUC-114 (11 December 2026). Docs only: nothing is built until the owner approves or changes D1–D14. It adds an optional block to the strategy broker of [0014](0014-order-layer.md), next to margin and liquidation ([0022](0022-margin.md)). It uses the calendars of [0018](0018-timeframes.md) for "a day" and the flag word of 0022 §5.1. §9 says where it meets [0021](0021-capacity.md) (capacity), 0022 (margin), 0026 (fragility, on its PR branch), 0036 (order layer v2, PR #144) and 0038 (futures rolls, PR #145), checked against both. Numbers that depend on build order are written as **next free at build**: the IR version (**IR 19+**) and the broker flag bit (**bit 7+**; bits 5 and 6 are 0026's). The exit-reason codes are allocated: **8 = `account`**, **9 = `flat_time`** (0038's `roll` takes 10; 0036 adds none). The warning codes are this design's own: **W0236–W0239** (compile time) and **W0958–W0963** (runtime).

## Plain-language summary

**Why this exists.** A prop-firm evaluation (Topstep and similar) is a test with rules: lose too much in one day and you're stopped for the day; let your account fall too far below its best level and you fail. Most traders fail on those rules, not because the strategy loses money on average. Today a Weir backtest ignores the rules, so it can show a profitable strategy that would have failed the evaluation in its second week. This design makes Weir play by the firm's rules. It applies them the same way in a backtest and in live trading, and says on which day you would have passed or failed, and why.

The decisions, each with what we recommend:

1. **What counts as "a day".** A day is the market's trading session, not the date on the calendar. For CME futures like NQ and MNQ, the day runs from 5 pm Chicago time to 4 pm the next afternoon, so Sunday evening already counts as Monday. That is how the exchange and the firms reset their daily numbers. Weir already knows these sessions, holidays and half days.
2. **When a broken rule takes effect.** As soon as the price reaches the losing level, not at the end of the bar or the next morning. Weir works out in advance the exact price at which your account would hit the limit, and closes the trade there, as a firm's risk system would. If the market jumps past that price between bars, the trade closes at the first price after the jump, and the report shows that you lost more than the limit.
3. **Which money counts.** Open trades count. The daily loss limit and the drawdown are measured on your account value including trades still open, as the firms measure them. The profit target counts only closed trades, with no position open at the end of the day. Options cover firms that count closed trades only.
4. **The two kinds of trailing drawdown.** "End of day": the limit moves up only with your balance at each day's close. "Intraday": the limit also moves up while an open trade is in profit, so a trade that gains $2,000 and gives it back can fail you even though it closed at break-even. Both are offered, and both stop moving once the limit reaches your starting balance, if the firm's rule says so.
5. **The other limits.** A maximum number of trades per day (extra entries are skipped). A maximum number of contracts (bigger orders are cut down to the maximum). A time to be flat by: Weir closes your position on the last bar that ends before that time, and takes no new trades until the next session.
6. **Margin calls and firm rules together.** When the account has margin as well, both checks run on every bar. Whichever level the price reaches first closes the trade. A firm-rule failure is reported even if a stop order or a margin call did the closing.
7. **Several instruments.** For now, rules apply to one strategy trading one instrument, which is how the owner trades NQ or MNQ. Several instruments under one evaluation account is left for later, because it needs the instruments to share one account.
8. **The report.** A one-line verdict, such as "failed on day 12 (14 March 2025): trailing drawdown", or "passed on day 31: profit target". Then a table with one row per day: the balance, the day's result, the lowest point, and where each limit stood. There is also a chart of the account against each limit.
9. **One evaluation, or many.** One backtest is one evaluation that started on one particular day. Luck about the starting day matters a lot. So Weir can also start the evaluation on every day in the data and report how often it passes, how long passing takes, and which rule fails it most.
10. **Firm presets.** We don't ship ready-made "Topstep $50K" settings. Firms change their rules, and Topstep's own help pages currently disagree on whether its drawdown trails at the end of the day or in real time. Instead, you fill in the numbers from your firm's current rulebook. A named preset can be added later, but only with the source page and the date it was checked.

## 1. Problem

Prop-firm evaluations are pass/fail tests on an account, with rules that act on the path of the equity, not on its average. A strategy with a positive expectancy fails the test if one bad day breaks the daily loss limit, or if the equity ever falls a fixed amount below its high-water mark. The owner failed NQ/MNQ evaluations this way. Weir's broker today has no such rules. The case study's NQ strategy (Momentum Sequence, one NQ contract on $50,000) shows a +122% return and a −52% drawdown. That headline says nothing about whether it would have survived its first two weeks under a $2,000 trailing drawdown.

Rules can't read their own position (0014 D1), so a strategy can't implement these limits itself: "stop after losing $1,000 today" needs the account's P&L, which only the broker has. The rules belong in the broker, like margin (0022).

**Goal:** a broker block, opt-in and exact, that enforces:

- a **daily loss limit**: stop trading for the rest of the day once the day's loss reaches $X;
- a **maximum drawdown**: static, **trailing at end of day**, or **trailing intraday on open profit**, optionally locked once its level reaches the starting balance; reaching it fails the evaluation;
- a **maximum number of trades per day**, a **contract limit**, and a **time to be flat by**;
- a **profit target** and the usual pass conditions (minimum trading days, an optional consistency rule);
- a **pass/fail report**: "failed on day 12 (trailing drawdown)", "passed on day 31 (profit target)", with the equity path against each limit.

Every guarantee is kept and tested: **backtest == live bit for bit**, **Rust == Python**, **no lookahead**, **no allocation or panic on the tick path**, and **old programs keep their exact outputs, IR text and fingerprint**.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | What is "a day"? | **A trading session of a 0018 calendar, labelled by its trading date.** `AccountRules(calendar="CMES", ...)` uses the same tables as `timeframe(..., calendar=)`: the CME day runs from 17:00 to 16:00 Chicago time, and Sunday 17:00 belongs to Monday (0018 §3). A bar belongs to the day containing its start (0018 D2). A day **closes on the first row whose end reaches the session's end** (0018 D4's `t + bar ≥ end`), so the end-of-day numbers are known at that bar's close, on the same tick in backtest and live. A holiday has no day. A session the exchange folds into the next trading date is one day. `calendar` is **required** (W0236 without it): `"24/7"` with `tz=` for crypto, an exchange code, or a `Calendar` object for a firm whose day differs from the exchange's. | (a) **The calendar date in a time zone** (midnight to midnight): cuts every CME session at midnight, so Sunday evening becomes its own day and each day's loss limit resets mid-session. Firms reset at the session roll (17:00 CT for CME products). (b) **A default calendar:** a UTC default would be wrong for every futures user without a word of warning. (c) **A fixed "reset time" string:** a special case of a `Calendar`, and it would skip 0018's holidays and half days. |
| D2 | When does a breach act? | **Intrabar, at an exact level, like 0022's liquidation.** With one position, equity is linear in the price. So the price `A` at which equity meets a rule's threshold has a closed form (§3.3), computed from the state after the open's fills. `A` joins the bar's path as an **always-active stop, including on the fill bar**: a gap through `A` flattens at the open, a touch flattens at `A`. The path is 0014's (open, the extreme nearer the open, the other extreme, the close), cut into segments, and each segment is checked against the threshold in force on it (§3.4). A fill anywhere (a stop at a gap, a liquidation, a market-on-close) is followed by a check of equity against the thresholds: a breach caused by the fill's costs is recorded at that fill. A breach caused at the close by financing (0022 step 4) is recorded at the close and flattened at the next open. On a tick grid `A` is rounded **against the trader** (reached a tick early). | (a) **At the close, flatten at the next open:** 0022 §9.2 measured what a close-only check misses on daily bars (28 UT Bot sleeves still ruined). A firm's risk system acts in real time. On hourly NQ bars a close-only check lets a $1,000 limit lose several hundred dollars more before acting, and it never records a touch-and-recover breach, which is the commonest way to fail. (b) **At the bar's extreme with no level:** a fill price worse than the one that triggered it, on every bar. |
| D3 | Realized or unrealized, rule by rule | **Equity (open P&L included) for the limits; realized balance for the target.** Daily loss: `equity − day_start ≤ −X`, with `day_start` the equity at the previous day's close (`basis="equity"`, default). `basis="realized"` counts closed trades only, checked at fills, for firms that say so. Drawdown: the check is always on equity, intraday. The **threshold** trails as D4 says. Profit target: the **realized balance at a day's close, with no position open**. Commissions already paid are in equity. The open position's exit commission is not, as in 0014's mark. | **Realized everywhere:** a trade can be $3,000 under water and still open, which no firm allows. **Equity for the target:** a firm pays on balance, and an open position at the close can give back the profit overnight. |
| D4 | Drawdown forms | **`MaxDrawdown(amount, trail="eod" \| "intraday" \| "none", lock_at="start" \| None \| amount)`.** The threshold is `T = min(peak − amount, lock)`, never decreasing. `trail="eod"`: `peak` is the highest equity at a day's close. `trail="intraday"`: `peak` is the highest equity seen anywhere on the path, open profit included (§3.4). `trail="none"`: a static floor `start − amount`. `lock_at="start"` (the default) stops the trail once `T` reaches the starting balance, the common form. `None` trails forever. A number locks at that balance. Reaching `T` **fails the evaluation** (D5). | **One form only:** the owner's firms use both, and the difference is the point. A trade that runs +$2,000 and comes back to break-even fails an intraday-trailing $2,000 account and passes an end-of-day one (§8.1, case 3). |
| D5 | What a breach does | **Daily loss: flatten, cancel resting entries, refuse entries until the next day** (`DailyLoss(amount, fails=False)`; `fails=True` for firms where it is a failure). **Drawdown: flatten, cancel everything, stop for good**: the evaluation is failed, and the rest of the run is flat. **Profit target with the pass conditions met at a day's close: passed**, and by default the account stops (`on_pass="stop"`); `on_pass="continue"` keeps trading under the rules, to see what follows. A flatten is **forced**, like 0022's liquidation and 0021's delisting close: never capped by volume, never carried, its price moved by slippage and spread, with commission. Its exit reason is **`account`** (code 8). | **Keep trading after a failure, and only report it:** the equity after a failure is not an account that exists, and it would flatter every statistic computed from the curve. `on_pass="continue"` covers the useful case. |
| D6 | Trades per day, contracts, flat-by time | **Trades:** `max_trades_per_day=n` counts **entry fills** (a reversal's new leg is one). An entry beyond `n` is refused and counted (W0959). A reversal at the limit becomes a plain exit. **Contracts:** `max_contracts=n` bounds `|position|` after every fill. A larger entry, a reversal's new leg, or an add (0036) is **cut** to the bound, toward zero, and counted (W0960). It is never refused outright, as 0022 D3 cuts. **Flat by:** `flat_by="15:10"` (in the calendar's zone) or `flat_by=before_close("50min")` (relative to each session's close, so half days are handled). The broker flattens at the **close of the last bar whose end is at or before the flat-by time** (the next bar, `t + 2·bar`, would end after it, known from the clock at `t`). No entry fills from then until the next session. Its exit reason is **`flat_time`** (code 9). A position found open on a bar that **starts** at or after the flat-by time (a gap in the data) is flattened at that bar's open and counted (W0962). | **Trades as round trips:** an open trade at the limit would then block its own exit's count. **Refuse an over-size entry:** `percent_of_equity` sizing on a grown account would stop trading entirely. **Flatten on the bar that contains the flat-by time:** a fill after the deadline. |
| D7 | Margin (0022) and capacity (0021) | **Both levels are on the path; the first reached fills.** At an exact tie a bracket stop wins (the trader's own order, as in 0022), then the account level, then the liquidation level `L`. A rule breach is **recorded whenever equity reaches its threshold**, whichever order filled. A stop or a liquidation at `A` still fails the evaluation. **At an entry the order is:** (1) the strategy's size; (2) the contract limit; (3) 0022's margin cut; (4) 0021's volume cap; (5) 0021's impact. Each cut is counted only if it bit. | **Account rules after margin:** the liquidation price is usually far beyond a prop limit, so the order rarely matters. But at a tie the firm's rule is the one the trader agreed to, and the conservative report counts it. |
| D8 | Portfolios and sleeves | **v1: single-instrument strategies.** **With sleeves, each sleeve is its own evaluation only when asked** (`scope="sleeve"`, W0238 otherwise): each sleeve is its own broker with its own cash (0004 §10). One evaluation account across instruments needs cross-lane coupling inside a bar, which 0022 D2 rejected for sleeves. It is a `@portfolio` feature, at the closes and opens only (0022 D5's argument), **phase 5, if the owner wants it**. | **Sum the sleeves' equities into one account:** each sleeve's step would read every other sleeve's equity in the same bar, and the sleeves' extremes don't happen at the same moment. |
| D9 | The report | **`res.account`**: the verdict (`passed` / `failed` / `open` at the end of the data), the day number and trading date, the rule, and the bar. A **day table**: day, trading date, start and end balance, the day's P&L, the day's lowest equity, trades, each limit's level, and flags (stopped, cut, refused, flattened at flat-by). **Per-bar outputs** for the equity path against each limit. `res.account.plot()` draws them. A one-line `str()`: "failed on day 12 (2025-03-14, trailing drawdown): equity 47,995 reached the threshold 48,000 on the 10:00 bar". | **A score** (distance to the limits): hides the one thing the owner asks, which is on which day and why. |
| D10 | One evaluation or many | **`weir.account.evaluate(strategy, data, rules, starts=...)`**: the same strategy with the evaluation starting on each chosen trading day (default: every trading day with at least `min_days` left). Before its start, the broker places no orders, so indicators warm up on the earlier data. It reports the **pass rate**, the days to pass and to fail (median and quartiles), and the share failed by each rule. It is built on `weir.sweep` (0017): each start is one setting (`start=` is a broker param), each run bit for bit the same as that program alone. | **Only one evaluation:** a single start date is one draw. Two starts a week apart can pass and fail the same strategy. **Monte Carlo over shuffled trades:** destroys the order of the days, which is what the rules act on. |
| D11 | Named firm presets | **None in v1: a generic rule set the user fills in.** A preset would be accepted only as a dated, cited snapshot (`presets.topstep_50k_2026_12`), each parameter with its source URL and retrieval date, its tests frozen, and the owner's check. On 11 December 2026 a web search found two of Topstep's own help articles disagreeing on whether the $50K Combine's $2,000 maximum loss limit trails the end-of-day balance or real-time P&L (§10), so a preset written today could be wrong on the rule that matters most. | **Ship presets from memory or third-party guides:** silently wrong parameters, on the rule that decides pass or fail, with Weir's name on them. |
| D12 | Live | **Everything is an output, so `backtest(live.log)` reproduces it** (0014 D2's paper mirror). `Step.account` = `{state, day, day_pnl, daily_floor, dd_threshold, level}`. A breach gives a flatten intent (`Intent(-units, "account")`) and an `expected_fills` entry. A stopped or failed account sends no entry intents. A firm's own risk engine is not Weir's: §6 says what to compare. | **Read the firm's state back** (its dashboard's drawdown): the live account would no longer be a function of the logged inputs. |
| D13 | IR and compatibility | **Opt-in, and invisible when off.** Without `account=` nothing changes: text, fingerprint, outputs and snapshots (a compatibility fixture, written first). With it, the broker sets **one flag bit (next free at build, bit 7+)**, its params and args are appended in bit order (0022 §5.1), and the program is written at **the next free IR version (IR 19+)**. The calendar and the flat-by instants are **tables**, as 0018's are, so Rust does no time-zone arithmetic. A reversing broker with account rules has **two exit slots** (a reversal at the open, then an `account` flatten or `flat_time` in the bar), extending 0022 D14's rule. | **A new op** (`account_broker`): two names for one kernel, and margin would have to be duplicated in it. |
| D14 | Validation | **Hand cases with every number written out (§8.1); the owner's own failed evaluations replayed, if the owner can share the trades and the firm's verdicts (the firm's day and rule must match); the case study's NQ strategy, sized in MNQ and NQ, under a filled-in $50K rule set across every start day.** | Synthetic data only: it can show the code works, not that it gives the verdict a firm gave. |

## 3. Semantics

### 3.1 Terms

- **Equity** `E(p) = cash + u · pv · (p − avg)` at price `p`, 0014's mark (`u` signed units, `pv` the point value). **Balance** is `cash` while flat.
- **Start**: the evaluation's first bar (the data's first, or `start=`). `S` = the equity there (`capital`). Before it the broker places no orders and no rule is active.
- **Day**: a session of the rule set's calendar (D1). `day_start` = the equity at the close of the bar that closed the previous day (at the start, `S`). **Day number**: the count of days with at least one row since the start, 1-based. **Trading days**: days with at least one fill (for `min_days`).
- **Thresholds**, in money: the daily floor `F = day_start − X` (with `basis="equity"`); the drawdown threshold `T = min(peak − D, lock)`, or `S − D` for `trail="none"`. A rule is **reached** when equity is at or below its threshold (`≤`, "reaches $X").
- **State**: `active`, `stopped` (for the day), `failed`, `passed`. Only `active` places entries.

### 3.2 One bar

0014 §4's order with 0022 §3.2's margin steps, the new steps marked. A bar with a NaN price is skipped (no fills, no checks). A day that it closes is closed on the next stepped row, as 0018 D4 does.

0. **Before the open (new).** If this row starts a new day: `day_start` is set, the trade count reset, `stopped` cleared to `active`, and the day number advanced. If the account holds a position and the row starts at or after today's flat-by instant, the position is flattened at the open (`flat_time`, W0962).
1. **At the open.** As 0014/0022. **New:** an entry is refused if the state is not `active`, if the flat window has begun, or if the trade count is at its bound (counted, W0959). Otherwise it is cut by the contract limit, then 0022's margin, then 0021's cap and impact (D7). After the open's fills, equity at the open is checked against `F` and `T`. If either is reached (a gap, or an entry's own costs), the position is flattened at the open (`account`) and the breach recorded.
2. **Intrabar (new in part).** If a position is open, the account level `A` is computed from the state after step 1 (§3.3). It joins the path with the bracket stop, the target and 0022's `L` (§3.4, D7). The first level reached fills. If it is `A`: flatten at `A` (or at the segment's start on a gap), moved by slippage and spread, with commission, then the breach. After any fill in the bar, equity is checked again (a liquidation fee or a stop's slippage can reach a threshold). With `basis="realized"`, the daily rule is checked here at exit fills only.
3. **At the close.** A market-on-close exit, as today. **New:** if the next bar would end after today's flat-by instant (`t + 2·bar > flat_by`), the position is flattened at this close (`flat_time`). Then 0022's financing. **New:** equity at the close is checked. A breach caused by financing is recorded at the close and flattened at the next open (forced, like 0022's close-time breach).
4. **Day close (new).** If this row closes the day (0018 D4): for `trail="eod"`, `peak = max(peak, E(close))`, then `T` is updated. The pass conditions are checked: the account is flat, `cash − S ≥ target`, `trading days ≥ min_days`, and, if `max_day_share` is given, the best day's P&L is at most that share of the total profit. If they hold, the state is `passed`.
5. **Orders and outputs.** This bar's orders for the next bar are read. Entries are not placed unless `active` (counted). Resting entries are cancelled on `stopped`, `failed` and `passed`. Outputs: §5.

### 3.3 The account level

With one position, `E(p)` is linear, so the price where equity meets a threshold `H` is

```text
A(H) = avg + (H − cash) / (u · pv)
```

For a long, `A` is below the price (reached on a fall); for a short, above. The level used on the path is the **nearer** of `A(F)` and `A(T)`, and the breach records which rule it was (both, at a tie: the drawdown, the failing one). On a tick grid each `A` is rounded against the trader, with 0002's `level_to_ticks` (up for a long, down for a short). A level that is not finite, or not on the far side of the open, is "no level". The arithmetic order is part of the spec. Both engines compute `(H − cash) / (u · pv)` with one rounding per operation, as 0022's `L` is.

Scaling in and partial exits (0036) keep `E(p)` linear: one net position and one average price. So `A` stays exact whatever the number of fills, as long as the broker holds one net position.

### 3.4 Intraday trailing on the path

With `trail="intraday"`, `T` rises with open profit inside the bar. Bar data doesn't say whether the high or the low came first. This design uses **0014's path, the one already used for brackets**: open, then the extreme nearer the open, then the other, then the close, with `tv_exit_fill`'s rule on ties. The path is three segments. On each, `peak` is updated at the segment's favourable end, and the check against the segment's adverse move uses the threshold in force **before** that end:

```text
long, high first:  [o → h]: check o (gap), peak = max(peak, E(h)), T1 = min(peak − D, lock)
                   [h → l]: A(T1) reached if l ≤ A(T1)
                   [l → c]: no new peak below h
long, low first:   [o → l]: A(T0) reached if l ≤ A(T0)
                   [l → h]: peak = max(peak, E(h)), T1
                   [h → c]: A(T1) reached if c ≤ A(T1)
```

Shorts mirror. The bracket stop, target and `L` are checked on the same segments in the same order, so one path decides every fill of the bar. A bar where the other path order would have changed whether a rule was reached is counted as **ambiguous** (W0961, with the count). The report flags those days, so the user can see how much a verdict rests on the path assumption. Equity is never marked at prices off the bar: the peak at a segment's end is `E` of that extreme.

`trail="eod"` and `"none"` don't move `T` inside the bar. The path is then only needed to order `A` against the brackets and `L`, as 0022 does.

### 3.5 Causality

Rules can't read the broker's outputs (0014 D1). The thresholds for bar *t+1* come from the state at the close of *t* and the fills at *t+1*'s open. The intrabar checks read *t+1*'s open, high and low, as a stop does. The day roll and the flat-by instants come from the calendar table and the bar's own time, known before the bar. The day close uses 0018 D4's rule, which is causal by its own tests. `start=` only gates orders. So the existing causality test applies unchanged.

### 3.6 Invariants

- Each rule's threshold never decreases (`T`), and `F` is constant within a day.
- In state `failed` or `passed` (with `on_pass="stop"`), no fill happens after the flatten.
- No position is held at the close of a bar that ends after the flat-by instant, unless the data has a gap there (counted).
- A recorded breach has equity at or below its threshold at the breach price. Equity below the threshold after the flatten only follows a gap, the exit's slippage and commission, or financing.
- No bar reaches `A` on its path without a breach recorded on that bar.
- `|position| ≤ max_contracts` after every fill. Entry fills per day `≤ max_trades_per_day`.
- `final equity = capital + Σ trade P&L + open trade's mark` (0014's identity, unchanged).

## 4. API sketch

```python
from weir import strategy, Orders, Costs, Price, contracts
from weir.account import AccountRules, DailyLoss, MaxDrawdown, before_close, evaluate

rules = AccountRules(
    calendar="CMES",                                   # D1: 17:00-16:00 Chicago, trade-date labels
    daily_loss=DailyLoss(1_000, basis="equity", fails=False),
    max_drawdown=MaxDrawdown(2_000, trail="eod", lock_at="start"),
    max_contracts=5, max_trades_per_day=6,
    flat_by=before_close("50min"),                     # 15:10 CT, 11:10 on a 12:00 half day
    target=3_000, min_days=2, max_day_share=None,
    on_pass="stop",
)

@strategy(size=contracts(1, point_value=2.0), costs=Costs(commission_per_unit=0.62, slippage_ticks=1),
          capital=50_000, account=rules, bar="1h")      # MNQ: $2 a point
def mom(open: Price(tick=0.25), high: Price(tick=0.25), low: Price(tick=0.25), close: Price(tick=0.25)) -> Orders:
    ...

res = mom.backtest(nq_1h)
print(res.account)          # failed on day 12 (2025-03-14, trailing drawdown): ...
res.account.days            # one row per day: balances, P&L, low, limits, flags
res.account.plot()          # equity against each limit
res.bars[["acct_state", "acct_day", "day_pnl", "daily_floor", "dd_threshold", "acct_level"]]

ev = evaluate(mom, nq_1h, starts="daily", workers=8)
ev.pass_rate, ev.days_to_pass, ev.failed_by     # {"trailing drawdown": 0.61, "daily loss": 0.0, ...}
```

- **`AccountRules`** fields are all optional except `calendar`. A rule set with no rule is W0237.
- **`DailyLoss(amount, *, basis="equity" | "realized", fails=False)`**; **`MaxDrawdown(amount, *, trail="eod" | "intraday" | "none", lock_at="start" | None | float)`**; amounts in the account's currency, positive.
- **`flat_by`**: a `"HH:MM"` in the calendar's zone, or `before_close(duration)`. Compiled to a table of instants, one per trading date (D13).
- **`max_contracts`** is in the strategy's own contracts. For MNQ under a "5 NQ = 50 MNQ" rule, the user writes 50 (the rulebook's equivalence is the user's to state).
- **`start=`** (on `AccountRules`, a timestamp): set by `evaluate`, usable directly.
- **Compile checks:** no `calendar` (W0236); inconsistent amounts (a daily loss at or above the drawdown, a `lock_at` above the start, a target ≤ 0, a flat-by outside every session: W0237); sleeves without `scope=`, or a `@portfolio` (W0238); `max_contracts` with a sizing that isn't `contracts`, or a backtest-only fill option in `live()` (W0239).
- **Runtime warnings**, once per backtest with the count and the first bar: the verdict when failed (W0958, a warning so a sweep can't miss it); entries refused (W0959); entries cut by the contract limit (W0960); ambiguous path bars that decided a breach (W0961); a position held past flat-by because of a gap, or a bar straddling the flat-by instant (W0962); the data ended with the evaluation open, or the calendar table ended before the data (W0963).

## 5. Engine plan

### 5.1 Python reference (`engine_py.py`, `orders.py`, a new `weir/account.py`)

- **`Broker`**: an account block behind the new flag bit, its params appended in bit order after 0022's and 0026's: `start` (µs, −inf for none), `table` (the calendar table id), `flat_table` (the flat-by instants' table id, or −1), `daily` (amount, NaN none), `basis` (0 equity, 1 realized), `daily_fails` (0/1), `dd` (amount, NaN none), `trail` (0 none, 1 eod, 2 intraday), `lock` (money, +inf for none), `target` (NaN none), `min_days`, `max_share` (NaN none), `max_trades` (0 none), `max_contracts` (+inf none), `on_pass` (0 stop, 1 continue). Args: `t` (the hidden `_t`, as 0022's financing takes it). New state, fixed-size: the state code, day number, trading days, the day's table cursor, `day_start`, `peak`, the trade count, the best day's P&L, the flat-window flag. Outputs: `acct_state`, `acct_day`, `day_pnl`, `daily_floor`, `dd_threshold`, `acct_level` (the nearer `A` for the next bar, like `liq_price`), `acct_refused`, `acct_cut`, `acct_ambiguous`. Exit reasons `account` (8) and `flat_time` (9). `step` follows §3.2. `tv_exit_fill` gets `A` as one more adverse level, and the intraday trail as the segment walk of §3.4.
- **`weir/account.py`**: the rule classes, compilation to params and tables, `AccountReport` (built from the per-bar outputs and the trade table, as 0014 derives trades), `plot()`, and `evaluate()` on `weir.sweep`. Not in `weir.research`, which the bull-flag shadow run hashes.
- **`orders.py`**: `account=` on `@strategy`, the counters and warnings, `Step.account`, the trade table's rule for the new reasons (an `account` or `flat_time` exit in slot 1 after the bar's entry, as `liquidation`, 0022 §3.2).

### 5.2 Rust (`broker.rs`, `ir.rs`)

- Mirrors Python method for method, with the same arithmetic order and no `mul_add`. The table cursor is 0018's (`Arc<[Run]>` in the `Program`, forward-only cursor); a row past the table is `TickError::CalendarRange`, checked before any state changes, as 0018 does. Every division is guarded (`u · pv` is non-zero while a position exists; a non-finite `A` is "no level"). No `unwrap`, no panic, the module's lints.
- **No allocation:** the new state is scalars, written when the program is built; the tables are shared and immutable.
- **IR:** the next free version at build (19+). The parser reads the flag word first and derives the block's counts from it; it checks the params (amounts finite and positive or NaN, `trail` in 0–2, `lock` ≥ the start or +inf, table ids defined and sorted). An older engine refuses the file with 0006's version message.
- **Snapshots:** format version 1, the block's state after 0022's and 0026's, the same bytes from both engines.

## 6. Live

- `Step.values` gains the outputs above; `Step.account` gathers them; a flatten is an intent with reason `account` or `flat_time`, and an `expected_fills` entry in §3.2's order. A `stopped`, `failed` or `passed` account sends no entry intents.
- **Against the firm.** The firm's risk engine runs on its own prices (often its own data feed, tick by tick) and its own rounding. So compare: `daily_floor` and `dd_threshold` against the firm's dashboard each day (a difference means a parameter is wrong, often `trail` or `lock_at`); each `account` flatten against the firm's auto-liquidation; and the day the firm says the evaluation failed against the report's. As in 0022 §6, a difference is a measured model error, not a broken guarantee.
- **Bars vs ticks.** On 1-hour bars the level is touched at the bar's path, not at the tick the firm saw. The first verdict of a live account and its backtest are the same (same bars, same rule). A firm's verdict can come a bar earlier or later on an ambiguous bar (W0961).

## 7. Compatibility

A fixture (as 0022's `margin_compat.json`) of saved text, `to_text()`, fingerprints, outputs, trades and snapshots of random programs without `account=`, written on main **before** phase 1, must be unchanged on both engines after every phase. It includes programs with margin, financing, capacity, two exit slots, and 0026's blocks once they exist. Every golden runs unchanged. New goldens are never regenerated.

## 8. Testing

### 8.1 Hand cases (both engines, values written out)

MNQ unless stated: `pv = 2`, tick 0.25, no costs unless stated, capital 50,000.

1. **Daily loss intrabar.** Long 10 MNQ at 18,000 (`pv·u = 20`), `day_start` 50,000, `DailyLoss(1,000)`. `A = 18,000 + (49,000 − 50,000)/20 = 17,950`. A bar with low 17,940 flattens at 17,950: P&L −1,000, state `stopped`. The next entry that day is refused (W0959). At the next session's first row the state is `active` again. With −400 already realized that day: `A = 17,970`.
2. **Gap.** The same position; the next bar opens at 17,925: flattened at the open, P&L −1,500. The report says "−1,500 against a 1,000 limit (gap)".
3. **Trailing, end of day vs intraday, on one bar.** Flat at 50,000, `MaxDrawdown(2,000)`, a long of 10 MNQ (`u·pv = 20`) fills at the open, 18,000. The bar has `h = 18,100`, `l = 17,960`, `c = 17,980` (low nearer the open, so the low comes first). *EOD:* `T = 48,000`, `A = 17,900`: no breach. *Intraday:* `[o → l]` against `T0 = 48,000`: no breach; `[l → h]`: `peak = 52,000`, `T1 = min(50,000, lock 50,000) = 50,000`, `A = 18,000`; `[h → c]`: `c = 17,980 ≤ 18,000`, so a breach at 18,000, P&L 0, **failed**. The same trade that ends at break-even fails the intraday account and not the end-of-day one. The other order reaches it too (`[h → l]`: `17,960 ≤ 18,000`), so the bar is not ambiguous. **Ambiguous:** `h = 18,050`, `l = 17,930`, `c = 17,980` (high nearer, so high first): `peak = 51,000`, `T1 = 49,000`, `A = 17,950`, and `[h → l]` reaches it: breach at 17,950, P&L −1,000. Low first would not (`17,930 > A(T0) = 17,900`, then `c = 17,980 > 17,950`), so the bar counts in W0961.
4. **The lock.** Day closes at 51,500 → `T = 49,500`; at 52,500 → `min(50,500, 50,000) = 50,000`; at 55,000 → still 50,000. With `lock_at=None`: 53,000.
5. **CME day roll.** A Sunday 17:00 row is day *n* with Monday's date; the daily floor resets at 17:00 Chicago, not at midnight; the 16:00–17:00 break has no rows; a holiday makes no day and doesn't advance the day number.
6. **Flat by.** 1h bars, `before_close("50min")` → 15:10 Chicago. The 14:00 bar ends at 15:00 and the next would end at 16:00 > 15:10, so the position is flattened at its close (`flat_time`). An entry decided at that close is refused. On a 12:00 half day: flat by 11:10, flattened at the 11:00 close. A gap that skips 14:00–15:00 with the position open: flattened at the next row's open, W0962.
7. **Contracts and trades.** `max_contracts=5`, a request for 7: cut to 5 (W0960). `max_trades_per_day=3`: the 4th entry is refused; a reversal at the limit closes and doesn't reopen.
8. **Pass.** Target 3,000, `min_days=2`: day 1 closes flat at 53,100 → not passed (one trading day); day 2 closes flat at 53,050 → passed on day 2. With a position open at day 2's close: not passed that day.
9. **With margin.** `L` nearer than `A`: liquidation fills first, then the check records a breach if the fee takes equity below `T`. A bracket stop exactly at `A`: reason `stop`, breach recorded, failed.
10. **Realized basis.** A $1,200 open loss that recovers: no breach with `basis="realized"`, a breach with `"equity"`.
11. **Start.** `start=` on day 5: no orders before it; `S` is the equity at the start; day 1 is the start's day.

### 8.2 The guarantees

The random generators of 0014, 0016 and 0022 draw account rules (every form, random amounts, calendars from 0018's synthetic set, flat-by instants on and off the bar grid), biased so that **the corpus holds at least a few hundred breaches of each rule**, including gaps, fill-bar breaches, breaches after reversals, ambiguous bars and margin ties. Then, bit for bit on every output: **Rust == Python**, **batch == live** (the stream, `backtest(live.log)` through the Assembler with late ticks), **causality**, and **snapshots** split at random bars, including mid-day with a trailing peak and right after a breach.

An **independent reference**, written from §3 alone in exact decimals, walks each bar's path segment by segment and checks every threshold at every segment end. §3.6's invariants run on every random run. The replay matcher learns `A` and the flat-by rule from §3. `evaluate` is checked against a loop of single backtests.

### 8.3 Planted bugs (each caught, then reverted)

The check at the close instead of the path; `A` inactive on the fill bar; `A` rounded with the trader; the daily floor reset at midnight instead of the session roll; the day closed on the next session's first row instead of the closing row; the intraday peak updated before the adverse segment it should follow; the EOD peak updated intraday; the lock ignored; `T` allowed to fall; the target counted on equity or with a position open; a stopped day carried to the next session; resting entries kept after a stop; the flatten capped by 0021's budget; the flat-by flatten on the bar containing the instant; a reversal's new leg counted as two trades; the contract cut after the margin cut (a hand case where it differs); a breach by a bracket stop at `A` not recorded.

## 9. Where this meets the parallel designs

- **0022 (margin).** D7. The two levels share the path, the forced-exit rules and the trade table's rule for exits after the entry. A liquidation can breach an account rule; an account flatten never triggers a liquidation (it's flat afterwards).
- **0021 (capacity).** An account flatten is forced (D5), like 0021 D7's delisting and 0022's liquidation: one fill, never carried, impact at its real participation (`over_cap`).
- **0026 (fragility).** The stresses apply under account rules unchanged: delay (bit 6) delays the orders, not the account's checks (the clock and the path aren't orders); worst fill (bit 5) moves the fills, and the checks follow the fills. A fragility report on an account strategy gains the verdict and the day per row. `evaluate` and `fragility` compose: a pass rate per stress is a later report.
- **0036 (order layer v2, PR #144, checked against `4173e81`).** 0036 §6 names four places where the two meet; each is settled here.
  - **The forced flatten is a fill-phase check, not a rule.** 0036 D10 splits the broker into `trade` (the fills, its steps 1–4) and `broker` (the orders, its steps 5–10). This design's checks and flattens (§3.2 steps 0–4: the day roll, the open check, the level `A` on the path, the close check, the day close) all run in `trade`'s half, next to 0022's liquidation, and the account outputs are written with `trade`'s. The refusals and cancellations of entries (§3.2 step 5) run in `broker`'s half, at 0036's steps 7–8. The account block's only arg is the clock `t`, which no rule computes. So nothing the broker enforces reads `trade`, and 0036 D12's cycle check (W0230) is never involved. A **user-written** soft limit can read `trade.open_pnl` (0036 D9): "no new entry once the open trade is down $600" is a rule. But only the broker enforces the account's limits, and `trade` exposes no day P&L or threshold (§12).
  - **The contract cap in 0036 §3.6's sizing sequence.** With `size_at="decision"`, 0036 step 8 computes the quantity, rounds it to the lot, and the contract cap is applied next, to `|position held at this close + decided quantity| ≤ max_contracts`, toward zero to the lot. The intents then carry the capped size (`entry_size`). At the fill, D7's order runs as written: the cap again (against the position at the fill, so it can only shrink), then 0022's margin cut, 0021's cap and impact. With `size_at="fill"` (today's), the cap is D7's step 2. Either way the cap comes before 0021's and 0022's cuts, as 0036 §6 asks.
  - **Pyramiding and scale-out legs count per fill.** Each add (0036 D13) is an entry fill. It is cut so that `|position| ≤ max_contracts` after it, refused (counted as cut to 0) when the position is already at the bound, and it **counts as one trade toward `max_trades_per_day`**, since D6 counts entry fills. Scale-out legs and `part(x)` exits (0036 D14) are exit fills. They never count as trades, and each is followed by the equity check (§3.2 step 2). The position stays one net quantity at one average price (0036 D13 keeps average-price accounting, with no hedged positions), so §3.3's level `A` stays exact after any number of adds and legs.
  - **Exits per bar.** An `account` flatten on the path closes everything, so it counts in 0036 §3.8's `p` as the path's last exit, as a stop does. A `flat_time` flatten at the close counts as its `c`. A `flat_time` flatten at the open (a gap), or a close-time breach flattened at the next open, counts as its `A`. In the flat window the policy can't reverse (entries are refused), so the open has at most one exit. So 0036's bound of `1 + K` slots holds unchanged with account rules on, and D13's two-slot rule is 0036's with K = 1.
  - **A resting stop or limit entry during a breach** is cancelled at 0036 step 7 when the state leaves `active`, and new resting entries are not placed. A resting entry fills only while flat and from the bar after the position closes (0014 phase 5, kept by 0036 §3.1). So a stop entry can't trigger on the bar the account was flattened.
  - **Combinations 0036 refuses at first** (D16: reversing stop entries; pyramiding or partial exits with `capacity=` or `margin=`) stay refused with account rules. This design adds no refusal of its own to 0036's features.
- **0038 (futures rolls, PR #145, its §9.2 checked against this design's `2e58da5`).** Both documents state the same rules:
  - A roll is **two fills and no new trade**. Both legs count for P&L and costs. Neither counts toward `max_trades_per_day`.
  - A roll is **never cut or refused by `max_contracts`**: it keeps the count, its new leg is not an entry, and the two legs are never added up.
  - A roll's **costs are ordinary costs**: they come out of the day's P&L and the drawdown's equity. A roll fills at the open, so §3.2 step 1's check after the open's fills sees them. If they reach a limit, the new leg is flattened at the same open (`account`).
  - A **forced close at the open replaces the roll**: a step-0 `flat_time` flatten closes the old contract with no new leg. An account that isn't `active` holds nothing, so it has nothing to roll.
  - The mini/micro equivalence can be computed from 0038's contract specs (`max_contracts=5 * 10` for MNQ under a "5 NQ" rule). That is a convenience; `max_contracts` stays in the strategy's own contracts.
  - Roll's exit reason is 10, after this design's 8 and 9.

## 10. Presets: what would be needed

A preset is a dated, cited snapshot (D11). For each firm and plan it needs: the rulebook page's URL and retrieval date; the account size, profit target, daily loss limit and whether breaking it fails or pauses; the drawdown amount, whether it trails at end of day or intraday, whether it is checked in real time or at day's end, and where it locks; the contract limit and its micro equivalence; the flat-by time and the session calendar; minimum days and any consistency rule; and whether commissions count. This session's search (11 December 2026, not the firm's pages, which weren't fetched) found Topstep's $50K Combine listed with a $2,000 maximum loss limit and an optional $1,000 daily loss limit that pauses rather than fails. Of two Topstep help-center articles, [one](https://intercom.help/topstep-llc/en/articles/8284204-what-is-the-maximum-loss-limit) describes the limit trailing the end-of-day balance and locking at the starting balance, and another describes it on real-time P&L. Third-party guides give the profit target variously. That is exactly the case where a preset would mislead. The owner, or a session that can read the firms' rulebooks, can supply the snapshot; it then becomes a preset with frozen tests.

## 11. Phases

Each phase is a PR that leaves main green.

1. **Python reference, single instrument:** the compatibility fixture (first), `AccountRules`, §3, the outputs and reasons, `res.account`, the hand cases, the independent reference, invariants, batch == live, causality, snapshots, replay, Python planted bugs. `engine="auto"` runs account programs on Python.
2. **Rust and the IR:** the flag bit and IR version (next free), tables, goldens, Rust == Python, no-allocation and fuzz generators, Rust planted bugs.
3. **`evaluate` and the report's plot**, sleeves with `scope="sleeve"`.
4. **Validation (D14):** the NQ case study in MNQ and NQ under a filled-in $50K rule set, every start day; the owner's own evaluations if shared. NQ data comes from the case study's fetch (the owner's machine or a session that can reach it).
5. **Optional, if the owner asks:** `@portfolio` account rules at closes and opens (D8), and named presets from a cited snapshot (D11).

## 12. Out of scope

- **Rules that read the account** ("halve size after a losing day", "stop for the day after +$1,500"): 0036's `Trade` (D9) lets a rule read the open trade (`open_pnl`), but not the day's P&L or the account's thresholds. Exposing the account outputs to rules the same way (a `trade`-half output, read after the fills) is a possible later design.
- **Tick-level enforcement**: bars and the path model only (0014 §9).
- **Firm-specific extras**: news-event bans, hold-over-weekend rules, payout rules, scaling plans for funded accounts, inactivity rules.
- **Several instruments in one evaluation account** (D8, phase 5 at the earliest). **Hedged positions** (long and short at once) don't exist in the broker (0036 D13 keeps one net position).
- **Named presets** until a cited snapshot exists (D11).
