# Design: live fill reconciliation (real fills against the model's, measured costs fed back) (LUC-92)

Status: **proposed** in LUC-92 (8 December 2026; revised the same day after review: raw prices read from the log, the impact fit in price units, a send suffix on every client id, the interval's coverage re-measured, a total order for the record, the gap for unmatched fills, negative estimates, and §11's questions for the owner; revised 9 December for design 0034 (paper trading and connectors), whose §10 asked for four changes, all accepted: a `sync` reason, W0946 raised live by its runner too, ids `base.N.k` for a second send inside one bar, and D11's credentials statement narrowed to `weir-signals`). Docs only: nothing is built until the owner approves or changes D1–D14. It builds on the live paper mirror of the order layer ([0014](0014-order-layer.md) D2) and the portfolio broker ([0015](0015-portfolio-broker.md) D13, §13), and compares against the approved capacity model ([0021](0021-capacity.md), partial fills and impact) and margin model ([0022](0022-margin.md), funding and borrow). **It needs no engine change:** no new op, no IR version, no new kernel state, no snapshot change (D12). Warning codes **W0945** and **W0946** are this design's.

## 1. Problem

Weir guarantees that a live signal equals the backtest's, bit for bit, and the live paper mirror extends that to the model's orders and fills: `backtest(live.log)` reproduces every intent and every expected fill (0014 D2, 0015 §13). What Weir can't guarantee is that **the broker fills like the model.** The [forex bot](../../README.md) that started Weir is the example: its signal was clean, and the gap between the backtest and the practice account was in the fills (close fills that live trading can't get, and a spread the backtest ignored). Weir now models the fills honestly (next open, `Costs`, and with 0021 volume caps and impact), but every one of those numbers is an assumption: one cent a share in the bull flag, 0.1% a side in the crypto studies, a constant `k` for impact.

Today the comparison stops at the model:

- **The live API reports expected fills,** per instrument and per bar (`Step.expected_fills` for strategies, `PortfolioStep.expected_fills` for portfolios), and 0021 adds `requested`, `impact` and `Step.unfilled`.
- **The bull-flag shadow run** ([case-studies/bull-flag/](../../case-studies/bull-flag/), `shadow.py`) records parity in the strongest form Weir has: each session's live run must equal `backtest(live.log)` bit for bit on every broker column, the account and the trades (exit code 2 if not), and every ledger row carries the rules' fingerprint and the engine's provenance. But it has no broker: its ledger holds the model's trades only. There is nothing to compare a real fill against.

Nothing records what the broker actually did, so nobody can say whether the cent a share was right, which instruments or hours cost more, how often orders didn't fill, or what the gap between the model's equity and the account's is made of.

**Goal:**

1. **A record of real fills** next to the expected ones: broker-neutral, exact, local, matched to the model's orders by a key both sides know.
2. **A reconciliation report:** slippage by instrument, time of day and order type; missed and partial fills, against 0021's partial-fill model; financing against 0022's; and an exact decomposition of the gap between the model's equity and the account's.
3. **A way to turn the measured slippage into the `Costs` of the next backtest,** with its uncertainty, by an explicit step that changes the strategy's fingerprint, **never silently**.

And every guarantee kept: the live account stays a function of the logged inputs (0014 D1, 0021 D12, 0022 D13), so `backtest(live.log) == live` still holds; real fills never feed into the strategy.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | Do real fills change the live model's state? | **No. The model stays a paper mirror; reconciliation runs beside it, after the fact.** The live strategy or portfolio follows its modelled fills, as today, so `backtest(live.log)` reproduces it bit for bit. Real fills go into a separate record and are only ever *compared* with the model's. Where the real position drifts from the model's (a partial fill the model didn't predict), the report says so (W0946, D9); correcting it is the trader's or the execution layer's job, as 0021 §10 already says. | **Feed real fills back into the broker's state** (a real partial fill becomes the model's position): the live account would depend on the broker's reports, which aren't in the log, so the engine could no longer check backtest == live; 0014 D1, 0021 D12 and 0022 D13 all rejected it for that reason. |
| D2 | The fill record's format | **One broker-neutral CSV of executions, append-only, with a schema version.** One row per *execution* (a broker's partial fill is a row; an order filled in three pieces is three rows), plus rows for order outcomes without a fill (`cancel`, `reject`, `expire`) and for account charges (`commission`, `funding`, `borrow`, `interest`, `fee`; D10). Columns in §3.1. **Prices, quantities and amounts are kept as the broker's decimal text,** parsed exactly (`Fraction`) and converted to `float` once, in the report, so no float round trip changes what the broker said. Times are UTC, ISO 8601 with microseconds. Each row has the broker's own execution id, so a re-imported export de-duplicates. | (a) **Parquet or a database:** a dependency, and not something a trader can open and fix by hand. (b) **Floats as written by pandas:** `0.1 + 0.2`-style noise in a record whose whole point is exactness. (c) **One row per order with an average price:** loses the partial-fill structure that 0021's model is compared against, and the time of each piece. |
| D3 | How a real fill finds its model order | **A deterministic client order id, computed the same way by Weir and by the trader's sending code, and carried by the broker.** The order's **base id** is `"w" + base32(FNV-1a-64(fingerprint ‖ anchor time ‖ instrument ‖ reason))`, 14 characters of `[0-9a-z]`; **every send carries a suffix**, `base.N`, with `N` the number of bars from the anchor to the bar it is sent on (§3.2), so a re-send (0021's rest exit, sent again every bar until flat; a stop re-placed or trailed) never reuses a client id, which Alpaca and Binance reject; a second send inside one bar (a protective order resized when a partial fill completes, on a venue that can't amend: 0034 §3.5) adds a send count, `base.N.k`. At most 25 characters: short enough for every broker the owner has used (Binance `newClientOrderId` ≤ 36, Alpaca `client_order_id` ≤ 128, OANDA `clientExtensions.id`, IBKR `orderRef`). The anchor is always a **decision time**, known when the order is sent (a trade's stop and target are anchored to the entry's decision, so they can go out with the entry). **The live intents carry the sent id** (`Intent.id`, `intent["id"]`), and since it is a function of the program and the logged inputs, `backtest(live.log)` reproduces it, so **the expected side needs no new file**: it is the backtest of the log. Matching strips everything from the first dot. | (a) **Match by instrument, side, time and size:** ambiguous whenever two orders are close (a reversal's two legs, a rest carried bar after bar under 0021 D5), and a wrong match is a silent error in the very numbers being measured. It stays as the fallback for rows without an id, reported apart (D4). (b) **A random id stored in a new expected-side journal:** a second file to keep in step with the log, and nothing the backtest can recompute. (c) **The broker's own order id:** only known after sending, so it would have to be written back, which is the journal again. |
| D4 | Rows without a matching id | **Counted, never dropped and never guessed at silently.** A real execution whose id matches an intent the model never filled is **model-missed** (for example a stop the broker hit on a price the bars didn't show). One whose id matches nothing is **unexpected** (a manual trade, another program on the account, a bug). A row with no id goes through a fallback matcher (same instrument and side, within one bar of the model's fill, nearest quantity, one pass in time order) only if the caller asks for it (`match="id_then_nearest"`), and those matches are reported in their own column. Unexpected rows raise **W0946** once per reconciliation with the count. | Match everything by rule by default: the rule's mistakes would land in the slippage numbers with nothing to show for it. |
| D5 | What slippage is measured against | **The model's own raw price for that fill, read from the log:** the open, the stop or limit level (or the open, on a gap through it) or the close the model filled at, before slippage, spread and impact, found by the replay matcher's rules (0014 §6, 0021 §6) from the logged bars and the previous bar's level columns. It is **not** recovered from the fill price and 0021's `impact` output: that output is the whole bar's impact money, summed over all its fills, so it can't be split back on a bar with two fills (a reversal, a second exit, a rest and a market-on-close). The measured adverse move per unit is `a = side · (vwap_real − raw)` (positive is a cost), and the model's is `side · (px_model − raw)`, which is `adv` plus that fill's own impact (§3.4 checks it against 0021's formula). So the measured number **is** the quantity `Costs.slippage + half_spread` (and with 0021, the impact) stands for, and it feeds back without a conversion (D7). Two more references are reported, never fed back: against the **decision close** (implementation shortfall, which includes the close-to-open move the model already simulates) and against the **model's fill price** (the model's error). | (a) **Against the decision close:** mixes the overnight gap, which the model reproduces from the bars, into a cost parameter. (b) **Against an arrival mid-quote:** the classic choice, but Weir's bars have no quotes. Optional `bid` / `ask` columns (§3.1) are used when the trader records them, to split the half spread from the rest (D7). |
| D6 | The report | **`weir.reconcile(strategy, log, fills)` returns a `Reconciliation`:** `orders` (one row per model order: requested, model and real quantity, model and real price, measured and modelled adverse move, status, latency, participation), `summary(by=...)` over **instrument**, **time of day** (bucketed in the instrument's exchange time zone, 30 minutes by default, plus "first bar of the session"), **order kind** (market at the open, stop, limit, market-on-close, rebalance, liquidation, delist, rest) and **side**, and with 0021 **participation**; the **fill outcomes** (full, partial, real-missed, model-missed, unexpected), **real against modelled fill rate** by participation bucket (0021's cap); **positions** (model against real, per instrument and bar); **financing** against 0022's outputs; and **`gap`**, the exact decomposition of the model's equity minus the real fills' equity into price, commission, quantity and financing terms (§3.5). Means come with intervals (D7's bootstrap). `to_markdown(redact=True)` prints it without money amounts or quantities. | (a) **Slippage only:** misses that a missed fill can cost more than any price, and that the forex bot's gap was not one number. (b) **A dashboard:** the report is data first (frames); a page can be built on it, not the other way round. |
| D7 | Estimating costs, with uncertainty | **The quantity-weighted mean adverse move per unit, `â = Σ|q|·a / Σ|q|`, with a one-sided bound `â + t(S−1, level) · SE`, where `SE` is the standard deviation of a block bootstrap by session and `S` the number of sessions.** The weighted mean per unit is exactly the constant that, charged on every unit, reproduces the measured total cost, which is what `Costs.slippage` is. Fills on the same session share the day's liquidity and volatility, so the bootstrap resamples whole sessions (10,000 resamples, seeded, so the report is deterministic), and the Student quantile with `S − 1` degrees of freedom is the small-sample correction. The prototype (§7.2, 1,500 repetitions per row) shows why both are needed: with a session effect, an i.i.d. bootstrap's one-sided 95% bound covered the true mean 89–90% of the time whatever the number of sessions; the session bootstrap's plain percentile bound 92–95% from 10 to 80 sessions (0.939 at 20); the session bootstrap with the `t` quantile 0.941–0.954. **No trimming or winsorising:** a cost is an expectation, and the tails (a gap through a stop) are real costs. The median is reported beside the mean. **With 0021 on,** the slippage and `k` are fitted together, in price units, by quantity-weighted least squares of `a = s₀ + k · raw · sqrt(p)` (`p` the model's participation for that fill): `s₀` is `Costs.slippage + half_spread` in price units, as the field is, and `k` is 0021's coefficient, a fraction of the price; both get the same session-bootstrap `t` bounds. With recorded quotes, the half spread is their mean and the slippage is the rest. | (a) **The median:** robust, but biased low for a right-skewed cost, so backtests would be too cheap. (b) **An i.i.d. bootstrap or a normal interval:** under-covers when fills cluster by day (measured). (c) **A Bayesian update of the current `Costs`:** needs a prior nobody has written down; the interval plus D8's explicit choice says the same thing more plainly. (c) **The session bootstrap's plain percentile:** 0.939 at 20 sessions, measurably short of 0.95. (d) **Fitting `a / raw` on `sqrt(p)`:** its intercept is a fraction of the price, which no `Costs` field holds (§10). |
| D8 | Feeding measured costs back: never silently | **An explicit, reviewable step that produces a new `Costs` object and a provenance line, and changes nothing else.** `rec.costs(pick="upper")` returns `ProposedCosts`: the new `Costs` (by default the upper end of the one-sided 95% interval, the conservative choice for a cost), the table of old against new for every field with the estimate and interval, and `provenance`, a one-line comment to paste above it (window, sessions, fills, method, interval, a hash of the fill record). **The user puts it into the strategy's code.** Since costs are params, the strategy's fingerprint changes, so a pre-registered run (the bull-flag shadow run's `PINNED_FINGERPRINT`) refuses it until the owner re-registers. Nothing writes to a strategy, a file of the user's, or a default. **Below 20 sessions or 30 fills in a group the estimate is refused** (W0945) unless `force=True`, which prints the warning in the provenance line. On a tick grid the proposal is whole ticks, rounded up. **What is estimated:** `slippage` (with `half_spread` only when quotes are recorded; otherwise the whole adverse move goes into `slippage` and `half_spread` becomes 0, which the table shows) and, with 0021, `Capacity(impact=k)`. **Commission is not estimated:** it is contractual, so the report sets each fill's real commission against the model's and says which of 0014's three rates would reproduce them, and the user edits it by hand. **A negative estimate** (price improvement on average) is reported as measured, but the proposal is floored at 0, because a negative slippage would pay the backtest for trading: if the chosen bound is below 0, the proposed field is 0 and the table and provenance say "measured −x, floored at 0". The same for `k` and `half_spread`. | (a) **Update `Costs` automatically after each session:** the backtest would change under the user's feet, the fingerprint would move without anyone deciding it, and an optimistic week would make the next backtest cheaper: exactly the silent feedback this issue forbids. (b) **The point estimate by default:** half the time it understates the cost. (c) **A `Costs.from_reconciliation(path)` that reads the record when a backtest runs:** a backtest would depend on a file outside the program. |
| D9 | Positions that diverge | **Reported per instrument and bar, and warned once (W0946) when the real position differs from the model's by more than one lot (or 1e-9 relative without lots) at any bar's close.** It shares W0946 with unexpected fills: both say "the account isn't trading the model", and both make every later slippage number about a different position. The report shows the first bar, the size and the cause (partial, missed, unexpected) and keeps measuring; `gap`'s quantity term prices it. | A separate code: two warnings for one condition. Refuse to report: the user most needs the report exactly then. |
| D10 | Financing in account statements (0022) | **Charges are rows of the same record** (`kind` = `funding`, `borrow`, `interest`, `fee`, with an instrument where the broker gives one and an amount in the account currency). The report sums them per instrument and UTC day and sets them against the daily differences of 0022's cumulative `funding` and `borrow` outputs (and the portfolio's account outputs). **Reported only, not fed back:** funding is already data in 0022 (D10 there), and a borrow rate is quoted by the broker, not estimated from a few charges. A persistent gap points at the wrong series or rate, which the table names. | Estimate a `borrow_pct` from the charges: a handful of charges, rates that change daily, and a number the broker publishes anyway. |
| D11 | Privacy: account data stays local | **Weir reads and writes local files only; the reconcile module makes no network call, and a test fails if it tries.** The record format has **no account number, name or broker login column**; the adapters (D13) drop them. A `book` column holds a local label of the user's choosing (`"paper"`, `"live"`). Any directory Weir creates for fills or reports gets a `.gitignore` containing `*`, so a `git add .` can't publish it; and since the user may keep the record anywhere, **`read_fills` and every adapter check where the file sits**: inside a git work tree and not ignored (`git check-ignore`, run locally), they raise `weir.reconcile.PrivacyWarning` naming the path and the one line to add to `.gitignore` (`strict_private=True` refuses instead). It is a Python warning class, not a W-code, because it is about a file on disk, not a program. `to_markdown()` redacts money and quantities by default (bps, counts and rates only), so a summary can be pasted into an issue. The proposed `Costs` and their provenance line (a few numbers and a hash) are what leaves the machine, by the user's hand. **No part of `weir-signals` holds broker credentials:** the reconcile module and its adapters read files the user exported. Connector packages that send orders (`weir-oanda` and the like, design 0034) do hold keys, under 0034 D12's rules (outside the repository and the run directory, never in a log), and they still never touch the reconciliation's files. | (a) **Pull fills from the broker's API inside the reconcile module:** credentials in `weir-signals`, a network dependency, and every broker's API to maintain (0014 D2 kept broker connectivity out for the same reasons). (b) **Push the record to a data branch, as the shadow ledger is:** the shadow ledger holds model trades, which are public by design; real fills are account data. |
| D12 | Engine change? | **None.** No op, IR version, kernel, output or snapshot changes: everything reconciled is already an output of the live mirror (fill prices and quantities, `missed`, 0021's `entry_req`, `exit_qty`, `impact`, 0022's `funding`, `borrow`), recomputed by `backtest(log)`. The Python live layer adds the order id to intents (a derived field, as intents are today, §3.2), and the Rust crate gains one pure function, `weir::order_id`, so a Rust live process sends the same ids; it is not on the tick path's kernels, allocates nothing and can't panic. If a later phase needs a new op (for example a `Costs(slippage_pct=)` field, §10), it takes "the next free version after 18", which the coordinator assigns at build time. | A reconciliation node in the engine: it would need the broker's fills as an input, which D1 keeps out of the program. |
| D13 | Getting fills from brokers | **Adapters from exported files to the record, one small function each, no network:** Alpaca account activities (`FILL`), OANDA transactions (`ORDER_FILL`, `FINANCING`), Binance `myTrades` plus the funding-fee income history, IBKR Flex trades. Each is tested on a synthetic export written from the broker's documented schema (D14). Anything else writes the CSV directly; the validator says which line is wrong and why. | Bundle a broker client per venue: credentials and network (D11). |
| D14 | Tests with simulated fills | **A seeded fill simulator, `weir.reconcile.SimBroker`,** that takes the intents of `backtest(log)` and produces a record with **known** properties: an adverse move per unit (a constant, a per-instrument constant, a session effect, a time-of-day profile, heavy-tailed noise), impact `k` on participation, a fill probability and partial fills, misses, latency, stripped or replaced ids, unexpected manual trades, duplicate and out-of-order rows, executions split into pieces, financing charges. The tests check that the report recovers what was planted, that the intervals cover it at their nominal rate over many seeds, that a simulator that fills exactly like the model gives zero everywhere, and that planted bugs are caught (§6). Only simulated or synthetic fills; no credentials, in CI or anywhere. | Record a real account's fills as the fixture: account data in the repository (D11), and nothing in it is known to be true. |

## 3. Semantics

### 3.1 The fill record

A UTF-8 CSV with a header line, `# weir-fills 1` as its first line (the schema version), then these columns, in any order. Empty means missing.

| Column | Required | Meaning |
|---|---|---|
| `kind` | yes | `fill`, `cancel`, `reject`, `expire` (order outcomes) or `commission`, `funding`, `borrow`, `interest`, `fee` (account charges, D10) |
| `time` | yes | UTC, ISO 8601 with up to microseconds (`2026-12-07T14:31:00.123456Z`); for a fill, the execution time |
| `instrument` | fill, outcomes | the instrument as Weir names it in the universe (adapters map the broker's symbol) |
| `order_id` | fill, outcomes | the client order id sent (D3): `base.N`, or `base.N.k` for a second send inside one bar |
| `exec_id` | fill | the broker's execution id; unique per `book`; a repeated row with the same `exec_id` is a duplicate and is dropped (counted) |
| `side` | fill | `buy` or `sell` |
| `qty` | fill | unsigned decimal text, in the instrument's units (shares, coins, contracts, base currency units for forex) |
| `price` | fill | decimal text, in the quote currency |
| `commission` | no | decimal text, the commission on this execution, in `currency` |
| `amount` | charges | decimal text, signed: positive is a cost to the account (0022 D11's convention) |
| `currency` | no | the currency of `commission` and `amount`; the account currency if empty. Rows in another currency are counted and left out of money totals (no conversion, §10) |
| `order_type` | no | what the trader actually sent: `market`, `limit`, `stop`, `stop_limit`, `moc`, `other` |
| `bid`, `ask` | no | the quote when the order was sent, for D7's spread split |
| `book` | no | a local label (`paper`, `live`); a reconciliation reads one book at a time |
| `note` | no | free text, never parsed |

Validation refuses, with the line number and the reason: an unknown `kind`, a time that doesn't parse or isn't UTC, a non-positive `qty` or `price` on a fill, a decimal that doesn't parse, a fill without `exec_id`, and a header without the version line. The file is append-only by convention, as the shadow ledger is. Rows sharing an `exec_id` (within a `book`) are resolved first, **by their line numbers in the file**, which is the only order that can't tie:

- a row whose fields are all equal to an earlier row's (after parsing: the same decimals, the same time) is a **duplicate** (a re-imported export) and is dropped and counted;
- a row whose `note` starts with `revises:` is a **revision**: it replaces the latest earlier row with that `exec_id`, and is counted; a revision with no earlier row is refused;
- any other row repeating an `exec_id` with different fields is **refused**, naming both lines: two different executions can't share an id, and Weir won't guess which is right.

The resolved rows are then sorted by `(time, exec_id, line)`, a total order (an `exec_id` is unique after resolution, so `line` is only a last resort that never decides between two live rows), so the same file gives the same report, and two files with the same rows in another order give the same report too.

### 3.2 The order id

For each model order, Weir computes

```text
key  = fingerprint as 16 hex digits | anchor time as integer µs since the epoch | instrument | reason
base = "w" + Crockford base32 of FNV-1a 64(key as UTF-8 bytes), 13 characters, lower case
id   = base + "." + N          # the id sent; N in decimal, no leading zeros
```

- **The anchor time is always a decision time**, known when the order is first sent: the close of the bar the order was decided on, for market orders, limit entries, rebalances and liquidations. A trade's brackets (`stop`, `target`) and 0021's carried `rest` are anchored to **the decision time of the entry order that opened the trade**, so a stop can go out with its entry (before the entry has filled), and the stop, target and rest of one trade share an anchor and differ by their reason. A trade has at most one rest sequence (0021 D5), so this is unique.
- **The send suffix `N`** is the number of bars of that instrument from the anchor bar to the bar on whose close the order is sent: 0 for an order sent at its decision close, 1 when it is sent again a bar later, and so on. Every send therefore has its own client id, which brokers that refuse a reused client id (Alpaca, Binance) need: 0021's rest exit, re-sent every bar until flat, goes out as `base.1`, `base.2`, ...; a stop moved or re-placed on bar 3 of its trade goes out as `base.3`. **A second send inside one bar** adds a send count `k` (1 for the second send, 2 for the third): `base.N.k`. 0034's runner needs it when an execution changes the book in mid-bar and a venue that can't amend must cancel and re-place the instrument's stop and target at the new size (0034 §3.5). The first send of a bar has no `k`, so ids of orders sent once per bar are unchanged. `k` is counted per order and per bar by the sender; it isn't reproduced by `backtest(log)` (the model sends once per bar) and doesn't need to be, because matching strips it. A broker-side GTC order that the trader doesn't re-send keeps its first id. Each live intent carries the id for the bar it is reported on (always without `k`). **Matching strips everything from the first dot** (§3.3), and keeps `N` and `k` to say which send filled.
- **The `sync` reason** belongs to no model order: it marks 0034 §3.5's reduce-only resynchronisation order, sent by the runner when an instrument's book has left the model's (it closes the book down to the model's position). Its anchor is the decision time of the step during which the runner found the divergence, with `N = 0` and `k` for any further send in that bar. Since its anchor is a step of the log, `reconcile` enumerates the candidate base ids, one per step and instrument, and matches sync executions without any journal of the runner's.
- **The reason** is the intent's (`entry`, `exit`, `stop`, `target`, `close`, `rebalance`, `liquidation`, `delist`, `rest`), or `sync` (below).
- An id is at most 14 + 1 + 6 + 1 + 3 = 25 characters for any order re-sent fewer than a million times and fewer than a thousand times in one bar, under Binance's 36.
- FNV-1a 64 is the hash Weir already uses for fingerprints (0006 §5.1). With a million orders, the chance of any collision is about 3e-8; the reconciliation refuses a log whose ids collide anyway, naming both orders.
- A program with another fingerprint (new costs, another parameter) gives other ids, so two versions of a strategy on one book never match each other's fills.

The live layer adds the id to every intent (`Intent.id` for portfolios; an `"id"` key in a strategy's intent dicts) and to every expected fill. `weir.reconcile.order_id(fingerprint, t, instrument, reason, n)` and the Rust `weir::order_id` compute it for code that sends orders by other means; a test checks both against each other on random keys.

### 3.3 Matching

Inputs: the strategy (or portfolio), its `live.log`, and the record. Steps, in order:

1. **The expected side:** `backtest(log)`: every model order with its id, the bar it was decided on, its requested quantity, and its fills (quantity, price, cost, impact, reason) from the per-bar columns. For 0021 brokers, `entry_req`, `entry_qty`, `exit_qty` and `impact`; for portfolios, `order`, `fill_*`, `missed`.
2. **The real side:** the record, validated, duplicates and revisions resolved and sorted as in §3.1. Executions are grouped by `order_id` with everything from the first dot stripped; the order's real quantity is their sum and its real price their quantity-weighted average (`vwap_real`), computed in `Fraction` and converted once.
3. **The join on the id.** Each model order gets one **status**:
   - `full`: the model filled it and the real quantity equals the model's filled quantity (to 1e-9 relative, or exactly in lots);
   - `partial`: real quantity below the model's (and above zero);
   - `over`: real quantity above the model's (with 0021, the broker filled more than the cap allowed the model);
   - `real_missed`: the model filled it, the broker didn't (no fill row, or a `cancel`, `reject`, `expire`, whose kind is kept);
   - `model_missed`: the broker filled an order the model didn't fill (a stop the bars never reached, a limit, a lane absent at the open: 0015 D10's `missed`);
   - `both_missed`: neither filled (kept, so fill rates have the right denominator).
   Executions whose id is a `sync` id (§3.2) are **sync**: the runner's corrective orders (0034 §3.5), reported in their own table (`rec.sync`: per instrument, count, quantity, the step that sent them and the position they closed down to), never as `unexpected` and never in the slippage estimates, because no model price exists for them. In the gap (§3.5) they are one-sided fills, in the quantity term. The divergence that caused them is still reported by D9 and W0946.
   Executions whose id matches no model order and no sync id are **unexpected** (W0946). Rows without an id are unexpected unless `match="id_then_nearest"` (D4).
4. **Bars.** A real fill is attributed to the model's fill bar for its order, whatever its own time; `bar_offset` says how many bars later it actually executed (latency for an order at the open, `time − bar open`, is reported in seconds).

### 3.4 Slippage, per order

For a model fill with price `px_m` and side `s` (+1 buy, −1 sell), **`raw` is read from the log**, by the replay matcher's rules (0014 §6, extended for 0021 in its §6), not recovered from `px_m`:

- a fill at the open (a market entry or exit, a reversal's legs, a rest, a rebalance, a liquidation at the next fill): the fill bar's `open`;
- a stop, target or limit: its level, from the previous bar's `stop`, `target` or `entry_limit` column, or the fill bar's `open` when the bar gapped through it (the open beyond the level on the adverse side, `tv_exit_fill`'s gap rule); a 0022 liquidation: its `liq_price` from the previous bar, by the same rule;
- a market-on-close or delisting close: the fill bar's `close`.

Then

```text
m       = s · (px_m − raw)                  # the model's adverse move per unit: adv plus this fill's own impact
a       = s · (vwap_real − raw)             # measured adverse move per unit, price units; > 0 is a cost
a_bps   = 1e4 · a / raw
err     = a − m = s · (vwap_real − px_m)    # the model's error per unit
short   = s · (vwap_real − close_decision)  # implementation shortfall per unit, reported only
```

**A check, not an input:** `m − adv` must equal that fill's impact by 0021's formula (§3.1 there, with the bar's running total `u` replayed in the fill order), and the bar's fills' `|q| · (m − adv)` must sum to the bar's `impact` output (on a tick grid exactly; otherwise to 1e-12 relative). 0021's `impact` output is the whole bar's impact money, so it can't be divided back among two fills of one bar (a reversal's legs, a rest and a market-on-close); reading `raw` from the log avoids needing to. A failure of the check is a Weir bug, raised as an error, as the shadow run treats a parity failure.

For a `model_missed` order the model has no `px_m`; `raw` is the price the model would have used (the level for a stop or limit, the open of the bar the real fill falls in for a market order), and `err` is left empty. `real_missed` orders have no `a`; they are in the fill-rate and gap tables.

### 3.5 The equity gap, exactly

Let the **real-fills account** be the model's starting capital, moved by the real executions and charges, and marked at the same bars' closes as the model's. (It is not the broker's statement equity, which has deposits and other positions; that comparison is a separate check the user can make.) For any bar *t*, with `q_m, p_m, c_m` the model's fills up to *t* and `q_r, p_r, c_r` the real ones (signed quantities, prices, commissions; real quantities attributed to the model's orders as in §3.3, unexpected fills with a model quantity of 0), `C_t` the close, and `f_m, f_r` the financing charged:

```text
E_model − E_real =   Σ q_r · (p_r − p_m)                 price: the same orders, filled at other prices
                   + Σ (c_r − c_m)                       commission
                   + Σ (q_m − q_r) · (C_t − p_m)         quantity: units the model held and the account didn't
                   + Σ (f_r − f_m)                       financing (0022)
```

**Fills on one side only.** An `unexpected` execution and a `model_missed` order's real fill have no model fill: there `q_m = 0` and `p_m` is defined as `p_r`, so their price term is 0 and the whole effect is in the quantity term, `−q_r · (C_t − p_r)`: the account holds units the model doesn't, valued from the price it really paid. A `real_missed` order has `q_r = 0`, so its price term is 0 whatever `p_m`, and its quantity term is `q_m · (C_t − p_m)`. With these definitions every execution and every model fill is in exactly one place, and the identity holds for any `p_m` given to a row with `q_m = 0` (the terms that contain it cancel), so the choice only decides which term shows the effect, not the total.

This is an identity, not an estimate: it follows from `E = −Σ q·p − Σ c − Σ f + (Σ q) · C_t` on both sides. The report computes each term in `Fraction` and checks that they sum to the difference exactly; the prototype checked it on 200 random cases (§7.2). `rec.gap` has the four terms per bar, per instrument and in total, which answers "was it the fills?" with numbers: for the forex bot the price term would have been the spread, and the quantity term zero. A model order the broker never received (`real_missed`) shows in the quantity term at the price of the trade it would have been; that is the opportunity cost of a missed fill, which no `Costs` field can represent and the report states separately.

### 3.6 Against 0021's partial-fill model

With `capacity=` on, each model order has a participation `p = u / W` (0021 §3.1) and a model fill quantity that may be below the request. The report bins orders by the model's participation (0–1%, 1–2%, 2–5%, 5–10%, 10–25%, above) and shows per bin: the model's fill rate (`Σ q_m / Σ requested`), the real fill rate (`Σ q_r / Σ requested`), the share of orders `partial`, `over` and `real_missed`, and the measured adverse move against the model's `adv + k·sqrt(p)·raw`. If real fills are routinely larger than the model's (`over`), the cap is conservative; if smaller, it is optimistic, and the table says at which participation. D7's fit gives a measured `k`. `max_participation` is not estimated: it is the trader's sizing policy (how much of a bar to ask for), not a property of the market, so the report shows the evidence and leaves the number to the user.

### 3.7 Causality and the guarantees

Nothing here reads the future in a way that can reach a decision: the reconciliation runs after the fact, on a finished log, and its only output that can reach a strategy is a `Costs` object a person writes into the code (D8). The live mirror is untouched (D1), so `backtest(live.log) == live` is still checked exactly as today, including in the shadow run. Two reconciliations of the same log and record give the same report bit for bit (sorted input, seeded bootstrap, exact sums).

## 4. API sketch

```python
import weir
from weir.reconcile import reconcile, read_fills, order_id, SimBroker, adapters

live = strat.live(universe=[...])
step = live.update(t, rows)
for inst, ints in step.intents.items():
    for it in ints:
        broker.send(..., client_order_id=it["id"])      # the trader's code; Weir never sends (D11)

# later, from files on this machine only
fills = read_fills("private/fills.csv")                 # validated; ValueError names the line; PrivacyWarning if
                                                        #   the file is in a git work tree and not ignored (D11)
fills = adapters.alpaca_activities("private/alpaca_activities.json", universe=live.universe)   # or an adapter (D13)

rec = reconcile(strat, live.log, fills, tz="America/New_York", buckets="30min")
rec.orders            # one row per model order: status, requested, q_model, q_real, px_model, vwap_real,
                      #   raw, a, a_bps, err, short, latency_s, bar_offset, participation
rec.summary(by="instrument")            # n, fills, mean and median a and a_bps, the 95% interval, fill rate,
rec.summary(by=["time_of_day", "kind"]) #   partial / real_missed / model_missed / over counts
rec.outcomes          # counts by status, and unexpected executions
rec.capacity          # §3.6, with 0021
rec.positions         # model against real position per (bar, instrument), and the first divergence
rec.financing         # D10, with 0022
rec.gap               # §3.5: price, commission, quantity, financing per bar; .total
print(rec.to_markdown())                # redacted by default (D11)

prop = rec.costs(pick="upper", level=0.95, by=None)     # pooled; by="instrument" shows per-instrument
print(prop.table)     # field, current, estimate, interval, proposed
print(prop.provenance)
# measured 2026-12-07..2027-01-29 (36 sessions, 412 fills, book "paper"): slippage 0.0123 per unit,
#   95% upper 0.0149 (estimate + t(35) x session-bootstrap SE, 10000 resamples, seed 0);
#   fills sha256 3f2a…; weir.reconcile 1
costs = prop.costs    # a plain Costs; the user writes it into the strategy (D8)

sim = SimBroker(adverse=0.01, session_sd=0.005, tail="t3", fill_prob=0.97, partial=0.05,
                latency="2s", strip_ids=0.01, unexpected=0.005, seed=7)
fake = sim.fills(strat, live.log)       # a record with known truth, for tests and dry runs (D14)
```

- **`reconcile(strategy, log, fills, *, tz=None, buckets="30min", match="id", book=None, level=0.95, seed=0)`**: `tz` defaults to the instrument's calendar's zone where 0003's calendars know it, else UTC. It warns W0946 once for unexpected fills or diverged positions.
- **`Reconciliation.costs(pick="upper" | "estimate", level=0.95, by=None, min_sessions=20, min_fills=30, force=False)`**: returns `ProposedCosts(costs, table, provenance, estimates)`; refuses (W0945) under the minimums unless `force=True`.
- **Portfolios:** the same calls on a `@portfolio`; orders are rebalance, liquidation and delist fills (0015 §13), and time of day is the open of the fill row.
- **The shadow run is not changed.** A future paper-account run of the bull flag would be a new script in its own folder that imports the study read-only (as 0021 §7 does), so the pre-registered fingerprint and `weir/research.py`'s hash stay as they are. Nothing of this design goes into `weir/research.py`.

## 5. Implementation plan

- **`python/weir/reconcile.py`** (new; not `research.py`): the record reader and validator (`Fraction` parsing, de-duplication, revisions), `order_id`, the expected side from `backtest(log)` (reading the per-bar columns as `orders.fills` and `PortfolioStep` already do), matching (§3.3), the per-order table (§3.4), the summaries and the session bootstrap (numpy, seeded `default_rng`), the gap (§3.5) in `Fraction`, the capacity and financing tables, `costs()` and `ProposedCosts`, `to_markdown`, `SimBroker`, and the two warnings in `diagnostics.py`'s registry (W0945, W0946) with `weir explain` texts. Imports nothing that opens a socket.
- **`python/weir/reconcile_adapters.py`** (new, phase 3): one function per broker export (D13).
- **`python/weir/live.py` and `orders.py`:** the id on intents and expected fills (a derived field, computed from the program's fingerprint, the anchor, the instrument, the reason and the bars since the anchor; for brackets and rests, the open trade's entry decision time, which the live layer tracks per instrument next to the open trade). No change to any engine column.
- **Rust:** `weir::order_id(fingerprint: u64, t_us: i64, instrument: &str, reason: &str, n: u32, out: &mut [u8; 21]) -> usize` (the length written) in the public crate, beside `Program::fingerprint`; `docs/rust.md` documents it. Not a kernel, no IR, no snapshot.
- **Docs:** a user-guide page on reconciling a paper or live account, with the privacy rules of D11.

## 6. Testing

All on simulated or synthetic fills (D14). No credentials, no network.

- **Identity:** `SimBroker` with every effect off (fills exactly at the model's prices and quantities, ids intact) gives every order `full`, every `err` exactly 0, every gap term exactly 0, and a proposed `Costs` equal to the strategy's, on random strategies, sleeves and portfolios from the existing generators (0014 phase 3, 0004 phase 5, 0015 §8), with and without 0021 and 0022.
- **Recovery:** with a planted adverse move (constant, per instrument, by time of day, a session effect, `t₃` noise), the estimates recover it; per-instrument and per-bucket means land within their intervals at the nominal rate.
- **Calibration:** over 1,500 seeds per setting (20, 40 and 80 sessions), the one-sided 95% bound of D7 (session bootstrap, `t` quantile) must cover the planted mean within three standard errors of 0.95, i.e. `|coverage − 0.95| ≤ 3 · sqrt(0.95 · 0.05 / 1500) = 0.017`, the band 0017 §17 uses for its own coverage checks, so the test fails by chance about 3 times in 1,000 runs, not on every other run. §7.2's 0.941–0.954 sit inside it. The same check run on an i.i.d. bootstrap, planted as a bug, must fail at every setting (§7.2: 0.887–0.901, at least five standard errors under the band's floor of 0.933). The plain percentile bound (0.939 at 20 sessions) is too close to the band to be told apart reliably, so it is not a planted bug; D7's choice of the `t` bound rests on §7.2's measurement instead.
- **Raw prices:** on every model fill of the random corpus, `raw` read from the log satisfies §3.4's check (each fill's `m − adv` equals 0021's formula with the bar's `u` replayed, and the bar's fills sum to its `impact` output), with hand cases for a reversal sharing a bar's budget (0021 §3.2's third example), a rest and a market-on-close on one bar, a stop gapped through at the open, and a 0022 liquidation.
- **Impact:** with 0021 and a planted `k`, the fit `a = s₀ + k · raw · sqrt(p)` recovers `k` and `s₀` (in price units) within their intervals, on prices spread over a decade (the bull flag's $2–$20); the capacity table's real fill rate equals the planted fill probability per participation bin.
- **Outcomes and matching:** planted partials, misses (each outcome kind), model-missed stops, unexpected manual trades, ids stripped (unexpected by default, matched by the fallback with `id_then_nearest`, in their own column), replacement suffixes, duplicates, revisions, rows shuffled and executions split into pieces: every count equals the planted count, and the report is the same bit for bit whatever the row order.
- **The gap identity:** on every random case, the four terms sum to `E_model − E_real` exactly in `Fraction`, per bar and in total; the real-fills account recomputed independently from the record.
- **Order ids:** the Python and Rust functions agree on 10,000 random keys; `backtest(live.log)` reproduces every live intent's id; no two sends in the corpus share a full id (a rest re-sent for five bars gets `.1` to `.5`, a trailed stop a new suffix on each bar it is re-sent); a stop's base id is computable on the entry's decision bar, before the entry fills; the stop, target and rest of one trade share an anchor and differ by reason; a planted collision of base ids is refused naming both orders; a stop cancelled and re-placed twice inside one bar after partial fills (`base.N`, `base.N.1`, `base.N.2`, as 0034's simulated exchange produces them) matches one order with three sends; a `sync` execution is matched as `sync`, kept out of `unexpected` and out of the slippage estimates, and counted in the quantity term of the gap.
- **The record's order:** a duplicate dropped, a revision applied, a revision with the same time as its original, two revisions of one row (the later line wins), a conflicting row refused with both line numbers, and the same rows shuffled giving the same report bit for bit.
- **Negative estimates:** a planted price improvement gives a negative measured mean, reported as such, and a proposal floored at 0 with "floored" in the table and provenance.
- **Feedback:** `costs()` refuses under the minimums (W0945) and accepts with `force=True`, saying so in the provenance; a proposal on a tick grid is whole ticks, rounded up; nothing in the strategy, its fingerprint or any file changes until the user builds a new strategy with the proposal, and then the fingerprint changes. A round trip: backtest with the proposed costs, simulate with the planted truth, reconcile again: the mean `err` is within its interval of 0 (slightly negative with `pick="upper"`, by design).
- **Privacy:** the reconcile module runs with `socket.socket` patched to raise, on every test; the record has no account column and adapters drop the account fields of their synthetic exports (asserted on the output's columns and on its bytes); a created directory has its `.gitignore`; `to_markdown()` contains no money amount or quantity by default.
- **Validation of the record:** each malformed case of §3.1 is refused with its line number.
- **Adapters:** each on a synthetic export written from the broker's documented schema, round-tripped to the record.
- **Planted bugs,** each caught and then reverted: the sign of `a` not flipped for sells; slippage measured against the decision close instead of `raw`; an unweighted mean of executions instead of the VWAP; the bootstrap resampling fills instead of sessions; time of day in UTC instead of the exchange's zone; partial executions after the first dropped; duplicates counted twice; suffixes not stripped from the first dot (a `.N.k` id read as unexpected); a `sync` execution reported as `unexpected`; unexpected fills dropped silently (no W0946); `model_missed` folded into `real_missed`; the gap's quantity term at the close instead of `C_t − p_m`; `raw` recovered as `px_m − s · (adv + impact/|q|)` from the bar's `impact` output (wrong on two-fill bars: the reversal hand case); the impact fit's intercept taken as a fraction of the price (the price-spread recovery test); a rest re-sent with its previous suffix (the unique-send check); a stop anchored to the entry's fill time (the decision-bar computability check); a revision ordered by time instead of line (the same-time revision case); a negative bound proposed as is (the price-improvement case); a proposal rounded down to ticks; the proposal written back into the strategy object.

## 7. Evidence

### 7.1 How the bull-flag shadow run records parity today

Read, not changed. `shadow.py` sends each session's bars through `strategy.live(universe=...)`, one `update` per timestamp, keeps every broker column and the account, assembles the trades from `expected_fills`, and requires `backtest(live.log)` to equal them bit for bit (`check_backtest_of_log`; exit 2 if not). Its ledger (`ledger.csv`, `days.csv`, `control.csv`) is append-only, revisions are rows with a reason, every day carries the pre-registered rules' fingerprint and the engine's provenance (Weir's version, hashes of the engine library and `weir/research.py`), and it is pushed to a data branch. This design keeps that discipline for the record (append-only, revisions as rows, a hash of the record in every provenance line, determinism) and departs from it in one place: real fills are account data, so they stay local (D11). The shadow run has no broker, so it has nothing to reconcile; its parity check is the layer below this one, and D1 keeps it valid.

### 7.2 A throwaway prototype (not committed)

A 60-line numpy script, run for this document:

- **Coverage of the cost interval.** Simulated fills with a true mean adverse move of 0.010 per unit, a session effect (standard deviation 0.006), `t₃` noise (scale 0.01) and lognormal sizes, 10 fills per session; **1,500 repetitions per row** (standard error about 0.006), 1,000 bootstrap resamples each. How often the one-sided 95% upper bound of the quantity-weighted mean covered the true value:

  | Sessions | i.i.d. bootstrap, percentile | Session bootstrap, percentile | Session bootstrap, `t(S−1)` · SE (D7) | D7's bound minus the estimate (median) |
  |---:|---:|---:|---:|---:|
  | 10 | 0.889 | 0.923 | 0.941 | 0.0047 |
  | 20 | 0.887 | 0.939 | 0.944 | 0.0033 |
  | 40 | 0.899 | 0.943 | 0.948 | 0.0024 |
  | 80 | 0.901 | 0.948 | 0.954 | 0.0017 |

  The first version of this document reported 0.953 and 0.957 for the session bootstrap at 20 and 40 sessions from 300 repetitions; that was within its noise (a standard error of 0.013), and a review's rerun at 1,500 repetitions (0.93–0.94 at 20 sessions, 0.93–0.95 at 40) matches this table. So the plain percentile bound **does not** reach its nominal rate at 20 sessions; it approaches it slowly. The Student quantile on the bootstrap's standard error is a small-sample correction that holds it within one standard error of 0.95 from 10 sessions on, so D7 uses it. (A `sqrt(S/(S−1))` inflation of the percentile bound was also tried: 0.931, 0.941, 0.944, 0.949, not enough at 10–20 sessions.) The i.i.d. bootstrap stays near 0.89–0.90 whatever the number of sessions, because it ignores that a day's fills move together, which is D7's reason for blocks. D8's minimum of 20 sessions is kept for the estimate's precision rather than the coverage: at 20 sessions the bound is already a third of the true cost above the estimate here, and below that it is half. That margin is the honest price of feeding back a conservative number, and it shrinks as sessions accumulate.
- **The gap identity** of §3.5, in `Fraction`, on 200 random sets of model and real fills (misses, halved partials, prices and commissions that differ): exact every time.

No real fills were used, and none exist in the repository.

## 8. Phases

Each phase is a PR that leaves main green.

1. **The record and the report:** `weir/reconcile.py` with the reader and validator, `order_id` (Python), the id on live intents and expected fills, matching and outcomes, the per-order table, summaries with session-bootstrap intervals, positions, the gap, `to_markdown`, `SimBroker`, W0946; the identity, recovery, calibration, outcome, gap, privacy and planted-bug tests on strategies, sleeves and portfolios.
2. **Feeding back:** `costs()`, `ProposedCosts`, provenance, W0945, the minimums, ticks rounded up, the round-trip test. With 0021 built: the capacity table and the `k` fit; before it, the table has the cap columns empty.
3. **Brokers and financing:** the adapters for exported files (Alpaca, OANDA, Binance, IBKR Flex) on synthetic exports; with 0022 built, the financing rows reconciled against its outputs.
4. **Rust:** `weir::order_id`, its agreement test, `docs/rust.md`.
5. **Validation on a paper account,** on the owner's machine (credentials stay there): a new case-study folder that runs a frozen strategy on a paper account, **an OANDA practice account first** (the forex rule the README describes), **then Alpaca's paper account** for the bull flag's universe, the same order as 0034 D14's reference connectors; it runs through 0034's runner where that is built, or records the fills through an adapter otherwise, and publishes only the redacted report and the proposed `Costs` with their provenance. It imports the bull-flag study read-only; `case-studies/bull-flag/` and `weir/research.py` don't change.

## 9. Allocations

- **Warnings:** **W0945**, too few sessions or fills to estimate a cost (the estimate is refused unless forced, and the provenance says so); **W0946**, the account isn't trading the model: real executions that match no model order, or a real position that differs from the model's (D4, D9). Both once per reconciliation, with the count and the first time. **W0946 is also raised live, by 0034's runner, with the same meaning and the same text:** when an instrument's book leaves sync with the model or an execution arrives that matches no order (0034 §3.5), once per session with the count and the first case. One condition keeps one code whether it is seen during the run or in the report afterwards; 0034 has dropped the W0949 it first proposed for this. The registry entry in `diagnostics.py` and its `weir explain` text are written once, for both callers.
- **IR:** none (D12). If a follow-up needs a new op, it is "the next free version after 18", assigned by the coordinator at build time.
- **Exit reasons, outputs, snapshot fields:** none.

## 10. Out of scope

- **Sending orders, or any broker connectivity** (0014 D2): Weir computes the id; the trader's code sends.
- **Correcting real positions** that diverged from the model (D9): the execution layer's job; the report says how much and since when.
- **A proportional slippage field** (`Costs(slippage_pct=)`): when the adverse move scales with price across a universe (the bull flag's $2–$20 stocks), a constant per unit misfits. The report shows both fits (per unit and in bps) and says which explains the fills better; adding the field is an engine change (a new param on the broker and portfolio, and an IR version) for its own design.
- **Per-instrument or per-hour `Costs` in the engine:** `Costs` is one per strategy; the report gives per-instrument and per-hour estimates for the user to act on (a series cost field would be like 0021's `k` as a series, a later design).
- **Currency conversion** of commissions and charges paid in another currency (BNB fees): counted and left out of money totals.
- **Mark-price and venue-liquidation reconciliation** beyond the fills and charges (0022 §6 lists what to compare by hand).
- **Real-time reconciliation during a session:** the report runs on a finished log and a record; a streaming version can be built on the same functions later.
- **Estimating `max_participation`:** a sizing policy, not a measurement (§3.6).

## 11. Questions for the owner

Each has a recommendation; the owner's answer replaces it where it differs.

1. **D1: should the live model ever follow the real fills?** A partial fill leaves the real position below the model's, and the model keeps trading as if it had filled. *Recommendation: no.* Keep the paper mirror pure so `backtest(live.log) == live` stays checkable; report the divergence (W0946) and leave correcting it to the trader. A model that follows real fills would be a different product, an execution layer, for its own design.
2. **D3: is a client id with a send suffix acceptable on the owner's brokers?** It needs the trader's sending code to pass `intent["id"]` as the client order id, and every re-send to use that bar's id. *Recommendation: yes*, with the matcher by rule (`id_then_nearest`) only as an opt-in fallback for brokers or manual workflows that can't carry it. If one of the owner's brokers truncates or rewrites client ids (Topstep's platforms were not checked), say which, and its adapter maps them back.
3. **D8: which bound should the proposal use by default, and how many sessions are enough?** *Recommendation:* the one-sided 95% upper bound (conservative: a backtest that is too expensive is the safe error), at least 20 sessions and 30 fills, negative estimates floored at 0. The alternatives are the point estimate (half the proposals too cheap) or a lower level such as 80% (closer to the estimate, less safe). The owner may also prefer that a proposal never *lowers* an existing cost without `allow_lower=True`; this design doesn't add that, because the bound is already conservative, but it is a one-line rule if wanted.
4. **D11 and D13: privacy and brokers.** *Recommendations:* no network and no credentials in `weir-signals` (connector packages hold keys under 0034 D12), adapters from exported files only, redacted reports by default, and `read_fills` warning (not refusing) when the record sits in an unignored git work tree. Two choices for the owner: should that warning be a refusal by default (`strict_private=True` as the default)? And which brokers' adapters come first? The proposal is Alpaca, OANDA, Binance and IBKR Flex; Topstep/Tradovate could replace IBKR if that is where the futures fills are.
5. **Phase 5: which paper account validates it?** It needs the owner's machine and credentials, which stay there. *Recommendation:* an OANDA practice account running the forex rule the README describes, because its gap (spread and close fills) is known and the reconciliation should find it again (the price term of §3.5 at about the spread); then the bull flag on an Alpaca paper account in a new folder, never touching `case-studies/bull-flag/`. Paper fills understate real slippage, so phase 5 validates the machinery, not the costs; real-money fills would be the owner's decision and stay on the owner's machine.
