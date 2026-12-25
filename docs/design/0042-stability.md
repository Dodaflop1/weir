# Design: the path to 1.0 — a frozen API and a compatibility promise (LUC-99)

Status: **Approved** (22 December 2026): the owner accepted all six recommended answers (D5, D9, D10, D11, D15, D16), and with them the technical choices, D1–D16. Proposed in LUC-99 the same day, from `main` at `dee3b98`. **Built since, from the list in §5:** items 1 (one duration parser), 2 and 3 (the Rust and C clean-up), 4 (what is public in Python), 5 (the public API's records, `tests/api/`, and the workflow that compares the code with them), 6 (release fixtures, `tests/release/`, starting with 0.8.1's), 7 (tests on the oldest supported versions), 8 (the promise as a docs page, [Upgrading Weir](../explanation/compatibility.md)) and 9 (paper trading, phase 1); and, from item 11, paper trading's phase 2. They ship with 0.9.0 (item 10), which starts the trial (D16): at least eight weeks from its release, and until the shadow run ends. The rest of this document describes 22 December 2026, before they were built. It takes up the three "decide before 1.0" items of the [0.8.0 audit](../audit-0.8.md) and extends the version policy of [0006](0006-rust-api.md) §5.2. New codes, IR versions and method names here are placeholders until they are built.

## Plain-language summary

**What 1.0 means.** Until now, any new version of Weir could change how things are written or what a strategy computes. 1.0 is a promise that this stops: a strategy that works on 1.0 keeps working, with the same results, on every later 1.x. This document writes the promise down, checks how far Weir is from being able to make it, and lists the work in order.

**Where Weir stands.** The engine is ready: everything the plan asked for is built and released. The habit of not breaking saved strategies is already strong. Four things are missing: the written promise with tests that hold us to it, a paper-trading runner, a published docs site, and a trial release (0.9) that people have used for a while without a problem. The live shadow run is at 11 of 60 sessions, with every session matching its backtest exactly; it ends on 4 March 2027 at the earliest.

**What the owner decided** (the rest is technical, in §3):

1. **A calculation bug is found after 1.0 (D9).** A saved strategy, meaning a program file exported for Rust or C, keeps its old answer and can report that it's affected. Python can't load those files: a strategy run from its Python source is compiled again, so it gets the corrected answer after an update. Live state saved before the fix is then refused, with the reason, so a live run can't silently carry on with different numbers.
2. **Something is renamed or replaced (D10).** The old way keeps working, with a warning, until 2.0.
3. **An update may warn, but may it refuse (D11)?** New warnings may appear in any 1.x feature release. A strategy that used to compile is refused only if it was looking into the future.
4. **Futures (D5).** Futures ship in 1.0 marked "provisional": their commands may still change, saved futures strategies may not.
5. **Paper trading (D15).** 1.0 waits for the first two steps of the paper-trading design, and not for a real broker.
6. **The trial release (D16).** 0.9 runs for at least eight weeks and until the shadow run ends. A wrong result or a breaking change restarts the eight weeks.

## 1. The bar, checked against the repository

| # | The bar in LUC-99 | Today | Verdict |
|---|---|---|---|
| 1 | The engine's scope is settled: indicators, capacity, margin, events, adjusted prices, built and released | Indicators ([0019](0019-indicators.md)), capacity ([0021](0021-capacity.md)) and margin ([0022](0022-margin.md)) shipped in 0.7.0. Events ([0023](0023-events.md)) finished, and adjusted prices ([0020](0020-adjusted-prices.md)) shipped, in 0.8.0. Both engines run all of them (`CHANGELOG.md`). | **Met** |
| 2 | A written promise for Python, Rust, C, saved programs and snapshots | The rule for saved programs exists (0006 §5.2, `docs/rust.md` "Versions") and is tested (§4). Nothing is written for the Python API, the Rust API, the C header or snapshots, and nothing in the code marks a name as deprecated. | **Part met** |
| 3a | The shadow run has finished with full parity | 11 of 60 sessions on 21 December 2026. `live_equals_backtest` is `True` on all 11, on Weir 0.5.0 to 0.8.1 (`days.csv` on the `bull-flag-shadow-ledger` branch). Session 60 is 4 March 2027, counting NYSE sessions from 7 December. It replays each day after the close; it doesn't run during the session (`case-studies/bull-flag/README.md`). | **In progress** |
| 3b | Paper trading exists | [0034](0034-paper-trading-and-connectors.md) is approved; none of its six phases is built. | **Missing** |
| 4 | Documentation a new user can learn from | A five-page tutorial, guides, a generated reference and one page per diagnostic code, with examples run in CI ([0035](0035-docs-site.md), phases 1 and 2). The site is built as a CI artifact and not published (its phase 4). No page states the promise, and no outside user is recorded as having tried the tutorial. | **Part met** |
| 5 | A 0.9 that goes a full cycle cleanly | Not started. Eight releases went out between 5 and 19 December 2026, so "a cycle" needs a length (D16). 0.8.1 was tagged on 22 December. | **Missing** |

The owner's replacement for a paid code review: the audit is done, and so are the free checks (LUC-122: the `audit`, `coverage`, `mutation` and `memory` workflows). The public request for review has not been made. The re-tested strategies (LUC-102) are in the backlog; eight case studies already exist in `case-studies/`.

**The "not needed for 1.0" list, corrected.** Whatever ships before 1.0 falls under the promise, needed or not.

| Item | LUC-99 said | Today |
|---|---|---|
| Futures rolls | not needed | **Shipped in 0.8.0**, phases 1 to 3 of six ([0038](0038-futures-rolls.md)). Covered by D5. |
| Machine-learning labels | not needed | Phase 2, the scores, shipped in 0.8.0. The labels are not built ([0030](0030-labels.md)). Still not needed. |
| Options | not needed | The guide to option-derived signals shipped in 0.8.0. Trading options is after 1.0 ([0041](0041-options-scope.md)). Still not needed. |
| The JIT | not needed | Decided against ([0001](0001-jit.md)). Off the list; the README's roadmap still shows it under "Later". |
| pandas linter, Pine importer | not needed | Approved, not built ([0029](0029-pandas-lint.md), [0033](0033-pine-import.md)). Still not needed. |

The other approved, unbuilt work can also arrive in 1.x, because each piece only adds: cross-sectional research (0024), later phases of fragility (0026), holdout and ledger (0027), calendar checks (0028), fill reconciliation (0031), chunked input (0032), and sizing, trade state and pyramiding (0036, phases 3 to 5).

**One loose end.** On 19 December one macOS job failed a compatibility digest that passed before and after, and could not be reproduced (LUC-157, PR #191). The test now prints which field moved. If it recurs during 0.9 it counts as a correctness bug until it is explained.

## 2. The promise

This is the text to publish as a docs page (§5, item 8).

> **From 1.0, for every 1.x release:**
>
> 1. **Saved programs.** A program saved by any 1.x release loads in every later 1.x release and gives the same outputs, bit for bit. So does every file saved by a release before 1.0 that 1.0 reads (IR 1 to 26 today).
> 2. **Snapshots.** Live state saved by 0.9 or any 1.x release restores in every later 1.x release, with the same saved program or the same source, and continues bit for bit.
> 3. **Python, Rust and C.** Code that uses only the public API (§3, D1 to D4) keeps working. Things are added, not removed or renamed. Parts marked provisional (futures, D5) may change in a feature release.
> 4. **Versions.** 1.x.y fixes bugs. 1.x adds features. Only 2.0 may remove anything from the public API.
>
> **Limits.** "Bit for bit" means the same inputs on the same machine. It also holds between machines, except for programs that use `log`, `exp` or a power: those call the operating system's maths library, which may differ in the last digit. The promise runs forward only: an older Weir refuses a newer file and says to upgrade. A feature release may refuse source that sees the future (D11), and may stop supporting an old Python or Rust (D12, D13). The exceptions for bugs are in D9.

**One more limit, accepted by the owner on 22 December 2026.** Live state restored on the same Python source is refused if `exchange_calendars` was upgraded and the exchange's calendar changed: the calendar is part of the program. A saved program carries its calendar, so it isn't affected.

The maths-library limit is a fact of the code: the Linux library imports `exp`, `log` and `pow` from the system (`engine/src/kernels.rs:177`, `:180`, `:196`), and the README already makes the same exception between the two engines.

**It mostly holds already.** As a one-off check for this document, I saved a signal and a strategy, and took their snapshots, with the published 0.4.0, 0.5.0, 0.6.0, 0.7.0 and 0.8.0. On `main`, both compile to the same text, give the same outputs, and restore every snapshot, on both engines. The known break is 0.6.0's snapshots of programs with calendar fields, refused on purpose since 0.7.0 (`tests/test_snapshots_v060.py`).

## 3. Decisions

The approved option is first. **Owner** marks the six in the summary.

| # | Question | Decision | Alternative, and what it would cost |
|---|---|---|---|
| D1 | What is public in Python? | **An explicit list (Appendix A):** the 155 names in `weir.__all__`; the named functions of seven submodules; the attributes of the objects they return, minus a list of internals; the column names of result tables and the keys of `stats()`; and the `weir` command. Everything else is private, including warning and error wording, `repr`, `explain()`'s text and pickles. `weir.__all__` alone isn't enough: `weir.futures`, `weir.account_rules` and `weir.calendars.restamp_daily` are documented but aren't in it. Tables may gain columns, so select them by name. | **Everything importable is public:** the audit's splits, and any internal clean-up, would wait for 2.0. **Only `__all__`:** documented futures and prop-firm code could break without breaking the promise. |
| D2 | Are module paths below `weir` public? (audit C7) | **No, except the seven in Appendix A.** Use `from weir import X`. When the audit's splits are built, each old module keeps re-exporting what moved until 1.0, then need not. `case-studies/crypto-universe/study.py:87` reads `weir.orders.BROKER_OUTPUTS`; it should list the columns it compares. `python/weir/research.py` stays byte for byte as it is until the shadow run stops. | **Public:** every facade stays until 2.0, and `engine_py`'s 7,629 lines of internals become a contract. |
| D3 | What is public in Rust? | **What `weir_signals` exports and `cargo doc` shows (Appendix B).** The `#[doc(hidden)]` items (12 today) are private to `weir-capi`. Before 0.9, mark `RollReason` and the structs the crate returns (`Overflows`, `PanelOverflows`, `ChainRun`, `Roll`, `EventPush`, `TakenEvent`) `#[non_exhaustive]`, as the error enums already are. Structs the caller fills in (`EventColumns`, `ChainBars`, `ChainOpenInterest`) stay as they are, so they can't gain a field in 1.x. | **Leave them open:** adding one field or roll reason would need 2.0. |
| D4 | What is public in C? | **The 82 functions of `weir.h` minus 13 (Appendix C)** that exist for Weir's own Python package. Those move to a section marked private. For the rest, signatures, struct layouts and constant values never change in 1.x, so a compiled C program runs against a newer library. New data gets a new function or struct. Add `weir_version()`: today a C program can't ask which library it loaded. | **Promise source only:** C users recompile at each upgrade. It buys little, since the layouts would rarely change anyway. |
| D5 | **Owner.** Are futures under the full promise? | **Provisional at 1.0.** `weir.futures`, `futures=` and the chain functions in Rust and C may change in a 1.x feature release, with a changelog entry. Saved futures programs, their outputs and snapshots are fully covered. The label goes when 0038's remaining phases are done. Futures are the newest large feature (0.8.0), three of six phases are unbuilt, there is no real per-contract data to test them on (0038 D9: none is to be bought for now), and the API fixes array lengths (`STAGE_COLUMNS: [&str; 13]`, `chain_row() -> &[f64; 13]`) that later phases may outgrow. | **Full promise:** a design mistake found on real data stays until 2.0. **Take futures out:** breaks 0.8.0's users for no gain. |
| D6 | How long do old program files load? | **Every IR version that 1.0 reads (1 to 26 today, none skipped) loads in all of 1.x.** 2.0 may drop one only if it ships a converter. This closes a gap in today's rule, which also lets a change of output bits "raise the minimum version", so that old files stop loading (0006 §5.2, `docs/rust.md`). In 1.x only the other branch is allowed: a new op name. | **Drop versions after a year or two:** less old code to keep, but a strategy left running would stop at an upgrade. The old versions cost little: they share one parser and are tested. |
| D7 | How long do snapshots load? | **All of 1.x, from 0.9 on.** The reader accepts only format version 1 today (`engine/src/snapshot.rs`). If the format must change, the engine writes the new version and still reads the old. | **Snapshots for one minor release only:** simpler, but live users must replay their history when they skip a release. |
| D8 | Must the same *source* keep its fingerprint? | **Yes, unless D9 applies.** Python can't load a saved program, so a Python user restores a snapshot onto recompiled source. The snapshot is tied to the compiled text, so any change to how the compiler writes an existing program would refuse it. The compatibility fixtures already hold this for features added so far. | **Cover saved files only:** the compiler could be improved freely, but any upgrade could force every live Python user to warm up again. |
| D9 | **Owner.** A correctness bug changes outputs. What happens? | **Saved programs keep their old outputs; recompiled source gets the fix.** The fix is a new op, in a feature release, listed in the changelog with who is affected. A saved program with the old op reports it when asked (a new `Program::advisories()`, printed by `weir-run`, built the first time it's needed). A snapshot from before the fix is refused on recompiled source, with the reason. 0.5.0 did this for delistings (LUC-64). `weir.ta` keeps its stricter rule: a wrong definition keeps its output and warns W0920. **Exceptions, fixed in place in a bug-fix release:** a crash or hang, live differing from the backtest, or Rust differing from Python. There "the same outputs" has no single meaning, so the side that departs from the documented behaviour is corrected. | **Fix everywhere at once:** a live strategy's trades could change on an upgrade with nobody choosing it, and the promise would be untrue. The decision costs keeping the wrong code until 2.0. |
| D10 | **Owner.** How long does a deprecated name work? | **Until 2.0.** It keeps working and warns from a feature release on: a `WeirWarning` with a code in Python (Python hides its own `DeprecationWarning` by default), `#[deprecated]` in Rust, a comment in C. The warning names the replacement. | **Remove after two feature releases, as some libraries do:** less to maintain, but code written for 1.0 breaks inside 1.x. |
| D11 | **Owner.** May a feature release bring new warnings and errors? | **Warnings: yes, in 1.x, never in 1.x.y.** **Errors on code that compiled before: only for a lookahead hole**, since a result that saw the future is worthless; anything else wrong gets a warning in 1.x and an error in 2.0. Saved programs are never re-checked. A code never changes meaning and is never reused; retired codes keep their page, as W0502 to W0504 do. A warning may become narrower or be dropped. The docs say that `-W error` turns new warnings into failures. | **No new errors at all:** a strategy found to be cheating keeps running with a warning people may ignore. **Errors whenever we find a mistake:** 0.8.0 did this twice (midnight `known_at`, positional `ewm`); after 1.0 it would break working code. |
| D12 | Rust versions | **1.66 today** (`engine/Cargo.toml`, tested on the packaged crate). It may rise in a feature release, never in a bug-fix one, to a version at least a year old. That is not counted as a breaking change: someone on an older Rust stays on the last release that supports it. Building Weir from the source distribution needs Cargo 1.78 or newer, because `Cargo.lock` is format v4 (`crates.yml`); the README should say so. | **Fixed for all of 1.x:** helps few users, and no standard-library feature newer than 2022 could be used for years. |
| D13 | Python, numpy and pandas versions | **Python 3.11 and newer today.** A version is dropped in a feature release after its own upstream support has ended (October 2027 for 3.11), announced one feature release before. numpy and pandas minimums follow the same rule. **Each stated minimum is tested:** CI runs 3.11, 3.13 and 3.14, not 3.12, and always the newest numpy and pandas, though `pyproject.toml` promises numpy 1.24 and pandas 2.0. I ran the suite once on those (Python 3.11, numpy 1.24.4, pandas 2.0.3): 2,467 tests passed, 25 failed and one file couldn't load. The failures I traced were in tests, examples and a case study that use newer pandas features, not in the package; the rest need tracing. Fix them or raise the minimums before 0.9. | **Never drop in 1.x:** new numpy and pandas releases stop supporting old Pythons, so the wheels would have to straddle both. |
| D14 | Which duration strings are accepted? (audit C13) | **One parser for every argument.** It takes one or more `<number><unit>` parts (`"5min"`, `"1.5h"`, `"1h30min"`, `"1D"`, `"1W"`) with units us, ms, s, min, h, d and w in either case, or a `timedelta`, as long as the result is whole microseconds. It refuses bare numbers, `"1m"` (minute or month?), `"2 days"`, `"1hour"` and `"08:00:00"`. `timeframe()`'s `"1D"`, `"1W"` and `"month"` keep meaning calendar periods. Do it before 0.9: accepting more later is safe, accepting less is not. | **Accept all that pandas does:** Weir's promise would then depend on another project's parser. **Leave three rules:** `"1h30min"` stays valid in `@strategy(bar=)` and an error in `timeframe()`. |
| D15 | **Owner.** How much paper trading does 1.0 need? | **Phases 1 and 2 of 0034:** the runner on replayed bars, then restarts and live feeds. They exercise what the shadow run can't: a process that runs during the session and survives being stopped. Limits, connectors and a real broker account can come in 1.x. | **None:** 1.0 comes sooner, but nobody has run a live loop in real time. **All six phases:** 1.0 waits for a broker account and work that adds nothing to the promise. |
| D16 | **Owner.** What is "a full cycle" for 0.9? | **At least eight weeks from 0.9.0, and until the shadow run has stopped with full parity.** 0.9 is a normal release, because pip doesn't offer pre-releases by default. A breaking change, or a bug that gives a wrong result, means 0.9.1 and a new eight weeks; a crash, a docs fix or a slow path doesn't. The public request for review goes out with 0.9.0. Eight weeks is a judgement: long enough for someone to find it, try it and run a strategy on it for a few weeks. | **Two weeks, the pace so far:** too short for anyone outside to try it. **No restart:** a fix in the last week would ship untested. |

**One exception to D9, before 1.0 (LUC-173).** At a rebalance on a negative close, both engines turned a long target into a short and got the cost of closing wrong. D9 would have kept those results for saved programs. The owner approved fixing it in place on 22 December 2026, saved programs included. Keeping it would have needed a mark in every newly compiled portfolio, which changes their fingerprints, so every live portfolio would have had to replay its history. No fingerprint changed, and portfolios whose closes stay above 0 keep every bit, unless a close is so small that a size overflows. Two golden files with negative closes, `v9_portfolio_lots.panel-golden` and `v11_portfolio_ticks.panel-golden`, had their expected outputs updated from the first affected row on, and say so in their headers. The rule is in [0015](0015-portfolio-broker.md) §12, "Zero and negative prices".

**A second exception, before 1.0 (LUC-175).** At a negative price, both engines let percent commission, capacity impact, a short's borrow and the liquidation fee pay the account, flipped `funding_pct`, charged a portfolio's borrow on longs instead of shorts, and often didn't liquidate a long. The owner approved correcting this in place too, on 22 December 2026, for the same reasons. No fingerprint changed, and results where every price and every fill is above 0 keep every bit (a fill can be below 0 when the price isn't, if the slippage is larger than the price). The expected outputs of the same two golden files were updated again: `v9_portfolio_lots.panel-golden` from row 13, `v11_portfolio_ticks.panel-golden` from row 31. The rules are in [0022](0022-margin.md) ("Costs, margin and liquidation at a negative price") and [0015](0015-portfolio-broker.md) §12.

**A third exception, before 1.0.** Where a futures contract rolls on a row whose new contract has an open but lacks a high, low or close, both engines wrote `entry_stop`, `rule_level` and `liq_price` on that row as they were in the old contract, so a live stop order could be placed at the wrong price. The owner approved correcting this in place on 23 December 2026, saved programs included, for the same reasons. The columns now hold the levels in force after the roll; at a roll with no factor, a waiting entry's level stays as it is, as on complete rows. The same went for `best_price` and `stop_floor`. When a contract expired on a row without all its prices, with or without a next contract, these columns still showed a level for the position closed there; they are now blank. No fingerprint changed, and no fill, trade, cash or equity changes; only those five columns do, and only on rows without all their prices where a contract rolls or expires. No golden file has one. In the same change the Python engine stopped writing a second exit over other columns, on a roll's bar where a broker with one exit slot closes two positions. It now matches the Rust engine, which D9 already allows. A column for that second exit is left for later.

**A fourth exception, before 1.0 (LUC-177).** Two faults near and below a price of 0. `Margin.per_contract` used 50% of the contract's value as the maintenance where its maintenance dollars are at least what the contract is worth, at positive prices too; and `from_entry` put a stop on the profitable side of a position opened below 0, which closed it on the next bar. The owner approved correcting both in place on 23 December 2026, saved programs included. A mark would have changed the fingerprint of every strategy that uses either, for prices most of them never see. No fingerprint changed. Results change only from the first bar where a per-contract margin warned W0916, or from the first position opened below 0 with `from_entry`; what follows in that run can differ too. No golden file changed. The rules are in [0022](0022-margin.md) §13.

**A correction by D9's rule, before 1.0 (LUC-191): `vwap` over a missing price.** `vwap`, and `rolling_vwap` over a time window, divided by the volume of every bar, also of a bar whose price was missing. That volume stayed in the denominator without its price, so the average was pulled towards 0: for the rest of the run with `vwap`, and until the bar left the window with `rolling_vwap`. An average still warming up is a missing price too, so clean data was affected. The owner approved the correction on 25 December 2026. As D9 says, files already saved keep their old answer, and recompiled source gets the fix. Unlike D9, it isn't a new op: only the expression that the two functions build changes. So an old saved file can't report that it is affected: in the file, `vwap(p, v)` is the same as `cumsum(p * v) / cumsum(v)` written by hand. Unlike the exceptions above, this changes the fingerprint of every program that uses `vwap`, or `rolling_vwap` over a time window, with or without gaps, and live state saved for them from Python is refused. Without a missing price, every result keeps every bit. `rolling_vwap` over a count of bars was right and keeps its fingerprint. Of the release fixtures, 0.8.1's `running_values` uses `vwap`: it is listed in `tests/release/exceptions.py`, and its files are unchanged.

**Another exception, before 1.0: a dividend and a later split first applied on the same row.** `adjusted(..., dividends=True)` took the wrong amount off for such a dividend: it counted per share after the split instead of per share on its own day. It happens when there is no row between the two, or when the dividend was announced late. The owner approved correcting this in place on 25 December 2026, saved programs included, for the same reasons. No fingerprint changed. Results change only in programs that call `adjusted()` with `dividends=True`: every row before such a row keeps every bit; after it, adjusted levels differ by a constant factor and one-row returns are the same up to rounding. Live state saved after such a row loads and keeps the wrong factor until its history is replayed with `warmup()`. A dividend announced only after a later split was already applied still counts per share after the split: the kernel doesn't keep the splits it has applied, and keeping them would change the snapshot format. No golden file or recorded fixture changed. The rule is in [0020](0020-adjusted-prices.md) §11, "The share basis".

**D9 applied, before 1.0: `0.0` and `-0.0` (LUC-188).** The compiler merges equal expressions, and Python calls `0.0` and `-0.0` equal, so a program with both kept only the first one. The owner approved the correction on 25 December 2026. It follows D9 and needs no new op or IR version: the fault was in the compiled text, not in the engines, so a saved program holds the merged constant and keeps its old results, while recompiled source gets both constants. For the same reason a saved program can't report that it is affected. The fingerprint changes only for a program that has both a `0.0` and a `-0.0`, in its constants or an operator's parameters, and live state saved before is refused for it. No release fixture or golden file has both, so none changed and `tests/release/exceptions.py` has no entry. Next to a price on a tick grid a written `-0.0` is still 0 ticks, a whole number without a sign. The tests are in `tests/test_minus_zero.py`.

**Another exception, before 1.0: what a volume cap leaves of a stop.** With `margin=` and `capacity=`, when a stop, target or breakeven filled only in part, or not at all for lack of volume, both engines didn't check the liquidation level again on that bar for the units left. An account could end the bar below zero with the position open, and recover. The owner approved correcting this in place on 25 December 2026, saved programs included, for the same reasons. No fingerprint, snapshot or golden file changed. Results change only for a strategy with all three, from the first bar where such an exit doesn't fill whole and the price is past the level or then reaches it. The rule is in [0022](0022-margin.md) §13.

**A sixth exception, before 1.0: windows of equal values.** When every value in a rolling window is the same, its mean is that value and its spread is 0. The running sums could end one unit in the last digit away. So on about 10 to 15% of cent prices, for windows such as 14 or 20, `zscore` was infinite and `ta.cci` was ±66.67 instead of NaN, and `close > rolling_mean(close, 20)` could be true on a price that hadn't moved. After a price moved and then stopped, the running variance could also keep a tiny remainder, in windows of any length, for up to a window's length: `zscore` was then an ordinary number, where it is now NaN. The owner approved correcting this in place on 25 December 2026, saved programs included: a new op would have changed the fingerprint of every program with a rolling mean. No fingerprint changed, and neither did the snapshot layout. A rolling function changes only on a window of equal values. What is computed from it can differ later too. An average of means differs by a last digit: `ta.rma`, and so `ta.atr`, `ta.rsi` and `ta.dmi`, can start one last digit away after a first window of equal values, and the difference fades. An average of a `zscore` can differ by much more, because values that were wrong numbers are now missing. Live state saved after such a window loads, but it keeps what was already computed from it, so it is replayed with `warmup()`. One golden file, `v12_utc.golden`, had 55 values updated, and says so in its header; so did 812 output, trade and snapshot digests in 22 of the compatibility fixtures. The two output digests of `ta.stoch_kd`'s frozen golden changed as well, 8 values in each series by one last digit. `tests/golden/README.md` says that such an output never may; the owner allowed this one exception, recorded there. The 0.8.1 release fixtures are unchanged. The rule is in [0019](0019-indicators.md) §13.

**The three public Rust methods with no caller (the audit's third item), one by one.** `Program::contract_index`: **keep, with a doctest**; it is to contracts what `input_index` is to inputs. `ChainRun::column_names`: **remove**; it returns the public constant `STAGE_COLUMNS`. `Program::backtest_panel_long_events_outputs`: **remove**; `backtest_panel_long_events_with_actions` does the same and more, and it is the one `weir-capi` calls. *Alternative:* keep all three with doctests. That costs two duplicates kept until 2.0. Removing them is a breaking change, so it must be in 0.9.

## 4. The tests that hold us to it

| What is promised | Tests today | To build |
|---|---|---|
| Saved programs keep their outputs | `tests/golden/`: programs of every IR version from 1 to 26 with their output bits, run on both schedules by `engine/tests/golden.rs`. Between 0.7.0 and today no data row in them changed. | **Release fixtures:** at each release from 0.9, the published wheel saves a fixed set of programs, outputs and snapshots, one per feature. They are committed and never edited, and every later version must reproduce them on both engines. Backfill 0.8. |
| Snapshots restore | A snapshot with its later outputs (`tests/golden/snapshots/`), three from earlier phases, and 0.6.0's refusals. Every byte flip and cut is refused. | The same release fixtures. |
| Source keeps its fingerprint | `tests/fixtures/*_compat.json`: digests of text, fingerprint and outputs recorded before each feature. Each guards one feature's arrival. | The same release fixtures, compiled from source. |
| The Python API | `tests/test_docs.py` requires every export to be in one group of the reference. It passes if a name is removed from both, and doesn't see signatures. | **An API listing:** a committed text file of every public name, signature, default, attribute, result column and command-line option, compared with the code. Additions are appended; a removal or change fails. |
| The Rust API | Doctests, and the build on Rust 1.66. | [`cargo-semver-checks`](https://github.com/obi1kenobi/cargo-semver-checks) in CI against the last published crate (free). |
| The C API | `engine-capi/tests/header.rs` compares the header with the code; `smoke.c` runs on three systems. Both would accept a change made to header and code together. | A frozen copy of 1.0's prototypes, structs and constants, which the current header must contain; and 1.0's `smoke.c`, kept and run. |
| Oldest versions | Rust 1.66; Python 3.11. | One Linux job on Python 3.11 with numpy 1.24 and pandas 2.0; one on 3.12. |

New jobs run on Linux only, as Mac runners are scarce. Making one a required check is the owner's decision.

## 5. Build list

Sizes: **S** is one small PR, **M** one full PR, **L** several PRs.

**Before 0.9** (everything that breaks something, and the tests that freeze the rest):

1. **Durations:** one parser (D14). **M**
2. **Rust:** `#[non_exhaustive]`, two methods removed, one doctest (D3). **S**
3. **C:** the private section and `weir_version()` (D4). **S**
4. **Python:** mark private what Appendix A leaves out, list the seven submodules in the reference, and the "provisional" label on futures (D1, D2, D5). `research.py` is not edited. **M**
5. **The API listing test**, `cargo-semver-checks` and the frozen C header (§4). **M**
6. **Release fixtures**, with 0.8's (§4). **M**
7. **The oldest-versions jobs**, and what they turn up (D13). **M**
8. **The promise as a docs page**; 0006 §5.2 and `docs/rust.md` lose the "raise the minimum version" branch; the Cargo 1.78 note (§2, D6, D12). **S**
9. **Paper trading, phase 1** of 0034 (D15). **L**
10. **Release 0.9.0** with its fixtures, and the public request for review. **S**

**Before 1.0** (during 0.9; nothing here may break anything):

11. **Paper trading, phase 2** of 0034, and a paper run that uses it (D15). **L**
12. **Publish the docs site**, phase 4 of 0035; the owner approves the workflow's permissions. **M**
13. **One or two people outside the project** follow the tutorial; fix what stops them. **S**
14. **The shadow run stops** (4 March 2027 at the earliest) and its report is published. **S**
15. **Release 1.0.0**, when §1 is all met and 0.9's eight weeks are clean. **S**

**Can wait for 1.x:** the audit's module splits (M each; private after D2); `Program::advisories()` (S, when first needed); loading a saved program from Python (M); limits, connectors and a real broker (0034, phases 3 to 6); 0038's phases 4 to 6; and everything "still not needed" in §1. The re-tested strategies (LUC-102) go on in parallel as evidence and don't hold 1.0 back.

## 6. Risks

- **The promise slows us down.** After 1.0 a poor name or default stays until 2.0. That is its purpose, and why the breaking items come first and 0.9 is a real trial.
- **Nobody tries 0.9.** Eight quiet weeks prove little. The shadow run, the paper run and the release fixtures are the evidence that doesn't depend on users; the report at 1.0 should say plainly how much outside use there was.
- **Paper trading is the largest item before 0.9.** If it slips, 0.9 can go out without item 9, but then the runner first ships during the trial and gets less of it.

## Appendix A: the public Python API

**From `weir`** (`python/weir/__init__.py`, 155 names), grouped as the reference groups them:

- **Defining signals:** `signal`, `Signal`, `LiveSignal`, `IR`, `Expr`, `engine`, `load_state`
- **Unit annotations:** `Price`, `Volume`, `Notional`, `Ratio`, `Bool`, `Category`, `AdjustedPrice`, `AdjustedVolume`, `Time`, `Duration`
- **Lags and changes:** `lag`, `lead`, `diff`, `pct_change`, `log_return`
- **Rolling windows:** `rolling_sum`, `rolling_mean`, `rolling_var`, `rolling_std`, `rolling_min`, `rolling_max`, `zscore`, `rolling_count`, `highest`, `lowest`, `bars_since_highest`, `bars_since_lowest`, `rolling_skew`, `rolling_kurt`, `rolling_median`, `rolling_quantile`, `rolling_rank`, `rolling_cov`, `rolling_corr`, `rolling_regression`, `Regression`, `rolling_meandev`, `rolling_weighted`, `rolling_vwap`
- **Recursive and cumulative:** `ema`, `scan`, `cumsum`, `cumprod`, `cummax`, `cummin`, `expanding_mean`, `expanding_std`, `vwap`
- **Conditions and events:** `bars_since`, `crossover`, `crossunder`, `either`, `both`, `valuewhen`, `where`
- **Missing values:** `ffill`, `bfill`, `fillna`, `isnan`
- **Element-wise math:** `minimum`, `maximum`, `clip`, `log`, `exp`, `sqrt`, `sign`, `floor`, `ceil`
- **Prices, ticks and adjustments:** `adjusted`, `as_traded`, `as_float`, `retick`, `round_to_tick`
- **Time and calendars:** `microseconds`, `milliseconds`, `seconds`, `minutes`, `hours`, `days`, `year`, `month`, `day_of_month`, `weekday`, `hour`, `minute`, `minute_of_day`, `local_date`, `session_open`, `session_close`, `Calendar`, `TimeTable`, `by_time`
- **Higher timeframes:** `timeframe`, `Timeframe`
- **Event tables:** `Events`
- **Cross-sections and survivorship:** `cs_rank`, `cs_mean`, `cs_demean`, `cs_zscore`, `cs_count`, `cs_sum`, `cs_top`, `cs_bottom`, `has_next`, `is_last_bar`, `will_delist`
- **Strategies and orders:** `strategy`, `Strategy`, `Orders`, `Costs`, `Capacity`, `Margin`, `Result`, `PanelResult`, `from_entry`, `limit`, `stop`, `stop_limit`, `trail`, `Breakeven`
- **Position sizing:** `units`, `contracts`, `notional`, `percent_of_equity`, `risk`
- **Portfolios:** `portfolio`, `Portfolio`, `Weights`, `PortfolioResult`
- **Research and data checks:** `sweep`, `SweepResult`, `Returns`, `check_data`, `CheckReport`, `research`
- **Errors and snapshots:** `WeirError`, `WeirWarning`, `EngineWarning`, `explain_error`, `SnapshotError`, `WrongProgramError`, `WrongKindError`, `UnsupportedVersionError`, `CorruptSnapshotError`, `TruncatedSnapshotError`
- **Submodules:** `ta`, `margin`, `actions`

**From submodules:**

- `weir.research`: `stats`, `random_entry_control`, `forward_returns`, `information_coefficient`, `fragility`, `deflated_sharpe`, `effective_trials`, `ic_series`, `pbo`, `walk_forward`, `random_settings`, `choice`, `integers`, `uniform`, `loguniform`
- `weir.ta`: its `__all__`
- `weir.margin`: `funding_per_bar`
- `weir.actions`: `events`, `unadjust`, `from_factor`
- `weir.account_rules`: `AccountRules`, `DailyLoss`, `MaxDrawdown`, `before_close`
- `weir.calendars`: `restamp_daily`
- `weir.futures` (provisional, D5): `Futures`, `Spec`, `Roll`, `Chain`, `Margin`, `NQ`, `MNQ`, `ES`, `MES`, `cme_equity_index_expiry`, `check_continuous`

**Attributes.** The attributes without a leading underscore of the classes above, and of the objects they return: live signals, strategies, panels, portfolios and chains; steps, intents, fills and late ticks; the assembler; and reports. The class names and locations of returned objects that aren't exported (`weir.live.LivePanel`, for one) are private. **Except these, which are private:** everything on `IR` but `to_text()`; the node fields of `Expr` (`op`, `args`, `params`, `ty`, `coef`, `level`, `dev`, `gate`, `in_step`, `clocks`, `loc`, `out_types`, `restated`); the upper-case constants of `Strategy` and `Portfolio`; and everything on `Calendar` and `TimeTable` but their constructors.

**The command line:** `weir explain CODE` and `weir check FILE...`, with their exit codes.

**Decided by the owner on 22 December 2026, after this list was approved:**

- **Paper trading is public but provisional, like futures:** the names in `weir.run.__all__`, and the commands `weir run` and `weir replay`.
- **Also public:** `weir.actions.split_column` and `weir.__version__`.
- **Also private:** `Expr.scan`, and the other attributes that the reference's Submodules page lists as private.
- **Also provisional, with futures (D5):** `roll_costs=`, `roll_fill=`, `contracts=` (a futures contract table), `with_futures()` and `Margin.per_contract()`.

## Appendix B: the public Rust API

- **`Program`** (33 methods, 32 after D3): `from_ir`, `from_bytes`, `load`, `with_time_inputs`, `name`, `writer`, `ir_version`, `supported_ir_versions`, `reads_ir_version`, `fingerprint`, `inputs`, `outputs`, `input_index`, `output_index`, `event_inputs`, `event_input`, `is_panel`, `stream`, `panel_stream`, `backtest`, `backtest_panel`, `backtest_panel_long`, `backtest_panel_long_outputs`, `backtest_events`, `backtest_events_with_actions`, `backtest_panel_long_events`, `backtest_panel_long_events_with_actions`; provisional: `contracts`, `contract_index`, `contract_dates`, `run_chain`, `backtest_chain`
- **`Stream`** (29): `update`, `update_into`, `warmup`, `warmup_into`, `reserve_time_windows`, `ticks`, `overflowed`, `program`, `snapshot`, `snapshot_len`, `snapshot_into`, `restore`, `push_event`, `push_event_at`, `reserve_events`, `reserve_actions`, `taken_events`, `queued_events`, `event_end`; provisional: `reserve_chain`, `open_interest`, `retract_open_interest`, `update_chain`, `chain_row`, `pending_roll`, `last_roll`, `held_contract`, `chain_counts`, `chain_live_state`
- **`PanelStream`** (23): `update`, `update_listings`, `add_lane`, `portfolio_orders`, `lanes`, `reserve_lanes`, `reserve_time_windows`, `ticks`, `overflowed`, `program`, `snapshot`, `snapshot_len`, `snapshot_into`, `restore`, `push_event`, `push_event_at`, `push_listing`, `drop_listing`, `listings`, `reserve_events`, `reserve_actions`, `taken_events`, `event_end`
- **Types:** `InputSpec`, `OutputSpec`, `EventInput`, `EventField`, `EventColumns`, `EventPush`, `TakenEvent`, `Overflows`, `PanelOverflows`, `LoadError`, `TickError`, `SnapshotError`, `EventRowReason`, `GlobalEventReason`, with their methods, fields and variants; provisional: `ChainBars`, `ChainOpenInterest`, `ChainRun`, `ChainRoll`, `ChainRefusal`, `RollReason`, `ContractBar`
- **Constants:** `DEFAULT_EVENT_CAPACITY`; provisional: `STAGE_COLUMNS`, `DEFAULT_CHAIN_BARS`, `DEFAULT_OPEN_INTEREST`

The wording of errors' `Display` is private; their variants and fields are public.

## Appendix C: the C functions that become private

Of the 82 functions in `engine-capi/include/weir.h`, these 13 serve Weir's Python package. Ten mirror `#[doc(hidden)]` Rust methods: `weir_stream_` and `weir_panel_stream_` each with `push_event_raw`, `adjust_state`, `set_adjust_memo`, `split_memo` and `set_split_memo`. Three are older forms, two of them kept for the ctypes binding by the header's own comments: `weir_compile`, `weir_compile_with_time_inputs` and `weir_stream_update`. Provisional with futures (D5): `weir_chain_run`, `weir_chain_backtest`, `weir_program_contracts`, `weir_program_contract_name`, `weir_program_contract_dates`, `weir_stream_reserve_chain`, `weir_stream_open_interest`, `weir_stream_retract_open_interest`, `weir_stream_update_chain`, `weir_stream_chain_state`. The other 59, every struct and every `WEIR_*` constant are public.
