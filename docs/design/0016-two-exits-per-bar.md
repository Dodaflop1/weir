# Design: two exits in one bar (reversals with sleeves and with market-on-close)

Status: **approved** (LUC-51, 5 December 2026), D1–D10 as proposed; **phase 1 built** (the Python reference, LUC-54, §10); **phase 2 built** (Rust and IR 10, LUC-55, §11). Phase 3 is not yet. D9's fix is already in the portfolio broker's phase 1 (LUC-44: a delisting close has its own `delist_*` columns, and a delisting lane gets no target at that close's rebalance). It lifts the refusals in [0014](0014-order-layer.md) (phase 5 notes: limit entries and market-on-close need `when_in_position="ignore"`) and [0004 §10](0004-cross-sectional.md) (`when_in_position="reverse"` is refused with sleeves, W0405).

## 1. Problem

A stop-and-reverse strategy (`when_in_position="reverse"`) is refused in two places:

- **with sleeves** (0004 §10): a delisting closes the position at the instrument's last close, and a reversal at that bar's open would make it a bar with two exits;
- **with `exit_on_close=`** on one instrument (0014, phase 5): a reversal at the open followed by a market-on-close exit at the same bar's close is again two exits.

The broker's per-bar columns hold one exit: `exit_price`, `exit_reason` and `trade_pnl` are written by every close, so a second exit in a bar overwrites the first. The cash is right either way (it is updated by each fill in turn), but the trade list, `Step.expected_fills` and the replay matcher are derived from the columns, and they would lose the reversed trade. So the combination is refused at compile time (W0405) and by both engines' broker constructors.

Both crypto case studies run into it. UT Bot and EWO/RSI Exhaustion are published as stop-and-reverse strategies; [case study 3](../../case-studies/crypto-universe/) can only run them long-only across its 709 coins, and runs the reversing originals one coin at a time, with a position open at a delisting valued at the last close instead of closed (`originals_per_coin`). `tests/test_crypto_universe.py::test_reversing_originals_still_refused_with_sleeves` is there to fail when this lands.

**Goal:** represent a second exit per bar, so reversals work with sleeves, delistings and market-on-close, with every guarantee kept and tested: **backtest == live bit for bit**, **Rust == Python**, **no lookahead**, **no allocation on the tick path** (0006 D6), and **old saved programs keep their exact outputs** (0006 D2).

### 1.1 What a bar can hold today

From `Broker.step` (`engine_py.py`, mirrored in `engine/src/broker.rs`), a bar has two phases:

1. **The open and intrabar:** exactly one of (a) a pending market entry, which first closes an opposite position at the open (reason `reverse`), (b) a resting limit entry while flat, (c) a pending market exit at the open (`exit`), (d) the brackets (`stop`, `target`). Brackets are never active on the bar their position was opened (0014 §4.3), and (d) is skipped whenever (a) fills.
2. **The close:** a market-on-close exit (`close`), from `exit_on_close=` or a sleeve's `_delist`, if a position is open.

So a bar has at most **one entry** (only in phase 1) and at most **two exits**: one in phase 1 and one in phase 2. Phase 2 needs an open position, and after a phase 1 exit there is one only if phase 1 also entered, which only a reversal (a) does. **A bar with two exits is therefore always a reversal at the open (`reverse`), the new position's entry at the open, and a market-on-close of that new position (`close`).** A third exit is impossible: after phase 2 the position is flat and nothing else fills. This design keeps those phases exactly as they are, so the whole problem is to report one more exit.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | Representation | **A second exit slot: three more per-bar columns, `exit2_price`, `exit2_reason`, `exit2_pnl`,** after the broker's 15. Fixed width, like every other output: nothing variable-length crosses the FFI, the tick path writes into the same fixed `out` array (now 18 wide), and the C ABI, `weir-run`, the panel grid, the goldens' format and `backtest(live.log)` need no change. §1.1 shows two is the maximum, so a fixed second slot is complete, not an approximation. | (a) **An event stream** beside the columns (a list of fills per bar): variable length, so it needs a new FFI shape (a callback, or a caller buffer plus a count and an overflow rule), a capacity that the no-allocation promise must bound, a new golden format, and a second way to log and replay live runs. Since the bound is known (one entry, two exits), a bounded stream is the fixed columns with more machinery. (b) **Splitting a bar into an open phase and a close phase** (two steps per bar): every other kernel would see two ticks per bar (a `lag(close, 1)` would read the open phase), or the schedules would need a broker-only sub-step that both schedules, the panel grid and live `update` model; results would no longer have one row per bar. That is a large change to the core contract to report one value. (c) **Net columns** (summed P&L, last price): lossy, the trade list is still wrong. |
| D2 | Which exit goes in which slot | **By time: a bar's first exit goes in the existing columns, a second in `exit2_*`.** Every bar that is legal today has at most one exit, so its existing columns keep their exact values, and `exit2_*` is always empty (NaN, reason 0) for it. By §1.1 the second slot only ever holds a `close` after a `reverse`, but the rule is stated by time so it stays right if a later feature adds another pair. | **By phase** (`exit_*` for the open and intrabar, `close_exit_*` for the close): cleaner names, but every market-on-close exit that today sits in `exit_*` would move, which changes the outputs of existing programs (0006 D2's rule) and every consumer of the columns. |
| D3 | Which brokers get the extra columns | **Only brokers that can have two exits: `when_in_position="reverse"` with a market-on-close argument** (`exit_on_close=` given, or sleeves, whose `_delist` goes into it: the delisting, or else the rule, LUC-64). They have 18 outputs; every other broker keeps exactly 15, so its IR text, fingerprint (0006 §5.1), outputs and goldens are unchanged. The engines read the arity from the two params that already exist (`policy`, and the market-on-close flag, param 14); no new param. In Python, `Result.bars`, `Step.values` and `PanelResult.bars` always have the three columns (filled with NaN and 0 for a 15-output broker), so user code sees one schema. | (a) **Always 18 outputs in the new IR:** every strategy saved after the change would get a new version, text and fingerprint for three columns that are always empty, and snapshots keyed by fingerprint (0006 D7) of unchanged strategies would stop matching. (b) **A new op name** (`broker2`): two names for one kernel, with every strategy-specific code path (`MULTI_OUT`, the parser's tick-param case, the account outputs) duplicated or branched on the name instead of on params that already carry the meaning. |
| D4 | Which combinations become legal | **Reverse + sleeves** (a delisting close), **reverse + `exit_on_close=`**, and both together. **Reverse + a stop or target in the same bar** is already legal and stays one exit: the reversal takes the open before any intrabar path, and the new position's brackets are active from the next bar (0014 §4.3), unchanged. **Reverse + limit entries stays refused** (W0405), with its message changed: its problem is not representation but semantics (§3.4). | Make brackets active on the fill bar, so a reversed position could also be stopped in its first bar: changes the bits of every bracketed strategy, and the TradingView parity of the case-study ports (0014 phase 3–4) depends on the current rule. |
| D5 | Order within a bar | **0014's order, unchanged, plus the slot rule** (§3.1): the reversal's close at the open, then the new entry at the open, then the market-on-close at the close. Cash changes by each fill in that order, `((cash + pnl₁) − comm_entry) + pnl₂`, which is what the code already computes. Each trade's P&L is net of its own entry commission (`pnl₁ − old entry comm`, `pnl₂ − new entry comm`). | Leave the order to the implementation: floats don't associate, so any other order breaks Rust == Python and the goldens. |
| D6 | A reversal due on a delisting bar | **It fills, then closes at the close (a round trip with two commissions)**, as 0004 §10 already does for an entry pending on the delisting bar. Each sleeve then equals its instrument run alone with `exit_on_close=` set to the `_delist` flags, on every bar (today's check excludes the delisting bar). | Cancel the reopen on a delisting bar: the open phase would depend on a flag that belongs to the close, a sleeve would no longer equal the single-instrument rule, and `exit_on_close=` would need the same exception for consistency. A strategy that wants to avoid the round trip can't see `_delist` (W0107); that is the price of keeping delisting a fill rule, as 0004 decided. |
| D7 | IR version and compatibility | **A new IR version, the next after main's at merge: IR 10 if 0015's IR 9 (`portfolio`) lands first, else 9 and 0015 takes 10.** It is cumulative: everything before, plus the 18-output broker. A program is written at this version only if it has a two-exit broker; every other program keeps its version (as 0004 phase 5 did for IR 8). Older files never contain the combination (both engines refused it at load), so no old file changes meaning. An older engine reading the new file says "upgrade" (`UnsupportedVersion`) instead of a confusing parse error. **Snapshots** (0006 D7, LUC-42) are unaffected: the broker's state is the same 12 values, and the exit slots are per-bar outputs rebuilt every step. | Allow the combination with no version bump (the params already say it): an engine that predates this would refuse such a file with a parse error naming the policy, not with 0006 D2's version message. |
| D8 | Live | **Intents are unchanged; `expected_fills` lists up to three fills in time order** (§5). `Step.values` (and each `PanelStep[inst]`) gains `exit2_*`. `Step.on_close` is unchanged: it was always "flatten any position at the close", which after a reversal is the new position. | Report the reversal's two legs as one `reverse` fill with twice the quantity: matches how some brokers execute a flip, but the trade list and the replay need the legs separately, and a broker that does it in one order can be compared leg by leg anyway. |
| D9 | The portfolio broker (0015) | **It has the same problem and should take the same fix before its IR ships:** its per-lane `fill_*` columns hold one fill per row, but 0015 D9 fills an order pending for a delisting bar's open and then closes it at the close: two fills in a row. A second fill slot for the close (`close_fill_qty`, `_price`, `_cost`; reason always `delist`) costs nothing while 0015 is unimplemented. Out of scope here (§9) beyond this note. | Leave it to 0015's phase 1 to discover: the per-row columns would lose the open fill on every delisting with a pending rebalance, which the cost invariant (Σ fill costs = account costs) would then catch late. |
| D10 | Validation | **Case study 3 runs the published, reversing UT Bot and EWO/RSI as panel strategies** on its 709-coin panel (§7), with an account, the random-entry control and the per-coin breakdown, replacing the per-coin-only results; the long-only rows stay as the spot-tradable version. | Keep reversals per coin only: then the feature has no real-data check, and the study's README keeps a known gap. |

## 3. Semantics

### 3.1 One bar, exactly

For a broker with two exit slots, each bar *t*, in this order. Only the slot rule and the removed refusal are new; every step is 0014's.

0. The outputs start from the state as today; `exit2_price = NaN`, `exit2_reason = 0`, `exit2_pnl = NaN`. A bar with a NaN open, high, low or close is skipped as today.
1. **At the open and intrabar** (one of, as in §1.1):
   - a pending market entry on the other side of the position: close the position at `open − side·adv` (reason `reverse`) into **slot 1**, then open the new position at `open + side·adv` into the entry columns. If the close fails (a ticked price that overflows), the entry is dropped, as today;
   - or a pending market entry while flat, a resting limit while flat, a pending market exit at the open (slot 1), or the brackets (slot 1).
2. **At the close:** if the market-on-close argument is true (with sleeves: the delisting, or else the rule, `where(_delist, true, exit_on_close)`, LUC-64) and a position is open, close it at `close − side·adv` (reason `close`) into **the first empty slot**: slot 1 if nothing exited at step 1, else slot 2.
3. Level updates, the break-even check, this bar's orders for the next bar, and the mark to market, as today.

"Empty" is decided by a per-step counter of exits in the kernel (0, 1 or 2), not by reading the slot back, so a NaN price can't be mistaken for an empty slot. Both engines implement it the same way.

**Arithmetic.** On a two-exit bar the cash after the bar is `((cash + pnl₁) − comm_entry) + pnl₂`, with `pnlₖ = money_move(qₖ, pxₖ) − comm(qₖ, pxₖ)` as today. `trade_pnl = pnl₁ − entry_comm_old` and `exit2_pnl = pnl₂ − entry_comm_new`. Equity is then `cash` (flat after the close). These are exactly the operations, in the order, that the code performs today when it overwrites; only where the results are written changes.

### 3.2 Invariants

- A bar has at most one entry and at most two exits.
- `exit2_*` is set only if slot 1 holds `reverse`, the entry columns are set, slot 2 holds `close`, and the position after the bar is 0.
- A broker with 15 outputs never has two exits (the combination is refused at compile time and at load).

### 3.3 The trade list and fills

A bar's fills, in time order, are:

1. slot 1, if its reason is not `close`;
2. the entry;
3. slot 1, if its reason is `close` (a round trip when the bar also entered, or the close of a held position);
4. slot 2.

`trades_from_bars` walks each bar's fills in that order: an exit closes the current trade, an entry opens one. For bars with one exit this is exactly today's rule (a `close` with an entry is a round trip; any other exit comes before the entry), so every existing trade list is unchanged. `orders.fills()` (live `expected_fills`) and the replay matcher use the same order. The P&L identity becomes `final equity = capital + Σ trade P&L + open trade's mark`, with slot-2 trades included; it is checked on every random run (§6).

### 3.4 Why reverse + limit stays refused

A limit entry rests while in a position and fills only once flat (0014 phase 5). A *reversing* limit would close the position and open the opposite one at the limit, intrabar. Then the bar has two intrabar levels on the old position, its bracket and the limit, and the fill model needs a path rule for which the price reaches first, plus a rule for whether the new position's brackets are active on its fill bar. Those are fill-model questions with TradingView behaviour to match, not a representation question, and no case study needs them. The diagnostic changes from "a bar could hold two exits" to "a reversing limit entry is not supported: use `when_in_position=\"ignore\"`, or a market entry", and the engines' constructors refuse it in every IR version.

### 3.5 Causality

Nothing new is read. The reversal is decided at close *t−1*. The market-on-close flag is checked by W0106 (it must be known before the close) or is the `_delist` fill rule fed as data (0004 §10). Strategy rules can't read the broker's outputs (0014 D1), so the new columns can't leak into a decision.

## 4. Engine plan

### 4.1 Python reference (`engine_py.py`, `orders.py`, `compiler.py`)

- `Broker`: `two_exits = policy == 1 and moc == 1`; the constructor refuses `policy == 1` with a limit entry always, and with market-on-close only when the IR version is below the new one (the compiler passes it; programs built in memory use the current version). `step` keeps an exit counter; `_close` writes slot 1 or slot 2 (`out[15:18]`). `out` has 15 or 18 entries.
- `BROKER_OUTPUTS` gains `exit2_price`, `exit2_reason`, `exit2_pnl` (types `Price`, `Ratio`, `Notional`), used only for two-exit brokers. `MULTI_OUT["broker"]` becomes a function of the params. `_STATE["broker"]` stays 12.
- `Strategy._broker`: drop the sleeves refusal and the market-on-close refusal; keep the limit refusal with §3.4's message. The account outputs follow the broker's 15 or 18.
- The writer (`save()` and `ir.to_text()`) picks the new version when a broker has two exits.
- `trades_from_bars`, `fills()`, `Result`, `PanelResult`: §3.3, and the NaN columns of D3.
- `engine="auto"` sends two-exit programs to the Python engine until phase 2, as 0004 phase 2 did with `cs_*` ops; `engine="rust"` raises a `ValueError` naming the reason.

### 4.2 Rust (`broker.rs`, `ir.rs`)

- `out: [f64; 18]` always; `n_out()` returns 15 or 18; `Op::Broker`'s output count uses it. The parser's slot checks already use the op's count.
- `with_ticks` takes the IR version; the refusal is as in Python. `close` picks the slot from a `u8` counter reset in `step_with_overflow`. Nothing allocates: the array is fixed and the counter is a local. The module's lint rules (no `unwrap`, `panic`, ...) apply as before.
- `ir.rs`: `MAX_VERSION` and a `TWO_EXITS_VERSION` constant; the refused-version golden moves up one (`v10_future` → `v11_future` if 0015 lands first).
- **C ABI: nothing new.** Outputs are counted per program (`weir_program_*`, `n_out`), so the three columns cross like any output. `weir.h`, `weir-run` and the panel FFI are unchanged; `docs/rust.md` lists the columns.

### 4.3 Documentation

The W0405 explanation in `diagnostics.py`, the README's order-layer section, 0014's phase 5 note and 0004 §10's refusal bullet point to this document.

## 5. Live

- **Intents** (`orders.intents`): unchanged. A reversal is still the `market` entry intent for the new side at the next open; a trader holding the opposite side closes and reopens, as today on one instrument.
- **`Step.on_close`**: unchanged. On a sleeve, the caller's `_delist=True` (or the strategy's own `exit_on_close`) yields "flatten at the close", which covers the position just reversed into. Since the flag is known before the close (W0106, or an announced delisting), the trader can place it before the bar's close as today.
- **`Step.expected_fills`**: up to three, in §3.3's order. A reversal on a delisting bar gives `[{"kind": "reverse", "price", "pnl"}, {"kind": "entry", "price", "qty"}, {"kind": "close", "price", "pnl"}]`. Comparing them with the real fills measures slippage leg by leg (0014 D2).
- **Panels:** `LivePanelStrategy` (0004 §11) accepts reversing strategies; each `PanelStep[inst]` is such a `Step`. The log and `backtest(live.log)` need nothing new: the extra columns are outputs, not inputs.
- **Rust:** `Stream` / `PanelStream` produce the 18 columns; turning them into fills is the caller's job, as for the other columns (0006 §8).

## 6. Testing

- **Random strategies,** from 0014 phase 3's and 0004 phase 5's generators, extended: `when_in_position="reverse"` with random `exit_on_close=` (constants, clock rules, lagged random Bools), on single instruments, and reversing panel strategies with sleeves on random panels (listings, delistings, gaps, NaN bars, coarse ticks, every sizing and cost). Entries are biased to flip sides often and delistings are placed right after flips, and **the test asserts that the corpus contains at least a few hundred two-exit bars**, single-instrument and panel, so the guarantees aren't checked vacuously. Then, bit for bit, on all 18 outputs:
  - **Rust == Python**;
  - **batch == live:** `Stream` and `PanelStream` fed one bar or cross-section at a time, the independent Python row schedule, and `LivePanelStrategy` with `backtest(live.log)` (0004 §11's test, with reversing strategies added);
  - **causality:** changing any value after *t* leaves every output at or before *t* unchanged.
- **Invariants on every run:** §3.2; the P&L identity of §3.3; no delisted sleeve keeps a position; and **each sleeve equals its instrument run alone with `exit_on_close=` set to its `_delist` flags, on every bar** (D6; the existing check skips the delisting bar).
- **Replay:** 0014's naive matcher learns market-on-close after a reversal, and must reproduce the trade list from the live intents and on-close orders.
- **Compatibility:** every golden file runs unchanged; every existing strategy test passes unchanged; for random strategies without a two-exit broker, the saved text, fingerprint and outputs are identical before and after (the generator's programs are saved with the old code in a fixture first). Hand cases: a 15-output reversing strategy on one instrument gives the same 15 columns as today.
- **New goldens** (generated once, never regenerated): `v10_reverse_on_close.golden` (one instrument: reversals on market-on-close bars, a reversal whose close overflows on a coarse tick grid, a NaN bar with a reversal pending) and `v10_panel_reverse.panel-golden` (a reversal on a delisting bar, a reversal pending across a gap, a late listing), with the version number fixed at merge (D7).
- **No allocation and fuzzing:** the shared valid-program generator (`engine/tests/common/`) gets two-exit brokers, so `no_alloc.rs`, `robustness.rs` and the `update` / `panel_update` fuzz targets cover them. With LUC-42, the snapshot split-point test includes them.
- **Diagnostics:** W0405 for sleeves + reverse and for market-on-close + reverse disappear (their tests become positive cases); limit + reverse keeps W0405 with the new message; a new-version file in an engine pinned to the old maximum gives `UnsupportedVersion`.
- **Planted bugs,** each caught and then reverted (Rust behind `cfg(test)` as in 0004 §9, Python by patching):
  - the second exit written over slot 1 (today's overwrite): the P&L identity and Rust == Python;
  - the market-on-close skipped after a reversal: the delisting check and the goldens;
  - every `close` put in slot 2: the compatibility goldens with market-on-close (`v8_panel_strategy`);
  - the reversal's close charged the new entry's commission (open before close): Rust == Python and the replay's P&L;
  - the cash updated in another order (`cash + (pnl₂ − comm)` first): Rust == Python and the goldens;
  - slot 2 placed before the entry in `trades_from_bars`: the replay and the trade-list invariants.

## 7. Validation: the published UT Bot and EWO/RSI on case study 3's panel

- **`study.py`:** the reversing originals (`ut_bot_reversing`, `ewo_reversing`, with the study's liquidity rule: an opposite signal reverses while liquid and only closes while illiquid) become `@strategy(sleeves=n)` panel strategies, run like the long-only ones: account Sharpe with its CI, return, drawdown, exposure, the random-entry control (`random_entry_control` on panels draws sides as the strategy did, so it needs nothing new), and the per-coin breakdown.
- **Replacing the per-coin-only results:** the "reversing originals, one coin at a time" table becomes account rows next to the long-only ones. The long-only rows stay, labelled as the version Binance spot can trade.
- **A cross-check:** with a $10,000 sleeve (capital = 10,000·n) and the published zero costs, each sleeve should equal `originals_per_coin`'s run on that coin bit for bit, equity included: a delisting close at the last close with no costs books `money_move(q, close)`, exactly the amount the per-coin run marks there. The only difference is the trade list: the per-coin run's open trade becomes a closed `close` trade. The test asserts both.
- **Tests:** `test_reversing_originals_still_refused_with_sleeves` becomes `test_reversing_originals_run_on_the_panel`: the account equals the sum of the sleeves, the cross-check above on the synthetic panel, and at least one two-exit bar (a reversal on a delisting bar) on it.
- **Real data:** re-running the study needs the owner's machine (the Binance data isn't in CI). The README's "Why UT Bot and EWO are long-only" and its limitation bullets are rewritten from the new numbers.
- [Case study 2](../../case-studies/crypto-momentum/) has no stop-and-reverse strategy (its "reversal" is the short-term return effect); its portfolios go through 0015 and are affected only by D9.

## 8. Phases

Each phase is a PR that leaves main green.

1. **Python reference:** the broker slot rule, the lifted refusals, §3.4's message, `trades_from_bars` / `fills()` / results, live steps, the random tests on the Python engine, the replay, the invariants, and Python's planted bugs. `engine="auto"` routes two-exit programs to Python.
2. **Rust and the IR:** `broker.rs`, the new IR version (numbered at merge, D7), goldens, Rust == Python and batch == live on both engines, the compatibility fixture, the no-allocation and fuzz generators, Rust's planted bugs. `engine="auto"` sends them to Rust.
3. **Case study 3** (§7), with the real-data run on the owner's machine.

## 9. Out of scope

- **The portfolio broker (0015)** beyond D9's note. Separately, its owner may want to check 0015 §4.2: a lane closed by a delisting at step 4 is still tradable at step 7's rebalance at the same close, so it could be bought back.
- **Reversing limit entries** (§3.4), and stop entries.
- **Brackets active on the fill bar** (D4).
- **Pyramiding and partial exits** (0014 §9). They would mean more than one entry per bar and are a different change to the broker's state, not only to its columns.
- **One-order flips** (D8): reporting a reversal as one order of twice the size.

## 10. Phase 1 as built

LUC-54 built §8's phase 1 as specified. What it had to decide, and what it found:

- **Where the empty slot is added (D3).** The program keeps 15 outputs for every broker that can't exit twice, so its node lines, saved text and fingerprint don't change. `Strategy.bar_columns` (the broker's 18 columns, then the account's) is the one schema of `Result.bars`, `PanelResult.bars`, `Step.values` and each `PanelStep[inst]`; the three columns are filled in empty (NaN, reason 0) after the engine returns, in `Strategy._shape` / `_pad` / `_pad_values`. Code that reads raw engine outputs (the panel test helpers that compare schedules) compares `output_names`, the engine's own columns.
- **The output count.** `MULTI_OUT["broker"]` is `engine_py.broker_outputs(params)` (18 when param 0 is 1 and param 14 is not 0); `Node.n_out` calls it when the entry is a function. `IR.two_exits` says whether a program has such a broker.
- **No version parameter in Python yet.** §4.1's constructor check by IR version needs IR text, which two-exit programs don't have until phase 2, so `engine_py.Broker` refuses only a reversing limit entry (§3.4's message, `REVERSING_LIMIT`). The compiler refuses it as W0405 with the same message and hints.
- **Snapshots** (LUC-60, merged during this phase) fingerprint a program's IR text. A two-exit program has none yet, so `program_text()` is None for it: it runs on the Python engine, and `save_state` raises the same phase-2 error. A phase-1 snapshot of it couldn't be restored after phase 2 anyway, since its text (IR 10) is new.
- **Routing and saving, as 0015's phase 1.** `engine="auto"` runs two-exit programs on the Python engine; `engine="rust"` (backtest and `live`) raises a `ValueError`; `save()` / `saved_ir()` raise W0501, and `ir.to_text()` a `ValueError`, all naming phase 2. The IR version constants, the Rust code and the goldens are unchanged.
- **The trade table.** `trades_from_bars` is vectorized since LUC-61 (`_trade_table`): each fill bar makes up to four events in §3.3's order, the second exit slot being the fourth, and an entry's trade closes at the next event if it is an exit. `PanelResult` passes the slot's three columns too, and a frame without them has an empty slot. `tests/test_trade_table.py`'s reference loop walks the second slot last, and its random fill patterns include two-exit bars. Since 0015's IR 9 merged first, phase 2's IR is 10 (D7).
- **The existing random panel corpora** (`test_panel_strategies`, `test_live_panel`) still leave out reversing panel strategies, because they also run on Rust; `tests/test_two_exits.py` checks those on the Python engine. Phase 2 can drop the exclusion in `with_sleeves`.
- **Tests** (`tests/test_two_exits.py`). The biased corpus holds **448 single-instrument and 564 panel two-exit bars, 39 of them on a delisting bar** (asserted: at least 300, 300 and 20). Every check of §6 that doesn't need Rust runs on it. Two checks needed their own construction: "each sleeve equals its instrument alone with `exit_on_close=` = its `_delist` flags" builds the single-instrument strategy with `exit_on_close = rule | (lag(dn, 1) > 0.5)`, `dn` being the flag one bar earlier, since a strategy can't read the flag itself (W0106); an instrument with a single bar is skipped (no lag there, and no position is possible). The compatibility fixture (`tests/fixtures/two_exits_compat.json`, written by `tests/two_exits_compat.py` on main at `d67e734`) holds the saved text (without its `writer` line, which names the package version) and `to_text()` of 115 programs without a second exit slot, and the outputs and trades of the 95 among them without `log` / `exp` / `pow`, on both engines; they are unchanged (but for LUC-64's deliberate changes, recorded separately: see the last item). The fixture must hold the same bits on every machine, so its prices are integer random walks divided by 1024. Its first versions made float data (with `np.exp`, then with uniform draws and a float random walk), whose bits differed between CI runners (numpy's SIMD `exp` with and without AVX-512; unticked data on macOS arm64), so they failed there although nothing in the engines differed. The §7 test on the synthetic panel replaced `test_reversing_originals_still_refused_with_sleeves`; `study.py` itself is phase 3.
- **Planted bugs** (Python, by patching `Broker._close` or `orders.trades_from_bars`): all six are caught. The second exit over slot 1: the invariants (a lost leg, the P&L identity), the replay and the hand case. The market-on-close skipped after a reversal: the delisting check and the replay. Every `close` in slot 2 (planted on 18-output brokers; on a 15-output one the write is out of range): the invariants, the replay and the delisting check. The reversal charged the new entry's commission: the replay, which recomputes each trade's P&L from its fills, and the P&L identity. The cash in another order: the hand case, whose expected bits are §3.1's arithmetic written out, on numbers where the two orders differ (Rust == Python and the goldens join in phase 2). Slot 2 before the entry in the trade list: the replay and the invariants.
- **Found here, fixed in LUC-64: a NaN market-on-close rule hid a delisting.** With sleeves the broker's argument was `exit_on_close OR _delist`, and Weir's `or` is NaN when either side is NaN. A rule that was NaN on the delisting bar (e.g. `open < lag(close, 1)` after a bar with no prices) made the argument NaN, so the position stayed open. This predated 0016 (0004, phase 5; reproduced on main with a non-reversing strategy, on both engines). LUC-64 decided that the delisting wins: the argument is now `where(_delist, true, exit_on_close)`, "the delisting, or else the rule" (0004 §10). The delisting check in `test_two_exits.py` no longer skips delistings right after a bar with no prices. The single-instrument reference of D6 uses the same rule, `where(lag(dn, 1) > 0.5, True, rule)`. The compatibility fixture is not regenerated: `tests/fixtures/two_exits_compat_luc64.json` lays LUC-64's changes over it, recorded on `d67e734` with the new rule and kept only where they differ. They are 23 sleeve strategies with `exit_on_close`: all change their saved text and `to_text()` (`or` became `const` and `where`), and 5 change their outputs, on one delisting bar each, where `on_close` goes from 0 to 1 with the sleeve flat; no trade changes. `Compatibility` checks that with the old `or` patched back every digest equals the original fixture, and that the 5 output changes are exactly those.

## 11. Phase 2 as built

LUC-55 built §8's phase 2 as specified, bit for bit with the phase 1 reference. What it had to decide, and what it found:

- **IR 10** (D7) is IR 9 plus brokers with two exit slots. `TWO_EXITS_IR_VERSION` in `compiler.py`; `save()`, `saved_ir()` and `ir.to_text()` write it, with declaration lines, only for a program with such a broker (it takes precedence over IR 8 and 9, being cumulative); every other program keeps its version, text and fingerprint (the compatibility fixture is unchanged on both engines). Phase 1's refusals (`TWO_EXITS_NOT_YET`) are gone: `program_text()` returns the IR 10 text, `engine="auto"` runs these programs on Rust, `engine="rust"` and `live(engine="rust")` run them, and snapshots work on both engines.
- **`broker.rs`.** `out` is `[f64; 18]` for every broker; `n_out()` is 15 or 18, from the same two params as Python (`policy == 1` and param 14), and `Op::n_outputs` uses it, so the slot checks, both schedules and the C ABI follow. The exit counter is a `u8` field reset at the top of each step (a field rather than a local, since `close` is a method); `close` writes `out[5..8]` for the first exit and `out[15..18]` for the second. The row schedule copies `n_out()` values, so a 15-output broker's three unused entries never reach the program. No allocation is added.
- **The version check** is `Broker::check_version`, called by the parser after a program's nodes are built (`parse_body`, as `portfolio`'s): a two-exit broker in a file below IR 10 is a `Parse` error naming IR 10. The constructor refuses a reversing limit entry in every version (§3.4), with §3.4's message. Python has no IR parser, so `engine_py.Broker` still refuses only the reversing limit.
- **Snapshots.** Unchanged format: the broker's state is the same 12 values, and the exit counter is per step. Both engines write the same bytes for two-exit programs (`tests/test_snapshots.py`'s Rust == Python and split-point cases now include reversing single-instrument strategies, and its panel cases reversing panel strategies; `engine/tests/snapshot.rs`'s random programs include two-exit brokers, asserted).
- **Goldens** (never regenerated): `v10_reverse_on_close` (one instrument on a quarter-tick grid, sized by notional: six two-exit bars, a NaN bar with a reversal pending, and a reversal whose close overflows 2^53 ticks, so the entry is dropped and the market-on-close fills slot 1) and `v10_panel_reverse` (four instruments sized by a percentage of equity: a late listing, a reversal pending across a gap, reversals due on two delisting bars). `v10_future` became `v11_future`. The sizings matter: with `units()` both legs of a reversal have the same quantity and, with symmetric slippage, the same fill price, so "the reversal charged the new entry's commission" changes no bit; the first draft of the goldens used `units()` and missed it.
- **Rust's planted bugs** (`cfg(test)`, `cs::Bug`, `engine/src/broker.rs`): the second exit written over slot 1, the market-on-close skipped after a reversal, and the reversal charged the new entry's commission. Each is caught by both goldens (one instrument through both schedules, and the panel goldens through both panel schedules). A hand case (`a_reversal_then_a_market_on_close_fills_both_slots`) checks §3.1's arithmetic in Rust as `tests/test_two_exits.py` does in Python.
- **Tests on both engines.** `tests/test_two_exits.py`'s corpus (Python reference) is compared bit for bit with Rust (bars, the account and trades, single and panel), and its batch == live, causality and hand cases run on each engine; its Python planted bugs pin the Python engine. `with_sleeves` no longer drops reversing panel strategies, so the random corpora of `test_panel_strategies`, `test_live_panel` and `test_snapshots` include them (12 of 24, 17 of 40). `tests/test_saved.py` runs saved IR 10 files in `weir-run`, single and panel, against both engines. The shared Rust generator (`engine/tests/common/`) draws market-on-close for both policies, so `no_alloc.rs`, `robustness.rs`, the snapshot tests and the generator coverage test include two-exit brokers (asserted in the no-allocation and snapshot tests), and the fuzz targets' fixed programs include the two goldens.
- **With LUC-64 and LUC-63** (merged into main during this phase): the delisting now wins over a NaN `exit_on_close` (`where(_delist, 1, rule)`, compiler only), so the delisting check no longer needs its exception, and a hand case on both engines checks a reversal pending across a bar with no prices into a delisting bar, where the rule is NaN: two exits, Rust == Python. Both compatibility fixtures (the original and LUC-64's overlay) pass on both engines. IR 10 is two exit slots only: a program with a timeframe (design 0018) is still refused by `save()` (W0503), `to_text()` and `engine="rust"`, and gets a later version.
- **C ABI and `weir-run`**: nothing new, as §4.2 said. `weir.h` and `docs/rust.md` describe the 18 outputs and IR 10.

