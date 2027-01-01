# How to do the real merges

Reference result: `rehearsal/next-0.10-g`, head 80c2a28e44e0a6b668038c4e06df919ce3ba5a00, tree 9fdbdc47483f335ce5face37eaa3cd965495137d. It is rehearsal/next-0.10-f (9605fdc2) and 11 commits that only correct texts (section 39). It holds main dc6906d4 and all 13 final heads below (checked; each was the PR's head on GitHub when it was made).

**Order:** 241, 268, 244, 269, 248, 249, 276, 245, 278, 252, 280, 256, 254.

| # | PR (design) | Final head | IR | Commits that go with it | Conflicts: section | Wording for the owner |
|---|---|---|---|---|---|---|
| 1 | 241 (0028) | 7d98a85e | - | none | 1 | none |
| 2 | 268 (0031) | ed09755b | - | none | 2 | none |
| 3 | 244 (0020, dividends) | 612bcd1c | 33 -> 28 | aa4caab8 renumber; 4b3f254d; ff1ef4fa (its README line: with 276); DIVIDEND_VERSION part of 4a3ef69a; b80f6712 (line 489; its two marks: with 276); 2166d00d (line 13) | 3a, 17 | 1.1, 2.8, 4.1, 4.2, 4.4 |
| 4 | 269 (0020, back-adjusted; stacked on 244) | 100fce79 | 33 -> 28 | ba015342 renumber; GAP_VERSION part of 4a3ef69a; b80f6712 (line 514); 2166d00d (line 14) | 3b | 1.2, 4.3 |
| 5 | 248 (0030) | e2be4bc8 | - | submodule part of 4a3ef69a | 4 | none |
| 6 | 249 (0027) | 793d712f | - | b7918f7d | 5 | none |
| 7 | 276 (0036) | f646c617 | 30-32 -> 29-31 | dd0f3fd4 renumber; e14f57ea; 4f2169e7; 13c16549; merge df4374ab (docs/rust.md); b1f26400 (**dd0f3fd4 wrongly changes the op tags in docs/rust.md line 331, which aren't IR numbers: this puts them back**); b61a8dc0 (the parts on 0036); 11c76a1a | 6, 16, 17, 21 | 1.3 to 1.9, 1.17, 2.10, 2.13, 3.1, 3.2, 3.5, 4.14 |
| 8 | 245 (0029) | be68506d | - | none | 7 | none |
| 9 | 278 (0024) | 7a84a8f4 | 28 -> 32 | 344b51ee renumber; 9c917d4f; b61a8dc0 (the parts on 0024) | 8 | 1.12, 1.18, 4.5 |
| 10 | 252 (0026) | 62b0bec4 | 29 -> 33 | 9d28379f renumber; 39720813; d86f074c; ff46364e; b61a8dc0 (the parts on 0026); cab04f5b; 27bb5cd3 (fragility sentence) | 9, 21 | 1.10, 1.16, 2.9, 2.11, 2.12, 4.6 |
| 11 | 280 (0032) | 5e34d75f | - | d3afea8e; 8723d723; ca456ef8; c4ad04ae; d576a187; edb4d307; 27bb5cd3 (chunks sentence) | 12, 16, 17, 22 | 1.11, 2.14, 2.15, 3.3, 3.4, 4.7, 4.8 |
| 12 | 256 (0033) | 015acbdd | - | e2ae148f; 9731d247; 3c9f0f45; c1f9b35a | 13, 17 | 1.21, 2.16 to 2.22, 4.9 to 4.13 |
| 13 | 254 (0034) | 046698b9 | - | e393ff2b; 66b3a16d; 75442f3f; 0ef8f63d; 01e010f7; 80c2a28e | 25, 26, 31 to 33, 36 | 1.13, 1.14, 2.1 to 2.7 |

**For each PR**
1. Merge current main into the PR's branch. Put its IR renumbering on top of its own head first, as the rehearsal did.
2. Resolve by meaning with the sections named. The resolved text is in the rehearsal's merge commit (`git log --first-parent --oneline dc6906d4..80c2a28e`), and in its final form in 80c2a28e. For 254: `rhb-tools/merge0034.py` resolves its 18 conflicts; it is set to worktree rehearsal-g and expects the twelve others merged as in the rehearsal.
3. Cherry-pick the commits of the table, in its order. Nearly all add to tests/test_combined_features.py: keep every test whose features are merged by then.
4. `python scripts/python_api.py`; `--add` what is new. `--rerecord` only a line that isn't on main (sections 5 and 9).
5. CHANGELOG conflicts every time: one "## Unreleased / ### Added".
6. Run the PR's own tests, test_combined_features, test_docs, test_public_api, sphinx -W; after an IR change also the Rust workspace, clippy and scripts/c_api.py.

**At the end** `git diff 80c2a28e main` must show only the 230 new files of tests/release/0.9.0 and what the owner changed since. Then the full suite.

**Watch out**
- On 1 January 2027 main is 37cfd600: it adds the saved files of 0.9.0 (PR 281, 230 new files in tests/release/0.9.0) to dc6906d4. The reference doesn't hold them. Tried in a temporary copy: 80c2a28e and 37cfd600 merge without a conflict, and test_release_fixtures, test_saved (30 passed) and Rust's release_fixtures (1 passed) pass.
- Renumber commits 244 and 269 apply to the final heads cleanly. 276 and 278 conflict in docs/rust.md, 252 in docs/rust.md and CHANGELOG.md (tried). Lines of new versions say "IR N at least".
- The rehearsal merged older heads first and newer ones on top, and main dc6906d4 after part c began. So the steps in between were not run with these exact heads; only the end was.
- 75442f3f (snapshot format 1 -> 2) covers 244 and 276 together. If a release comes between them, take its one line in run/state.py with 244 and raise the number again with 276.
- Conflicts git doesn't show are in sections 3b (B), 5 (C, D), 6 (E1 to E8), 8 (F1 to F5), 9 (H1 to H5, I), 12, 13, 26 and 32.

**The owner still has**
- Wording: all of it is in wording-combined.md, and the table's last column gives its item numbers. Items the table doesn't name belong to several changes or to the files they share: 1.15, 1.19, 1.20, 1.22, 1.23, 2.23, 3.6, 3.7. The marks "(proposed wording)" are gone from the project.
- Decisions: 1 to 5 in section 11, 6 and 7 in section 15, 8 in section 28. The rehearsal took the simplest way in each. These notes don't record any answers.

# Rehearsal of the merges after 0.9.0 (local branch rehearsal/next-0.10, worktree .../rehearsal)

Base: origin/main d46b4cd4. IR numbers in merge order: 0020 = 28 (was 33), 0036 = 29, 30, 31 (was 30-32), 0024 = 32 (was 28), 0026 = 33 (was 29).
Each renumbering is a commit on top of the PR's own head (branches rehearsal/pr<N>-ir<M>), which is then merged.
CHANGELOG.md conflicts in every merge: each PR adds its own section heading ("Not yet released", "Unreleased, after 0.9.0", with or without "### Added"). Resolved to one "## Unreleased / ### Added".

## 1. PR 241 (0028)
Conflicts: CHANGELOG.md. No IR. Tests: test_calendar_checks, test_data_checks, test_public_api, test_docs: 159 passed.
## 2. PR 268 (0031)
Conflicts: CHANGELOG.md. No IR. Tests: test_reconcile*, test_order_ids*, live_panel, portfolio_live, two_exits...: 387 passed.
## 3a. PR 244 (0020 cash dividends), IR 33 -> 28 (31 files, see git show rehearsal/pr244-ir28)
Conflicts: CHANGELOG.md; python/weir/live.py (warmup's PanelResult: 268 feeds ids after it, 244 passes dividend=) both kept;
python/weir/orders.py LiveStrategy.update (268 normalises the time after the `_split` derivation, 244 derives `_split` and `_cash` in a loop) both kept, derivation first.
CLASH A (no text conflict): weir.reconcile on a `dividends="cash"` program raises "the model's fills give an equity of ...; this is a bug in Weir" (reconcile.py _walk builds the equity from fills and charges; a dividend is neither).
  Rehearsal resolution (design decision needed: does the record get a `dividend` kind?): refused in `_Model._refuse`, guide says so, test in tests/test_combined_features.py.
Test that breaks later: engine/src/tests.rs load_errors asserted `for v in 28..MAX_VERSION` is unread: true only while 0020 is the newest. Now loops over RESERVED_VERSIONS (empty).
Tests: Rust weir-signals all pass (225 unit + integration); Python dividends, live, ids, saved, api: 165 passed.
## 3b. PR 269 (0020 back-adjusted), IR 33 -> 28 (43 files)
Conflicts are only the renumbering done twice (stacked branch): the 269 side taken in README, design 0020, docs/rust.md, fuzz list, ir.rs, compiler.py, golden README.
Tests: Rust lib 229; Python back_adjusted, adjusted*, broker_dividends, dividends_live, events_live, saved, api: 333 passed, 1 skipped.
LATENT CLASH B (fixed here, would bite at the next IR): ir.rs GAP_VERSION = MAX_VERSION and broker.rs DIVIDEND_VERSION = ir::MAX_VERSION: when another PR raises MAX_VERSION, the engine refuses this PR's own files ("needs IR 31 or later"). Merges without a conflict. Both now 28. Tests that used MAX_VERSION for them too (adjust_tests.rs, dividend_tests.rs).

## 4. PR 248 (0030)
Conflicts: CHANGELOG; docs/_ext/weir_reference.py (the count of submodules), scripts/python_api.py (record classes), tests/api_specimens.py, tests/test_futures_rust.py (new codes): all lists, both kept.
No-conflict breaks: tests/test_docs.py `len(SUBMODULES) == 10`: 241-line in both 268 and 248 says 10, truth 12 -> replaced (at merge 5) by the set of names.
Checked by hand: 0030 labels/features on back-adjusted prices (0020): refused where the offset matters, right value for (lead(a,5)-a)/close over a difference roll, both engines.
Tests: labels, label_leaks, ml, predictions, triple_barrier, api, docs, futures_rust: 256 passed, 1 failed (the count above).

## 5. PR 249 (0027)
Conflicts (18 files, all "both kept" lists except): python/weir/sweep.py (249 passes ctx.recorded, 248 adds an except), python/weir/orders.py import line. README: two new sections in one place.
CLASH C (no text conflict): TrainingSet.frame (0030) doesn't know datasets: frame(ds) raises a TypeError that doesn't name the dataset, and a plain frame that holds the locked holdout trains a model on it with no W0927 and no ledger line.
  Rehearsal: labels.py frame() calls ledger.enter/done as a run of the features. Needs the owner's yes (is an export a run?).
CLASH D: weir.reconcile (0031) backtests the log inside: with a dataset open, each reconcile() and SimBroker.fills() is written as a trial. Rehearsal: ledger.inside(), as weir replay does.
Tests after merge 5 + fixes: ledger, sweep, labels, api, docs, futures*, adjusted_rust, account_rules_rust, broker_splits, reconcile_adapters, combined: 548 passed. scripts/python_api.py: one record line depends on which specimens exist (an intent's id: 'sometimes' in 268, 'with dividends=cash' once 244's specimen is there): --rerecord of a line that isn't on main.

## 6. PR 276 (0036), IR 30-32 -> 29-31 (49 files)
Conflicts (31 files): all three order-layer files. broker.rs/engine_py.py (arg slots, flag lists, FLAG_RUN, step_bar split into fills/orders: the dividend goes after the split in `fills_after_split`), ir.rs, orders.py (10 hunks, signatures and arg order), excursions.py, run/orders.py (the 268 row helpers with 276's reasons), compiler.py (version precedence scaling > trade > sizing > dividends/gaps), docs, all NEW lists. v28_future -> v32_future; git leaves its markers with eight '<' in the renamed golden file (easy to miss).
No-text-conflict clashes:
E1 order_ids.py (0031) keeps the resting entry as a 2-tuple, 276 made it 3 (anchor, order, reason) and has reason "add": live ids of a warmup raised/were wrong. Fixed: order_ids.py _start/step.
E2 0036 trade state x 0020 dividends: the `trade` node runs the bar's fills from its own arg list (engine_py.broker_fill_args, broker.rs fill_pos, N_TRADE_ARGS_MAX 17 -> 18): it lacked `_cash`, so a strategy that reads its trade was paid NaN (no) dividends. Added after financing's. trade_tests.rs says "5 to 18 args".
E3 `trade.open_pnl` counted financing and rolls, not dividends: added (both engines).
E4 a part/leg exit took its share of the rolls' cash but not of the dividends; the walk's save/restore of state lacked `div`: added (both engines). DESIGN DECISION: the share rule (as rolls) and trades_by_entry leaving dividends out (as financing/rolls).
E5 excursions.py: "never reaches the account flatten; this is a bug in Weir" when a short's leg exit books its dividends, breaks a realized daily loss, and the rest is flattened at the leg's price (seed test_scaling 43). Fixed in _ScaledWalker._account_until. In principle possible in 276 alone through costs (0 of 89 random cases).
E6 weir.reconcile (0031) x scaling: IndexError in reconcile.py _raws (two exit slots). Rehearsal: refused by name; REFUSED list in tests/test_reconcile.py. DESIGN DECISION: support it or refuse.
E7 reconcile's requested size of an unfilled entry: now the intent's qty with size_at="decision", nothing with lot= or a series (was the constant size).
E8 compat fixtures of 0036 hash the IR text with its version line: renumbering breaks them; mapped in sizing_compat._recorded, nothing re-recorded.
Tests: 12 files around orders/dividends/ids/saved 319 passed; reconcile 3 files after E6; api/docs/adjusted/futures 365 passed, 6 skipped; combined+scaling 70 passed; Rust lib 246 passed.

## 7. PR 245 (0029 lint), no IR
Conflicts (6 files, all lists and sentences): CHANGELOG, CONTRIBUTING, docs/_ext/weir_reference.py (submodule counts again), compatibility.md, scripts/python_api.py, tests/test_docs.py (count 9 -> set of names; provisional pages 5; run_example has kinds "check" (241) and "lint").
Clashes: none beyond the counts. Tests: lint, docs, public_api: 114 passed, 6 skipped.

## 8. PR 278 (0024), IR 28 -> 32 (31 files in rehearsal/pr278-ir32)
By hand beyond the plain renumbering: fuzz_targets/programs.rs `ir_version() == 28`, tests/common/mod.rs `Kind::PanelResearch => 28`, the golden's signal name (v28_panel_cs_research is also a function name in the program).
Conflicts (35 files): version numbers and lists; cs.rs planted bugs; panel.rs (276's schedule() + 278's CsBlock columns); ir.rs scope.event list; compiler.py precedence (cs_research first); expr.py `_cs` (248's horizon refusal and 269's wording moved into 278's helpers _cs_among, _cs_adjusted); counts of kinds (31), panel goldens (16), generated programs.
No-text-conflict clashes:
F1 labels (0030) through 0024's new ops: labels.py `_across` unpacked exactly (x, by, among); `cs_reg` has (y, by, among, absorb, x1..xp): a label `cs_residual(fwd, size)` raised ValueError. Fixed: known when every y and exposure of the group is; tested against numpy OLS, both engines.
F2 leak: `by=`/`absorb=` could only be an input Category before 0024; now `by=cs_bucket(fwd, 3)` groups rows by the future without a W0108 of its own. Refused in `_cs_group_key` (W0108), as `among=` is.
F3 tests/test_labels.py EveryOp.test_the_list_has_every_op failed by design (new ops not in the list): added the five ops.
F4 engine/tests/robustness.rs: with six more kinds the seeds gave 7 regression programs (< 10). Floor kept, programs raised from 32 to 48 per kind.
F5 engine-capi/tests/c/smoke.c names the "future" golden: 276 (and 244) renamed that file without changing smoke.c; no conflict, the C smoke test fails until 278 rewrites the line.
Not a clash, a gap: factor.quantile_report isn't written to 0027's ledger (its buckets come from a recorded backtest).
Tests: cs_*, factor, saved, labels, leaks, docs, api: 324 + the fixed list test; labels again 86; Rust lib 256 and integration tests pass.

## 9. PR 252 (0026), IR 29 -> 33 (rehearsal/pr252-ir33, 32 files + 8 golden renames; future golden v30 -> v34)
By hand beyond the plain renumbering: broker.rs `check_version(29)`, tests/common/mod.rs `Kind::Stressed => 29`, `Kind::Account if g.stressed => 29`.
Undone from the branch, since IR 28 now exists: ir.rs RESERVED_VERSIONS [28] -> [], tests.rs, lib.rs, test_saved "except 28", tests/test_stressed_broker.py "unsupported IR version 28", docs/rust.md, design 0026 sect. 14, golden README, smoke.c's v28_future (now v34_future), tests/golden/v28_future + v33_future removed.
Conflicts (24 files): lists and numbers, plus broker.rs, engine_py.py, orders.py, compiler.py by meaning.
Clashes:
H1 (0026 x 0036, structure): 0036 splits the broker step into `_fill`/`_place` (Rust `fills`/`orders`); 0026 swaps the delay line at the top of the one step. The line is swapped in the fill half (before the fills, after the split and dividend) and read in the place half (engine_py `_late`; Rust before `orders`, only on priced bars). Swapping only in `_place` gives the same results but makes two of 0026's planted bugs impossible to see (tests failed): kept them.
H2 (silent, 0026 x 0036): 0036 moved orders.py's flag-params loop past the args; keeping "ours" for the conflict drops `(FLAG_DELAY, (delay,))`, and the broker then reads a neighbour's params. The conflict shows up as "one side deleted", easy to resolve wrongly.
H3 (needs a design decision): what a late order's size, lot, legs and part are, whether size_at="decision" sizes at the rules' close or on arrival, and what a rule reading its Trade sees, isn't defined. `broker_order_args` (10 args) knows none of 0036's 6 args, so without a refusal a delay would hold back the entry but use today's size, lot, legs and part. REHEARSAL: both engines and `Strategy._stressed` refuse either stress with sizing, trade state or scaling (STRESSED_PLACEMENT; Rust Broker::with_blocks), as 0026 refuses futures rolls; fragility() shows those rows as "not run" with the reason. Worst fill x scaling would also need `_scaled_walk` to price stops and adds.
H4 0026 x 0020: dividends aren't delayed, paid on the shares held; tested in both engines (4 stresses).
H5 three-way text merge kept `size=self.size` (252) against `self._given_size` (244/276) in `_stressed`: conflict; must be `_given_size`.
I (0031 x 0026): SimBroker/reconcile on the worst fill raised "... this is a bug in Weir": refused by name (reconcile.py `_refuse`, guide, test). The delay reconciles (33 single strategies of 0031's corpus x 2 delays, all clean).
0027 x 0026: fragility() on a tracked dataset writes one ledger line. OK.
API: python.txt needs `--add` (2 lines: ids of scaling adds) and `--rerecord` of one line not on main (`intents[limit entry][id]`: its condition is inferred from the specimens that exist).

## 10. Final state (rehearsal/next-0.10)
Python: 5172 passed, 18 skipped, 0 failed (194 files in 12 parts; the 18 skips are opt-in or environment). With WEIR_DOC_EXAMPLES=1 test_docs.py run separately, see below.
Rust: cargo test --workspace --release 347 passed, 0 failed. clippy -D warnings clean. Fuzz crate: cargo check only.
Docs: sphinx -W succeeds. C listing: 120 declarations hold. Python listing: agrees after --add/--rerecord. Rust listing: NOT run (cargo-semver-checks isn't installed).
Bundle: rehearsal.bundle holds rehearsal/next-0.10 and the five renumber branches (prerequisite commit d46b4cd4).

## 11. Decisions for the owner
1. Delay / worst fill with sizing, trade state, scaling: refuse (rehearsal) or define.
2. Reconciliation of cash dividends and of scaling strategies: refuse (rehearsal) or support.
3. A dividend with parts and legs: shared among exits like roll cash (rehearsal); trades_by_entry leaves it out.
4. TrainingSet.frame on a tracked dataset writes to the ledger (rehearsal).
5. Requested size of an unfilled entry in the reconciliation when the size is a series or a lot: NaN (rehearsal).
WEIR_DOC_EXAMPLES=1 tests/test_docs.py: 39 passed. rehearsal-tmp worktree removed. Bundle prerequisites are commits on main (7, all ancestors or merged parents).

# Part b: rehearsal/next-0.10-b (from ff46364e; worktree rehearsal-b, bundle rehearsal-b.bundle)

## 12. Very large data (0032, 07bb51ff), no new IR version
Conflicts by meaning: the Rust `Run` of batch.rs and panel.rs needs both 0036's schedule/region values and 0032's kept state (per lane in the panel); `CsBlock::new(n, scratch.cols)`.
Not flagged by git, fixed here:
- engine_py.py `_region_columns` (9007): the feedback region built its kernels anew for each chunk. It keeps them now (`("region", region[0])`), passed by name only when there are chunks, because 0036's planted-bug test replaces the function with one that lacks the argument.
- chunked.py: kept rows knew two exit slots, not legs, parts and adds (`SCALED_FILL_COLUMNS`, 1068); cash dividends (`_cash`, `actions=`) were neither derived nor read nor given to the results (`_panel_actions`, 2054); the hidden outputs of cs operators leaked and W0921/W0922 were lost (`_Groups`, 1539); the W0934 call used an argument 0036 removed; W0949, W0952-W0954, W0956, W0957 were never given (`_BrokerFacts`, 1337); W0955's label on a panel differed from the whole backtest's.
- ledger.py `refuse_files` (2377), called at chunked.py 1756: a chunked read of a tracked dataset's file was unrecorded and read the locked holdout. Refused here (rehearsal choice).
Known, not fixed: `weir.chunks([...])` of frames taken from a tracked dataset is still not recorded or stopped; `read_parquet(folder)` fails with pyarrow's "Parquet magic bytes not found" when a `.weir` ledger lies in the folder; `weir.research.random_entry_control` on a ChunkedResult ends in an AttributeError (0032's own gap); ChunkedResult has no `trades_by_entry`.
Memory: measured peak / `about` estimate, Rust engine, 100,000-row chunks: one instrument (2M rows) plain 0.76, delay=60 with worst fill 0.74, adds+parts+legs+dividends 0.57; panel (3,000 instruments, 1.8M rows) plain 0.49, delay 0.54, adds+parts+legs+dividends 0.74, cs regression+bucket+winsorize 0.35. The estimate stayed above the peak in each, so the formula is unchanged. Not measured: 16 adds, 64 bars, 16 exposures, the Python engine.

## 13. TradingView importer (0033, PR 256, 1b1347ff), no IR version
Conflicts: CHANGELOG, docs/_ext/weir_reference.py (L and P code lists), __init__, __main__, python_api.py, api_specimens.py, test_docs.py, tests/api/python.txt.
Not flagged by git, fixed here: weir_reference.py had `all_explanations` twice, the later one without the P codes, and the example pattern without L.
Against 0036: pyramiding, close_entries_rule, qty/qty_percent and several exits are still refused (P0302, P0303, P0307), never dropped silently; with --partial the file names what is left out. The refusals said that Weir's broker can't do it, which 0036 makes untrue: reworded (pine/orders.py 127, pine/diagnostics.py P0302/P0303, golden P0302.txt, a message text only). Still outdated: design 0033 lines 173 and 689, and the end of P0307's explanation.
23 of the 24 example scripts translate; all 23 give the same results in chunks and whole on both engines, the same under delay=3 on both engines, no lint finding and no W0949/W0952/W0956/W0957.

## 14. Final state of part b
Python: 12 parts, 5447 tests passed after one fix, 20 skipped. After the last two fixes (engine_py.py, weir_reference.py) only the nearest tests ran again.
Rust workspace, clippy -D warnings, sphinx -W, WEIR_DOC_EXAMPLES=1 test_docs, Python and C listings: pass. tests/api/python.txt: `weir lint` lines moved by `--add` (order only). Rust listing not run.

## 15. More decisions for the owner
6. Chunked runs on a tracked dataset: refuse (rehearsal) or record and hold back the holdout; and what to do with frames of one given to `weir.chunks`.
7. Should the importer translate pyramiding, partial exits and several exits now that the broker has them? (rehearsal: no)

# Part c: rehearsal/next-0.10-c (from 9731d247; worktree rehearsal-c, bundle rehearsal-c.bundle), head d576a187

## 16. New heads
0036 cac57b09 (docs/rust.md: kept the merged text, so "saves as IR 29, whatever else it has" stays; the PR now says "at least", which is also true with 0024's operators, IR 32). 0033 6312a376, no conflict. 0032 32ba15b7: chunked.py, its `_parquet` replaces my `_file_source`; it fixes the unread folder with a `.weir`, and an attribute a chunked result lacks now says how to get it. 0024 7a84a8f4: CHANGELOG, README, rust.md, only "(proposed wording)" removed. 0029 be68506d, no conflict.

## 17. Review findings, one commit each with a test
- 4f2169e7 trades.dividends: `size_used` (orders.py, Result and PanelResult). Belongs to whichever of 0020 and 0036 merges second.
- 13c16549 reconcile.py `_entry_size`: `size_used`; a size series gives NaN (it gave the decorator's default, 1). Second of 0031 and 0036.
- ff1ef4fa an exit cut by the volume cap takes its share of the dividends, both engines. Nothing on main changes (bit 4 isn't on main). It moves `exit_pnl` between the fills of one trade; the trade's P&L is the same. PR 244's own goldens v28_dividends.golden (9 values) and v28_dividends_panel.panel-golden (6 values) are re-recorded: they aren't on main. A futures roll's cash with capacity isn't shared: that is on main. Can go into PR 244 itself.
- ca456ef8 the locked holdout in chunks (ledger.py `refuse_files`, `ChunkWatch`). Second of 0027 and 0032. By file: ledger beside it, realpath, hard link in the same folder, a folder that is a dataset, an open dataset, a record with one of its files gone; `recognise(False)` doesn't switch it off. By rows: each chunk against the open datasets' samples, added up; no output file is left. With `recognise(False)` the rows aren't compared, which the ledger says.
  Still past it (as with plain frames, 0027 §4.7): a copy, or frames, when the dataset isn't open; `ledger_dir=` not open; changed values or renamed columns; one instrument cut out of a panel (a plain frame of it isn't recognised either); a stretch without a sampled row.
- 3c9f0f45 P0301, P0307 and design 0033; golden P0301.txt (message only, not on main).

## 18. Memory, measured / `about`, 100,000-row chunks, with fills given
One instrument (2M rows): plain 0.75, delay 0.75, adds+legs 0.58, part() every bar 0.71, the same with 16 adds, legs and dividends 0.90, a trade every 6 bars sold in 3 parts 1.18. Panel (3,000 instruments, 1.8M rows): 0.42, adds+legs 0.57, part() every bar 0.43, with 16 adds 0.60, 6-bar trades 0.56, cs operators 0.28. All below 1.5; formula unchanged. A 2M-fill run takes 1.3 to 1.7 GB, and `memory=` can't foresee it. d576a187 adds a test.

## 19. Final state of part c
Python 5470 passed, 20 skipped, 0 failed (16 parts). Rust workspace 359 passed. clippy -D warnings, sphinx -W, WEIR_DOC_EXAMPLES=1 test_docs, Python and C listings: pass. The reviewer's chunkfuzz.py on 148 new programs: no difference. Rust API listing not run.

## 20. Proposed wording, new in part c
README (trade.open_pnl), `Trade.open_pnl` docstring; design 0020 §14 (two sentences), 0027 §4.7 "Backtests in chunks", 0032 "Tracked datasets", 0033 (lines on `Trade`, P0302, out of scope); docstrings of `read_parquet` and `recognise`; the two ValueErrors "... is a tracked dataset: a backtest in chunks can't be recorded in its ledger, nor keep a holdout locked. Give the dataset itself, ..." and "these chunks hold rows of ..."; explanations P0301, P0307, P0301's help line and label "the importer doesn't translate it".

# Part c, follow-up: head c4ad04ae

## 21. New heads
main dc6906d4 (no conflict), 0033 015acbdd (no conflict), 0026 62b0bec4 (CHANGELOG, rust.md: "(Proposed wording)" removed), 0032 de1222a2 (CHANGELOG, the same), 0036 f646c617 (rust.md, orders.py; its merge is commit df4374ab, titled "docs/rust.md: the new file versions ..."). `Trade.open_pnl` keeps "(Proposed wording.)": its sentences on cash dividends are the rehearsal's. docs/rust.md: IR 29, 30, 31 and 33 are "saves as IR N at least"; the lines of versions already on main keep "whatever else it has".

## 22. c4ad04ae: a false refusal, belongs with ca456ef8
`ChunkWatch(whole)`: when the columns read agree with an open dataset, a Parquet source is read again in batches of 65,536 rows with every column the samples know (also those `columns=` leaves out; `filters=` applies). It is refused unless sampled rows are found there with other values; if none can be found again, the refusal stands. That is the rule of a whole frame. The second reading happens only just before a refusal, and stops early for a true copy.
Test: `test_a_file_that_shares_one_column_is_not_the_datasets` (2h left, 2h right, daily, other data with the same closes; one instrument and a panel; four ways to read). Copies, the locked rows alone, a copy without a column, without times or with times in a column stay refused with a one-column program.
Not covered, as with a plain frame: a frame holding only the shared column (`weir.chunks` of `df[["close"]]`) is still refused, where the whole run gives W0927.

## 23. Checks
Python 5473 passed, 20 skipped, 0 failed (16 parts). sphinx -W, WEIR_DOC_EXAMPLES=1 test_docs, Python listing: pass. No Rust or C source changed since d576a187, so their tests weren't run again.

## 24. Proposed wording, new
Design 0027 §4.7 "Backtests in chunks": the sentence "A Parquet file is read again before it is refused, ..." and, in "Not noticed", "a hard link in another folder".

# Part d: rehearsal/next-0.10-d (from c4ad04ae; worktree rehearsal-d, bundle rehearsal-d.bundle), head 2d250846

## 25. Merges
- e91fc9bf: 0032 5e34d75f (one line in tests/test_public_api.py), no conflict.
- b2fdf3c9: 0034 3fef0151 (PR 254). 18 text conflicts. To redo with a newer head, in the worktree at e91fc9bf: `. ../rhb-tools/m.sh; m <head>; python ../rhb-tools/merge0034.py`, then commit and cherry-pick the two commits of section 26. Redone once: the same tree.
  Only run/orders.py needed thought: 0034's `link` of a stop or target goes into `_order_row(it, oid, anchor)`, which 0031's `order_ids.py` overrides (it gives the id alone).
- W0947, W0985 and W0986 are 0034's alone; no explanation is defined twice. Guides index: connectors after paper-trading.

## 26. Combination faults, fixed (one commit each, with tests; both belong to whichever of 0034 and 0036 merges second)
- 9542faca, a real broker's run sent wrong orders, silently:
  - `Orders(size=units(20))` sent 1 unit (the decorator's default), a size series too; `lot=3` on 10 units sent 10 for the model's 9. The run read `size`, not 0036's `size_used`. A fixed size in the rules now works; a series and a size that isn't whole lots are refused.
  - `pyramiding=`: adds were never sent. `part()`: the whole position was closed. Several `leg()` targets: each was sent for the whole position. All refused now (run/checks.py). So no stop has to follow a part at a broker, and the "stops cover the position" check never meets one.
- 2d250846, `max_order` and `max_order_notional` read the same wrong size and skipped adds, on paper too and in `Limits.check`. They now read `size_used`, whole lots, the intent's `qty` with `size_at="decision"`, and each add. A series (or `risk()`) worked out at the fill is refused; with `size_at="decision"` both work.

## 27. What was run on SimExchange (tools rhb-tools/probe34.py, p1.py to p4.py)
Fills equal to the model's, equity equal to the backtest's, replay and reconcile clean: trade state, one leg, a fixed `Orders(size=)`, `size_at="decision"`, whole lots, delay 1 and 3, sleeves with cs operators and trade state, a portfolio on `cs_bucket`; 48 random strategies (24 under delay, 24 with decision sizing and a lot). With partial fills, rejects, cancels, latency and lost connections: the record's book is the exchange's. On paper, cut five times and continued with limits: the same files, also with adds, parts and legs.
Refused by name before this work: cash dividends (they bring splits), futures chains, `worst_fill`.

## 28. Decision for the owner
8. `size_at="decision"` knows an entry's quantity when it is sent, so percent, money, risk and series sizes could run at a real broker. 0034's desk sends one fixed size. Rehearsal: refused, and the message says so. The same for adds, parts and legs: a phase of its own.

## 29. Checks
Python 5673 passed, 20 skipped, 0 failed (20 parts). sphinx -W, WEIR_DOC_EXAMPLES=1 test_docs, WEIR_API_LISTING=1 test_public_api, Python and C listings: pass. No Rust or C source changed.

## 30. Proposed wording, new in part d
run/checks.py: three refusals ("adds to its position or closes it in parts ...", "has a size that changes from bar to bar ...", "rounds its 10 units to whole lots ..."), and "a run at a real broker sends one fixed quantity" for `size_at="decision"`. run/limits.py: the refusal of a size series. docs/guides/paper-trading.md: the `max_order` bullet (three sentences) and the list of what a broker can't be sent.

# Part e: rehearsal/next-0.10-e (from c4ad04ae; worktree rehearsal-e, bundle rehearsal-e.bundle), head 0ef8f63d

## 31. Merges
- fa4cba2d: 0034 b28a6164 (PR 254). The same 18 conflicts, resolved by `merge0034.py` unchanged.
- 884453ff: 0032 5e34d75f, no conflict.
- e393ff2b (was 9542faca): one conflict, the guide's list of what a broker can't be sent; both lists kept. 66b3a16d (was 2d250846): no conflict.

## 32. Adapted, and how 0034's news meet 0036
- max_contracts at the start read `program.size`, which is 1 when the rules give `Orders(size=)`: a size of 20 under `max_contracts=5` passed. It now reads `size_used`, the quantity that is sent. In e393ff2b, with tests (size in the rules, whole lots, `size_at="decision"`, and a size equal to the limit, which runs).
- Series sizes, sizes that aren't whole lots, adds, parts and legs are refused before that check, so it never meets them.
- The shared cap of a reversal: the venue's fills are the model's for no lot, lot 5 and lot 0.1, both `size_at`, caps 25, 17, 12, 9, 6.3 and 4. What closes takes any quantity, what opens is whole lots. Test in 0ef8f63d.
- `partial`, `doubt`, and the refusals of max_drawdown=, equity daily_loss= and realized daily_loss= with reversals: nothing to adapt.

## 33. 75442f3f: a paper run begun before the merge
More failed than the portfolio. Runs begun on main dc6906d4, both calling themselves 0.9.0:
- a portfolio, also with splits: no attribute 'dividends' (0020);
- a strategy with entries that rest (limit, stop_limit): "doesn't have all the bars ... (tuple index out of range)" (0036: an entry's record has three fields, it had two).
Fix: the snapshot's own format number (run/state.py `VERSION`) goes from 1 to 2. An older snapshot isn't used, and the run is worked out again from its journal, as after a Weir update. Runs cut at three places (six programs) go on, replay is clean, and their files equal an uncut run's. The cost is one slower start per run.
Belongs to whichever of 0020 and 0036 merges first; if they are released apart, each needs its own step of the number.

## 34. Reviewer's scripts on 0ef8f63d's code
- capflip.py: venue = model at caps 9, 6.3 and 4. maxc.py: refused by name. cont.py (extended copy rhb-tools/pg/cont2.py): all go on.
- brok.py 0-170 and 5000-5170, portfolios 0-120, 9000-9040 with crashes: no silent difference, none unexplained, model equity = backtest. 14 strategies differ and say so (`apart`): a volume cap or margin that only the fill bar knows, 0034's choice 42.
- forms.py: each form runs as the model or is refused by name; "margin, size over the account" differs and says so.

## 35. Checks
Python 5687 passed, 20 skipped, 0 failed (21 parts). sphinx -W, WEIR_DOC_EXAMPLES=1 test_docs (39), WEIR_API_LISTING=1 test_public_api (21), Python listing (4993 lines), C listing (130): pass. No Rust or C source changed in part e, so their tests weren't run.

## 36. Taking 0034's last commit, 046698b9 "Send nothing where a volume cap is zero" (PR 254's head, one commit on b28a6164)
NOT in the branch. Without it, a reversal on a bar with no volume differs from the model on -e (`apart` is written).
In the worktree rehearsal-e, at 0ef8f63d:
    git fetch origin refs/pull/254/head     # expect 046698b98e18749d23a9427a1272f88d1eb7fbf1
    git merge --no-ff -m "Rehearsal: merge the trading safety limits' last commit (PR 254, 046698b9)" 046698b98e18749d23a9427a1272f88d1eb7fbf1
No conflict, nothing to adapt; resulting tree e4c2f00fdb0a1d9a638cea17e3667005ee39faad. Tried on an exported copy of that tree: test_run_safety, test_sim_exchange, test_run_limits 187 passed; test_connectors, test_combined_features, test_docs 92 passed, 5 skipped; zero caps with and without lots: venue = model. Not run on it: the other test files, sphinx -W.
If the head is another one by then, the same commands, and run those six files and sphinx -W again.

## 37. Proposed wording, new in part e
- run/state.py, in the `restart` event: "state.json is in the format of another version of Weir".
- The guide's list in section 31 joins 0034's sentences with part d's; no new sentence.

# Part f: rehearsal/next-0.10-f (from 0ef8f63d; worktree rehearsal-f, bundle rehearsal-f.bundle), head 9605fdc2

## 38. 0034's last commit, and the final checks
9605fdc2 merges 046698b9 as section 36 says: no conflict, nothing adapted, the tree section 36 names.
Python 5688 passed, 20 skipped, 0 failed (22 parts). sphinx -W, WEIR_DOC_EXAMPLES=1 test_docs (39), WEIR_API_LISTING=1 test_public_api (21), Python listing (4993 lines), C listing (130): pass.
Zero-volume reversal at SimExchange, both `size_at`, no lot, lot 5, lot 0.1: the venue's fills are the model's, no `apart` or `partial`.
No Rust or C source changed since d576a187 (section 19: workspace 359 passed), so their tests weren't run again. Rust API listing never run.

# Part g: rehearsal/next-0.10-g (from 9605fdc2; worktree rehearsal-g, bundle rehearsal-g.bundle), head 80c2a28e

## 39. Texts corrected after the wording check
No behaviour changed: the same programs are refused and accepted. Commits:
- b1f26400: docs/rust.md line 331, the op tags of the snapshots. The renumbering of 276 (dd0f3fd4) had changed them as if they were IR numbers. They are 30 to 33 again, as in engine_py.py `_TAGS`.
- b61a8dc0: README, CHANGELOG and `saved_ir` say "at least", or "the newest of what it uses" (a strategy that adds to its trades and uses `cs_bucket` saves as IR 32, not 31). One "or" too many in docs/rust.md line 529.
- c1f9b35a: 0033, exits at a distance in ticks can be written with `Trade`. Four marks removed.
- edb4d307: 0027, a run in chunks is refused when at least half of the sampled rows agree. Marks removed, 0032 too.
- b80f6712: 0020, no "provisional number" and no "when it merged". Marks removed.
- 01e010f7: limits.py names the limit that was set; checks.py has one message for a size that isn't whole lots and one for a lot read from an input; the guide says the same.
- cab04f5b: STRESSED_PLACEMENT in one sentence, without design numbers. The report still repeats it per row: saying it once would change the report's layout for every other reason too. Rust's own text (broker.rs line 1275, hand-edited files only) is unchanged.
- 11c76a1a: `Trade.open_pnl` and its README line. Marks removed.
- 27bb5cd3: README, one sentence each on fragility and tracked datasets.
- 2166d00d: CHANGELOG, back-adjusted programs: "file format 33 too" was left from before the renumbering of 269; it is 28.
- 80c2a28e: paper trading guide, a lot read from the data is refused at a broker too.
Tests changed: only tests/test_combined_features.py (not on main): three expected texts, and one case more (both limits set).

## 40. Checks
Python suite on 27bb5cd3: 5688 passed, 20 skipped, 0 failed (22 parts). The two commits after it change one CHANGELOG paragraph pair and one guide sentence.
On 80c2a28e: test_docs with WEIR_DOC_EXAMPLES=1 39 passed, sphinx -W clean. On 27bb5cd3: WEIR_API_LISTING=1 test_public_api 21 passed, scripts/python_api.py agrees (4993 lines), scripts/c_api.py 130 declarations. No Rust or C file changed, so the Rust tests were not run again.
# Review of the combined branch ff46364e (31 Dec): apply at the real merges
- 0036 alone: leg() reading trade (sent to 0036 thread, PR 276), 10-27% slower plain programs (same).
- 0020 x 0036: trades.dividends reads strategy.size.point_value; must be size_used (orders.py:4485, 4728). Repro pv.py: contracts(2, point_value=50), dividend 0.5: 50.0 with size in the decorator, 1.0 with Orders(size=).
- 0031 x 0036: reconcile.py:549 _entry_size reads program.size; must be size_used. Repro rq.py: units(10): requested 1.0 instead of 10.0.
- Minor 0020 x capacity: a capacity-cut exit leaves the whole dividend in trade.open_pnl; part()/legs share it. Align or document.
- Minor: open_pnl docstring and README:971 should say dividends are included.
- Fine: 870 random programs, 313 label sets, 130 files of main's load the same, no merge damage. Scripts: rev-combined-scripts.
# Review of the combined branch 9731d247 + PR 276 fix (31 Dec)
- MUST before merging 0032 after 0027: a locked holdout can be read in chunks without record or warning: weir.chunks of the dataset's frames, read_parquet of a copy or hard link; a symlink when the dataset isn't open. Fix: compare each chunk with the open datasets' samples and refuse; realpath for the lookup (ledger.py:2377, chunked.py:1756). Repro led.py.
- 0032 alone (sent to its thread): memory estimate ignores fills (1.85x plain portfolio; 8.7x with part() every bar), dates' time zone in W0931/W0933, AttributeError texts, .weir in folder.
- 0033 x 0036: P0301 untrue (Trade reads the position): pine/orders.py:22, analysis.py:934, 1139, diagnostics.py:222; P0307's ending; design 0033 lines 173, 689.
- Merge 256's newest head 6312a376, not 1b1347ff. cac57b09 conflicts only in docs/rust.md: keep the merged text.
- Fine: 320 programs chunked = whole, 296 saved files, 284 lookahead checks, 1,424 Pine scripts same translations. Scripts: chunkfuzz.py, led.py, mem.py, mem2.py, pinecmp.py.
# After rehearsal-c (d576a187)
- docs/rust.md: use "saves as IR N at least" (approved by the owner 31 Dec), not "whatever else it has".
- ff1ef4fa (dividend share of a volume-capped exit) can go into PR 244 itself; re-records two of that PR's own goldens: needs the owner's yes with the merge wording.
- Heads to merge after 0.9.0: 0024 7a84a8f4, 0026 62b0bec4, 0029 be68506d, 0032 de1222a2 (#280), 0033 015acbdd, 0036 f646c617 (these add only texts to what was rehearsed). 0034 not rehearsed yet.
