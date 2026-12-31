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
# Review of the combined branch ff46364e (31 Dec): apply at the real merges
- 0036 alone: leg() reading trade (sent to 0036 thread, PR 276), 10-27% slower plain programs (same).
- 0020 x 0036: trades.dividends reads strategy.size.point_value; must be size_used (orders.py:4485, 4728). Repro pv.py: contracts(2, point_value=50), dividend 0.5: 50.0 with size in the decorator, 1.0 with Orders(size=).
- 0031 x 0036: reconcile.py:549 _entry_size reads program.size; must be size_used. Repro rq.py: units(10): requested 1.0 instead of 10.0.
- Minor 0020 x capacity: a capacity-cut exit leaves the whole dividend in trade.open_pnl; part()/legs share it. Align or document.
- Minor: open_pnl docstring and README:971 should say dividends are included.
- Fine: 870 random programs, 313 label sets, 130 files of main's load the same, no merge damage. Scripts: rev-combined-scripts.
