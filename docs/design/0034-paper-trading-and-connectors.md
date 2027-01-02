# Design: paper trading and a broker connector interface (`weir run`)

Status: **Approved** (owner, 11 Dec 2026): every recommended answer of §12 accepted, with one change, no Alpaca paper account (§12, decision 3). Proposed in LUC-97 (8 December 2026; revised 9 December after review: real brokers take only entries whose quantity is known at the decision, brackets go out linked and reduce-only and follow the book, executions are de-duplicated before the book is computed, the halt command works on a hung runner, a tolerance on the bar clock, stated rules for re-sending after a restart, 0031's W0946 and send suffix, OANDA as the reference connector, and §12's questions for the owner). **Phase 1 built** (the runner on replayed bars; LUC-167, §13). **Phase 2 built** (restarts and live feeds; LUC-179, §14). **Phase 3 built** (limits, the contract and the simulated exchange; §15). It builds on the live paper mirror of the order layer ([0014](0014-order-layer.md) D2) and of the portfolio broker ([0015](0015-portfolio-broker.md) D13, §13), the Assembler ([0004](0004-cross-sectional.md) D6, §11) and snapshots ([0006](0006-rust-api.md) D7, §10, §11). Its paper fills are whatever the broker model fills, so they include the approved capacity model ([0021](0021-capacity.md)) and margin model ([0022](0022-margin.md)) once those are built. Its fill record is the one the fill-reconciliation design reads ([0031](https://github.com/Dodaflop1/weir/pull/125), LUC-92, proposed, not on `main` yet). **It needs no engine change:** no new op, no IR version, no kernel state, no snapshot format change (D17). Warning codes **W0947** and **W0948** are this design's; W0949 was allocated to it and is handed back unused (§9).

## 1. Problem

A live strategy in Weir is an object with an `update` method. Each bar it returns the orders to have working (`intents`) and the fills the backtest makes (`expected_fills`), and `backtest(live.log)` reproduces both bit for bit. Nothing calls `update`, and nothing sends an intent anywhere. Every user writes the loop around it:

- **Bars in.** Fetch or receive bars, decide when a bar is final, decide what to do with a late or missing one, and feed them in order.
- **Orders out.** Turn intents into the venue's orders, without sending one twice after a retry or a restart.
- **State.** Keep the strategy's state, the bars it saw and the orders it sent across restarts, so that tomorrow's process continues today's.

That loop is where live trading goes wrong: an order sent twice, a bar used before it closed, a restart that forgot a pending order, a key in a log. Weir's guarantees stop at the edge of `update`, so today none of them covers the loop.

The closest thing in the repository is the bull-flag shadow run ([case-studies/bull-flag/](../../case-studies/bull-flag/), `shadow.py` and `shadow_daily.sh`). It feeds each session's bars through `strategy.live(universe=...)`, requires `backtest(live.log)` to equal the live run bit for bit (exit code 2 if not), and keeps an append-only ledger with a commit record, revisions, a lock and the rules' fingerprint. It is 1,279 lines written for one study, it runs once a day after the close, it has no restart inside a session and it sends nothing. Each of its parts is something every user needs.

**Goal:**

1. **Paper trading:** `weir run strategy.py --paper`. One runner that feeds live or replayed bars to a strategy or portfolio, fills its intents with the backtest's own broker model, and keeps a ledger. No broker account, no keys.
2. **A connector interface:** a small, broker-neutral contract (bars in, orders out, fills back) that a real broker plugs into, with one reference connector.

And every guarantee kept: a run replays bit for bit as a backtest; the tick path's no-allocation and no-panic promise is untouched (the runner is around the engine, not in it); real fills never reach the model (0031 D1).

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | What fills a paper order? | **The model's own expected fills. The paper broker is the mirror, not a second simulator.** The broker is already a node of the program (0014 D3), so a paper run's fills are `step.expected_fills`, its positions the model's, its equity the model's. The paper broker only writes them down, as executions in 0031's record with `book="paper"`. Whatever the model fills (next open, brackets, 0021's caps and impact, 0022's liquidations and funding) is what paper fills, with no code written twice. | **A separate paper matcher** on quotes or ticks: a second fill model, so paper and backtest would differ by construction, which is the gap Weir exists to close. A matcher that is independent on purpose belongs in the tests (D16), where differing from the model is the point. |
| D2 | The loop | **One single-threaded loop for replayed, paper and real runs, with a fixed order per closed bar (§3.1):** write the bar to the journal, `update`, check the limits, write the step, send orders, write the snapshot. Replay, paper and real differ only in the bar source and the broker plugged in. The runner is a library (`weir.run.Runner`) and `weir run` is a thin command over it. | (a) **A callback framework** (`on_bar`, `on_fill` written by the user): the user's code is back inside the loop, and the order of effects is theirs again. (b) **Threads or asyncio in the core:** the order of effects would depend on scheduling. A connector may use threads inside itself; it hands events to the loop through one queue (D5). |
| D3 | What a run guarantees | **`strategy.backtest(bars journal)` reproduces every step of the run bit for bit:** every output column, intent, order id, expected fill, trade and equity value, across restarts. `weir replay RUN` checks it, and `weir run` checks it itself at the end of every session and on a clean exit (exit code 2 if it fails, as the shadow run: a difference is a Weir bug, and nothing more is written). The limits' decisions replay too (D11). A second, weaker check, `weir replay RUN --against DATA`, compares the journal with data fetched again later and **reports** the bars that differ, were missing or were revised: that is a data finding, not a failure. | Trust the construction without checking each session: the argument is 0014's, but the check costs one backtest of the day's journal, and the shadow run already makes it every session. A guarantee that is checked where it is used is worth more than one that is argued. |
| D4 | What a run keeps | **A run directory, append-only, local** (§3.2): the manifest (the program's fingerprint, Weir's version and engine, the configuration without secrets), the bars journal, the Assembler's closes and late ticks, the steps (intents and expected fills), the trade ledger, the execution record in 0031's format, the events (starts, halts, missing bars) and the snapshot. One writer at a time (the shadow run's OS lock). A run is tied to its program: another fingerprint is refused (exit 5), as the shadow run's pinned fingerprint and 0006's `WrongProgram` do. Weir gives the directory a `.gitignore` containing `*` (0031 D11). | (a) **A database:** a dependency, and nothing a person can read or repair by hand. (b) **Push to a data branch, as the shadow ledger:** right for a public pre-registered study, wrong as a default for something that will hold an account's fills. A user can still commit a paper run's ledger themselves. |
| D5 | The connector contract | **Two small roles, a `BarSource` and a `Broker`, each a Python protocol (§4.2).** A bar source yields **closed** bars, labelled by their start in UTC µs (0003; a bar's end is its start plus the declared `bar`), and serves history for warm-up and backfill. A broker takes `submit(order)`, `cancel(id)`, reports executions, order outcomes and charges as events, and answers `open_orders()`, `positions()`, `account()` and `time()`. `submit` is **idempotent on the client order id**, which is 0031 D3's deterministic id as sent (`base.N`). Both hand events to the loop through `poll()`. A venue that does both implements both; a user with their own data plugs it into any broker. | (a) **One fat interface:** paper trading with a live feed would need a fake broker class per feed. (b) **Async-only:** forces an event loop on every caller and on the tests. (c) **Wrap an existing multi-broker library:** a large dependency whose order model (its own rounding, retries and order ids) sits exactly where D6 allows no logic. |
| D6 | What a connector may not do | **A connector translates and transports. It decides nothing.** It may not: change a quantity, price, side, type or time in force; round to a lot or tick; split or merge orders; retry a submit under a new id; choose a fallback order type; drop, reorder or aggregate executions; fill in a missing bar, forward-fill, resample, adjust for splits, or deliver a bar that hasn't closed; read or write the model; log a secret. It declares its **capabilities** (order types, time in force, reduce-only orders, linked orders where one cancels the other, amending a working order, short selling, fractional quantities, tick and lot per instrument, a venue-side dead-man, the id's maximum length). **The runner checks them against the strategy when the run starts and refuses what the venue can't express exactly** (§3.6); nothing is approximated at send time. A conformance kit (D16) tests every rule. | Let connectors "adapt" orders to the venue (round the quantity, turn a stop into a stop-limit): each connector becomes a small execution algorithm nobody backtested, different per venue, and the account stops trading the model without anything saying so. |
| D7 | Restarts | **A snapshot after every step, and the bars journal written ahead of the model (§3.3).** A restart restores the snapshot, replays the journal's bars after it through `update`, checks the replayed steps against the journalled ones (exit 2 on a difference), then backfills the bars it missed from the source's history through the same path. Orders are re-sent by id, which the venue or the connector de-duplicates. A full replay of the journal from the start must give the same snapshot bytes (tested), so the snapshot is an optimisation, never the only copy. The prototype (§7) killed a run 144 times at four kinds of points and always ended with the same steps, journal and snapshot bytes. | (a) **Replay only** (`warmup(journal)`, 0004 §11): correct and simpler, and the fallback when a snapshot is refused. It costs the whole history at each start: 0.3 s for 1,440 cross-sections in the prototype, against 0.8 ms to restore. (b) **Snapshot only, no write-ahead:** a crash between the model's step and the snapshot loses a bar the model has already traded on. |
| D8 | When a real account doesn't hold what the model holds (the start, a restart after downtime, a missed fill) | **Per instrument, the runner sends the model's orders only while the book is in sync, and it never chases (§3.5).** In sync means: both are flat, or the book's position has the model's sign and is no larger. The book is computed from executions with duplicates removed (§3.1). An instrument starts out of sync and joins at the first step where the model is flat with nothing pending or resting, and the book is flat. Out of sync, the only order the runner may send is **reduce-only**: close what the book holds and the model doesn't (reason `sync`). A portfolio joins at its first rebalance, sending target units minus the book's. Each instrument that leaves sync is counted and warned with **0031's W0946** ("the account isn't trading the model", one code for that condition, 0031 D9), raised here while the run is live; `on_divergence="halt"` stops the run instead. The model is never changed to match the account (0031 D1). **This applies to real brokers only: in a paper run the book is the model.** | (a) **Adopt the account** (set the model's position from the venue's): the model would depend on something outside the journal, so D3 could not hold. (b) **Chase** (buy what the model holds and the book doesn't): enters a trade late, at another price, with the model's stop: a trade nobody backtested. (c) **Halt on any difference** as the only behaviour: one rejected order among fifty instruments stops everything; it stays available as the option. |
| D9 | Clocks | **The model sees one clock: the bars' own timestamps. The wall clock is used for three things only, each journalled:** when the Assembler closes a cross-section (its deadline, 0004 D6), the dead-man timer (D11), and when an order was sent. A replay reads those decisions from the journal and needs no clock. In a replayed run the runner's clock is simulated from the bars' arrival times (their end, unless the file has an `arrived` column), so the same Assembler code runs. At the start, and then hourly, the runner compares its clock with the venue's `time()` and refuses to trade beyond `clock_tolerance` (2 s by default). **A bar whose end is after `now + clock_tolerance` is refused as an error; one whose end is within the tolerance is held until its end has passed on the runner's clock, then processed on time** (§3.7), so a clock a fraction of a second slow delays bars instead of dropping them. A paper run on a source with no clock of its own can't check its skew: the manifest says so, and the hold rule still applies. | Let the wall clock into decisions (for example "skip the first minute after the open" read from `time.time()`): not reproducible. Time rules belong in the strategy, on bar timestamps (0003), where the backtest sees them. |
| D10 | Late and missing bars | **A late bar is dropped and reported, as today (W0903, 0004 D6). A missing bar is absent: the model doesn't step on it, exactly as a backtest of data with that gap.** With `bar=` and a calendar (0018's) the runner knows which bars to expect, counts each one that never came and warns once per session (**W0948**). **History is never rewritten:** a bar that arrives after a later one was processed is late, whatever its source (a backfill included), and a revised bar is ignored and counted. What the model did is what the journal says. | (a) **Insert a late bar and recompute:** live would have acted on a state it then changes, so no replay could match what was sent. (b) **Forward-fill a missing bar:** an invented price, and a fill at it. (c) **Stop on any gap:** thin stocks miss minutes all day; the dead-man timer (D11) covers a feed that has really stopped. |
| D11 | Limits and kill switches | **Fuses, not sizing. A limit never changes an order: it halts the run (§3.4).** Three limits and an operator switch: **`max_order`** (quantity or notional of one order, at the decision close); **`max_loss`** (the model's equity against the run's start, or the session's start; with a real broker also the venue's reported equity); **`dead_man`** (no bar processed for a stated time while the calendar says the market is open; and, where the venue supports it, a venue-side timer the runner keeps renewing); and **`weir halt RUN`**, which asks the running loop to halt and, if the loop doesn't answer, stops that process, takes over the run and halts it itself (§3.4). A halt is latched and journalled: nothing more is sent, resting entries are cancelled, protective exits stay; `max_loss` and `--flatten` also close every position. Exit code 7, **W0947**. `max_order` and `max_loss` on the model's equity are pure functions of the steps, so `weir replay` reproduces them, and `Limits.check(result)` runs them over any backtest to show where they would have tripped. **No default values:** a real-money run refuses to start without all three; a paper run warns. | (a) **Clip an order to the limit:** the model fills the full size and the account less, silently and for good. A strategy that should trade smaller says so in its sizing, 0021's cap or 0022's margin, where the backtest sees it. (b) **A max-loss rule inside the model:** rules can't read their own position (0014 D1). (c) **Default limits:** a number nobody chose, trusted because it is there. |
| D12 | Where keys live | **Outside the repository, outside the run directory, and never in a log.** A connector names the secrets it needs. The runner finds each in an environment variable (`WEIR_<CONNECTOR>_<NAME>`) or in a secrets file outside any git work tree with mode 0600 (`~/.config/weir/secrets.toml`, or `--secrets PATH`); a file inside a work tree, or readable by group or others, is refused. Never a command-line argument (process lists, shell history) and never the run's configuration. A secret travels as a `Secret` object whose `repr` and `str` are `***` and which can't be pickled; a connector calls `.reveal()` where it signs a request. The runner's log handler replaces any revealed value with `***`, and exceptions are passed through the same filter before they are printed or journalled. The manifest records the connector's name and whether the endpoint is a sandbox, and nothing about the key. Paper and replayed runs need no secret at all. | (a) **Keys in the run's TOML:** one `git add .` from being published. (b) **An OS keyring as the only store:** not present on a headless server; it can be a third source later. (c) **Trust connectors not to log:** an HTTP library's debug output prints headers; the filter and the canary test (D16) don't rely on trust. |
| D13 | Real money | **Every connector defaults to its sandbox or paper endpoint. A real-money endpoint needs two things said on purpose:** `endpoint = "live"` in the run's configuration and `WEIR_REAL_MONEY=<run name>` in the environment of that process. The run then prints and journals that it trades real money, and requires all three limits (D11). | One flag (`--live`): too easy to leave in a script or copy from a README. |
| D14 | The reference connector | **OANDA's practice endpoint is the reference connector. There is no Alpaca paper account:** the owner has declined to provide Alpaca keys (§12, decision 3). Three reasons for OANDA. (1) **It is the venue 0031 validates on first** (its question 5: the forex rule the README describes, whose gap between backtest and practice account is known), so the first connector and the first reconciliation are the same run. (2) **It can express what §3.6 requires today:** a forex strategy sizes in `units(n)`, whose quantity is known at the decision, and the venue attaches a stop and a target to the trade itself, so they are linked, reduce-only and sized with the position by construction. (3) Practice and live are one API on another host with another token, so a run is promoted by configuration (D13). An Alpaca connector stays in phase 5, for the bull flag, once entries can be sized at the decision in whole shares (§3.6): it is built and tested against a local fake of the documented API and needs no keys, and it is not validated on a paper account. The OANDA connector is built and tested the same way (D16), so nothing built here needs any key. The venue facts used here are from the vendors' public documentation as cited in 0031 and are re-checked when the connector is built. | **Alpaca first** (this document's first draft): the bull flag is the one forward test running, and a stock venue exercises sessions, the opening auction, halts and short availability. But the bull flag sizes by `percent_of_equity`, which a real broker can't be sent yet (§3.6), and 0031 validates on OANDA first. **Binance spot** (public bars need no key, a testnet, the crypto studies' venue): the natural keyless *live* bar source for `--paper` (phase 5); no shorts on spot. **IBKR:** a local gateway process and a far larger API; not a reference anyone can read in an afternoon. |
| D15 | Where connectors ship | **The contract, the paper broker, the file bar sources and the simulated exchange ship in `weir-signals`; every real venue is its own package** (`weir-oanda`), found through the entry-point group `weir.connectors`. The reference connector lives in this repository under `connectors/oanda/`, with its own version, its own dependencies and its own CI job, so the contract and its first user change in one pull request. `weir-signals` keeps one dependency (numpy) and opens no socket: a test fails if `weir.run` imports a network client. | (a) **Connectors inside `weir-signals`:** HTTP and websocket dependencies for every user, a venue's API change forcing an engine release (the Python package and the Rust crate release in lockstep), and credentials code in the core that 0031 D11 keeps free of it. (b) **A separate repository now:** the contract will move while the first connector is written; split it out when it stops moving. |
| D16 | Tests | **A simulated exchange, `weir.run.SimExchange`, that implements both roles in-process and misbehaves on request (§6):** latency, partial fills (in several pieces, bars apart), rejects, cancels, duplicate and out-of-order execution reports (also re-reported after a reconnect and after a restart), a stop and a target both touched, disconnects, a connector call that never returns, late, duplicated, missing and revised bars, clock skew, and a crash of the runner at every step boundary. With every fault off it fills from the bars by rules written independently of the engine (0014 §6's replay matcher), so its fills must equal the model's and 0031's reconciliation must come out all zeros. **A conformance kit** (`weir.run.testing`) runs the D6 rules against any connector; the reference connector runs it against a local fake of the venue's HTTP and websocket API written from the public documentation. **No keys and no network in CI:** a test fails if a socket connects anywhere but loopback. | (a) **Test against a real sandbox in CI:** needs keys, which the owner has declined, and a sandbox's outages become red builds. (b) **Recorded sessions as fixtures:** account data in the repository (0031 D11), and nothing in a recording is known to be the hard case. |
| D17 | Engine change? | **None.** The runner is Python around the existing live objects: `live()`, `update`, `Assembler`, `save_state`, `load_state`. No op, IR version, kernel, output or snapshot format changes, so the no-allocation and no-panic guarantees of the tick path are exactly today's. It uses one thing 0031 adds, the order id on intents. A Rust process can follow the same contract with `Stream` and `PanelStream`; a Rust runner is out of scope (§11). | A runner in Rust first: the Assembler and the derivation of intents are Python today (0004 §11, 0006 §8); moving them is a larger design than the loop. |

## 3. Semantics

### 3.1 One step of the loop

The loop is the same for every run. A *step* is one closed bar of a single-instrument strategy, or one closed cross-section of a panel strategy or a portfolio (closed by the Assembler's logged rule, 0004 D6, unchanged).

0. **Events.** `poll()` the bar source and the broker. Each execution, order outcome and charge is **checked against the execution record by `(book, exec_id)` before anything else**, by 0031 §3.1's rules: a row equal to one already recorded is a duplicate, dropped and counted in `events.csv`; a row repeating an `exec_id` with other fields is not recorded, and halts the run (§3.4), since the book can no longer be trusted. Only then is the row appended to the record, and the book (§3.5) updated from it. So a fill the venue reports again after a reconnect or a restart can't count twice. The set of recorded `exec_id`s is rebuilt from `fills.csv` at every start. When an execution changes the book, that instrument's protective orders are brought to the book's size at once, not at the next step (§3.5). None of this touches the model. Bars go to the Assembler (a panel) or straight on (one instrument).
1. **Write ahead.** The closed step's rows are appended to the bars journal and synced to disk, exactly as the engine will receive them (before tick conversion, as `live.log` records them, 0004 §11).
2. **The model.** `live.update(...)`, giving the step: every output column, the intents (with 0031's ids), the expected fills.
3. **Limits.** D11's checks on the step. A trip journals the halt and jumps to §3.4; nothing from this step is sent.
4. **The step is written:** intents, expected fills, the account, and any trade that closed, synced to disk.
5. **Orders.** The intents are the set of orders to have working from the next bar (0014 §3), each with the id for this bar's send (0031 §3.2: `base.N`, a new suffix every bar). The runner compares that set with what is working at the venue **by base id, level and quantity, not by the full id**: an order whose base, level and quantity are unchanged is left alone and keeps the id it was sent under; one whose level or quantity moved is amended where the venue can amend, otherwise cancelled and sent under this bar's id; a base no longer wanted is cancelled; a new base is submitted. (Compared by full id, every resting stop would be cancelled and re-placed every bar.) A market order not sent within `send_cutoff` of its decision close is not sent at all (§3.3). The paper broker accepts everything and does nothing: at the next step it writes that step's expected fills as executions (D1).
6. **Snapshot.** `save_state` (already a write to a temporary file and a rename, 0006 §11), with a small side file: the lanes' instruments in order, the step's timestamp and its position in the journal.
7. **After.** With a real broker, the book is compared with the model per instrument (§3.5). The dead-man timer restarts.

Steps 1 to 6 are in this order so that every crash has one answer (§3.3). A step is never half-visible: the model's state on disk is always the state after some journalled bar.

**Guarantee (D3).** The model's outputs are a function of the bars journal alone: steps 0, 3, 5 and 7 don't feed back into `update`. So `strategy.backtest(journal)` reproduces every step, as `backtest(live.log)` does today (0004 §11, 0014 phase 3, 0015 §13). The runner adds one thing those tests don't cover, restarts, and §6 tests it at every boundary.

**Single-instrument strategies have no log today** (only live panels keep one). The journal is that log. Nothing changes in `LiveStrategy`; the runner records what it feeds.

### 3.2 The run directory

```text
runs/bull-flag-paper/
  run.toml            the manifest: fingerprint, weir version, engine, bar, calendar, limits, connector names; no secrets
  bars/2026-12-08.csv the bars journal, one file per session or UTC day: "# weir-bars 1", t (UTC µs), instrument, inputs
  closes.csv          the Assembler's closes (t, reason, at, missing) and late ticks: its logged rule (0004 §11)
  steps/…csv          per step: equity, cash; per intent: id, instrument, reason, type, side, qty, price; expected fills
  trades.csv          the ledger: one row per closed trade (instrument, times, qty, prices, pnl, reason, stop, target)
  fills.csv           the execution record, 0031's format ("# weir-fills 1"): what the broker did; book = paper | sim | live
  events.csv          starts and stops, restarts, halts (which limit, the step, the value), missing bars, sync changes
  days.csv            one row per finished session, written last: the commit record, with the parity check's result
  state.weir-state    the snapshot after the last committed step, and state.json beside it
  .lock  .gitignore   one writer; "*"
```

- **Floats are written as their shortest round-trip decimal** (`repr`), so a journal read back gives the same bits; NaN is `nan`. The execution record keeps a real broker's decimal text as it came (0031 D2); the paper broker writes the model's floats the same shortest way.
- **Append-only, with a commit record,** as the shadow ledger: `days.csv` is written last, a row without its day's commit is ignored by readers, and a correction is a new row. Each session's files are closed and hashed into its `days.csv` row, so a later edit shows.
- **`trades.csv` is derived** from the steps (as `shadow.py` assembles trades from `expected_fills`), so it can always be rebuilt; it exists because it is what a person reads.
- **Warm-up rows are in the journal,** marked as warm-up, so the backtest of the journal starts where the run did. The ledger counts trades from the first step after the warm-up.
- **Paper runs write `fills.csv` too.** The record of a paper run is the model's fills, so reconciling it (0031) gives every order `full` and every gap term zero: the end-to-end test of both designs, and a dry run of the pipeline before any broker exists.

### 3.3 Restarts

A restart is: take the lock, check the program's fingerprint against the manifest (exit 5 if it differs), then:

1. **Restore** the snapshot with `weir.load_state` (0006 §11). If there is none, or it is refused (damaged, another format version), fall back to a full replay of the journal, and say so in `events.csv`.
2. **Replay the tail.** Journalled bars after the snapshot's step go through `update`. Each replayed step must equal its journalled step if one was written (exit 2 otherwise); a step that wasn't written yet is written now.
3. **Orders, after the tail replay and the backfill (step 4), from the latest step only.** The runner asks the broker for its open orders and recent executions (de-duplicated as in §3.1), then applies §3.1 step 5 to the latest step's working set. Earlier steps' orders are never sent late. Two rules decide what "still in time" means, and they are the same rules a slow step obeys in normal running:
   - **A market order** (an entry, an exit, a rebalance, a liquidation) is for the open that follows its decision close, so it has a cutoff: it is sent only until `send_cutoff` after that close (a tenth of the bar by default, at most 30 s; in the configuration). A crash between writing a step and sending it therefore loses the order only if the restart takes longer than the cutoff. After the cutoff it is journalled as not sent: a missed entry leaves the instrument standing aside (§3.5), and a missed exit leaves the book holding what the model doesn't, which §3.5 closes with a reduce-only order.
   - **A resting order has no cutoff.** A protective stop or target is re-placed whenever the book holds a position and the venue doesn't show the order, at the book's size, whatever happened in between. A resting limit entry is re-placed if the latest step still wants it and the instrument is in sync.

   Because a send's id is deterministic (0031 D3) and `submit` is idempotent on it (D5), the same step sent twice can't place an order twice.
4. **Backfill.** Bars the process missed while it was down come from the source's `history()` and go through steps 1 to 6 like any bar, in order. Their orders are not sent, except the latest step's by the rules of step 3. In a paper run that is all: the book is the model, so the run continues as if it had never stopped. With a real broker, §3.5 decides, per instrument, whether it is still in sync.

| The process dies… | On restart |
|---|---|
| after the bar is journalled, before `update` | the tail replay runs the step; its orders are sent by step 3's rules |
| after `update`, before the step is written | the same: the step is recomputed, bit for bit |
| after the step is written, before the orders are sent | market orders are sent now if within `send_cutoff`, else journalled as not sent; resting orders are placed |
| after sending, before the snapshot | the tail replay recomputes the step and checks it; the broker already has the ids |
| while writing the snapshot | the rename didn't happen: the previous snapshot is intact |

The Assembler's open timestamp is not state (0006 §11): ticks buffered there at a crash are asked for again from `history()`, or become missing.

**A run can be one long process or many short ones.** `weir run … --until-end` processes what the source has and exits, leaving the run directory ready for the next invocation: the shadow run's daily shape (a scheduled job after the close) and a process that stays up all session are the same code and the same files.

### 3.4 Limits and halts

- **`max_order`**: the largest quantity, or notional at the decision close, that any one order may open. Checked on every intent of a step before any is sent. What only closes a position is never held up by it (owner, 31 December 2026).
- **`max_loss`**: the largest fall of the model's equity from the run's start (`max_loss`) and from the session's start (`max_session_loss`), absolute or as a fraction. With a real broker the same thresholds are also checked on the venue's reported equity; that check is journalled with the value it read, since a replay can't recompute it.
- **`dead_man`**: the longest time without a processed bar while the calendar says the market is open. Where the venue has a cancel-all-after timer, the connector declares it and the runner renews it every step, so the venue cancels the resting entries of a process that has died. Where it doesn't, this is what protects a dead process: **0014's brackets are resting orders at the venue**, so a position keeps its last stop when the runner is gone. A trailing stop stops trailing, and a strategy exit doesn't happen: the dead-man's job is to make that state short and visible, and `weir halt RUN --flatten` ends it (below).
- **The operator: `weir halt RUN [--flatten]`.** It must work when the runner is healthy, hung or dead, so it has three stages:
  1. **Ask.** It writes a file named `HALT` in the run directory. A healthy loop reads it at every step and every poll, halts itself and journals it. The command waits for that entry (10 s by default) and is then done.
  2. **Take over.** If no entry appears, it reads the lock file, which holds the runner's process id and a heartbeat the loop renews at every poll. If that process is alive on this machine, it is stopped (asked, then killed): a runner stuck inside a connector call holds the lock and will never read `HALT`. The lock is the operating system's, so it is released when the process ends, however it ends. If the lock is held from another machine, the command stops and says where to run it: it never writes beside a live writer.
  3. **Act.** Holding the lock, it restores nothing and steps nothing. It loads the broker's secrets by D12's lookup (so it must be run where they are available, and names any that are missing), connects, cancels the resting entries, and with `--flatten` cancels everything and closes the book's positions with reduce-only market orders. It records the executions that come back, journals the halt, and leaves the run latched.
- **A hung loop also ends itself.** Every connector call takes a timeout (part of the contract, tested by the conformance kit). A watchdog thread, which does nothing but watch the loop's heartbeat, ends the process when the loop has not come round for `dead_man`: the lock is freed, the venue-side timer or the resting protective orders hold the position, and stage 2 is not needed. It never calls the connector, so D2's single order of effects holds.

**A halt** is journalled first, then acted on: no new order is sent; resting entry orders are cancelled; protective exits (stops and targets of open positions) are left working, and those of the step that tripped are sent, with its other closing orders (owner, 31 December 2026). After `max_loss`, or with `--flatten`, everything is cancelled and every position closed at market. The run exits with code 7 and **W0947**, naming the limit, the step and the value. It stays halted: `weir run` refuses the directory until `weir run RUN --clear-halt`, an explicit act that is journalled. After a flatten the book no longer holds what the model holds, so each instrument rejoins by §3.5's rule.

**In a paper run a halt stops the run and records the model's open positions at their last close.** The paper broker can't fill a flatten: the model has no such order, and inventing its fills would be D1's second simulator. A fuse that trips in paper is a finding about the limits or the strategy, not a simulated outcome. `Limits.check(result)` applied to the strategy's backtest shows beforehand whether the limits would ever have tripped on history.

### 3.5 The book and the model (real brokers only)

The **book** is the sum of this run's own executions, by instrument, from the execution record. It is not the account's position: an account can hold other things. A run has its instruments to itself on the account (`dedicated = true`, the default since the owner's decision of 31 December 2026): it refuses to start beside anything else in them, checks the book against the venue's `positions()`, and halts on a difference that isn't its own. With `dedicated = false` it does neither.

An instrument is **in sync** when the model and the book are both flat, or the book's position has the same sign as the model's and is no larger in size, and every working order the model wants is at the venue.

- **Entries** are the model's orders, at the model's quantity, sent only while in sync. That needs the quantity at the decision close, which only some sizing rules give (§3.6).
- **Exits close the book's quantity.** A market exit closes the position that exists; a stop or target is placed for the book's size. So an entry that filled in part (the model has 100, the book 60) is still in sync, protected for 60, and reported by 0031 as `partial`.
- **Protective orders follow the book, at once.** Whenever an execution changes an instrument's book (§3.1 step 0), its stop and target are brought to the new size immediately: amended where the venue can, otherwise cancelled and re-placed (under `base.N.k`, the k-th send inside one bar; §10 asks 0031 to accept it). When the other 40 fill, the stop covers 100 before the next bar. When the book goes flat, anything still resting for that instrument is cancelled in the same pass.
- **A stop and a target are one linked, reduce-only pair.** 0014's intents list them as two orders. Sent unlinked, the failure is: the stop fills, the target rests on, and if the runner has died it rests for good; a rebound then fills it and opens a short nobody decided on, with the very orders §3.4 counts on as protection. So the runner sends a trade's stop and target **linked** (one cancels the other at the venue) and **reduce-only** (neither can open or flip a position), or as orders the venue attaches to the trade itself, which are both by construction. A lone stop or a lone target is reduce-only too. A venue that can't do this is refused at the start for a strategy that uses brackets (§3.6); there is no fallback of two plain orders.
- **Out of sync** (the book holds something the model doesn't, or more, or the other side; or an order could not be placed): the runner cancels that instrument's orders and sends one reduce-only market order down to the model's position, reason `sync`. It then sends nothing for that instrument until the model is flat with nothing pending or resting and the book is flat. Counted, journalled, and warned with 0031's **W0946** once per session, with the count and the first case. A book that is flat while the model holds a position (a stop the venue filled on a price the bars never showed, or an entry not sent in time) has nothing to close: it stands aside the same way.
- **The start is the same rule.** After a warm-up the model may be in a trade the account never entered. That instrument waits for the model's next flat moment. Nothing is entered late.
- **A portfolio** holds positions all the time, so it has no flat moment to wait for. It joins at its first rebalance: for each instrument the runner sends the model's post-rebalance units minus the book's, under the rebalance order's id. After that it sends the model's orders as they are. If an instrument diverges later, it is re-joined the same way at the next rebalance. A liquidation (0015 D6, 0022 D5) closes the book's units.
- **`on_divergence = "halt"`** turns every case above into a halt (§3.4).

This is the execution-layer correction 0031 D9 leaves to "the trader's or the execution layer's job". It is written once, in the runner, and never in a connector (D6). It can't affect D3: the model doesn't know about it.

### 3.6 What is checked before a run starts

- **The program:** the fingerprint against the manifest; `fills="close"` and `absent="last_close"` are refused, as `live()` refuses them (0015 §13).
- **The venue against the strategy** (real brokers): every order type the strategy can emit exists in the connector's capabilities (market, limit, stop; a market order for the session's open where an intent is decided on a session's last bar; shorts if the strategy shorts); a strategy with a stop or a target needs reduce-only orders, and one with both needs linked orders, or brackets attached to the trade (§3.5); the strategy's tick (0002) equals the venue's for each instrument; a portfolio's `lot=` and `min_notional=` (0015 D8) are at least the venue's. A mismatch refuses the run and names it. Nothing is rounded at send time (D6).
- **Three gaps this check exposes, stated here so they aren't found in production:**
  - **An entry's quantity isn't known when the order has to be sent.** The strategy broker sizes an entry at its fill price (`_size(side, px, …)` runs inside the fill, in both engines), and on `main` a market entry's intent carries no quantity at all. With `percent_of_equity`, `notional` or `risk` sizing the quantity depends on the next open, which doesn't exist at the decision close. Whatever the runner sent instead would differ from the model's fill, and §3.5 would mark the instrument out of sync on its first trade. 0015 D15(b) rejected sizing at the fill for portfolios for exactly this reason, and a portfolio's intents carry their quantities. **So a real-broker run accepts only strategies sized with `units(n)` or `contracts(n)`, whose quantity is a constant, and every portfolio; any other sizing is refused at the start, naming the rule.** Sizing entries at the decision close (from the close, as 0015 D5 does) changes the broker kernel, the IR and every strategy's numbers that opts in: an engine design of its own (§11), and the same design should carry lots. Paper runs are unaffected: the model sizes and fills its own entries.
  - **Whole shares.** The strategy broker has no lots (0021 D10 notes it): `percent_of_equity(10)` at $3.93 asks for a fractional share count. It is the same gap seen from the venue's side: `units(n)` with a whole `n` passes today, and lots belong in the same engine design as sizing at the decision (§11). The runner does not round in the meantime.
  - **Market-on-close.** `step.on_close` reports a market-on-close exit on the bar it filled, after that close. A venue needs the order before the close. The rule may read only the clock, the bar's open and earlier bars (W0106), so it is knowable once the bar has opened. Phase 5 adds a *preview*: restore the last snapshot into a scratch stream, feed it a provisional bar made of the open, read `on_close`, discard the stream (a restore took 0.8 ms in §7). Until then a real-broker run refuses a strategy with `exit_on_close=`, and sleeves' `_delist`. A paper run has neither gap: the model fills both itself.
- **The clock** (D9), **the limits** (D11), **the secrets** (D12), **the endpoint** (D13).

### 3.7 Late, missing and revised bars

| Case | What the runner does |
|---|---|
| a bar for a timestamp already closed, or older than the last processed | dropped, in `closes.csv`, W0903 (unchanged, 0004 D6) |
| an expected bar that never arrives (a panel instrument at a deadline; a grid time that passes) | absent at that step, as in a backtest of the same gap; counted, in `events.csv`, **W0948** once per session |
| a pending order whose fill bar is missing | the model fills at the next bar that arrives (0014) or, for a portfolio, drops it and counts it `missed` (0015 D10); a real venue may have filled at the real open: 0031 measures the difference |
| a second bar for a timestamp already processed, with other values (a vendor's revision) | ignored and counted; `weir replay --against` lists it later |
| a bar whose end (its start plus `bar`) is after `now + clock_tolerance`, or one not on the declared `bar=` grid | refused with an error naming it, and journalled; nothing changes. A source that delivers such bars is broken (D6) |
| a bar whose end is after `now` but within `clock_tolerance` | held until its end has passed on the runner's clock, then processed as on time; never counted late for having been held |
| no bar at all for `dead_man` | a halt (§3.4) |

A missing bar can only be *counted* when the runner knows which bars to expect, which needs `bar=` and a calendar in the configuration (`"24/7"`, `"XNYS"`, a `Calendar`, 0018 D3). Without them only the Assembler's `missing` and the dead-man timer apply, and the manifest says so.

### 3.8 Causality and the guarantees

- **No lookahead.** A bar source may deliver only closed bars (D6), and the runner never steps on a bar before its end (its start plus `bar`) has passed on its own clock: it holds one that is early within `clock_tolerance` and refuses one that is earlier still (§3.7). Everything else is the engine's existing rule.
- **Backtest == live.** D3, checked every session.
- **Rust == Python.** The run can use either engine; the manifest records which. `weir replay RUN --engine python` replays a Rust run on the reference engine: a third parity check, for free.
- **The tick path.** Nothing is added to it (D17). The runner's own work per step (two appends, a snapshot) is file I/O in Python, after `update` returns.

## 4. API sketch

### 4.1 The command and the library

```text
weir run strategy.py --paper --bars data/today.csv --run runs/demo            # replay a file, as fast as it reads
weir run strategy.py:atr_trend --paper --bars follow:feed/ --run runs/demo    # tail files another process appends
weir run strategy.py --config run.toml                                        # everything from a file
weir run runs/demo --until-end                                                # continue an existing run, then exit
weir replay runs/demo [--engine python] [--against data/refetched.csv]        # D3's checks
weir halt runs/demo [--flatten]                                               # D11's switch, from any process
```

`strategy.py` is imported as `weir check` imports it (its top-level code runs: only files you trust). `--paper` is the default broker and can't be combined with a connector's real-money endpoint.

```toml
# run.toml: no secrets here (D12)
strategy = "strategy.py:atr_trend"
bar = "1min"
calendar = "FX"
universe = ["EUR_USD", "GBP_USD"]        # or universe_from = "bars" for a replayed file
send_cutoff = "6s"                       # market orders: how long after the decision close they may still be sent
clock_tolerance = "2s"
[bars]
source = "oanda"                         # an entry point in weir.connectors; or "csv", "follow"
[broker]
name = "paper"                           # or "oanda" with endpoint = "paper" (default) | "live" (D13)
[assembler]
deadline = "5s"
[limits]
max_order_notional = 25_000
max_loss = 0.10                          # of the run's starting equity
max_session_loss = 0.03
dead_man = "5min"
[warmup]
history = "60d"
```

```python
from weir.run import Runner, Limits, PaperBroker, CsvBars

run = Runner(strategy, bars=CsvBars("data/today.csv"), broker=PaperBroker(), run_dir="runs/demo",
             limits=Limits(max_order_notional=25_000, max_loss=0.10, dead_man="5min"), bar="1min", calendar="XNYS")
run.until_end()            # or run.forever(); run.step() processes one closed step, for tests
run.ledger                 # trades so far (a frame); run.equity; run.events
weir.run.replay("runs/demo")              # raises ParityError with the first difference
Limits(max_loss=0.10).check(strategy.backtest(df))   # where the fuses would have tripped on history
```

Exit codes follow the shadow run: 0 done; 2 the replay differs from the run (a Weir bug); 3 a network or data failure; 4 a bad argument or a missing package; 5 refused (another program, a failed start check); 6 the run is locked; 7 halted by a limit or the operator.

### 4.2 The connector contract

```python
class BarSource(Protocol):
    name: str
    def subscribe(self, instruments: list[str], bar: str) -> None: ...
    def poll(self, timeout: float) -> list[Bar]: ...                 # closed bars only, any order across instruments
    def history(self, instrument: str, start_us: int, end_us: int, bar: str) -> Iterable[Bar]: ...
    def close(self) -> None: ...

class Broker(Protocol):
    name: str
    secrets: tuple[str, ...]                                         # names only, e.g. ("key_id", "secret_key")
    capabilities: Capabilities
    def connect(self, secrets: dict[str, Secret], endpoint: str) -> None: ...
    def instrument(self, name: str) -> InstrumentInfo: ...           # tick, lot, min notional, shortable, as text
    def submit(self, order: Order) -> None: ...                      # idempotent on order.id; every call returns within the stated timeout
    def cancel(self, order_id: str) -> None: ...
    def amend(self, order_id: str, *, qty: str | None, price: str | None) -> None: ...   # only if capabilities.amend
    def poll(self, timeout: float) -> list[Execution | OrderUpdate | Charge | Notice]: ...
    def open_orders(self) -> list[OrderState]: ...
    def positions(self) -> dict[str, Decimal]: ...
    def account(self) -> Account: ...                                # equity, cash, currency
    def time(self) -> int: ...                                       # the venue's clock, UTC µs
    def heartbeat(self, ttl_s: float) -> None: ...                   # only if capabilities.dead_man
    def close(self) -> None: ...

Bar(instrument, t_us, values: dict[str, float], arrived_us=None)
Order(id, instrument, side, qty: str, type, price: str | None, tif, reduce_only: bool, link: str | None, reason)   # qty, price: decimal text
Capabilities(order_types, tifs, reduce_only, linked, attached_brackets, amend, short, fractional, dead_man, max_id_len)
Execution(order_id, exec_id, instrument, time_us, side, qty: str, price: str, commission: str | None, currency)
```

- **Quantities and prices cross the contract as decimal text:** the runner writes the model's float in its shortest round-trip form; the connector passes the venue's text back untouched. This is 0031 D2's rule, at the source.
- **`link`** names a group in which a fill of one order cancels the rest at the venue (a trade's stop and target share the trade's base id as their link). A connector for a venue that attaches brackets to the trade maps the pair to that; one that can do neither says so in `linked` and `attached_brackets`, and §3.6 refuses the strategy.
- **`Execution`, `OrderUpdate` (cancel, reject, expire) and `Charge` are the rows of 0031's record.** The runner writes them; a connector never touches a file.
- **`Notice`** carries what the venue says that isn't an order's fate: disconnected, reconnected, a halt in an instrument. A disconnect doesn't halt by itself; the dead-man timer does if it lasts.
- **In the package:** `PaperBroker`; `CsvBars` (a file or a frame, replayed), `FollowBars` (CSV or JSON-lines files, or standard input, that another process appends to: the keyless way to feed live bars today), and `SimExchange` (both roles, D16).

## 5. Implementation plan

- **`python/weir/run/`** (new package; not `research.py`, whose hash the shadow run records): `runner.py` (the loop of §3.1, restarts, the start checks), `journal.py` (the run directory: readers, writers, the lock, the commit record, hashes), `limits.py` (`Limits`, pure functions of a step and the account so far), `orders.py` (the working-order set and its difference by id; the sync rule of §3.5), `contract.py` (the protocols and records of §4.2, `Secret`, `Capabilities`), `paper.py`, `sources.py` (`CsvBars`, `FollowBars`), `sim.py` (`SimExchange`), `testing.py` (the conformance kit), `secrets.py` (lookup, the file checks, the log filter).
- **`python/weir/__main__.py`:** the `run`, `replay` and `halt` subcommands, thin over the library.
- **`python/weir/diagnostics.py`:** W0947 and W0948 with `weir explain` texts. One line each in a registry another thread is editing; the build adds them at merge.
- **`connectors/oanda/`** (new, phase 4): the `weir-oanda` package, its fake venue and its conformance run.
- **Nothing in `engine/`, `engine-capi/`, `engine_py.py`, `compiler.py`, `live.py` or `snapshot.py`.** The id on intents is 0031's change to `live.py` and `orders.py`. If this design is built first, the runner computes the id itself with 0031 §3.2's formula and drops that code when 0031 lands.
- **Docs:** a user-guide page, "Paper trading", and a page for connector authors with the D6 rules and the conformance kit.
- **The shadow run is not changed,** and nothing here goes into `weir/research.py` or `case-studies/bull-flag/`. Moving the shadow run onto the runner would change files its fingerprint covers; that is the owner's call after the pre-registered count ends.

## 6. Testing

All on replayed and simulated data. No keys, no network.

- **The run is the backtest (D3):** on the existing random generators (strategies with every broker feature, 0014 phase 3; panel strategies, 0004 phase 5; portfolios, 0015 §8; with 0021 and 0022 once built), a paper run of the data through `CsvBars` equals `strategy.backtest(data)` and `strategy.backtest(journal)` bit for bit, on both engines: every column, intent, id, expected fill, trade and equity value. Through the Assembler with random arrival jitter and late ticks, the journal is the data minus exactly the reported late rows (0004 §11's check).
- **Restarts (D7):** the runner is killed at each of the five boundaries of §3.3's table, at every step of short runs and at random steps of long ones, several times per run: the final steps, journal and snapshot bytes equal the uninterrupted run's. With `SimExchange`: no order id is ever submitted twice, and none is lost. A damaged snapshot falls back to a full replay and ends in the same bytes. A snapshot from the other engine restores (0006 §11).
- **Daily batches:** a run fed one session per invocation equals the same run fed in one go.
- **The simulated exchange, faults off:** its fills, made by the independent matcher, equal the model's expected fills; 0031's `reconcile` over the run's journal and `fills.csv` gives every order `full`, every `err` zero and every gap term zero. The same for a paper run's record.
- **Faults on:** planted partial fills, rejects, latency, duplicate and reordered reports and disconnects. The model's steps are unchanged in every case (the model never reads the broker); every planted fault appears in `fills.csv` or `events.csv`, **and a duplicated execution report appears once in `fills.csv` and as a counted duplicate in `events.csv`**: reported again after a reconnect, after a restart, and out of order, the book equals the sum of the distinct executions every time, and no sync order is sent because of a repeat; an `exec_id` repeated with other fields halts the run; the book follows §3.5 (never larger than the model, never the other side, protected for its own size, re-joining only when flat); 0031's report recovers the planted counts.
- **Brackets:** a stop and a target of one trade are never both filled, on bars that touch both and with the runner killed between the fill and the next step; no protective order ever opens or flips a position; an entry filled in pieces bars apart is covered for the book's whole size after each piece, before the next bar; a flat book has no resting order. A connector without reduce-only or linked orders is refused for a strategy with brackets.
- **Sizing:** a real-broker run of a `percent_of_equity`, `notional` or `risk` strategy is refused at the start; the same strategy runs in paper; `units` and `contracts` strategies and portfolios are accepted, and every order sent carries the model's quantity.
- **Re-sending:** a runner killed between writing a step and sending it sends its market orders if restarted within `send_cutoff` and journals them as not sent after it; protective orders are re-placed at any delay; a resting stop unchanged for 50 bars is submitted once and never cancelled; one whose level moves is amended, or re-sent under that bar's suffix.
- **The halt command:** against a healthy runner it halts within one poll; against a runner stuck in a connector call that never returns, it stops the process, takes the lock, cancels and flattens on the simulated exchange and journals it; against a lock held elsewhere it refuses; without the broker's secrets it says which are missing and sends nothing. The watchdog ends a stalled loop after `dead_man`.
- **The bar clock:** with the runner's clock 300 ms slow, then 300 ms fast, no bar is dropped, none is late and the journal equals the data; a bar 10 s early is refused.
- **Bars:** late, duplicated, missing, revised, off-grid and future-stamped bars each do what §3.7's table says, and the replay still matches.
- **Limits (D11):** each fuse trips at its threshold and not one step before; nothing is sent from the tripping step; a halt is latched across restarts; `weir halt` stops a running loop within one poll; `weir replay` reproduces every halt but the dead-man's, which it reads from the journal; `Limits.check(backtest)` agrees with the run's halts. On a fake clock, never sleeping (as the Assembler's tests).
- **Secrets (D12):** a canary value given as a secret appears in no file of the run directory, no log record, no exception text and no `repr`, across a run with injected connector errors; a secrets file inside a git work tree or with mode 0644 is refused; a secret on the command line is refused; `pickle.dumps(Secret(...))` raises.
- **Real money (D13):** a `live` endpoint without the environment variable, with the variable naming another run, or without all three limits, refuses to start.
- **The conformance kit (D6),** run against `SimExchange`, `PaperBroker` and the reference connector on its fake venue: idempotent submit; quantities and prices sent byte for byte as given; executions delivered once, complete and unaltered; closed bars only; no secret in any output; capabilities that match what the fake accepts.
- **No network:** `weir.run` and its tests run with `socket.socket.connect` patched to refuse any non-loopback address.
- **Planted bugs,** each caught and then reverted: the snapshot written before the step; the bar journalled after `update`; an order re-sent under a new id after a restart; a late bar let into the open cross-section; a missing bar forward-filled; a developing bar delivered as closed; a limit that clips instead of halting; a halt not latched across a restart; a connector that rounds a quantity; a chased entry (an order sent while out of sync); an exit sized from the model instead of the book; a secret in an exception message; an execution fed back into the model's position; a duplicate execution counted twice in the book; a stop and a target sent unlinked; a protective order without reduce-only; a stop left at 60 when the book reaches 100; working orders compared by full id (every stop re-placed every bar); a market order re-sent after its cutoff; a bar stepped on before its end; `weir halt` returning success while a hung runner still holds the lock.

## 7. Evidence

### 7.1 The shadow run, read and not changed

`shadow.py` is the precedent for D3 and D4: one `update` per timestamp, the trades assembled from `expected_fills`, `check_backtest_of_log` on every broker column, the account and the trades (exit 2), a second comparison against the study's own pipeline, an append-only ledger whose `days.csv` is written last as the commit record, `revisions.csv`, an OS lock, temporary files renamed into place, and a pinned fingerprint that refuses changed rules (exit 5). This design keeps each of those and generalises them: any strategy, restarts inside a session, a broker behind a contract. It departs in one place: the run directory is local by default (D4), because it will hold executions.

### 7.2 A throwaway prototype (not committed)

A 120-line script, run for this document on `examples/daily_portfolio.py` (six instruments, 1,440 hourly cross-sections, 213 intents, 203 expected fills), on both engines with the same results; the timings are the Rust engine's:

- **The loop of §3.1** (write the bar ahead and sync, `update`, write the step and sync, snapshot by rename), with the journal as JSON lines and every float kept as its bits.
- **The run is the backtest:** `backtest(journal)` gave the run's 1,440 equity values and 203 fills bit for bit.
- **Restarts:** 40 runs, each killed at 1 to 6 random points (144 kills in all) spread over four kinds of boundary: after the bar was journalled, after `update`, after the step was written, after the snapshot. Each restart restored the snapshot and replayed the journal's tail, checking replayed steps against journalled ones. Every run ended with the same steps, the same journal and the same final snapshot bytes as the uninterrupted run, on the Rust engine and on the Python reference engine.
- **Cost per step** (medians): 0.19 ms to journal the bar, 0.37 ms for `update`, 0.23 ms to write the step, 0.63 ms for the snapshot; the snapshot is 3,793 bytes. The loop's own bookkeeping is about 1 ms a step, three times the model's, and irrelevant at one bar a minute.
- **Restore against replay:** restoring took 0.8 ms; replaying the 1,440 cross-sections took 314 ms (1.7 ms and 503 ms on the Python engine). By proportion a year of 1-minute bars would replay in about two minutes, which is why D7 keeps the snapshot and keeps the replay as the fallback and the check.

The prototype sent no orders: there is no broker, no key and no network in it. The order-by-id and sync rules (§3.3 step 3, §3.5) are argued here and tested in phase 3 against the simulated exchange.

## 8. Phases

Each phase is a PR that leaves main green.

1. **The paper runner on replayed bars:** `weir.run` with the loop, the run directory, `CsvBars`, `PaperBroker`, `weir run --paper` and `weir replay`; D3's tests on strategies, panel strategies and portfolios, both engines; the user-guide page.
2. **Restarts and live feeds:** snapshots and the tail replay, daily batches, `FollowBars`, the Assembler on the real clock, expected bars from `bar=` and the calendar, W0948; the kill-at-every-boundary tests.
3. **Limits, the contract and the simulated exchange:** `Limits`, `weir halt` in its three stages and the watchdog, W0947; the protocols of §4.2, `Secret` and the secrets lookup; `SimExchange` with its faults; de-duplicated executions, the book and the sync rule (§3.5), linked reduce-only brackets that follow the book, the start checks of §3.6, W0946 raised live; the conformance kit; the end-to-end test through 0031's reconciliation (when 0031's phase 1 exists; before it, against the record's format alone).
4. **The reference connector:** `connectors/oanda/` on a fake venue written from the public documentation; D13's real-money gate. Nothing in this phase is run against the real service by the build. It needs no engine change: forex strategies size in `units`.
5. **Market-on-close by preview** (§3.6); a keyless live bar source (Binance's public bars) as a second small package; and, after the engine design for sizing at the decision in lots (§11), the Alpaca connector, built against a fake of the documented API with no keys and no paper account (D14).
6. **Validation on a paper account, on the owner's machine,** where the keys stay: 0031's phase 5 run through this runner, on an OANDA practice account. The account and its keys are needed only when this phase is built, and only on the owner's machine; no earlier phase needs either (D14). Published: the redacted reconciliation report, never the run directory, and only after the owner has approved its text.

## 9. Allocations

- **Warnings:** **W0947**, a run was halted by a limit or by the operator (which limit, the step and the value; once, at the halt). **W0948**, expected bars never arrived and the model stepped without them (once per session, with the count and the first). **W0949 is handed back unused:** "the account isn't holding what the model holds" is the condition 0031 D9 gave one code, **W0946**, and the runner raises that code live instead of adding a second one for the same thing.
- **Exit codes of `weir run`:** §4.1.
- **IR, ops, outputs, exit reasons, snapshot fields:** none (D17).
- **Entry-point group:** `weir.connectors`. **File formats:** `# weir-bars 1` (the bars journal); the execution record is 0031's `# weir-fills 1`.

## 10. Where this meets other designs

- **0031 (fill reconciliation).** This design sends orders; 0031 measures what came back. The contract is: the runner sends 0031 D3's id with its send suffix as the client order id, and writes `fills.csv` in 0031 §3.1's format as executions arrive, de-duplicated by 0031 §3.1's own rules, so `weir.reconcile(strategy, journal, fills)` needs no adapter after a run. 0031's file adapters stay, for accounts traded without the runner. 0031 D1 is kept exactly: real fills never change the model. 0031's suffix means a working order's id changes every bar while the order itself doesn't, which is why §3.1 step 5 compares by base id, level and quantity. **Four things this asks of 0031,** none made here:
  1. a `sync` reason in its list (§3.2 there), so §3.5's reduce-only orders are matched and reported apart instead of as `unexpected`;
  2. **W0946 raised live** by the runner as well as by `reconcile`, with the same meaning and text;
  3. ids of the form `base.N.k` for a second send inside one bar (a protective order resized when a partial fill completes, §3.5), with matching stripping everything from the first dot. 0031 §3.2 assumes one send per bar;
  4. its statement that no part of Weir holds credentials (D11 there) should read "no part of `weir-signals`": connector packages hold them, under D12.
- **0021 (capacity).** A paper fill is the model's, so it is capped and pays impact exactly as 0021 says. With a real broker, an intent's `max_qty` (0021 D12) is the quantity sent, and a carried `rest` is an order like any other. `max_order` (D11) is a fuse above 0021's cap, not a second cap.
- **0022 (margin).** `liq_price` and `Step.margin` are journalled with the step. A venue's own liquidation arrives as an execution the model didn't order: the book leaves sync (§3.5), and 0031 reports it `model_missed` or `unexpected`. Funding and borrow series are inputs, so the bar source must deliver them with the bar, and they are in the journal.
- **0018 (timeframes).** The run's `bar=` is the strategy's declared base bar; the runner refuses a configuration that disagrees with the program's. The first partial bucket (0018 D5) is handled by the warm-up being part of the journal.
- **0023 (events), 0020 (adjusted prices).** Event feeds and corporate actions are inputs with their own arrival times. A bar source that carries them is a later extension of `Bar`; this design journals whatever inputs the program declares.

## 11. Out of scope

- **A Rust runner,** and any change to the engine or its C ABI (D17).
- **Sizing a strategy's entries at the decision close, and lots in the strategy broker** (§3.6): one engine change with an IR version, for its own design. Until it exists, real brokers take `units` and `contracts` strategies and portfolios only.
- **Execution algorithms:** slicing, pegging, smart routing, anything that decides how to work an order. The runner sends the model's orders; 0021's participation is the model's only notion of working an order.
- **Tick or quote feeds, and bars shorter than a few seconds:** the loop is Python and writes to disk at every step.
- **Several strategies on one account, netting, or a shared book.** One run, one program, one book. Two runs on one account are kept apart by their order ids (0031 §3.2) and by the book (§3.5), with `dedicated = false`.
- **Multi-currency accounts and currency conversion** (as 0031 §10).
- **Adopting an existing position,** or any way for the account to set the model's state (D8).
- **A dashboard or notifications.** The run directory is the interface; `events.csv` is what a notifier would watch.
- **High availability:** two runners for one run, failover, leader election. The lock allows one.
- **Changing the bull-flag shadow run** (§5).

## 12. Owner's decisions, 11 Dec 2026

These were this document's questions for the owner. The owner accepted every recommended answer, with one change in decision 3. None of them holds up paper trading (phases 1 and 2).

1. **D8: when the real account doesn't hold what the model holds, the runner stands aside and never chases.** For that instrument it closes anything the account holds that the model doesn't, then sends nothing until the model is flat again; a portfolio rejoins at its next rebalance. The model itself is never touched, so every run still replays as a backtest. Stopping the whole run on any difference stays available as `on_divergence = "halt"`.
2. **D13: real money takes two deliberate steps and has no shortcut.** Every connector starts on its practice endpoint; real money needs a line in the run's configuration and an environment variable that names that run, and all three limits set.
3. **D14: OANDA's practice account first, and no Alpaca paper account.** The recommendation was OANDA, then Alpaca's paper account. The owner has declined to provide Alpaca keys, so the validation of phase 6 runs on an OANDA practice account only, and the Alpaca paper step is dropped. The account and its keys are needed only when phase 6 is built, on the owner's machine. D14 is unchanged: building and testing a connector needs no keys.
4. **Sizing at the decision, with lots, is its own engine design, before any stock connector and not before OANDA.** An opt-in that sizes an entry from the decision close and rounds toward zero to a lot, as the portfolio broker already does. It takes the next free IR version when it is built. Until then real brokers take `units` and `contracts` strategies and portfolios, and everything runs in paper. The runner does not round or re-size.
5. **All four changes asked of 0031 (§10) are accepted:** a `sync` reason, so the runner's corrective orders are reported as what they are; W0946 raised during a run as well as in the report, so one condition keeps one code; an id form for a second send within a bar; and "no credentials in `weir-signals`" in place of "in Weir", since connector packages must hold a key to work.

## 13. Phase 1 as built (LUC-167)

`python/weir/run/` has the loop (`runner.py`), the run directory (`journal.py`), what a step is written as (`book.py`), `CsvBars` (`sources.py`), `PaperBroker` (`paper.py`), the order ids (`orders.py`), the check and `weir replay` (`replay.py`), the start checks (`program.py`) and the two commands (`cli.py`). Nothing in the engine, the C ABI or `live.py` changed (D17). `orders.py` has one fix: `Step.unfilled` could list an exit that had filled whole. The guide is [Paper trading](../guides/paper-trading.md).

### Amendment, 22 December 2026

The owner approved three choices for phase 1:

1. **Programs with event inputs, or `adjusted()` prices, are left out.** They are refused at the start with the reason, before any file is written (exit 5). Their events (0023, 0020) would have to be recorded to be replayed, and §10 leaves that feed to a later extension of `Bar`. A strategy whose broker splits (0020, phase 3) runs when the bars carry `_split`.
2. **Futures (0038) are left out,** as a separate later step, and refused the same way. A chain's contract bars and its contract table are another journal.
3. **A bar the model refuses is recorded and stops the run** (exit 3); the run doesn't skip it and carry on. The bar is already in the journal, since it is written first, so its refusal is an event with its time and the reason. A replay gives a bar an event names to the strategy again, which must refuse it for that reason; it is left out of the backtest, and the replay says so.

The rest are technical choices made in the build, not owner decisions:

4. **Order ids.** 0031 isn't built, so `weir.run.order_id` computes its ids, and 0031 inherits this rule. The key is `fingerprint|anchor|instrument|reason`, joined with `|`. The anchor is a bar's own timestamp (its start), the only time a log has.

   | Order | Anchor | Reason in the key |
   |---|---|---|
   | an entry, and both halves of a reversal (one order in the model's record; at a broker two, `base.N` and `base.N.1`, by the owner's decision of 31 December 2026) | the bar it was first listed on, for as long as every bar lists it and the broker holds it | `entry` |
   | a market exit | the bar it was first listed on | `exit` |
   | a stop, a target, a carried rest (0021), also one that fills on its entry's own bar (0036, D6) | the entry's anchor | `stop`, `target`, `rest` |
   | an account rule's level (0037), also one that fills on its entry's own bar | the entry's anchor | `account_level` |
   | an account rule's flatten at the open | the bar it was first listed on | `account` |
   | a market-on-close, the flat-by flatten (also at the open after a gap), a delisting | the bar itself | `close`, `flat_time`, `delist` |
   | a strategy's liquidation (0022) | the bar before, whose close set its level | `liquidation` |
   | a portfolio's rebalance; its liquidation | the step; the step it was first listed on | `rebalance`; `liquidation` |

   **When an entry is over.** The broker lets go of an entry when it tries to fill it, whether that fills all of it, part of it or nothing (0021's cap, 0022's margin, a size that comes to nothing). An entry listed after that is another order, with another base. So a market entry lasts one bar, or longer only over bars without prices. A resting entry lasts until its level is reached. Until then it is one order: when another request moves its level or changes its stop and target settings (its `expire` count then starts again), when another request is refused (0022's missing borrow rate, W0955's stop-limit, 0037, 0039), while account rules or stale costs (0037, 0039) hold it back but it stays listed, and when a stop-limit's stop is passed and it goes on as a limit. An entry that isn't listed for a bar, because it was cancelled, expired or blocked by an account rule, comes back as another order. So does a stop-limit asked for again once its stop was passed, at that same close or later: it waits for its stop anew. An entry on the other side is always another order. One cancelled or expired and asked for again at the same close never left the list, and is the same order amended.

   `N` counts the instrument's bars from the anchor. For a portfolio it counts cross-sections, because a bust account's liquidation is listed again for an instrument with no bar. `account_level` has a word of its own because its orders are also called `account`, and a flatten decided on a bar could share the anchor of a trade whose entry was decided there. With it, no two orders of a run have the same key; only the 64-bit hash could collide.

   **The instrument is part of the key, and bars don't always name theirs.** `instrument=` (`--instrument`) names it, and `run.toml` keeps it. Without it a paper run uses the program's name, and two runs of one program on two markets give their orders the same ids. That is harmless on paper. **A real connector (phases 3 and 4) must require it.**
5. **`outputs/DAY.csv` is new.** §3.2's steps files hold the account, the orders and the fills, but D3 promises every output column, so a replay from disk needs them. It names the first column that differs.
6. **The check at the end of a day is the backtest of the whole journal so far, compared over that day,** as D3 asks. Earlier days were compared when they ended, and an output can't depend on later bars.
7. **`fills.csv` has a commission for portfolios only.** A strategy's broker doesn't give one per fill, and 0031 makes the column optional. Empty means not given, not zero.

Also:

- **`_delist` comes from the bars.** A backtest of a panel closes an instrument on its last row; a run can't know which row that is. With the column in the data the two are equal.
- **Bars closer together than `bar=` are refused** as overlapping. §3.7's full grid check needs the calendar, so it comes with phase 2.
- **A run that finds a difference records it** (an event) as the last thing it writes, and every later replay fails. D3's "nothing more is written" is about the steps.
- **A daily bar ends a calendar day after it starts,** in its own time zone: 23 or 25 hours when the clocks change. The zone is `tz=` (`--tz`); or a frame's own, when every bar starts a day in it; or UTC for times that name none. A day ends at the first instant of the next one, so a midnight the clocks skip or repeat is no special case. With an `arrived` column and a zone that can't be told for certain, the run is refused instead of guessing.
- **A `_split`, `_delist` or `Category` value the backtest refuses, or reads another way than `live()`, stops the run** before the model sees it (exit 3).
- **Exit code 8** is new: the run's files can't be written.
- **`days.csv` also has the length and hash of `closes.csv` and `events.csv`** when the day ended, so an edit to either shows.
- **Without `bar=`** (and none declared by the program) a bar's end isn't known, so nothing checks that it had closed.

**Left to phase 2, with restarts:** continuing a run directory (refused until then), the snapshot of §3.1 step 6, warm-up, calendars and expected bars (W0948), and `run.toml` as an input. Phase 1's days are UTC days. A killed run can be replayed up to what its last bar had written.

## 14. Phase 2 as built (LUC-179)

Phase 2 has six parts: continuing a run by replaying its journal; snapshots; `FollowBars` and the real clock; the calendar, W0948 and the grid check; warm-up; the settings file. All six are built.

### Owner's decisions, 23 December 2026

The owner approved the plan and these choices, which the design had left open:

| | Question | Decision |
|---|---|---|
| A | How is a run continued? | The same command with the same directory: the first time it starts, later it continues. Another strategy or setting is refused, naming it; only the bars may come from another file. `weir run DIR` works too. Every start says whether the run is new or continued, and where it stands. |
| B | The strategy refused a bar and the run stopped. What does a restart do? | It stays stopped until `--skip-refused` says to leave that bar out. The skip is recorded, and a replay reports it. |
| C | A run is stopped in the middle of a day and continued. | The day is checked at the stop and again when it is over. `days.csv` then has two rows for it, and the last one counts. |
| D | The source gives bars the run has already used. | They are skipped, and noted if their values changed. A bar missed while the run was down, older than the last one used, is late. |
| E | The bars end while a cross-section waits for an instrument. | A finished file closes it with what is there. A feed that is still being written leaves it open for the next start. |
| F | When is W0948 raised? | Once per trading session, when the session is over or the run stops, with the count and the first missing bar. |
| G | What is a day of the record? | A UTC day, with a calendar too. Only W0948's count follows sessions. |
| H | Bars outside the calendar's hours. | They stop the run. With a calendar, a session's last bar ends at the close even if it is shorter than the others. Daily bars may be stamped with the date or with the session's open. |
| I | No calendar. | Only bars closer together than `bar=` are refused, and missing bars can't be counted. `run.toml` says so. |
| J | Where do warm-up bars come from? | From a file of earlier bars. §4.1's `history = "60d"` waits for sources that serve history, with the connectors. |
| K | What does a warm-up do to the account? | The strategy really runs over it, so the run can start with a profit, a loss or an open position. `trades.csv` and `fills.csv` list only what happens after it; a trade opened in it and closed after it is listed. The summary gives the result since it ended. |
| L | A new run on a feed that already holds old bars. | They are traded as normal bars, in order. |
| M | Ctrl-C, or a stop signal. | The bar in hand is finished, the day is checked, exit code 0. A second one stops at once. |
| N | A restart on a newer Weir. | Allowed, and the version is recorded. If a bar run again gives other numbers, the run stops (exit 2) and the message says that the version changed. |
| O | The settings file. | A command-line option wins over it. Paths are relative to it. An unknown name is an error, and limits, `send_cutoff` and connectors are refused as not built yet. |

### Continuing a run

Technical choices, not owner decisions:

1. **Without a snapshot, the restart gives the whole journal to a new live object, one step at a time** (§3.3's fallback). Every step is compared with the files. Only the last one may be missing or cut short, and what it lacks is written.
2. **A cross-section's close is written to `closes.csv` before the model sees it, not after.** A crash while its bars are written leaves some of them, which look like a cross-section with instruments missing. Bars without a close are taken off the journal: the model never saw them, and the source gives them again.
3. **A line that a crash cut short is cut off**, and the restart's event names the file. Nothing else in the record is ever removed.
4. **Bars given again are counted against the record:** the first copy of a bar is the one in the journal, and further copies are the ones already noted as late, repeated or revised. So a file replayed from its beginning adds nothing, and the cross-section that was open at the crash is rebuilt with the same arrival times.
5. **`days.csv` has the length of each of the day's files beside its hash.** With it, a day that went on after it was checked can be told from a file that was edited. This is format 2 of the run directory. `weir replay` still reads format 1, which phase 1 wrote; such a run can't be continued.
6. **A row's `late` and `refused` count from the row before it,** in the same day or not. So each line of `closes.csv` and `events.csv` is counted once.
7. **The check at the end of a day starts from the state at that day's start,** so a day that is checked twice is checked whole.
8. **A bar of a file or a frame is used only if it has ended on the computer's clock,** as on a live feed. Otherwise a download that includes the bar still being made would be traded at a price that isn't final, and the finished bar would then be ignored as revised. A file's last line without a line ending is left out too, because nothing tells a whole line from half of one. The replay then ends where that line's bar belongs, with its step open: closed by the other instruments, it would make the bar late at the next start. A daily bar whose zone can't be told for certain gets an hour more, for a day of 25 hours. All of this is said, in the output and in `events.csv`, and the next start takes them.
9. **A bar refused before it reaches the journal** (off the tick grid in a panel, overlapping, an impossible `_split`) is tried again at the next start, since the data may have been put right. `--skip-refused` leaves that instrument's bar out, by its own event. A bar of the warm-up can't be left out so: the warm-up starts over each time.
10. **A run stopped by a difference (exit 2) can't be continued.**

### Snapshots

Technical choices, not owner decisions:

1. **The snapshot is `state.json`, one file instead of §3.2's `state.weir-state` with `state.json` beside it.** It holds the engine's own snapshot (0006), the instruments in lane order, the universe and the step's time. Two files could be replaced at different moments; one can't.
2. **What isn't the engine's state is rebuilt from the day's outputs.** The ids of working orders and the trades still open come from the outputs of earlier bars. `state-day.json` keeps them as the day began, and a restart brings them up to date from the day's outputs, without the engine. So a step writes a few kilobytes however long a trade has been open.
3. **A snapshot is used only if everything goes with it:** its own hash, this version of Weir, the outputs up to its step, and `trades.csv` and `fills.csv` as they were when the day began. Otherwise the whole journal is run again, and the restart's event says why. With another version of Weir that is always so, which is how decision N finds a version that gives other numbers.
4. **It isn't synced to disk.** After a power cut the file can be damaged; it is then refused, and the journal, which is synced, is run again.

### Live feeds

Technical choices, not owner decisions:

1. **`FollowBars` is told the time by the runner, not by the file.** A bar arrives when it is read, on the computer's clock, which never goes back within a run. If the run was busy or suspended, the bars it then finds count as come since it last looked, but never before their end. So a stall doesn't make a bar late for a deadline it had met. An `arrived` column isn't used.
2. **A live run needs `bar=`,** given or declared by the program. Without it nothing could tell that a bar had closed.
3. **The feed needs its first line before the run starts** (a header, or a bar in JSON), so that a missing column is refused before the directory is made.
4. **The loop looks up at least five times a second,** for a deadline, a held bar or a stop. A file is looked at ten times a second. There is no thread, except one that passes on the lines of standard input, which can't be read with a time limit.
5. **The end of standard input ends the run, once a bar that came a little early has ended, and leaves an open step open,** as decision E has it for a feed: the program that wrote it may have died halfway through a step.
6. **A replaced file is noticed by its identity and by what was read of it.** One with another identity but the same beginning is the same feed, written anew. Any other is read from its beginning, against the record as after a restart. The first file is kept open and read to its end before that. Where it can't be (on Windows, or when it is emptied in place), the `replaced` event says from when on lines may be missing. A stop doesn't wait for the first file's end, which can take minutes: it counts the bars not used that no file of the feed has any more, in an `unused` event and in `left_out`, since the next start reads only the files there are. Of a directory, the last 8 files are kept open. A file may be missing for 5 seconds while another takes its place.
7. **The day is checked when the next day's first bar comes, or at a stop.** The check is a backtest of the whole journal, so that bar waits for it.

### The calendar

Technical choices, not owner decisions:

1. **The grid is 0018's table of `bar=` buckets on the calendar.** Bars follow one another from the session's open, and again from the end of its break; the last one is cut at the close. So `calendar=` needs bars that divide a day, or daily ones. Other lengths run without a calendar.
2. **A bar is missing once the run has gone past it.** The count is a function of the bars journal and of `closes.csv`, so a restart finds the same one. On a live feed a session is also over one bar's length after its close (or the deadline, if that is longer), even if nothing more comes.
3. **The count is in instruments and bars:** a step that nobody reported counts once for each instrument. An instrument after its last bar (`_delist`) isn't expected.
4. **A run stopped inside a session tells the count so far.** Continued, it tells the whole session's count at the end, if there were more.
5. **An exchange's calendar is known by its name.** `exchange_calendars` revises its schedules, so a digest would refuse a run after each update. A `Calendar` of the user's own has a digest in `run.toml`, and must be given again when the run is continued.

### Warm-up

Technical choices, not owner decisions:

1. **Warm-up bars go through the same loop and into the same journal,** and an event, `warm`, marks the last one. `steps/` and `outputs/` have them too, so a replay checks the warm-up like the rest. Only `trades.csv` and `fills.csv` begin after it.
2. **A run killed in its warm-up starts over.** Until the `warm` event is written, the directory counts as one where no run has begun. So the warm-up's writes needn't wait for the disk one by one; all of them are there before the event is. While the old files are cleared away, `.starting-over` marks the directory, so that a second kill there can't leave half a warm-up that passes for a run. The warm-up must be given again.
3. **The instruments of a new run are those of its bars and its warm-up's together,** unless `universe=` names them: one may have been delisted during the warm-up.
4. **A warm-up bar that hasn't ended on the computer's clock is left out,** like one of the run's own file, and the run says so.

### The settings file

Technical choices, not owner decisions:

1. **It isn't called `run.toml`.** §4.1 uses that name for the input and for the manifest that a run writes. The user names the file; a run's own `run.toml` given as `--config` is refused, with the command that continues that run.
2. **`run` names the run's directory,** which §4.1's sketch left out, so one short command starts and continues a run.
3. **`[bars] path`, not `[bars] source = "..."` alone,** says where a file or a feed is. `source` is `"csv"` or `"follow"`.
4. **`--skip-refused` can't be set in the file.** Decision B makes it an explicit act each time.
5. **`universe_from = "bars"` is left out:** a run on a file already takes the instruments of its bars.

## 15. Phase 3 as built

`python/weir/run/` gains `limits.py` (the fuses), `halting.py` (`weir halt`), `watchdog.py`, `contract.py` (§4.2), `secrets.py` (D12), `feed.py` (a connector as the runner reads a source), `checks.py` (§3.6), `desk.py` (the working orders, the book and the sync rule), `sim.py` (`SimExchange`, `Faults`) and `testing.py` (the conformance kit). The guides are [Paper trading](../guides/paper-trading.md) and [Writing a connector](../guides/connectors.md). Nothing in the engine, the C ABI or `live.py` changed (D17), and a paper run without limits writes the same bytes as before.

### Left out, because they need something that isn't on `main`

1. **W0946 isn't raised live.** It is 0031's code, with one registry entry and one text for both callers (§9), and 0031 isn't built. Until then a run writes `apart` and `joined` in `events.csv`, and `on_divergence="halt"` works.
2. **The end-to-end test through 0031's `reconcile`.** The tests compare the record with the model's fills themselves, by base id, quantity and price.
3. **Entries sized at the decision (0036, phase 3).** Real-broker runs take `units` and `contracts` strategies and portfolios only, as §3.6 says.

`[warmup] history` waits for the connectors (§14, decision J), and so do finding a connector by its name (D15's entry points), `endpoint` and D13's gate, and `--secrets` on the command line. A connector is always asked for its paper endpoint. `weir halt` from a shell halts any run, and says so when only `weir.run.halt(run_dir, broker=...)` can reach the broker.

### Where the design met a `main` that had moved on

1. **Stop-limit entries (0036) need a second price:** `Order` has `limit` beside `price`, and `"stop_limit"` is an order type a venue may have or not.
2. **Brackets on the entry's own bar (0036, `exits_on_fill_bar=True`) are refused at a broker,** since their levels aren't known until the fill. So is an account rule with a level (0037: `max_drawdown=`, and `daily_loss=` on the equity), for the same reason; a realized `daily_loss=` with reversals, where closing one side decides whether the other is opened; and a size above `max_contracts=`, which the strategy cuts. So are `flat_by=` (0037), an exit at a close like `exit_on_close=`, and brokers that apply splits (0020), whose position changes without an execution.
3. **A resting entry is sent only while the model and the book are flat.** 0014's intents list it during a trade too, where the model can't fill it.

### Readings of the text

Technical choices, not owner decisions:

1. **Out of sync, stops, targets and exits of what the book still holds stay at the venue.** §3.5 says that the runner cancels the instrument's orders and sends one reduce-only order down to the model's position, and §3.3 that a protective order is re-placed whenever the book holds a position. Both are kept: entries are cancelled, the excess is closed, and what the book and the model both hold stays protected. All of it is reduce-only.
2. **A venue without reduce-only orders is refused for every program,** not only for one with brackets, because the sync order needs them.
3. **Whether a strategy sells short can't be told from its program.** At a venue without shorts, an instrument whose strategy wants one stands aside. A portfolio with `long_only=False` is refused at the start.
4. **A step that trips a limit is written, and then its halt.** A run killed between the two finds the limit again at its next start. Nothing that opens is sent; what closes is, and the stops.
5. **`max_order` is checked on what an order opens:** an entry, the opening half of a reversal, or the part of a portfolio's order that makes a position larger or turns it. An entry's size, where the rule needs a price, is worked out at the decision's close. With `risk()` it can't be, so `max_order` is refused there.
6. **A loss counts from where the run began, also after `--clear-halt`,** so a run past `max_loss` halts again at its next step.
7. **`dead_man` needs a calendar and must be longer than a bar.** Only the time the market is open counts, over the close and the next open together. The runner renews a venue's own timer at every step, and between steps too, since an evening is longer than any `dead_man`.
8. **The watchdog leaves the request to halt before it ends the process** (exit code 7), so the next start finds the run halted. It doesn't count the time a day's check takes, where no connector is involved.
9. **`weir halt` stops a process only if it is the one that wrote the lock,** by its number, its computer and, on Linux, when it began.
10. **A run killed between writing its halt and carrying it out carries it out at the next start,** before it refuses.
11. **Limits given in part:** `weir run` names those of the three that aren't set. A run without any says nothing, as before. D11 says that a paper run warns; doing that for every run would change what existing commands print.
12. **The closing orders of a halt have `sync` ids,** the reason 0031 has for orders that are the runner's own.
13. **Equality of the book and the model is to 1e-9** of the largest position held, as 0031's D9 has it: a portfolio's units are sums of floats.
14. **`Limits`:** below 1 a loss is a fraction, above 1 an amount, and exactly 1 is refused. `check(result, data)` needs the bars for `max_order`, since a backtest doesn't keep its closes.
15. **A halt cancels the run's own entries one by one.** The contract has no `cancel_all`: another run may trade other instruments on the account. The halt waits for the venue's word, listens a moment for whether a stop it placed was taken, and closes what fills meanwhile. A position it closes keeps its stop until it is closed.
16. **The venue's equity is read at every step** when a loss limit is set, and each reading is written down (`account`). A session starts from the last reading before it, so a night's loss counts. While the equity can't be read, or isn't a number, nothing that opens is sent, and entries that rest at the venue are cancelled.
17. **`max_order` and `max_order_notional` are checked again on what is really sent,** since a portfolio's first order at a venue is its whole position. A replay can't find such a halt and reads it from the record.
18. **An execution that can't be true halts the run** (`executions`): more than was ordered, another side or instrument, or a quantity or price that isn't a number.
19. **After `--clear-halt` the entries of the step it halted at are not sent.** The next step decides again.
20. **An entry that rests is placed only while the bar after its step isn't over,** so a run that was down doesn't place an old one. One that waits for a newer cost (`Costs(max_age=)`) isn't at the venue while it waits.
21. **A halt goes on when its files can't be written.** The error is raised once the orders are cancelled and, if asked, the book closed.
22. **A reversal is two orders,** sent together: a reduce-only one for what the book holds, and one for the new side. Whatever fills first, the stop, the one or the other, the position never exceeds the strategy's size. If only one is taken, the book ends flat or keeps its stop.
23. **A stop or a target stays until its position is closed,** also after the order that closes it is sent. Being reduce-only, it can't open anything.
24. **A run that has its instruments to itself halts on any position in them that isn't its own.** Other instruments are other runs'. A difference that the run's own orders can explain, because their report is late, may stay for one step, and for half a bar at least. The step after, what the account held is compared with the executions told by then, as they were at that moment, so a trade of somebody else isn't hidden by the run's own. Every order counts whose end hasn't been told, also one the venue doesn't list any more. Another order in the account is looked for at the start only.
25. **A loss limit counts from the last equity that is a number,** where the warm-up ends on a bar without a close. It counts from there after a restart too.
26. **A request to flatten that comes as another limit halts the run is carried out.**
27. **A connector is called only once the run holds its lock,** and the watchdog runs from then on, so a restart that hangs can be ended.
28. **An order that opens waits until every older one that opens is over.** A cancel that was sent isn't one that was carried out. An order the venue doesn't list any more, and whose end it hasn't told, may have filled: it is over once the venue's position, a step later, is the book. With `dedicated=False` and other positions on the account that is never so, and no reading of the account can tell a fill of the run's from somebody else's trade: nothing new is opened in that instrument until the end is told (`untold`).
29. **An order's end is told after all its executions.** The contract says so, the kit checks it wherever its fake fills a part and cancels the rest, and `SimExchange` keeps to it. An execution told later is still booked, but a run with an account of its own may have halted by then.

30. **A refusal counts only for the stop of the position there is.** One whose position is over at the venue, by its `positions()`, needs no stop. A refused closing order is no refused stop: it is tried again at the next step. A refusal of an order on the side the book no longer has is of a position that is over, and counts for nothing.
31. **An ordinary stop is any end that isn't a halt:** Ctrl-C, `stop()`, `close()` and the end of `--until-end`. So a job that starts a run after each close and lets it end has no resting entry at the venue in between. A market order that waits for the next open is left.

32. **`positions()` may lag.** The contract gives a venue five seconds to have an execution in its positions. The run allows for its own latest executions as it does for late reports, and a step later what the account held must still add up.
33. **An entry's size is what it was sent with.** `amend` takes what is still to fill, so it is only used for the price of an entry, never to bring back what a late report hasn't told yet. A stop or a target is compared with that in mind.
34. **An order without an answer isn't taken for one at the venue.** A stop that was written down and perhaps never sent is sent again, under its id, also by a halt.
35. **One question decides whether a position is protected:** do the stops in the venue's own list cover it? The run asks at every step, after every change of a stop, and as a halt begins. What is on its way (a late position, a closing order, a report) explains a gap for five seconds. Then the stop is placed again. If the venue refuses it, decision 5 applies at once; if it neither lists it nor says what became of it, after another five seconds, since the new stop may have filled at once. A stop that was sent without an answer is sent again under its id, and looked up: the venue may have had it, and it may be over. A position whose strategy gives it no stop isn't asked about.
36. **An amendment is looked up right after it is sent.** One for an order the venue hasn't accepted yet does nothing, so the order is replaced. One for an order that was over by then changes nothing in the record.
37. **Beside other positions on the account a stop that filled can't be told from one that is gone.** It isn't put back, since it could close what others hold. The run says so once (`untold`), and warns with W0985 that the position may be without its stop. It doesn't halt: decision 6 closes nothing in doubt.
38. **A position whose stop nobody knows is told, not closed.** A strategy that uses stops can end a position at the first step after its entry filled, before it gave the stop. If the order that closes it hasn't filled after five seconds, the run warns (W0985), once for a position, and goes on. So too when the venue refused that order. An account rule is no stop: those with a level are refused.
39. **A cancel is sent again after five seconds** if the venue still lists the order: one that came before its order did nothing.
40. **What decision 10 covers.** A position of a strategy that gives stops, for which none is known as the run halts, and which no order on its way closes. That is an entry that filled a moment before the halt, during it, or is told only afterwards, to the next start, to one that clears the halt or to `weir halt`; what filled of it is closed and the rest cancelled. It is also one whose closing order the venue refused before the strategy gave a stop. A position that the strategy holds without a stop, by its latest step, is left alone. The manifest says whether the strategy gives stops (`stops`), for `weir halt`. A run that goes on after the halt stands aside in that instrument until the strategy is flat too.
41. **A doubt lasts until the halt is cleared.** A report that can't be true may come while the run halts for another reason. It is written down (`doubt`), so a later start or `weir halt` closes nothing by itself either, as decision 6 has it.
42. **What only the fill bar knows can't be refused beforehand.** A volume cap (0021) on an order that fills inside a bar counts that bar's own volume, and margin (0022) cuts or liquidates at prices of the fill bar. The venue then fills another quantity than the model, and the run says so at the next step (`apart`, `partial`). Market orders are sent at the model's quantity under a cap, and the two orders of a reversal share it. Where the cap is zero, nothing is sent.
43. **A book with a part of the model's position stays in sync** (§3.5), and is told: `partial`, once for each difference.

### Owner's decisions, 31 December 2026

The choices are the owner's. How they are worded, here and in the guides, is still proposed.

| | Question | Decided |
|---|---|---|
| 1 | The stop of a trade that opened on the step that trips a limit | It is sent. |
| 2 | What `max_order` applies to | Orders that open a position only. It never blocks one that closes. |
| 3 | Losses after `--clear-halt`; paper runs without limits | A loss still counts from where the run began. No new warning. |
| 4 | An ordinary stop | It cancels the entries that rest. Stops and targets stay. |
| 5 | The venue refuses a position's stop, or keeps ending it | The run halts and closes that position. |
| 6 | A halt for a report that can't be true, or an account that doesn't match | It closes nothing. |
| 7 | Other positions and orders on the account | One run per account and instrument, checked at the start. `dedicated=True` is the default, so something unexpected later halts the run. |
| 8 | `unprotected` and `differs` | They are warnings too, W0985 and W0986. |
| 9 | A reversal | Two orders, one that closes and one that opens. The old stop stays until the first has filled. |
| 10 | An entry that fills while the run halts, before its stop is known | It is closed at once. Not after a halt of decision 6: then it stays open, with W0985. |

### What protects a position, state by state

An order is *open* from the moment it is written down until its end is told: all of it filled, cancelled, refused or expired.

| The orders of an instrument | What protects the position | Until |
|---|---|---|
| The entry is sent, or filled in part, on its own bar | nothing at the venue: the model's stop acts from the bar after the fill | the next step, which places the stop |
| The stop rests | the stop, for the whole book | the position is closed |
| The stop's level or size changes, the venue can amend | the stop, before and after | |
| The same, and it can't | the old stop until the new one is sent; both can only make the position smaller | the old one's cancel |
| The stop is gone from the venue's list, or covers a part only | what is left of it, for up to five seconds after the run sees it; then a new one. If the venue doesn't list that either, the run halts and closes the position | |
| An exit, the closing half of a reversal, or a `sync` order is sent | that order, and the stop | the position is closed |
| That order is refused, too late, or over with a position left | the stop, and a new `sync` order: at once, or at the next step after a refusal | |
| The venue refuses the stop, or ends it four times in a bar | the stop before it, if there was one, is placed again. The run halts and closes the position. **If the venue takes neither: nothing.** The halt says so in capitals, with W0985, and the next start or `weir halt` tries again | |
| The connection is lost, or the runner is dead | what is at the venue | the run is back |

The last stop sent for a position is kept with its level, also over a restart, and forgotten once the position is over.

### What the limits don't stop

1. **A loss inside a bar.** Limits are looked at when a bar closes.
2. **A position whose stop the venue won't take, and that it won't let the run close.** The halt says `WITHOUT A STOP AT THE VENUE`.
3. **A venue that refuses a stop only after the run is over.** A halt listens for about a second after it placed one.
4. **An entry that fills just as an ordinary stop cancels it.** It has no stop until the run goes on, and the record says so. One that fills as the run halts is closed (decision 10), unless the run's own count is in doubt: then it stays open, with W0985.
5. **Anything else in the run's instruments, with `dedicated=False`.** Positions and reduce-only orders are the whole account's: an order that closes the run's position and its stop can both fill, and sell what others hold. A lost report can keep an instrument from opening anything (`untold`). Two runs of the same program on the same instrument even share order ids. A venue's own dead man's timer is the account's in any case, and so is the equity the loss limits read.
6. **An entry that fills far from the close it was decided on.** Its value is worked out at that close.
7. **A connector that fails with an error other than a lost connection.** The process ends, not halted, with its stops still at the venue.
8. **A connector that hangs in compiled code without letting other threads run,** or in a loop of the user's own around `step()`. The watchdog is a thread. `weir halt` ends the process from outside.

### The simulated exchange

It is kinder than a real venue, also with every fault on:

- **Fills.** Any quantity fills at any price of the path. A limit order fills as soon as its price is touched, with no queue. A stop fills exactly at its level unless the price jumps past it. There is no spread, and no slippage unless given. A bar is only four prices.
- **Refusals.** It never refuses for lack of margin or buying power, never liquidates, never halts trading and never limits how often it is called. It doesn't check ticks, lots or smallest orders, only whole units where the venue says so.
- **Reports.** A late report always comes in the end, the delays are the same for every order, and the list of open orders is always right.
- **Protection.** Reduce-only and linked orders work perfectly. It charges no funding, borrow or interest.

One object is both the source and the broker, with a clock of its own that moves only while it is polled, so no test waits. A bar is four prices at even times: the open, the extreme nearer the open, the other one, the close. With every fault off, its fills equal the model's exactly, in quantity and price, on random strategies of every entry type, sleeves and portfolios. It outlives a runner that dies, and `pass_time` lets time go by without one.

### What the events of a broker's run are

`sent` (the order, written before it goes out), `amended`, `cancel`, `not_sent`, `joined`, `apart`, `partial` (the book holds a part of what the model holds), `duplicate`, `unexpected`, `notice`, `waiting` (an instrument that isn't in step yet as the run begins), `unprotected` (a stop the venue doesn't take, or an entry that filled as the run ended), `not_placed` (another order it doesn't take), `untold` (an order the venue doesn't list, and whose end it never told), `still_working` (the entries that may still fill after an ordinary stop), `differs` (the venue holds something else than the record, at a stop or a halt) and `account` (the venue's equity, read at each step when a loss limit is set). `halt`, `flatten` (with an instrument: only that one's position), `open` (a position of the model at the halt), `halted` (what became of it), `doubt` (a report that can't be true, as the run halted for another reason), `unchecked` (a step without an equity to check) and `clear_halt` are written by any run. The columns of `events.csv` and `fills.csv` haven't changed.
