# Design: a locked holdout and a trial ledger (LUC-88)

Status: **Approved (owner, 11 Dec 2026)**, with the recommended answer to each of §11's four questions. **Phases 1 to 3 are built (§13); phase 4 is not.** The measurements in §5 come from throwaway scripts run on the current `main` (a 4-vCPU cloud VM, numpy with OpenBLAS); they are described where they are used and are not committed. Revised after a review from another session: per-period multipliers keyed by time (D8), a late holdout refused (D6), the control's probes and a sweep's inner backtests not recorded (D3), the real cost of a tracked backtest (§4.3), float32-rounding equality (§5.1), one maxima file per pool, sha256 returns fingerprints, and §11's questions for the owner, since decided. Warning codes W0925–W0929 are this design's allocation. No IR version, op, input kind, FFI function or engine change is needed (D11). `python/weir/research.py` and `case-studies/bull-flag/` stay byte for byte the same (§6.3).

## 1. Problem

Design 0017 made one search honest. A sweep's deflated Sharpe ratio (D7), its effective number of trials (D8) and its max-statistic p-value (D9) count every setting in that sweep, and the best-vs-best control (D12, amended in §17) compares a maximum with maxima over the same settings.

The statistics still count one sweep. 0017 §10 says so: "the statistics count the settings of one sweep." Three kinds of trial are left out:

- **The sweeps before this one.** A researcher who runs ten sweeps of twenty settings and reports the one that worked has made 200 trials. The report counts 20.
- **The ideas tried and dropped.** A single backtest of a rule that didn't work, then another, then a sweep around the third: none of the first two is in any count.
- **The looks at the test period.** "Out of sample" means data that no decision has read. A test period that was read, even once, to check that a rule "still works" and then changed it, is in sample. Nothing in Weir records whether that happened.

§5.2 measures the first on a simulated researcher with no edge anywhere. They run up to ten sweeps on the same data and stop at the first whose own max-statistic p-value is below 0.05. That happens 41% of the time. By its sweep's own DSR, it happens 31% of the time when the settings in each sweep are correlated.

The closest precedent in this repository is the bull-flag shadow run ([case-studies/bull-flag/](../../case-studies/bull-flag/README.md#pre-registration)). Its rules are pinned by a fingerprint before any counted session. Every session is appended to a ledger (`days.csv`, `ledger.csv`), re-runs are kept in `revisions.csv`, and the verdict is refused under any other fingerprint. It is the strongest kind of holdout: days that did not exist when the rules were frozen. Most research can't wait for the future. It has a fixed history and needs the next best thing.

**Goal:** two tools, opt-in, local to the user's machine:

- **A locked holdout:** a declared final period of a dataset that Weir's backtests and sweeps don't read until it is unlocked, once. The unlock is recorded: who, when, and which program. "Out of sample" then means what it says, with an honest statement of what "locked" can and can't mean (§4.5).
- **A trial ledger:** a local record of every backtest and sweep run on a dataset through Weir: the dataset's fingerprint, the program's fingerprint, the time, and what the statistics need. With it, the deflated Sharpe ratio and the max-statistic p-value are computed against every trial recorded on the dataset, correlations included (§4.6).

Every guarantee is kept and tested: **backtest == live bit for bit**, **Rust == Python**, **no lookahead**, **no allocation or panic on the tick path** (0006 D6), and **old saved programs keep their exact outputs** (0006 D2). This design touches none of them directly. A backtest on a tracked dataset gives the same bits as a backtest on the same rows passed as a frame (§7).

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | Where the ledger lives | **In a directory next to the data file, created only when the user asks for it.** `weir.dataset("data/btc_15m.parquet", track=True, ...)` creates `data/btc_15m.parquet.weir/`, which holds the manifest (the declaration, the fingerprints, the holdout and its state), the ledger and the pooled null maxima (§4.2). A dataset opened without `track=True` and without an existing sidecar directory is a plain loader: nothing is written. For data on a read-only mount, `ledger_dir=` puts the sidecar elsewhere; its manifest's fingerprints stop it being attached to other data (§11, Q3). A plain frame passed to `backtest` is never recorded in phases 1 and 2; phase 3 adds recognition (D6). The ledger moves and is copied with the data, and two projects that read the same file share one count. | (a) **A global ledger in the home directory:** hidden state on every machine, follows the user rather than the data, and mixes unrelated projects. (b) **A ledger in the project directory:** copying the data to another project starts a fresh count with no warning. (c) **On by default for every backtest:** a backtest would write files without being asked, and on in-memory frames there is no stable place to write. |
| D2 | What the ledger records | **One JSON line per run, appended, in a hash chain.** Every line has an id, the UTC time, the kind (`declare`, `backtest`, `sweep`, `unlock`, `untracked`), Weir's version, the fingerprint of the data rows it read and their time range, and the sha256 of the previous line. A `backtest` or `sweep` line adds, per trial: the program's fingerprint (0006 §5.1's FNV-1a 64, as shown everywhere else, and the sha256 key `weir.sweep` uses to dedupe), a sha256 of its per-period returns' bits, its per-period Sharpe ratio, its number of periods and of trades. A sweep's per-trial rows, and its parameter table, go to a numpy file next to the ledger, named by the line and hashed into it. `who` is recorded on `declare` and `unlock` only, as the user gives it (D7). **Not recorded:** program source (except the IR text of unlocked programs, D7), hostnames, absolute paths, environment variables. | (a) **Every trial's per-period returns:** 20 KB per trial, 400 MB for one sweep of 20,000 settings. The statistics need much less (D8). (b) **Counts only:** DSR needs the variance of the trials' Sharpe ratios, and N_eff and the p-value need their correlations (D8). (c) **A SQLite file:** one more format to read; a JSON-lines file can be read with any tool and diffed in git. |
| D3 | What counts as a trial | **Each distinct (program, rows) run whose result reached the user through a tracked dataset:** `backtest` of a signal, strategy or portfolio, every distinct setting of a sweep, and every program evaluated at an unlock. **Distinct** means a different sha256 of the returns' bits: the same program on the same rows twice is one trial, and so are two programs that trade identically (0017 §4.1 step 5). Settings inside a sweep whose factory or program fails are recorded in its rows and not counted; a whole run that raises records nothing (§4.3). Flat trials (never trade) are recorded and not counted, as in 0017. A signal's backtest without a score has no Sharpe ratio: it is counted in `n_all` and stays outside the statistics. **Not trials:** `warmup` and `live`; backtests a recorded run makes internally (a sweep's settings are recorded once, by the sweep); reruns of a recorded trial (`sw.result(i)`, `sw.curve(i)`); and the random-entry control's runs, which choose nothing. The control is skipped by its probe (`with_entries()`, a strategy flagged `_entries_from_data`), so `weir.research.random_entry_control` on a dataset records its real backtest, a rerun that adds no trial, and none of its 300 random runs, with no edit to research.py. | (a) **Count every call:** running the same backtest twice is not a second idea. (b) **Count only sweeps:** a dropped idea is usually one backtest. |
| D4 | Which trials a statistic counts | **Every trial on the dataset.** Unrelated ideas tried on the same data are part of the search, because only one of them will be reported. The ledger's statistics can be read for a tag (`ds.ledger.stats(tag="trend")`), but such a figure is labelled as a subset, and the headline in `sw.report()` is always the whole dataset. | Let the user scope the count to "this project": a count the user can narrow after seeing results is the problem this design exists to fix. |
| D5 | Dataset fingerprints | **A sha256 of the data's content in a canonical form**, shown as its first 16 hex digits: the timestamps as int64 microseconds (0003 D1), the instrument labels for a panel (as label codes and the label table), and each column, sorted by name, as its name and its float64 bits, with every NaN made the same quiet NaN. The manifest holds three: the **visible** rows, the **holdout** rows, and both. A lossless re-encoding (Parquet to Feather, a new compression) keeps the fingerprint. A float32 round trip changes it (§5.3). Cost: 10 ms for 140,000 15-minute bars × 5 columns, and about 130 ms for a 200-instrument, 10-year daily panel as prototyped (5 ms of that when the labels are hashed as codes). | (a) **A hash of the file's bytes:** a re-encoding changes it without changing the data, and it can't separate the holdout rows from the rest. (b) **FNV-1a 64 as for programs:** enough for identity, but the holdout's fingerprint is a commitment (D7), and sha256 costs the same here. |
| D6 | How the holdout is declared and enforced | **Declared once, by a start time, in the manifest: `holdout="2025-07-01"` locks every row at or after it, on every instrument.** It is open-ended, so rows appended to the file later join the holdout. It can't be moved: an earlier start would relabel rows already read as unseen, and a later one would unlock part of it unrecorded. **A start at or before the last row that any recorded run read is refused** (the ledger records each run's time range, and `untracked` looks count too), with that row's timestamp in the message. So a dataset tracked before it had a holdout can lock only rows appended after its last run. **Enforced** means, honestly (§4.5): `ds.frame()`, `backtest(ds)` and `weir.sweep(make, ds)` read the visible rows only. No Weir call returns a holdout row before the unlock. The unlock is the only way through Weir, and it is recorded. Phase 3 adds **recognition**: a frame passed to `backtest` or `weir.sweep` that holds rows of a tracked dataset opened in the same process is recorded as a trial on it, and one that holds rows of its locked holdout warns **W0927** and is recorded as an `untracked` look. Nothing stops a user from reading the file with pandas and computing outside Weir, editing the manifest, or deleting the sidecar directory. The ledger is a record against self-deception, not a defence against an adversary. | (a) **Encrypt the holdout rows** with a key kept in the manifest: the key sits next to the lock. That is theatre, and it makes Weir a data store. (b) **A key held elsewhere** (a server, a time-lock puzzle): needs a network or minutes of computation, against D9 and the threat model. (c) **No enforcement, only a convention** ("don't read after 2025-07-01"): no record, so no one, including the user a year later, can tell whether it held. |
| D7 | How the holdout is unlocked | **`ds.unlock(program, reason=...)`, once.** It runs each given program (one, or a short list chosen in advance) over the full data, so indicators are warm as in a deployment (0017 §4.5), and reports `stats()` on the holdout's periods only. With several programs it adds the max-statistic p-value among them. One irreversible `unlock` line records who (`who=`, required on `declare` and `unlock`, or the `WEIR_WHO` environment variable; any name, handle or initials the user chooses), when, the reason, each program's fingerprint and IR text (saved in the sidecar), whether the ledger had seen each program before, the ledger's statistics at that moment (D8) and the holdout results. The holdout is then **spent**: its rows become visible, every report on the dataset says so, and runs that read them warn **W0928** (results over those periods are in sample). A second unlock is refused. A new holdout can be declared only on rows after the last row present at the unlock (`ds.declare_next_holdout()`). | (a) **Unlock without a program** ("let me look"): the look is what the record is for. Unlocking for deployment is still possible: the program to deploy is the one named. (b) **Unlock per program, many times:** each unlock is a test on the same holdout, which brings back the multiple testing the holdout exists to avoid. (c) **Re-lock after unlocking:** the rows have been read. |
| D8 | How ledger counts feed DSR and N_eff | **The same three statistics as 0017, computed over every trial on the dataset, beside the per-sweep ones and never in their place.** `dsr_ledger` is the published DSR with N = the distinct counted trials and V = the sample variance of their per-period Sharpe ratios (from D2's rows). `p_max_ledger`, `n_eff_ledger` and `dsr_eff_ledger` come from 0017 §4.3's multiplier draws with **one fixed set of multipliers per dataset, each period's drawn from a counter-based generator keyed by (the manifest's seed, the period's start time)**. A period's multipliers therefore never depend on how many periods the grid has, so appending rows or declaring a holdout can't change them. Then each run's null maxima are its own draws' maxima, and the maxima over every trial ever recorded are the element-wise maximum of each run's maxima. The ledger keeps one pooled array of 10,000 float32 maxima (40 KB) per pool (§4.6), updated by every run. On a test it gave the joint draws to float32 rounding (§5.1). Correlations between trials of different runs are kept, because the same multipliers are applied to all of them. Duplicates are harmless, because a maximum is idempotent. The report also gives the number of **looks** (runs recorded) and says the p-value is valid for one look. Read after every sweep, as a stopping rule, it rejected at 11–15% instead of 5% (§5.2). The holdout is the answer to that. | (a) **A ledger count in the current sweep's DSR, with this sweep's V:** N and V would describe different sets of trials. (b) **Store every trial's returns and recompute:** D2a's size, for the same numbers. (c) **A min-p correction over looks**, from the same stored maxima: measured in §5.2, it brings 14.7% down to 10.7%, not to 5%, and it is not a published statistic. (d) **An eigenvalue N_eff over stored returns:** 0017 D8a's double count. |
| D9 | Privacy | **Nothing leaves the machine.** The module makes no network call, and a test runs all of its paths with sockets disabled. It sends no telemetry and keeps no state outside the sidecar directory. It records no hostname, no absolute path and no source except unlocked programs' IR (D2, D7). `who` has no default: the user gives it (`who=` or `WEIR_WHO`), and it appears only on `declare` and `unlock`. The README lists exactly what the files hold, because a user who commits the sidecar to a public repository publishes it. | Record the hostname and full paths for a richer audit trail: they identify the user's machine and directory layout in a file meant to travel with the data. |
| D10 | Integrity of the files | **Append-only and tamper-evident, in the bull-flag ledger's style.** One OS lock on `.lock` (`flock`, `msvcrt.locking` on Windows) for each write, so concurrent processes queue. Each line is written whole with one `write` call and an `fsync`. A torn last line (a killed process) is dropped on read and reported. Each line holds the sha256 of the line before it and of each pool's maxima file after it, so an edited, removed or reordered line, or an edited maxima file, breaks the chain. A broken chain warns **W0926** on every report until `ds.ledger.acknowledge(reason=...)` records it. The pooled maxima file is replaced atomically (written to a temporary file, then renamed). For an external timestamp, the user can commit the sidecar to git, as the shadow run commits its ledger to a data branch. | (a) **Rewrite-in-place files:** a killed run can lose the ledger. (b) **Signatures:** need a key, and the key is local too. A hash chain detects accidents and casual edits, which is the threat model (D6). |
| D11 | Placement and compatibility | **A new module, `python/weir/ledger.py`, with `weir.dataset` and `weir.Dataset` exported.** The entry points that take data accept a `Dataset`: `backtest` on signals, strategies and portfolios, and `weir.sweep`. Each calls one helper at its top and one at its end, and the rows they run are exactly `ds.frame()`'s, so the results are the same bits. A per-process guard makes calls inside a recorded run (a sweep's settings, `sw.result(i)`, the controls) record nothing, and the hook ignores `with_entries()` probes (D3). **No IR, engine, C ABI or tick-path change.** `live()` and `warmup` read data as today and never touch the ledger. New private helpers go in `overfitting.py`, and its public functions' outputs don't change. `weir.research` (research.py) is not edited, so the shadow run's hash of it holds. | (a) **Statistics on the ledger as new arguments to `weir.research.deflated_sharpe`:** edits research.py, which the shadow run hashes. (b) **A wrapper around `backtest`** (`ds.backtest(prog)`): two ways to run the same thing, and the plain one would be the one people use. |
| D12 | Tests | **Each decision has a test, and §7 lists them**: the fingerprint's canonical form and its invariance under re-encoding; bit-equal results through a dataset and through a frame; the holdout never reaching a run before the unlock; a single unlock; a late holdout refused; the pooled maxima equal to the joint draws to 10⁻⁶; multipliers unchanged when the grid grows; the random-entry control adding no trials; the ledger statistics on a known answer; the chain detecting each edit; a torn line; concurrent writers; no network; and the calibration of §5.2 at a reduced size. Each comes with planted bugs (§7.2). | Tests on the statistics alone: most of what can go wrong here is bookkeeping. |

## 3. API sketch

```python
import weir
from weir.research import random_settings, uniform, integers

# Once: declare the dataset, its period grid and its holdout. Writes data/btc_15m.parquet.weir/.
ds = weir.dataset("data/btc_15m.parquet", track=True,
                  holdout="2025-07-01",          # every row at or after it is locked (D6)
                  freq="D", periods=365,          # the grid the ledger's statistics use, as stats() takes them
                  who="lb")                       # recorded on declare and unlock; or set WEIR_WHO (D7, D9)
ds                 # Dataset btc_15m.parquet: 140,256 rows to 2025-06-30 visible, fingerprint 3f2a91c0d4e8b716;
                   # holdout from 2025-07-01, locked, 35,040 rows (fingerprint 9b0c...);
                   # with 365 holdout periods, an annualised Sharpe below about 1.96 can't be told from zero at 95%
ds.frame()         # the visible rows only, as a pandas frame (or Polars/Arrow, as the file loads)

# Every run on ds is recorded (D3).
res = cross.backtest(ds)                          # the same bits as cross.backtest(ds.frame())
sw = weir.sweep(make, ds, settings=random_settings(space, n=2_000, seed=1))
sw.report()        # 0017's figures for this sweep, then the ledger's (D8):
                   #   ledger: 2,214 trials (2,031 distinct) in 9 runs since 2026-12-09; N_eff 38.4
                   #   DSR 0.31, dsr_eff 0.52, max-statistic p 0.44 (valid for one look; 9 looks so far)

ds.ledger.stats()                  # the same figures for the ledger's best trial, or stats(program=...)
ds.ledger.entries()                # a DataFrame, one row per run
ds.ledger.trials()                 # one row per recorded trial: run, program fingerprint, returns fingerprint,
                                   # Sharpe, periods, trades, counted

# Once: the holdout. Everything above stays recorded; this is irreversible (D7).
h = ds.unlock(sw.program(17), reason="best of the momentum sweep, chosen 2026-12-20", who="lb")
h.stats            # stats() over the holdout's periods only
h.record           # the unlock line: who, when, the program's fingerprint, the ledger's figures at that moment
ds.holdout_frame() # now available; runs that read it warn W0928
```

A dataset can also be loaded with a function, for files pandas can't read alone: `weir.dataset(path, track=True, loader=read_my_format, ...)`. The fingerprint is of the loaded frame, so it doesn't matter how the file is stored.

**Opening an existing dataset** reads its manifest: `weir.dataset("data/btc_15m.parquet")` is enough once it has a sidecar directory. Passing a holdout or a grid that differs from the manifest's is refused with the manifest's values in the message.

**Views.** `ds.between("2023-01-01", "2024-01-01")` is a dataset on a sub-range of the visible rows. Runs on it are recorded with that range (§4.6 handles their periods).

## 4. Semantics

### 4.1 Datasets and fingerprints (D5)

A dataset is one file, or one `loader` call, that gives a pandas frame (a single instrument, or a long panel indexed by timestamp and instrument), as `backtest` accepts today. Polars and Arrow frames are converted for the fingerprint only, and the frame handed to runs keeps its library.

**The canonical form**, fed to sha256 in this order, each part preceded by its length as 8 bytes:

1. `time`: the timestamps as little-endian int64 microseconds since the epoch, UTC (0003 D1).
2. For a panel, `instrument`: the label codes (int32) in row order, then the label table as UTF-8, NUL-separated.
3. For each column, sorted by name: the name as UTF-8 and the column as little-endian float64, after Weir's own conversion (`frames.as_float64`), with every NaN written as the same quiet NaN. A column Weir can't convert to float64 is hashed as its UTF-8 text, so the fingerprint covers it without Weir reading it.

The manifest stores three fingerprints: `visible` (rows before the holdout's start), `holdout` (rows from it on, at declaration) and `all`. Each run records the fingerprint of the rows it read, so a view's runs have their own.

**Revised data.** If the file changes (a vendor revises a value), the visible fingerprint at the next open differs from the manifest's. The dataset still opens, warns **W0925** with both fingerprints, and records the new one on a `revise` line. Trials on either version count: they are tries at the same question. If the holdout rows at declaration changed before the unlock, the unlock says so, because the holdout fingerprint is a commitment: the data unlocked is the data locked, or the record shows it isn't.

### 4.2 The sidecar directory (D1, D2, D10)

```text
data/btc_15m.parquet.weir/
  manifest.json      the declaration: format version, the dataset's id and seed, freq, periods, block,
                     the grid, the holdout's start, state (locked or spent), the three fingerprints
  ledger.jsonl       one line per run, append-only, hash-chained
  runs/<id>.npz      per-trial rows of a sweep (program and returns fingerprints, Sharpe, periods,
                     trades, counted) and its parameter table; hashed into its ledger line
  maxima/<pool>.f32  the pooled null maxima, one file per pool (returns, or a signal score's name, §4.6):
                     10,000 float32 (40 KB) each, replaced atomically, each hashed into every ledger line
  unlocked/<fp>.weir-ir   the IR text of each program evaluated at the unlock
  .lock              the OS lock; never meant to be committed
```

The manifest is written once at declaration and again at the unlock. Every change to it is also a ledger line, so the ledger alone can rebuild its history.

A `backtest` line for one trial holds its row inline, so the common case writes one line and no other file. A sweep writes one `runs/<id>.npz` (about 50 bytes per setting: 1 MB for 20,000 settings) and one line.

### 4.3 What a run records (D3)

A run on a tracked dataset is recorded **when it finishes**, under the lock: first the trial rows, then the updated pooled maxima, then the ledger line. A whole run that raises or is interrupted records nothing; settings that fail inside a sweep that finishes are recorded in its rows with their error and not counted (D3). A run's result is not returned to the user until its line is written. If a write fails (a full disk, a read-only directory), the run raises with the reason and returns nothing. A result returned without a record would be the untracked trial this design exists to prevent.

For each trial, the per-period returns are D6 of 0017: the equity resampled to the dataset's `freq` exactly as `stats()` does it, on the periods of the dataset's grid that the run covers. From them come the returns fingerprint (a sha256 of the column's float64 bits: 0017 §12's 64-bit fingerprint is confirmed there by comparing values, and the ledger keeps no values to compare), the per-period Sharpe ratio (mean over sd, `ddof=1`) and the trial's null projections (§4.6).

A sweep already computes all of these per setting. The ledger only adds the projections, which `deflated_sharpe` also computes for the sweep's own report (§5.1: 0.9 s for 5,000 settings × 2,520 periods). For a single backtest the product itself is small (2 ms at T = 2,520), but drawing the 10,000 × T multipliers is not: one column through `_null_maxima` took 0.13 s at T = 1,461 and 0.23 s at T = 2,520 on this VM, almost all of it drawing (another session measured 0.74 s and 1.7 s on its machine). So each process builds the dataset's multipliers once, on the first tracked run, and keeps them: 100 MB as float32 at T = 2,520, built in 0.29 s with the per-period generator of §4.6 (§5.1). A tracked backtest then costs a few milliseconds over an untracked one. The first costs the build.

### 4.4 The holdout: declared, enforced, unlocked (D6, D7)

**Declared.** `holdout=` is a timestamp, interpreted as `backtest` interprets index values (0003). Rows with timestamp ≥ the start are the holdout, on every instrument. The declaration records the visible and holdout row counts and fingerprints, the time and who. **A start at or before the last timestamp any recorded run read is refused** (D6): before a holdout exists, a tracked run reads every row, and the ledger knows which. So the holdout is unseen through Weir whenever a declaration succeeds. A dataset tracked without a holdout can declare one only on rows appended after its last run.

**Enforced through Weir.** The dataset loads the file and keeps only the visible rows in any object it returns or runs on. `ds.frame()`, `backtest(ds)`, `weir.sweep(make, ds)` and views all see the visible rows. `ds.holdout_frame()` raises before the unlock. A program run on `ds` can't read a holdout row, because the rows it receives end before the holdout. Indicators near the boundary see the history before it, never after, as in any truncated backtest (no lookahead, 0017 §6).

**The grid.** The ledger's statistics live on the period grid of the rows runs can read, at `freq` (0017 D6). The grid can grow: rows appended to a dataset with no holdout add periods. Each period's multipliers are keyed by its start time (§4.6), so a growing grid adds multipliers without changing any existing one, and the stored maxima stay valid. Earlier trials are zero on the new periods, as a view is outside its range.

**Unlocked.** `ds.unlock(programs, reason=...)`:

1. Refuses a second unlock, and a call with no program.
2. Loads all rows (visible and holdout) and checks the holdout's rows present at declaration against their fingerprint. The result is reported whatever it is.
3. Runs each program on all rows, and computes `stats()` over the holdout's periods only, with the dataset's `periods` and `freq`. With k > 1 programs, it also computes the max-statistic p-value among the k on the holdout periods (0017 §4.3, k columns).
4. Computes the ledger's statistics (§4.6) for each program, as of the moment before the unlock.
5. Writes the `unlock` line and the programs' IR text, sets the manifest's state to `spent`, and returns the holdout results with the record.

After the unlock, the holdout's rows are part of `ds.frame()`. Runs that read them warn **W0928** once per process and are recorded with a `spent` flag. The ledger's statistics stay on the original grid, because the holdout periods are no longer a separate test. `ds.declare_next_holdout()` locks the rows after the last row present at the unlock, for data still to come. It is the shadow run's kind of holdout: periods that did not exist when the program was chosen.

**The holdout's power.** At declaration, the dataset prints the smallest annualised Sharpe ratio whose 95% interval (Lo 2002, normal returns) would exclude zero over the holdout's periods: about 1.96 · √(periods / T_holdout). For one year of daily periods that is 1.96, and for two years 1.39. A holdout too short to confirm any plausible edge is better known before it is spent.

### 4.5 What "enforced" can honestly mean (D6)

The user can always copy the data. The file is on their disk, and the holdout rows are in it. So the design makes three promises and no others:

1. **No accident through Weir.** No Weir function returns or runs on a locked holdout row. Reading the holdout through Weir takes a deliberate, named call.
2. **No look through Weir without a record.** The unlock is the only way through Weir. It is one-time, it names the program, and the record survives the session. A user, a reviewer or the same user a year later can read what was tested, against what count of trials, and when.
3. **Recognition of the common copies** (phase 3). In a process that opened a tracked dataset, a frame passed to `backtest` or `weir.sweep` is checked against sampled rows of that dataset (§4.7). If it holds rows of the visible part, the run is recorded on the dataset. If it holds rows of the locked holdout, the run warns W0927 and is recorded as an `untracked` look, and every later report shows it. This catches `pd.read_parquet` of the same file followed by a backtest, and `ds.frame()` followed by a backtest of the frame. It is not meant to catch evasion.

**Not promised:** that nothing outside Weir reads the file (pandas, a spreadsheet, another library); that a process that never opened the dataset is noticed; that a modified copy (rounded, resampled, renamed columns) is recognised; or that the sidecar directory isn't edited or deleted. The hash chain and the holdout's fingerprint make edits detectable (D10). Deletion leaves no ledger, which is visible to anyone who expected one. Committing the sidecar directory to git gives an external record of when each line existed.

The threat model is the honest researcher's own optimism, and a team that wants its "out of sample" to be checkable. Weir's other checks have the same shape: a user can always compute a lookahead column in pandas, and W0101 can't see it. Weir makes the honest path the easy one and the other path visible.

### 4.6 The ledger's statistics (D8)

Notation as in 0017 §4.2–§4.3. The dataset's grid has T periods. Let *C* be the set of counted trials: distinct returns fingerprints, not flat, not failed, scored. For trial *n*, ŜRₙ is its per-period Sharpe ratio over its own Tₙ periods (Tₙ ≤ T for views).

**The multipliers.** For each block of the grid (`block` from the manifest, default 1; blocks aligned to the first period the dataset was tracked from), B = 10,000 standard normals from a counter-based generator keyed by (the manifest's seed, the block's start time in µs): `Generator(Philox(key=[seed, start]))`. The seed is drawn once and stored at the first tracked run. A period's multipliers belong to the period, not to a trial's position or to the grid's length. So a trial on a view uses the multipliers of its own periods, two trials that share periods share multipliers, and appending periods never changes an existing one. 0017's `_multiplier_sums` draws a (draws × T) array from `default_rng(seed)`, in which every value depends on T, so the ledger can't reuse it; its own draws are a different but equally valid sample, and `deflated_sharpe` is unchanged.

**A trial's projections.** Zₜₙ = (rₜₙ − r̄ₙ) / (sₙ · √(Tₙ(Tₙ − 1))) on the trial's periods, 0 elsewhere on the grid (with `block` > 1, summed per grid block). Its B projections are g · Z₋ₙ, each with null variance 1/Tₙ, the null variance of its estimated Sharpe ratio, and with every other trial's correlation through the shared periods.

**The pooled maxima.** M ∈ ℝ^B, Mᵦ = max over every trial ever recorded of its b-th projection. A run updates M ← max(M, the run's own maxima). Because the maximum is idempotent and associative, M doesn't depend on the order of runs or on duplicates, and it equals the maxima of the joint draws over all trials (§5.1).

**The statistics** for a selected trial *s* (default: the best counted trial in the ledger; `sw.report()` uses the sweep's best; `ds.ledger.stats(program=p)` uses p's trial):

```text
n_ledger        = |C|
V_ledger        = sample variance (ddof=1) of ŜRₙ, n ∈ C
dsr_ledger      = PSR(ŜRₛ; SR₀ = √V_ledger · e(n_ledger)), with Tₛ, skew and kurtosis of s     (0017 §4.2)
dsr_eff_ledger  = PSR(ŜRₛ; mean(M))
n_eff_ledger    = N solving √V_ledger · e(N) = mean(M) on [2, n_ledger]                           (0017 §4.3)
p_max_ledger    = (1 + #{Mᵦ ≥ ŜRₛ}) / (B + 1)
looks           = the number of backtest and sweep lines
```

The report also gives `n_all` (every recorded trial, counted or not), the number of runs, the first run's date, the unlock state and any `untracked` looks.

- **Mixed lengths.** A trial on a short view has a noisier Sharpe ratio, so it widens V_ledger and its projections have a wider null. Both make the statistics more conservative, never less.
- **If s isn't the ledger's best**, p_max_ledger still compares it with the null maximum over every trial, which is the right null for "chosen after all of these". It is only conservative if the user would have reported the better one.
- **Signals scored by IC** (`score=`) and returns are different measures. The ledger keeps one pool per measure (returns, or the score function's name), each with its own maxima file and trials, and a selected trial is compared within its own pool.
- **Determinism.** The multipliers depend on the seed and the periods' start times only. The products run in float32 as in 0017 §12, and they are deterministic for a given BLAS build. The pooled array on disk is the authority, so the ledger's figures don't move when it is read on another machine.

### 4.7 Recognition (phase 3, D6)

At declaration the manifest stores, for up to 1,024 rows of the visible part and 1,024 of the holdout (evenly spaced, so any range longer than about 1/1,024 of the data contains some), their timestamp, instrument and a 64-bit hash of each column's bits. Each process keeps a registry of the tracked datasets it opened.

When a frame (not a `Dataset`) is passed to `backtest` or `weir.sweep` and the registry is not empty, the entry point looks up the sampled timestamps in the frame's index (a sorted search) and compares the hashes of the columns with matching names. A visible match is recorded as a run on that dataset, with the frame's own fingerprint. A holdout match warns W0927 and writes an `untracked` line. The prototype matched 64 rows in 1.9 ms row by row (§5.3), and a vectorised lookup of 2,048 is a few milliseconds per run. When no tracked dataset is open, the check costs one empty-registry test.

**Backtests in chunks** (design 0032). A run in chunks keeps neither its rows nor the returns a ledger line is made of, so it can't be recorded, and it would read past a locked holdout. It is refused, by the dataset's name:

- **`weir.read_parquet` of a tracked file:** before anything is read. The dataset is known by the ledger beside the file, also through a symbolic link, a hard link in the same folder or the folder it is in, or because it is open. Turning recognition off doesn't change this.
- **Rows of an open dataset** in `weir.chunks`, or in a copy of its file: each chunk is compared with the samples above and the matches are added up, so chunks of one row are told too. The run is refused when at least half of the sampled rows found in it agree: as soon as 64 are found, or at its end, before it gives a result or leaves a file. A Parquet file is read again before it is refused, with the columns the program doesn't read: a resampled copy keeps the closes (or the opens) at its own times and isn't the dataset's rows, and it runs here as it does whole.
- **Not noticed,** as with plain frames: a copy, a hard link in another folder or a list of frames when the dataset isn't open in the process, a ledger in another folder (`ledger_dir=`) that isn't open, values that were changed, a single instrument cut out of a panel, and a stretch so short that it holds no sampled row.

## 5. Measurements (throwaway scripts, not committed)

### 5.1 The pooled maxima equal the joint draws, and what they cost

**The script** built four blocks of returns on T = 1,000 periods: 50 settings at ρ = 0.9, 200 at ρ = 0.5, 1,000 independent and 7 at ρ = 0.99. It computed `overfitting._null_maxima` (10,000 draws, seed 3) on each block alone and on the four together, and compared the element-wise maximum of the four with the joint maxima.

| `block` | Draws bit-equal | Largest difference | mean(M), joint / pooled |
|---:|---:|---:|---|
| 1 | 10,000 of 10,000 | 0 | 0.103020 / 0.103020 |
| 10 | 9,983 of 10,000 | 6.0 × 10⁻⁸ | 0.102427 / 0.102427 |
| 1, fifty one-column runs pooled | 1,657 of 10,000 | 8.9 × 10⁻⁸ | equal to 6 digits |

The float32 product's rounding depends on the matrix's width: BLAS takes another path for one column than for many, so one-column runs (single backtests) pooled match the joint draws to float32 rounding, not bit for bit (a review in another session measured 1,802 of 10,000 and 9.7 × 10⁻⁸). The same holds at `block` = 10. That is far below the draws' own noise, and the tests hold 10⁻⁶ at every block size. The ledger defines its figure as the pooled array, so its result is deterministic whichever way the trials were grouped. The maxima of one 5,000 × 2,520 sweep took 0.89 s, and its 10,000 maxima take 40 KB as float32.

**The cost of one backtest.** `_null_maxima` on one column took 0.13 s at T = 1,461 and 0.23 s at T = 2,520, of which drawing the multipliers was 0.14 s and 0.24 s and the product 1–2 ms. The per-period generator of §4.6 (`Philox` keyed by period) built all 2,520 × 10,000 multipliers in 0.29 s, 100 MB as float32. Hence §4.3's cache: built once per process, then a few milliseconds per tracked backtest. 0017's generator can't be cached across grid lengths, because every value it draws depends on T: drawing (2, 5) and (2, 6) from the same seed gives different values in the second row.

### 5.2 A researcher who keeps sweeping

**The script.** It simulates no edge anywhere: T = 500 periods, ten sweeps of 20 settings each, 2,000 multiplier draws from one fixed generator (as the ledger's are), and 3,000 repetitions per row (a binomial standard error of 0.4 points at 5%). The researcher stops at the first sweep whose own p_max is below 0.05. A second researcher stops at the first sweep whose own DSR is above 0.95. Three structures: independent settings and sweeps; settings correlated within each sweep (ρ = 0.8) with independent sweeps (new ideas); and correlated within sweeps, with sweeps correlated with each other at 0.5 (variations on one idea).

| Structure | Sweep's p_max < 0.05 at some sweep | Ledger's p_max < 0.05 at that sweep | Ledger's p_max < 0.05 at any sweep | Ledger's p_max < 0.05 once, after all ten | Sweep's DSR > 0.95 at some sweep | Ledger's DSR > 0.95 at that sweep |
|---|---:|---:|---:|---:|---:|---:|
| Independent | 41.6% | 14.5% | 15.3% | 5.8% | 0.9% | 0.3% |
| ρ = 0.8 within, sweeps independent | 40.9% | 13.8% | 14.5% | 6.1% | 30.5% | 3.7% |
| ρ = 0.8 within, 0.5 between | 26.1% | 10.7% | 11.8% | 4.8% | 19.9% | 3.6% |

- **Per sweep, the search's luck goes uncounted:** 41% false positives where 5% was promised, and 31% for DSR when settings are correlated. 0017's calibration (DSR ≤ 5% per sweep) holds for one sweep. Ten sweeps of 3.5% are 30%.
- **The ledger's count fixes the count.** Read once, after the search, its p-value rejects at 4.8–6.1%, near the nominal rate. The 6.1% row is 2.75 standard errors above 5%, about where 0017 §12's own calibration sits. The build repeats it at a larger size (§7). Its DSR stays under 5% in every row.
- **It does not fix stopping.** Read after every sweep and acted on at the first success, the ledger's p-value rejects at 11–15%. Each look is another test, and stopping when something looks good selects the lucky moment. A second run of the same setup (its own seed) tried a min-p correction over looks, computed from the same stored maxima:

| Structure | Ledger's p_max at the stopping sweep | Min-p over looks at the stopping sweep | Min-p over looks, once, after all ten |
|---|---:|---:|---:|
| Independent | 14.7% | 10.7% | 6.1% |
| ρ = 0.8 within, sweeps independent | 14.0% | 10.0% | 5.4% |
| ρ = 0.8 within, 0.5 between | 11.2% | 8.6% | 5.9% |

It helps, but it doesn't reach 5%, because the stopping time is chosen by the data. No correction that knows only what happened can undo that, which is why D8 rejects it. **The answer to stopping is the holdout:** one test, chosen before the rows are read, of a program that no look at those rows selected. By construction, that test rejects at its stated rate under the null, however many looks preceded it. The ledger tells the reader how hard the search was. The holdout tells them whether the result survived it.

### 5.3 Fingerprints and recognition

On synthetic frames (numpy 2.5, pandas 3.0):

| Data | sha256 | blake2b |
|---|---:|---:|
| 140,000 15-minute bars × 5 columns | 10 ms | 11 ms |
| 200 instruments × 2,520 business days × 6 columns (504,000 rows) | 131 ms | 133 ms |

Most of the panel's time is joining 504,000 instrument labels. Hashing the label codes and the label table instead took 5 ms. sha256 is used: it is as fast here and is the standard commitment.

- A float32 round trip of the same frame changes the fingerprint, as it should: the values changed.
- A CSV written and read back by pandas' defaults also changed it, so CSV keeps the fingerprint only if its writer round-trips floats.
- Parquet couldn't be tested here (no pyarrow in the environment). By construction, any format that keeps the float64 values keeps the fingerprint.
- Recognition matched all 64 sampled holdout rows in a frame of 140,000 in 1.9 ms, looked up one by one.

### 5.4 Size on disk

- The pooled maxima: 40 KB per dataset, whatever the number of runs.
- A single backtest: one line of about 400 bytes.
- A sweep: one line, plus about 50 bytes per setting and its parameter table (about 1 MB for 20,000 settings).
- A year of daily research of 20 backtests and two 2,000-setting sweeps a day: about 75 MB.

## 6. Implementation plan

### 6.1 What is built where

- **`python/weir/ledger.py` (new):** `Dataset` (loading, views, the visible/holdout split, `frame`, `holdout_frame`, `unlock`, `declare_next_holdout`), `Ledger` (the manifest, the lock, the chained append, the pooled maxima, `entries`, `trials`, `stats`, `acknowledge`), the canonical fingerprint, the per-process registry, and the two hooks the entry points call: `enter(data)` returns the rows to run and a recorder (or `None` for a plain frame with nothing open), and `recorder.done(result_or_rows)` writes the line and returns.
- **`python/weir/overfitting.py`:** two private helpers: the projections of returns on a grid with a given multiplier array, and the ledger's statistics from (Sharpe ratios, pooled maxima, selected trial). `_multiplier_sums` and every public function keep their outputs bit for bit (a test).
- **The entry points:** `backtest` in `compiler.py` (signals), `orders.py` (strategies) and `portfolio.py`, and `weir.sweep` in `sweep.py`, call `enter` at the top and `done` before returning. `SweepResult.report()` adds the ledger block when the sweep ran on a dataset. Other threads are building in `compiler.py` and `sweep.py`, so these few lines land after their work, and the phase's PR rebases onto it.
- **`python/weir/diagnostics.py`:** explanations for W0925–W0929.
- **`python/weir/__init__.py`:** exports `dataset` and `Dataset`.
- **README:** a section after "Research: is the best setting luck?", and the caveat in it updated (§6.2).

### 6.2 Warning codes

| Code | When | Message (sketch) |
|---|---|---|
| W0925 | A tracked dataset's visible rows changed since the last recorded fingerprint | "the data in btc_15m.parquet changed since 2026-12-09 (fingerprint 3f2a… is now 77c1…): trials on both are counted" |
| W0926 | A torn last line was dropped, or the hash chain is broken, until acknowledged | "the ledger's line 214 doesn't follow line 213: lines were edited, removed or reordered; the counts may be low" |
| W0927 | A frame holding rows of a locked holdout reached `backtest` or `weir.sweep` (phase 3) | "this frame holds rows of btc_15m.parquet's locked holdout (from 2025-07-01); recorded as an untracked look" |
| W0928 | A run reads a spent holdout's rows | "btc_15m.parquet's holdout was unlocked on 2026-12-20: results over periods from 2025-07-01 are in sample" |
| W0929 | A sweep's own statistics are read (`deflated_sharpe`, `report`) while its dataset's ledger holds more trials | "this sweep's DSR and p-value count its 2,000 settings; the dataset's ledger holds 2,214 trials: see the ledger's figures in report()" |

### 6.3 What doesn't change

- No IR version, op, input kind, FFI function, C header entry or engine code. The tick path is untouched.
- `weir.research` (`python/weir/research.py`) is not edited. The shadow run's fingerprint 8ba095ba62282b60 covers `weir.research.stats`, and every `days.csv` row hashes research.py, so neither moves. The ledger's statistics live in `overfitting.py` and `ledger.py`, and they are reached through `Dataset` and `SweepResult`.
- `case-studies/bull-flag/` is not edited. The shadow run keeps its own pre-registration and ledger, which remain the stronger, forward-looking design. This design generalises the parts of it that a fixed history allows: a fingerprinted commitment, an append-only record and a single counted look.
- Old saved programs, and all results on plain frames, are unchanged.

## 7. Testing

### 7.1 Tests

`tests/test_ledger.py`, with temporary directories, synthetic data and no network:

- **Fingerprints:** a hand-built frame's fingerprint against a hand-computed sha256 of the canonical bytes. Unchanged by column order, NaN payloads, the frame's library (pandas, Polars, Arrow) and a pickle round trip. Changed by one bit of one value, a renamed column, one timestamp moved by 1 µs, and an instrument relabelled.
- **Same bits:** for a signal, a single-instrument strategy, a sleeve strategy on a panel and a portfolio, `backtest(ds)` equals `backtest(ds.frame())` bit for bit on both engines. A sweep on `ds` equals the same sweep on `ds.frame()` in every row.
- **The holdout never reaches a run:** a test-only hook records the rows each run receives. Through `backtest`, `weir.sweep` and views, the last timestamp received is the last visible one, on every instrument. `holdout_frame()` raises before the unlock. Rows appended to the file after declaration are in the holdout.
- **The unlock:** stats over the holdout periods equal a hand-made run on all rows, cut to those periods. A second unlock is refused, and so is one without a program. The record holds who, when, the reason, fingerprints and the IR text. A changed holdout row is reported. Runs after the unlock warn W0928 and are flagged. `declare_next_holdout()` starts after the last row present at the unlock.
- **The pooled maxima:** after runs in any order, with duplicates and views, the pooled array equals the joint draws over all trials' returns (with the same multipliers) to float32 rounding, within 10⁻⁶, at `block` 1 and 10, with one-column runs included. A view's projections use its own periods' multipliers. Appending rows (no holdout) leaves every existing period's multipliers and the stored maxima unchanged.
- **Known answers:** on a ledger of hand-made trials, `dsr_ledger`, `n_eff_ledger` and `p_max_ledger` equal a reference implementation (0017 §4.2–§4.3's formulas, written plainly) on the matrix of all distinct trials, with the dataset's multipliers. A view's trial gets a NaN-free row, with Tₛ its own.
- **Counting:** a repeated backtest counts once. A setting whose factory fails inside a sweep is recorded in its rows and not counted. A backtest that raises records nothing. A flat trial is not counted. A signal without a score is counted in `n_all` only. A sweep of 20 settings writes one line, not 21. `sw.result(i)` adds nothing. `weir.research.random_entry_control(strategy, ds)` with 300 runs adds one line (its real backtest, a rerun that adds no trial) and no trials, and so does `sw.random_entry_control`.
- **The grid:** appending rows to a dataset with no holdout leaves every existing period's multipliers, and the stored maxima, unchanged; the pooled maxima then still equal the joint draws.
- **A late holdout:** after a tracked run read rows to 2025-06-30, a holdout from 2025-06-30 or earlier is refused, and one from the first appended row on is accepted.
- **Integrity:** an edited line, a removed line, two swapped lines and an edited maxima file each break the chain (W0926). A truncated last line is dropped and reported. `acknowledge` records the break, and the warning stops. A write that fails returns no result.
- **Concurrency:** two processes recording 50 runs each through the lock give 100 chained lines and the maxima of all 100.
- **Privacy:** the whole file runs with `socket.socket` patched to raise. A ledger line contains no hostname and no absolute path (checked against `socket.gethostname()` and the temporary directory's absolute path). `who` appears on `declare` and `unlock` lines only.
- **Recognition** (phase 3): `ds.frame()` and a copy read from the file are recorded. A frame holding holdout rows warns W0927 and is recorded as untracked. A frame from another file, or a renamed-column copy, is not matched. With no tracked dataset open, nothing is checked (a mock asserts it).
- **No change elsewhere:** research.py's sha256 and the shadow run's fingerprint are compared with their pinned values. `overfitting`'s public functions give the same outputs as before on 0017's test matrices.
- **Calibration** (slow-marked): §5.2's design at 1,000 repetitions. The ledger's single-look p-value rejects within three standard errors of 5% in each structure. The per-sweep p-value under the stopping rule rejects above 30%. That keeps the reason for the ledger visible in the suite.

### 7.2 Planted bugs, each to be caught and then reverted

| Planted bug | Caught by |
|---|---|
| The holdout boundary off by one row (the first holdout row visible) | the received-timestamps test |
| `ds.frame()` returning all rows | the same, and the holdout-frame test |
| Multipliers indexed by a trial's own position, not the grid's period | the view test, and the pooled-equals-joint test with views |
| A fresh seed per run instead of the manifest's | pooled-equals-joint, and known answers |
| Multipliers drawn as one (draws × T) array, as 0017 does | the grid test (appended rows) |
| A holdout accepted at or before the last row read | the late-holdout test |
| The `with_entries()` probe recorded | the counting test (300 trials appear) |
| Backtests inside a sweep recorded | the counting test (21 lines) |
| Returns deduped by the 64-bit fingerprint, with a forced collision | the counting test with a mocked fingerprint |
| The pooled maxima replaced, not maximised | pooled-equals-joint |
| N counting duplicate trials | counting, and known answers |
| V from the current sweep only | known answers |
| The chain hashing only the line's payload, not the previous hash | the swapped-lines test |
| The result returned before the line is written, or when the write fails | the failed-write test |
| NaN payloads not made canonical | the fingerprint invariance test |
| A second unlock allowed | the unlock test |
| The hostname in a line | the privacy test |
| `research.py` touched | the pinned-hash test |

## 8. Live

Nothing changes. Live trading reads bars as it does today and never touches a dataset or its ledger. A deployment after an unlock warms up on `ds.frame()`, which then includes the spent holdout, and W0928 says so. That is expected: the deployment is not a test.

## 9. Phases

Each phase is a PR that leaves main green.

1. **Datasets and the ledger:** `weir.dataset` with `track=True`, the fingerprint, the manifest and sidecar directory, the hooks in `backtest` and `weir.sweep`, the chained append with its lock, the pooled maxima, `ds.ledger.stats()`, the ledger block in `sw.report()`, and W0925, W0926 and W0929. The tests of §7.1 except the holdout's and recognition's, and the calibration.
2. **The holdout:** declaration, the visible/holdout split, the unlock with its record and the IR files, `declare_next_holdout`, the power line, and W0928, with their tests. The README section.
3. **Recognition:** the sampled rows, the per-process registry, the lookup in the entry points, and W0927, with their tests.
4. **Validation:** the next case study runs tracked from its first backtest, declares its holdout before any run, and reports the ledger's figures and its single unlock. The existing case studies are not retrofitted, because their past trials can't be reconstructed, and the bull-flag study keeps its own design.

## 10. Out of scope

- **Trials on other datasets.** A rule developed on ETH and then run on BTC has been tried, but BTC's ledger doesn't know it. Pooling the counts of related datasets (a "family" in the manifest) is a possible later step. Their grids differ, so only N and V would pool, not the maxima.
- **Trials outside Weir:** in pandas, in another backtester, in a paper read last year. The ledger records what goes through Weir, and the README says so.
- **Corrections for stopping after many looks** beyond reporting the number of looks: §5.2 shows the min-p correction falls short, and alpha-spending needs the number of looks fixed in advance. That is a pre-registration, which the holdout already offers.
- **PBO, walk-forward or the random-entry control over the ledger:** they need every trial's returns or programs, which D2 doesn't keep.
- **Cryptographic or remote escrow of the holdout,** and shared ledgers over a network (D6, D9).
- **Tracking in-memory frames by default:** recognition (phase 3) covers frames from tracked files. A frame built in memory has no file to put a ledger next to.
- **Re-locking a spent holdout** (D7).

## 11. Owner's decisions, 11 Dec 2026

The owner accepted the recommended answer to each of the four questions below (Q1 to Q4). The decisions above already follow them.

1. **Q1, a holdout declared after tracked runs: refuse it, accepted as recommended.** A holdout that starts at or before the last row any recorded run read is refused (D6). The alternative, accepting it and labelling the holdout "read by N runs" in every report, was rejected. Refusing keeps one meaning for "locked", and a label would be easy to miss in a report read a year later.
2. **Q2, `who`: no default, accepted as recommended.** The user gives it with `who=` or `WEIR_WHO`, as any name, handle or initials (D7, D9). It is not the OS user name by default, because the sidecar directory may be committed to a public repository and a login name would be published with it.
3. **Q3, data on a read-only mount: add `ledger_dir=`, accepted as recommended.** It puts the sidecar directory elsewhere (D1). The manifest holds the data's fingerprints, so a ledger opened against other data is refused, with both fingerprints in the message, instead of being attached silently. Without the option, read-only data couldn't be tracked, and users would copy it, which would split the ledger.
4. **Q4, recognition of plain frames (phase 3): on by default, accepted as recommended.** It is on whenever a tracked dataset is open in the process, because the cases it catches are accidents, and an opt-in safeguard would be off exactly when it is needed. Turning it off (`weir.ledger.recognise(False)`) writes a line to each open dataset's ledger, so the record shows when it was off.

## 12. References

- D. H. Bailey and M. López de Prado (2014), "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality", *Journal of Portfolio Management* 40(5). The DSR's N is meant to be the number of trials actually made.
- H. White (2000), "A Reality Check for Data Snooping", *Econometrica* 68(5).
- A. W. Lo (2002), "The Statistics of Sharpe Ratios", *Financial Analysts Journal* 58(4).
- C. R. Harvey, Y. Liu and H. Zhu (2016), "… and the Cross-Section of Expected Returns", *Review of Financial Studies* 29(1).
- J. P. Simmons, L. D. Nelson and U. Simonsohn (2011), "False-Positive Psychology: Undisclosed Flexibility in Data Collection and Analysis Allows Presenting Anything as Significant", *Psychological Science* 22(11).
- A. Gelman and E. Loken (2013), "The Garden of Forking Paths: Why Multiple Comparisons Can Be a Problem, Even When There Is No 'Fishing Expedition' or 'p-Hacking' and the Research Hypothesis Was Posited Ahead of Time", working paper, Columbia University.
- Design 0017 (parameter sweeps and overfitting statistics), D7–D9, §4.3, §10, §12 and §17; design 0006 §5.1 (program fingerprints); the bull-flag case study's pre-registration and shadow ledger.

## 13. Phases 1 to 3 as built

Built as designed, in `python/weir/ledger.py`. §7.1's tests are in `tests/test_ledger.py`, and each planted bug of §7.2 was planted and caught. What follows is where the design left something open, or the build differs from its text.

**What the design left open**

- **Tags (D4).** `weir.dataset(path, tag="trend")` labels the runs made through that object. `ds.ledger.stats(tag=)` gives the subset's count, variance and DSR. The pooled maxima can't be split by tag, so `p_max_ledger`, `n_eff_ledger` and `dsr_eff_ledger` are NaN there.
- **`weir.research.fragility`** (design 0026, built after this design). Its baseline is one trial. Its stresses choose nothing, like the random-entry control's runs, and aren't counted.
- **Signals can't unlock a holdout.** A signal has no equity, so `stats()` has nothing to read. `ds.unlock(signal)` is refused before anything is read.
- **Programs that need more than the file** (an event table, or columns made by a sweep's factory) can't unlock a holdout yet, because `unlock` takes no extra inputs. The missing input is an error, and the holdout stays locked.
- **`ledger_dir=` and other data (§11, Q3).** A revision and another file both change the fingerprint. The manifest's sampled rows tell them apart: if at least half of those found hold the same values it is a revision (W0925), otherwise the ledger is refused with both fingerprints. (Changed since: see "What the manifest keeps of the data" below.)
- **Rows added at the end** of a dataset without a holdout change its fingerprint too, but nothing that was read has changed. The ledger records them on a `revise` line, without W0925.
- **A score's horizon** (design 0030 D12, built after this design). The pool of a scored sweep is named after its score and its horizon (`ic_h5`), and its multipliers come in blocks of three horizons, as the sweep's own do. `ds.ledger.stats(measure="ic_h5")` reads it.
- **Two counts.** `n_ledger` counts distinct returns. `n_all` counts distinct (program, rows) pairs, counted or not, so a repeated backtest adds to neither.
- **`declare_next_holdout`** starts after the last row present at the unlock, or after the last row a recorded run has read since, if that is later. Both of D6's and D7's rules then hold.

**What differs from the text**

- **A setting takes about 110 bytes in `runs/`, not 50 (§5.4):** two sha256 hashes, and the skewness and kurtosis, which the DSR of a trial from an earlier run needs.
- **Each line also holds its own sha256,** so an edited last line shows without waiting for the next one.
- **The sweep keeps its own `freq` and `periods`.** If they aren't the dataset's, each setting's returns are resampled twice: once for the sweep, whose rows equal a sweep on the frame, and once for the ledger.
- **A dataset object opened before a holdout was declared** still holds the rows. A run on it, if it holds locked ones, is refused.
- **A holdout that starts inside a period** (at noon, with daily periods): that period is not one of the holdout's in the unlock's statistics.
- **Recognition compares up to 64 of the sampled rows** it finds in a frame, and skips columns that are constant over the sample. It takes 4 ms per sampled part on 140,000 rows. A frame of the data that reaches past the holdout's start is an untracked look even if none of the holdout's own samples are in it.
- **The memory guard:** a process keeps at most 6,500 periods of multipliers (260 MB). A longer grid draws the rest again on each run, on up to 8 threads: about 2 seconds at 30,000 periods on 4 cores. Weir prints this when tracking of such a grid starts.
- **A new manifest is written before its ledger line,** as `manifest.json.next`, and takes the old one's place after it. So are a sweep's file and the pooled maxima. A run cut short before its line changes nothing, and a crash or a file in use after it loses nothing: the next read finishes the step. Once the line is written, an unlock always returns its result.
- **`.gitattributes`** in the directory (`* -text`) keeps git on Windows from changing line ends, which would break every hash. A holdout is refused while any line of the ledger is missing or unreadable, acknowledged or not, because what those runs read isn't known. A file in `runs/` or `maxima/` that no line names, and maxima that aren't the recorded ones, are signs of missing lines. So does `ledger-last.json`, below.
- **An unlock that fails says nothing of the holdout.** Each program first runs on the visible rows, where its own mistakes (a missing input) give their usual error. An error that comes only with the holdout's rows is raised without its text. Warnings from the run wait until the unlock is recorded, and are dropped if it isn't.
- **Text in a fingerprint (§4.1)** is not joined with NULs, as two different columns could then have the same bytes. Each value, and each instrument's name, is written with its type and its length, and a missing one has a mark of its own.
- **Recognition reads samples made when the dataset is opened,** not the manifest's, so it also knows the rows added since the declaration. Columns that come with no times (arrays in a dict, or as keywords) are matched by position, when there are as many as the dataset has rows. A file open under two ledgers is recorded in both, and if one can't be written the result is still given, with W0926. Of the columns a frame shares with the data, one must have mostly different values, such as a price: a flag or an hour of the day can agree by chance. Data whose every column takes few values isn't recognised.

**Where 0.9.0's corrections met this design**

- **Times.** A file's times have one fingerprint and one holdout boundary, whatever type holds them: timestamps, Arrow timestamps, Python dates or periods, in the index or in a column (`clock.time_index`). A panel indexed by instrument, then time is refused, as a backtest refuses it.
- **Periods** are made by `relative.resampled`, clock changes included. Bins shorter than a day, and bins of several days, weeks, months or other calendar units, count from the dataset's first day (the local one, if its times have a zone), so the periods of a view and of an unlocked holdout are the dataset's. That day is fixed when tracking starts: older rows added later join its first period or get periods before it. Business hours (`"bh"`) are refused, because their bins begin where the rows do.
- **Ties.** `ds.ledger.stats()` picks the first of the trials that only rounding tells apart. `sw.report()` judges the setting `sw.best()` picks, on the dataset's periods, instead of the sweep's highest ledger figure.
- **Too few blocks.** Below ten blocks, `p_max_ledger`, `n_eff_ledger` and `dsr_eff_ledger` are NaN with W0977. Each line records its run's block.
- **The unlock's statistics.** An account that was ruined before the holdout is ruined in it, even if its equity is above zero again. One with no price before the holdout opens it with its capital.

**What the manifest keeps of the data (the owner's decision, 27 Dec 2026)**

§4.7 stored a 64-bit hash of each sampled value, with its salt beside it. A price has few likely values, so trying them all gave the prices back, the holdout's too. Instead, the manifest now keeps for **at most 16 visible rows, at least 250 of the data's times apart**, the time, the instrument and **one mark of 4 bits**, from a salted hash of all the row's values together, and the names of the columns. It keeps none for the holdout.

- **Why so few bits.** Whoever holds the file holds the salt, so a longer hash could still be tried against every likely price, however slow it is made. With 4 bits, one value in sixteen fits each mark.
- **Why so few rows, so far apart.** A price moves little from one row to the next, so marks on neighbouring rows tell its path: the likeliest path through them is mostly the true one. The first build marked up to 1,024 rows. Measured on the hardest case to hide, one column of prices that moves a known number of ticks a row, with the level known within 2,000 ticks, this is the share of the marked prices that the best guess finds:

| Rows | Marks | 0.5 ticks a row | 1 | 2 | 6 | 20 |
|---|---|---|---|---|---|---|
| 1,000, every row marked | 1,000 | 94% | 91% | 90% | 58% | 10% |
| 400 | 1 | 0% | 0% | 0% | 0% | 0% |
| 1,000 | 4 | 2% | 2% | 2% | 1% | 0% |
| 2,500 | 10 | 10% | 3% | 2% | 1% | 1% |
| 4,000 | 16 | 16% | 5% | 3% | 1% | 1% |
| 20,000 | 16 | 5% | 1% | 1% | 1% | 0% |

  With 64 marks 100 rows apart, 10,000 rows gave 4% at 2 ticks and 59% at half a tick. If one marked price is known exactly, the next ones are easier: about 14% at 2 ticks with 4 marks. The guesser isn't told which guesses are right. So the marks are too far apart to follow most prices, not all.
- **What it is for.** With `ledger_dir=`, a file whose fingerprint changed is a revision if at least half of the marked rows it still has carry the same mark (W0925), and may be other data otherwise (refused). A row of other data has the same mark one time in sixteen. Values are marked as 32-bit floats, so a file rewritten in those, or with noise in its last digits, is still the same data. Columns that were added don't count. If a marked column was removed or renamed, the marks can't be made again, and at least half of the marked rows must be there by time and instrument: other data on the same days then passes for a revision, with W0925. One column in other units (a volume in thousands) changes every mark, and is refused. Recognition doesn't use the marks (it reads the open file).
- **Short data has few marks,** one for each 250 rows and always at least one. With one, other data passes for a revision one time in sixteen, with two one time in eight, with four one time in fifty, and a revision that changed the marked row itself is refused. If none of the marked rows is left, the file is refused.
- **The marks follow the data.** Each `revise` line marks the rows as they are now, so two revisions of a third of the rows each are both known. The same rows are marked again, and new ones only 250 away from all the others, so older manifests kept in git don't add up to a path.

**No fingerprint of a few rows.** The sha256 of one day's close is found in under a second by trying every price. The files therefore keep none of rows that change fewer than 64 times from one to the next: not of a run's, a holdout's or a file's, nor one of all the rows when the holdout is that short. Each change is a bit or more to guess, so 64 are too many to try from the fingerprint alone. Their number and time range stand in for it. What is lost: at the unlock of so short a holdout, `as_declared` is None unless its number of rows changed, and in so short a file a changed value gives no W0925. The hash of a trial's returns isn't kept when there is a single return.

**What someone who holds the directory can still learn.** The directory holds no prices, but its results can give them back, so it is as private as the data. In it are the times, instruments and column names; each trial's figures; 4 bits about each marked row, which narrow a value already known to within a few candidates; whether data they have is this data, from the fingerprints; and, if they have all of the data but one or two rows of few likely values, those rows, by trying them against a fingerprint. A trial over only a few periods, or with only a few returns that aren't zero, can give them away: the hash of its returns and its Sharpe ratio can be tried in the same way by someone who knows the program. They are what the counts are made of, so they stay.

**The results themselves give prices back.** An always-long program was run again each day on a file that grew from 500 to 600 rows: from `ledger.jsonl` and the program, the Sharpe ratio, skewness and kurtosis of consecutive trials gave all 100 new closes to the cent, and rounding them to three digits barely helps. The ledger's statistics need those figures, so nothing is built against it; the README says to keep the directory private if the data is.

**`ledger-last.json` (the owner's decision, 27 Dec 2026)** holds the number and the hash of the ledger's last line. It is made before the first line and replaced after each one, so it can be a line behind, after a crash or when it can't be written, and never ahead. If it is ahead, if its line isn't the one with that number, or if it is missing or unreadable, with or without the ledger itself, lines may have been cut: W0926 until acknowledged, and no holdout can be declared. The next run writes it again, and records what was found. A line cut while the file is behind leaves no sign, and someone who edits both files isn't caught: the ledger is a record against accidents and self-deception, not a lock. A reader that can't take the lock (a directory it can't write) reads this file before the ledger, and takes a problem for one only if a second look at the same lines finds it. Copy or commit the directory while nothing runs: a copy taken during a run can have files from before and after it.
