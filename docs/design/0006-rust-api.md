# Design: native Rust API for live use (#6)

Status: **approved** (D1–D10 as recommended). **Phase 1 is implemented** (LUC-26, §7): the workspace split, `Program` / `Stream` / `LoadError` / `TickError`, and the timestamp check in the engine. To keep `weir-signals` free of dependencies, a tick size's numerator and denominator must be at most 2^53 (compile error W0210), so fixed-point conversions run in fixed-size integers. At approval the IR version was renumbered: 4 went to `bars_since`/`rolling_count` (#34) and 5 to fixed-point prices (#38), and 0004's panel programs (LUC-29) then took 6, so the saved format is **IR 7**. **Phase 2 is implemented** (LUC-30): IR 7 (§5.1), `signal.save()` / `saved_ir()`, `Program::load` / `from_ir` / `from_bytes`, `fingerprint()`, the golden files in `tests/golden/`, the `weir-run` example binary and the parity tests; user guide in [docs/rust.md](../rust.md). As built: IR 7 files declare their timestamp inputs, so `Program::with_time_inputs` is only needed for IR 1–6 (Python's ctypes binding still sends IR 4–6 and marks them). `save()` refused panel programs (`cs_*` ops, `Category` inputs) with W0502 until 0004's phase 3 (LUC-32) made the Rust engine run them; it refused calendar fields with W0501 (D3) until LUC-119, whose amendment to design 0003 (§8) replaced D3: they save as IR 24 and the engine computes them. `LoadError::NeedsPython` and `LoadError::UnsupportedVersion` also carry the line and the file's `writer`. IR 7 allows `#` comment lines, and refuses lines after the final output line. The broker now has 15 per-bar outputs, not 12 (§3.1). **Phase 3 is implemented** (LUC-37): `reserve_time_windows`, the allocation and panic audit, the no-allocation test, the fuzz targets, `benches/tick.rs`, `weir.h` and the C smoke test; see §9. **Phase 4 is implemented** (LUC-42): snapshots from Rust (`Stream::snapshot` / `snapshot_into` / `restore`, and the same on `PanelStream`) and C (`weir_stream_snapshot` / `weir_stream_restore` and the panel equivalents), snapshot format version 1 with a panel extension, the split-point, refusal and no-allocation tests and the `restore` fuzz target; see §10. **Phase 5 is built** (LUC-60): snapshots from Python (`live.save_state` / `state_bytes`, `weir.load_state`) on both engines, in the same bytes, the Python reference engine's twin of the format, `weir-run --restore` / `--save-state`, and the release steps for the first lockstep PyPI and crates.io release (not published yet: the owner tags it); see §11.

## 1. Problem

Through Python, a live `update` costs about 1.02 µs, and almost all of that is the Python call: the engine itself takes 37–47 ns per tick. A production system written in Rust (or C, C++, Java through JNI) should be able to load a compiled signal and run it with no Python in the process.

Today the engine is only reachable through the C ABI in `engine/src/lib.rs`, which was written for ctypes:

- **Errors are lossy.** `weir_stream_update` returns NaN for a wrong input count, which is indistinguishable from a NaN signal value.
- **Half the live contract lives in Python.** Input names, output names, the check that timestamps never go backwards (#3) and the calendar fields (`weekday(t, tz)`, computed by `clock.py`) are all in `LiveSignal`. The engine only sees positional `f64` columns.
- **Everything is `pub`.** `kernels`, `program::Op` and `broker` are public modules, so publishing the crate as it is would freeze internals as API.
- **No way to restart.** A live process that restarts has to replay its history through `warmup`, which needs that history at hand and takes time.
- **No saved program format.** The IR text exists (`weir-ir 1` to `5`), but it has no input or output names, so a file on its own can't be used safely.

The guarantees must keep holding from Rust: **backtest == live bit for bit**, no lookahead (the compiler's job, unchanged here), and **Rust == Python**.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative |
|---|---|---|---|
| D1 | How does a Rust user get a program? | **Compile in Python ahead of time and save the IR text: `signal.save("mean_rev.weir-ir")`, then `Program::load` in Rust** (or `Program::from_ir(include_str!(...))` to bake it into the binary). The type checker, unit algebra and lookahead checks stay in one place, in Python. | (a) A Rust builder API (`rolling_mean(close, 20)` in Rust). It needs a second front end with its own type and lookahead checks, which is the duplication Weir exists to remove. (b) Embed Python's compiler in the Rust process: brings Python back into production. |
| D2 | What is in the saved file, and how is it versioned? | **IR version 7: the same text format plus declaration lines** naming the signal, each input (name, unit, whether it is a timestamp), each output and the writer's version (§5.1). **Versioning rule:** an engine reads a closed range of IR versions and refuses anything outside it with a message naming both; any change to the bits an existing op produces gets a new op name (§5.2). Golden files of every supported version, with expected output bits, run in CI so a silent semantic change fails a test. | A JSON manifest beside the IR (two files to keep together), or a binary format (unreadable in review and diffs, and needs a parser either way). |
| D3 | Programs with calendar fields (`hour(t, tz)`, `weekday`, `session_open`) | **`save()` refuses them in v1** with a compile-style error naming the field, and the Rust loader refuses a file with `derived` lines. Calendar fields are computed in Python by design (0003 D3), and a Rust user supplying them by hand could silently disagree, e.g. with an older tz database. | (a) The caller supplies them as extra named inputs. Fast to ship, but nothing checks that the caller's DST handling matches `zoneinfo`. (b) A timezone database in Rust behind an optional feature: reverses 0003 D3. Both are possible later (§7, phase 6). **Replaced** by [0003 §8](0003-timestamps.md) (LUC-119): the file carries each zone's UTC offsets and each session calendar, written by Python with `zoneinfo`, and the engine computes the fields; IR 24. |
| D4 | How does a tick report a bad call? | **`update` returns `Result<f64, TickError>`.** Wrong input count and a timestamp older than the last one are errors, and a rejected tick leaves the state untouched (as in Python today). A NaN *value* is data, not an error, and flows through as it does now. The check is one comparison per call plus one per timestamp input, a few ns. | (a) NaN on misuse, as the C ABI does: misuse looks like data. (b) Panic: a live process can't afford it (D6). (c) An `update_unchecked` variant: not needed unless the benchmark shows the check matters; it can be added later without breaking anything. |
| D5 | Where is the "time never goes backwards" check? | **In the engine.** `Stream` remembers the last value of each timestamp input (declared in the file, D2) and checks before any kernel runs. Python's `LiveSignal` then calls the same check through the C ABI, so there is one implementation. | Keep it in Python and ask Rust users to check: the time-window kernels then see out-of-order ticks and produce wrong values silently. |
| D6 | What does the per-tick path promise? | **No allocation and no panic** for any input values (NaN, ±inf, any bits), on any program that loaded successfully, once the stream exists. One documented exception: a time window allocates when it holds more points than it ever has before; `warmup` on representative history, or `Stream::reserve_time_windows(n)`, moves that to start-up. | Make time windows fixed-capacity and drop points past it: no allocation at all, but values become wrong past the cap, which breaks backtest == live. |
| D7 | Restarting without replaying history | **Binary state snapshots.** `stream.snapshot()` writes every kernel's state as raw `f64` bits plus the program's fingerprint; `Stream::restore(&program, &bytes)` refuses a snapshot from another program or another snapshot version. A restored stream continues **bit for bit** as if it had never stopped. Python gets the same calls through the C ABI, so state built by `warmup` in a Python research process can be shipped to a Rust process. | (a) Replay only (`warmup` on stored history): already exists, stays as the fallback, but needs the history and the time. (b) `serde`: a dependency, and floats through text formats risk losing NaN payloads or signed zeros. |
| D8 | Crate layout | **Two crates in a Cargo workspace.** `weir-signals` (an `rlib`, published on crates.io): the parser, kernels, both schedules and the public API, with every internal module private. `weir-capi` (a `cdylib`, not published): the C ABI as a thin layer over `weir-signals`' *public* API only, plus `weir.h`. The Python wheels (#26) bundle `weir-capi`. One implementation, and the C ABI can't reach anything a Rust user can't. | One crate with `crate-type = ["cdylib", "rlib"]` as today: every Rust user also builds a shared library, and the C layer can keep calling private internals, so the two APIs drift. |
| D9 | Crate name | **`weir-signals`**, the same as the PyPI distribution (#26, merged), imported as `weir_signals`. `weir` is taken on crates.io (as on PyPI); `weir-signals` and `weir-engine` were free when this was written. Crate and Python package share one version number. | `weir-engine` (the current package name). Fine too, but a different name on each registry is one more thing to explain. |
| D10 | The C header | **Hand-written `weir.h`**, checked in CI by compiling and running a small C program against `weir-capi` (§6). The C surface is small (about 15 functions) and changes rarely. | `cbindgen` at build time: a build dependency, and generated headers are harder to document well. |

## 3. API sketch

### 3.1 Python: saving a program

```python
@signal
def mean_rev(close: Price) -> Ratio:
    return (close - rolling_mean(close, 20)) / rolling_std(close, 20)

mean_rev.save("mean_rev.weir-ir")        # IR v7 text; refuses calendar fields (D3)

live = mean_rev.live()
live.warmup(history)
live.save_state("mean_rev.weir-state")   # snapshot (D7), readable from Rust
```

`@strategy` objects save the same way. From Rust they produce the broker's named per-bar outputs (15 today) (`position`, `equity`, `next_entry`, …); the trade list and intents are derived from those in Python today, and porting that derivation is out of scope (§8).

### 3.2 Rust

```rust
use weir_signals::{Program, Stream, LoadError, TickError};

let program = Program::load("mean_rev.weir-ir")?;          // or Program::from_ir(include_str!("mean_rev.weir-ir"))?
assert_eq!(program.inputs()[0].name(), "close");
let close = program.input_index("close").unwrap();          // resolve names once, at start-up

let mut stream = program.stream();
stream.warmup(&[&history_close])?;                          // or: Stream::restore(&program, &snapshot_bytes)?
let z: f64 = stream.update(&[101.5])?;                      // one tick, first output

let mut outs = vec![0.0; program.outputs().len()];
stream.update_into(&[101.7], &mut outs)?;                   // every output

let bytes: Vec<u8> = stream.snapshot();                     // allocates; never on the tick path
```

**Public types** (all others private):

| Item | What it is |
|---|---|
| `Program` | An immutable, validated program. `Send + Sync`, cheap to share between threads. `from_ir(&str)`, `load(path)`, `inputs()`, `outputs()`, `input_index(name)`, `output_index(name)`, `fingerprint() -> u64`, `ir_version()`, `stream()`, `backtest(&[&[f64]], &mut [f64])` (the column schedule, same layout as `weir_batch`). |
| `Stream` | Live state for one program. `Send`, not `Sync`; `Clone` makes an independent copy. `update`, `update_into`, `warmup(&[&[f64]])` (returns nothing; `warmup_into` writes the outputs), `snapshot()`, `restore(&Program, &[u8])`, `reserve_time_windows(n)`, `ticks()`. |
| `InputSpec`, `OutputSpec` | `name()`, `unit()` (the unit's name as text, e.g. `"Price"`), `is_time()`. |
| `LoadError` | `#[non_exhaustive]` enum: `Io`, `UnsupportedVersion { found, min, max }`, `Parse { line, message }`, `NeedsPython { feature }` (calendar fields, D3). `Display` gives the same text Python shows. |
| `TickError` | `#[non_exhaustive]` enum: `InputCount { expected, got }`, `OutputCount { expected, got }`, `TimeWentBack { input, last, got }`, and for `warmup` the row number. |
| `SnapshotError` | `#[non_exhaustive]` enum: `WrongProgram { expected, found }` (fingerprints), `UnsupportedVersion`, `Corrupt { offset }`. |

All error types implement `std::error::Error`. Inputs are positional slices of `f64`, in the order `inputs()` lists them; names are resolved once at start-up, so the tick path does no string work. Timestamps are integer microseconds in an `f64`, as in 0003 D1.

**Stays private:** `Op`, every kernel, `Broker`, the IR parser's internals, the row and column schedules as functions. They can change in any release without a semver break.

### 3.3 C

`weir.h` mirrors the Rust API one to one: `weir_program_load`, `weir_program_from_ir`, `weir_program_input_name`, `weir_stream_new`, `weir_stream_update(s, values, n, &out) -> int` (a status code, never a NaN sentinel), `weir_stream_update_into`, `weir_stream_warmup`, `weir_stream_snapshot` (two-call: ask for the size, then fill a caller buffer), `weir_stream_restore`, and `weir_last_error` for the message. The existing ctypes entry points stay, rewritten on top of the Rust API, until the Python side has moved to the new ones; then the old ones are removed in the same release.

## 4. Guarantees on the tick path

### 4.1 No allocation

What holds today, from reading `kernels.rs` and `program.rs`:

- `Stream` is built once by `Program::stream()`. `run_row` writes into the preallocated `vals`; `Lag`, `RollSum`, `RollVar` use fixed `Vec` buffers sized at construction; `RollExt` reserves `n + 1` up front; the broker and scans use fixed arrays and buffers.
- **Time windows** (`TimeSum`, `TimeVar`, `TimeExt`) start with `VecDeque::new()` and grow. That is the D6 exception. `reserve_time_windows(n)` reserves `n` points in each; growth after that is still correct, just not allocation-free.
- `weir_stream_feed` allocates two small row buffers per call (not per tick). It becomes `warmup`, which may allocate: it isn't on the tick path.

To keep it true, the tick path lives in one module (`stream.rs`) with a comment at the top stating the rule, and §6 tests it.

### 4.2 No panic

- **Inputs are checked once per call, not per op.** The public `update` checks the input count (D4) before `run_row`, so `inputs[*c]` can't go out of bounds. The parser already checks every argument index is defined before use and every slot follows its node, so the `vals[i]` indexing is in range by construction.
- **Arithmetic doesn't panic on floats.** The only integer arithmetic on the tick path is `RollExt`'s `i64` tick counter (wraps after 2^63 ticks: not reachable) and ring-buffer positions, which wrap at a window length the parser has already checked is at least 1.
- **Clippy lints on the tick-path module:** `#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]`, with `debug_assert!` for the invariants the parser guarantees.
- The C layer keeps `catch_unwind` on every entry point as a last line of defence; it shouldn't ever fire.

## 5. Engine design

### 5.1 IR version 7

The node lines are unchanged. New lines come between the header and `inputs`:

```
weir-ir 7
writer weir-signals 0.4.0
signal mean_rev
input 0 close Price
output 0 value Ratio
inputs 1
nodes 7
...
output 6
```

- `input <i> <name> <unit> [time]` and `output <j> <name> <unit>` are required in v7, one per input and output; the counts must match `inputs` and the output line. `time` marks a timestamp input for D5.
- `writer` is for error messages only ("written by weir-signals 0.5.0, which writes IR 8; this engine reads IR 1–7: upgrade weir-signals"). It never changes behaviour.
- Calendar fields would be `derived <field> <tz> <input>` lines; in v1 the loader returns `NeedsPython` for them (D3).
- v1–v6 files still load (Python's ctypes path sends them), with inputs named `x0, x1, …` and no timestamp checks. `Program::load` warns about this in the docs; `save()` always writes v7. (v6 is 0004's panel programs, which the Rust engine runs since 0004's phase 3: on one instrument as `Program::backtest` / `Stream`, on many as `Program::backtest_panel` / `PanelStream`.)
- A ticked price input (0002) declares its tick: `input 0 close Price tick=1/100`. The v5 tick lines are otherwise unchanged.
- **Fingerprint:** FNV-1a 64 over the node lines and the input/output declarations, after normalising whitespace. Comments and `writer` don't count, so re-saving the same signal with a newer Python gives the same fingerprint. No dependency is needed.

### 5.2 Version policy (D2)

- `SUPPORTED = 1..=7` lives in one constant in `weir-signals`; Python's `IR_VERSION` is checked against it in a test.
- A new op is a new version (as `scan` and the time windows were).
- **A change to the output bits of an existing op**, e.g. a different summation order, is a new op name, so old files keep their exact meaning. Until 22 December 2026 this rule had a second way: stop reading the old files. [0042](0042-stability.md) (D6) removed it. The few faults that are fixed in place instead are in 0042, D9.
- `tests/golden/`: one saved program per IR version per op family, with input data and expected output bits. They are generated once and never regenerated by a script, so a silent change fails CI.

### 5.3 Snapshots (D7)

```
"weir-state" 1          magic and snapshot format version (separate from the IR version)
fingerprint u64         must equal Program::fingerprint()
ticks u64
last timestamp per time input, f64 bits
for each node in order: tag u8, then that kernel's mutable state
checksum u64            FNV-1a over everything above
```

- All numbers are little-endian; floats are written as `to_bits()`, so NaN payloads and `-0.0` survive.
- Each kernel gets `fn save(&self, w: &mut Writer)` and `fn load(&mut self, r: &mut Reader) -> Result<(), SnapshotError>` next to its `step`. Only mutable state is written (ring buffer, position, Neumaier sum and compensation, deque contents, counters); configuration such as the window length comes from the program, and a length mismatch is `Corrupt`.
- Scans write their nested body recursively; the broker writes its position, cash, pending orders and brackets.
- `restore` builds a fresh stream and loads into it, so a failed restore never leaves a half-loaded stream.
- The Python reference engine (`engine_py.py`) gets the same format in phase 5, so Rust == Python covers snapshots too.

**Why this keeps backtest == live bit for bit:** a kernel's output depends only on its state and its input. If the restored state is bit-identical to the state before the snapshot, every later step is too. The tests in §6 check exactly that, not the argument.

### 5.4 Crate layout (D8)

```
Cargo.toml                    workspace
engine/                       weir-signals (rlib, published)
  src/lib.rs                  public API: Program, Stream, errors, re-exports
  src/ir.rs                   parser, v7 declarations, fingerprint
  src/stream.rs               row schedule (the tick path)
  src/batch.rs                column schedule
  src/kernels.rs, broker.rs   private
  src/snapshot.rs             Writer, Reader, format
  benches/tick.rs             p50 / p99 benchmark, no dependencies
engine-capi/                  weir-capi (cdylib, not published)
  src/lib.rs                  extern "C" over weir_signals' public API only
  include/weir.h
  tests/c/smoke.c
```

`scripts/build_engine.py`, which both CI and the wheel build hook in `setup.py` (#26) call, builds `weir-capi` instead of `weir-signals`; the shared library keeps its file name (`libweir_engine.so`) so `engine_rust.py` doesn't change. `weir-signals` keeps zero runtime dependencies.

## 6. Testing

- **The three guarantees, through the new API.** A small example binary, `weir-run`, loads a `.weir-ir` file, reads columns from a binary file and writes every output tick by tick through `Stream::update_into`, as hex bits. The random-program property tests in Python save each program and its data, run `weir-run`, and require its output to equal Python's `backtest` bit for bit. That checks the saved file, the loader, the public tick path and backtest == live in one test.
- **Save and load round trip:** for random programs, loading the saved file and saving it again gives the same text and the same fingerprint, and the declared inputs and outputs match `sig.inputs` and the output names.
- **Versioning:** an IR 8 header, a missing `input` line, a `derived` line and every v1–v6 golden file each give the expected result. The golden files in `tests/golden/` run in `cargo test`.
- **Snapshots:** for random programs (including scans, time windows and the broker) and random split points `k`: stream A runs all `n` ticks; stream B runs `k`, snapshots, is restored into C, and C runs the rest. A's and C's outputs must be bit-identical, and so must A's and C's final snapshots. Also: a snapshot from another program is refused; every single-byte corruption is refused (the checksum) without a panic; truncated snapshots are refused.
- **No allocation:** an integration test binary installs a counting `#[global_allocator]`, builds streams for the random programs (time windows reserved), and asserts zero allocations across 10,000 ticks of random data including NaN, ±inf and extremes. A second case checks the documented exception: an unreserved time window allocates only when it grows past its previous maximum.
- **No panic:** `cargo fuzz` targets for `Program::from_ir` (any bytes), `Stream::restore` (any bytes) and `update` (a fixed set of programs, any `f64` bit patterns). Run for a few minutes in a scheduled CI job, not on every push. Ordinary tests also call `update` with wrong input counts and backwards timestamps and check the state is unchanged.
- **Planted bugs,** as for `scan` and the broker: a kernel that forgets to save its compensation term, a ring buffer restored at the wrong position, a fingerprint that ignores param values, a timestamp check after the kernels run. Each must be caught.
- **C header:** CI compiles `tests/c/smoke.c` against `weir.h` and `weir-capi` on Linux, macOS and Windows: load, update, snapshot, restore, and each error code.
- **Benchmark (the issue's checklist):** `benches/tick.rs` times single `update` calls for a few representative programs (a z-score, ATR Trend, a time-window EMA, a strategy), reports p50 / p99 / max with `Instant` around batches, and prints a table that the README quotes. Not a CI gate: shared runners are too noisy.

## 7. Phases

Each phase is a PR that leaves main green.

1. **Public API without new features.** Workspace split (D8), `Program` / `Stream` / typed errors (D4), internals private, timestamp check moved into the engine (D5), C ABI rebuilt on the public API. Python behaviour unchanged. The wheel workflow from #26 must keep passing on all five targets.
2. **IR v7, `save()` and `Program::load`** (D1–D3), golden files, `weir-run` and the parity tests.
3. **Guarantees and benchmark:** allocation and panic tests, fuzz targets, `reserve_time_windows`, `benches/tick.rs`, `weir.h` and the C smoke test. Completes #6's checklist.
4. **Snapshots in Rust and C** (D7), with the split-point and corruption tests.
5. **Snapshots from Python** (`save_state` / `load_state`, both engines), then the first crates.io release of `weir-signals`, in lockstep with the PyPI version.
6. **Later, if wanted:** calendar fields from Rust (D3's alternatives), and porting the strategy trade-list derivation to Rust.

## 8. Out of scope

- A Rust front end for writing signals (D1). Rust runs signals; Python compiles them.
- Calendar fields from Rust in v1 (D3).
- Strategy trade lists, intents and `stats()` in Rust: the broker's per-bar outputs are available, the derivations stay in Python for now.
- Bindings for other languages beyond the C header (Java, Go, C#): the header is what they'd build on.
- A stable binary IR, or `no_std`.
- Polars and Arrow input (the other half of the README's roadmap item): `backtest` takes `&[&[f64]]`, which Arrow arrays can lend without copying, but adapters are a separate issue.

## 9. Phase 3 as built

- **`reserve_time_windows(n)`** is on `Stream` and on `PanelStream`, where it also covers lanes added later. It reaches the time windows inside scan bodies too.
- **The audit found two real problems**, both fixed:
  - *Reservations lost on clone.* `RollExt` (rolling min/max) and `IntRollSum` reserved their deques at construction. But every stream and every panel lane starts as a clone of the parsed program, and `VecDeque::clone` keeps only `len` slots, so these kernels reallocated, long after warm-up, whenever the deque reached a new size. The no-allocation test caught it. The deque kernels now clone with the room they had, so a cloned stream also keeps its `reserve_time_windows`.
  - *Integer overflow in the broker on a tick grid.* Differences of tick counts (`px as i64 - stop as i64`, the money move, TradingView's high-first test) could overflow `i64` for extreme inputs: a panic in a debug build, a wrapped wrong value in release. They are now computed in `i128`, which gives the same bits for every in-range input; a regression test feeds extreme levels.
  - Otherwise the tick path already met D6. `TickError` holds numbers only, and `Display` builds the message. Error returns did no string work. Panel lanes and scratch space allocate only when lanes are added.
- **Lints.** `kernels.rs`, `broker.rs`, `cs.rs`, `panel.rs` and `stream.rs` deny `clippy::unwrap_used`, `expect_used`, `panic` and `unreachable` at module level. In `lib.rs` the lints apply to the `impl Stream` and `impl PanelStream` blocks. The one `unwrap` (the broker's argument array, at load) and the two `unreachable!`s (in `cs.rs` and in `panel.rs`'s row loop, which now keeps its `cs` nodes by value) were rewritten. `batch.rs`, the column schedule, isn't the tick path and keeps two `unreachable!`s for node kinds its caller filters out.
- **The no-allocation test** (`engine/tests/no_alloc.rs`) counts allocations per thread, so tests running in parallel don't interfere. `robustness.rs` had no generator of *valid* programs (it corrupts the golden files), so a shared one was added in `engine/tests/common/`. It covers every op family, including scans with stateful bodies, brokers on a tick grid, strategies, `cs_*` ops and panel strategies with `cs_account`. `robustness.rs` now also runs its output.
- **Fuzz targets** (`engine/fuzz/`, nightly, its own workspace): `from_ir`, `update` and `panel_update`. The last two also check that the ticks a stream accepted give the backtest's bits, which makes them backtest == live property tests with a fuzzer choosing the data. `restore` waits for phase 4. A three-minute local run of each found no engine bug (about 9 M, 1.1 M and 0.7 M executions). It did find a bug in the first version of the panel target's own oracle.
- **C.** `weir_stream_update` still returns the value (NaN when rejected), because Python's ctypes binding calls it. The status-code form §3.3 describes is `weir_stream_update_checked`, which already existed. New functions: `weir_program_from_ir`, `weir_program_load`, `weir_program_input_name` / `output_name` / `input_is_time` / `fingerprint` / `ir_version`, `weir_stream_warmup`, `weir_stream_reserve_time_windows`, `weir_stream_ticks`, `weir_panel_stream_reserve_lanes` / `reserve_time_windows` and `weir_last_error`. `weir_last_error` returns per-thread text: a rejected tick stores the `TickError`, and its message is built only when asked. Two checks keep the hand-written header honest: `engine-capi/tests/header.rs` compares every prototype's types with `lib.rs`, and `smoke.c` pins each function's type with `_Static_assert`, so a wrong prototype fails `cargo test` and the C build. The C job is a separate workflow (`c-api.yml`), not a required check.
- **Planted bugs** (§6), each reverted after:
  - An allocation in `Ema::step` fails `ticks_do_not_allocate` and `panel_cross_sections_do_not_allocate`.
  - The timestamp check moved after the kernels fails `rejected_ticks_do_not_allocate_or_change_state`, and the existing unit test `backwards_timestamps_leave_the_state_unchanged`.
  - An `unwrap` in `Lag::step` fails clippy (`clippy::unwrap_used`).
  - A `size_t` argument declared `int` in `weir.h` fails `header.rs` and the C build's static assertion. Before the assertions were added, the smoke test still passed: C converts the argument silently.


## 10. Phase 4 as built

- **API.** `Stream::snapshot() -> Vec<u8>`, `snapshot_len()`, `snapshot_into(&mut [u8]) -> Result<usize, SnapshotError>` and `Stream::restore(&Program, &[u8]) -> Result<Stream, SnapshotError>`; `PanelStream` has the same four. `snapshot_into` takes a slice rather than a `Vec`, so the C layer can fill a caller's buffer through the public API (D8), and it doesn't allocate. `restore` builds a fresh stream and loads into it (§5.3), so a failed restore leaves nothing half-loaded. It allocates, and reservations (`reserve_time_windows`, `reserve_lanes`) aren't state: they are reserved again after restoring. The rolling min/max and integer rolling sum keep the room they reserve at construction, since a fresh stream is a clone of the program (§9).
- **`SnapshotError`** has the four variants the issue named, with fields: `WrongProgram { expected, found }` (fingerprints), `UnsupportedVersion { found, min, max }`, `Corrupt { offset, reason }` (`reason` is a `&'static str`, so the error holds no heap data, like `TickError`) and `Truncated { needed, got }`. Two more, since the enum is `#[non_exhaustive]`: `WrongKind { panel }`, a panel stream's snapshot given to `Stream::restore` or the reverse, and `BufferTooSmall { needed, got }` from `snapshot_into`. The checks run in a fixed order, which decides the error a damaged snapshot gets: the magic, the version, the length, the checksum, the kind, the program.
- **The format** (version 1, documented byte by byte in [docs/rust.md](../rust.md#the-snapshot-format) and `engine/src/snapshot.rs`) is §5.3's, with four additions:
  - a **length** field after the version, so a cut-short snapshot is `Truncated` at every length, not a checksum mismatch;
  - a **kind** byte, 1 for a `Stream`, 2 for a `PanelStream`;
  - the **timestamp inputs** (a count, then their indices). For IR 1 to 6 they come from `Program::with_time_inputs`, not from the file, so the fingerprint doesn't cover them; programs with the same fingerprint and different timestamp inputs are refused as `WrongProgram` with equal fingerprints, and the message says why;
  - the **fixed-point overflow count** and first row (`Stream::overflowed()`), so they continue too.
- **The panel extension.** After the shared header, a panel snapshot holds its lane count (every lane added so far: each instrument that has listed, whether present now or not, including lanes added absent), then, lane by lane, that lane's last timestamps and its nodes in the single-stream layout. A `cs_account` node's held value is per lane, in each lane's own copy of the node, so it is written with that lane. Nothing else in a panel is state: the scratch space is rewritten at each row and the fresh copy of the program is configuration. Lanes that list after a restore start fresh, as they would have.
- **What is saved.** Each node writes a tag (which kernel's state follows, 0 for none) and its kernel's mutable state, through a `save` / `load` pair next to the kernel's `step`: every `Stateful` kernel, the time windows, the fixed-point cumulative and rolling sums (`i128` and the window), scans (state variables, then the body's nodes, recursively), the broker (position, cash, average price, entry commission, the pending order, limit, stop and target, the brackets, and the exit and break-even flags) and `cs_account`. Node *values* aren't saved: every tick computes each node before any node reads it (a scan's `out` and `buf`, and the broker's `out`, likewise), so a restored stream's first tick writes them all. The final-snapshot check in the split-point test confirms nothing else carries over.
- **Restore checks the state, not only the checksum.** The checksum catches every single-byte change, but a snapshot someone builds by hand (or the fuzzer, which recomputes the checksum) reaches the kernels. Each `load` checks what its `step` relies on to keep D6: ring positions inside their buffers, counts (values, NaNs, trues, infinities) that match the window's contents, deques no longer than their window, monotonic and in range for the rolling min/max, flags that are 0 or 1, tick counters below 2^62 so they never overflow, timestamps that aren't NaN. A sequence length is checked against the bytes left before anything is allocated for it. A restored stream's snapshot is exactly the bytes it was restored from, which the tests and the fuzz target assert.
- **C.** `weir_stream_snapshot(s, buf, cap, &len)` is the two-call form: with `buf` NULL it writes the size and returns `WEIR_OK`; with a buffer it fills it, or returns `WEIR_REJECTED` with the size needed. `weir_stream_restore(p, bytes, len, &err)` returns a new handle or NULL with a `WeirSnapshotError` (`kind`: `WEIR_SNAPSHOT_WRONG_PROGRAM`, `_UNSUPPORTED_VERSION`, `_CORRUPT`, `_TRUNCATED`, `_WRONG_KIND`, `_BUFFER_TOO_SMALL`, or `_NONE` for a NULL pointer; with the fingerprints, versions, offset or lengths). `weir_panel_stream_snapshot` / `_restore` are the same for panels. `weir_last_error` keeps a refused snapshot as the `SnapshotError` itself and formats it on request, as for ticks. `header.rs` and the `_Static_assert`s in `smoke.c` check the four new prototypes; `smoke.c` restores half way through the `v7_mean_rev` golden rows and checks the rest against the golden bits, round-trips a panel stream, and triggers every error kind.
- **Tests** (`engine/tests/snapshot.rs`, plus two cases in `no_alloc.rs`):
  - *Split point*: 240 random programs of every kind (the shared generator, whose scan bodies now also hold rolling sums and maxima) and every golden program, five split points each including 0 and *n*: A's and C's outputs are bit-identical, and so are their final snapshots, tick counts and overflow counts. Panels: 200 programs on panels of up to five lanes listing at random rows (sometimes absent at their listing), four split points each; at least a quarter of the splits have lanes listing after them (asserted).
  - *Refusals*: snapshots of 40 programs restored into each other; programs that differ only in a parameter (`ema`, `trsum`, `pow`, `tema`), whose state layouts are identical; equal fingerprints with other timestamp inputs; the other kind of stream; every byte flipped three ways (no panic, always refused); truncation at every length (`Truncated` with the right length); a byte appended; another version; bytes that aren't a snapshot.
  - *Impossible state*: every byte of the kernels' state flipped with the checksum recomputed: refused, or a stream that ticks without panicking and snapshots to the same bytes (both outcomes occur).
  - *No allocation*: `snapshot_len` and `snapshot_into` every tenth tick between allocation-free ticks, for every program of the no-allocation test, and every row for panels; a restored stream, reserved again, ticks without allocating.
- **Fuzzing.** The `restore` target (in `engine/fuzz/` and the weekly workflow) feeds raw bytes, bytes with a valid checksum written over them, and real snapshots (after ticks the fuzzer chooses) with fuzzer-chosen bytes written in and the checksum recomputed, to both `Stream::restore` and `PanelStream::restore`; whatever restores must tick without panicking and snapshot to its own bytes. A four-minute local run (1.19 M executions) found nothing.
- **Planted bugs**, each caught and then reverted:
  - *A kernel that forgets its compensation term* (`RollSum::save` writing the Neumaier sum with a zero compensation): the stream and panel split-point tests (outputs differ after the split, though the rolling sum recomputes every *n* ticks).
  - *A ring buffer restored at the wrong position* (`Lag::load` one slot on): the split-point tests (the restored stream's snapshot differs from the one it came from, and its outputs from the uninterrupted stream's), and the corruption tests.
  - *A fingerprint that ignores parameter values* (tokens with a decimal point skipped): `a_snapshot_of_another_program_is_refused` (an `ema 20` snapshot restored into `ema 30`), and the existing fingerprint unit test.
  - *A lane count not restored* (only lane 0 restored): the panel split-point test, and the corruption tests (the unread lanes went unnoticed).
- **Left out**, as planned: Python (`save_state` / `load_state`) and the reference engine's twin of the format (phase 5, which will make Rust == Python cover snapshots), and the crates.io release. No Python file changed.

## 11. Phase 5 as built

- **API.** `state_bytes()` and `save_state(path_or_file)` on live signals, strategies (`LiveSignal`, `LiveStrategy`) and live panels (`LivePanel`, `LivePanelStrategy`), and one function to restore: `weir.load_state(signal, state, *, universe=None, instruments=None, t=None, engine=None)`, returning a new live object of the kind `signal.live(...)` returns. **Why a function taking the signal and the bytes**, rather than a method on a live object: it is Rust's `Stream::restore(&program, &bytes)`, which builds a new stream or fails, so a refused snapshot leaves nothing half-loaded, and there is no live object whose earlier state the restore would have to throw away. It takes `live()`'s keywords (`universe=`, `engine=`) and returns what `live()` returns, so a restart replaces `live = sig.live(); live.warmup(history)` with `live = weir.load_state(sig, path)` line for line. `save_state` / `load_state` as a pair reads like `pickle`'s dump / load, without its risk: the bytes are data, checked by a checksum and the program's fingerprint, never code. `state` is bytes, a path or a binary file object; `save_state` to a path writes a temporary file and renames it, so a crash never leaves half a snapshot.
- **The program's identity.** A snapshot names its program by fingerprint, and a Rust process loads the file `signal.save()` wrote. So both of Python's engines now load the same text: `Signal.program_text()`, the saved IR 7 / 8 (`saved_ir()`), or the engine's IR text for what can't be saved (calendar fields, portfolios). The ctypes binding used to send IR 4–6 text, whose fingerprint differs from the saved file's. Python computes the fingerprint itself (`weir.snapshot.fingerprint`, tested equal to `Program::fingerprint` on every golden file and random programs, with comments and spacing added).
- **The reference engine's twin.** `python/weir/snapshot.py` has the `Writer`, the `Reader` and `open_snapshot`, whose checks run in Rust's order (magic, version, length, checksum, kind, program), and each kernel in `engine_py.py` has a `save` / `load` next to its `step`, mirroring the Rust kernel's layout and its load checks (ring positions, counts that match the window, monotonic deques, counters in range, flags 0 or 1, no NaN timestamps). Every float goes through `Writer.f64` (`struct.pack("<d")`), so NaN payloads and `-0.0` survive. Three changes to the reference engine make its state match Rust's byte for byte: the integer rolling sum keeps each window value as it came (Rust's `IntRollSum` keeps the `f64`, NaN payload and all; it kept `None` for NaN), the live row schedules keep the overflow row at 0 (Rust's row schedule passes row 0; the live first row was never reported), and the streams count their ticks and keep an overflow count even for programs without fixed point (both are in the header).
- **Live panels.** A snapshot numbers lanes; Python names them. `load_state` takes `instruments=`, the saved panel's `instruments` in lane order (a wrong count, or an instrument twice, is a `ValueError`), and `t=`, the last cross-section's timestamp, so later updates must come after it. Instruments with a lane that aren't in `universe=` come back as removed, as they were. The `log` is not state (a restored panel's log starts empty, so `backtest(live.log)` reproduces the cross-sections since the restore from a fresh start, not from the snapshot). **The Assembler's pending state is excluded:** its open timestamp's rows and its late ticks haven't reached the engine, so they are input, not state, and its deadline runs on the process's own monotonic clock, which means nothing after a restart. `flush()` before saving, or send those ticks again; a test restores after a flush and a new Assembler carries on with the same outputs.
- **Errors.** `weir.SnapshotError` (a `ValueError`) and its subclasses `WrongProgramError` (`expected`, `found`), `WrongKindError` (`panel`), `UnsupportedVersionError` (`found`, `min`, `max`), `CorruptSnapshotError` (`offset`, `reason`) and `TruncatedSnapshotError` (`needed`, `got`), with Rust's fields and messages (the kind message names `load_state`'s keywords instead of `PanelStream::restore`). From the Rust engine they are built from the C ABI's `WeirSnapshotError` and `weir_last_error`; a test requires both engines to raise the same class with the same fields and message for every refusal.
- **The Rust engine** goes through `weir_stream_snapshot` / `weir_stream_restore` and the panel pair, unchanged. The C ABI has no panel tick count, so a restored Rust panel reads it from the snapshot's header. `engine/src` didn't change.
- **The portfolio node** (0015, tag 43). LUC-45 added the Rust node and its snapshot while this was being built; the first Python layout (agreed through 0015 §5.5) differed from it in two places, the account's field order and a lane's copy of the node, which Rust writes as an empty state after its tag. Python now writes Rust's layout (0015 §12) exactly: in a `Stream` after the node's tag, with one lane; in a `PanelStream` each lane's never-stepped copy as an empty portfolio, and the portfolio's state after the last lane. The Rust == Python tests cover portfolios.
- **`weir-run`** takes `--restore STATE` (start a live run from a snapshot) and `--save-state OUT` (write the final snapshot), for single and panel runs; exit status 5 for a refused snapshot.
- **Tests** (`tests/test_snapshots.py`, and `a_snapshot_written_by_python_restores_and_continues` in `engine/tests/snapshot.rs`):
  - *Rust == Python*: random signals, ticked signals and strategies (every broker feature: limits, brackets, break-even, market-on-close, NaN bars) at random split points, random panel signals and panel strategies (listings, delistings, absent lanes, NaN rows), and random portfolios on the panel row schedule and on one instrument: both engines' snapshots are byte-identical, and each engine restores the other's and continues exactly as its own uninterrupted run, outputs and final snapshot. Programs with `log` / `exp` / `pow` are left out of the cross-engine checks, as in the other parity tests (libm may differ by an ulp).
  - *Split point*, on each engine: outputs, a strategy's trades (from the joined bars), the tick and overflow counts and the final snapshot are bit-identical to an uninterrupted run, and a restored stream's snapshot is the bytes it came from. Panels with lanes listing after the split; portfolios (the row schedule split at random rows, and on one instrument as a `Stream`); NaN payloads and `-0.0` held in a `lag` come back bit for bit on both engines.
  - *Across processes*: Python's snapshot (either engine) restored by `weir-run --restore` on the saved program continues with Python's bits, and `weir-run --save-state`'s final snapshot is the bytes Python's run ends with and restores in Python; panels too. A golden snapshot (`tests/golden/snapshots/`), written by Python once, is restored by a Rust test, which checks the recorded output bits after it and that a Rust stream fed the same ticks writes the same bytes.
  - *Refusals*, the same exception and fields from both engines: snapshots of eight programs restored into each other; `ema(x, 20)` into `ema(x, 30)`; the other kind of stream, both ways; every byte flipped; truncation at every length (`TruncatedSnapshotError` with the right lengths); a byte appended; version 2 (with "upgrade weir-signals"); bytes that aren't a snapshot; and every byte of the state flipped three ways with the checksum recomputed, where both engines refuse with the same error or both restore to a stream whose snapshot is those bytes.
  - *API*: paths, file objects and bytes; strategies restore as strategies; a restored stream still rejects a timestamp that goes back, without changing; a panel's `instruments=` and `t=`; the Assembler after a restore.
- **Planted bugs**, each caught (by tests of `PlantedBugs`, which plant them with `mock`, and when planted in the source, by these ordinary tests), then reverted:
  - *A Python kernel that forgets its compensation term* (`RollSum.save` writing a zero compensation): the byte tests (`test_snapshots_are_the_same_bytes`, `test_panel_snapshots_are_the_same_bytes`), the cross-engine restores, the split-point tests (outputs differ after the split), the golden snapshot and the impossible-state test (the engines disagree).
  - *A ring buffer restored one slot off* (`Lag.load`): the split-point tests (streams, panels, portfolios), the cross-engine restores, the NaN-payload test, the golden snapshot and the impossible-state test.
  - *A lane count not restored* (only lane 0 restored): the panel split-point test, the cross-engine panel restores and the portfolio split test. Planted in the source, the lanes left unread are bytes left over (`Corrupt`); planted with `mock` (lanes dropped after loading), the panel no longer has the lanes `instruments=` names.
  - *A float written through a text round trip* (`Writer.f64` via `float(repr(x))`, which turns every NaN into the default one): `test_floats_keep_their_bits`, the NaN-payload test, the byte test (random programs make NaNs other than the default one), the cross-engine restores, the golden snapshot and the impossible-state test.
- **Release prep, not published:** the README roadmap and `CONTRIBUTING.md`'s "The first lockstep release" (do the crates.io setup, bump both versions and `__version__`, set `CRATES_PUBLISH=true` before tagging, tag, approve `pypi` then `crates-io`). Publishing is the owner's.
- **Left out:** `save_state` on `@portfolio` live objects, whose `live()` is 0015's phase 4 (the node's snapshot works on both engines' streams, and `load_state` will work once `live()` does), and a C getter for a panel's tick count (Python reads it from the header).

