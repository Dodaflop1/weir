# Release fixtures

What each published version of Weir saved, for every later version to reproduce ([design 0042](../../docs/design/0042-stability.md), §4). They were made with the wheel from PyPI, never with a checkout.

**Never edit, add or remove a file of a release's folder, and never make one again.** If a test fails on one, a program or a live state that people saved no longer behaves as it did: change the code. Only the owner approves an exception. It goes in `exceptions.py`, with the issue and the reason, and lets the program's source compile to another fingerprint. The files stay, and the saved program and its live state must still give the saved bits. In one case only, a saved program itself may give another value: the single values listed under `CORRECTED` there, and in `engine/tests/release_fixtures.rs`. An exception that is no longer needed fails the test.

| Path | What it is |
|---|---|
| `programs.py` | The programs the **next** release will save, one per feature, with their data |
| `fixtures.py` | How the files are written, read and checked |
| `exceptions.py` | The programs whose source may compile to another fingerprint, the single values that may differ, and why |
| `0.8.1/programs.py` | The programs as that release saved them: the source that must still compile to the same fingerprint |
| `0.8.1/NAME.weir-ir` | The saved program (`save()`) |
| `0.8.1/NAME.data` | Its data and its outputs, bit for bit |
| `0.8.1/NAME.weir-state` | A live state taken part of the way through (`save_state()`) |
| `0.8.1/release.json` | The wheel, its SHA-256, the Python, numpy and pandas it ran on, and every file's SHA-256 |

0.8.0 gives the same files as 0.8.1, apart from the version on each saved program's `writer` line, so it has no folder.

## What is checked

- `tests/test_release_fixtures.py`, on every system and Python that CI runs: the source compiles to the saved fingerprint, and gives the saved bits on both engines, as a backtest and from the restored state. The saved file alone, run live on the Rust engine, gives them too, from the start and from the state.
- `engine/tests/release_fixtures.rs`: Rust alone loads the saved file, runs it as a backtest and live, and restores the state.

## Adding a feature

Add a program at the end of `programs.py`, following the rules at its top. A test fails when a public operator (`rolling_skew`, `ta.rsi`) isn't used there. It doesn't check their options, nor those of strategies and portfolios: give a new option a program too.

## The `.data` format

`rows N`, then `snapshot-after K` (the steps taken before the state was saved; not there for a program that can't run live). For several instruments with a state, `lanes` has their names in the state's order; `listing` and `listing-lanes` name those that have events but no row yet, and the lanes they will get. Then sections, each headed `[name lines]`:

- `[inputs N]`: a row of the program's inputs per output row, as the engine takes them (a tick price in ticks, a time in microseconds).
- `[cells N]`: for several instruments, each row's step and lane.
- `[events N]`: input, lane (`-` for none), then `known_at`, the fields, and the period and revision where declared. For a futures chain, its open interest: `0`, the contract, `known_at`, the value.
- `[pushes N]`: when some events reach the live program late, the step before which each one arrives, its input, then `known_at` and the fields. `[events N]` then has the times that the backtest needs to give the same result.
- `[bars N]`: for a futures chain, instead of the inputs: the time, the contract, then open, high, low, close and volume.
- `[outputs N]`: a row of outputs.

A number is its 64 bits in hex without the zeros at the end (`0` is 0, `7ff8` is NaN). In the inputs and outputs, `=` is the value above.
