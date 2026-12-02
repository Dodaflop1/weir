# Contributing to Weir

## Layout

| Path | What it is |
|---|---|
| `python/weir/units.py` | Unit algebra (`price`, `volume`, rational exponents) |
| `python/weir/expr.py` | Every operator: builds an expression node and type-checks it on the spot |
| `python/weir/diagnostics.py` | Error codes, source spans, rendering, `explain_error` |
| `python/weir/compiler.py` | `@signal`: trace → report → lower to IR (CSE, constant folding) → run |
| `python/weir/engine_py.py` | Reference engine: the readable specification of every kernel |
| `engine/src/kernels.rs` | Rust kernels, mirroring `engine_py.py` operation for operation |
| `engine/src/program.rs` | IR parser, `batch` (column schedule) and `Stream` (row schedule) |
| `engine/src/lib.rs` | C ABI used by `python/weir/engine_rust.py` (ctypes) |

## Adding an operator

1. **Front end** (`expr.py`): add the public function. Validate its inputs, decide its output unit, and `report()` a `Diagnostic` for misuse. Export it in `__init__.py`.
2. **IR** (`compiler.py`): add the op name to `ARITY`, and to `STATELESS` or `_STATE`.
   (`scan` is the one op with a nested program, its loop body; see `Body` in `compiler.py` and `Scan` in `program.rs`. An op that can run inside a scan body needs no extra work: bodies use the same row schedule.)
   An op with several outputs (like `scan`) is followed in the IR by one `slot` node per extra output. Give it `Node.n_out` and `make_multi` in Python and `Op::n_outputs` in Rust; both schedules then write all its outputs in one step.
3. **Reference kernel** (`engine_py.py`): write the clearest correct version. For a stateful op, write a class with `step(x) -> y`.
4. **Rust kernel** (`kernels.rs` + `program.rs`): mirror the Python kernel **operation for operation**, in the same order. The test suite checks the two engines agree bit for bit.
5. **Tests**: add a pandas comparison to `tests/test_kernels.py`, add the op to the random program generator in `tests/test_guarantees.py`, and add error-code tests to `tests/test_compiler.py`.

## Rules every kernel follows

- **Causal:** the output at tick *t* depends only on inputs at ticks ≤ *t*.
- **O(1) amortised work per tick**, with fixed-size state chosen at compile time.
- **The same NaN rules as the existing kernels** (see the README) and the same behaviour in both schedules. There must be no code path that only batch or only live takes.

## Running things

```bash
python scripts/build_engine.py
python -m unittest discover -s tests
WEIR_PROPTEST_N=3000 python -m unittest tests.test_guarantees   # longer property run
python bench/bench.py
```
