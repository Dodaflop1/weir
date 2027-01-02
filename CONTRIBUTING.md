# Contributing to Weir

## Layout

| Path | What it is |
|---|---|
| `python/weir/units.py` | Unit algebra (`price`, `volume`, rational exponents) |
| `python/weir/expr.py` | Every operator: builds an expression node and type-checks it on the spot |
| `python/weir/durations.py` | The one parser for every argument that takes a duration (design 0042, D14) |
| `python/weir/diagnostics.py` | Error codes, source spans, rendering, `explain_error` |
| `python/weir/compiler.py` | `@signal`: trace → report → lower to IR (CSE, constant folding) → run |
| `python/weir/engine_py.py` | Reference engine: the readable specification of every kernel |
| `python/weir/timeframes.py` | Higher timeframes (design 0018): `timeframe()`, its accessors and clocks |
| `python/weir/events.py` | Event inputs (design 0023): `Events`, the event clock and its accessors, event tables and the rows' ends |
| `python/weir/run/` | Paper trading (design 0034): the runner's loop, the run directory and `weir replay`; Python around the live objects, no engine code |
| `python/weir/reconcile.py`, `reconcile_adapters.py` | Real fills against the model's (design 0031): the fill record, the matching, the report, and brokers' exported files. No network, no keys |
| `python/weir/order_ids.py` | The client order ids on a live object's intents and fills; the rules are in `run/orders.py`, and `engine/src/client_order_id.rs` gives the same ids |
| `python/weir/ledger.py` | Tracked datasets (design 0027): `weir.dataset`, the ledger of every run on one, the locked holdout and recognition; the entry points call `enter` and `done` |
| `python/weir/calendars.py` | Calendars for timeframes (design 0018): `Calendar`, `"FX"`, the `exchange_calendars` adapter, and the bucket tables both engines read |
| `engine/src/lib.rs` | `weir-signals`, the engine's public Rust API: `Program`, `Stream`, `LoadError`, `TickError` (design 0006) |
| `engine/src/kernels.rs` | Rust kernels, mirroring `engine_py.py` operation for operation (private, like every module below) |
| `engine/src/ir.rs` | IR parser |
| `engine/src/batch.rs`, `stream.rs` | the column schedule (backtests) and the row schedule (live ticks) |
| `engine/README.md` | The crate's page on crates.io and docs.rs; its examples run as doctests |
| `engine-capi/src/lib.rs` | `weir-capi`: the C ABI used by `python/weir/engine_rust.py` (ctypes), over the public API only |

## Adding an operator

1. **Front end** (`expr.py`): add the public function. Validate its inputs, decide its output unit, and `report()` a `Diagnostic` for misuse. Export it in `__init__.py`, and put it in a group of `GROUPS` in `docs/_ext/weir_reference.py`.
2. **IR** (`compiler.py`): add the op name to `ARITY`, and to `STATELESS` or `_STATE`. A stateful op also goes in `expr.STATEFUL`, so that on a higher timeframe (design 0018) it steps only where its clock ticks, and its public function takes `on=` (decorate it with `_takes_on`).
   (`scan` is the one op with a nested program, its loop body; see `Body` in `compiler.py` and `Scan` in `program.rs`. An op that can run inside a scan body needs no extra work: bodies use the same row schedule.)
   An op with several outputs (like `scan`) is followed in the IR by one `slot` node per extra output. Give it `Node.n_out` and `make_multi` in Python and `Op::n_outputs` in Rust; both schedules then write all its outputs in one step.
3. **Reference kernel** (`engine_py.py`): write the clearest correct version. For a stateful op, write a class with `step(x) -> y`.
4. **Rust kernel** (`kernels.rs` + `program.rs`): mirror the Python kernel **operation for operation**, in the same order. The test suite checks the two engines agree bit for bit.
5. **Tests**: add a pandas comparison to `tests/test_kernels.py`, add the op to the random program generator in `tests/test_guarantees.py`, and add error-code tests to `tests/test_compiler.py`. Use the op in a program at the end of `tests/release/programs.py`, so that the next release saves it ([`tests/release/README.md`](tests/release/README.md)).

## Public or private

[Design 0042](docs/design/0042-stability.md) says what users may rely on. The public names are `weir.__all__` and the lists of `SUBMODULES` in `docs/_ext/weir_reference.py`. A new module is private: end its docstring with the same **Private** paragraph as the others, or the docs build fails.

### The public API's records

The files in `tests/api/` record what is public, and the `api` workflow compares the code with them on every pull request (on Linux; not required checks). It fails when something public is removed or changed.

| Language | Record | Compare | Add what is new | Accept a removal or a change |
|---|---|---|---|---|
| Python | `python.txt`: every name, argument, default, attribute, result column and key, what kind of object each function gives back, and every command-line option, one per line | `python scripts/python_api.py` | `--add` | `--rerecord NAME ...` |
| Rust | `rust.txt`: every item with its types, one per line; and the last release on crates.io, with `rust_accepted.txt`: the changes since it that are meant to break something | `python scripts/rust_api.py` (needs Rust 1.97.0 and `cargo install cargo-semver-checks`) | `--add` | `--accept` |
| C | `include/weir.h`: the header as it was frozen; `smoke.c`: the test program as it was then | `python scripts/c_api.py` | `--add` | `--rerecord` |

- **You added something public:** run `--add` and commit the record with the change. A new Python argument that must be given counts as a break, since every call without it stops working.
- **You removed or changed something public:** before 1.0, or for something marked provisional (futures, paper trading, reconciling fills and `weir lint`), write a changelog entry, then accept the change with the command in the last column. The record's diff shows the reviewer what breaks. From 1.0 on, keep the old name working beside the new one instead.
- **A new feature with columns or attributes of its own** needs a small run of it in `tests/api_specimens.py`: that is where the listing reads them from. So does a new function, for what it gives back.
- **What the checks don't see:** any changed number or behaviour. In Python, also the types of arguments, the type of a column, what is inside a list or a tuple, and which strings an argument accepts; and a function that no specimen calls is listed without what it gives back. In Rust, whether an item newer than the last release can still be sent between threads (`Send`, `Sync`).
- **The C interface is frozen at 1.0.** Until then the frozen header follows `weir.h`. In the pull request that releases 1.0.0, run `python scripts/c_api.py --rerecord` one last time before you change the version. From then on the command refuses anything but a provisional change, and never replaces `smoke.c`.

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

### Dependency audit and coverage

Two reports run on every pull request and on `main`; neither is a required check. The `audit` workflow (also weekly) checks every dependency for known security advisories: Rust with [cargo-deny](https://github.com/EmbarkStudios/cargo-deny), which also checks licences and sources against `deny.toml`, and Python with [pip-audit](https://github.com/pypa/pip-audit). The `coverage` workflow runs the whole test suite under [coverage.py](https://coverage.readthedocs.io) (settings in `.coveragerc`) and [cargo-llvm-cov](https://github.com/taiki-e/cargo-llvm-cov), writes the totals and per-file percentages to the run's summary page, and uploads the HTML reports as artifacts; there is no threshold. To run them locally: `cargo deny check` (and `cargo deny --manifest-path engine/fuzz/Cargo.toml check`), `pip-audit` (audits the Python environment it runs in), `python -m pytest tests -n auto --cov --cov-report=html` and `cargo llvm-cov --workspace --release --html`.

## Mutation testing and memory-safety checks

Two slow workflows run weekly (and on demand from the Actions tab), never on pull requests, and are not required checks. `mutation` plants small bugs, one at a time, and lists in its summary each one that no test caught: [cargo-mutants](https://mutants.rs) over `engine/`, and [mutmut](https://github.com/boxed/mutmut) over the Python code where a wrong answer is silent (the scopes, and why, are in `scripts/mutation/python_mutants.py`). `memory safety` runs the engine's tests under [Miri](https://github.com/rust-lang/miri), and the C ABI, `smoke.c` and the Python suite under AddressSanitizer and UndefinedBehaviorSanitizer; a test too slow for Miri is marked `#[cfg_attr(miri, ignore = "...")]`. To run a slice of each locally (the workflows' `env:` blocks hold the settings that make them faster):

```bash
cargo install cargo-mutants --locked
cargo mutants -p weir-signals --shard 0/100 --cargo-arg=--release -- --lib --tests
pip install mutmut && python scripts/build_engine.py && python scripts/mutation/python_mutants.py checks
rustup toolchain install nightly --component miri rust-src
MIRIFLAGS="-Zmiri-disable-isolation -Zmiri-deterministic-floats" cargo +nightly miri test -p weir-signals --lib
```

## Packaging

`pip install .` and `python -m build` compile the engine themselves: `setup.py` runs `scripts/build_engine.py` during `build_py` and copies the library into the package's `weir/_lib/`. The wheel is tagged `py3-none-<platform>` because the engine is loaded with ctypes, not as a CPython extension, so one wheel per platform covers every Python ≥ 3.11. The sdist carries the Rust sources and builds the engine with cargo on install. `WEIR_BUILD_ENGINE=0` builds a pure-Python package instead.

`.github/workflows/wheels.yml` builds the wheels with [cibuildwheel](https://cibuildwheel.pypa.io) (configured under `[tool.cibuildwheel]` in `pyproject.toml`), then installs each one in a clean environment and runs the test suite against it with `scripts/run_installed_tests.py`. To test an installed Weir yourself:

```bash
python -m build                       # dist/*.tar.gz and dist/*.whl
python -m venv /tmp/w && /tmp/w/bin/pip install dist/*.whl
/tmp/w/bin/python scripts/run_installed_tests.py .
```

## Docs

The docs site (design 0035) is built with Sphinx from `docs/`, by the `docs` workflow on every pull request; the built site is an artifact of the run. The `pages` workflow publishes it at <https://dodaflop1.github.io/weir/>. To build it yourself:

```bash
python -m pip install -r docs/requirements.txt -c docs/constraints.txt
python -m sphinx -W --keep-going -b dirhtml docs docs/_build/html   # then open docs/_build/html/index.html
```

- **The README is shown, not copied.** A page such as `docs/guides/scan.md` holds a `{readme-section}` with a README heading, and shows the README from that heading to the next one at its level. Rewording or removing a README heading fails the build, naming the heading: change the page to match. `tests/test_docs.py` checks that every line of the README is on exactly one page.
- **Case studies and this file are included whole** (`{include}`), from where they are.
- **Links are written for GitHub**, relative to the file they're in. The build rewrites them (`docs/_ext/repo_links.py`): to the page that shows the file, to a page under `docs/`, or to the file on GitHub at the commit built. A link to a file that doesn't exist fails the build.
- **The tutorial is `docs/getting-started.md`, shown by chapters.** Its five pages under `docs/tutorial/` each hold a `{file-section}` of the guide; the guide itself stays one file, so its links and its test don't change. `tests/test_docs.py` checks that every line of it is on exactly one page.
- **The reference is generated** when the site is built (`docs/_ext/weir_reference.py`), and not committed: one entry per name in `weir.__all__`, one page per diagnostic code, and the command line's help. A new export must be added to a group in that file's `GROUPS`, and a new diagnostic code needs an example, `docs/reference/diagnostics/<code>.py`: a short program that raises exactly that code (or warns with it). The build fails without either. `python docs/_ext/weir_reference.py W0101` runs an example and prints its report.
- **Every page's examples run**, on both engines, in the `docs` workflow's "Doc examples" job: each document's ```` ```python ```` blocks are joined into one script, and a ```` ```text ```` block right after one (in the same section) must appear in its output. A block that reads the reader's own data gets it from the document's setup in `PRELUDE` in `tests/test_docs.py`; a block that can't run goes in `SKIP` there, by a hash of its text, with the reason. To run them locally: `WEIR_DOC_EXAMPLES=1 python -m pytest tests/test_docs.py`.
- **Design docs in `docs/design/` are built in place** under Internals; a new one appears there by itself. The published site's search leaves them out. Their code blocks are proposals and don't run.
- **The published site is built by `python scripts/build_site.py docs/_build/site`**, in one piece, because a deploy replaces everything that was there: the newest release's docs at the root, built from its tag; `main`'s at `/dev/`; and the replay demo at `/lookahead-replay/`, copied from `case-studies/lookahead-replay/site/`. The script fails if the demo isn't there byte for byte, if a link inside the site leads nowhere, or if a page loads anything from another host. `docs/_publish/` holds what it adds to each version's docs: the version label, the site's address and the 404 page. Only `pages.yml` may deploy to Pages: a second workflow that did would delete these pages. It runs on `main` when the docs, the package or the case studies change, and from the Actions tab (*pages → Run workflow*). If anything fails, the site stays as it was.
- **Versions are pinned twice:** `docs/requirements.txt` names the packages the site needs (Sphinx, MyST and the theme, and numpy and pandas, because the reference is generated from the package); `docs/constraints.txt` pins everything they install. To move a pin, change `requirements.txt`, install it in a fresh Python 3.13 venv, and replace the list in `constraints.txt` with that venv's `pip freeze`.

## Releasing

Publishing to PyPI uses [trusted publishing](https://docs.pypi.org/trusted-publishers/): the workflow proves its identity to PyPI with a short-lived GitHub token, so no PyPI API token is stored anywhere.

### One-time setup (owner)

1. **The PyPI name** is `weir-signals` (`name` in `pyproject.toml`; the import name stays `weir`). `weir` is taken on PyPI by an unrelated project (last release 2015), see [#8](https://github.com/Dodaflop1/weir/issues/8). If you change it, change it in `pyproject.toml`, the README and the table below before the first release.
2. **On PyPI**, under *Your account → Publishing → Add a new pending publisher → GitHub*, enter exactly:

   | Field | Value |
   |---|---|
   | PyPI Project Name | `weir-signals` |
   | Owner | `Dodaflop1` |
   | Repository name | `weir` |
   | Workflow name | `wheels.yml` |
   | Environment name | `pypi` |

   Doing the same on [TestPyPI](https://test.pypi.org) first is optional.
3. **On GitHub**, in *Settings → Environments*, create an environment named `pypi`. Recommended: add yourself as a required reviewer, and under *Deployment branches and tags* allow only tags matching `v*`.
4. **Turn publishing on**: in *Settings → Secrets and variables → Actions → Variables*, add a repository variable `PYPI_PUBLISH` with the value `true`. Until it exists, the publish job is skipped on every tag; the wheels are still built and tested.

### One-time setup for crates.io (owner)

The Rust crate `weir-signals` (`engine/`) is published from `.github/workflows/crates.yml` by [trusted publishing](https://crates.io/docs/trusted-publishing), as PyPI is: the publish job swaps its GitHub OIDC token for a short-lived crates.io token (`rust-lang/crates-io-auth-action`), so no crates.io token is stored anywhere. It is released in lockstep with PyPI, from 0.4.0 (phase 5 of [design 0006](docs/design/0006-rust-api.md)). `weir-capi` is never published (`publish = false`).

1. **The trusted publisher** (set up after 0.4.0, the first release, which used an API token: trusted publishing can only be configured once the crate exists). On crates.io, under the crate's *Settings → Trusted Publishing*, a GitHub publisher with owner `Dodaflop1`, repository `weir`, workflow `crates.yml` and environment `crates-io`. The publish job needs `id-token: write`, which it has. Once a release has published this way, delete the old API token on crates.io (*Account Settings → API Tokens*) and the repository secret `CARGO_REGISTRY_TOKEN`; nothing reads them any more.
2. **A verified email address** on the crates.io account (*Account Settings → Profile*): without one, crates.io refuses the upload (`400 Bad Request: A verified email address is required to publish crates`). That happened on 0.4.0; nothing is published, so verify the address and re-run the failed job.
3. **The environment.** In *Settings → Environments*, create an environment named `crates-io`, add yourself as a required reviewer, and under *Deployment branches and tags* allow only tags matching `v*`.
4. **Turn publishing on** (phase 5): add a repository variable `CRATES_PUBLISH` with the value `true`. Until it exists, the publish job is skipped on every tag; the package is still built, documented and checked with a dry run on every PR.

### The first lockstep release (PyPI and crates.io)

Done for 0.4.0; kept as a record. It used an API token (the `CARGO_REGISTRY_TOKEN` secret), since trusted publishing needs the crate to exist first.

The first release of the crate shares its version with a PyPI release (design 0006, D9). Nothing is published until you tag. In order:

1. **Before the release PR:** do the one-time crates.io setup above (the token, created close to the release because it expires in 90 days, the `CARGO_REGISTRY_TOKEN` secret and the `crates-io` environment), but don't set `CRATES_PUBLISH` yet.
2. **Bump both versions** to the release's, e.g. `0.4.0`: `version` in `pyproject.toml`, `engine/Cargo.toml` and `engine-capi/Cargo.toml`, and `__version__` in `python/weir/__init__.py`; run `cargo build` so `Cargo.lock` follows. Move the README roadmap's "On `main`, not yet released" items to "Done" with the version. Open the PR and merge it with the `wheels` and `crates` workflows green (the `crates` workflow's dry run and `msrv` job check the package exactly as crates.io will get it).
3. **Set `CRATES_PUBLISH` to `true`** (*Settings → Secrets and variables → Actions → Variables*) **before tagging**: the `crates` workflow reads it when the tag's run starts, so a tag pushed first publishes to PyPI only. (`PYPI_PUBLISH` is already `true`.)
4. **Tag** the merge commit and push the tag, as in step 2 of [Each release](#each-release).
5. **Approve the `pypi` deployment** in the `wheels` run. Once PyPI has the release, **approve the `crates-io` deployment** in the `crates` run. If the PyPI upload fails, reject `crates-io`, fix, and release the next version on both.
6. Check both pages: `pip install weir-signals==0.4.0` in a fresh environment, and a new Cargo project with `weir-signals = "0.4.0"` that loads a saved program and restores a snapshot from Python (`Stream::restore`); check that [docs.rs](https://docs.rs/weir-signals) built the docs.

From then on, every release is [Each release](#each-release) with `CRATES_PUBLISH` left on.

### Each release

1. Set the same version in `pyproject.toml` (`version`), `engine/Cargo.toml` and `engine-capi/Cargo.toml` (`version`) and `python/weir/__init__.py` (`__version__`), then run `cargo build` at the repository root so `Cargo.lock` picks it up (the build uses `--locked`), and `cargo metadata --format-version 1 --manifest-path engine/fuzz/Cargo.toml` so `engine/fuzz/Cargo.lock` does too (the `audit` workflow uses `--locked`). Commit, open a PR, merge it to `main` with the `wheels` workflow green. Merge this PR by hand, from a branch whose name doesn't start with `luc-`: GitHub runs no workflows on `main` for a PR that auto-merge merged, and a commit without that run can't be released.
2. Wait until `wheel / macos-arm64` has passed in the `wheels` run on `main` for the merge commit. If it was cancelled because GitHub had no Mac free, re-run the failed jobs of that run. The `retry-mac.yml` workflow also does this every hour, but only for `main`'s newest commit. Tag the merge commit and push the tag:

   ```bash
   git fetch origin main
   git tag -a v0.2.0 -m "Weir 0.2.0" MERGE_COMMIT   # the release PR's merge commit, not main's newest
   git push origin v0.2.0
   ```

3. The `wheels` workflow runs on the tag: it builds and tests the sdist and every wheel except the macOS arm64 one, which it takes from `main`'s run for the same commit, where it was tested on an Apple-chip Mac. It checks the tag matches both version fields, then (after your approval, if you set a reviewer) uploads everything to PyPI.
4. Once `CRATES_PUBLISH` is `true`, the `crates` workflow also runs on the tag: it checks the docs, the tests, the package and the oldest supported Rust, checks the tag matches the version in `engine/Cargo.toml`, then waits for your approval of the `crates-io` environment, gets a short-lived token by trusted publishing and runs `cargo publish -p weir-signals`. Approve it once the PyPI upload has succeeded, so the two registries stay in lockstep. If crates.io refuses the token, check the trusted publisher's settings against the workflow file name and environment (setup step 1), then re-run the failed job.
5. Check the PyPI page, then `pip install weir-signals==0.2.0` in a fresh environment; check the crates.io page and that [docs.rs](https://docs.rs/weir-signals) built the docs. Optionally create a GitHub release from the tag. The docs site moves to the new release when step 6 is merged, or at once with *Actions → pages → Run workflow* on `main`.
6. Save the release's fixtures with the wheel that PyPI now has, and check them, on Linux:

   ```bash
   git checkout main && git pull && git checkout -b test/release-fixtures-0.2.0
   python scripts/release_fixtures.py 0.2.0       # writes tests/release/0.2.0/
   python scripts/build_engine.py
   python -m pytest tests/test_release_fixtures.py
   cargo test --release -p weir-signals --test release_fixtures
   git add tests/release/0.2.0
   ```

   Commit them, open a PR and merge it before any other change to the engine or the compiler. Every later version must reproduce these files, so they are never edited or made again ([`tests/release/README.md`](tests/release/README.md)). If the script stops because an operator has no program, or a feature of the release has none, add one to `tests/release/programs.py` in the same PR first.

Neither PyPI nor crates.io accepts the same version twice. If a release is broken, fix it and release the next version (on crates.io, also `cargo yank` the broken one).

The crate's `rust-version` in `engine/Cargo.toml` is the oldest Rust that builds the library; the `msrv` job in `crates.yml` builds the packaged crate with it on every PR. If a change needs newer Rust, raise `rust-version` (and the line at the end of `engine/README.md`) in the same PR. The package's contents are set by `include` in the same file: `cargo package --list -p weir-signals` shows them.
