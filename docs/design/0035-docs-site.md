# Design: a docs site and a browser playground (LUC-98)

Status: **Approved (owner, 11 Dec 2026)**, with the answers recorded in the next section. Phase 1 is built (LUC-126, §10), phase 2 (LUC-146, §11) and phase 4, publishing (§12); phases 3, 5 and 6 are not. The measurements in §4 and §8 come from a throwaway prototype run on `main` at `c853f68` (Weir 0.5.0); the prototype is described in §8 and is not committed or published. Publishing a site is the owner's decision: §3.6 lists the hosts and what each needs from the owner. Revised after review (9 December 2026): the owner's questions below, the skip list and the engine check in §3.4, versions scoped down (D13), and the running cost (§7.1).

## Owner's decisions, 11 Dec 2026

Five questions decided this design. The owner accepted the recommended answer to each.

1. **Should Weir have a public documentation website at all?** Accepted as recommended: **yes.** The cost is a new thing to keep working: a build that can break, and about 20 new files.
2. **Where should it live?** Accepted as recommended: **GitHub Pages, at `dodaflop1.github.io/weir/`, with no custom domain.** When the publishing workflow is built (phase 4), the owner switches on Pages in the repository's settings (Source: "GitHub Actions") and approves the workflow's permissions (`pages: write`, `id-token: write`). Nobody else can do either.
3. **A try-it-in-the-browser page now, or later?** Accepted as recommended: **later**, after the site has been up for a while. The prototype shows it works (a visitor waits 4 to 10 seconds once, then every run is instant), but it is the most to maintain (§7.1), the site is useful without it, and nothing else waits for it.
4. **Should the site keep the documentation of old releases?** Accepted as recommended: **not yet.** The site shows the latest release and the unreleased `main`, each clearly labelled. Old releases keep their docs in the repository at their tag. To be looked at again once people depend on old versions, perhaps at 1.0.
5. **Is a much shorter README acceptable in principle?** Accepted as recommended: **yes**, about 170 lines: the pitch, the three charts, the guarantees, how to install, and links. Everything else moves to the site, unchanged at first. **The shorter README comes in its own pull request (phase 5), which the owner reviews**; nothing in the README changes before that. The five case-study paragraphs leave the README and the PyPI page and appear unchanged on the site (§3.2).

So the order of work is phases 1, 2, 4, then 5 (§7), with the playground (phase 3) later.

## 1. Problem

The README is 890 lines and is the only documentation a new user finds. It is the pitch, the tutorial, the API reference, six feature guides and the roadmap in one scroll. `docs/getting-started.md` (655 lines) and `docs/rust.md` (415 lines) exist, but only as files in the repository. Three things are missing:

- **A tutorial that is a page**, with a next page after it. `docs/getting-started.md` is a good one and its code is run by `tests/test_examples.py`; it needs a home.
- **A reference that can be searched.** A user who meets `W0302` or wonders what `rolling_vwap` takes has `weir explain W0302` and the source. The 44 diagnostic codes and the 112 public names are listed nowhere outside the code.
- **A way to try Weir without installing it.** Weir's pitch is a compile error: a lookahead bug that does not compile. The fastest way to believe it is to type one.

The README's own code is also not tested: its 18 Python blocks are run by no test (nor are the 2 in `docs/rust.md` or the 2 in `case-studies/crypto-momentum/README.md`). Only `docs/getting-started.md` and `examples/` are.

**Goal:** a docs site (tutorial, guides, operator and diagnostics reference, case studies) and a playground (type a signal, see the compile error or the backtest, in the browser), with the reference generated from the code, every example run in CI, and the playground unable to send anything anywhere.

**Constraints this design keeps:**

- The README is not restructured until the owner approves its new wording (phase 5). Until then the site reads README sections by reference, so no text exists twice (D3).
- `python/weir/research.py` and `case-studies/bull-flag/` are not changed by any phase: a live shadow run hashes them. Case-study pages include the READMEs where they are.
- Phases 1–4 change no file under `python/weir/` or `engine/`. The site is built from the package as it is.

## 2. Decisions to approve

The recommended option is first. D1–D9 and D13 follow from the five questions above. **D10, D11, D12 and D14 are engineering choices** recorded here so they can be challenged; they need no decision from the owner.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | Site generator | **Sphinx with MyST-Parser (Markdown) and the PyData theme.** Every existing document is Markdown and stays Markdown. MyST's `include` can take a file from anywhere in the repository, or the part of one between two headings, which is what lets the site reuse README sections and case-study READMEs without copying or moving them (D3, D5). The theme has search and a version switcher built in. A trial build of seven existing documents took 1.5 s (§8.5). It is the toolchain numpy and pandas use, and it adds no Node toolchain to a Python and Rust repository. | (a) **MkDocs with Material:** Markdown-first and the nicest defaults, but on unsettled footing: on PyPI on 8 December 2026 MkDocs' latest stable release is 1.6.1 with 2.0 only in development releases, and Material's authors now publish a successor (Zensical, 0.1.6). Not the moment to start on it. (b) **mdBook:** one Rust binary, but no version switcher, and partial includes need anchor comments added to the README. (c) **Docusaurus or Astro Starlight:** a Node toolchain and a build step the repository doesn't have. |
| D2 | Where the site is hosted | **The owner chooses (§3.6).** My recommendation is **GitHub Pages, deployed by a workflow**: the repository is public, it needs one setting and no new account, and everything the playground needs works there (measured, §4.4). The site is built in CI on every pull request from phase 1, whether or not it is ever published. | (a) **Cloudflare Pages:** custom response headers and no bandwidth cap, but a new account and an API token in the repository's secrets. The better choice if the playground becomes popular. (b) **Read the Docs:** versions and pull-request previews for free, but ads on the free tier and less control over the playground's files and headers. (c) **Not published:** the site is a CI artifact only. Costs nothing, helps nobody outside the repository. |
| D3 | What moves out of the README, and when | **The README becomes the pitch (about 170 lines); the guides and reference move to the site. Not in this PR, and not before the owner approves the new README's wording.** Kept: the opening, "See it in 30 seconds" with its three charts, "Why I built this", "The problem", one mistake example, the guarantees table, a five-line install, a short example, links to the site and playground, the licence. Moved: §3.2's table. Until phase 5 the site's guide pages are `include`s of the README's own sections, so the text exists once and the README is untouched. | (a) **Copy the sections into pages now and trim the README later:** two copies of 760 lines that drift apart. (b) **Leave the README whole and add the site beside it:** the README is also the PyPI page, where its relative links don't work; a short README with absolute links is better there too. |
| D4 | Reference pages | **Generated at build time from the code, and not committed, so they can't go stale** (§3.3). Diagnostics: one page per code from `diagnostics.EXPLANATIONS` (the text `weir explain` prints), plus a small example that triggers the code and its real rendered report. Operators: one entry per name in `weir.__all__`, with the signature from `inspect` and the docstring. Command line: from `build_parser()`. The build fails if a code has no example or an export is in no group. | (a) **Hand-written reference:** the README's API section is this today, and it lists a fraction of the 112 exports. (b) **Generated and committed, with a CI check that regenerating gives no diff:** works, but every operator PR then touches generated files, and other threads are building in `expr.py` and `diagnostics.py` now. |
| D5 | Case studies and design docs on the site | **Included where they are.** Each case study's page is an `include` of its `README.md`; links from it to repository files (`study.py`, `results.txt`) are rewritten to GitHub URLs at the built commit. Nothing under `case-studies/` is edited. Design docs are already under `docs/`, the site's source directory, so each is built in place as one page under "Internals", with no second page that includes it. Their code blocks are proposals, often of APIs that were never built that way, and are not run (§3.4). | Move the case studies into `docs/`: breaks the shadow run's hashes for bull-flag, and the studies' scripts and results should stay beside their README. |
| D6 | Doc examples in CI | **Every Python block on every page runs, on both engines, by the rule `tests/test_examples.py` already applies to the getting-started guide** (§3.4): a page's `python` blocks are joined in order into one script that must run, and each `text` block must appear in its output. A block that can't run is named in a skip list kept in the test, by file and by a hash of the block, with the reason; no source document is marked. "Both engines" is enforced: the docs workflow builds the Rust engine and the Rust run fails unless `weir.engine()` is `"rust"`. The playground's examples are files in the repository, run natively by the same test and in a real browser by the playground test (§6). | (a) **Sphinx `doctest`:** needs `>>>` prompts, which make examples worse to copy. (b) **Run only the tutorial, as today:** the README's 18 blocks are the proof that untested examples exist. |
| D7 | Playground runtime | **Pyodide, in a Web Worker, served from the site's own origin at a pinned version with pinned hashes.** Weir's compiler is Python and its one dependency is numpy; Pyodide runs both unchanged. The prototype ran the pure-Python wheel (`WEIR_BUILD_ENGINE=0`) with no change to the package. | (a) **A server that runs the code:** a service to pay for, secure and keep up, and it sends the user's code somewhere. (b) **Rewrite the compiler in Rust or JavaScript for the browser:** a second front end to keep equal to the first. (c) **Pyodide from a CDN:** every visit calls a third party, and D9's "no network" can't hold. |
| D8 | Playground engine | **The Python reference engine under Pyodide.** Measured (§4.2, §4.3): the Rust engine in WebAssembly loads no slower (148 KB more on 13.3 MB) and runs 9–40× faster at 50,000 bars, but at playground sizes both answer in about 30 ms or less; it needs a second binding beside ctypes (the prototype's covers single-instrument backtests and live streams only); and it is the less faithful one, because `log` and `exp` round differently from native in WebAssembly builds of Rust (534 of 4,981 values differed in the last bits, against 1 for the Python engine). | **The Rust engine compiled to WebAssembly, the compiler in Pyodide.** Worth doing when a playground example needs more than about 100,000 cells (a sweep, a panel case study). It is phase 6, with the binding question settled then (§4.3). |
| D9 | What the playground may not do | **No network, no uploads, no server, no storage of the user's code** (§4.4). A Content-Security-Policy with `connect-src 'self'` is in force inside the worker; this must be delivered correctly, because a policy in the page's `<meta>` tag alone does not reach a worker (measured). No file input and no drop target: data is seeded synthetic data made in the page. No package installs. A run is stopped after 20 seconds. A test proves a request from Python code fails. | Allow uploads of the user's own CSV "since it stays in the browser": true, but the page then handles data it has promised not to, and the first bug report is someone's private data in a screenshot. Synthetic data is enough to see a compile error and a backtest. |
| D10 | What the playground shows | **Text only: the compile error exactly as the terminal shows it, or the script's printed output.** The output pane is filled as plain text (`textContent`), never as HTML (§4.4). The editor is a plain `<textarea>` with a monospace font. An equity chart is optional, in phase 6. Examples are chosen from a menu: the lookahead error, a unit error, a signal, a strategy, backtest == live. | A code editor component (CodeMirror): 150 KB or more and a JavaScript build step, for a page where people type ten lines. It can replace the textarea later without changing anything else. |
| D11 | Sharing a playground program | **In the URL fragment (`#code=…`), never run automatically.** A fragment is not sent to any server. Opening a shared link fills the editor; the visitor presses Run. | Server-side saved snippets: a database, moderation and a privacy policy. |
| D12 | Start-up cost | **Load in two stages** (§4.2): the runtime, numpy and Weir first (8.6 MB), which is enough for compile errors and signals; pandas (4.65 MB, and 1.8 s to import) only when a strategy is first run, because `Result` needs it. The page shows the example's expected output, pre-rendered at build time, while the runtime loads. | (a) Load everything up front: the first compile error waits for pandas for nothing. (b) A custom Pyodide build with a trimmed standard library: saves perhaps 2 MB, and makes every Pyodide upgrade a project. |
| D13 | Versioned docs | **Not yet: the latest release at the site's root and `main` at `/dev/`, both built in one deploy, each labelled with its version.** A deploy by workflow replaces the whole site, so a directory per release would need somewhere that keeps the old builds (§3.5). Old releases' docs stay readable in the repository at their tag. Revisit at 1.0, or when a release breaks existing programs. | (a) **A directory per minor release, kept on a `gh-pages` branch the workflow adds to:** the right design when versions are wanted (§3.5), but a second store of built pages for one maintainer to look after, for a pre-1.0 package with few users on old versions. (b) **Rebuild every tag on every deploy:** needs no store, but every old tag must keep building with today's tools, and build time grows with each release. (c) **Read the Docs' versions:** free if D2 picks Read the Docs. |
| D14 | Stable addresses | **`/reference/diagnostics/W0101/` and `/reference/operators/#ema` are permanent.** A later change (not in this design, it touches `diagnostics.py`) can print the address at the end of an error report. | Addresses that follow the page titles: they break when a title is reworded. |

## 3. The site

### 3.1 Structure

```
Home                      the pitch: the three charts, the guarantees, install, "try it"
Playground                §4
Tutorial                  docs/getting-started.md, split by chapter
  1  Install and first signal          (ch. 1–4)
  2  Live, and backtest == live        (ch. 5)
  3  A lookahead bug that won't compile (ch. 6)
  4  From a signal to a strategy       (ch. 7–8)
  5  Many instruments                  (ch. 9)
Guides
  Timestamps, sessions and calendars
  Higher timeframes
  Recursive state: scan
  Panels and cross-sections
  Strategies: orders, fills and costs
  Portfolios
  Research: is the best setting luck?  (sweeps, walk-forward, the controls)
  Running a signal from Rust and C     (docs/rust.md)
  Input data: pandas, Polars, Arrow
Reference                 generated, §3.3
  Operators
  Diagnostics             one page per code
  Command line
  Units and NaN rules
  Benchmarks
Explanation
  How it works
  Guarantees, and how they are tested
  Where Weir sits
  Limitations and roadmap
Case studies              an index with the README's five paragraphs; the five READMEs, included (D5)
Internals                 the design docs, built in place; CONTRIBUTING
```

The Sphinx source directory is `docs/` itself, so `docs/getting-started.md`, `docs/rust.md` and `docs/design/` keep their paths, and `tests/test_examples.py` keeps finding the guide. Splitting the tutorial into five pages happens in phase 2 with the test updated in the same change; in phase 1 it is one page.

### 3.2 The README: what stays and what moves

The line counts are the README's `##` sections on `main`.

| README section | Lines | Where it goes |
|---|---|---|
| Opening, "See it in 30 seconds" | 87 | **Stays.** The five case-study paragraphs become a list of links, and the paragraphs themselves go, word for word, onto the site's case-studies index page. |
| Why I built this; The problem | 22 | **Stays.** |
| What a mistake looks like | 81 | One example stays. The rest: tutorial 3 and the diagnostics reference. |
| Guarantees, and how they are tested | 18 | **Stays** (it is the contract), and is the Explanation page too. |
| Benchmarks | 30 | Reference → Benchmarks. One line of headline numbers stays. |
| How it works; Where Weir sits | 66 | Explanation. |
| Installation | 69 | Tutorial 1. Five lines stay (`pip install weir-signals`, the `weir` name warning). |
| API; Input data | 33 | Reference → Operators; Guides → Input data. |
| Timestamps and calendar rules | 95 | Guides → Timestamps; Higher timeframes. |
| Recursive state: `scan` | 29 | Guides → scan. |
| Many instruments | 165 | Guides → Panels; Portfolios. |
| Strategies | 29 | Guides → Strategies. |
| Research | 67 | Guides → Research. |
| Running a signal from Rust | 47 | Guides → Rust (merged into `docs/rust.md`). |
| Limitations and roadmap | 49 | Explanation → Limitations. A link stays. |
| License | 3 | **Stays.** |

About 760 lines move and about 170 stay. The order of work protects the README rule:

1. **Phases 1–4: the README is not touched.** A guide page is a title plus an `include` of the README between two headings, for example everything from `## Benchmarks` up to `## How it works`. The trial build (§8.5) did this for two sections.
2. **Phase 5, a separate PR the owner reviews for wording:** each `include` is replaced by the text itself, moved into the page, and the README is cut to the short form with links to the site. That PR is the only one that changes README text. Its review must name one loss explicitly: the five case-study paragraphs, whose wording is careful about what each study does and doesn't show, leave the README and so the PyPI page. They survive unchanged on the site's case-studies index; the owner may prefer to keep them in the README.

### 3.3 Generated reference

A Sphinx extension in `docs/_ext/` imports `weir` from the checkout and writes Markdown into the build tree before Sphinx reads it. Nothing it writes is committed.

**Diagnostics.** `diagnostics.EXPLANATIONS` has 44 codes today (W01 lookahead: 7, W02 units: 13, W03: 6, W04: 5, W05: 3, W09 run-time warnings: 10). Every code used in the package has an explanation and every explanation is used (checked for this design). For each code the generator writes:

- the explanation, verbatim: the page and `weir explain W0101` can't differ, because they are the same string;
- **an example that triggers it and the report it produces.** Examples are small files, `docs/reference/diagnostics/W0101.py`. The generator runs each one, requires that it raises `WeirError` with exactly that code (or, for W09xx, warns with it), and puts the rendered report on the page. So the carets on the page are the ones the compiler draws today;
- an index page: code, family, first line.

The examples are hand-written and are the only new content. A code without an example fails the build, with an allow-list that starts full and is emptied over phase 2.

**Operators.** `weir.__all__` has 112 names: 80 functions, 23 classes and 9 other objects (units, `research`). The generator writes one entry per name: signature from `inspect.signature`, the docstring, and the group it belongs to (rolling windows, cross-section, time, orders, sizing, …). The groups are a small table in the generator; an export in no group, or a group naming something that isn't exported, fails the build, so a new operator can't be added without appearing in the reference.

**32 of the 80 functions have no docstring today** (`diff`, `log_return`, `rolling_sum`, `rolling_mean`, `rolling_min`, `rolling_max`, `cumsum`, `cummax`, `cummin`, `bfill`, `fillna`, `isnan`, `minimum`, `maximum`, `clip`, `log`, `exp`, `sqrt`, `sign`, the duration and calendar-field helpers, `explain_error`), and one class (`LiveSignal`). In phase 2 they appear with their signature and a "not documented yet" note. Writing the docstrings changes `expr.py`, which other threads are building in, so it is phase 6; after it the generator fails on a missing docstring.

**Command line.** The `weir explain` and `weir check` pages are the help text of `__main__.build_parser()`.

**Not generated:** the IR and snapshot formats (`docs/rust.md`, hand-written against `ir.rs`), and the Rust API (a link to docs.rs).

### 3.4 Examples run in CI

`tests/test_examples.py` already has the rule, for one file: the guide's `python` blocks are joined in order into one script, the script must run, and each `text` block must appear in its output (file names and line numbers ignored). Phase 2 applies it to every hand-written page under `docs/` and to every document the site includes (the README, `docs/rust.md`, the case-study READMEs):

- A page is one script. A block depends on the blocks above it in the same document, never on another one.
- A `text` block directly after a `python` block is that block's expected output.
- A block that must fail to compile shows the error in a `text` block, and the page's script wraps it in `try`/`except WeirError`, as the guide's chapter 6 does.
- **Indented blocks count.** The test's parser today sees only fences that start in the first column. The README has 18 Python blocks, and two of them (lines 473 and 488) are indented inside a list, so today's parser would find 16. The parser is extended to accept an indented fence and remove that indent from the block.

**Blocks that can't run: a skip list in the test, not a mark in the source.** The README may not be edited before phase 5, and `case-studies/` not at all, so a comment beside the block is not available where it is needed most. `tests/test_docs.py` holds the list: the file, the first 12 hex digits of the SHA-256 of the block's text, and the reason.

```python
SKIP = {
    ("case-studies/crypto-momentum/README.md", "3f9c0a51d2e8"): "a simplified fragment of study.py; the decorator's rules are elided",
    ("README.md", "a41b77c09e13"): "reads `df`, the reader's own data",
}
```

(The hashes above are placeholders.) A skipped block is left out of its document's script. An entry whose hash matches no block fails the test, so a block that is edited is looked at again, and the list can't keep dead entries. The test prints the number of skipped blocks. The fragment at `case-studies/crypto-momentum/README.md:60` is the first known entry; some README blocks will join it in phase 1, and phase 5 removes those when the text moves and is fixed.

**`docs/design/` is not run.** The ten design docs before this one hold 14 Python blocks, and they are API sketches written before the feature existed. They are history, not instructions. The rule skips the directory as a whole.

**Both engines, checked.** Each document's script runs twice. Weir reads only one setting, `WEIR_ENGINE=python` (`engine_rust.py`); anything else means "Rust if the library is there, else Python", silently. So naming the engine is not enough:

- the docs workflow builds the engine with `python scripts/build_engine.py` and then asserts `weir.engine() == "rust"`, the same two steps as `ci.yml`;
- the Rust run sets `WEIR_REQUIRE_RUST=1`, and the test's script begins by failing if `weir.engine()` is not `"rust"`. Without that variable and without the library (a contributor with no cargo), the Rust run is skipped with a message, as `test_examples.py` already does for `weir-run`;
- the Python run sets `WEIR_ENGINE=python`.

`scripts/build_docs.py` also builds a pure-Python wheel, but only as the playground's payload. The examples never run against it natively.

### 3.5 Versions

D13: two trees for now. One deploy builds both and uploads them together: the newest release tag at `/`, and `main` at `/dev/` with a banner saying it describes unreleased code. Every page's header shows the version it describes. The deploy runs on a push to `main` and on a release.

**Why not a directory per release yet.** A Pages deploy by workflow uploads one artifact that replaces the whole site. If the release job wrote `/0.6/` and the next push to `main` deployed `/dev/`, that push would delete `/0.6/`. Keeping versions needs a place where old builds persist. When versions are wanted, the design is:

- a `gh-pages` branch that holds the built site, and Pages set to serve that branch;
- the release job adds `/<major.minor>/`, updates `versions.json` (which the theme's switcher reads) and repoints `/stable/`; the `main` job replaces only `/dev/`; neither deletes another directory;
- a patch release rebuilds its minor's directory; old versions carry a banner pointing at `/stable/`.

That branch is a second store to look after (it grows, it can conflict, a bad deploy has to be reverted by hand), which is why it waits (§7.1). Cloudflare Pages has the same replace-everything behaviour; Read the Docs keeps versions itself.

A built tree is small: the trial's seven pages with the theme's assets were 5.2 MB. The Pyodide files (21.7 MB on disk) live once, at `/_pyodide/<version>/`, and both trees' playgrounds point there; each tree adds only its own Weir wheel (252 KB).

### 3.6 Hosting: the options, and what each needs from the owner

The repository is public and has no Pages site today. The limits below are each host's documented ones as I know them; confirm them at set-up.

| Option | What the owner does | What you get | Limits that matter here |
|---|---|---|---|
| **GitHub Pages, by workflow** (recommended) | **Chosen (11 Dec 2026), with no custom domain.** When the workflow is built: Settings → Pages → Source: "GitHub Actions", and approve the `docs.yml` workflow's `pages: write` and `id-token: write` permissions. | `dodaflop1.github.io/weir/`. No account, no secret. | No custom response headers, so the playground's policy is delivered by `<meta>` and a blob worker (§4.4; measured to work). About 1 GB per site and a soft 100 GB per month: a cold playground visit is 13.3 MB, so roughly 7,500 cold visits a month. The origin `dodaflop1.github.io` is shared with the owner's other Pages sites (§4.4). |
| **Cloudflare Pages** | Create an account and a Pages project; add `CLOUDFLARE_API_TOKEN` and the account id to the repository's secrets. Optionally a domain. | Real headers (`_headers` file): the policy as a response header, and long-lived caching for the Pyodide files. No bandwidth cap on the free plan. Its own origin. | 25 MiB per file (the largest here is 9.6 MB). A secret to rotate. |
| **Read the Docs** | Sign in with GitHub, import the project. | Versions, a switcher and pull-request previews without any workflow of ours. | Ads on the free tier. The playground's extra files and headers are less under our control; needs a trial before choosing. |
| **Not published** | Nothing. | The built site as an artifact on each CI run. | Nobody outside the repository sees it. |

Phases 1–3 need none of these: the site is built and tested in CI and can be opened from the artifact. Phase 4 is the owner's choice put into a workflow.

## 4. The playground

### 4.1 What it is

One static page. A text area with a signal in it, a menu of examples, a Run button, and an output pane. Run sends the text to a Web Worker that holds a Python interpreter (Pyodide) with numpy and Weir loaded. The worker executes the text and returns what it printed. A `WeirError` is shown as its rendered report, the same text as in a terminal:

```text
error[W0101]: lookahead bias: this reads data from the future
 --> playground.py:5:12
  |
5 |     return lag(close, -1) / close - 1        # tomorrow's close
  |            ^^^^^^^^^^^^^^ value from 1 tick in the future
  |
  = help: use a positive lag for past data, e.g. `lag(x, 1)`
```

That is the prototype's real output. Two details made it work with no change to Weir: the diagnostics read the source line through `linecache`, so the worker registers the editor's text there under the name `playground.py`; and colour is off because the worker's stderr is not a terminal.

The examples are files in `docs/playground/examples/`, each a complete script that makes its own seeded data with numpy, so each also runs natively and is tested (D6). The first set: the lookahead error above; a price-plus-volume unit error; a signal with backtest == live asserted tick by tick; a strategy with `stats()`; and the centred-window bug from `examples/demo.py` next to its honest version.

### 4.2 Load time and download size (measured)

Set-up: headless Chromium 158 on a 4-vCPU cloud VM; Pyodide 314.0.8 (CPython 3.14.2), numpy 2.4.6, pandas 3.0.2 from Pyodide's distribution, hashes checked against its lock file; Weir 0.5.0 as a pure-Python wheel; files served from localhost with Brotli, as a static host serves them. **Chromium is the only browser tried: Firefox and Safari are not installed in the environment the prototype ran in, and no phone was tried.** Phase 3's test runs in all three browsers (§6).

**Download**, in bytes on the wire:

| Stage | Files | Uncompressed | gzip | Brotli |
|---|---|---|---|---|
| 1: compile errors and signals | the Pyodide runtime and standard library (5.49 MB), numpy (2.91 MB), Weir (0.25 MB) | 16.74 MB | 9.57 MB | **8.64 MB** |
| 2: strategies | pandas, python-dateutil, pytz, six | 4.93 MB | 4.76 MB | **4.65 MB** |
| Both | 20 requests | 21.67 MB | 14.33 MB | **13.30 MB** |
| The Rust engine, if D8 went the other way | `weir_engine.wasm` | 0.55 MB | 0.19 MB | 0.15 MB |

**Time to first result**, cold (a new browser profile, nothing cached), from navigation; medians of 5 runs:

| Milestone | Python engine | Rust engine (WebAssembly) |
|---|---|---|
| Interpreter ready | 1.61 s | 1.62 s |
| numpy loaded, Weir imported | 2.69 s | 2.72 s |
| **First compile error shown** | **2.70 s** | **2.73 s** |
| First signal backtest (500 bars, and the same 500 ticks live) | 2.78 s | 2.80 s |
| pandas loaded | 3.24 s | 3.18 s |
| **First strategy backtest with `stats()`** | **5.04 s** | **5.01 s** |

Those times have no network in them (localhost). With the server pacing its output to a link speed (one run each): at 50 Mbit/s the first compile error came at 3.9 s and the first strategy backtest at 7.0 s; at 10 Mbit/s, at 9.5 s and 15.5 s. The engines did not differ.

Reloading with a warm cache gave the same 2.6–2.8 s and 5.1 s as the cold localhost load, so **about 2.7 s is start-up work that caching does not remove**: starting the interpreter (1.6 s), loading numpy (0.3 s) and importing Weir (0.75 s). Importing pandas for the first time costs another 1.8 s.

After start-up, running is immediate: the compile-error example again took 3 ms, and the strategy example again (three programs compiled, 500 bars, `stats()`) took 22–28 ms on either engine.

What follows from this: stage the load (D12), show the example's pre-rendered output while it happens, and expect a visitor on a home connection to wait 4–10 seconds for the first live result and nothing after that.

### 4.3 The engine (measured)

Both options ran in the prototype.

**A: the Python engine under Pyodide.** The pure-Python wheel, unchanged. `weir.engine()` reports `python`. Everything Weir does works, because it is the whole package: panels, portfolios, snapshots, sweeps (on threads, slowly).

**B: the Rust engine as WebAssembly.** `cargo build -p weir-capi --target wasm32-unknown-unknown --release` built the C ABI in 8 seconds with no source change: a 553 KB module with 41 exported functions and no imports (the engine has no dependencies, by design 0006). The Python package can't load it, though: `engine_rust.py` uses `ctypes.CDLL`, and this module is not something Pyodide's ctypes can open. The prototype bridged it with about 50 lines of JavaScript that call the exports and a Python class of about 35 lines standing in for `RustProgram`, covering `batch`, the overflow count, and `stream().update()`. That was enough for signals and single-instrument strategies, with `weir.engine()` reporting `rust`. Panels, portfolios and snapshots were not bridged.

**Speed in the browser** (one run; milliseconds; the same script on both):

| Bars | Signal, A | Signal, B | Strategy, A | Strategy, B |
|---|---|---|---|---|
| 500 | 1.9 | 0.6 | 5.0 | 3.2 |
| 5,000 | 23.5 | 0.5 | 30.3 | 6.8 |
| 50,000 | 163 | 4.0 | 268 | 31 |

For comparison, natively on the same machine at 50,000 bars: Python 87 and 183 ms, Rust 1.2 and 10.9 ms. So Pyodide costs the Python engine about 1.5–2×, and WebAssembly costs the Rust engine about 3×.

**Bits.** The same script, with inputs built from integers so that they are the same bits everywhere, hashed its outputs natively and in the browser:

| Signal | Native (Rust and Python agree) | A: Python engine in the browser | B: Rust engine in the browser |
|---|---|---|---|
| `+ - * /` and `sqrt` only (z-score, EMA, rolling std) | reference | **same bits** | **same bits** |
| with `log` (an EMA of log returns), 4,999 values | reference | same bits | 5 values differ, by up to 16 ulp |
| with `exp`, 4,981 values | reference | 1 value differs (8 ulp) | 534 values differ, by up to 64 ulp |

The largest relative difference was 1.4e-14. This is the exception the README's guarantees table already makes ("libm may differ"): natively both engines call the platform's math library and agree; in the browser the Python engine uses Emscripten's, and Rust's `wasm32-unknown-unknown` target uses its own. So with B, **Rust and Python disagree with each other in the same page** on `log` and `exp`, and B is further from native than A. Nothing is wrong with either; but a playground for a tool that sells bit-for-bit agreement should show the smallest version of this, and should say so (§4.5).

One more thing the comparison showed: random data made in the browser with `np.exp` or `rng.normal` is not the same bits as natively (numpy's own math differs by build). Examples that print a hash, or that are compared with native output in a test, must build their inputs from integers.

**Recommendation: A.** At the sizes a playground runs, the difference is 5 ms against 3 ms. A needs no new build target, no second binding to keep in step with a 41-function C ABI, and no list of features that don't work. B becomes worth it when an example needs it: a parameter sweep or a 200-instrument panel is 100,000 to 1,000,000 cells, where A takes seconds. Then the binding has two possible shapes, to be decided in phase 6:

- the bridge the prototype used, completed (panels, portfolios, snapshots), with an exported allocator added to `weir-capi` (the prototype grew the module's memory and used the new pages as scratch space, which works but is not something to ship);
- `weir-capi` built as an Emscripten side module that Pyodide's ctypes loads, so `engine_rust.py` runs unchanged. This needs the Emscripten toolchain at Pyodide's exact version and was **not tried**.

### 4.4 What the playground may not do

**No network.** Measured in Chromium 158, with a second local server standing in for "somewhere else":

- With no policy, Python code in the worker reached the other server twice over: by `XMLHttpRequest` (through Pyodide's `js` module) and by a WebSocket (Pyodide maps Python's `socket` onto WebSockets). So a policy is needed.
- **A policy in the page's `<meta>` tag does not apply to a worker started from a URL.** With `connect-src 'self'` on the page, such a worker's `fetch`, WebSocket and `importScripts` all reached the other server.
- A worker started from a `blob:` URL inherits the page's policy. With `default-src 'self'; script-src 'self' 'wasm-unsafe-eval' blob:; worker-src blob:; connect-src 'self'`, Pyodide, numpy, pandas and Weir loaded and ran, and both the `XMLHttpRequest` and the WebSocket were refused (the browser reported `connect-src` violations). `'unsafe-eval'` was not needed. (The prototype's policy also had `'unsafe-inline'` in `script-src`, only because its page script was inline; the real page's script is a file.) One catch: under the policy the blob worker had to load Pyodide with a dynamic `import()`; with a static `import` it failed to start, for a reason I did not track down.
- A policy sent as a response header on the worker's script applies to it directly.

So the design: on a host with headers (Cloudflare Pages), the policy is a response header on every file. On a host without (GitHub Pages), the page carries it in `<meta>` and starts the worker from a blob. Either way the playground's test (§6) runs Python code that tries `XMLHttpRequest`, a socket and `urllib` against another origin and requires all three to fail; a host or browser where the policy doesn't hold fails the test, not silently.

`connect-src 'self'` still lets the worker read the site's own files, which is how pandas arrives in stage 2. The site has nothing private on it.

**Output is text, never markup.** The output pane is filled with `textContent`. A program can print `<img src=x onerror=…>` or a `<script>` tag, and a shared link can carry such a program; the pane must show those characters, not act on them. The page has no code path that puts a program's output, or anything from the URL, into the page as HTML. The test prints a tag from Python and requires that the pane's text contains it and that the pane has no child elements.

**No uploads.** The page has no file input, no drop handler and no paste handler for files. Data is made by the example scripts. A user can still type or paste numbers into the editor; they stay in the tab.

**No server, no storage.** The site is static files. The code a visitor types is not sent anywhere and is not saved (not in `localStorage` either, in phase 3). A shared link carries the program in the URL fragment, which browsers don't send to servers (D11), and the page never runs a program from a link by itself.

**No installs.** `micropip` is not shipped, and the policy would block its downloads anyway.

**Run limits.** Python in a worker can't be interrupted from outside without `SharedArrayBuffer`, which needs response headers GitHub Pages can't send. So Stop, and a 20-second limit, **terminate the worker and start a new one**: about 2.7 s from the cache (§4.2). Output is cut at 200 KB.

**What a hostile shared link could do.** It needs the visitor to press Run. Then it runs in a worker with no network beyond the site's own origin, no DOM, and no cookies or credentials to find, because the site has no logins. What remains is the origin's own storage. On `dodaflop1.github.io` that origin is shared with any other Pages site of the owner's. If one of those ever stores something worth stealing, the playground should move to its own origin first (a custom domain, or Cloudflare Pages). This is the one hosting consequence worth the owner's attention in D2.

### 4.5 What the page says about itself

A line under the output, always visible: the Weir version, "Python reference engine in your browser", and that results match an installed Weir except in the last digits of `log` and `exp` (§4.3). And once, near the editor: nothing typed here leaves this tab; the data is synthetic; this is not investment advice.

## 5. Implementation plan

New files only, until phase 5.

| File | What |
|---|---|
| `docs/conf.py`, `docs/index.md`, `docs/requirements.txt` | Sphinx, MyST-Parser and the theme, pinned. Warnings are errors. |
| `docs/guides/*.md`, `docs/explanation/*.md` | In phases 1–4, a title and an `include` of a README section; in phase 5, the text. |
| `docs/case-studies/*.md` | An index page carrying the README's five case-study paragraphs, and one-line `include`s of the five READMEs. |
| `docs/internals/index.md` | A list of the design docs, which are built in place from `docs/design/`, and an `include` of `CONTRIBUTING.md`. |
| `docs/_ext/weir_reference.py` | The reference generator (§3.3). |
| `docs/_ext/repo_links.py` | Rewrites links that point at repository files outside the site to GitHub URLs at the built commit or tag. The trial build had 85 such links in seven documents (§8.5). |
| `docs/reference/diagnostics/W*.py` | One example per code. |
| `docs/playground/index.html`, `playground.js`, `worker.js` | The page, about 300 lines of JavaScript with no dependencies. |
| `docs/playground/examples/*.py` | The example scripts. |
| `docs/playground/pyodide.lock` | The Pyodide version and the SHA-256 of each file used. |
| `scripts/build_docs.py` | Builds the pure-Python wheel, fetches the pinned Pyodide files and checks their hashes, runs Sphinx, assembles the output directory. One command locally and in CI. |
| `.github/workflows/docs.yml` | Builds the Rust engine and asserts it is the one loaded (§3.4), builds and tests the site, and uploads it as an artifact. From phase 4, deploys the newest release and `/dev/` together (§3.5). §7.1 says which parts run on every pull request. |
| `tests/test_docs.py` | §6. |

Changes to existing files: `tests/test_examples.py`'s block parser learns indented fences and is shared with `tests/test_docs.py`, which holds the all-documents rule and the skip list (phase 2); `CONTRIBUTING.md` gains a "Docs" section; `MANIFEST.in` is checked so the sdist doesn't grow. `README.md` changes only in phase 5. No file under `python/weir/`, `engine/` or `case-studies/` changes before phase 6, and `python/weir/research.py` and `case-studies/bull-flag/` never do.

The build needs network access once, to fetch Pyodide's files (the interpreter from npm or the CDN, numpy and pandas from Pyodide's CDN). CI caches them by the lock file's hash.

## 6. Testing

- **The build:** Sphinx with warnings as errors, on every pull request. A broken internal link or include fails it. External links are checked weekly, not on pull requests.
- **The reference** (§3.3): every code in `EXPLANATIONS` has a page; every page's text equals `explain_error(code)`; every example raises exactly its code; every name in `__all__` has an entry and a group. A test adds a fake code and a fake export and requires the build to fail.
- **Doc examples** (§3.4): every document's script runs on the Python engine and on the Rust engine, and the Rust run fails in CI if `weir.engine()` is not `"rust"`; every `text` block is found in the output; a skip-list entry that matches no block fails; indented fences are found (a test document has one). The number of skipped blocks is printed.
- **Playground examples, natively:** each runs on both engines, checked the same way, and its output is stored as the page's pre-rendered output (D12).
- **Playground, in browsers:** Playwright loads the built site from a local static server in Chromium, Firefox and WebKit. For each example: press Run, compare the output pane with the native output. Numbers are printed to a fixed number of digits so that §4.3's last-bit differences don't fail it; one arithmetic-only example prints a hash and must match native exactly, which the prototype showed it does.
- **The policy:** in each browser, Python code tries `XMLHttpRequest`, a socket and `urllib` against a second local server; all must fail and the server must log no request. The page is checked to have no file input.
- **Plain-text output:** a program that prints an HTML tag shows the tag as text, and the output pane has no child elements (§4.4).
- **Limits:** an infinite loop is stopped at 20 seconds and the next Run works.
- **Budgets:** the test fails if stage 1 exceeds 10 MB or both stages exceed 15 MB compressed, or if the first compile error takes more than 10 s on the CI runner. These catch a Pyodide upgrade that doubles something.
- **The deploy** (phase 4): the assembled artifact has the release's pages at `/` and `main`'s at `/dev/`, each showing its version, and the playground in each loads its own wheel.

Firefox and WebKit are the open risk: the prototype could not try them. Phase 3 is not done until this test passes in all three. After that, Chromium runs on pull requests and the other two weekly and before a release (§7.1).

## 7. Phases

| Phase | What | Needs from the owner |
|---|---|---|
| 1 | The site skeleton, built in CI: tutorial, guides as README includes, case studies, internals, link rewriting. No publishing. | Approval of D1, D3, D5. |
| 2 | Generated reference; diagnostics examples; every page's examples in CI; the tutorial split into chapters. | Approval of D4, D6. |
| 3 | The playground on the Python engine, with its tests in three browsers. Nothing later depends on it; it can be deferred (§7.1). | A yes to question 3; D7–D9. |
| 4 | Publishing to GitHub Pages at `dodaflop1.github.io/weir/`: the newest release and `/dev/`. Can come any time after phase 1. | To switch on Pages and approve the workflow's permissions when it is built (§3.6). |
| 5 | The README cut to the pitch, in its own pull request; the includes become pages. | Review of the README's wording, including the case-study paragraphs (§3.2). |
| 6 | Optional, each on its own: docstrings for the 32 functions; the site's address in error reports; the Rust engine in WebAssembly; an equity chart; a code editor; a directory per release (§3.5). | Per item. |

The recommended order is 1, 2, 4, then 5, with 3 when the site has shown it is used.

### 7.1 What this costs to keep running

Weir has one maintainer. Each part below is a standing cost, not a one-time one. None of the CI times is measured; the prototype measured the playground, not the workflow.

| Part | The standing cost | How it is kept small |
|---|---|---|
| The site build | A Sphinx build with warnings as errors on every pull request: a reworded heading in the README can break an `include` that cuts at that heading. Three pinned packages to upgrade. | The failure names the heading. The pins move only when something is needed. |
| Examples on both engines | Every document's script, twice, on every pull request, plus an engine build in the docs workflow (cargo, cached). Any pull request that changes an operator's output can fail a `text` block somewhere. | That failure is the point: it is a stale example caught. The run is one job on Linux, not the test matrix's three systems. |
| Diagnostic examples | 44 small files to write once, most of them liftable from `tests/test_compiler.py`. After that, one new file with each new code, in the same pull request. | The allow-list lets them arrive a family at a time. |
| The playground's browser test | Playwright with three browsers is the heaviest job here, and browser tests fail for reasons that are nobody's bug. | **Chromium only on pull requests, and only when `docs/playground/` or `python/weir/` changed. Firefox and WebKit weekly and before a release.** |
| The Pyodide pin | A version and a hash per file. Pyodide moves: 314.0.8 is current and 315.0.0 alphas are already published. An upgrade changes the Python version, numpy and pandas together, and can move the size budget and the last bits of `log` and `exp`. | Don't follow releases. Upgrade for a security fix, or when Weir's minimum Python passes the pinned one; the budgets in §6 say what changed. |
| Publishing | A deploy that can fail, and a public page that can be wrong. | Two trees, rebuilt whole each time: there is no state to repair (§3.5). |
| Versioned docs, if added | A branch of built pages that only grows, and old versions that can never be rebuilt identically. | Deferred (D13). |

**What to defer, in this order:** a directory per release (D13); Firefox and WebKit on every pull request; everything in phase 6; and the playground itself, until the site has been public long enough to show that people read it. Phases 1, 2 and 4 alone give the tutorial, the searchable reference and tested examples, which is most of the goal, with the first three rows of the table as their whole cost.

## 8. The prototype (not committed, not published)

Built in a scratch directory outside the repository, served only on localhost.

### 8.1 What it was

- The pure-Python wheel: `WEIR_BUILD_ENGINE=0 pip wheel . --no-deps` on a copy of the tree (252 KB, 27 files).
- Pyodide 314.0.8's interpreter and standard library from the `pyodide` npm package; numpy 2.4.6, pandas 3.0.2 and pandas' three dependencies from Pyodide's CDN, SHA-256 checked against `pyodide-lock.json`.
- `weir_engine.wasm` from `cargo build -p weir-capi --release --target wasm32-unknown-unknown` (553 KB).
- A page with a text area and a Run button; a module worker that loads Pyodide, numpy and the wheel, runs the compile-error example and a signal example, then loads pandas and runs a strategy example, and posts a timestamp at each step. `?engine=wasm` adds the JavaScript bridge and swaps `engine_rust.RustProgram` for the bridge class.
- A small Node static server that sends Brotli (quality 11), counts bytes sent, and can pace its output to a link speed.
- A Playwright script that opens the page in a new browser context per run and reads the timestamps.

### 8.2 Results

§4.2 (size and time), §4.3 (speed and bits) and §4.4 (the policy) are the results. In short: 13.3 MB compressed for everything, 8.6 MB to the first compile error; 2.7 s to the first compile error and 5.0 s to the first strategy backtest with no network, 9.5 s and 15.5 s at 10 Mbit/s; the two engines indistinguishable in load time; Chromium 158 only.

### 8.3 What it did not cover

- Firefox, Safari, any phone.
- A real network: the link speeds were paced by the local server, with no latency or loss.
- Panels, portfolios, snapshots and sweeps on the bridged Rust engine; the Emscripten side-module route.
- A trimmed Pyodide build.

### 8.4 Things found on the way

- Signals need only numpy. Strategies need pandas (`orders.py` imports it to shape a `Result`), which is why the load has two stages.
- The first timing run was wrong by 30 seconds because the server compressed each file on first request. The numbers in §4.2 are from runs after the compressed files were cached in the server.
- Example data must be built from integers if its bits are to match native (§4.3).

### 8.5 The generator trial

Sphinx 9.2.0, MyST-Parser 5.2.0 and pydata-sphinx-theme 0.25.0 in a scratch virtual environment. Seven pages, each an `include`: `docs/getting-started.md`, `docs/rust.md`, the README's Benchmarks section and its Many-instruments section (cut by `start-after` and `end-before` on the headings), the bull-flag and TradingView case-study READMEs, and design 0017. No source file was changed. The build took 1.5 s and produced 5.2 MB. Tables and code blocks rendered. It gave 89 warnings: 85 are relative links to repository files or anchors that the site doesn't contain (what `repo_links.py` in §5 is for) and 4 are heading levels inside the included README sections (a section that starts at `###` under a page title), which the including page fixes with a heading offset. The trial included design 0017 from a second page only because its source directory was a scratch one; in the real layout the design docs are already in the source directory and are built once, in place (D5).

## 9. Out of scope

- Changing the README in this PR, or any README wording without the owner's review (phase 5).
- Any change to `python/weir/research.py` or `case-studies/bull-flag/`.
- Real market data in the playground, uploads, accounts, saved programs, analytics.
- A hosted backtest service, or anything that runs a visitor's code on a server.
- Translations.
- API documentation for the Rust crate (docs.rs has it) and the C header.
- A blog, a changelog page (the GitHub releases are the changelog), and a custom visual design beyond the theme's settings.
- Printing the site's address in error reports: it touches `diagnostics.py` and is listed in phase 6.

## 10. Phase 1 as built (LUC-126)

The site skeleton, built and tested in CI, not published. D1, D3 and D5 as approved: Sphinx 9.2.0, MyST-Parser 5.2.0 and pydata-sphinx-theme 0.25.0, pinned in `docs/requirements.txt`; the README is shown by sections and not changed; the case studies are included where they are, unchanged. Choices the design left open:

**1. README sections are shown by a small directive, not by MyST's `include`.** `{readme-section} <heading>` (in `docs/_ext/repo_links.py`) shows the README from that heading to the next heading at its level, or to the heading named by `:end-before:`, and moves the headings so the first one is the page's title (`:heading-level:` sets another level). Three reasons: `include`'s `start-after`/`end-before` cut at a text marker and leave the section's own heading out, and its `heading-offset` can only move headings down, which is what produced the trial's heading-level warnings (§8.5); a heading is named by its text, so a reworded or removed README heading fails the build with `README.md has 0 headings '<heading>', not 1`, as §7.1 asks; and the pages' cuts can be read by a test. `tests/test_docs.py` checks that the cuts tile the README: every line is on exactly one page, so no text appears twice and none is lost. Whole files (the five case-study READMEs, `CONTRIBUTING.md`) use MyST's `include`.

**2. Where each README part is, until phase 5.** One page per README `##` section, not §3.1's finer split: a `###` part can't be lifted out of its section without leaving the rest of it in two pieces, and the split is phase 5's job, when the text moves.

| Site | README parts |
|---|---|
| Home | the opening and "See it in 30 seconds" up to the case studies; "Why I built this"; "The problem"; "License" |
| Tutorial | `docs/getting-started.md`, built in place, one page (the split into chapters is phase 2) |
| Guides | Installation (with Command line); Timestamps and calendar rules (with Higher timeframes); Recursive state: `scan`; Many instruments (with Portfolios); Strategies; Research; Running a signal from Rust; and `docs/rust.md`, built in place |
| Explanation | What a mistake looks like; Guarantees; How it works; Where Weir sits; Limitations and roadmap |
| Reference | API (with Input data); Benchmarks. The generated reference arrives in phase 2 |
| Case studies | an index with the README's five case-study paragraphs; one page per case study, its README included whole |
| Internals | `CONTRIBUTING.md`, included; the design documents, built in place from `docs/design/` (a new one appears by itself) |

**3. Links.** Every file the site shows (the README's sections, the included READMEs and `CONTRIBUTING.md`) and every page built in place has its links rewritten as it is read: Sphinx's `source-read` event for pages, the `include-read` event for included files, and directly in `{readme-section}`. A link to a shown file goes to the page that shows it, and to a heading in it, to that heading on whichever page holds it: each heading of a shown file gets a label `repo:<path>:<GitHub slug>` and links become references to it, which Sphinx resolves across pages. The slug is GitHub's: worked out from the heading as rendered (a link's text, a code span's contents, no emphasis markers or HTML), and a repeated heading numbered `-1`, `-2`, … through the whole file, the README included, whichever page each part is on. So `README.md#benchmarks` from the tutorial, and `#time-windows` inside the README, land on the right guide page. A link to another page under `docs/`, or an image there, stays on the site; any other file under `docs/` (such as `docs/_ext/repo_links.py`) goes to GitHub like the rest of the repository, rather than becoming a download. Anything else in the repository becomes a GitHub URL (`blob`, `tree`, or `raw` for an image) at the commit built: `$WEIR_DOCS_REF`, which the workflow sets to the pull request's head commit (not its merge commit, which GitHub drops), else the checkout's `HEAD`. A link to a file that doesn't exist is left as written, so the build fails on it. Text in code blocks and code spans is never touched. Only a directive that opens a block counts as one: an `{include}` or `{readme-section}` shown as an example inside another block is neither a page's cut nor a shown file. The README's `<img>` charts are turned into Sphinx images by MyST's `html_image` extension, so the site serves its own copies. Heading anchors use GitHub's spelling (`myst_heading_slug_func = "github"`), so the links between design docs work unchanged. One known cost: the label lines added before headings shift the line numbers in Sphinx's warnings for included files by one per heading above the line.

**4. No `scripts/build_docs.py` yet.** Phase 1's build is one command, `python -m sphinx -W --keep-going -b html docs docs/_build/html`, in CONTRIBUTING's new "Docs" section and in the workflow. The script arrives with the playground (phase 3), when there is a wheel and Pyodide's files to assemble.

**5. CI.** `.github/workflows/docs.yml`: one `ubuntu-latest` job on every pull request and every push to `main`. It installs the three pinned packages under `docs/constraints.txt`, which pins everything they install (from `pip freeze` in a fresh Python 3.13 venv), so an upstream release of docutils, Pygments or a Sphinx plugin can't break the warnings-as-errors build with no change in the repository (pip's cache keyed on both files), runs `tests/test_docs.py`, builds with warnings as errors, and uploads the site as the `docs-site` artifact (kept 14 days). It builds no Rust engine: running the pages' examples on both engines is phase 2 (D6). It is **not** a required check; adding it to the ruleset is the owner's call. Locally the build takes about 7 seconds and the site is about 9 MB (57 pages; the design documents are 3.6 MB of it).

**6. Small things.** Design 0033's Pine Script blocks are highlighted as plain text (`conf.py` maps the `pine` lexer to Pygments' text lexer) rather than silencing the warning for every unknown language. The page title shows the version read from `python/weir/__init__.py`; the release/`/dev/` labels and the switcher wait for publishing (phase 4, D13). Page sources are not copied into the site.

**Tests** (`tests/test_docs.py`): the fence, heading and slug rules; cutting a section, `end-before`, moving headings, and the errors that name a missing heading; every kind of link target, and that code blocks keep their text; rendered-heading slugs and the numbering of repeated headings, in a whole file and in a README part; directive examples inside blocks ignored; the README tiled exactly once by the real pages; included files exist; every line of both requirement files pinned, and the two agree. When Sphinx is installed (the docs workflow), a small site is built in a temporary directory to check the directive, the cross-page links and repeated headings inside Sphinx, and that a reworded heading fails the build and names it. The main test workflow, which doesn't install Sphinx, runs all but those two.

**Not changed:** `README.md`, anything under `python/weir/`, `engine/` or `case-studies/`.

## 11. Phase 2 as built (LUC-146)

The generated reference, the diagnostics examples, every page's examples in CI on both engines, and the tutorial in chapters. D4 and D6 as approved. Since the design was written the package has grown: **106 diagnostic codes** (not 44; 46 of them `W09` warnings) and **155 exports** (not 112). The owner approved five answers to questions the design left open (18 Dec 2026):

1. **The tutorial stays one file.** `docs/getting-started.md` is unchanged; the site shows it as six pages under `docs/tutorial/`: an index (the guide's title and introduction) and five chapters, each a `{file-section}` of the guide: Install and first signal (ch. 1–4), Live (ch. 5), A lookahead bug (ch. 6), From a signal to a strategy (ch. 7–8), Many instruments (ch. 9–10). `{file-section}` is phase 1's `{readme-section}` for any file (`:file:`), with `:to-end:` for the last part. The guide is excluded from the build as a page of its own. The README's links to the guide and its chapters land on the chapter pages; on GitHub nothing changes; `tests/test_examples.py` still runs the guide as one script, and `tests/test_docs.py` checks that every line of it is on exactly one page.
2. **The site is built with Sphinx's `dirhtml` builder**, so D14's addresses are the real ones: `/reference/diagnostics/W0101/` and `/reference/operators/#ema`. Nothing was published, so nothing moved.
3. **Every code has an example**, `docs/reference/diagnostics/<code>.py`: 102 files when phase 2 merged, and 104 with the futures codes of design 0038 phase 2 (`W0242`, `W0967`), added after it. The three codes whose explanation begins "No longer raised" (`W0502`–`W0504`) are retired and need none. One live code has none, with its reason in `NO_EXAMPLE`: `W0920`, because no `weir.ta` definition has been found wrong yet, so nothing can produce it.
4. **A setup prelude per document**, in `tests/test_docs.py`'s `PRELUDE`: seeded synthetic data under the names a document's blocks assume are the reader's (`df`, `bars`, `payments`, `df_long`, `prices`, `returns`, …). 11 of the README's 22 blocks stay in `SKIP`, each with its reason: fragments, sketches with elided values (`open=...`), live feeds, and a 2,000-setting sweep.
5. **The costs-over-time case study has a page**, `docs/case-studies/costs-over-time.md`, its README included unchanged.

**The generator** (`docs/_ext/weir_reference.py`) writes its pages into the source tree when the build starts (`builder-inited`); `.gitignore` lists them. A file is rewritten only when its text changed.

- **Diagnostics:** an index (code and first line, by family) and one page per code: the explanation's first line as the title, its body as Markdown (the same string `weir explain` prints), then the example and the report it produced. The example runs in the build's process under its own name, so the report's location reads `--> W0101.py:7:12`. It must raise `WeirError` with exactly its code, or warn with it; another code, another exception or nothing fails the build. A warning raised from inside `weir` rather than at the user's line is shown without a location. `python docs/_ext/weir_reference.py [codes]` runs examples and prints their reports.
- **Operators:** 19 groups in `GROUPS`. Each entry is the name, its kind, its signature (`inspect.signature`, annotations as written, one parameter per line past 88 characters) and its own docstring, or "Not documented yet". A class's inherited docstring doesn't count. Docstrings are reStructuredText-flavoured, so they are converted conservatively: ``` ``x`` ``` and `` :role:`x` `` become code spans, an underlined section title becomes a bold line, and `*`, `|`, `<` and a leading `#` outside code are escaped (a `* ` bullet stays a bullet). The anchor of an entry is a raw `<span id="name">`, case-sensitive, so `timeframe` and `Timeframe` each keep their own; a group title whose anchor equals a name fails the build. An export in no group, in two, or a grouped name that isn't exported fails the build.
- **Command line:** `build_parser()`'s help, as `weir` and at 88 columns, for the command and each subcommand.

**Examples in CI** (`tests/test_docs.py`). The documents are every page under `docs/` except `docs/design/` and the generated pages, plus every file the site shows (the README, `CONTRIBUTING.md`, the case-study READMEs, the guide). A document's script is its prelude, then its python blocks in order, minus `SKIP`, and minus `NEEDS` (blocks that need an optional package) when the package is missing. A `text` block is checked when it is the next block after a python block that ran, in the same section; a heading between them means it shows something else (the README's error reports, under their own headings, are not outputs of the block before them). Each python block prints a marker before it runs, and a text block's lines are looked for only in what its own block printed, between its marker and the next. The block parser (shared with `tests/test_examples.py`) now finds indented fences and removes the indent, and a longer fence holds shorter ones; the README's two indented blocks are found. Running the scripts takes about 15 seconds, so it happens only with `WEIR_DOC_EXAMPLES=1`; the lists are checked against the documents in every run of the suite. Each script runs with `WEIR_ENGINE=python` and with `WEIR_REQUIRE_RUST=1`, whose script begins by asserting `weir.engine() == "rust"`; without the library the Rust run is skipped, except in CI, where it fails. The diagnostic examples run on both engines too, the Rust run under `WEIR_REQUIRE_RUST=1` (the runner refuses to start on another engine), and their reports must be identical.

**CI.** `docs.yml` gains a second job, **"Doc examples (both engines)"**, on Linux: it builds the engine, asserts it loaded, installs `exchange_calendars`, and runs those tests. Like the site job, it is **not a required check**. The site job's build uses `dirhtml`, and imports the package to generate the reference, so numpy and pandas join `docs/requirements.txt` and `docs/constraints.txt`, pinned like the rest, and the site job runs it on the Python engine (it builds no Rust).

**Found on the way, not changed here** (they touch `python/weir/`): the explanations of `W0220` and `W0221` suggest `@signal(restated="allow")`, which `signal()` doesn't accept (only `@strategy`, `@portfolio` and `Signal(...)` do); `W0221` and `W0501` reports have no source location, and the costs errors (`W0245`, `W0247`) point at the strategy's `open` input rather than the `Costs(...)` call.

**Not changed:** `README.md`, `docs/getting-started.md`, anything under `python/weir/`, `engine/` or `case-studies/`.

## 12. Phase 4 as built

Publishing on GitHub Pages at `https://dodaflop1.github.io/weir/`, as D2 and D13 approved. Pages already served one thing when this was built: the lookahead replay demo, at `/weir/lookahead-replay/`, from `pages.yml`. A deploy replaces the whole site (§3.5), so a second deploying workflow would have deleted the demo, and the demo's would have deleted the docs.

**1. One workflow deploys, and always the whole site.** `pages.yml` was rewritten in place. `docs.yml` doesn't deploy (§3.6 had expected it to). `scripts/build_site.py` (§5 called it `build_docs.py`) builds every part into one directory:

| Address | What | From |
|---|---|---|
| `/weir/` | the newest release's docs | its tag |
| `/weir/dev/` | `main`'s docs, with a banner | the commit pushed |
| `/weir/lookahead-replay/` | the demo, copied unchanged | `case-studies/lookahead-replay/site/` on `main` |
| `/weir/404.html` | the page for a missing address | `docs/_publish/404.html` |

**2. The newest release is the highest `vX.Y.Z` tag that PyPI has** and hasn't yanked. A tag is pushed before its upload is approved, and a failed release leaves a tag with no package; the front page must describe what `pip install weir-signals` gives. If PyPI can't be read, or no tag qualifies, the build fails; it never guesses a version.

**3. A release is built from its tag, which needs nothing new in it.** The tag is checked out beside `main`, and its own docs, extension and package are built, in its own environment if its pinned tools differ from `main`'s. `docs/_publish/conf.py` runs the tag's `conf.py` and then adds what publishing needs: the site's address, the version label and the link to the other version. The oldest release built this way is 0.8.1.

**4. When it runs.** On a push to `main` that changes the docs, the package, the case studies or the release fixtures, and by hand. Not on the tag: the `github-pages` environment by default accepts deploys from the default branch only, and PyPI doesn't have the release yet. The fixtures pull request that follows every release (CONTRIBUTING, "Each release", step 6) moves the site to it.

**5. A failure leaves the site as it was.** The build and the deploy are two jobs. The build job, which runs the release tag's code, can only read the repository, and its checkout keeps no token; the deploy job has `pages: write` and `id-token: write`, checks out nothing, and starts only if the build job succeeded. Before the build job succeeds, the script checks the assembled site: the demo byte for byte; every link and anchor inside the site; nothing loaded from another host; every page labelled with its version. `docs.yml` runs the same script on pull requests, so a change that would break publishing fails there first.

**6. Search engines.** Every page names the release's address as the one to list (`rel="canonical"`), the `/dev/` pages too. A page only `/dev/` has is marked `noindex` until a release has it.

**7. Images.** The case study's chart, which §10's links pointed at GitHub, is copied into the site. The README's build badge is left out: it describes `main` at the moment of the visit, on pages that describe a release.

**8. The demo is linked from the home page.** `/weir/` used to redirect to it. Both versions' home pages link to it after the opening, added at build time, since a tag's home page may not; the check requires the link.

**Tests** (`tests/test_build_site.py`, no Sphinx needed): the assembled site holds the demo byte for byte, a site without it or with a changed file is refused, no other workflow can deploy, and the permissions are exactly the three above.
