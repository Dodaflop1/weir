# Design: `weir lint`, a lookahead linter for pandas research (LUC-91)

Status: **Approved (owner, 11 Dec 2026)**, with every recommended answer to §10's questions accepted. Phases 1 and 2 are built (§11 and §12); phase 3 is not. §13 and §14 measure each rule. **Awaiting the owner's yes:** only L0101 and L0105 give warnings, and the other six rules give notes (§14). The measurements in §7 come from a throwaway prototype run on public notebooks and scripts. Neither the prototype nor any of that code is committed; the corpus is described by link.

## 1. Problem

Most people who could use Weir already have their research in pandas: a notebook that builds features, a z-score, a backtest loop. The lookahead mistakes that Weir's compiler rejects inside a signal are common in that code, and nothing checks for them there:

- `shift(-1)`: the next row's value used as if it were known now (W0101 in Weir);
- `(x - x.mean()) / x.std()`: a statistic over the whole sample, future included (W0102);
- `bfill()`: the next valid value copied backwards (W0103);
- `rolling(n, center=True)`: a window that reaches n/2 rows ahead (W0104);
- a `resample` aggregate joined back onto finer rows at a label that isn't the time the value is known (the 00:00 bug of 0018 §1);
- `merge_asof(direction="forward")`: each row joined to a later one;
- a scaler or model fitted on the whole dataset before it is split into training and test sets;
- `date.shift(-1) != date`: the next row's date used to find a session's last bar (W0105), a special case of `shift(-1)` that gets its own code because Weir gives it its own error.

These are the issue's seven patterns plus the eighth, and each has one code (§3).

W0102's own explanation already calls the full-sample mean "one of the most common hidden lookahead bugs in pandas research code". **Goal:** `weir lint file.py` (or `.ipynb`), a static check of the Python syntax tree that finds these patterns in existing pandas code, explains each finding in the words Weir's compiler uses for the same mistake, and shows the Weir equivalent where there is one. It gives people Weir's main benefit before they port anything, and shows them where Weir would have caught it.

### 1.1 What it can't do

**`weir lint` finds common patterns written in common ways. It can't show that code is free of lookahead, and a clean run doesn't mean that.** It reads the syntax tree only, so it can't see:

- **values:** `shift(k)` with `k = -1` set three cells earlier, or a window length read from a file;
- **data:** whether a timestamp is a bar's start or end, whether a vendor restated history, whether a universe was chosen from today's index members;
- **intent:** whether a forward return is a label (fine) or a feature (lookahead), or whether a full-sample z-score only feeds a chart;
- **other code:** functions imported from other files or libraries, and cells that don't parse;
- **mistakes outside the list:** a model fitted on the whole history and then used as a feature, a two-sided filter, a smoothed (rather than filtered) state estimate, an evaluation on the training data. §7.4 lists the ones the prototype's corpus contained; none is flagged.

The prototype found 60% of the lookahead instances of these patterns in its corpus as first written, and 43% on files held out from its tuning (§7). The output says so on every run (§4.2). Porting the signal to Weir is the check without these gaps for what it covers: the compiler rejects every future read inside a signal, however it is spelled.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | Codes | **A separate family, `L01xx`, numbered after the W twin where one exists.** L0101 (`shift(-k)`), L0102 (full-sample statistic), L0103 (back-fill), L0104 (centred window) and L0105 (the next row's date) mirror W0101–W0105, with the same message text. Patterns that only exist in pandas start at **L0151**: L0151 (`resample` joined back), L0152 (`merge_asof` forward), L0153 (fitted before the split). The gap from 0106 to 0150 is kept free so that a future W01xx always has an L twin with the same number, and lint-only codes never take a number a W code might need. `weir explain L0101` gives the pandas form, how to fix it in pandas and the Weir equivalent, and points to W0101. **`L0100` is reserved and is never a finding:** `weir explain L0100` prints what the linter can't do (§1.1), and every run's summary points to it. | (a) **Reuse W0101–W0104.** A W code is a certain finding about a compiled graph; an L code is a heuristic about source text, with a measured false-positive rate (§7). One code for both makes a CI log, a suppression comment and `weir explain` ambiguous, and the three pandas-only patterns would still need new numbers in the W space, which other designs are extending at the same time. (b) **Unrelated numbering** (`L001`…): loses the visible link between L0101 and W0101. |
| D2 | Static or runtime | **Static only: Python's `ast`, plus `tokenize` for suppression comments.** The file is never imported or run, unlike `weir check`, so it is safe on a notebook downloaded from anywhere, needs no data, no pandas and no kernel, and took under a second for the 65-file corpus (§7). | (a) **A runtime mode** that runs the notebook with pandas patched to record negative shifts, full-sample reductions and so on: it sees values and data, but it runs untrusted code, needs the data and the environment, and is as slow as the notebook. (b) **A prefix test** (rerun on truncated data and compare outputs, the test Weir's own suite uses, 0018 §6): the one check that catches any lookahead, whatever its spelling. It needs a callable research function and its data, which most notebooks don't have. Both are better as a later, separate design (§9). |
| D3 | False positives | **Two severities, and suppression in the source.** A finding is a `warning` and fails the run (exit 1). A negative shift shaped like a forward return (`x.shift(-k) / x - 1`, `x.pct_change(k).shift(-k)`, `x.diff().shift(-k)`), or stored under a label-like name (`fwd`, `forward`, `future`, `target`, `label`, `y`, `outcome`, `lead`…), is a **`note[L0101]`** that doesn't fail the run: "a forward return; fine as a label or for evaluation, a lookahead if it reaches a feature or a signal". Every message ends with how to silence it if it is intended. Silencing: `# weir: ignore[L0102]` on the flagged line (or any line of the flagged statement); `# weir: ignore-file[L0102]` in a file's first lines or a notebook's first code cell; `--ignore`/`--select` on the command line; `[tool.weir.lint]` in `pyproject.toml` (read with `tomllib`, standard since Python 3.11, Weir's minimum). No attempt to infer "only plotted" or "only a teaching example". | (a) **Guess intent** (drop a z-score that only reaches `plot()`): needs dataflow to every use, and a chart that suggests a trading rule is worth flagging. (b) **`# noqa: L0101`:** shared with flake8 and Ruff, which report codes they don't know, so the two tools would argue over the same comment. (c) **Everything at one severity:** labels were 8 of the 14 negative shifts the prototype found (§7), every one of them correct to write. |
| D4 | Notebooks | **Read `.ipynb` as JSON with the standard library; check code cells only; parse each cell on its own.** IPython magics (`%…`, `!…`, `?`) are blanked so line numbers stay right. A cell that doesn't parse is retried once with Python 2 `print` statements rewritten (62 of the corpus's 1,027 cells needed this, all in the Quantopian lectures), and otherwise reported as `note: cell N not checked` without hiding the rest of the notebook. Cells are read in file order; dataflow rules (L0151, L0153) follow names across cells in that order. Locations print as `path.ipynb:cell N:line:col`, with N the 1-based position among the notebook's code cells. | (a) **Depend on `nbformat`:** a new dependency for reading a JSON list. (b) **Parse the notebook as one module:** one broken cell (3 cells and one script in the corpus didn't parse, one of them holding a real back-fill) would hide every finding. (c) **Execution order** (`execution_count`): many published notebooks have none, and out-of-order execution is a different bug. |
| D5 | Output | **Text by default, SARIF 2.1.0 for CI** (`--format sarif`). The text output follows `diagnostics.render`: header, location, the source line underlined with carets and a label, `help` lines, then the Weir equivalent (§4.2). SARIF is plain JSON, written with `json` from the standard library, and is read by GitHub code scanning (`upload-sarif`), Azure DevOps and other tools that accept the OASIS standard. For a notebook, SARIF reports a line only, with no columns (§4.3); the cell, line and column are in the message. | (a) **GitHub workflow commands** (`::warning file=…`): GitHub only, and nothing else reads them. (b) **JUnit XML:** a test-result format; a finding isn't a test. (c) **Our own JSON:** no CI tool reads it; SARIF carries the same fields. |
| D6 | Where it lives | **A `lint` subcommand of the existing `weir` entry point, and a new module `weir/lint.py` that imports only the standard library** (`ast`, `tokenize`, `json`, `re`, `tomllib`). No new dependency, no pandas. The L explanations live in `weir/lint.py`, and `weir explain` looks in both tables, so the build doesn't edit `diagnostics.py`. A Python API (`weir.lint.lint_paths`, `lint_source`) serves the tests and anyone who wants findings as objects. | (a) **A separate package** (`weir-lint`): a second release to keep in step with the W wording. (b) **A Ruff or flake8 plugin:** Ruff has no Python plugin API, and a flake8 plugin is a dependency on flake8 and can't read notebooks. (c) **Put it in `weir check`:** `check` imports and runs the file, which `lint` must never do (D2). |
| D7 | Weir equivalents | **Each help ends with the Weir form when one exists, and says so when none does**: `lag(x, k)`, `weir.labels.fwd_return(open, h, skip=1)` for forward-return labels (design 0030; it arrives with 0030), `zscore(x, n)`, `expanding_mean(x)` and `expanding_std(x)`, `ffill(x)`, `fillna(x, value)`, `rolling_mean(x, n)`, `session_close(t, …)`, `timeframe(…)` (0018), and `weir.sweep(…).walk_forward(…)` (0017) for choosing parameters out of sample. A test checks each one, so a help line can't name a function that has been renamed: the signal operators (`lag`, `zscore`, `expanding_mean`, `ffill`, `rolling_mean`, `session_close`, `timeframe`…) are compiled inside a signal, and the functions that can't be (`weir.labels.fwd_return`, a label inside a `@weir.training_set` once 0030 is built, and `SweepResult.walk_forward`) are imported and their signatures checked against the help's arguments. | Generated ports (rewrite the notebook as a Weir signal): a translator, not a linter, and wrong translations would carry Weir's name. |
| D8 | Measured precision | **Report two precisions and recall, and gate the build on the first.** *Correct:* the flagged code does what the message says (reads a later row, a full-sample statistic, data the model shouldn't have seen). *Actionable:* the result also reaches a feature, a signal, a fitted model or an evaluation, rather than a label, a chart or a teaching example. The prototype, as first specified, scored 16 of 17 correct and 9 of 17 actionable, and found 9 of the 15 actionable instances (§7.2). After tuning on corpus A, on the held-out corpus B: 6 of 6 correct, 3 of 6 actionable, 3 of 7 found. **Gate for phase 1:** on a fresh corpus C, the lower end of the 95% Clopper–Pearson interval of correct precision is at least 80%, over **at least 40 warnings**, with every rule's fixtures passing. Corpus C is a list of public files fixed before the run, in an order fixed before the run, at least 30 files long; files are linted in that order until 40 warnings have been reported (if the list runs out first, it is extended the same way and the extension recorded). At 40 warnings the gate means at least 38 correct (lower bound 83%; 37 of 40 gives 80% and fails). Actionable precision and recall are measured and printed in the README, not gated. | (a) **Gate on actionable precision:** raising it means dropping correct findings whose use the syntax tree can't see (D3a). (b) **A plain percentage on a fixed number of files:** the prototype's corpora gave 6 to 17 warnings, so on 30 files one finding would decide a 90% gate, and 7 of 7 has an interval of 59–100% (§7.2). |
| D9 | pandas and its look-alikes | **Match by method and keyword names, without type inference.** The same rules then cover polars where the names match (`shift(-1)`, `rolling_mean(…, center=True)`, `fill_null(strategy="backward")`): 9 of the prototype's 21 findings in corpus A were polars expressions (the third edition of *Machine Learning for Algorithmic Trading* is written in polars). | Infer that `x` is a pandas object: needs the imports, the data and the libraries' types, and buys little: every shift, statistic and fill the prototype flagged was on a pandas or polars object. |

## 3. The patterns

Each code's message and `help` reuse the W twin's wording (`expr.py`, `diagnostics.py`), with "rows" for "ticks". "Matched" lists what the build recognises, including the forms the prototype missed (§7.3). "Measured" is the prototype's count on corpora A and B together (§7).

| Code | Twin | Message | Matched | Not matched | Weir equivalent | Measured |
|---|---|---|---|---|---|---|
| **L0101** | W0101 | lookahead bias: this reads data from the future | `.shift(k)`, `.diff(k)`, `.pct_change(k)` where `k` (positional, `periods=` in pandas or `n=` in polars) is a negative literal or written with a unary minus (`-h`, `-(h + 1)`). Forward-return shapes and label names are notes (D3). | A variable that holds a negative number; `np.roll(x, -1)`; `x.iloc[i + 1]` inside a loop; `x[1:]` aligned with `x[:-1]`. | `lag(x, k)`; for labels, `weir.labels.fwd_return(open, h, skip=1)` in a `@weir.training_set` (design 0030, arrives with it) | 7 warnings and 7 notes |
| **L0102** | W0102 | lookahead bias: `.mean()` summarises the whole history, including the future (with the statistic found: `.std()`, `.min()`…) | `(x - x.mean()) / x.std()`, with `np.mean`/`np.std`, `median`, and the method chain `x.sub(x.mean()).div(x.std())`; `(x - x.min()) / (x.max() - x.min())`; `fillna(x.mean())`; a comparison of a column with a full-sample statistic of the same frame; a full-sample statistic per instrument (`df.groupby("ticker")["ret"].transform(lambda x: (x - x.mean()) / x.std())`, and corpus B's per-ticker `fillna(x.mean())`); `scipy.stats.zscore(x)`; scikit-learn's `scale`, `minmax_scale`, `robust_scale` and `maxabs_scale` on whole columns. | Reductions with `axis=1`, or inside a `groupby` on a date (cross-sectional, so causal), recognised from syntax alone: a key or `level=` that is a string named like `date`, `time`, `timestamp`, `day`, `period` or `month`; a `pd.Grouper(freq=…)`; a `.dt.date`/`.index.date` key; or `df.index` when the frame was indexed by such a column with `set_index` in the file. Any other key, including an instrument (`groupby("ticker")`), stays flagged: a full-sample statistic per instrument still reads that instrument's future; `.rolling()`, `.expanding()` and `.ewm()` receivers, including a name bound to one; statistics inside `print`, f-strings, `assert` and plotting calls. | `zscore(x, n)`; `(x - expanding_mean(x)) / expanding_std(x)`; `rolling_mean(x, n)` | 9 warnings |
| **L0103** | W0103 | lookahead bias: back-fill copies future values into the past | `.bfill()`, `.backfill()`, `fillna(method="bfill")`, `reindex`/`asfreq`/`resample` with `method="bfill"`, `"backfill"` or `"nearest"`; `interpolate(…)` with any method that reads the value after the gap (every method except `"pad"`/`"ffill"`), with its own message: "lookahead bias: interpolation fills a gap with a value from after it"; polars `fill_null(strategy="backward")` and `interpolate()`. | `interpolate(method="pad")` and `method="ffill"` (causal); interpolation written by hand; a vendor's back-filled data. | `ffill(x)`; `fillna(x, value)` | 2 warnings |
| **L0104** | W0104 | lookahead bias: centred window uses future rows | `.rolling(…, center=True)`; polars `rolling_*(…, center=True)`. | Two-sided filters (`scipy.signal.filtfilt`, `savgol_filter`, `gaussian_filter1d`): candidates for phase 3. | `rolling_mean(x, n)` and the other `rolling_*` (windows end at the current tick) | none in the corpus (4 explicit `center=False`) |
| **L0105** | W0105 | lookahead bias: this reads the next row's timestamp | A negative shift (as L0101) whose receiver is a date or time: `.dt.date`, `.dt.normalize()`, `.index.date`, `.dt.day`, or a column named like `date`, `time`, `day` or `session`. Takes the place of L0101 for that call. | A date computed in another file. | `session_close(t, "16:00", tz, bar="1h")`; `session_open(t, "09:30", tz)` | none in the corpus |
| **L0151** | (0018) | lookahead bias: a resampled value is joined back at its bin's label, before the bin has closed | A `resample(…)` aggregate that reaches the finer rows (`reindex`, `asfreq`, `join`, `merge`, `ffill`, `fillna(method="ffill")`, assignment into another frame) in the same statement or through a name, with no positive `shift` in between and without `label="right", closed="left"`. The help says which label the bins carry (below). | A join in another file; a resample whose bins are relabelled by hand. | `timeframe(…)` (0018) | none in the corpus (9 resamples, none joined back) |
| **L0152** | none | lookahead bias: `merge_asof(direction="forward")` joins each row to a later one | `pd.merge_asof(…, direction="forward")` and `direction="nearest"` (nearest can be the later row). | A forward join written with `searchsorted` or `reindex(method="bfill")` (the latter is L0103). | None: a Weir input is a column on the signal's own rows. Join backward in pandas, stamped at the time each value was published, before passing it in. | none in the corpus |
| **L0153** | none | lookahead bias: fitted on data that includes the test period | (a) A transformer fitted on X (`StandardScaler`, `MinMaxScaler`, `RobustScaler`, `PCA`, the imputers, any `.fit_transform(X)`, scikit-learn's scale functions) whose output, followed through assignments, `pd.DataFrame(…)`/`pd.Series(…)`, `.values`, `.apply(f)` and calls to functions defined in the same file, is later split into training and test sets (`train_test_split`, row slices, `.head`/`.tail`, date slices such as `X[:"2018"]` and `X["2019"]`, assigned to names like `train`, `test`, `valid`, `oos`, `holdout`). (b) Any object `.fit(X)` on data not named as training data, then `.transform` or `.predict` on test data. | A split done in another file; a model fitted on the whole history and used as a feature with no split at all (§7.4); `train_test_split` with shuffling on a time series (a candidate, §8). | Fit on the training rows only; choose parameters with `weir.sweep(…).walk_forward(…)` (0017) | 3 warnings; 2 more missed (§7.3) |

**Which label is wrong (L0151).** pandas labels the fixed-length bins (`"D"`, `"h"`, `"min"`) by their **start** (`label="left"`), so a day's close lands on the 00:00 row of that same day: the 0018 bug. The period-end bins (`"ME"`, `"QE"`, `"YE"`, `"W"`) carry an **end** label (`closed="right"`, `label="right"`), but the label is the last *day* at 00:00, not the instant the period closes. On intraday rows it is up to a day early; on daily rows stamped at the bar's start (0003) it arrives at that day's close, which is safe only if the row's decision is taken at its close. Neither default is the time the value is known, so the rule flags the join, whichever label it carries, unless a positive `shift(1)` or `label="right", closed="left"` on a fixed-length bin puts the value on the first row after the bin closes. The issue names end labels; the help explains both.

## 4. API and output

### 4.1 Command line

```
weir lint PATH... [--format text|sarif] [--output FILE]
                  [--select L0101,L0102] [--ignore L0151] [--no-notes] [--strict]
```

- `PATH` is a `.py` or `.ipynb` file or a directory, searched recursively for both. `.ipynb_checkpoints`, `__pycache__`, hidden directories and `site-packages` are skipped.
- **Exit status:** 0 when there are no warnings, 1 when there is at least one, 2 for a usage error or an unreadable file. Notes, including `cell N not checked`, don't change it unless `--strict` is given.
- `pyproject.toml`, found upwards from the first path, may hold `[tool.weir.lint]` with `select`, `ignore`, `exclude` (globs) and `notes = false`. Flags override it.

### 4.2 Text

An example on invented code:

```
warning[L0102]: lookahead bias: `.mean()` summarises the whole history, including the future
  --> research.ipynb:cell 4:3:11
   |
 3 | df["z"] = (df["ret"] - df["ret"].mean()) / df["ret"].std()
   |           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ full-sample statistic
   |
   = help: use a causal version: `df["ret"].rolling(n).mean()` or `.expanding().mean()`
           in Weir: `zscore(ret, n)`, or `(ret - expanding_mean(ret)) / expanding_std(ret)`
           if this only feeds a chart: `# weir: ignore[L0102]`

note[L0101]: a forward return: fine as a label or for evaluation, a lookahead if it reaches a feature or a signal
  --> research.ipynb:cell 5:1:17
   |
 1 | df["fwd_ret"] = df["close"].shift(-5) / df["close"] - 1
   |                 ^^^^^^^^^^^^^^^^^^^^^ value from 5 rows in the future
   |
   = help: in Weir: `weir.labels.fwd_return(open, 5, skip=1)`, as a label in a `@weir.training_set` (design 0030)

weir lint: 1 warning, 1 note in 1 file (1 file checked; 0 cells not parsed).
weir lint looks for 8 common patterns (L0101–L0105, L0151–L0153). A clean run does not mean the code has no lookahead (`weir explain L0100`).
```

`weir explain L0100` prints §1.1. `weir explain L0101` prints the pandas forms, the fix in pandas, the Weir equivalent and a pointer to W0101; `weir explain W0101` is followed by a `see also: L0101` line, which the CLI adds from the L table, so `diagnostics.py` doesn't change.

### 4.3 SARIF

One `run` per invocation: `tool.driver` named `weir lint` with its version and one `rule` per code (id, short description from the message, full description from `weir explain`); one `result` per finding with `ruleId`, `level` (`warning` or `note`), the message (with the cell for notebooks), and a `physicalLocation` (path relative to the working directory, `startLine`, `startColumn`, `endLine`, `endColumn`).

**Notebooks.** Columns inside an `.ipynb` file don't match the source: each source line is a JSON string, so quotes, backslashes and non-ASCII characters are escaped, and indentation is the JSON file's, not the cell's. So for a notebook the region is **lines only** (`startLine`, `endLine`; no columns), and the message starts with `cell N, line L, column C:`. The lines are found while reading the file's text: when a cell's `source` is a list of strings (one per source line, nbformat's form on disk), source line L maps to the `.ipynb` line holding the L-th string; when `source` is one string, every line of the cell maps to the `.ipynb` line holding that string; if the text can't be matched (a minified file), the region is the cell's first line, and if that fails too, the result has no region and its location is the file. A test covers each case.

In CI:

```yaml
- run: weir lint research/ --format sarif --output weir-lint.sarif || true
- uses: github/codeql-action/upload-sarif@v3
  with: { sarif_file: weir-lint.sarif }
```

### 4.4 Python

```python
from weir.lint import lint_paths, lint_source
findings = lint_paths(["research/"])      # list[Finding]: code, severity, message, label, help, path, cell, line, col, end_line, end_col
lint_source(src, filename="x.py")         # one source string
```

## 5. Implementation plan

All new code is in `python/weir/lint.py` (an estimated 700 lines) and a `lint` parser in `python/weir/__main__.py`. Nothing in the engines, the IR, the compiler or `diagnostics.py` changes.

1. **Sources.** A `.py` file is one unit. A notebook is read with `json`; each code cell's source (a string or a list of strings) becomes a unit with its cell number and, for SARIF, the `.ipynb` line of each source line, as §4.3 specifies. Magics are replaced by `pass` at the same indentation, so line and column numbers hold.
2. **Parsing.** `ast.parse` per unit. On `SyntaxError`, retry once with Python 2 `print` statements rewritten; otherwise record `cell N not checked` with the error. Python 3.11's parser is the oldest the build must support.
3. **Rules.** One function per code, registered in a table with the code, its severity, its message and its help. Single-node rules (L0101–L0105, L0152) visit calls, binary operations and comparisons, with a parent map to find the name a value is stored under (an assignment target, a subscript key including f-strings, a keyword argument, or `.alias("…")`). The label test for notes (D3) is a regular expression on that name plus the three forward-return shapes.
4. **Dataflow** (L0151, L0153). A pass over each file's statements in order (cells in file order), keeping a map from a name to where its value came from: "a resample aggregate" or "the output of a transformer fitted on X". The map follows plain assignments, tuple unpacking, `pd.DataFrame(…)`/`pd.Series(…)`, `.values`, `.to_numpy()`, `.reshape`, `.astype`, `.apply(f)`, and calls to functions defined in the same file (a function's return value inherits from its arguments). No inter-file analysis, no aliasing through containers.
5. **Suppressions.** `tokenize` collects `# weir: ignore[…]` and `# weir: ignore-file[…]` comments. A finding is dropped when a matching comment is on any line of its statement.
6. **Output.** A text renderer that reuses `diagnostics.py`'s layout and colour rules (`NO_COLOR`, `WEIR_COLOR`, `FORCE_COLOR`), and a SARIF writer. Findings are sorted by path, cell, line and column, so the output is deterministic.
7. **CLI.** The `lint` subparser of §4.1, and `weir explain` looking up L codes in `weir.lint.EXPLANATIONS` after the W table.

## 6. Testing

- **Fixtures per rule** in `tests/lint_fixtures/`, written for these tests (no corpus code): each positive line carries `# expect: L0102` and each negative a `# expect: none`, and one test runs the linter over every fixture and compares exactly. Positives include a full-sample z-score per ticker (`groupby("ticker")`), polars `shift(n=-1)` and `interpolate(method="linear")`. Negatives cover every false-positive shape known from §7, and `interpolate(method="pad")`, `groupby("date")` and `groupby(level="date")`: labels (notes), `axis=1`, `groupby` on dates, rolling receivers bound to names, `center=False`, `direction="backward"`, a `shift(1)` before the join, fitting on the training split, statistics inside `print` and plots.
- **Wording parity with the compiler:** for L0101–L0105, a test writes the mistake inside a Weir signal and the pandas form in a fixture, and checks that the L message is the W message with "rows" in place of "ticks" and no other difference (L0103's interpolation message has no W twin and is excluded).
- **Weir equivalents exist:** every signal operator named in a help line is compiled inside a signal, and `fwd_return` (once 0030 is built) and `walk_forward` are imported and their signatures checked (D7).
- **Notebooks:** a notebook built in the test with magics, a Python 2 cell, a cell that doesn't parse and a finding after it: cell numbers, lines and columns are right, the broken cell is reported, and the later finding is still found. SARIF lines point at the right line of the `.ipynb` text, for a list source, a single-string source and a minified file, with no columns (§4.3).
- **Never runs code:** a fixture whose top level would raise and write a file; `weir lint` reports its findings, and the file is not written.
- **Suppressions, `--select`/`--ignore`, `pyproject.toml`, exit codes, deterministic order.**
- **SARIF structure:** the required keys and types, checked by hand (no `jsonschema` dependency).
- **Speed:** a generated file of 10,000 lines lints in under a second.
- **The corpus measurement** (D8) needs the network and is not a unit test. Phase 1 runs it once on a fresh corpus C and records the result in an "as built" section here, as 0017 and 0018 do.

## 7. The prototype (throwaway, not committed)

A single-file script of about 300 lines: the rules of §3 as first written (v1), then revised after labelling corpus A (v2). It handled notebooks as in D4 and reported each finding's code, file, cell and line. It ran under a second on each corpus.

### 7.1 Corpus

Five public repositories, at fixed commits. The files were chosen by directory before any rule ran on them, as typical pandas research (lectures, book chapters, popular strategy scripts), not by searching for the patterns. **Corpus A** (34 files: 22 notebooks with 535 code cells and 12 scripts; 8,875 non-blank lines) was used to label and revise the rules. **Corpus B** (31 files: 20 notebooks with 492 code cells and 11 scripts; 5,486 lines) was chosen before v2 was written and only run on afterwards.

- [je-suis-tm/quant-trading @ 611b73f](https://github.com/je-suis-tm/quant-trading/tree/611b73f2c3f577ac5b28aaa19ac8c43d3236c7a5): strategy backtest scripts.
- [quantopian/research_public @ e183ecd](https://github.com/quantopian/research_public/tree/e183ecd093efbebce9b0febdc7d0253159c04061): the Quantopian lecture notebooks (Python 2).
- [stefan-jansen/machine-learning-for-trading @ d52c1f2](https://github.com/stefan-jansen/machine-learning-for-trading/tree/d52c1f2a1b59aa3ae993b423d04e7ed4ec26f920): third edition notebooks, in polars.
- [PacktPublishing/Machine-Learning-for-Algorithmic-Trading-Second-Edition @ b662d5f](https://github.com/PacktPublishing/Machine-Learning-for-Algorithmic-Trading-Second-Edition/tree/b662d5f933b48f2f02af62a23365e835e6334436): second edition notebooks, in pandas.
- [huseinzol05/Stock-Prediction-Models @ 3326673](https://github.com/huseinzol05/Stock-Prediction-Models/tree/33266732b0b16188b565e0aeb6b24efa71161f6a): deep-learning and agent notebooks.

<details><summary>Files</summary>

Corpus A:
- quant-trading: every `* backtest.py` at the top level (11 files) and `VIX Calculator.py`.
- research_public, `notebooks/lectures/<name>/notebook.ipynb` for Integration_Cointegration_and_Stationarity, Introduction_to_Pairs_Trading, Introduction_to_Pandas, Kalman_Filters, Long-Short_Equity, Mean_Reversion_on_Futures, Ranking_Universes_by_Factors, The_Dangers_of_Overfitting.
- machine-learning-for-trading: `04_fundamental_alternative_data/07_macro_data_alignment.ipynb`; `07_defining_the_learning_task/02_preprocessing_pipeline.ipynb`, `03_label_methods.ipynb`; `09_model_based_features/03_fractional_differencing.ipynb`, `04_kalman_filter.ipynb`, `08_garch_volatility.ipynb`, `11_hmm_regimes.ipynb`.
- Stock-Prediction-Models: `agent/3.signal-rolling-agent.ipynb`, `deep-learning/1.lstm.ipynb`, `misc/bitcoin-analysis-lstm.ipynb`, `misc/outliers.ipynb`, `misc/overbought-oversold.ipynb`, `misc/tesla-study.ipynb`, `stacking/stack-rnn-arima-xgb.ipynb`.

Corpus B:
- quant-trading: the `.py` files of `Monte Carlo project/`, `Oil Money project/` and `Smart Farmers project/` (11 files).
- research_public: Autocorrelation_and_AR_Models, Beta_Hedging, Instability_of_Estimates, Linear_Regression, and `Case_Study_Comparing_ETFs/answers/notebook.ipynb`.
- Machine-Learning-for-Algorithmic-Trading-Second-Edition: `04_alpha_factor_research/01_feature_engineering.ipynb`, `03_kalman_filter_and_wavelets.ipynb`; `07_linear_models/03_preparing_the_model_data.ipynb`, `08_predicting_price_movements_with_logistic_regression.ipynb`; `09_time_series_models/06_statistical_arbitrage_with_cointegrated_pairs.ipynb`; `12_gradient_boosting_machines/10_intraday_features.ipynb`; `19_recurrent_neural_nets/01_univariate_time_series_regression.ipynb`, `04_multivariate_timeseries.ipynb`.
- Stock-Prediction-Models: `agent/2.moving-average-agent.ipynb`, `deep-learning/4.gru.ipynb`, `deep-learning/how-to-forecast.ipynb`, `misc/kijang-emas-bank-negara.ipynb`, `misc/which-stock.ipynb`, `simulation/portfolio-optimization.ipynb`, `stacking/stack-encoder-ensemble-xgb.ipynb`.

</details>

**Ground truth.** Every line of both corpora that mentions a candidate (`shift(`, `diff(`, `pct_change(`, `center`, `bfill`, `interpolate`, `.mean()`, `.std()`, `.min()`, `.max()`, `zscore`, `resample`, `merge_asof`, `reindex`, `fit(`, `fit_transform`, `train_test_split`, `Scaler`; about 500 lines) was read in context and labelled by hand, including the cells that didn't parse. An **instance** is code that matches one of the eight patterns. It is **actionable** when its result reaches a feature, a signal, a fitted model or an evaluation; it is not when it only defines a label, feeds a chart or a printed summary, or is a teaching example (one is commented as a deliberate bug). Recall counts actionable instances. One person labelled, so the labels are a judgement; the borderline calls are stated below.

### 7.2 Results

| Version | Corpus | Warnings | Correct | Actionable | Actionable instances found |
|---|---|---:|---:|---:|---:|
| v1, the rules as first specified | A | 14 | 13 | 7 | 7 of 8 |
| | B | 3 | 3 | 2 | 2 of 7 |
| | **A + B** | **17** | **16 (94%; 95% CI 71–100%)** | **9 (53%; 28–77%)** | **9 of 15 (60%; 32–84%)** |
| v2, revised on A | A (tuning, optimistic) | 15 | 15 | 6 | 6 of 8 |
| | **B (held out)** | **6** | **6 (100%; 54–100%)** | **3 (50%; 12–88%)** | **3 of 7 (43%; 10–82%)** |

Intervals are exact (Clopper–Pearson) binomial intervals. v2 also printed 7 notes (6 in A, 1 in B), all forward returns; 5 are labels, and 2 are the same forward return used to detect price spikes in a data-cleaning function, which counts as actionable and is a miss for v2 (v1 flagged it). By code, v2's 21 warnings were L0101 7, L0102 9, L0103 2 and L0153 3.

What the numbers say:

- **When a rule fires, the code does what the message says** (16 of 17 for v1, 21 of 21 for v2; v1's one incorrect finding was a fit followed by in-sample slicing, with no test set). The gap is between correct and actionable, and all of it is intent. v2's 12 warnings that weren't actionable were 3 labels (two of them forward returns stored under f-string column names, which v2 didn't read as names), 2 full-sample z-scores feeding outlier charts, 3 on one full-sample pairs-trading z-score plotted to illustrate a rule, and 4 in teaching code. D3's notes and suppression comments are aimed at these; inferring intent is not (D3a).
- **Recall is limited mostly by spelling.** Of v2's 6 missed instances (§7.3), 3 were one of the patterns written in a form the rules didn't match, 1 was in a cell that doesn't parse, and 2 were a forward return used as a feature, which v2 reported only as a note.
- **Four of the eight patterns never occurred** (L0104, L0105, L0151, L0152). No `center=True` (four explicit `center=False`), no `merge_asof`, no `resample` joined back onto finer rows (9 resamples, all used at their own frequency), no next-row date. Their precision is unmeasured on real code; phase 2 measures it on a targeted sample (§8).
- **The samples are small.** 6 held-out warnings leave the correct-precision interval at 54–100%. Corpus C (D8) is the measurement to quote; these numbers show the shape.

### 7.3 What was missed, and the forms added to §3

| Missed instance (corpus) | Why | Added to §3 |
|---|---|---|
| A full-sample z-score of an ATR feature, written as a method chain (B) | Only the operator form was matched | `x.sub(x.mean()).div(x.std())` (L0102) |
| A scaler fitted on the whole index, its output passed through a windowing helper, then split by year (B) | v2's dataflow didn't follow calls, and didn't count `X["2019"]` as a split (v1 found it by a looser rule that also produced v1's one incorrect finding) | Calls to functions defined in the file; date-string slices (L0153) |
| `minmax_scale` applied to every column before a train/test split (B) | scikit-learn's scale functions weren't listed | The four scale functions (L0102, L0153) |
| A back-fill in a cell with an unclosed parenthesis (B) | The cell doesn't parse | None possible; reported as `cell N not checked` (D4) |
| A forward return used to detect price spikes (A, 2 lines) | Shaped like a label, so a note (D3) | None: the note is the right call for the shape, and its text says what to check |
| Two forward-return labels under f-string column names, reported as warnings (B, false positives) | Subscript keys were read only when they were string constants | f-string keys are read as names (§5 step 3) |

### 7.4 Lookahead in the corpus that no rule covers

Seen while labelling, and left out on purpose: models (a GARCH model, a hidden Markov model) fitted on the full history, with no split to find (2 third-edition notebooks, which also show the walk-forward or filtered version next to it); smoothed state probabilities, which use later observations, next to filtered ones (1 notebook); models evaluated on their training data (2 notebooks); a regression fitted on the test half of a split (2 scripts); a full-sample mean used as a forecast (1 notebook). Each needs to know what a model's output is used for, which is beyond a syntax tree. They are the reason §1.1 exists.

## 8. Phases

1. **Single-node rules, notebooks and output.** L0101–L0105, L0152, the notes and suppressions, notebooks (D4), text and SARIF output, `weir explain` for L codes, the CLI and `pyproject.toml` configuration, the fixtures of §6, and the forms of §7.3 that need no dataflow. Acceptance: the fixtures pass and corpus C (none of it from A or B) meets D8's gate: at least 40 warnings, and a 95% lower bound of at least 80% on correct precision; actionable precision and recall are recorded here and in the README.
2. **Dataflow rules.** L0151 and L0153 with the dataflow of §5 step 4, and a **targeted sample**: public files found by searching for `merge_asof(`, `center=True` and `resample(` together with `reindex`/`ffill`, to measure L0104, L0151 and L0152's precision on real code. (A targeted sample measures precision, not how common a pattern is.)
3. **Candidates, each only if the owner approves its code and a measurement supports it:** two-sided filters (`filtfilt`, `savgol_filter`, `gaussian_filter1d`) as L0104; `train_test_split` on a time-indexed frame without `shuffle=False`; `--warn-unused-ignores`.

## 9. Out of scope

- **Running the code**, in any mode (D2). A prefix-test runner for research functions (rerun on truncated data, compare) is the natural next tool and would need its own design.
- **Automatic fixes** (`--fix`) and **automatic ports** to Weir (D7).
- **Lookahead outside the listed patterns** (§1.1, §7.4), survivorship in a universe (W0107 has no L twin: the syntax tree can't see which instruments a file left out), and point-in-time problems in vendor data.
- **Cross-file analysis**, type inference, and notebook execution order (D4c).
- **Other languages** (R, Julia, SQL) and other notebook formats (Jupytext, Quarto). A Jupytext `.py` notebook is linted as a script.
- **Weir signals themselves:** the compiler already rejects these mistakes there (W0101–W0107). Weir files are not skipped: a Weir expression written in its pandas spelling (`close.shift(-1)`, `x.rolling(n, center=True)`) is flagged too, which agrees with the compiler, and Weir's own functions (`lag`, `rolling_mean`, `ffill`) are not matched.

## 10. Owner's decisions, 11 Dec 2026

The owner accepted every recommended answer, Q1 to Q5. D2 and D4–D7 follow from the issue's constraints and were approved as written in §2.

1. **Codes (D1): accepted as recommended.** A separate `L01xx` family: L0101–L0105 are numbered after their W twins, pandas-only codes start at L0151, and `L0100` is reserved for the limits text (§1.1). W0101–W0104 are not reused.
2. **Notes and suppression (D3): accepted as recommended.** A forward return shaped like a label is a note and doesn't fail the run. Suppression uses Weir's own comment, `# weir: ignore[L0101]` (and `ignore-file`), not `# noqa`.
3. **Acceptance gate (D8): accepted as recommended.** Phase 1 passes when the 95% Clopper–Pearson lower bound on correct precision is at least 80%, over at least 40 warnings (at least 38 of 40 correct) on a fresh corpus C.
4. **polars (D9): accepted as recommended.** polars is covered by matching names, without type inference, and the README says so.
5. **Phase 3 candidates: accepted as recommended.** Two-sided filters (as L0104) and `--warn-unused-ignores` go ahead, each after a measurement on a targeted sample. The shuffled `train_test_split` rule is held until a measurement shows it can tell time series from other data without types.

## 11. Phase 1 as built

Phase 1 is `python/weir/lint.py`, a `lint` parser and two small changes to `weir explain` in `python/weir/__main__.py`, `tests/test_lint.py` and `tests/lint_fixtures/`. Nothing in the engines, the IR, the compiler or `diagnostics.py` changed. What the design left open, or what `main` made different:

1. **`weir.labels` doesn't exist yet (0030).** Help lines name `weir.research.forward_returns(prices, k)`, as W0101's own help does. When 0030 is built, change `WEIR_FORMS` in `lint.py`.
2. **`see also: L0101` goes to the error stream**, so that what `weir explain W0101` prints on standard output stays the same, as an existing test requires.
3. **`weir.lint` is a public submodule** (0042): the ninth in the reference, with `Finding`, `lint_paths` and `lint_source`. Each L code has a page in the diagnostics reference, whose example is linted when the site is built, never run.
4. **A cell or script that doesn't parse** is a `Finding` whose `code` is None. SARIF carries it as a notification of the run, not as a result. `--no-notes` doesn't hide it.
5. **Label names** are D3's list and `next`, `tomorrow` and `ahead`. Forward-return shapes include `x.shift(-k) - x`, the logarithm of the ratio, and a later price over an earlier later one (`open.shift(-6) / open.shift(-1)`).
6. **L0105 is always a warning**, also under a label name: `next_date = date.shift(-1)` is how the mistake is usually written.
7. **L0102 leaves out** a statistic whose data is, by its name or where it came from, a training set, a slice that ends before the last row, one row, or something that isn't a history (`rewards`, `results`), and an argument of a function that the file only ever calls on windows. A comparison with `==` isn't matched: `df[df.score == df.score.max()]` looks up a row.
8. **Cells in another language** (`%%bash`) and notebooks in another language aren't linted; the second is reported.

### Measurement

**Who judged.** One AI reader wrote the linter and judged its warnings. Others, which had not seen its judgement, labelled every candidate line of corpus C, and then judged the findings of the other samples. No person has checked the labels. Where the readers disagreed, the figure is the second reader's.

**Corpus C.** Every `.py` and `.ipynb` file that imports pandas or polars in twelve repositories, none of them in §7: 570 files, ordered within each repository by the SHA-256 of `owner/repo/path`, then one from each repository in turn. The list was fixed before the linter read any of it, and the linter was frozen before the run.

| Run | Files | Warnings | Correct | Actionable |
|---|---:|---:|---:|---:|
| **The gate (D8): until 40 warnings** | 97 | 41 | **40 (98%; 95% CI 87–100%)** | 13 (32%; 18–48%) |
| The same list, until 40 different warnings | 379 | 40 different (176 in all) | 35 (88%; 73–96%) | 10 (25%; 13–41%) |

- **The gate is met as D8 words it: the lower bound is 87%.** It isn't met on different code. 24 of the 41 warnings are in one author's notebooks, which repeat the same cell, so the 41 are 21 different lines and the interval above is too narrow. Counting a line that one repository repeats once, the lower bound is 73%.
- **The five wrong ones:** a table of cross-validation results and an array of random draws scaled by their own mean; a fill by the median of one month's companies, grouped by `eom`; and two negative shifts on rows sorted newest first, where they read the past. Phase 2 fixed the draws and `eom`.
- **A borderline case counted as correct:** two shifts inside a 15-bar slice of past bars. They pair a bar with the next one's close, a real mistake, but the decision comes after both. Counted as wrong, the gate's figure is 38 of 41, with a lower bound of 80.1%.
- **Recall.** Of the 30 actionable instances of phase 1's patterns in the 97 files, 13 were found (43%; 26–63%). Missed: 9 full-sample means or deviations used as an event threshold, a position size or a bin edge, given through a name or an argument; 5 scalings of features that are fitted with no split in the file (§3, not matched); 2 outlier filters; and 1 shift in another library's own method.

**A second list, for the final linter:** the pandas and polars files, tests left out, of 24 other repositories, mostly libraries and textbooks, ordered the same way and read until 40 different warnings (508 files). **30 of 40 were correct (75%; 59–87%)** and 13 actionable (32%; 19–49%). The wrong ones were made-up rows with no time order in textbooks (5), a `bfill()` that only looks up the first price (2), a `bfill()` that fills a row with its own value, a shuffled price generator, and an index of integer sizes. **This misses the gate's 80%.**

<details><summary>Repositories</summary>

Corpus C (files on the list): [letianzj/QuantResearch @ 79bbf6a](https://github.com/letianzj/QuantResearch/tree/79bbf6a8b5ad74ac2c165663b5e12eb70d76a54e) (83); [LastAncientOne/Deep_Learning_Machine_Learning_Stock @ e31e9fc](https://github.com/LastAncientOne/Deep_Learning_Machine_Learning_Stock/tree/e31e9fc689cd2cb6d74a8f2694750afd6e13bcec) (228); [jo-cho/Technical_Analysis_and_Feature_Engineering @ 0ab95f8](https://github.com/jo-cho/Technical_Analysis_and_Feature_Engineering/tree/0ab95f87d3631d2b757728af455d9aa6378d5f13) (17); [yhilpisch/py4fi2nd @ 5995cc9](https://github.com/yhilpisch/py4fi2nd/tree/5995cc903bf55c079158e93e96c572c042e44811) (24); [PacktPublishing/Python-for-Finance-Cookbook-2E @ b744745](https://github.com/PacktPublishing/Python-for-Finance-Cookbook-2E/tree/b7447458b9aa6cfe8de59d191ad056a1fe4b5215) (21); [BlackArbsCEO/Adv_Fin_ML_Exercises @ b1f980e](https://github.com/BlackArbsCEO/Adv_Fin_ML_Exercises/tree/b1f980effc2fa69f7fa5b18a9407bceae2eabd12) (12); [Rachnog/Advanced-Deep-Trading @ 8388121](https://github.com/Rachnog/Advanced-Deep-Trading/tree/83881213361e11af22f5bf0e1293a2d3aee631db) (17); [tatsath/fin-ml @ bc10f73](https://github.com/tatsath/fin-ml/tree/bc10f73984d23e1e968b63c4066228d603ca02fb) (25); [chrisconlan/algorithmic-trading-with-python @ ebe0108](https://github.com/chrisconlan/algorithmic-trading-with-python/tree/ebe01087c7d9172db72bc3c9adc1eee5e882ac49) (44); [mfrdixon/ML_Finance_Codes @ 047a9a4](https://github.com/mfrdixon/ML_Finance_Codes/tree/047a9a456fa847ab438538aff658751675f3adc2) (15); [AI4Finance-Foundation/FinRL-Tutorials @ 116beb7](https://github.com/AI4Finance-Foundation/FinRL-Tutorials/tree/116beb7273be1495489c326dbd8c187bbb1f58d7) (48); [PacktPublishing/Learn-Algorithmic-Trading @ 2fb6791](https://github.com/PacktPublishing/Learn-Algorithmic-Trading/tree/2fb6791a066ad52bbba8550d58b46e306ad0dfb6) (36). The list's SHA-256 is `05f6164f4182cf1c57d1cda39c3bca737d97e755b61d789fed79a599ddbbd3fc`.

The second list: [AI4Finance-Foundation/FinRL @ f99a934](https://github.com/AI4Finance-Foundation/FinRL/tree/f99a934d06d30f4816c2d06b4fcf79ce76081f60); [bukosabino/ta @ a890410](https://github.com/bukosabino/ta/tree/a890410710a6e483c9ba08da7f3dd5089e4b9dff); [edtechre/pybroker @ 5bc9593](https://github.com/edtechre/pybroker/tree/5bc95932303aaf2df8303ddcdcf1c522b7a39744); [freqtrade/freqtrade @ 98b7264](https://github.com/freqtrade/freqtrade/tree/98b7264b67284b0d5b50d6886e88d46528e5be31); [freqtrade/freqtrade-strategies @ 0e5cccc](https://github.com/freqtrade/freqtrade-strategies/tree/0e5ccccd543c2b1311b6efe829f419237cb5a26f); [gbeced/pyalgotrade @ 273371c](https://github.com/gbeced/pyalgotrade/tree/273371c89d361cac58bf28f318cc41086c16b100); [hudson-and-thames/mlfinlab @ 79dcc71](https://github.com/hudson-and-thames/mlfinlab/tree/79dcc7120ec84110578f75b025a75850eb72fc73); [jakevdp/PythonDataScienceHandbook @ d662314](https://github.com/jakevdp/PythonDataScienceHandbook/tree/d66231454ef753818dc9213c9b5942e067266966); [kernc/backtesting.py @ ca2e261](https://github.com/kernc/backtesting.py/tree/ca2e2611621e472542ba90f7243a1fa06a7d7108); [microsoft/qlib @ 8a16503](https://github.com/microsoft/qlib/tree/8a165037314818e6d6b93dc165841e5582063a74); [nilmtk/nilmtk @ 8967bd1](https://github.com/nilmtk/nilmtk/tree/8967bd1fde24d0c8d89408179dd2499d8e60b4c3); [OpenBB-finance/OpenBB @ 97d575e](https://github.com/OpenBB-finance/OpenBB/tree/97d575ea360144bafb71e986040f27f9df5d6cef); [pmorissette/bt @ e0b89e8](https://github.com/pmorissette/bt/tree/e0b89e8005590c265b4a7acca4ed49ea53e433f0); [pmorissette/ffn @ 9d1aa44](https://github.com/pmorissette/ffn/tree/9d1aa44c2635beb611ac0fd05a87e2fd66d1a186); [polakowo/vectorbt @ 44f994f](https://github.com/polakowo/vectorbt/tree/44f994f5a5a897a9fff6a9ae3b625a0c9ef91aea); [pvlib/pvlib-python @ a04ca7e](https://github.com/pvlib/pvlib-python/tree/a04ca7e83e2cf5608b98b07dae06aac8d954b510); [QuantConnect/Research @ d89cf67](https://github.com/QuantConnect/Research/tree/d89cf67bc37bc032f0de47089e16d825bcd8a65f); [quantopian/alphalens @ 77084f1](https://github.com/quantopian/alphalens/tree/77084f1e4c2c0be407e032d444fb19e4be4b0f37); [quantopian/pyfolio @ 4b901f6](https://github.com/quantopian/pyfolio/tree/4b901f6d73aa02ceb6d04b7d83502e5c6f2e81aa); [quantopian/zipline @ 014f1fc](https://github.com/quantopian/zipline/tree/014f1fc339dc8b7671d29be2d85ce57d3daec343); [robcarver17/pysystemtrade @ bbf5cf8](https://github.com/robcarver17/pysystemtrade/tree/bbf5cf823e16be1cca27493a94099eb8cf33f6e7); [sktime/sktime @ a1bf0ac](https://github.com/sktime/sktime/tree/a1bf0ac3dfda95c0398ddb3d2a247527daa8185a); [unit8co/darts @ 1988fe2](https://github.com/unit8co/darts/tree/1988fe2b9ef05009c2d0dc54b81283cedaf28cce); [wesm/pydata-book @ a892791](https://github.com/wesm/pydata-book/tree/a892791ce5a3831134cfa2989033ecbb9289f1ea). Its SHA-256 is `8f461941458acfe37920c72947d75f0661c86d998e639137350f043254717aac`.

</details>

## 12. Phase 2 as built

L0151 and L0153, in the class `_Flow` of the same file. A value is followed backwards from where it is joined or split, through the name's last assignment before that point, instead of forwards through a map (§5 step 4); it covers the same assignments and calls. What the design left open:

1. **A bare `ffill()` after a `resample` isn't a join.** `df.resample("D").last().ffill()` fills holidays at the bins' own frequency.
2. **L0151 needs a sign that the rows are finer:** they are the rows that were resampled, or the gaps are filled afterwards. A `resample` with `label="right"` on a fixed-length bin is closed on the left by default, so it counts as safe without `closed="left"`. So does `resample(**rule)`, whose label the text doesn't show, and a bin's `first()`, which is known when the bin begins.
3. **L0153 needs a sign that the test rows were in the fit:** the fitted and the scored data come from a common name. Encoders of categories (`LabelEncoder`, `OneHotEncoder`...) and transformers that learn nothing are left out. A column stored in a frame that is split later counts.
4. **`scale(x)` before a split is one finding, L0153**, not L0102 as well.

### Measurement

**The targeted sample (§8)** came from GitHub's code search: six queries (one found nothing) for `merge_asof` with a direction, centred windows, and `resample` with `reindex` and `ffill`; at most 25 files a query, one file a repository, none in the lists above. That made 125 files. The `resample` queries mostly found copies of pandas' own source, so six more precise queries added 81 files. Each list was fixed before the linter read it. For L0104, one window a file was judged.

| Code | Judged | Correct | Actionable |
|---|---:|---:|---:|
| L0104 | 35 | 35 (100%; 90–100%) | 7 |
| L0152 | 10 | 10 (100%; 69–100%) | 5 |
| **L0151** | **27** | **10 (37%; 19–58%)** | **9** |
| L0153 (every file of corpus C's list and of this sample; judged only by the linter's author) | 9 | 9 (100%; 66–100%) | not judged |

- **L0151 finds a real and common mistake, and is often wrong.** Of its 17 wrong warnings, **9 are week, month or quarter bins joined onto daily rows.** §3 flags them on purpose, because their label is the last day at 00:00, but a rule that acts at the day's close already knows the value. The others: rows at the bins' own frequency (4), a bin's first open (2) and a frame's own column (2).
- **Before that judgement, one cause was fixed:** 11 more false warnings in one file of the first list, where `DataFrame` was imported by name and the label was hidden in `resample(**rule)`. They are not in the 27.
- **Afterwards** the rule learned that `first()` is known at the start, what a frame's own column is, and that a frame called `daily` has daily rows. On the same sample it then gives 10 correct of 22, which is optimistic, since the sample was used to tune it.
- **Recall over all eight patterns** on corpus C's 97 labelled files: 14 of 45 actionable instances (31%; 18–47%). 14 of the 31 missed are fits on the whole history that a cross-validation or an in-sample backtest then uses.

<details><summary>Files of the targeted sample</summary>

- [rtosholdings/riptable: `rt_merge.py`](https://github.com/rtosholdings/riptable/blob/e51b3ddfacee30457673de22d21da8226cc57550/riptable/rt_merge.py)
- [hyqibot/token-free-openclaw: `merge.py`](https://github.com/hyqibot/token-free-openclaw/blob/cc8e43f7c5dd4074c34c4db85b507305e2e98b29/pandas/core/reshape/merge.py)
- [AaronGIG/pdf2zh-desktop: `merge.py`](https://github.com/AaronGIG/pdf2zh-desktop/blob/5245e43a0a30a5bc3c276edf4e8ead065661c82f/core/site-packages/pandas/core/reshape/merge.py)
- [albertotrunk/ue-stable-diffusion: `merge.py`](https://github.com/albertotrunk/ue-stable-diffusion/blob/bb943fc821a165bd00e67ff4f1f020d504e0e65c/Content/Python/pandas/core/reshape/merge.py)
- [TIGillusion/Qbot: `merge.py`](https://github.com/TIGillusion/Qbot/blob/005d39c34dd4bb4edf66271151c11a48b06d1376/py/Lib/site-packages/pandas/core/reshape/merge.py)
- [webclinic017/machinelearning: `program.py`](https://github.com/webclinic017/machinelearning/blob/58848714000e7a9bf51bb44676629a39e71ab1bc/tools/pandas/generalfunc/program.py)
- [senorkrabs/aws-transcript: `merge.py`](https://github.com/senorkrabs/aws-transcript/blob/24e502b1c4ce4f9fa4f6cd3bbb99619b198c765e/pandas/core/reshape/merge.py)
- [Brijesh41/Vibration-Analysis: `merge.py`](https://github.com/Brijesh41/Vibration-Analysis/blob/4686c92a590d7137ee9340e3908875b23706a4df/Lib/site-packages/pandas/core/reshape/merge.py)
- [ISAT-Office/ISAT: `merge.py`](https://github.com/ISAT-Office/ISAT/blob/52bf775caf9e04f3bf0dc972bef0ca9ce651c6de/src/Lib/site-packages/pandas/core/reshape/merge.py)
- [Tommyhappy01/8-PANDAS: `merge.py`](https://github.com/Tommyhappy01/8-PANDAS/blob/c9844d3dbf16a25c428a8b68f3e6f803a792f5cc/pandas/core/reshape/merge.py)
- [ICodeWR/tdxpy_formulas: `merge.py`](https://github.com/ICodeWR/tdxpy_formulas/blob/c2742e4042c1a6215e728c71c8e9d5469223a35a/pythonenv/Lib/site-packages/pandas/core/reshape/merge.py)
- [Clean-Dependency-Project/pandas-fnma: `merge.py`](https://github.com/Clean-Dependency-Project/pandas-fnma/blob/a7425d04e2e6dfd424a978f024fdef0d100ef160/pandas/core/reshape/merge.py)
- [milescsmith/scorphan: `merge.pyi`](https://github.com/milescsmith/scorphan/blob/297baadff3998b3132f00db7e3d9fe4c2c05bbca/typings/pandas/core/reshape/merge.pyi)
- [lagarcess/BCG: `merge.py`](https://github.com/lagarcess/BCG/blob/1d9494b77354a2471ee64721cb527d1708e6eb8e/.venv/Lib/site-packages/pandas/core/reshape/merge.py)
- [portabledevapps/jupyterlab-portable: `merge.py`](https://github.com/portabledevapps/jupyterlab-portable/blob/ef08200f56996fb0a2cb4494b10f1dd3ab190be4/Lib/site-packages/pandas/core/reshape/merge.py)
- [rrtyagii/mystic-mac: `merge.py`](https://github.com/rrtyagii/mystic-mac/blob/dc8801cdeb6f52191b42107fe07632ec541f83f0/package/pandas/core/reshape/merge.py)
- [pkoprov/VF-2_Digital_Twin: `merge.py`](https://github.com/pkoprov/VF-2_Digital_Twin/blob/f5e6a76d0e3368a4773cc5c457dc83204f30f505/ActCNC/Modules/pandas/core/reshape/merge.py)
- [Asheladia/TraderbotAdvisor: `merge.py`](https://github.com/Asheladia/TraderbotAdvisor/blob/6f75816c46f9c0e74eb8f5612a63840e524c2d66/packages/pandas/core/reshape/merge.py)
- [JoaoSevergnini/metalpy: `merge.py`](https://github.com/JoaoSevergnini/metalpy/blob/c2d0098a309b6ce8c756ff840bfb53fb291747b6/virt/Lib/site-packages/pandas/core/reshape/merge.py)
- [xingxiayouye/longkong39-TaiLa_KnowledgeQuizSystem: `merge.py`](https://github.com/xingxiayouye/longkong39-TaiLa_KnowledgeQuizSystem/blob/f952f0b648b900370246c0fa157399d3d7f34c79/packages/pandas/core/reshape/merge.py)
- [LuizCampedelli/aws_contab_pipe_rds: `merge.py`](https://github.com/LuizCampedelli/aws_contab_pipe_rds/blob/8c880647aef2fdd73bddb7834157284f24ee8189/python/pandas/core/reshape/merge.py)
- [LingO-Agentic-RAG/RAGagent: `merge.py`](https://github.com/LingO-Agentic-RAG/RAGagent/blob/75534b5d696056c1bf7e1f568b6852b9b0e35b96/code/code/libs/pandas/core/reshape/merge.py)
- [adityamangal1/Python-Libraries: `merge.py`](https://github.com/adityamangal1/Python-Libraries/blob/eb58613f53f2e6fb0aab5b5ddbfb9ea37839b1a1/site-packages/pandas/core/reshape/merge.py)
- [copolio/weltrip-web: `merge.py`](https://github.com/copolio/weltrip-web/blob/8413777d2cd02253522198e8e7d29adfe637a5df/venv/Lib/site-packages/pandas/core/reshape/merge.py)
- [shaadclt/Twitter-Hashtag-Analysis: `merge.py`](https://github.com/shaadclt/Twitter-Hashtag-Analysis/blob/5472219980d9c8995b52fd5634d60aa4918a2cb0/tenv/Lib/site-packages/pandas/core/reshape/merge.py)
- [rtosholdings/riptable: `rt_merge.py`](https://github.com/rtosholdings/riptable/blob/e51b3ddfacee30457673de22d21da8226cc57550/riptable/rt_merge.py)
- [hyqibot/token-free-openclaw: `merge.py`](https://github.com/hyqibot/token-free-openclaw/blob/cc8e43f7c5dd4074c34c4db85b507305e2e98b29/pandas/core/reshape/merge.py)
- [albertotrunk/ue-stable-diffusion: `merge.py`](https://github.com/albertotrunk/ue-stable-diffusion/blob/bb943fc821a165bd00e67ff4f1f020d504e0e65c/Content/Python/pandas/core/reshape/merge.py)
- [KeplerC/robodm: `db_connector.py`](https://github.com/KeplerC/robodm/blob/2d9305ad0a649ecd3c40c69b136fc645042ddafb/robodm/database/db_connector.py)
- [TIGillusion/Qbot: `merge.py`](https://github.com/TIGillusion/Qbot/blob/005d39c34dd4bb4edf66271151c11a48b06d1376/py/Lib/site-packages/pandas/core/reshape/merge.py)
- [Naufal2511/AISFSHackathon: `learned.py`](https://github.com/Naufal2511/AISFSHackathon/blob/3463bdadbf4183acc9b2d084a4f6c4e6e915b886/src/behavior/learned.py)
- [webclinic017/machinelearning: `program.py`](https://github.com/webclinic017/machinelearning/blob/58848714000e7a9bf51bb44676629a39e71ab1bc/tools/pandas/generalfunc/program.py)
- [adrianny90/Analytics-dashboard: `fundamentals.py`](https://github.com/adrianny90/Analytics-dashboard/blob/88b2d1273e7ab32a0a6ac524ced1f00ea89ac598/backend/app/services/fundamentals.py)
- [senorkrabs/aws-transcript: `merge.py`](https://github.com/senorkrabs/aws-transcript/blob/24e502b1c4ce4f9fa4f6cd3bbb99619b198c765e/pandas/core/reshape/merge.py)
- [Brijesh41/Vibration-Analysis: `merge.py`](https://github.com/Brijesh41/Vibration-Analysis/blob/4686c92a590d7137ee9340e3908875b23706a4df/Lib/site-packages/pandas/core/reshape/merge.py)
- [abiolaogu/VoxGuard: `data_collector.py`](https://github.com/abiolaogu/VoxGuard/blob/f8d9f43c3b3b5111ac2198224930cd2eec20e991/services/ml-pipeline/data_collector.py)
- [ISAT-Office/ISAT: `merge.py`](https://github.com/ISAT-Office/ISAT/blob/52bf775caf9e04f3bf0dc972bef0ca9ce651c6de/src/Lib/site-packages/pandas/core/reshape/merge.py)
- [Tommyhappy01/8-PANDAS: `merge.py`](https://github.com/Tommyhappy01/8-PANDAS/blob/c9844d3dbf16a25c428a8b68f3e6f803a792f5cc/pandas/core/reshape/merge.py)
- [Clean-Dependency-Project/pandas-fnma: `merge.py`](https://github.com/Clean-Dependency-Project/pandas-fnma/blob/a7425d04e2e6dfd424a978f024fdef0d100ef160/pandas/core/reshape/merge.py)
- [milescsmith/scorphan: `merge.pyi`](https://github.com/milescsmith/scorphan/blob/297baadff3998b3132f00db7e3d9fe4c2c05bbca/typings/pandas/core/reshape/merge.pyi)
- [haythemkrid/pfa-mmcows: `training_pipeline.py`](https://github.com/haythemkrid/pfa-mmcows/blob/81d5a0a247ad9e358e249bab1dda83a884c904d1/src/multimodal/pipelines/training_pipeline.py)
- [luca-feleppa/quantsys: `pin_close_feasibility.py`](https://github.com/luca-feleppa/quantsys/blob/396cec9baabcd04e384dfeaf8ec49c0dff98de6a/scripts/vol/pin_close_feasibility.py)
- [portabledevapps/jupyterlab-portable: `merge.py`](https://github.com/portabledevapps/jupyterlab-portable/blob/ef08200f56996fb0a2cb4494b10f1dd3ab190be4/Lib/site-packages/pandas/core/reshape/merge.py)
- [rrtyagii/mystic-mac: `merge.py`](https://github.com/rrtyagii/mystic-mac/blob/dc8801cdeb6f52191b42107fe07632ec541f83f0/package/pandas/core/reshape/merge.py)
- [pkoprov/VF-2_Digital_Twin: `merge.py`](https://github.com/pkoprov/VF-2_Digital_Twin/blob/f5e6a76d0e3368a4773cc5c457dc83204f30f505/ActCNC/Modules/pandas/core/reshape/merge.py)
- [ogu83/CryptoTickerAnalyzer: `train_next_close_multivenue.py`](https://github.com/ogu83/CryptoTickerAnalyzer/blob/6de3fdf1ee087a66909bf379c7781e27d7844d9d/train_next_close_multivenue.py)
- [VSLAM-LAB/VSLAM-LAB: `dataset_template.py`](https://github.com/VSLAM-LAB/VSLAM-LAB/blob/80bd6b2ce7b283f9c33ebfa9d6e1d3a971bd2f55/Datasets/extra-files/dataset_template.py)
- [Asheladia/TraderbotAdvisor: `merge.py`](https://github.com/Asheladia/TraderbotAdvisor/blob/6f75816c46f9c0e74eb8f5612a63840e524c2d66/packages/pandas/core/reshape/merge.py)
- [xingxiayouye/longkong39-TaiLa_KnowledgeQuizSystem: `merge.py`](https://github.com/xingxiayouye/longkong39-TaiLa_KnowledgeQuizSystem/blob/f952f0b648b900370246c0fa157399d3d7f34c79/packages/pandas/core/reshape/merge.py)
- [LuizCampedelli/aws_contab_pipe_rds: `merge.py`](https://github.com/LuizCampedelli/aws_contab_pipe_rds/blob/8c880647aef2fdd73bddb7834157284f24ee8189/python/pandas/core/reshape/merge.py)
- [dmnfarrell/pandastable: `core.py`](https://github.com/dmnfarrell/pandastable/blob/abab00e95baa63cf937d46e63c66e7c7a7ebb922/pandastable/core.py)
- [miniufo/xinvert: `utils.py`](https://github.com/miniufo/xinvert/blob/f3165faf20598ff98820c53d91f3518c3cd43d93/xinvert/utils.py)
- [michaelkyu/MobMess: `plot.py`](https://github.com/michaelkyu/MobMess/blob/97c0cfc0f810062e32dcf34f700b1fc8be8029a4/mobmess/plot.py)
- [jlandmann/crampon: `utils.py`](https://github.com/jlandmann/crampon/blob/c66a7204dae4f96066ed77bde4f0ae87bd93144e/crampon/utils.py)
- [Tendool/If-I-invest-tomorrow: `data.py`](https://github.com/Tendool/If-I-invest-tomorrow/blob/98e8914d5640363e053203d6793b124574b763d7/ifit/data.py)
- [kcodweb/Regime-Detection-using-HMM: `pipeline.py`](https://github.com/kcodweb/Regime-Detection-using-HMM/blob/effa5d04c781240dc5230e3cc7a478779d6557ad/pipeline.py)
- [fl4p/batmon-mp: `__init__.py`](https://github.com/fl4p/batmon-mp/blob/b99d118a6d97dddad713a8415fa194b88939c692/mints/__init__.py)
- [DSchlebruegge/openMWR: `plot.py`](https://github.com/DSchlebruegge/openMWR/blob/babbe6db58dd198c98a2b2ae6b18e2c02ae9f464/src/openMWR/plot.py)
- [Malekze99/Code: `mll2.py`](https://github.com/Malekze99/Code/blob/6d5be44f73ec621acee247a0f4f70004b6943147/mll2.py)
- [srodif-old/swe-bench-verified-pydata__xarray-3677: `common.py`](https://github.com/srodif-old/swe-bench-verified-pydata__xarray-3677/blob/ef6e6a7b86f8479b9a1fecf15ad5b88a2326b31e/xarray/core/common.py)
- [srodif-old/swe-bench-verified-pydata__xarray-4356: `common.py`](https://github.com/srodif-old/swe-bench-verified-pydata__xarray-4356/blob/e05fddea852d08fc0845f954b79deb9e9f9ff883/xarray/core/common.py)
- [srodif-old/swe-bench-verified-pydata__xarray-4629: `common.py`](https://github.com/srodif-old/swe-bench-verified-pydata__xarray-4629/blob/a41edc7bf5302f2ea327943c0c48c532b12009bc/xarray/core/common.py)
- [srodif-old/swe-bench-verified-pydata__xarray-2905: `common.py`](https://github.com/srodif-old/swe-bench-verified-pydata__xarray-2905/blob/7c4e2ac83f7b4306296ff9b7b51aaf016e5ad614/xarray/core/common.py)
- [srodif-old/swe-bench-verified-pydata__xarray-3993: `common.py`](https://github.com/srodif-old/swe-bench-verified-pydata__xarray-3993/blob/8cc34cb412ba89ebca12fc84f76a9e452628f1bc/xarray/core/common.py)
- [Thomasbread/Hedge-Bot: `data_loader.py`](https://github.com/Thomasbread/Hedge-Bot/blob/099196f1a9c271bdec672460eae9a01304dad4ad/core/data_loader.py)
- [srodif-old/swe-bench-verified-pydata__xarray-6599: `common.py`](https://github.com/srodif-old/swe-bench-verified-pydata__xarray-6599/blob/6bb2b855498b5c68d7cca8cceb710365d58e6048/xarray/core/common.py)
- [srodif-old/swe-bench-verified-pydata__xarray-6721: `common.py`](https://github.com/srodif-old/swe-bench-verified-pydata__xarray-6721/blob/cc183652bf6e1273e985e1c4b3cba79c896c1193/xarray/core/common.py)
- [CADWRDeltaModeling/dsm2ui: `animate.py`](https://github.com/CADWRDeltaModeling/dsm2ui/blob/f8c1ba77562352b658c0190492a60e0829181c37/dsm2ui/animate.py)
- [iwingits/musarena: `musarena.py`](https://github.com/iwingits/musarena/blob/576216725a48516479f212918a9aeee2bcf896d7/musarena.py)
- [KarritPrimorph/Eleana: `core.py`](https://github.com/KarritPrimorph/Eleana/blob/c9e83a34e038e730148f4454c8bb681d7d720ba5/lib/pandastable/core.py)
- [weatheredclown/vibecode-wedgerogue: `main.py`](https://github.com/weatheredclown/vibecode-wedgerogue/blob/03b63c79f2d40056475f4ceee84413e271ce5afa/main.py)
- [AVCaleb/scriexe: `tui.py`](https://github.com/AVCaleb/scriexe/blob/497c17e951d2e6d376abeadbce4c58d8f1923899/src/exeg/tui.py)
- [saqc/SaQC: `rolling.py`](https://github.com/saqc/SaQC/blob/be356a770fe2f551fd3ae3eae2dbd1244e19383e/saqc/lib/rolling.py)
- [Professor-Jeffry-Yeates/MacOS_Python_Midterm: `CoffeeCanvas.py`](https://github.com/Professor-Jeffry-Yeates/MacOS_Python_Midterm/blob/481aaad6d2fb75f91f9eb3cae30f0e9baa241670/CoffeeCanvas.py)
- [Kaedenn/avtools: `imagemanage.py`](https://github.com/Kaedenn/avtools/blob/8bc1436678b0f9e4040c0f26fbcc4e9d2e4e5b06/imagemanage.py)
- [DUanalytics/pyJupyter: `TS_rolling.ipynb`](https://github.com/DUanalytics/pyJupyter/blob/8ea7a0e158fe4e8cdf7908c6c86dee4ed4b6b744/12-TS/TS_rolling.ipynb)
- [GoogleCloudPlatform/training-data-analyst: `optional_1_data_exploration.ipynb`](https://github.com/GoogleCloudPlatform/training-data-analyst/blob/55c49a83ce3e769f8dd952b578e6c8c9ea304b23/courses/machine_learning/deepdive2/time_series_prediction/solutions/optional_1_data_exploration.ipynb)
- [aeturrell/coding-for-economists: `time-series.ipynb`](https://github.com/aeturrell/coding-for-economists/blob/713331999edc4add248a634e39f2d1652f253cfb/time-series.ipynb)
- [aeturrell/python4DS: `dates-and-times.ipynb`](https://github.com/aeturrell/python4DS/blob/cc679bb85c8f18ef031df745649e32a991f32daa/dates-and-times.ipynb)
- [secmldev/macd: `200_rolling_statistics-Copy1.ipynb`](https://github.com/secmldev/macd/blob/dc6c63f50da2c15abb53378247ca15c966ee2851/200_rolling_statistics-Copy1.ipynb)
- [qiwsir/DataAnalysis: `0210.ipynb`](https://github.com/qiwsir/DataAnalysis/blob/d7f8985ab158759ff6a0a96f31b07c49c97486a3/chapter02/0210.ipynb)
- [fasthill/factors_affecting_stock_price: `rolling.ipynb`](https://github.com/fasthill/factors_affecting_stock_price/blob/113c6a0bcb3974b3723e9167e789336cee6412a1/code_ref/rolling.ipynb)
- [AniPython/pandas: `window_rolling.ipynb`](https://github.com/AniPython/pandas/blob/5a0e4f99c67ec8dd7d9b6abaccb13c4184b17515/M001_window_rolling/window_rolling.ipynb)
- [roxyboy/SVBFananigans: `Rolling-mean.ipynb`](https://github.com/roxyboy/SVBFananigans/blob/b1458ba740272a9621b4c68b805d25b03ef730ce/Rolling-mean.ipynb)
- [AsadulloAbdullayev/Functions-of-pandas: `Moving Window and Rolling Functions.ipynb`](https://github.com/AsadulloAbdullayev/Functions-of-pandas/blob/6b372073edbb5736e9df7a083778ecf14c842685/Moving%20Window%20and%20Rolling%20Functions.ipynb)
- [fonnesbeck/ngcm_pandas_course: `2. Exercise Answers.ipynb`](https://github.com/fonnesbeck/ngcm_pandas_course/blob/c3a5ba7d71642a7e24198c469b627cd7e7ddc267/notebooks/2.%20Exercise%20Answers.ipynb)
- [wzkariampuzha/EvolutionaryLinguistics: `Closed Classes Analysis_2.ipynb`](https://github.com/wzkariampuzha/EvolutionaryLinguistics/blob/5c514f61f86c33f1d5700989856eaeff7eb8a82b/Misc/Closed%20Classes%20Analysis_2.ipynb)
- [canisius-DAT512/Spring-23-Week-12: `02_rolling_statistics.ipynb`](https://github.com/canisius-DAT512/Spring-23-Week-12/blob/68877f9ca80926e47110cc32da2751258f0fccd1/02_rolling_statistics.ipynb)
- [assign-stone/projects: `time, reindexing, rolling func in python.ipynb`](https://github.com/assign-stone/projects/blob/a544edc5cfac90e2292e50aea2a64aff3801421f/time%2C%20reindexing%2C%20rolling%20func%20in%20python.ipynb)
- [oscovida/oscovida: `germany-compare-counties-plot.ipynb`](https://github.com/oscovida/oscovida/blob/09b298eff29f8684cf907a3899bdb1fb983dc13c/dev/germany-compare-counties-plot.ipynb)
- [eemlcommunity/PracticalSessions2020: `EEML2020_RL_Tutorial.ipynb`](https://github.com/eemlcommunity/PracticalSessions2020/blob/017a52957097497c8d50aa0d272196dff4d6174d/rl/EEML2020_RL_Tutorial.ipynb)
- [csaladenes/sustainable-energy-transitions: `twitterplotter2-checkpoint.ipynb`](https://github.com/csaladenes/sustainable-energy-transitions/blob/2b620b6e4d0e947f88ec2b3cebdc0de20b0689ee/.ipynb_checkpoints/twitterplotter2-checkpoint.ipynb)
- [quantenschaum/mapping: `tidecurves.ipynb`](https://github.com/quantenschaum/mapping/blob/a855147bd95e4ae990bb7f366f68455da922603d/tides/tidecurves.ipynb)
- [ai-wand/concise-reasoning: `plots.ipynb`](https://github.com/ai-wand/concise-reasoning/blob/c59c70c26a6ba830ef503aa67b1daebaf04ed9ee/stats/plots.ipynb)
- [holoviz-topics/examples: `goldbach_comet.ipynb`](https://github.com/holoviz-topics/examples/blob/e318595a99019baae8ca07c1ebe8f4eeaa36535c/goldbach_comet/goldbach_comet.ipynb)
- [jbrogueira/python_intro: `3-working-with-data-solved.ipynb`](https://github.com/jbrogueira/python_intro/blob/fa45ee037ca3731261be19066d7570b8d7770a98/notebooks/3-working-with-data-solved.ipynb)
- [openclimatefix/pv-site-prediction: `investigate_pv_timezones.ipynb`](https://github.com/openclimatefix/pv-site-prediction/blob/29f4498f3b9155da9dd2c888b11202a5ec8644dc/notebooks/investigate_pv_timezones.ipynb)
- [cgentemann/cloud_science: `Access_CCMP_pangeo_tutorial.ipynb`](https://github.com/cgentemann/cloud_science/blob/49d5c8590caedbca6b8c302e183f6b151956e069/Tutorials/Access_CCMP_pangeo_tutorial.ipynb)
- [Flyfoxs/df_jf: `hyx_code.ipynb`](https://github.com/Flyfoxs/df_jf/blob/fe738e99de59d4370a8af85b2bab3c58bd69d654/hyx_code.ipynb)
- [keti-dp/OpenESS: `ESS_aging_SOS.ipynb`](https://github.com/keti-dp/OpenESS/blob/3b3e31bb52a785489d48b7c737ee9281477637ea/CNU/ESS_aging_SOS.ipynb)
- [hyqibot/token-free-openclaw: `resample.py`](https://github.com/hyqibot/token-free-openclaw/blob/cc8e43f7c5dd4074c34c4db85b507305e2e98b29/pandas/core/resample.py)
- [Clean-Dependency-Project/pandas-fnma: `resample.py`](https://github.com/Clean-Dependency-Project/pandas-fnma/blob/a7425d04e2e6dfd424a978f024fdef0d100ef160/pandas/core/resample.py)
- [akulkarni7a/pandas153: `resample.py`](https://github.com/akulkarni7a/pandas153/blob/5a054786edf0e5d9ba2c6547c8c2df42afb48437/pandas/core/resample.py)
- [Parinitha456/Python-Ops-Repo456: `resample.py`](https://github.com/Parinitha456/Python-Ops-Repo456/blob/6c5b8bdf1ef9cccd3e4d6a7edaa90292a36ab9a2/pandas/core/resample.py)
- [brendanm2025/pandas-eecs481: `resample.py`](https://github.com/brendanm2025/pandas-eecs481/blob/68a4e3f34c593a2cbc2cccb32d8162d368f37707/pandas/core/resample.py)
- [LycaBoss/pandas: `resample.py`](https://github.com/LycaBoss/pandas/blob/ea7ff0ea4606f47a672f75793f4ea2b3eb0b87f5/pandas/core/resample.py)
- [thamain1/pandas: `resample.py`](https://github.com/thamain1/pandas/blob/c52b29cd959bdeb33863f79d22f9e6ac8a2e448d/pandas/core/resample.py)
- [swecollab/pandas-dev__pandas.95280573: `resample.py`](https://github.com/swecollab/pandas-dev__pandas.95280573/blob/53b043ab929fc0d04be16a1a24c05201270f1494/pandas/core/resample.py)
- [boy1dr/SpleeterGUI_core: `resample.py`](https://github.com/boy1dr/SpleeterGUI_core/blob/3b5e5c96363a27c5b69c60f3b3b4501197b38c2f/python/pandas/core/resample.py)
- [wwowflix/Magic: `resample.py`](https://github.com/wwowflix/Magic/blob/1e3607f34dd7fe77e7f1663af5908cbc30ae7c8f/scripts/resample.py)
- [haddad9/KG-LLM: `resample.py`](https://github.com/haddad9/KG-LLM/blob/060843add5a3730d489e696bae9f2706c26a3af2/resample.py)
- [Abhishek992001/code-backup: `resample.py`](https://github.com/Abhishek992001/code-backup/blob/65157499e9752b2dcd2d6ee45564087494310173/resample.py)
- [imvinaypatil/kinetick: `utils.py`](https://github.com/imvinaypatil/kinetick/blob/8e337cb39c6b4dfdd8278e128b31c877541e53ba/kinetick/utils/utils.py)
- [nikeshjain73/CropYieldPrediction: `resample.py`](https://github.com/nikeshjain73/CropYieldPrediction/blob/9fa729d33c50a0ea71ac739d55ca2bb3c30b22c0/lib/pandas/core/resample.py)
- [swathi-belva/test: `resample.py`](https://github.com/swathi-belva/test/blob/6590145bfabb5bc79de93316fdf239893d0d6833/resample.py)
- [MaratJanm/i.1ssd.ru: `resample.py`](https://github.com/MaratJanm/i.1ssd.ru/blob/4113b7f389784428170536409b7bcc88a4d6b42f/oldfiles/resample.py)
- [downside-up-git/du-pandas: `resample.py`](https://github.com/downside-up-git/du-pandas/blob/c902a9c4b92b95d619f6c1acc71fc71d4e707c47/pandas/core/resample.py)
- [BuildingEnergySimulationTools/tide: `processing.py`](https://github.com/BuildingEnergySimulationTools/tide/blob/066f54bfc5e913ea6627c20ea936dc1e8c4e839e/tide/processing.py)
- [terence-lim/financial-data-science: `taq.py`](https://github.com/terence-lim/financial-data-science/blob/a9d6bdec523064400956a7c894adcda4db00b136/finds/readers/taq.py)
- [iewaij/tseu: `data.py`](https://github.com/iewaij/tseu/blob/fdb8f106e687ebefc82b25ae6bbda0206004c056/tseu/data.py)
- [SpencerOzgur/Optimal-High-Frequency-Market-Making-With-Robust-Backtesting: `wrds_loader.py`](https://github.com/SpencerOzgur/Optimal-High-Frequency-Market-Making-With-Robust-Backtesting/blob/67e473db10795afd28517fc33e43e5d5c622ecb6/source/wrds_loader.py)
- [ekjots1ngh/gate-closure: `decide.py`](https://github.com/ekjots1ngh/gate-closure/blob/31f586cf91dedb2069b6721e0630da204988b331/gclose/decide.py)
- [WiseOakTree/Claude: `risk.py`](https://github.com/WiseOakTree/Claude/blob/c6a8cc70f94cbf2526c1a83aa326dc366582ca45/research/risk.py)
- [evsayar33-oss/quant_superlab: `data.py`](https://github.com/evsayar33-oss/quant_superlab/blob/33367c6928aabadf809e03f9bee2860242795670/lab/data.py)
- [Arsadh/AlgoTrading: `feed.py`](https://github.com/Arsadh/AlgoTrading/blob/f2901f26af03689b0b70b88d62a307bd960ba2a5/app/market/feed.py)

The second set of queries:

- [zhutoutoutousan/profitable-expert-advisor: `strategy_core.py`](https://github.com/zhutoutoutousan/profitable-expert-advisor/blob/982c3adc759369b69214ac878e75572db89f0481/lab/EAs/USDCHF/strategy_core.py)
- [maghdam/GenAI-MultiAgent-TradingSystem: `daily_close_trend.py`](https://github.com/maghdam/GenAI-MultiAgent-TradingSystem/blob/5a2c2aae8b5826b152d03af9baa29b0fce383f00/backend/strategies_generated/daily_close_trend.py)
- [samuelmel/cripto-analysis: `strategy_tester.py`](https://github.com/samuelmel/cripto-analysis/blob/c74a92ec28664d9c853b848781ac6def31326ef0/research/strategy_tester.py)
- [anashussain-124/quant_lab: `propfirm_backtest.py`](https://github.com/anashussain-124/quant_lab/blob/61733d0efae37448634a0e877fb00f76d04bd21d/qt/propfirm_backtest.py)
- [emiliezyy9425-glitch/ai-trading-v2: `martingale_ibkr_backtester.py`](https://github.com/emiliezyy9425-glitch/ai-trading-v2/blob/b5eacecbea5d5b004320242f1d65404eae13b3db/martingale_ibkr_backtester.py)
- [hashdev512/CryptoBot: `cryptobot.py`](https://github.com/hashdev512/CryptoBot/blob/ae9b62fc01a24c1db674cf70c952fc6480a81a27/cryptobot.py)
- [IgnacioR04/v5_Bot_Bitget_TFG_SinLeakage: `generar_historico.py`](https://github.com/IgnacioR04/v5_Bot_Bitget_TFG_SinLeakage/blob/095727529c9035ac678f9a81382f20cdc6bd3f12/generar_historico.py)
- [amandiwakar/btc-alpha: `layer3_opus_v2.py`](https://github.com/amandiwakar/btc-alpha/blob/79498fe10a2a490e3d4e784a1321ef4b2ab86b45/scripts/layer3_opus_v2.py)
- [Rick987-beep/CryoBacktester: `turbulence.py`](https://github.com/Rick987-beep/CryoBacktester/blob/d8327c6d527992da462090c50706c50e9d5b4f36/backtester/indicators/turbulence.py)
- [voho/tradebot: `kelly_regime_v12_cppi_hurst.py`](https://github.com/voho/tradebot/blob/16418cb891e2530671cf7c6de5248811001cf4c9/experiments/kelly_regime_v12_cppi_hurst.py)
- [agataofrancisco/Vibe-Trading-v2: `programmer_agent.py`](https://github.com/agataofrancisco/Vibe-Trading-v2/blob/8c974b3bb36b835e9c6eba37380efb06c019ab4d/backend/programmer_agent.py)
- [parsapeyman10/ichimoko: `pitchfork_strategy.py`](https://github.com/parsapeyman10/ichimoko/blob/606a6ec6eda61bfb8f50e15e228eaadf664ea0d2/pitchfork_strategy.py)
- [harshatangirala/smc-ict-research: `smc_signals.py`](https://github.com/harshatangirala/smc-ict-research/blob/69f210cd35605840c811aa865007dde4f3e85970/signals/smc_signals.py)
- [aayushjain1230/FO-stock-analytics: `indicators.py`](https://github.com/aayushjain1230/FO-stock-analytics/blob/8b3d13f9151305a2b3bb2ba5d9119954538a497e/indicators.py)
- [khsqowp/Coin_Trade: `fixtures.py`](https://github.com/khsqowp/Coin_Trade/blob/0a3361add2401cf2ec3c6ef486760505ce977a36/docs/archive/salvage_2026-11-15/oracle_server/trading/pipeline/src/tp/fixtures.py)
- [RyAnPr1Me/warren: `stock_data_generator.py`](https://github.com/RyAnPr1Me/warren/blob/b95fce713cbf2b98d32dad5c4967e181975d6c48/stock_data_generator.py)
- [titanstock/stock_screener: `gridsearch_fullscan.py`](https://github.com/titanstock/stock_screener/blob/7b44bf6f5b19d8668c8ab1889c488adc915ce2eb/gridsearch_fullscan.py)
- [virajchoudhary/kesten: `ai_services.py`](https://github.com/virajchoudhary/kesten/blob/79dac411c68b92cd7b754e623e436d94112292b9/backend/api/ai_services.py)
- [badreddine631/TFG: `data_insights.py`](https://github.com/badreddine631/TFG/blob/e8786e93dc2ed792d31098294e865d7f9c1a56f7/bloques/data_insights.py)
- [KaranRohra/backtest: `engine.py`](https://github.com/KaranRohra/backtest/blob/b3f87289a055282b5f27b4d3170a453520be60e9/core/engine.py)
- [itsjustFred/trading-platform: `intraday_volatility_breakout.py`](https://github.com/itsjustFred/trading-platform/blob/99540396d62afa7fb87deab6b15fb48166d66d46/strategies/intraday_volatility_breakout/intraday_volatility_breakout.py)
- [marketcalls/vectorbt-backtesting-skills: `niftybees_rsi_accumulation_backtest.py`](https://github.com/marketcalls/vectorbt-backtesting-skills/blob/91b26b9e5e9d0be12132ebac39bc93d04fa32f6b/backtesting/niftybees_rsi_accumulation_backtest.py)
- [Gaurav44sonar/Quant-Trading: `run_live.py`](https://github.com/Gaurav44sonar/Quant-Trading/blob/d8f029e5edb217f726b5787ee1fc0c46d92542c1/With%20LLM/Intraday_Cross_Sectional_Mean_Reversion_With_Sentiment/run_live.py)
- [IsAlanLo/Robo-Advisor: `trade_rules.py`](https://github.com/IsAlanLo/Robo-Advisor/blob/f088a04478f4f19b6a69065479161196b78f2d0b/trade_rules.py)
- [kipkiruikelly/Triple-Fusion-Engine: `ict_features.py`](https://github.com/kipkiruikelly/Triple-Fusion-Engine/blob/9b0449252f93f499fb606209086982e6edb3d73e/ict_features.py)
- [gibeongideon/mingin: `v5_xau_stack_proposal.py`](https://github.com/gibeongideon/mingin/blob/df9f51d862462e9612b6e095b1629a5449abe3e3/scripts/v5_xau_stack_proposal.py)
- [nitefader/ultimate_trader: `technical.py`](https://github.com/nitefader/ultimate_trader/blob/3f63bdb5cc25e8b56cfb4f21a1d2bb35b34f003e/backend/app/indicators/technical.py)
- [arnisha-dhingra/Deep-Learning-based-Financial-Forecasting: `model_b_v2.py`](https://github.com/arnisha-dhingra/Deep-Learning-based-Financial-Forecasting/blob/03522c0f40579bcef6157224719a4198c20fd1d8/model_b_v2.py)
- [harshitvarma638/mission_one_crore: `indicators.py`](https://github.com/harshitvarma638/mission_one_crore/blob/589b45781e041c913c5702e1111bdeb8485cdcf5/trading_agent/backtest/indicators.py)
- [aaltaay/Nova: `backtest.py`](https://github.com/aaltaay/Nova/blob/5d5388a1db98c6cb9c496456d7a39768f1d7a0da/.cursor/skills/vectorbt-expert/rules/assets/rsi_accumulation/backtest.py)
- [levalencia/agent-god-mode: `backtest.py`](https://github.com/levalencia/agent-god-mode/blob/fa638b97a18ff6d9f26cf0eaf3dfa123531bcc87/organized-skills/vectorbt-expert/rules/assets/rsi_accumulation/backtest.py)
- [kevinkorea324/ultimate-ai-investor: `ultimate_ai_investor_multi_model_alpha_generation_using_market,_sentiment,_and_macroeconomic_signals_(taehun_kim).py`](https://github.com/kevinkorea324/ultimate-ai-investor/blob/205399f942ab626104a9a612357458691e42381e/notebooks/ultimate_ai_investor_multi_model_alpha_generation_using_market%2C_sentiment%2C_and_macroeconomic_signals_%28taehun_kim%29.py)
- [gabrieledemarco/crypto1: `app.py`](https://github.com/gabrieledemarco/crypto1/blob/2616ca9308a23666ec517ce23c4d96dd1914f075/archive/btc_analysis/app.py)
- [rajentrivedi/my-openalgo: `backtest.py`](https://github.com/rajentrivedi/my-openalgo/blob/547f363169abd9afd5ddb05bfc557f57441c0bdb/.opencode/skills/vectorbt-expert/rules/assets/rsi_accumulation/backtest.py)
- [JrBlackRose/shield-mobile: `p27_path2_etf_stack.py`](https://github.com/JrBlackRose/shield-mobile/blob/f95886e3bc54e78f725437411a96d10092d58b68/shield_v4/probes/p27_path2_etf_stack.py)
- [ico1036/intraday_trading: `alpha_dashboard.py`](https://github.com/ico1036/intraday_trading/blob/0a478d8755593d24ee6dff56e202623bb5baa71a/scripts/tools/alpha_dashboard.py)
- [dkim333/cpx-gas: `l48.py`](https://github.com/dkim333/cpx-gas/blob/9263951191ff857bf7360f49ea6b2fc9250ff17f/api/l48.py)
- [brunoarezo/llm-team-agent-research-trading-tesis: `INTR_gdaxi_2h_b66fea53.INVALIDO.py`](https://github.com/brunoarezo/llm-team-agent-research-trading-tesis/blob/aff3790dd3e0ca7f2d0b6326acc620bc4a5066e2/experiment-h3-a1/strategies/code/claude-cli/s297/INTR_gdaxi_2h_b66fea53.INVALIDO.py)
- [s4meer-dev/TON618: `niftybees_rsi_accumulation_backtest.py`](https://github.com/s4meer-dev/TON618/blob/89a5a3e0f551a236ffa18cbbae727f1b479e889d/.agents/plugins/vectorbt-backtesting/examples/niftybees_rsi_accumulation_backtest.py)
- [ckz666/trading-tool: `ml_signal.py`](https://github.com/ckz666/trading-tool/blob/892bfc5821b97a6704dbec622c1f2c9c1b376c6c/ai/ml_signal.py)
- [prajwalmg/Quant_system: `features.py`](https://github.com/prajwalmg/Quant_system/blob/e25181206d68d05fb29a7ed77e411c31c986bc48/signals/features.py)
- [Akhilkanigicharla/kalpa-labs: `scalp15.py`](https://github.com/Akhilkanigicharla/kalpa-labs/blob/1a6574075ab8641a2c67f06c002829287ffcb6d7/07-trading/research/scalp15.py)
- [Snsureshkumar97/NBS: `pro_study.py`](https://github.com/Snsureshkumar97/NBS/blob/7817d883fd888c20ba9acd5aaad90a759299e87b/pro_study.py)
- [chugned/daytrade: `pipeline.py`](https://github.com/chugned/daytrade/blob/c5555c019f205f5fed14ceb92d214a79722bca7b/src/daytrade/features/pipeline.py)
- [tmege/trading-bot-v2: `sweep_eth_v2.py`](https://github.com/tmege/trading-bot-v2/blob/2eef5ab9c6a340fc4a0ffaaacc242c537ebd4b1e/crypto_bot/sweep_eth_v2.py)
- [Rahul-sch/quantalgo: `fvg_sponsorship_backtest.py`](https://github.com/Rahul-sch/quantalgo/blob/7d227fee2cad364aa852192173c578d828fdd213/phase2_sandbox/fvg_sponsorship_backtest.py)
- [Thomas4390/fx_strategies: `multitf_entry_research.py`](https://github.com/Thomas4390/fx_strategies/blob/6448d7c29203d4cc3c1bc455663e51a2c626eab6/src/research/multitf_entry_research.py)
- [eltonaguiar/findtorontoevents_antigravity.ca-archive-2026-05-23: `data_access.py`](https://github.com/eltonaguiar/findtorontoevents_antigravity.ca-archive-2026-05-23/blob/33edcfc15b61e0d873e1597881f43d6a9625c4df/ml_crypto_predictor/researchers/data_access.py)
- [Cabrel10/ADAN: `paper_trading_monitor.py`](https://github.com/Cabrel10/ADAN/blob/296e6a696f76c4db17ec29aeac10ae28c212ea9c/scripts/paper_trading_monitor.py)
- [devC-here/BACKTEST: `searcher.py`](https://github.com/devC-here/BACKTEST/blob/2eac89d7c1d6b22fe0dcbb6b23d7b58c7e2935f9/archive_deprecated/alpha_searcher/searcher.py)
- [kingdemond434-cpu/quant: `families.py`](https://github.com/kingdemond434-cpu/quant/blob/8cc93886f68f69bc43152e575ce26c8177c30fc6/desks/mt5/mt5desk/families.py)
- [eltonaguiar/findtorontoevents_antigravity.ca: `data_access.py`](https://github.com/eltonaguiar/findtorontoevents_antigravity.ca/blob/1274696946a0fd88f9ece04842a16e88434faff0/ml_crypto_predictor/researchers/data_access.py)
- [finlab-python/finlab-notebooks: `financial-quality-signals-backtest.ipynb`](https://github.com/finlab-python/finlab-notebooks/blob/cd058321d41956aa5cca657103ad36768396199c/notebooks/zh/financial-quality-signals-backtest.ipynb)
- [guzus/dr-manhattan: `backtest.ipynb`](https://github.com/guzus/dr-manhattan/blob/7c15fad9ab32749fc7bcc6679ab6a22d9200c328/backtest/backtester/backtest.ipynb)
- [tradingstrategy-ai/getting-started: `02-backtest-accepted-dollar-cap.ipynb`](https://github.com/tradingstrategy-ai/getting-started/blob/a9490641b19d2e0834d8b59a1dedfab8e6755a28/scratchpad/hyperliquid-vov-2nd/02-backtest-accepted-dollar-cap.ipynb)
- [tradingstrategy-ai/trade-executor: `dataset_report_template.ipynb`](https://github.com/tradingstrategy-ai/trade-executor/blob/968437157a2029a07dde3e3cef133e0d10ee63c4/tradeexecutor/backtest/dataset_report_template.ipynb)
- [RomZ99/Stochastic-Processes: `BackTest.ipynb`](https://github.com/RomZ99/Stochastic-Processes/blob/0e6b61010994079505024470dc07ee40087b345d/ML%201/BackTest.ipynb)
- [eervin123/sigma: `signal_generation_testing.ipynb`](https://github.com/eervin123/sigma/blob/e8a992815b054e67723da22a4f59389fbeb12da7/signal_generation_testing.ipynb)
- [amusingfran/physics-to-data-science: `22-honest-backtest.ipynb`](https://github.com/amusingfran/physics-to-data-science/blob/e58f91cfdc3a8fbea8fc5590f58ef343c1f09f4c/notebooks/22-honest-backtest.ipynb)
- [mandipadk/ara: `backtest.ipynb`](https://github.com/mandipadk/ara/blob/410d238c07be00cd93848bb938a1c61325225b6d/notebooks/backtest.ipynb)
- [cl0udy322322-crypto/project2: `backtest.ipynb`](https://github.com/cl0udy322322-crypto/project2/blob/8b1adcd70c07529056e0ff87201e93539ad6aef6/pj2/backtest/backtest.ipynb)
- [taku629/backtest-auditor: `C09_weekly_resample_ffill.py`](https://github.com/taku629/backtest-auditor/blob/5cc9e26300cc7e3a055ede85d5dfed09f91e5590/bench/strategies/C09_weekly_resample_ffill.py)
- [NADIR4/sniper-: `features.py`](https://github.com/NADIR4/sniper-/blob/59d6a58a8b569b72d68eb1c01a72b7ce00d3b650/ml/features.py)
- [viki-m13/bonds: `strategy_rotator.py`](https://github.com/viki-m13/bonds/blob/dc04892e7a3df5044e1d47856442fbd4ac401446/dca/strategy_rotator.py)
- [Abinashadhikari/divine-trader: `backtest.py`](https://github.com/Abinashadhikari/divine-trader/blob/6569650231b17de57f4188d0545d61f007fcb0bd/backtest.py)
- [phenixdk2020/AI-Stock-Scanner: `sector_rs.py`](https://github.com/phenixdk2020/AI-Stock-Scanner/blob/9e86a5b18dffec2657cae779c4de67ec748b59b1/stockscanner/sector_rs.py)
- [manuerc/investing: `indicators.py`](https://github.com/manuerc/investing/blob/8084294d1e228d5e84cef6cda35afe85708ad8dd/signals/indicators.py)
- [lironbm7/quant-agent: `mean_reversion_backtest.py`](https://github.com/lironbm7/quant-agent/blob/6cb48617a1c7441a7202ffc17d7cb2ed12c7a9f9/backtests/mean_reversion_backtest.py)
- [Guillain-RDCDE/Open-Alpha-Lab: `strategy.py`](https://github.com/Guillain-RDCDE/Open-Alpha-Lab/blob/9c6d62f74ed45f4a536ce8a78805e0759cfa1ef5/studies/487-elder-triple-screen/elder_triple_screen/strategy.py)
- [dreanquero-rgb/ptfmanager: `engine.py`](https://github.com/dreanquero-rgb/ptfmanager/blob/7e3308e19f396a0dcc5fa867d6acbb051cfb2263/engine.py)
- [bumpy-croc/ai-trading-bot: `markets_bakeoff.py`](https://github.com/bumpy-croc/ai-trading-bot/blob/3c4509c53c4e806b802973b57bf18e06f88e4227/experiments/markets_bakeoff.py)
- [Paawan-Vala/delta-double-bot: `indicators.py`](https://github.com/Paawan-Vala/delta-double-bot/blob/e8b03d6be71179fd18943574d1bba117fcf2e4e1/backtest/indicators.py)
- [ZachariasHultman/tech_analyze: `frontier.py`](https://github.com/ZachariasHultman/tech_analyze/blob/b514f8cd872708f361b30f71adc28a0a9a67a2c1/analyzer/frontier.py)
- [keonhapark/Logothea: `market_feature_utils.py`](https://github.com/keonhapark/Logothea/blob/8cd80a2c313a3b8f742119543aa2291f795b3fc2/ai-engine/core/market_feature_utils.py)
- [ShaivPandya/talisman: `signal_backtest.py`](https://github.com/ShaivPandya/talisman/blob/60c30c3140c22a0562237312001c4a35c58d6cc5/backtest/signal_backtest.py)
- [wuxingyuenan5-lgtm/Platform_Experiment: `build_huatai_snapshot.py`](https://github.com/wuxingyuenan5-lgtm/Platform_Experiment/blob/a183f7ffae33a2564cba2d59b9e5e82a98dffbca/platform-api/scripts/build_huatai_snapshot.py)
- [crm107-ua/trading: `xsec_lab.py`](https://github.com/crm107-ua/trading/blob/87a7c02e0cb14ab13d843bf528acd32108f0c0bf/research/xsec_lab.py)
- [QuantStrategyLab/HkEquityStrategies: `research_hk_global_etf_tactical_rotation_backtest.py`](https://github.com/QuantStrategyLab/HkEquityStrategies/blob/4a255bae212eeb13083e024af3c9dbd3820b5eac/scripts/research_hk_global_etf_tactical_rotation_backtest.py)
- [todhm/pattern-finder: `weinstein_stage.py`](https://github.com/todhm/pattern-finder/blob/c386e3801e4f9956332b8127d141ee0ca76d9873/backtester/strategy/adapters/weinstein_stage.py)
- [srikarnadella/sp500-screener: `screener.py`](https://github.com/srikarnadella/sp500-screener/blob/0d7bf32e97779a2f7cc9e4578b2082cb5a5183a3/screener.py)
- [MingJunKo/rs-engine: `rs_engine.py`](https://github.com/MingJunKo/rs-engine/blob/539893e5393d6a2ad6e85fb11b1e606d4c2def39/rs_engine.py)

</details>

## 13. Independent evidence for each rule

A fresh sample, asked for after §11 and §12, to say how far each rule can be trusted. The linter was frozen at `c24c626`, and no rule changed while measuring. §14 says what changed afterwards.

**The method was written down before the first search:**

- **Lists** from GitHub's code search: one *neutral* list, from queries on trading research that name none of the patterns, and one for each rule. One file an owner over all lists, no owner from §7, §11 or §12, no tests, and only repositories with a licence file. Each list was ordered by SHA-256 and fixed before any file was fetched.
- **Reading** a list in order until it gave 40 warnings, or to its end.
- **Repeated code counted once**, within a file and between files, and at most three warnings a rule from one owner.
- **Two AI readers judged every warning separately**, without each other's view or the author's. No person did. A warning counts as correct only if both said so.

L0102, L0105 and L0151 fell short of 40, so a second search added files for them under the same rules. That was decided from the counts, before anything was judged. 798 files were read, and 329 warnings from 226 owners were judged. The rows below include the neutral list's warnings.

| Rule | Judged | Correct | 95% lower bound | At least 80%? | Readers disagreed | Actionable |
|---|---:|---:|---:|---|---:|---:|
| L0101 | 50 | 47 (94%) | 83.5% | **yes** | 0 | 6 |
| L0105 | 33 | 33 (100%) | 89.4% | **yes** | 0 | 6 |
| L0153 | 25 | 24 (96%) | 79.6% | no, by a hair | 0 | 23 |
| L0103 | 53 | 43 (81%) | 68.0% | no | 4 | 33 |
| L0104 | 40 | 33 (82%) | 67.2% | no | 0 | 16 |
| L0152 | 40 | 31 (78%) | 61.5% | no | 2 | 14 |
| L0102 | 76 | 23 (30%) | 20.2% | no | 5 | 14 |
| L0151 | 12 | 3 (25%) | 5.5% | no | 0 | 3 |
| **All** | **329** | **237 (72%)** | **66.9%** | **no** | **11** | **115** |
| Neutral list only | 40 | 33 (82%) | 67.2% | no | 3 | 21 |

Counting the 11 disputed warnings as correct changes no answer in the "at least 80%" column.

- **L0102 fails where the rows aren't a time series:** patients, basketball players, houses, one day's stocks. Its searches found a lot of such code, so 30% is harsher than trading research deserves; but on the neutral list, which is trading research, it was right in 5 of 10. The syntax doesn't show what a row is.
- **L0151:** five of its nine wrong warnings are week, month or quarter bins on daily rows, which §3 flags on purpose. Without them it was right in 3 of 7. Only 12 warnings turned up in 119 files, so the figure is rough.
- **L0152 and L0104** are wrong mostly on keys and rows that aren't times (battery charge, genome position, classification thresholds), and L0104 also where the window is shifted afterwards, so that it lands once complete (3).
- **L0103** is wrong mostly where nothing is left to fill (7 of 10, 3 of them disputed).
- **§12's 35 of 35 for L0104 and 10 of 10 for L0152 were too kind.** One reader judged them, and counted at least two windows whose rows weren't times as correct.

The files read, with their commits, are in [`0029-evidence-files.txt`](0029-evidence-files.txt), which says what was sampled and nothing about what was found. Searches 13.1 to 13.9 are the first search's, in the order below, and 13.10 to 13.12 the second's. The lists' SHA-256 are `bc39ce2cab06337504732e05727b524efa6d048078e14c14845449b9a4085865` and, for the second search, `7e3cc6f0f0b16734ada09e3f968fdfd986e3727d7794232332ea956936e5ff45`.

<details><summary>Queries</summary>

The first search:

- neutral: `pandas backtest strategy close returns signal language:python`; `pandas trading strategy moving average close language:"Jupyter Notebook"`; `pandas stock features model predict close volume language:python`; `pandas stock prediction close volume features language:"Jupyter Notebook"`; `pandas momentum factor returns portfolio close language:python`; `pandas pairs trading spread close language:"Jupyter Notebook"`
- L0101: `close shift(-1) signal pandas language:python`; `close shift(-1) pandas stock language:"Jupyter Notebook"`
- L0102: `close mean() std() zscore spread pandas stock language:python`; `"- df.mean()) / df.std()" stock close language:"Jupyter Notebook"`; `fillna(df.mean()) stock close pandas language:python`
- L0103: `bfill() close stock pandas language:python`; `fillna method="bfill" close stock language:"Jupyter Notebook"`; `interpolate() close price pandas returns language:python`
- L0104: `rolling center=True price volume pandas language:python`; `rolling center=True stock price language:"Jupyter Notebook"`
- L0105: `date shift(-1) last bar session pandas close language:python`; `"dt.date.shift(-1)" close language:python`; `"date.shift(-1)" pandas language:"Jupyter Notebook"`
- L0151: `resample last reindex method="ffill" close ema language:python`; `resample("4h") agg reindex ffill close language:python`; `resample("D") merge_asof daily close intraday language:python`; `resample("W") last reindex ffill close language:"Jupyter Notebook"`
- L0152: `merge_asof direction="forward" timestamp price language:python`; `merge_asof direction="nearest" timestamp price language:python`; `merge_asof direction language:"Jupyter Notebook"`
- L0153: `StandardScaler fit_transform train_test_split close stock language:python`; `MinMaxScaler fit_transform close train_size lstm stock language:python`; `MinMaxScaler fit_transform Close stock lstm language:"Jupyter Notebook"`

The second search (two L0102 queries were refused by GitHub's parser, and two for L0151 failed):

- L0102: `(x - x.mean()) / x.std() returns factor pandas language:python`; `min max normalize (df - df.min()) / (df.max() - df.min()) price language:python`; `stats.zscore close returns pandas language:python`; `quantile(0.95) volume close dataframe filter language:python`; `normalize mean std returns price series language:"Jupyter Notebook"`
- L0105: `shift(-1) dt.date last bar of day intraday language:python`; `index.date shift(-1) end of day close intraday language:python`; `next_date shift(-1) dataframe trading language:python`; `"timestamp"].shift(-1) price bars language:python`; `date shift(-1) trades holding period language:"Jupyter Notebook"`
- L0151: `resample 1D last reindex(df.index, method="ffill") language:python`; `htf resample agg reindex ffill trend language:python`; `df_4h resample reindex df.index ffill rsi language:python`; `daily resample("D") last df["daily"] ffill intraday language:python`; `weekly resample("W") reindex ffill sma daily language:python`; `resample("1h") last merge_asof 5min close language:python`; `higher timeframe resample 1h ema reindex method ffill language:python`; `resample("ME") last reindex ffill momentum weights language:python`; `resample("M") last reindex method ffill signal positions language:python`; `daily_close resample reindex ffill minute language:python`; `resample reindex ffill language:"Jupyter Notebook"`; `resample("W-FRI") reindex ffill language:"Jupyter Notebook"`; `multi timeframe resample ffill join close language:"Jupyter Notebook"`

</details>

## 14. Warnings and notes, and a second measurement

**Awaiting the owner's yes.** (Proposed wording)

**Only L0101 and L0105 give warnings.** They are the rules whose precision has a lower bound of at least 80% in §13. The other six give notes, which don't fail a run without `--strict`; that includes L0151's week, month and quarter bins. `WARNS` in `lint.py` is the list. D3's notes for forward returns and labels stay as they are.

**The rules were made more precise from §13's false alarms:**

- **L0102** needs a sign that the rows are a history: a name such as `close` or `returns`, a date index, or something the file does only to ordered rows (`shift`, `rolling`, `resample`...). It loses some real findings on series with other names.
- **L0152** needs a join on the index or on a key named like a time.
- **L0103** leaves out a back-fill that only looks up the first value, and data whose gaps were just dropped.
- **L0104** leaves out a window that is shifted back in the same expression, and rows named like something else than times (`thresholds`, `precisions`).

**They were then measured on code neither they nor their author had seen.** §13's sample was used for tuning, so it isn't quoted for them. The method is §13's, written down first and with one look at each rule. What differs: every query names markets or trading, which is what the linter is for; a list was read until 60 findings of its rule; no list was extended. No owner is in an earlier sample. 674 files were read, and 226 findings from 172 owners were judged by two AI readers each.

| Rule | Judged | Correct | 95% lower bound | At least 80%? | Readers disagreed | Actionable |
|---|---:|---:|---:|---|---:|---:|
| L0103 | 60 | 55 (92%) | 81.6% | yes, narrowly | 0 | 33 |
| L0153 | 42 | 38 (90%) | 77.4% | no | 1 | 37 |
| L0102 | 23 | 19 (83%) | 61.2% | no | 0 | 10 |
| L0104 | 60 | 49 (82%) | 69.6% | no | 8 | 28 |
| L0152 | 38 | 30 (79%) | 62.7% | no | 3 | 11 |
| L0151 | 3 | 1 | 0.8% | no | 0 | 1 |

- **L0103 passes, but stays a note here.** One more wrong finding would have failed it, six rules were tried at once, and its changes removed only one of §13's ten false alarms: most of the gain comes from sampling trading code only. With §13's findings that it still gives, it is right in 98 of 112, a lower bound of 79.9%. Whether that is enough is the owner's decision.
- **L0104 turns on one question.** All eight disputes are centred highs and lows in a function that only reports on the last bar, by when the window is complete. One reader called that right by the letter, the other wrong. Counted as right, the rule is at 57 of 60 and would pass.
- **L0102 is much better on trading code than §13's 30%,** but fires seldom, so its bound is wide. L0151 was found three times in 94 files.
- **Recall** on the 97 files of §11: 13 of 45 actionable instances, one fewer than before. L0102 no longer sees a frame whose name says nothing.

<details><summary>Queries</summary>

Searches 14.1 to 14.6, in this order; five of the 46 queries failed on a page. The lists' SHA-256 is `d4e71ac7a33e78221aec2780262fea093f88c3bf8335dc5fcb9a5e2d9dbde59d`.

1. L0102: `close price zscore mean std spread trading pandas language:python`; `spread.mean() spread.std() zscore cointegration language:python`; `spread.mean() spread.std() zscore pairs trading language:"Jupyter Notebook"`; `fillna mean median stock features close language:python`; `close quantile returns threshold backtest pandas language:python`; `stats.zscore returns stock pandas language:"Jupyter Notebook"`; `normalize close min max stock price dataframe language:"Jupyter Notebook"`
2. L0103: `bfill close prices returns yfinance language:python`; `ffill bfill prices portfolio backtest language:python`; `fillna method bfill stock price language:python`; `interpolate stock price close dataframe language:"Jupyter Notebook"`; `bfill yfinance Close language:"Jupyter Notebook"`; `backfill indicators rsi macd trading language:python`
3. L0104: `swing high rolling center=True trading language:python`; `pivot support resistance rolling center=True close language:python`; `rolling center=True close smoothed trend stock language:"Jupyter Notebook"`; `rolling center=True returns volatility price language:python`; `center=True rolling ohlc fractal language:python`
4. L0151: `resample 1D last reindex ffill btc close backtest language:python`; `resample 4h ema reindex ffill trading strategy language:python`; `resample daily atr reindex ffill intraday strategy language:python`; `resample 1h rsi join ffill 5min candles language:python`; `htf_close resample reindex ffill language:python`; `daily high low resample D map intraday previous day language:python`; `resample W reindex ffill trend filter backtest language:python`; `df_1h resample ema df_5m reindex language:python`; `resample vwap daily reindex futures minute bars language:python`; `regime daily resample reindex hourly ffill crypto language:python`; `multi timeframe resample reindex trading language:"Jupyter Notebook"`; `resample last reindex ffill btc language:"Jupyter Notebook"`
5. L0152: `merge_asof nearest trades quotes price language:python`; `merge_asof forward entry price signal trades language:python`; `merge_asof direction forward earnings stock returns language:python`; `merge_asof nearest option underlying price timestamp language:python`; `merge_asof nearest stock price news date language:python`; `merge_asof forward stock language:"Jupyter Notebook"`; `merge_asof nearest btc price language:python`; `merge_asof direction nearest sentiment close language:"Jupyter Notebook"`
6. L0153: `MinMaxScaler fit_transform close lstm train test split stock language:python`; `StandardScaler fit_transform X train_test_split stock returns direction language:python`; `scaler.fit_transform close training_data_len stock language:"Jupyter Notebook"`; `StandardScaler fit_transform features stock train_test_split language:"Jupyter Notebook"`; `MinMaxScaler bitcoin price fit_transform train_size language:python`; `scaler fit_transform forex train test language:python`; `MinMaxScaler fit_transform crypto train test language:"Jupyter Notebook"`; `PCA fit_transform returns stock train test language:python`

</details>
