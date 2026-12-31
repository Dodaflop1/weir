# Design: `weir lint`, a lookahead linter for pandas research (LUC-91)

Status: **Approved (owner, 11 Dec 2026)**, with every recommended answer to §10's questions accepted. Phases 1 and 2 are built (§11 and §12); phase 3 is not. §13 and §14 measure each rule. Only L0101 and L0105 give warnings, and the other six rules give notes (§14). §14 and §15 were approved by the owner on 31 December 2026. The measurements in §7 come from a throwaway prototype run on public notebooks and scripts. Neither the prototype nor any of that code is committed; the corpus is described by link.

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
| D4 | Notebooks | **Read `.ipynb` as JSON with the standard library; check code cells only; parse each cell on its own.** IPython magics (`%…`, `!…`, `?`) are blanked so line numbers stay right. A cell that doesn't parse is retried once with Python 2 `print` statements rewritten (62 of the corpus's 1,027 cells needed this), and otherwise reported as `note: cell N not checked` without hiding the rest of the notebook. Cells are read in file order; dataflow rules (L0151, L0153) follow names across cells in that order. Locations print as `path.ipynb:cell N:line:col`, with N the 1-based position among the notebook's code cells. | (a) **Depend on `nbformat`:** a new dependency for reading a JSON list. (b) **Parse the notebook as one module:** one broken cell (3 cells and one script in the corpus didn't parse, one of them holding a real back-fill) would hide every finding. (c) **Execution order** (`execution_count`): many published notebooks have none, and out-of-order execution is a different bug. |
| D5 | Output | **Text by default, SARIF 2.1.0 for CI** (`--format sarif`). The text output follows `diagnostics.render`: header, location, the source line underlined with carets and a label, `help` lines, then the Weir equivalent (§4.2). SARIF is plain JSON, written with `json` from the standard library, and is read by GitHub code scanning (`upload-sarif`), Azure DevOps and other tools that accept the OASIS standard. For a notebook, SARIF reports a line only, with no columns (§4.3); the cell, line and column are in the message. | (a) **GitHub workflow commands** (`::warning file=…`): GitHub only, and nothing else reads them. (b) **JUnit XML:** a test-result format; a finding isn't a test. (c) **Our own JSON:** no CI tool reads it; SARIF carries the same fields. |
| D6 | Where it lives | **A `lint` subcommand of the existing `weir` entry point, and a new module `weir/lint.py` that imports only the standard library** (`ast`, `tokenize`, `json`, `re`, `tomllib`). No new dependency, no pandas. The L explanations live in `weir/lint.py`, and `weir explain` looks in both tables, so the build doesn't edit `diagnostics.py`. A Python API (`weir.lint.lint_paths`, `lint_source`) serves the tests and anyone who wants findings as objects. | (a) **A separate package** (`weir-lint`): a second release to keep in step with the W wording. (b) **A Ruff or flake8 plugin:** Ruff has no Python plugin API, and a flake8 plugin is a dependency on flake8 and can't read notebooks. (c) **Put it in `weir check`:** `check` imports and runs the file, which `lint` must never do (D2). |
| D7 | Weir equivalents | **Each help ends with the Weir form when one exists, and says so when none does**: `lag(x, k)`, `weir.labels.fwd_return(open, h, skip=1)` for forward-return labels (design 0030; it arrives with 0030), `zscore(x, n)`, `expanding_mean(x)` and `expanding_std(x)`, `ffill(x)`, `fillna(x, value)`, `rolling_mean(x, n)`, `session_close(t, …)`, `timeframe(…)` (0018), and `weir.sweep(…).walk_forward(…)` (0017) for choosing parameters out of sample. A test checks each one, so a help line can't name a function that has been renamed: the signal operators (`lag`, `zscore`, `expanding_mean`, `ffill`, `rolling_mean`, `session_close`, `timeframe`…) are compiled inside a signal, and the functions that can't be (`weir.labels.fwd_return`, a label inside a `@weir.training_set` once 0030 is built, and `SweepResult.walk_forward`) are imported and their signatures checked against the help's arguments. | Generated ports (rewrite the notebook as a Weir signal): a translator, not a linter, and wrong translations would carry Weir's name. |
| D8 | Measured precision | **Report two precisions and recall, and gate the build on the first.** *Correct:* the flagged code does what the message says (reads a later row, a full-sample statistic, data the model shouldn't have seen). *Actionable:* the result also reaches a feature, a signal, a fitted model or an evaluation, rather than a label, a chart or a teaching example. The prototype, as first specified, scored 16 of 17 correct and 9 of 17 actionable, and found 9 of the 15 actionable instances (§7.2). After tuning on corpus A, on the held-out corpus B: 6 of 6 correct, 3 of 6 actionable, 3 of 7 found. **Gate for phase 1:** on a fresh corpus C, the lower end of the 95% Clopper–Pearson interval of correct precision is at least 80%, over **at least 40 warnings**, with every rule's fixtures passing. Corpus C is a list of public files fixed before the run, in an order fixed before the run, at least 30 files long; files are linted in that order until 40 warnings have been reported (if the list runs out first, it is extended the same way and the extension recorded). At 40 warnings the gate means at least 38 correct (lower bound 83%; 37 of 40 gives 80% and fails). Actionable precision and recall are measured and printed in the README, not gated. | (a) **Gate on actionable precision:** raising it means dropping correct findings whose use the syntax tree can't see (D3a). (b) **A plain percentage on a fixed number of files:** the prototype's corpora gave 6 to 17 warnings, so on 30 files one finding would decide a 90% gate, and 7 of 7 has an interval of 59–100% (§7.2). |
| D9 | pandas and its look-alikes | **Match by method and keyword names, without type inference.** The same rules then cover polars where the names match (`shift(-1)`, `rolling_mean(…, center=True)`, `fill_null(strategy="backward")`): 9 of the prototype's 21 findings in corpus A were polars expressions. | Infer that `x` is a pandas object: needs the imports, the data and the libraries' types, and buys little: every shift, statistic and fill the prototype flagged was on a pandas or polars object. |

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

The repositories, their commits and the files are in [`0029-evidence-files.txt`](0029-evidence-files.txt), which says what was sampled and nothing about what was found.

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

Seen while labelling, and left out on purpose: models (a GARCH model, a hidden Markov model) fitted on the full history, with no split to find (2 notebooks, which also show the walk-forward or filtered version next to it); smoothed state probabilities, which use later observations, next to filtered ones (1 notebook); models evaluated on their training data (2 notebooks); a regression fitted on the test half of a split (2 scripts); a full-sample mean used as a forecast (1 notebook). Each needs to know what a model's output is used for, which is beyond a syntax tree. They are the reason §1.1 exists.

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

- **The gate is met as D8 words it: the lower bound is 87%.** It isn't met on different code. The 41 warnings repeat each other: they are 21 different lines and the interval above is too narrow. Counting a line that one repository repeats once, the lower bound is 73%.
- **The five wrong ones:** a table of cross-validation results and an array of random draws scaled by their own mean; a fill by the median of one month's companies, grouped by `eom`; and two negative shifts on rows sorted newest first, where they read the past. Phase 2 fixed the draws and `eom`.
- **A borderline case counted as correct:** two shifts inside a 15-bar slice of past bars. They read the next bar's close, but the decision comes after both. Counted as wrong, the gate's figure is 38 of 41, with a lower bound of 80.1%.
- **Recall.** Of the 30 actionable instances of phase 1's patterns in the 97 files, 13 were found (43%; 26–63%). Missed: 9 full-sample means or deviations used as an event threshold, a position size or a bin edge, given through a name or an argument; 5 scalings of features that are fitted with no split in the file (§3, not matched); 2 outlier filters; and 1 shift in another library's own method.

**A second list, for the final linter:** the pandas and polars files, tests left out, of 24 other repositories, mostly libraries and textbooks, ordered the same way and read until 40 different warnings (508 files). **30 of 40 were correct (75%; 59–87%)** and 13 actionable (32%; 19–49%). The wrong ones were made-up rows with no time order in textbooks (5), a `bfill()` that only looks up the first price (2), a `bfill()` that fills a row with its own value, a shuffled price generator, and an index of integer sizes. **This misses the gate's 80%.**

What was sampled, with commits, is in [`0029-evidence-files.txt`](0029-evidence-files.txt): 11.1 is the 379 files of corpus C that were read, the first of its 570, and 11.2 the 508 read of the second list. The SHA-256 of the two whole lists are `05f6164f4182cf1c57d1cda39c3bca737d97e755b61d789fed79a599ddbbd3fc` and `8f461941458acfe37920c72947d75f0661c86d998e639137350f043254717aac`.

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

The files are in [`0029-evidence-files.txt`](0029-evidence-files.txt): 12.1 is the first six queries' and 12.2 the second six's.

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

**Approved by the owner, 31 December 2026.**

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

- **L0103 passes, but stays a note here.** One more wrong finding would have failed it, six rules were tried at once, and its changes removed only one of §13's ten false alarms: most of the gain comes from sampling trading code only. With §13's findings that it still gives, it is right in 98 of 112, a lower bound of 79.9%. The owner decided to keep it a note.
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

## 15. After an independent review

**Approved by the owner, 31 December 2026.**

A review of `6f95dfd7` found faults, all reproduced and fixed, each with a test:

- **One bad file stopped the whole run:** an encoding that refuses to decode, a number with thousands of digits, a notebook whose cells are null, a file name that isn't text. Each now costs its own findings. So does a fault of the linter's own, which is reported on the error stream with exit status 2. Pipes and links to nothing are skipped. A directory that can't be read is reported, with exit status 2.
- **Exponential time.** Following a value through a frame filtered nine times over took 49 seconds. Each value is now followed once.
- **L0101 and L0105 were wrong on common code.** All the shifts of a chain count together, so `x.shift(-1).shift(1)` is silent. With a name among the amounts it is silent only if they cancel, or for `x.shift(n).shift(-1)`. The last sort of the rows decides which way they run, in place and by several keys too; rows reversed twice run forwards again. An index that is shifted moves its timestamps and reads no other row. A column shifted with `freq=`, of dates or of prices, still warns: assigned back, it puts a later row's value on an earlier date.
- **A signal times the next return, stored as a profit,** is a note: `df["pnl"] = df["signal"] * df["ret"].shift(-1)` judges the signal. It takes all of these: a factor named like a return, times one named like a signal or a position, stored under a name that says profit and doesn't say signal, position or feature. Otherwise it stays a warning.
- **Names that hid a warning:** `futures` (the contracts) and `target_position` (what to hold) no longer count as labels, and a frame called `fut` doesn't make its columns labels.
- **Notes:** L0103 is silent only after a `dropna()` without arguments; L0104 only where the shift covers half the window; L0153 also sees `s = StandardScaler().fit(x)`, and trusts targets that are training rows.
- **Output:** escape codes in a source are shown as text, and `--select ""` is refused.

**What this does to the figures.** The files of §11 (corpus C), §12, §13 and §14 were linted again. No finding that had been judged appeared, vanished or changed severity, so every figure in §13 and §14 stands. These files were seen before, so this shows that nothing got worse; it is no new evidence. Among findings nobody had judged, in files read for other rules:

- L0101 gained 6 warnings and 10 notes. All are one pattern that the linter used to miss: rows reversed, accumulated, reversed again and shifted by -1. By the author's own reading they do read later rows.
- 1 L0101 warning became a note (a signal times the next return).
- L0153 gained 2 notes.
