# Design: `weir lint`, a lookahead linter for pandas research (LUC-91)

Status: **proposed** (LUC-91, 8 December 2026). Nothing is built. The measurements in §7 come from a throwaway prototype run on public notebooks and scripts. Neither the prototype nor any of that code is committed; the corpus is described by link.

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
| D7 | Weir equivalents | **Each help ends with the Weir form when one exists, and says so when none does**: `lag(x, k)`, `weir.research.forward_returns(prices, k)` for labels, `zscore(x, n)`, `expanding_mean(x)` and `expanding_std(x)`, `ffill(x)`, `fillna(x, value)`, `rolling_mean(x, n)`, `session_close(t, …)`, `timeframe(…)` (0018), and `weir.sweep(…).walk_forward(…)` (0017) for choosing parameters out of sample. A test checks each one, so a help line can't name a function that has been renamed: the signal operators (`lag`, `zscore`, `expanding_mean`, `ffill`, `rolling_mean`, `session_close`, `timeframe`…) are compiled inside a signal, and the research functions, which can't be (`weir.research.forward_returns`, `SweepResult.walk_forward`), are imported and their signatures checked against the help's arguments. | Generated ports (rewrite the notebook as a Weir signal): a translator, not a linter, and wrong translations would carry Weir's name. |
| D8 | Measured precision | **Report two precisions and recall, and gate the build on the first.** *Correct:* the flagged code does what the message says (reads a later row, a full-sample statistic, data the model shouldn't have seen). *Actionable:* the result also reaches a feature, a signal, a fitted model or an evaluation, rather than a label, a chart or a teaching example. The prototype, as first specified, scored 16 of 17 correct and 9 of 17 actionable, and found 9 of the 15 actionable instances (§7.2). After tuning on corpus A, on the held-out corpus B: 6 of 6 correct, 3 of 6 actionable, 3 of 7 found. **Gate for phase 1:** on a fresh corpus C, the lower end of the 95% Clopper–Pearson interval of correct precision is at least 80%, over **at least 40 warnings**, with every rule's fixtures passing. Corpus C is a list of public files fixed before the run, in an order fixed before the run, at least 30 files long; files are linted in that order until 40 warnings have been reported (if the list runs out first, it is extended the same way and the extension recorded). At 40 warnings the gate means at least 38 correct (lower bound 83%; 37 of 40 gives 80% and fails). Actionable precision and recall are measured and printed in the README, not gated. | (a) **Gate on actionable precision:** raising it means dropping correct findings whose use the syntax tree can't see (D3a). (b) **A plain percentage on a fixed number of files:** the prototype's corpora gave 6 to 17 warnings, so on 30 files one finding would decide a 90% gate, and 7 of 7 has an interval of 59–100% (§7.2). |
| D9 | pandas and its look-alikes | **Match by method and keyword names, without type inference.** The same rules then cover polars where the names match (`shift(-1)`, `rolling_mean(…, center=True)`, `fill_null(strategy="backward")`): 9 of the prototype's 21 findings in corpus A were polars expressions (the third edition of *Machine Learning for Algorithmic Trading* is written in polars). | Infer that `x` is a pandas object: needs the imports, the data and the libraries' types, and buys little: every shift, statistic and fill the prototype flagged was on a pandas or polars object. |

## 3. The patterns

Each code's message and `help` reuse the W twin's wording (`expr.py`, `diagnostics.py`), with "rows" for "ticks". "Matched" lists what the build recognises, including the forms the prototype missed (§7.3). "Measured" is the prototype's count on corpora A and B together (§7).

| Code | Twin | Message | Matched | Not matched | Weir equivalent | Measured |
|---|---|---|---|---|---|---|
| **L0101** | W0101 | lookahead bias: this reads data from the future | `.shift(k)`, `.diff(k)`, `.pct_change(k)` where `k` (positional, `periods=` in pandas or `n=` in polars) is a negative literal or written with a unary minus (`-h`, `-(h + 1)`). Forward-return shapes and label names are notes (D3). | A variable that holds a negative number; `np.roll(x, -1)`; `x.iloc[i + 1]` inside a loop; `x[1:]` aligned with `x[:-1]`. | `lag(x, k)`; for labels, `weir.research.forward_returns(prices, k)`, outside the signal | 7 warnings and 7 notes |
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
   = help: in Weir: `weir.research.forward_returns(prices, 5)`, used outside the signal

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
- **Weir equivalents exist:** every signal operator named in a help line is compiled inside a signal, and `forward_returns` and `walk_forward` are imported and their signatures checked (D7).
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

## 10. Questions for the owner

Each has a recommendation; D2, D4–D7 follow from the issue's constraints and are listed in §2 only.

1. **Codes (D1).** A separate `L01xx` family, with L0101–L0105 numbered after their W twins, pandas-only codes from L0151, and `L0100` reserved for the limits text? *Recommendation: yes.* The alternative is to reuse W0101–W0104, which mixes certain compiler errors with heuristic findings.
2. **Notes and suppression (D3).** Should a forward return shaped like a label stay a note that doesn't fail the run, and should suppression use Weir's own comment, `# weir: ignore[L0101]`, rather than `# noqa`? *Recommendation: yes to both.* 8 of the prototype's 14 negative shifts were labels, and `# noqa` is shared with flake8 and Ruff.
3. **Acceptance gate (D8).** A 95% lower bound of at least 80% on correct precision, over at least 40 warnings (at least 38 of 40 correct)? *Recommendation: yes.* A 90% lower bound is possible, but it needs about 35 warnings with no incorrect finding at all, which is stricter than the prototype's evidence supports.
4. **polars (D9).** Should polars be covered by matching names, and should the README say so? *Recommendation: yes.* It costs nothing, and 9 of corpus A's 21 findings were polars code.
5. **Phase 3 candidates.** Which, if any, should be designed further? *Recommendation:* two-sided filters as L0104 and `--warn-unused-ignores`, each after a measurement on a targeted sample. Hold the shuffled `train_test_split` until a measurement shows it can tell time series from other data without types.
