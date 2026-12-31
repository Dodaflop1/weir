"""``weir lint``: find common lookahead mistakes in pandas research code (design 0029).

    weir lint research/ notebook.ipynb

    from weir.lint import lint_paths, lint_source
    findings = lint_paths(["research/"])

It reads a file's text and its syntax tree, and never imports or runs it, so it is safe on code from anywhere. It
finds common patterns written in common ways: a clean run doesn't mean that the code has no lookahead (``weir explain
L0100``). A finding has a code of its own family, ``L01xx``; L0101 to L0105 are the pandas forms of Weir's W0101 to
W0105.

The module uses only the standard library.
"""

from __future__ import annotations

import ast
import bisect
import fnmatch
import functools
import gc
import io
import json
import os
import re
import sys
import tokenize
import warnings
from collections import namedtuple
from dataclasses import dataclass, field

__all__ = ["Finding", "lint_paths", "lint_source"]


@dataclass(frozen=True)
class Finding:
    """One place in the code that matches a pattern.

    ``severity`` is ``"warning"`` or ``"note"``. Lines and columns count from 1, and ``end_col`` is the column after
    the last character. In a notebook, ``cell`` is the position among its code cells, from 1, and lines count within
    the cell; in a script it is None. A cell or script that can't be parsed is a note whose ``code`` is None.
    """

    code: str | None
    severity: str
    message: str
    label: str
    help: tuple
    path: str
    cell: int | None
    line: int
    col: int
    end_line: int
    end_col: int


# --------------------------------------------------------------------------
# Long-form explanations: `weir explain L0101`.
# --------------------------------------------------------------------------
EXPLANATIONS = {
    "L0100": """What `weir lint` can't do.

`weir lint` finds common lookahead patterns written in common ways. It can't
show that code is free of lookahead, and a clean run doesn't mean that. It
reads the syntax tree only, so it can't see:

- values: `shift(k)` with `k = -1` set three cells earlier, or a window
  length read from a file;
- a statistic that gets a name first: `m = close.mean()`, and then
  `(close - m) / s`;
- data: whether a timestamp is a bar's start or end, whether a vendor
  restated history, whether a universe was chosen from today's index members;
- intent: whether a forward return is a label (fine) or a feature
  (lookahead), or whether a full-sample z-score only feeds a chart;
- other code: functions imported from other files or libraries, and cells
  that don't parse;
- mistakes outside its list: a model fitted on the whole history and then
  used as a feature, a two-sided filter, a smoothed (rather than filtered)
  state estimate, an evaluation on the training data.

Porting the signal to Weir is the check without these gaps for what it
covers: the compiler rejects every future read inside a signal, however it
is spelled. L0100 is never a finding.""",
    "L0101": """Lookahead bias in pandas: a negative shift.

`x.shift(-k)`, `x.diff(-k)` and `x.pct_change(-k)` put a value from k rows
later on this row. As a feature or in a trading rule that is information you
would not have had. As a label, or to judge a signal, it is what you want.

So a forward return (`x.shift(-k) / x - 1`, `x.pct_change(k).shift(-k)`,
`x.diff().shift(-k)`), and a shift stored under a name such as `fwd_ret`,
`target` or `y`, is a note and doesn't fail the run. So is this row's
position times the next return, stored as a profit
(`df["pnl"] = df["signal"] * df["ret"].shift(-1)`). Check that it never
reaches a feature or a signal.

In pandas: use `x.shift(k)` for past values, and keep labels in a frame of
their own.
In Weir: `lag(x, k)`. Judge a signal outside it, with
`weir.research.forward_returns(prices, k)`.
Intended? `# weir: ignore[L0101]` on the line.

The same mistake inside a Weir signal is W0101 (`weir explain W0101`).""",
    "L0102": """Lookahead bias in pandas: a statistic over the whole sample.

`(x - x.mean()) / x.std()` scales every row by a mean and a deviation that
include the rows after it. So do `(x - x.min()) / (x.max() - x.min())`,
`x.fillna(x.mean())`, `x > x.quantile(0.9)`, `scipy.stats.zscore(x)` and
scikit-learn's `scale(x)`. Doing it per instrument
(`groupby("ticker").transform(...)`) still reads each instrument's future.

A statistic across instruments at one time is causal and isn't flagged:
`axis=1`, or a `groupby` on a date. Nor is data that nothing says is a
history: a column of prices or returns is, or one the file shifts or rolls.

In pandas: `x.rolling(n).mean()` or `x.expanding().mean()`.
In Weir: `zscore(x, n)`, or `(x - expanding_mean(x)) / expanding_std(x)`.
Only for a chart? `# weir: ignore[L0102]` on the line.

The same mistake inside a Weir signal is W0102 (`weir explain W0102`).

This rule gives notes, not warnings, so it doesn't fail a run: on public code
it was wrong too often, or was right too few times to be sure.""",
    "L0103": """Lookahead bias in pandas: filling a gap from after it.

`bfill()`, `fillna(method="bfill")` and `reindex(method="nearest")` copy a
later value into earlier rows. `interpolate()` draws a line to the value
after the gap, so it reads that value too (only `method="pad"` or `"ffill"`
doesn't).

In pandas: `x.ffill()`, or `x.fillna(value)` with a constant.
In Weir: `ffill(x)` or `fillna(x, value)`.
Intended? `# weir: ignore[L0103]` on the line.

The same mistake inside a Weir signal is W0103 (`weir explain W0103`).

This rule gives notes, not warnings, so it doesn't fail a run: on public code
it was wrong too often, or was right too few times to be sure.""",
    "L0104": """Lookahead bias in pandas: a centred window.

`x.rolling(n, center=True)` puts each window's middle on the row, so half of
the window lies after it.

In pandas: drop `center=True`; the window then ends at the row.
In Weir: `rolling_mean(x, n)` and the other `rolling_*` operators, whose
windows always end at the current tick.
Intended? `# weir: ignore[L0104]` on the line.

The same mistake inside a Weir signal is W0104 (`weir explain W0104`).

This rule gives notes, not warnings, so it doesn't fail a run: on public code
it was wrong too often, or was right too few times to be sure.""",
    "L0105": """Lookahead bias in pandas: reading the next row's date or time.

`date.shift(-1) != date` is the usual way to find a session's last bar. It
reads the next row, which live trading doesn't have yet: when the last bar
closes, nothing says that no bar follows today.

In pandas: compare the row's own time with the session's end, for example
`t.dt.time == time(15, 59)` on one-minute bars that close at 16:00.
In Weir: `session_close(t, "16:00", tz, bar="1h")`, and
`session_open(t, "09:30", tz)` for a session's first bar.
Intended? `# weir: ignore[L0105]` on the line.

The same mistake inside a Weir signal is W0105 (`weir explain W0105`).""",
    "L0151": """Lookahead bias in pandas: a resampled value joined back at its bin's label.

Taking each day's last close with `resample("D").last()` labels the day by its
start, 00:00. Joined back onto the hourly rows, the day's close is on the
00:00 row, a day before it is known. Period-end bins (`"ME"`, `"W"`) are
labelled by their last day at 00:00: on hourly rows that is up to a day early,
and on daily rows it is right only for a decision taken at that day's close.

In pandas: join the daily values after `.shift(1)`, or resample a fixed-length
bin with `label="right", closed="left"`, so that a value lands on the first
row after its bin has closed.
In Weir: `day = timeframe("1D", bar="1h")`, then `day.last(close)`, which is
the last completed day's close on every row.
Intended? `# weir: ignore[L0151]` on the line.

This rule gives notes, not warnings, so it doesn't fail a run: on public code
it was wrong too often, or was right too few times to be sure.""",
    "L0152": """Lookahead bias in pandas: `merge_asof` that joins to a later row.

`pd.merge_asof(a, b, direction="forward")` gives each row of `a` the first
row of `b` at or after its time. `direction="nearest"` does the same whenever
the later row is the nearer one. Only a join on the index, or on a key named
like a time (`on="date"`, `left_on="ts"`), counts: a depth has no later.

In pandas: use `direction="backward"`, the default, on the time each value
was published, not the time it describes.
In Weir: there is no equivalent, because an input is a column on the signal's
own rows. Join backward in pandas before passing it in.
Intended (say, to find the next trade after an order)?
`# weir: ignore[L0152]` on the line.

This rule gives notes, not warnings, so it doesn't fail a run: on public code
it was wrong too often, or was right too few times to be sure.""",
    "L0153": """Lookahead bias in pandas: fitted on data that includes the test period.

A scaler, a PCA or an imputer fitted on every row before the split has seen
the test period: its mean, its range, its directions. So has a model fitted
on the whole table and then scored on a part of it.

In Python: split first, `fit` on the training rows only, and `transform` both
parts. scikit-learn's `Pipeline` with `TimeSeriesSplit` does it for each fold.
In Weir: operators such as `zscore(x, n)` read past rows only. Choose
parameters out of sample with `weir.sweep(...).walk_forward(...)`.
Intended? `# weir: ignore[L0153]` on the line.

This rule gives notes, not warnings, so it doesn't fail a run: on public code
it was wrong too often, or was right too few times to be sure.""",
}

# What `weir explain W0101` points to.
TWINS = {f"W{code[1:]}": code for code in ("L0101", "L0102", "L0103", "L0104", "L0105")}

# One line per code, for SARIF's rules.
RULES = {
    "L0101": "lookahead bias: this reads data from the future",
    "L0102": "lookahead bias: a statistic summarises the whole history, including the future",
    "L0103": "lookahead bias: back-fill copies future values into the past",
    "L0104": "lookahead bias: centred window uses future rows",
    "L0105": "lookahead bias: this reads the next row's timestamp",
    "L0151": "lookahead bias: a resampled value is joined back at its bin's label, before the bin has closed",
    "L0152": "lookahead bias: `merge_asof` joins each row to a later one",
    "L0153": "lookahead bias: fitted on data that includes the test period",
}

# The rules that a run fails on: on public code, the lower end of the 95% interval of their precision is at least 80%
# (design 0029, D8). A finding of any other rule is a note.
WARNS = frozenset(("L0101", "L0105"))

NOTE_L0101 = ("a forward return: fine as a label or for evaluation, a lookahead if it reaches a feature or a signal")

# The Weir form that each help line ends with. The tests compile every one inside a signal (or, for a function that
# can't be in one, check its signature), so a help can't name what doesn't exist.
WEIR_FORMS = {
    "lag": "lag({x}, {k})",
    "forward_returns": "weir.research.forward_returns(prices, {k})",
    "zscore": "zscore({x}, n)",
    "expanding_zscore": "({x} - expanding_mean({x})) / expanding_std({x})",
    "minmax": "({x} - rolling_min({x}, n)) / (rolling_max({x}, n) - rolling_min({x}, n))",
    "fill_mean": "fillna({x}, expanding_mean({x}))",
    "fill_median": "fillna({x}, rolling_median({x}, n))",
    "fill_last": "ffill({x})",
    "fill_value": "fillna({x}, value)",
    "mean": "rolling_mean({x}, n)",
    "std": "rolling_std({x}, n)",
    "var": "rolling_var({x}, n)",
    "median": "rolling_median({x}, n)",
    "min": "rolling_min({x}, n)",
    "max": "rolling_max({x}, n)",
    "quantile": "rolling_quantile({x}, n, q)",
    "session_close": 'session_close(t, "16:00", tz, bar="1h")',
    "session_open": 'session_open(t, "09:30", tz)',
    "timeframe": 'timeframe("1D", bar="1h").last({x})',
    "walk_forward": "weir.sweep(make, data, grid=grid).walk_forward(train=train, test=test)",
}


def _weir(form: str, x: str = "x", k: str = "k") -> str:
    return "`" + WEIR_FORMS[form].format(x=x, k=k) + "`"


# --------------------------------------------------------------------------
# Reading files
# --------------------------------------------------------------------------

@dataclass
class _Unit:
    """A script, or one code cell of a notebook."""

    source: str                         # as written, with "\n" line ends
    cell: int | None = None
    index: int = 0                      # the cell's position among all cells of the file
    tree: ast.Module | None = None
    parsed: str = ""                    # the text that was parsed: magics blanked, print statements rewritten
    error: str | None = None
    lines: list = field(default_factory=list)


class Unreadable(Exception):
    """A path that can't be read as Python or as a notebook."""


_NOT_PYTHON_CELL = re.compile(
    r"%%(?!(?:time|timeit|capture|prun|memit|mprun|lprun|skip|run_and_test|notify|heat)\b)\w")
_MAGIC = re.compile(r"\s*(?:%%?[A-Za-z_]|% (?:matplotlib|load_ext|time|run|pylab|config)\b|!|\?\??\s*[A-Za-z_])|\s*[A-Za-z_][\w.]*\s*\?\??\s*$"
                    r"|\s*[A-Za-z_][\w.\[\]'\", ]*=\s*(?:!|%[A-Za-z_])")


def _blank_magics(source: str) -> str:
    """IPython's lines become ``pass`` at the same indentation, so that line numbers hold."""
    out, continued = [], False
    for line in source.split("\n"):
        if continued or _MAGIC.match(line):
            continued = line.rstrip().endswith("\\")
            out.append(line[:len(line) - len(line.lstrip())] + "pass")
        else:
            out.append(line)
    return "\n".join(out)


def _rewrite_prints(source: str) -> str:
    """Python 2's ``print x`` as ``print(x)``. The space becomes the bracket, so columns hold."""
    lines = source.split("\n")
    edits, open_at, fresh, depth, last = [], None, True, 0, None

    def close(end):
        edits.append((*open_at, "("))
        edits.append((*end, ")"))
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type in (tokenize.NL, tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT):
                continue
            ends = tok.type in (tokenize.NEWLINE, tokenize.ENDMARKER) or (tok.string == ";" and not depth)
            if ends:
                if open_at is not None:
                    close(last.end)
                open_at, fresh = None, True
                last = tok
                continue
            if tok.type == tokenize.OP:
                depth += (tok.string in "([{") - (tok.string in ")]}")
            if last is not None and last.string == "print" and last.type == tokenize.NAME and starts:
                space = lines[last.end[0] - 1][last.end[1]:last.end[1] + 1]
                if tok.start[0] == last.end[0] and space in (" ", "\t") and (
                        tok.type != tokenize.OP or tok.string in ("{", "[")):
                    open_at = last.end
            starts, fresh = fresh, tok.string == ":" and not depth
            last = tok
    except (tokenize.TokenError, SyntaxError, IndentationError, IndexError):
        pass
    for row, col, text in sorted(edits, reverse=True):
        line = lines[row - 1]
        lines[row - 1] = line[:col] + text + line[col + (text == "("):]
    return "\n".join(lines)


def _parse(unit: _Unit, notebook: bool) -> None:
    def attempt(text):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")     # an invalid escape in someone's string
            unit.tree = ast.parse(text)
        unit.parsed = text
    text, first = unit.source, None
    tries = [lambda t: t] + ([_blank_magics] if notebook else []) + [_rewrite_prints]
    for change in tries:
        try:
            text = change(text)
            attempt(text)
            break
        except SyntaxError as e:
            first = f"{e.msg}, line {e.lineno}" if e.lineno else str(e.msg)
        except (ValueError, RecursionError, MemoryError) as e:
            first = str(e) or type(e).__name__
    else:
        unit.error = first
    unit.lines = unit.source.split("\n")


def _newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _code_cells(book) -> list:
    """``(position among the file's cells, source)`` of each code cell, in file order. Reads nbformat 3 too."""
    if not isinstance(book, dict):
        raise Unreadable("not a notebook")
    cells = book.get("cells")
    if cells is None and isinstance(book.get("worksheets"), list):
        cells = [c for sheet in book["worksheets"] if isinstance(sheet, dict) for c in sheet.get("cells") or []]
    if not isinstance(cells, list):
        raise Unreadable("not a notebook: it has no cells")
    found = []
    for i, cell in enumerate(cells):
        if isinstance(cell, dict) and cell.get("cell_type") == "code":
            source = cell.get("source", cell.get("input", ""))
            if isinstance(source, list):
                source = "".join(s for s in source if isinstance(s, str))
            found.append((i, source if isinstance(source, str) else ""))
    return found


def _language(book) -> str:
    meta = book.get("metadata") if isinstance(book.get("metadata"), dict) else {}
    for part, key in (("language_info", "name"), ("kernelspec", "language")):
        value = meta.get(part)
        if isinstance(value, dict) and isinstance(value.get(key), str):
            return value[key].lower()
    return "python"


def _without_gc(function):
    """Python's garbage collector looks through a long file's tree again and again as it grows, a fifth of the time, and
    finds nothing: it waits until the file is done."""
    @functools.wraps(function)
    def run(*args):
        if not gc.isenabled():
            return function(*args)
        gc.disable()
        try:
            return function(*args)
        finally:
            gc.enable()
    return run


class _File:
    """A file's units and, for its rules, what its names are."""

    @_without_gc
    def __init__(self, path: str, text: str, notebook: bool):
        self.path, self.text, self.notebook = path, text, notebook
        self.other_language = None
        if notebook:
            try:
                book = json.loads(text)
            except (ValueError, RecursionError) as e:
                raise Unreadable(f"not a notebook: {e}") from None
            cells = _code_cells(book)
            language = _language(book)
            if not language.startswith(("python", "ipython", "sage")):
                self.other_language, cells = language, []
            self.units = [_Unit(_newlines(src), n, i) for n, (i, src) in enumerate(cells, 1)]
            for u in self.units:
                if _NOT_PYTHON_CELL.match(u.source.lstrip()):
                    u.source = re.sub(r"[^\n]+", "", u.source)      # a cell in another language
        else:
            self.units = [_Unit(_newlines(text))]
        for u in self.units:
            _parse(u, notebook)
        self._read_names()
        self.calls = [(u, n, _method(n)) for u, n in self.nodes if type(n) is ast.Call]
        # (scope, name) of what the file shifts, rolls, resamples...: its rows are in order
        self.ordered = {(self.scope(n), _root(n.func.value)) for _, n, name in self.calls if name in _ORDERED}
        self.sorted_in_place: dict = {}     # (scope, name) -> its `x.sort_values(..., inplace=True)` calls
        for _, n, name in self.calls:
            if name in _SORTS and _const(_kw(n, "inplace")) is True and isinstance(n.func.value, ast.Name):
                self.sorted_in_place.setdefault((self.scope(n), n.func.value.id), []).append(n)

    @classmethod
    def read(cls, path: str) -> "_File":
        notebook = path.endswith(".ipynb")
        try:
            with open(path, "rb") as f:
                data = f.read()
            encoding = "utf-8-sig" if notebook else tokenize.detect_encoding(io.BytesIO(data).readline)[0]
            return cls(path, data.decode(encoding), notebook)
        except OSError as e:
            raise Unreadable(e.strerror or str(e)) from None
        except (SyntaxError, ValueError, LookupError) as e:      # a UnicodeError is a ValueError
            raise Unreadable(str(e)) from None

    # --- names --------------------------------------------------------------------
    def _read_names(self) -> None:
        """Parents, scopes, imports and the values each name is given, over all cells in file order."""
        self.parent: dict = {}
        self.nodes: list = []               # (unit, node) of the calls, operations and comparisons, in file order
        self.assigned: list = []            # (unit, `a = b`), in file order
        self.modules: dict = {}             # a name an `import` bound -> the module's dotted name
        self.imported: dict = {}            # a name a `from x import y` bound -> "x.y"
        self.bound: dict = {}               # (scope, name) -> [(position, kind, value)]
        self.defs: dict = {}                # a function's name -> its def nodes
        self.uses: dict = {}                # a name -> the Name nodes that read it
        self.places = {id(u.tree): u.index for u in self.units if u.tree is not None}
        self.indexed: dict = {}             # a frame's name -> the key it was indexed by, `set_index(...)`
        for unit in self.units:
            if unit.tree is None:
                continue
            stack, parent, uses, nodes = [unit.tree], self.parent, self.uses, self.nodes
            pop, push = stack.pop, stack.append
            while stack:                    # depth first, so in file order: 100,000 nodes in a long file
                node = pop()
                kind = type(node)
                if kind is ast.Name:
                    if type(node.ctx) is ast.Load:
                        if node.id in uses:
                            uses[node.id].append(node)
                        else:
                            uses[node.id] = [node]
                    continue
                if kind in _CHECKED:
                    nodes.append((unit, node))
                if kind in _BINDING or kind is ast.Call and _method(node) == "set_index":
                    self._note(unit, node)
                for name in _CHILDREN[kind][1]:
                    value = getattr(node, name, None)
                    if type(value) is list:
                        for child in reversed(value):
                            if isinstance(child, ast.AST):
                                parent[child] = node
                                push(child)
                    elif type(value) is ast.Constant:       # nothing below it
                        parent[value] = node
                    elif isinstance(value, ast.AST):
                        parent[value] = node
                        push(value)

    def _note(self, unit, node) -> None:
        at, scope = (unit.index, getattr(node, "lineno", 0)), self.scope(node)
        if isinstance(node, ast.Import):
            for a in node.names:
                self.modules[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                self.imported[a.asname or a.name] = f"{node.module or ''}.{a.name}"
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self.defs.setdefault(node.name, []).append(node)
        elif isinstance(node, ast.Assign):
            self.assigned.append((unit, node))
            for target in node.targets:
                self._bind(target, node.value, at, scope)
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
            self._bind(node.target, node.value, at, scope)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            self._bind_each(node.target, node.iter, at, scope)
        elif isinstance(node, ast.comprehension):
            at = (unit.index, node.target.lineno)
            self._bind_each(node.target, node.iter, at, scope)
        elif isinstance(node, ast.Call) and _method(node) == "set_index" and node.args:
            root = _root(node.func.value)
            if root:
                self.indexed[root] = node.args[0]
                stmt = self.statement(node)
                if isinstance(stmt, ast.Assign):
                    for target in stmt.targets:
                        if isinstance(target, ast.Name):
                            self.indexed[target.id] = node.args[0]

    def _bind(self, target, value, at, scope) -> None:
        if isinstance(target, ast.Name):
            self.bound.setdefault((scope, target.id), []).append((at, "=", value))
        elif isinstance(target, (ast.Tuple, ast.List)):
            same = isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(target.elts)
            for i, t in enumerate(target.elts):
                if same:
                    self._bind(t, value.elts[i], at, scope)
                elif isinstance(t, ast.Name):
                    self.bound.setdefault((scope, t.id), []).append((at, i, value))

    def _bind_each(self, target, iterable, at, scope) -> None:
        names = target.elts if isinstance(target, (ast.Tuple, ast.List)) else [target]
        for i, t in enumerate(names):
            if isinstance(t, ast.Name):
                kind = ("each", i if len(names) > 1 else None)
                self.bound.setdefault((scope, t.id), []).append((at, kind, iterable))

    def scope(self, node):
        """The function or lambda a node is in, or None."""
        parent = self.parent.get
        node = parent(node)
        while node is not None and type(node) not in _FUNCTIONS:
            node = parent(node)
        return node

    def binding(self, name: ast.Name):
        """What the name was last given before this use: ``(kind, value)``; ``("param", function)`` for an argument
        never given anything else; or None."""
        scope, position, own = self.scope(name), self.position(name), True
        while True:
            given = self.bound.get((scope, name.id), ())
            last = bisect.bisect_right(given, position, key=lambda b: b[0]) if own and given else len(given)
            for _, kind, value in (given[i] for i in range(last - 1, -1, -1)) if last else ():
                # `x = x.rolling(5)`: the x on the right is the one before it
                if not own or isinstance(kind, tuple) or not self.inside(name, value):
                    return kind, value
            if scope is None:
                return None
            a = scope.args
            if name.id in {p.arg for p in (*a.posonlyargs, *a.args, *a.kwonlyargs)}:
                return "param", scope
            scope, own = self.scope(scope), False

    def position(self, node) -> tuple:
        """Where it is: the cell's place in the file, and the line."""
        if not self.notebook:
            return 0, node.lineno
        return self.places.get(id(self.top(node)), 0), node.lineno

    def top(self, node):
        while node in self.parent:
            node = self.parent[node]
        return node

    def inside(self, node, ancestor) -> bool:
        while node is not None:
            if node is ancestor:
                return True
            node = self.parent.get(node)
        return False

    def statement(self, node):
        while not isinstance(node, ast.stmt) and node in self.parent:
            node = self.parent[node]
        return node

    def dotted(self, node) -> str | None:
        """``scipy.stats.zscore`` for the function that ``stats.zscore`` or an imported ``zscore`` names."""
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name):
            return None
        root = self.modules.get(node.id) or self.imported.get(node.id)
        return ".".join([root, *reversed(parts)]) if root else None

    def is_module(self, node) -> bool:
        """Whether ``node.f(...)`` calls a module's function rather than an object's method."""
        while isinstance(node, ast.Attribute):
            node = node.value
        if not isinstance(node, ast.Name):
            return False
        return node.id in self.modules or self.imported.get(node.id) in _KNOWN_MODULES


_FUNCTIONS = frozenset((ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
_BINDING = _FUNCTIONS | {ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.NamedExpr, ast.For, ast.AsyncFor,
                         ast.comprehension}
_CHECKED = frozenset((ast.Call, ast.BinOp, ast.Compare))


class _Children(dict):
    """A node's type -> the fields that can hold nodes, first to last and last to first. Without the operators and
    ``ctx``, which no rule looks for."""

    _NO_NODES = frozenset(("ctx", "op", "ops", "id", "attr", "arg", "kind", "type_comment"))

    def __missing__(self, kind):
        fields = () if kind is ast.Constant else tuple(f for f in kind._fields if f not in self._NO_NODES)
        self[kind] = fields, fields[::-1]
        return self[kind]


_CHILDREN = _Children()


def _walk(node) -> list:
    """The nodes of ``ast.walk``, in its order, without the operators."""
    out = [node]
    for node in out:                        # it grows on the way
        for name in _CHILDREN[type(node)][0]:
            value = getattr(node, name, None)
            if type(value) is list:
                out += [v for v in value if isinstance(v, ast.AST)]
            elif isinstance(value, ast.AST):
                out.append(value)
    return out


_KNOWN_MODULES = {"scipy.stats", "scipy.ndimage", "scipy.interpolate", "scipy.signal", "torch.nn.functional",
                  "torch.nn", "sklearn.preprocessing", "scipy.ndimage.interpolation"}


# --------------------------------------------------------------------------
# Small questions about expressions
# --------------------------------------------------------------------------

def _plain(node) -> str | None:
    """What ``ast.unparse`` gives for ``x``, ``df.x`` and ``df["x"]``, at a tenth of the time; None for the rest."""
    kind = type(node)
    if kind is ast.Name:
        return node.id
    if kind is ast.Attribute:
        of = _plain(node.value)
        return of and f"{of}.{node.attr}"
    if kind is ast.Subscript and type(node.slice) is ast.Constant and type(node.slice.value) is str and not node.slice.kind:
        of = _plain(node.value)
        return of and f"{of}[{node.slice.value!r}]"
    return None


def _unparse(node) -> str:
    """``ast.unparse``, also for a number too long to write in decimal."""
    plain = _plain(node)
    if plain is not None:
        return plain
    try:
        return ast.unparse(node)
    except ValueError:
        return f"<{type(node).__name__} {id(node)}>"


def _method(node) -> str | None:
    """``"shift"`` for ``anything.shift(...)``."""
    return node.func.attr if type(node) is ast.Call and type(node.func) is ast.Attribute else None


def _kw(call: ast.Call, name: str):
    return next((k.value for k in call.keywords if k.arg == name), None)


def _const(node):
    if type(node) is ast.Constant:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant) \
            and isinstance(node.operand.value, (int, float)):
        return -node.operand.value
    return None


def _digits(number) -> str:
    try:
        return str(number)
    except ValueError:                      # more digits than Python writes
        return "very many"


def _number(node) -> bool:
    value = _const(node)
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _across(call: ast.Call, place: int | None = None) -> bool:
    """Whether the call works along the columns (``axis=1``), so on one row at a time."""
    axis = _kw(call, "axis")
    if axis is None and place is not None and len(call.args) > place:
        axis = call.args[place]
    if axis is None:
        return False
    return _const(axis) in (1, -1, 2, "columns") or isinstance(axis, ast.Tuple)


def _root(node) -> str | None:
    """``df`` for ``df["a"].x.rolling(5)``."""
    while True:
        if isinstance(node, (ast.Attribute, ast.Subscript, ast.Starred)):
            node = node.value
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            node = node.func.value
        else:
            return node.id if isinstance(node, ast.Name) else None


def _chain(node) -> list:
    """The node and its receivers, outermost first: ``a.b(1).c`` gives ``a.b(1).c``, ``a.b(1)``, ``a``."""
    out = []
    while True:
        out.append(node)
        if isinstance(node, (ast.Attribute, ast.Subscript)):
            node = node.value
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            node = node.func.value
        else:
            return out


# Methods that give back the same values in another container.
_SAME_VALUES = {"dropna", "astype", "copy", "to_numpy", "to_frame", "squeeze", "reset_index", "ravel", "flatten",
                "reshape", "groupby", "group_by", "over", "alias", "cast", "drop_nulls", "sort_index"}


def _peel(node):
    while True:
        if _method(node) in _SAME_VALUES:
            node = node.func.value
        elif isinstance(node, ast.Attribute) and node.attr == "values":
            node = node.value
        else:
            return node


def _key(node) -> str:
    """A text that is equal for two spellings of one column: ``df.a``, ``df["a"]``, ``df["a"].values``."""
    node = _peel(node)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_key(node.value)}[{node.attr!r}]"
    if isinstance(node, ast.Subscript):
        return f"{_key(node.value)}[{_unparse(node.slice)}]"
    return _unparse(node)


def _column(node):
    """``(frame, key)`` when the node is a plain name, a column or a list of columns; else None."""
    node = _peel(node)
    if isinstance(node, ast.Name):
        return node.id, None
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id != "self":
        return node.value.id, node.attr
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        s = node.slice
        if isinstance(s, (ast.Name, ast.JoinedStr, ast.List)) or isinstance(_const(s), str):
            return node.value.id, _unparse(s) if _const(s) is None else _const(s)
    return None


def _short(node) -> str:
    """A name for the value in a Weir expression: ``ret`` for ``df["ret"]``."""
    node = _peel(node)
    name = None
    if isinstance(node, ast.Name):
        name = node.id
    elif isinstance(node, ast.Attribute):
        name = node.attr
    elif isinstance(node, ast.Subscript):
        name = _const(node.slice)
    elif isinstance(node, ast.Call) and len(node.args) == 1:        # pl.col("ret")
        name = _const(node.args[0])
    return name if isinstance(name, str) and re.fullmatch(r"[A-Za-z_]\w{0,24}", name) else "x"


def _text(node) -> str:
    """The value in a pandas expression, if it is short."""
    text = _unparse(_peel(node)).replace("'", '"')
    return text if len(text) <= 40 and "\n" not in text else "x"


_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")


@functools.lru_cache(maxsize=4096)
def _words(name: str) -> tuple:
    """``("fwd", "ret", "5")`` for ``fwd_ret5`` and ``FwdRet5``."""
    return tuple(w.lower() for w in _WORD.findall(name))


_LABEL_WORD = re.compile(r"(?:fwd|forward|future|fut|target|label|outcome).*|y|lead|leads|next|tomorrow|ahead")


# `target_position` is what to hold, not what to predict.
_HOLDING_WORDS = {"position", "positions", "weight", "weights", "size", "sizes", "allocation", "allocations",
                  "exposure", "quantity", "qty", "shares", "leverage"}
_POSITION_WORDS = {"signal", "signals", "position", "positions", "pos", "weight", "weights", "holding", "holdings", "side",
                   "direction", "exposure"}
_PROFIT_WORDS = {"pnl", "profit", "profits", "strategy", "strat", "equity", "performance", "perf"}


@functools.lru_cache(maxsize=4096)
def _is_label_name(name: str) -> bool:
    words = _words(name)
    return _HOLDING_WORDS.isdisjoint(words) and any(
        _LABEL_WORD.fullmatch(w) and w != "futures" for w in words)     # futures: the contracts


_TIME_WORDS = {"date", "dates", "datetime", "time", "times", "timestamp", "timestamps"}


@functools.lru_cache(maxsize=4096)
def _is_date_key(name: str) -> bool:
    """A `groupby` key that puts the rows of one time together."""
    words = _words(name)
    if "of" in words:           # day_of_week: every Monday together, the future ones too
        return False
    return any(w in _TIME_WORDS or w in ("day", "period", "month", "eom") or w.endswith(("date", "datetime", "timestamp"))
               for w in words)


@functools.lru_cache(maxsize=4096)
def _is_time_name(name: str) -> bool:
    """A column that holds a date or a time: its last word says so."""
    words = [w for w in _words(name) if not w.isdigit()]
    return bool(words) and (words[-1] in _TIME_WORDS | {"day", "session"} or
                            words[-1].endswith(("datetime", "timestamp")))


_TRAIN = re.compile(r"(?:x|y|df|data)?train(?:ing)?(?:val|valid)?|tr|insample|calibration")


@functools.lru_cache(maxsize=4096)
def _is_train_name(name: str | None) -> bool:
    if not name:
        return False
    words = _words(name)
    return any(_TRAIN.fullmatch(w) for w in words) or \
        any(a == "in" and b == "sample" for a, b in zip(words, words[1:]))


def _string_key(node) -> str | None:
    """A key's text; for an f-string, its fixed parts."""
    if isinstance(node, ast.JoinedStr):
        return "_".join(str(v.value) for v in node.values if isinstance(v, ast.Constant))
    value = _const(node)
    return value if isinstance(value, str) else None


# --------------------------------------------------------------------------
# What a statistic is taken over
# --------------------------------------------------------------------------
_STATS = {"mean", "std", "var", "median", "min", "max", "quantile"}
_NP_STATS = {**{s: s for s in _STATS}, **{f"nan{s}": s for s in _STATS}, "average": "mean", "amin": "min",
             "amax": "max", "percentile": "quantile", "nanpercentile": "quantile"}
_WINDOWS = {"rolling", "expanding", "ewm", "resample", "group_by_dynamic", "groupby_dynamic", "rolling_mean",
            "rolling_std", "rolling_max", "rolling_min", "rolling_median", "rolling_quantile", "rolling_var", "ewm_mean",
            "cummax", "cummin", "head", "tail", "truncate", "sample", "iterrows", "itertuples", "xs", "transpose",
            "last", "first", "nlargest", "nsmallest"}

# What isn't a history, by its name: a table of a grid's results, an agent's rewards, random draws.
_NO_HISTORY = {"reward", "rewards", "advantage", "advantages", "adv", "loss", "losses", "result", "results", "params",
               "rand", "random", "randn", "noise", "simulated", "hist", "histogram", "threshold", "thresholds",
               "precision", "precisions", "recall", "recalls"}

# What a market's history is called, and what is only done to rows in order.
_MARKET = {"close", "open", "high", "low", "price", "prices", "px", "ret", "rets", "return", "returns", "spread", "bid",
           "ask", "equity", "pnl", "nav", "ohlc", "ohlcv", "vwap", "rsi", "macd", "atr", "ema", "sma", "momentum",
           "volatility", "volume", "drawdown", "yield", "yields", "features", "indicators", "signals"}
_ORDERED = {"shift", "rolling", "pct_change", "diff", "ewm", "expanding", "resample", "ffill", "bfill", "cumsum", "cumprod",
            "interpolate", "asfreq", "merge_asof", "tz_localize", "tz_convert"}
_SORTS = ("sort_index", "sort_values", "sort")

_Stat = namedtuple("_Stat", "node name shown of")        # `.mean()` as shown; `of`: what it is taken over


def _remembered(method):
    """Each question about a node is answered once: asked again at every name on the way, the work would double."""
    @functools.wraps(method)
    def ask(self, node, depth=0):
        key = method.__name__, id(node), depth
        if key not in self.answers:
            self.answers[key] = False               # a name that leads back to itself
            self.answers[key] = method(self, node, depth)
        return self.answers[key]
    return ask


class _Rules:
    """The rules that look at one place at a time (design 0029, §5)."""

    def __init__(self, file: _File):
        self.file = file
        self.found: list = []           # (unit, node, code, severity, message, label, help)
        self.answers: dict = {}         # what `_remembered` has answered
        self.done: set = set()          # statistics already in a finding

    def run(self) -> list:
        names, compared = {"merge_asof", *self.file.imported, *self.file.modules}, []
        for unit, node in self.file.nodes:
            self.unit = unit
            kind = type(node)
            if kind is ast.Compare:
                compared.append((unit, node))
            elif kind is ast.BinOp:
                if type(node.op) is ast.Div:
                    self.standardised(node)
            elif type(node.func) is ast.Attribute:
                name = node.func.attr
                for rule in self._BY_METHOD.get(name, ()):
                    rule(self, node)
                if name.startswith("rolling_"):
                    self.centred(node)
            elif type(node.func) is ast.Name and node.func.id in names:
                self.asof(node)
                self.scaled(node)
        for unit, node in compared:         # after the z-scores: `(x - x.mean()) / x.std() > 2` is one finding
            self.unit = unit
            self.compared(node)
        return self.found

    def report(self, node, code, message, label, help, severity="warning") -> None:
        severity = severity if code in WARNS else "note"
        self.found.append((self.unit, node, code, severity, message, label, tuple(help)))

    # --- L0101 and L0105 ------------------------------------------------------------
    @staticmethod
    def negative(node) -> str | None:
        """How far a negative number reaches, as text: ``5`` for ``-5``, ``h`` for ``-h``; None if it isn't one."""
        if _number(node):
            return _digits(-_const(node)) if _const(node) < 0 else None
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            inner = node.operand
            if isinstance(inner, ast.UnaryOp) or _number(inner):
                return None                     # -(-1)
            return _unparse(inner)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for a, b in ((node.left, node.right), (node.right, node.left)):
                if _const(a) == -1 and not _number(b) and _Rules.negative(b) is None:
                    return _unparse(b)       # -1 * h
        return None

    _MOVES = ("shift", "diff", "pct_change")

    def rows(self, call):
        """The number of rows a ``shift``, ``diff`` or ``pct_change`` is given, or None."""
        if _method(call) not in self._MOVES or self.file.is_module(call.func.value) or _across(call):
            return None
        return call.args[0] if call.args else _kw(call, "periods") or _kw(call, "n")

    def reach(self, call) -> str | None:
        """How many rows ahead the value of a ``shift``, ``diff`` or ``pct_change`` lies, as text, with the other shifts
        in its chain counted: ``x.shift(-1).shift(1)`` reads no later row."""
        k = self.rows(call)
        if k is None or self.negative(k) is None or self.newest_first(call.func.value):
            return None
        chain, up = [], call
        while up is not None:                       # the calls around it...
            call_, up = up, self.around(up)
            chain.append(call_)
        if any((n := self.rows(c)) is not None and self.negative(n) is not None for c in chain[1:]):
            return None                             # the outer one is the one to report
        inner = _peel(call.func.value)
        while _method(inner) in self._MOVES:        # ...and inside it
            chain.append(inner)
            inner = _peel(inner.func.value)
        number, ahead, back = 0, [], []
        for c in chain:
            n = self.rows(c)
            if n is None:
                if _method(c) == "shift" and not c.args and not c.keywords:
                    number -= 1                     # shift() is shift(1)
                continue
            text = self.negative(n)
            if _method(c) != "shift" and text is None:
                continue                            # diff(3) reads this row and one before it
            if _number(n):
                number -= _const(n)
            else:
                (back if text is None else ahead).append(text or _unparse(n))
        for text in list(ahead):
            if text in back:
                ahead.remove(text)
                back.remove(text)
        if not ahead and number <= (1 if back else 0):      # x.shift(n).shift(-1): back, for any n from 1
            return None
        text = " + ".join([*ahead, *([_digits(number)] if number > 0 else [])])
        return " - ".join([text, *back, *([_digits(-number)] if number < 0 else [])])

    def around(self, node):
        """The ``shift``, ``diff`` or ``pct_change`` called on this value; None if something else is done to it first."""
        while True:
            up = self.file.parent.get(node)
            call = self.file.parent.get(up)
            if isinstance(up, ast.Attribute) and isinstance(call, ast.Call) and call.func is up and (
                    up.attr in self._MOVES or up.attr in _SAME_VALUES):
                if up.attr in self._MOVES:
                    return call
                node = call
            else:
                return None

    def newest_first(self, node, depth=0) -> bool:
        """Whether the rows run backwards in time, by the last thing that ordered them: ``x[::-1]``,
        ``sort_index(ascending=False)``, ``x.sort_values("date", ascending=False, inplace=True)``."""
        turned = False
        for part in _chain(node):
            if isinstance(part, ast.Subscript) and isinstance(part.slice, ast.Slice) and part.slice.step is not None \
                    and _number(part.slice.step) and _const(part.slice.step) < 0:
                turned = not turned
            elif _method(part) in _SORTS:
                return self.descending(part) != turned
            elif isinstance(part, ast.Name) and depth < 4:
                given = self.file.binding(part)
                here = self.file.position(part)
                made = self.file.position(given[1]) if given and given[0] == "=" and hasattr(given[1], "lineno") else (-1, 0)
                sorts = [c for c in self.file.sorted_in_place.get((self.file.scope(part), part.id), ())
                         if made <= self.file.position(c) < here]
                if sorts:
                    return self.descending(sorts[-1]) != turned
                if given and given[0] == "=":
                    return self.newest_first(given[1], depth + 1) != turned
        return turned

    @staticmethod
    def descending(sort) -> bool:
        """The order a sort leaves the times in: its time key's, or its last key's."""
        for name, down in (("ascending", False), ("descending", True)):
            order = _kw(sort, name)
            if isinstance(order, (ast.List, ast.Tuple)) and order.elts:
                by = sort.args[0] if sort.args else _kw(sort, "by")
                keys = [_string_key(k) for k in by.elts] if isinstance(by, (ast.List, ast.Tuple)) else []
                times = [i for i, k in enumerate(keys) if k and _is_time_name(k) and i < len(order.elts)]
                order = order.elts[times[0] if times else -1]
            if order is not None:
                return _const(order) is down
        return False

    def shift(self, call) -> None:
        k = self.reach(call)
        if k is None:
            return
        rows = f"{k} row{'' if k == '1' else 's'}"
        of = call.func.value
        ignore = "`# weir: ignore[{}]`"
        if self.is_index(of):
            return                                  # it moves the timestamps themselves, and reads no other row
        if self.is_time(of):
            self.report(call, "L0105", "lookahead bias: this reads the next row's timestamp",
                        f"the date or time {rows} ahead",
                        ["whether the next row starts a new day is only known once it arrives",
                         "compare the row's own time with the session's end instead",
                         f"in Weir: {_weir('session_close')}, or {_weir('session_open')} for a session's first bar",
                         "if this is intended: " + ignore.format("L0105")])
            return
        x, digits = _short(of), k if re.fullmatch(r"\w+", k) else "k"
        judge = f"{_weir('forward_returns', k=digits)}, outside the signal"
        if self.is_forward_return(call) or any(map(_is_label_name, self.stored_under(call))) or self.is_profit(call):
            self.report(call, "L0101", NOTE_L0101, f"value from {rows} in the future",
                        [f"in Weir: {judge}", "if this is intended: " + ignore.format("L0101")], "note")
            return
        method = _method(call)
        self.report(call, "L0101", "lookahead bias: this reads data from the future",
                    f"value from {rows} in the future",
                    [f"use a positive {'shift' if method == 'shift' else 'number'} for past data: "
                     f"`{_text(of)}.{method}({digits})`",
                     f"in Weir: {_weir('lag', x, digits)}; to judge a signal, {judge}",
                     "if this is a label or is intended: " + ignore.format("L0101")])

    def is_index(self, node, depth=0) -> bool:
        """``df.index``, ``pd.date_range(...)``, or a name given one."""
        if isinstance(node, ast.Name) and depth < 4:
            given = self.file.binding(node)
            return given is not None and given[0] == "=" and self.is_index(given[1], depth + 1)
        return isinstance(node, ast.Attribute) and node.attr == "index" or isinstance(node, ast.Call) and (
            _method(node) or getattr(node.func, "id", None)) in ("date_range", "bdate_range", "DatetimeIndex")

    def is_time(self, node) -> bool:
        """Whether the value is a date or a time by its spelling."""
        node = _peel(node)
        if _method(node) in ("normalize", "to_period") or _method(node) in ("to_series",):
            inner = _peel(node.func.value)
            return isinstance(inner, ast.Attribute) and inner.attr in ("dt", "index") or self.is_time(inner)
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Attribute) and node.value.attr in ("dt", "index"):
                return True                         # .dt.date, .index.day
            return node.attr == "index" or _is_time_name(node.attr)
        if isinstance(node, ast.Name):
            return _is_time_name(node.id)
        if isinstance(node, ast.Subscript):
            key = _string_key(node.slice)
            return key is not None and _is_time_name(key)
        if isinstance(node, ast.Call) and _method(node) == "col" and node.args:     # pl.col("date")
            key = _string_key(node.args[0])
            return key is not None and _is_time_name(key)
        return False

    def is_forward_return(self, call) -> bool:
        """``x.shift(-k) / x - 1``, ``(x.shift(-k) - x) / x``, ``x.pct_change(k).shift(-k)``, ``x.diff().shift(-k)``."""
        of = call.func.value
        if _method(call) == "shift" and _method(_peel(of)) in ("pct_change", "diff"):
            return True
        node, up = call, self.file.parent.get(call)
        while isinstance(up, ast.Attribute) and (up.attr in _SAME_VALUES or up.attr == "values"):
            node = up                               # x.shift(-5).over("ticker") / x
            up = self.file.parent.get(node)
            if isinstance(up, ast.Call) and up.func is node:
                node, up = up, self.file.parent.get(up)
        if not (isinstance(up, ast.BinOp) and isinstance(up.op, (ast.Div, ast.Sub))):
            return False
        other = _peel(up.right if up.left is node else up.left)
        ahead = isinstance(other, ast.Call) and self.reach(other) is not None
        if up.left is node:                         # the later price first, over this one or an earlier later one
            return _key(other) == _key(of) or ahead and _root(other) == _root(of)
        if ahead:
            return _root(other) == _root(of)
        return isinstance(up.op, ast.Div) and any(      # (x.shift(-2) - x.shift(-1)) / x.shift(-1)
            isinstance(n, ast.Call) and self.reach(n) is not None and _root(n) == _root(of)
            for n in _walk(other))

    def is_profit(self, call) -> bool:
        """``df["pnl"] = df["signal"] * df["ret"].shift(-1)``: this row's position times the next return, which judges
        the signal. Only for something named like a return, times something named like a position, stored under a name
        that says profit and doesn't say signal or feature."""
        node, up = call, self.file.parent.get(call)
        while isinstance(up, ast.Attribute) and up.attr in _SAME_VALUES:
            node = self.file.parent.get(up)
            up = self.file.parent.get(node)
        if not (isinstance(up, ast.BinOp) and isinstance(up.op, ast.Mult)):
            return False
        named = _words(_short(call.func.value))
        stored = {w for name in self.stored_under(call) for w in _words(name)}
        other = up.right if up.left is node else up.left
        return any(w in ("ret", "rets", "return", "returns") for w in named) and \
            not any(isinstance(n, ast.Call) and self.reach(n) is not None for n in _walk(other)) and \
            not _POSITION_WORDS.isdisjoint(self.said_in(other)) and \
            not stored.isdisjoint(_PROFIT_WORDS) and stored.isdisjoint(_POSITION_WORDS | {"feature", "features"})

    def stored_under(self, node) -> list:
        """The names a value is given: an assignment's target, a column's key, a keyword, an alias."""
        names, child = [], node
        while child in self.file.parent:
            up = self.file.parent[child]
            if isinstance(up, ast.Attribute) and up.attr in ("alias", "rename"):
                call = self.file.parent.get(up)
                if isinstance(call, ast.Call) and call.func is up and call.args:
                    names.append(_string_key(call.args[0]))
            elif isinstance(up, ast.keyword):
                names.append(up.arg)
            elif isinstance(up, ast.Dict) and child in up.values:
                key = up.keys[up.values.index(child)]
                names.append(key and _string_key(key))
            elif isinstance(up, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
                targets = up.targets if isinstance(up, ast.Assign) else [up.target]
                for t in targets:
                    if isinstance(t, (ast.Tuple, ast.List)) and isinstance(up.value, (ast.Tuple, ast.List)) and \
                            len(t.elts) == len(up.value.elts):
                        t = next(a for a, v in zip(t.elts, up.value.elts) if self.file.inside(node, v))
                    names += self.names_in_target(t)
            if isinstance(up, ast.stmt):
                break
            child = up
        return [n for n in names if n]

    @staticmethod
    def names_in_target(target) -> list:
        if isinstance(target, (ast.Tuple, ast.List)):
            return [n for t in target.elts for n in _Rules.names_in_target(t)]
        if isinstance(target, ast.Subscript):
            keys = target.slice.elts if isinstance(target.slice, (ast.Tuple, ast.List)) else [target.slice]
            keys, frame = [_string_key(k) for k in keys], _root(target)
            if any(keys) and set(_words(frame or "")) <= {"fut", "future"}:
                frame = None                        # fut["signal"]: a future's bars, and the key says what is stored
            return [frame, *keys]
        if isinstance(target, ast.Attribute):
            return [target.attr]
        return [target.id] if isinstance(target, ast.Name) else []

    # --- L0103 ------------------------------------------------------------------------
    _FILLERS = frozenset(("bfill", "backfill", "fillna", "reindex", "asfreq", "resample", "fill_null", "interpolate"))

    def fill(self, call) -> None:
        name = _method(call)
        if name not in self._FILLERS or self.file.is_module(call.func.value) or _across(call) or self.no_gaps(call.func.value) or \
                self.first_only(call):
            return
        back, x, text = False, _short(call.func.value), _text(call.func.value)
        method = _const(_kw(call, "method"))
        if name in ("bfill", "backfill"):
            back = True
        elif name in ("fillna", "reindex", "asfreq", "resample"):
            if method is None and len(call.args) > 1 and name in ("fillna", "asfreq"):
                method = _const(call.args[1])
            back = method in ("bfill", "backfill", "nearest")
        elif name == "fill_null":
            back = _const(_kw(call, "strategy")) == "backward"
        elif name == "interpolate":
            how = _kw(call, "method") or (call.args[0] if call.args else None)
            if (how is None or isinstance(how, ast.Constant)) and _const(how) not in ("pad", "ffill"):
                self.report(call, "L0103", "lookahead bias: interpolation fills a gap with a value from after it",
                            "interpolation",
                            [f"carry the last known value forward: `{text}.ffill()`",
                             f"in Weir: {_weir('fill_last', x)} or {_weir('fill_value', x)}",
                             "if this is intended: `# weir: ignore[L0103]`"])
            return
        if back:
            self.report(call, "L0103", RULES["L0103"], "nearest value, which can be a later one"
                        if method == "nearest" else "back-fill",
                        [f"carry the last known value forward: `{text}.ffill()`",
                         f"in Weir: {_weir('fill_last', x)} or {_weir('fill_value', x)}",
                         "if this is intended: `# weir: ignore[L0103]`"])

    def no_gaps(self, node) -> bool:
        """``x.dropna()``, or a name last given one."""
        def bare(call) -> bool:                     # how="all", subset= and thresh= leave gaps
            return _method(call) in ("dropna", "drop_nulls") and not call.args and not call.keywords
        given = self.file.binding(node) if isinstance(node, ast.Name) else None
        return bare(node) or given is not None and given[0] == "=" and bare(given[1])

    def first_only(self, call) -> bool:
        """``x.bfill().iloc[0]``: the first valid value, put on no earlier row."""
        at = self.file.parent.get(call)
        sub = self.file.parent.get(at)
        return isinstance(at, ast.Attribute) and at.attr == "iloc" and isinstance(sub, ast.Subscript) and \
            _const(sub.slice) == 0

    # --- L0104 ------------------------------------------------------------------------
    def centred(self, call) -> None:
        name = _method(call)
        if name is None or not (name == "rolling" or name.startswith("rolling_")) or _across(call):
            return
        center = _kw(call, "center") or (call.args[2] if name == "rolling" and len(call.args) > 2 else None)
        if _const(center) is True and not self.moved_back(call) and _NO_HISTORY.isdisjoint(self.said_in(call.func.value)):
            stat = name.removeprefix("rolling_") if name != "rolling" else "mean"
            self.report(call, "L0104", RULES["L0104"], "center=True",
                        ["drop `center=True`: the window then ends at the row",
                         f"in Weir: {_weir(stat if stat in WEIR_FORMS else 'mean', _short(call.func.value))}, whose "
                         "window ends at the current tick",
                         "if this is intended: `# weir: ignore[L0104]`"])

    def moved_back(self, node) -> bool:
        """``x.rolling(5, center=True).max().shift(2)``: put where the window ends, or later, in the same expression."""
        first = node
        while True:
            up = self.file.parent.get(node)
            call = self.file.parent.get(up)
            if not (isinstance(up, ast.Attribute) and isinstance(call, ast.Call) and call.func is up):
                return False
            if up.attr == "shift" and call.args and self.negative(call.args[0]) is None:
                back, window = call.args[0], first.args[0] if first.args else _kw(first, "window")
                if not _number(back):
                    return True                     # shift(k), after rolling(2 * k + 1)
                return window is not None and _number(window) and _const(back) >= (_const(window) - 1) // 2
            node = call

    @staticmethod
    def said_in(node) -> set:
        """The words of the names and column keys in an expression."""
        names = [n.id if isinstance(n, ast.Name) else n.attr if isinstance(n, ast.Attribute) else
                 n.value for n in _walk(node) if isinstance(n, (ast.Name, ast.Attribute)) or
                 isinstance(n, ast.Constant) and isinstance(n.value, str)]
        return {w for name in names for w in _words(name)}

    # --- L0152 ------------------------------------------------------------------------
    def asof(self, call) -> None:
        name = _method(call) or (call.func.id if isinstance(call.func, ast.Name) else None)
        way = _const(_kw(call, "direction"))
        if name != "merge_asof" or way not in ("forward", "nearest") or not self.joins_on_time(call):
            return
        self.report(call, "L0152", f'lookahead bias: `merge_asof(direction="{way}")` '
                    + ("joins each row to a later one" if way == "forward" else "can join a row to a later one"),
                    "the next row of the other table" if way == "forward" else "the nearest row, which can be a later one",
                    ['join backward (the default), on the time each value was published',
                     "in Weir: no equivalent; an input is a column on the signal's own rows, so join in pandas first",
                     "if this is intended: `# weir: ignore[L0152]`"])

    @staticmethod
    def joins_on_time(call) -> bool:
        """By the index, or on a key named like a time: a depth or a battery's charge has no later."""
        keys = [k.value for k in call.keywords if k.arg in ("on", "left_on", "right_on")]
        if not keys:
            return True
        names = [_string_key(e) for k in keys for e in (k.elts if isinstance(k, (ast.List, ast.Tuple)) else [k])]
        return any(_is_time_name(w) or w in ("t", "ts", "dt") for name in names if name for w in _words(name))

    # --- L0102 ------------------------------------------------------------------------
    def statistic(self, node) -> _Stat | None:
        """``x.mean()``, ``np.mean(x)``: a statistic down the rows, over everything its spelling shows."""
        while _method(node) == "over":              # polars: x.mean().over("ticker")
            if self.by_date(node):
                return None
            node = node.func.value
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            return None
        name, base = node.func.attr, node.func.value
        if name not in _NP_STATS:                   # which has the names of _STATS too
            return None
        if self.file.is_module(base) or isinstance(base, ast.Name) and base.id in ("np", "numpy"):
            name = _NP_STATS.get(name)
            if name is None or not node.args or _across(node, 2 if name == "quantile" else 1):
                return None
            stat = _Stat(node, name, f"{_unparse(node.func)}()", node.args[0])
        else:
            if name not in _STATS or _across(node, None if name == "quantile" else 0):
                return None
            stat = _Stat(node, name, f".{name}()", base)
        return None if self.is_part(stat.of) else stat

    def statistics(self, node) -> list:
        """Those anywhere in an expression."""
        return [s for s in (self.statistic(n) for n in _walk(node) if type(n) is ast.Call) if s]

    @_remembered
    def is_part(self, node, depth=0) -> bool:
        """Whether the value is a window, one row, one time's rows or a training set, rather than the whole history. Also
        True for what its name says isn't a history (``rewards``)."""
        for part in _chain(node):
            if _method(part) in _WINDOWS or isinstance(part, ast.Attribute) and part.attr == "T":
                return True
            if _method(part) in ("groupby", "group_by") and self.by_date(part):
                return True
            if isinstance(part, ast.Subscript) and self.is_slice(part):
                return True
            if isinstance(part, (ast.Name, ast.Attribute)):
                called = part.id if isinstance(part, ast.Name) else part.attr
                if _is_train_name(called) or not _NO_HISTORY.isdisjoint(_words(called)):
                    return True
            if isinstance(part, ast.Subscript) and _is_train_name(_string_key(part.slice)):
                return True
            if isinstance(part, ast.Name) and depth < 5 and self.name_is_part(part, depth):
                return True
        return False

    def name_is_part(self, name, depth) -> bool:
        given = self.file.binding(name)
        if given is None:
            return False
        kind, value = given
        if kind == "=":
            return not isinstance(value, ast.Name) and self.is_part(value, depth + 1) or \
                isinstance(value, ast.Name) and value.id != name.id and self.is_part(value, depth + 1)
        if kind == "param":
            return self.gets_part(value, name.id, depth)
        if isinstance(kind, tuple):                         # `for date, row in x.iterrows()`, `for d, g in x.groupby(d)`
            return any(_method(p) in ("iterrows", "itertuples", "rolling", "expanding") or
                       _method(p) in ("groupby", "group_by") and self.by_date(p) for p in _chain(value))
        return False

    def is_slice(self, sub) -> bool:
        """``x[a:b]``, ``x.iloc[i]``, ``x.loc[date]``: some of the rows. ``x[1:]`` and ``x[:, 0]`` are not."""
        s = sub.slice.elts[0] if isinstance(sub.slice, ast.Tuple) and sub.slice.elts else sub.slice
        if isinstance(s, ast.Slice):
            return s.upper is not None
        if isinstance(sub.value, ast.Attribute) and sub.value.attr in ("iloc", "loc", "ix", "at", "iat"):
            return not isinstance(s, (ast.Compare, ast.BinOp, ast.UnaryOp, ast.Call)) or _number(s)
        if _number(s):
            return True
        if isinstance(s, ast.Name):                         # `for i in range(...)`: x[i] is one row or one sample
            given = self.file.binding(s)
            return bool(given) and isinstance(given[0], tuple) and isinstance(given[1], ast.Call) and \
                isinstance(given[1].func, ast.Name) and given[1].func.id == "range"
        return False

    def by_date(self, call) -> bool:
        """Whether a ``groupby`` or ``over`` puts the rows of one time together."""
        keys = [*call.args[:1], *(k.value for k in call.keywords if k.arg in ("by", "level"))]
        if _method(call) == "over":
            keys = list(call.args)
        flat = []
        for k in keys:
            flat += k.elts if isinstance(k, (ast.List, ast.Tuple)) else [k]
        return any(self.is_date_key(k, call) for k in flat)

    def is_date_key(self, key, call) -> bool:
        text = _string_key(key)
        if text is not None:
            return _is_date_key(text)
        if isinstance(key, ast.Call):
            name = _method(key) or getattr(key.func, "id", None)
            if name == "Grouper":
                return _kw(key, "freq") is not None or any(
                    self.is_date_key(v, call) for v in (_kw(key, "level"), _kw(key, "key")) if v is not None)
            if name == "col" and key.args:
                return self.is_date_key(key.args[0], call)
            if name == "get_level_values" and key.args:
                return self.is_date_key(key.args[0], call)
            return name in ("normalize", "to_period") and self.is_time(key)
        if isinstance(key, ast.Name):
            return _is_date_key(key.id)
        if isinstance(key, ast.Subscript):
            return self.is_date_key(key.slice, call)
        place = 0 if isinstance(key, ast.Attribute) and key.attr == "index" else _const(key)
        if place == 0 and not isinstance(place, bool):      # df.index, level=0: what the file indexed the frame by
            given = self.file.indexed.get(_root(key) if isinstance(key, ast.Attribute) else _root(call.func.value))
            if isinstance(given, (ast.List, ast.Tuple)) and given.elts:
                given = given.elts[0]
            return given is not None and _string_key(given) is not None and _is_date_key(_string_key(given))
        if isinstance(key, ast.Attribute):
            return key.attr == "date" or _is_date_key(key.attr) and key.attr != "month"
        return False

    def gets_part(self, function, name: str, depth: int) -> bool:
        """Whether a function's argument is always a window, a row or one time's rows, by how the file uses it."""
        file = self.file
        if isinstance(function, ast.Lambda):
            uses = [function]
            given = file.parent.get(function)
            if isinstance(given, ast.Assign) and isinstance(given.targets[0], ast.Name):
                uses = file.uses.get(given.targets[0].id, [])
        else:
            uses = file.uses.get(function.name, [])
        a = function.args
        params = [p.arg for p in (*a.posonlyargs, *a.args)]
        for use in uses:
            up = file.parent.get(use)
            if isinstance(up, ast.keyword):
                up = file.parent.get(up)
            if not isinstance(up, ast.Call):
                return False
            if up.func is use:
                i = params.index(name) if name in params else -1
                value = _kw(up, name) or (up.args[i] if 0 <= i < len(up.args) else None)
                if value is None or not self.is_part(value, depth + 1):
                    return False
            elif not (isinstance(up.func, ast.Attribute) and
                      (_across(up, 1) or self.is_part(up.func.value, depth + 1))):
                return False
        return bool(uses)

    _DRAWS = {"plot", "hist", "scatter", "bar", "barh", "boxplot", "axhline", "axvline", "axhspan", "axvspan", "hlines",
              "vlines", "fill_between", "title", "suptitle", "set_title", "text", "annotate", "legend", "set_ylim",
              "set_xlim", "ylim", "xlim", "imshow", "add_trace", "add_hline", "add_vline", "print", "pprint", "display"}
    _DRAWING_ROOTS = {"plt", "sns", "ax", "axes", "axs", "fig", "px", "go", "pylab"}

    def only_shown(self, node) -> bool:
        """Inside ``print``, an f-string, an ``assert`` or a call that draws."""
        child = node
        while child in self.file.parent:
            up = self.file.parent[child]
            if isinstance(up, (ast.JoinedStr, ast.Assert)):
                return True
            if isinstance(up, ast.Call):
                name = up.func.id if isinstance(up.func, ast.Name) else _method(up)
                if name in self._DRAWS or name and (name.startswith("plot_") or name.endswith("plot")):
                    return True
                if isinstance(up.func, ast.Attribute) and up.func is not child and (
                        _root(up.func) in self._DRAWING_ROOTS or
                        any(isinstance(p, ast.Attribute) and p.attr == "plot" for p in _chain(up.func))):
                    return True
            if isinstance(up, ast.stmt):
                return False
            child = up
        return False

    def in_date_group(self, node) -> bool:
        """Inside ``(...).over("date")`` or ``x.group_by("date").agg(...)``."""
        child = node
        while child in self.file.parent and not isinstance(child, ast.stmt):
            up = self.file.parent[child]
            if isinstance(up, ast.Call) and isinstance(up.func, ast.Attribute):
                if up.func.attr == "over" and self.file.inside(node, up.func.value) and self.by_date(up):
                    return True
                if up.func is not child and up.func.attr in ("agg", "aggregate", "with_columns", "select") and \
                        self.is_part(up.func.value):
                    return True
            child = up
        return False

    def is_history(self, node, depth=0, seen=None) -> bool:
        """Whether something says that the value's rows are times: what it is called, what the file does to it, or how it
        was read. The statistic of a table of patients reads no future."""
        seen = set() if seen is None else seen
        if node is None or depth > 6 or id(node) in seen:
            return False
        seen.add(id(node))
        if self.said_in(node) & (_MARKET | _TIME_WORDS):
            return True
        for name in _walk(node):
            if isinstance(name, ast.Call) and (_method(name) in _ORDERED or any(
                    k.arg in ("parse_dates", "index_col") and _const(k.value) is not None and _const(k.value) is not False
                    and (k.arg == "parse_dates" or _is_time_name(str(_const(k.value)))) for k in name.keywords)):
                return True
            if not isinstance(name, ast.Name) or name.id in self.file.modules:
                continue
            key = self.file.indexed.get(name.id)
            if key is not None and _is_time_name(_string_key(key) or ""):
                return True
            if (self.file.scope(name), name.id) in self.file.ordered:
                return True
            given = self.file.binding(name)
            if given is None:
                continue
            kind, value = given
            if kind == "param":
                if any(self.is_history(v, depth + 1, seen) for v in self.passed(value, name.id)):
                    return True
            elif self.is_history(value, depth + 1, seen):
                return True
        return False

    def passed(self, function, name: str) -> list:
        """What the file's calls give a function's argument; for a lambda in ``x.apply(...)``, x."""
        file, uses = self.file, [function]
        if not isinstance(function, ast.Lambda):
            uses = file.uses.get(function.name, [])
        a = function.args
        params = [p.arg for p in (*a.posonlyargs, *a.args)]
        i, out = params.index(name) if name in params else -1, []
        for use in uses:
            call = file.parent.get(use)
            if isinstance(call, ast.Call) and call.func is use:
                value = _kw(call, name) or (call.args[i] if 0 <= i < len(call.args) else None)
                out += [value] if value is not None else []
            elif isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
                out.append(call.func.value)
        return out

    def flag_statistic(self, node, stats, help) -> None:
        if not any(self.is_history(s.of) for s in stats):
            return
        if all(s.node in self.done for s in stats) or self.only_shown(node) or self.in_date_group(node):
            return
        self.done.update(s.node for s in stats)
        self.report(node, "L0102", f"lookahead bias: `{stats[0].shown}` summarises the whole history, including the "
                    "future", "full-sample statistic", [*help, "if this only feeds a chart: `# weir: ignore[L0102]`"])

    def demeaned(self, node):
        """``x - x.mean()`` or ``x.sub(x.mean())``: its statistic, or None."""
        while _method(node) in ("abs", *_SAME_VALUES) or isinstance(node, ast.Call) and len(node.args) == 1 and (
                _method(node) in ("abs", "absolute") or getattr(node.func, "id", None) == "abs"):
            node = node.args[0] if node.args and _method(node) not in _SAME_VALUES else node.func.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
            x, other = node.left, node.right
        elif _method(node) in ("sub", "subtract") and node.args and not self.file.is_module(node.func.value):
            x, other = node.func.value, node.args[0]
        else:
            return None
        stat = self.statistic(other)
        return stat if stat and stat.name in ("mean", "median", "min") and _key(x) == _key(stat.of) else None

    def standardised(self, node) -> None:
        """``(x - x.mean()) / x.std()``, ``x.sub(x.mean()).div(x.std())``, ``(x - x.min()) / (x.max() - x.min())``."""
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            top, bottom = node.left, node.right
        elif _method(node) in ("div", "divide", "truediv") and node.args and not self.file.is_module(node.func.value):
            top, bottom = node.func.value, node.args[0]
        else:
            return
        stat = self.demeaned(top)
        if stat is None or stat.node in self.done:
            return
        below = self.statistics(bottom)
        if _number(bottom) or stat.name == "min" and not below:     # minutes since the first one, divided by 60
            return
        x, text = _short(stat.of), _text(stat.of)
        if stat.name == "min":
            help = [f"use a causal version: `{text}.rolling(n).min()` and `.max()`, or `.expanding()`",
                    f"in Weir: {_weir('minmax', x)}"]
        else:
            help = [f"use a causal version: `{text}.rolling(n).{stat.name}()` or `.expanding().{stat.name}()`",
                    f"in Weir: {_weir('zscore', x)}, or {_weir('expanding_zscore', x)}"]
        self.flag_statistic(node, [stat, *below], help)

    def filled_with_statistic(self, call) -> None:
        """``x.fillna(x.mean())``."""
        if _method(call) != "fillna" or self.file.is_module(call.func.value):
            return
        value = _kw(call, "value") or (call.args[0] if call.args else None)
        x = _column(call.func.value)
        if value is None or x is None:
            return
        for node in _walk(value):
            stat = self.statistic(node)
            of = stat and _column(stat.of)
            if of and of[0] == x[0]:
                form = "fill_median" if stat.name == "median" else "fill_mean"
                name = _short(call.func.value)
                self.flag_statistic(call, [stat], [
                    f"fill with what was known: `{_text(call.func.value)}.ffill()`, or an `.expanding()` statistic",
                    f"in Weir: {_weir('fill_last', name)}, or {_weir(form, name)}"])
                return

    def compared(self, node) -> None:
        """``df["x"] > df["x"].mean() + 2 * df["x"].std()``."""
        if len(node.ops) != 1 or not isinstance(node.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
            return
        for side, other in ((node.left, node.comparators[0]), (node.comparators[0], node.left)):
            stats = self.statistics(other)
            columns = self.columns(side)
            for stat in stats:
                of = _column(stat.of)
                if of is None:
                    match = _key(stat.of) in {_key(c) for c in columns}
                else:
                    match = any(c == of or c and c[0] == of[0] and c[1] and of[1] and
                                isinstance(_peel(n), ast.Subscript) for n, c in ((n, _column(n)) for n in columns))
                if match:
                    text, form = _text(stat.of), stat.name
                    self.flag_statistic(node, stats, [
                        f"use a causal version: `{text}.rolling(n).{stat.name}()` or `.expanding().{stat.name}()`",
                        f"in Weir: {_weir(form, _short(stat.of))}"])
                    return

    def columns(self, node) -> list:
        """The columns an expression has a value of on every row."""
        if isinstance(node, ast.BinOp):
            return self.columns(node.left) + self.columns(node.right)
        if isinstance(node, ast.UnaryOp):
            return self.columns(node.operand)
        if self.statistic(node):
            return []
        if isinstance(node, ast.Call):
            name = getattr(node.func, "id", None) or _method(node)
            if name in ("abs", "absolute", "log", "sqrt", "square") and node.args:
                return self.columns(node.args[0])
            if name in ("abs", "shift", "diff", "pct_change", "fillna", *_SAME_VALUES) and \
                    isinstance(node.func, ast.Attribute):
                return self.columns(node.func.value)
            return [node] if name == "col" else []
        return [node] if _column(node) else []

    _SCALERS = {"scale": "scale", "minmax_scale": "minmax_scale", "robust_scale": "robust_scale",
                "maxabs_scale": "maxabs_scale"}

    def whole_sample_function(self, func) -> str | None:
        """``zscore`` of ``scipy.stats``, or one of scikit-learn's scale functions, by the file's imports."""
        dotted = self.file.dotted(func) or ""
        if dotted in ("scipy.stats.zscore", "scipy.stats.mstats.zscore", "scipy.stats.stats.zscore"):
            return "zscore"
        module, _, name = dotted.rpartition(".")
        if name in self._SCALERS and module.startswith("sklearn.preprocessing"):
            return name
        if isinstance(func, ast.Attribute) and func.attr == "zscore" and not dotted and \
                isinstance(func.value, ast.Name) and func.value.id == "stats":
            return "zscore"                             # a snippet without its imports
        return None

    def flag_function(self, node, name, shown, of) -> None:
        if not self.is_history(node if of is None else of):
            return
        if self.only_shown(node) or self.in_date_group(node):
            return
        x = _short(of) if of is not None else "x"
        text = _text(of) if of is not None else "x"
        if name == "minmax_scale":
            causal, weir = f"`{text}.rolling(n).min()` and `.max()`, or `.expanding()`", _weir("minmax", x)
        else:
            causal = f"`{text}.rolling(n).mean()` or `.expanding().mean()`"
            weir = f"{_weir('zscore', x)}, or {_weir('expanding_zscore', x)}"
        self.report(node, "L0102", f"lookahead bias: `{shown}()` summarises the whole history, including the future",
                    "full-sample statistic",
                    [f"use a causal version: {causal}", f"in Weir: {weir}",
                     "if this only feeds a chart: `# weir: ignore[L0102]`"])

    def scaled(self, call) -> None:
        """``scipy.stats.zscore(x)``, ``sklearn.preprocessing.scale(x)``."""
        name = self.whole_sample_function(call.func)
        if name and call.args and not _across(call, 1) and not self.is_part(call.args[0]):
            self.flag_function(call, name, _unparse(call.func), call.args[0])

    def passed_zscore(self, call) -> None:
        """``x.apply(zscore)``, ``x.groupby("ticker").transform(stats.zscore)``."""
        if _method(call) not in ("apply", "transform", "pipe") or not call.args or \
                not isinstance(call.args[0], (ast.Name, ast.Attribute)):
            return
        node = call.args[0]
        name = self.whole_sample_function(node)
        if name and not _across(call, 1) and not self.is_part(call.func.value):
            self.flag_function(call, name, _unparse(node), None)

    # The only rules that can find something in a call of a method, by its name. Each checks the rest itself.
    _BY_METHOD = {
        **dict.fromkeys(("apply", "transform", "pipe"), (passed_zscore,)), **dict.fromkeys(_MOVES, (shift,)),
        **dict.fromkeys(_FILLERS, (fill,)), "fillna": (fill, filled_with_statistic), "rolling": (centred,),
        "merge_asof": (asof,), **dict.fromkeys(("zscore", *_SCALERS), (scaled,)),
        **dict.fromkeys(("div", "divide", "truediv"), (standardised,))}


# --------------------------------------------------------------------------
# The rules that follow a value through names
# --------------------------------------------------------------------------
_TEST_WORDS = {"test", "testing", "valid", "validation", "val", "oos", "holdout"}


@functools.lru_cache(maxsize=4096)
def _is_test_name(name: str | None) -> bool:
    words = _words(name or "")
    return any(w in _TEST_WORDS or w in ("xtest", "ytest") for w in words) or \
        any(w == ("out", "of", "sample") for w in zip(words, words[1:], words[2:]))


# What they learn is which categories there are, or nothing: no value of the test period.
_LEARNS_NO_VALUES = {"LabelEncoder", "OneHotEncoder", "OrdinalEncoder", "LabelBinarizer", "MultiLabelBinarizer",
                     "PolynomialFeatures", "FunctionTransformer", "Normalizer", "Binarizer"}
_AGGREGATES = {"mean", "sum", "last", "first", "max", "min", "ohlc", "agg", "aggregate", "std", "var", "median", "count",
               "size", "prod", "quantile", "apply", "nunique"}
_BIN_START = re.compile(r"\d*(?:D|d|H|h|T|min|S|s|ms|us|L|U|N|ns)")
_BIN_END = re.compile(r"\d*(?:W(?:-\w+)?|B?M|ME|BME|B?Q(?:-\w+)?|B?QE(?:-\w+)?|B?Y(?:-\w+)?|B?YE(?:-\w+)?|B?A(?:-\w+)?)")


class _Flow(_Rules):
    """L0151 and L0153: where a value came from, through assignments and calls to the file's own functions."""

    DEPTH = 8

    def run(self) -> list:
        self.columns_set: dict = {}         # a frame's name -> [(position, scope, value)] of `df["x"] = value`
        self.reindexed: set = set()         # frames whose index is set by hand
        assigned = self.file.assigned
        for unit, node in assigned:
            for t in node.targets:
                if isinstance(t, ast.Subscript) and _root(t):
                    self.columns_set.setdefault(_root(t), []).append(
                        ((unit.index, node.lineno), self.file.scope(node), node.value))
                elif isinstance(t, ast.Attribute) and t.attr == "index" and _root(t):
                    self.reindexed.add(_root(t))
        calls = self.file.calls
        if any(name == "resample" for _, _, name in calls):
            for unit, node, _ in calls:
                self.unit = unit
                self.joined(node)
            for unit, node in assigned:
                self.unit = unit
                self.stored(node)
        self.fits: dict = {}                # (scope, object) -> [(position, unit, `m.fit(x)`)]
        for unit, node, name in calls:
            if name in ("fit", "fit_transform") and node.args and not self.file.is_module(node.func.value):
                self.fits.setdefault((self.file.scope(node), _key(node.func.value)), []).append(
                    (self.at(node), unit, node))
        self.units = {id(n): u for u, n, _ in calls}
        self.reported: set = set()
        for unit, node, name in calls:
            if (name or getattr(node.func, "id", None)) == "train_test_split":
                for a in node.args:
                    self.split(a, node)
            elif name in ("predict", "transform", "predict_proba", "score") and node.args:
                self.scored(node)
        for unit, node in assigned:
            for t in node.targets:
                self.sliced(t, node.value, node)
        return self.found

    def at(self, node) -> tuple:
        return self.file.position(node)

    # --- L0151 ------------------------------------------------------------------------
    def bins(self, node, depth=0):
        """The ``resample(...)`` whose aggregate a value is, unless it was moved to after its bin; or None."""
        if depth > self.DEPTH or node is None:
            return None
        aggregated = None                               # the aggregate nearest the bins
        while True:
            name = _method(node)
            if name in ("stack", "melt"):               # its rows aren't the bins any more
                return None
            if name in ("shift", "tshift"):
                k = node.args[0] if node.args else _kw(node, "periods")
                if k is None or self.negative(k) is None:
                    return None
            elif name == "resample":
                if aggregated in (None, "first") or self.closes_first(node):
                    return None                         # a bin's first value is known when it begins
                return node
            elif name in _AGGREGATES:
                aggregated = name
            elif name in ("DataFrame", "Series") and node.args and self.is_pandas(node.func.value):
                return self.bins(node.args[0], depth + 1)
            elif name in ("reindex", "asfreq", "join", "merge"):
                return None                             # flagged where it is joined
            if isinstance(node, (ast.Attribute, ast.Subscript)):
                node = node.value
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                node = node.func.value
            elif isinstance(node, ast.BinOp):
                return self.bins(node.left, depth + 1) or self.bins(node.right, depth + 1)
            elif isinstance(node, ast.Name):
                given = self.file.binding(node)
                if node.id in self.reindexed or given is None or given[0] != "=":
                    return None
                if not aggregated:
                    return self.bins(given[1], depth + 1)
                if _method(given[1]) == "resample":     # r = x.resample("D"); r.last()
                    return None if aggregated == "first" or self.closes_first(given[1]) else given[1]
                return self.bins(given[1], depth + 1)
            else:
                return None

    @staticmethod
    def is_pandas(node) -> bool:
        return isinstance(node, ast.Name) and node.id in ("pd", "pandas")

    @staticmethod
    def rule_of(resample) -> str | None:
        rule = resample.args[0] if resample.args else _kw(resample, "rule")
        return _const(rule) if isinstance(_const(rule), str) else None

    def closes_first(self, resample) -> bool:
        """``label="right", closed="left"``: the label is the first instant after the bin. Also True for
        ``resample(**rule)``, whose label the text doesn't show."""
        if any(k.arg is None for k in resample.keywords):
            return True
        if _const(_kw(resample, "label")) != "right":
            return False
        closed, rule = _const(_kw(resample, "closed")), self.rule_of(resample)
        return closed == "left" or closed is None and rule is not None and bool(_BIN_START.fullmatch(rule))

    @_remembered
    def is_aggregate(self, node, depth=0) -> bool:
        """Whether a frame's rows are bins already, or are made from nothing."""
        if depth > self.DEPTH:
            return False
        for part in _chain(node):
            if isinstance(part, ast.BinOp):
                return self.is_aggregate(part.left, depth + 1) or self.is_aggregate(part.right, depth + 1)
            if _method(part) in ("resample", "groupby", "date_range", "bdate_range"):
                return True
            if isinstance(part, ast.Call) and (_method(part) or getattr(part.func, "id", None)) in (
                    "DataFrame", "Series", "date_range"):
                return not part.args or any(self.is_aggregate(a, depth + 1) for a in (
                    *part.args[:1], *(k.value for k in part.keywords if k.arg == "index")))
            if isinstance(part, ast.Name):
                given = self.file.binding(part)
                if given and given[0] == "=" and given[1] is not node:
                    return self.is_aggregate(given[1], depth + 1)
        return False

    _FILLS = ("ffill", "pad", "forward_fill")

    def fills(self, call) -> bool:
        """``x.ffill()``, ``x.fillna(method="ffill")``, ``x.reindex(..., method="ffill")``."""
        return _method(call) in self._FILLS or _const(_kw(call, "method")) in self._FILLS

    def finer(self, bins, other, node, stored=None) -> bool:
        """Whether the bins are put on rows finer than they are, as far as the text shows: on the rows that were
        resampled, or on rows whose gaps are then filled. Another table may well be at the bins' own frequency, and one
        called ``daily`` is, for daily bins."""
        rule, called = self.rule_of(bins) or "", set(_words(_root(other) or ""))
        if re.fullmatch(r"1?[DB]", rule) and "daily" in called or rule.startswith("W") and "weekly" in called or \
                re.fullmatch(r"MS?|ME", rule) and "monthly" in called:
            return False
        if self.made_of(bins.func.value) & self.made_of(other):
            return True
        child = node
        while child in self.file.parent and not isinstance(child, ast.stmt):
            if isinstance(child, ast.Call) and self.fills(child):
                return True
            child = self.file.parent[child]
        names = {stored} if stored else {n for t in getattr(child, "targets", ()) for n in self.names_in_target(t)[:1]}
        here = self.at(node)
        return any(self.fills(n) and self.at(n) > here and _root(n) in names for _, n, _ in self.file.calls)

    def join(self, node, bins) -> None:
        rule = self.rule_of(bins)
        if rule and _BIN_START.fullmatch(rule):
            why = f'`"{rule}"` bins are labelled by their start, so each value lands on the row where its bin begins'
        elif rule and _BIN_END.fullmatch(rule):
            why = f'`"{rule}"` bins are labelled by their last day at 00:00, before that day has traded'
        else:
            why = "days and shorter bins are labelled by their start, weeks and longer ones by their last day at 00:00"
        self.report(node, "L0151", RULES["L0151"], "joined back here",
                    [why, "join the bins shifted by one, `.shift(1)`, so that each lands after it has closed",
                     f"in Weir: {_weir('timeframe', 'close')}, the last completed day's",
                     "if this is intended: `# weir: ignore[L0151]`"])

    def joined(self, call) -> None:
        name = _method(call) or getattr(call.func, "id", None)
        if name in ("reindex", "asfreq", "resample") and isinstance(call.func, ast.Attribute):
            bins = self.bins(call.func.value)
            if bins is None:
                return
            if name == "reindex":
                index = call.args[0] if call.args else _kw(call, "index")
                if index is None or self.is_aggregate(index):
                    return
                rows = isinstance(index, ast.Attribute) and index.attr == "index"
                if isinstance(index, ast.Name):
                    given = self.file.binding(index)
                    rows = bool(given) and given[0] == "=" and isinstance(given[1], ast.Attribute) and \
                        given[1].attr == "index" and not self.is_aggregate(given[1])
                if not rows or not self.finer(bins, index, call):
                    return
            else:
                up = self.file.parent.get(call)
                fills = isinstance(up, ast.Attribute) and up.attr in ("ffill", "pad", "bfill", "nearest", "interpolate")
                if name == "resample" and not fills or self.rule_of(call) == self.rule_of(bins):
                    return
            self.join(call, bins)
        elif name in ("join", "merge", "merge_asof"):
            if name == "join" and not isinstance(call.func, ast.Attribute):
                return
            of_module = isinstance(call.func, ast.Name) or self.is_pandas(call.func.value)
            sides = [*([] if of_module else [call.func.value]), *call.args[:2 if of_module else 1],
                     *(k.value for k in call.keywords if k.arg in ("left", "right", "other"))]
            if len(sides) != 2:
                return
            for one, other in (sides, sides[::-1]):
                bins = self.bins(one)
                if bins is not None and not self.is_aggregate(other) and (
                        name == "merge_asof" or self.finer(bins, other, call)):
                    self.join(call, bins)
                    return

    def stored(self, stmt) -> None:
        """``df["day_close"] = df["close"].resample("D").last()``."""
        for t in stmt.targets:
            if not isinstance(t, ast.Subscript) or not isinstance(t.value, ast.Name) or _string_key(t.slice) is None:
                continue
            given = self.file.binding(t.value)
            if given is None or given[0] != "=" or isinstance(given[1], (ast.Dict, ast.DictComp)) or \
                    isinstance(given[1], ast.Call) and getattr(given[1].func, "id", None) in ("dict", "defaultdict") or \
                    self.is_aggregate(t.value):
                continue
            bins = self.bins(stmt.value)
            if bins is not None and self.finer(bins, t.value, stmt.value, t.value.id):
                self.join(stmt.value, bins)
                return

    # --- L0153 ------------------------------------------------------------------------
    def fitted(self, node, depth=0, seen=None) -> list:
        """The fits on whole data whose output a value holds."""
        seen = set() if seen is None else seen
        if node is None or depth > self.DEPTH or id(node) in seen:
            return []
        seen.add(id(node))

        def go(*nodes) -> list:
            return [f for n in nodes for f in self.fitted(n, depth + 1, seen)]
        if isinstance(node, ast.Name):
            return go(*self.sources(node))
        if isinstance(node, (ast.Attribute, ast.Subscript)):
            return go(node.value)
        if not isinstance(node, ast.Call):
            return []
        name = _method(node)
        if self.whole_sample_function(node.func) not in (None, "zscore") and node.args:
            return [] if self.is_partial(node.args[0]) else [node]
        if name in ("apply", "transform", "pipe") and node.args and \
                self.whole_sample_function(node.args[0]) not in (None, "zscore"):
            return [] if self.is_partial(node.func.value) or _across(node, 1) else [node]
        if name == "fit_transform" and node.args:
            return [node] if self.is_whole_fit(node) else []
        if name == "transform" and node.args and not _const(node.args[0]):
            fit = node.func.value if _method(node.func.value) == "fit" else self.last_fit(node)
            return [fit] if fit is not None and _method(fit) == "fit" and self.is_whole_fit(fit) else []
        if name in ("DataFrame", "Series", "array", "asarray", "reshape", "nan_to_num") and node.args and \
                (self.file.is_module(node.func.value) or getattr(node.func.value, "id", None) in ("pd", "np")):
            return go(node.args[0])
        if name in _SAME_VALUES or name in ("apply", "fillna", "head", "tail", "rename", "set_index", "round"):
            return go(node.func.value)
        if isinstance(node.func, ast.Name) and node.func.id in self.file.defs:
            made = [r.value for d in self.file.defs[node.func.id] for r in self.returns(d)]
            made = [e for v in made for e in (v.elts if isinstance(v, ast.Tuple) else [v])]
            return go(*node.args, *(k.value for k in node.keywords), *made)
        return []

    def returns(self, function) -> list:
        return [n for n in _walk(function) if isinstance(n, ast.Return) and n.value is not None and
                self.file.scope(n) is function]

    def sources(self, name) -> list:
        """What a name was given before this use: its value, the columns stored in it since, or, for an argument, what
        the file's calls pass."""
        given = self.file.binding(name)
        if given is None:
            return []
        kind, value = given
        if kind == "param":
            out, a = [], value.args
            params = [p.arg for p in (*a.posonlyargs, *a.args)]
            for use in self.file.uses.get(getattr(value, "name", ""), ()):
                call = self.file.parent.get(use)
                if isinstance(call, ast.Call) and call.func is use:
                    i = params.index(name.id) if name.id in params else len(call.args)
                    out.append(_kw(call, name.id) or (call.args[i] if i < len(call.args) else None))
            return out
        if isinstance(kind, tuple):
            return []
        here, scope = self.at(name), self.file.scope(name)
        since = [v for at, s, v in self.columns_set.get(name.id, ()) if s is scope and at < here]
        if isinstance(value, ast.stmt):
            return since
        # only the columns stored after the frame was last made
        since = [v for v in since if self.at(v) >= self.at(value)]
        return [*since, value]

    def last_fit(self, call):
        """The ``m.fit(...)`` before ``m.predict(...)``, in the same function."""
        before = [n for at, _, n in self.fits.get((self.file.scope(call), _key(call.func.value)), ())
                  if at <= self.at(call) and n is not call]
        made = self.file.binding(call.func.value) if isinstance(call.func.value, ast.Name) else None
        if made and made[0] == "=" and _method(made[1]) == "fit" and made[1].args and (     # s = StandardScaler().fit(x)
                not before or self.at(before[-1]) < self.at(made[1])):
            return made[1]
        return before[-1] if before else None

    @_remembered
    def is_partial(self, node, depth=0) -> bool:
        """A training set, a test set or some of the rows, by its name or by where it came from."""
        if node is None or depth > self.DEPTH:
            return False
        if isinstance(node, (ast.List, ast.Tuple)):         # np.vstack([x_train, x_val]), but not with x_test
            test = any({"test", "xtest", "oos", "holdout"} & set(_words(_root(e) or "")) for e in node.elts)
            return not test and any(self.is_partial(e, depth + 1) for e in node.elts)
        if self.is_part(node):
            return True
        for part in _chain(node):
            if isinstance(part, ast.Name):
                if _is_test_name(part.id):
                    return True
                given = self.file.binding(part)
                if given is None:
                    return False
                kind, value = given
                if isinstance(kind, tuple):
                    return True                     # one of a loop's folds or groups
                if isinstance(kind, int) and isinstance(value, ast.Call) and \
                        "split" in (_method(value) or getattr(value.func, "id", "")):
                    return True
                if kind == "param":
                    given = [s for s in self.sources(part) if s is not None]
                    return bool(given) and all(self.is_partial(s, depth + 1) for s in given)
                if isinstance(value, ast.Call):     # made from a part: f(train), np.array(train), f(train, 60)
                    return self.is_partial(value, depth + 1)
                return value is not node and self.is_partial(value, depth + 1)
            if isinstance(part, ast.Attribute) and _is_test_name(part.attr) or \
                    isinstance(part, ast.Subscript) and self.picks_rows(part):
                return True
            if isinstance(part, ast.Call) and any(self.is_partial(a, depth + 1) for a in (
                    *part.args, *(k.value for k in part.keywords)) if not isinstance(a, ast.Constant)):
                return True
        return False

    def is_whole_fit(self, fit) -> bool:
        made = fit.func.value
        if isinstance(made, ast.Name):
            given = self.file.binding(made)
            made = given[1] if given and given[0] == "=" else made
        kind = getattr(made.func, "id", None) or _method(made) if isinstance(made, ast.Call) else None
        # training targets say that the features are the training rows too
        return kind not in _LEARNS_NO_VALUES and not any(self.is_partial(a) for a in fit.args[:2])

    def picks_rows(self, sub) -> bool:
        """``x[:n]``, ``x.loc[:"2018"]``, ``x["2019"]``, ``x[dates < cut]``: some of the rows, by position or date."""
        s = sub.slice.elts[0] if isinstance(sub.slice, ast.Tuple) and sub.slice.elts else sub.slice
        if isinstance(s, ast.Slice):
            return s.lower is not None or s.upper is not None
        if isinstance(_const(s), str):
            return bool(re.match(r"(?:19|20)\d\d(?:-|$)", _const(s)))
        if isinstance(s, (ast.Compare, ast.BoolOp)) or isinstance(s, ast.BinOp) and \
                isinstance(s.op, (ast.BitAnd, ast.BitOr)):
            return True
        return isinstance(s, ast.Name) and (_is_train_name(s.id) or _is_test_name(s.id))

    def sliced(self, target, value, stmt) -> None:
        """``train, test = x[:n], x[n:]``."""
        if isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(target.elts):
                for t, v in zip(target.elts, value.elts):
                    self.sliced(t, v, stmt)
            return
        if not any(_is_train_name(n) or _is_test_name(n) for n in self.names_in_target(target) if n):
            return
        for part in _chain(value):
            if isinstance(part, ast.Subscript) and self.picks_rows(part) or _method(part) in ("head", "tail"):
                self.split(part.value if isinstance(part, ast.Subscript) else part.func.value, stmt)
                return

    def split(self, node, where) -> None:
        for fit in self.fitted(node):
            self.flag_fit(fit, f"its output is split into training and test sets on line {where.lineno}", where)

    def scored(self, call) -> None:
        """``m.fit(x)``, then ``m.predict(x_test)``."""
        fit = self.last_fit(call)
        if fit is None or _method(fit) != "fit" or not self.is_whole_fit(fit):
            return
        given = call.args[0]
        if not (_is_test_name(_root(given)) or isinstance(given, ast.Subscript) and
                _is_test_name(_string_key(given.slice))):
            return
        if self.made_of(fit.args[0]) & self.made_of(given):     # the test rows are among the fitted ones
            self.flag_fit(fit, f"then used on a test set on line {call.lineno}", call)

    def made_of(self, node) -> set:
        """The names a value was made from, by where each was given its value."""
        out, level = set(), [node] if node is not None else []
        for _ in range(self.DEPTH + 1):             # each value once: `df = df[df.a > df.b]`, over and over
            after = []
            for name in (n for value in level for n in _walk(value) if isinstance(n, ast.Name)):
                if name.id in self.file.modules or name.id in self.file.imported or name.id in self.file.defs:
                    continue
                given = self.file.binding(name)
                if given is None:
                    continue
                kind, value = given
                if isinstance(value, ast.Constant) or isinstance(value, ast.Call) and \
                        getattr(value.func, "id", None) in ("int", "len", "round", "float", "range"):
                    continue                        # `n`, in both x[:n] and x[n:]
                key = (id(value), name.id) if kind == "param" else id(value)
                if key not in out:
                    out.add(key)
                    if kind != "param" and not isinstance(kind, tuple):
                        after.append(value)
            level = after
        return out

    def flag_fit(self, fit, label, where) -> None:
        if id(fit) in self.reported:
            return
        self.reported.add(id(fit))
        self.unit = self.units[id(fit)]
        cell = self.at(where)[0] != self.at(fit)[0]
        if cell:                                    # a line number means nothing across cells
            label = re.sub(r" on line \d+$", " in a later cell", label)
        self.report(fit, "L0153", RULES["L0153"], label,
                    ["split first, and fit on the training rows only",
                     f"in Weir: {_weir('walk_forward')} picks parameters on training rows only",
                     "if this is intended: `# weir: ignore[L0153]`"])


# --------------------------------------------------------------------------
# Comments that silence a finding
# --------------------------------------------------------------------------
_IGNORE = re.compile(r"#\s*weir:\s*(ignore|ignore-file)\[([^\]]*)\]")


class _Ignores:
    """``# weir: ignore[L0102]`` and ``# weir: ignore-file[L0102]`` in a file."""

    def __init__(self, file: _File):
        self.file = file
        self.lines: dict = {}               # (unit index, line) -> codes
        self.everywhere: set = set()
        for place, unit in enumerate(file.units):
            if "weir:" not in unit.source:
                continue
            for line, text in self.comments(unit):
                for kind, codes in _IGNORE.findall(text):
                    codes = {c.strip().upper() for c in codes.split(",")}
                    if kind == "ignore":
                        self.lines.setdefault((unit.index, line), set()).update(codes)
                    elif place == 0 and (file.notebook or line < self.first_code_line(unit)):
                        self.everywhere |= codes

    @staticmethod
    def comments(unit):
        text = unit.parsed or unit.source
        try:
            for tok in tokenize.generate_tokens(io.StringIO(text).readline):
                if tok.type == tokenize.COMMENT:
                    yield tok.start[0], tok.string
        except (tokenize.TokenError, SyntaxError):
            return

    @staticmethod
    def first_code_line(unit) -> int:
        body = unit.tree.body if unit.tree else []
        if body and isinstance(body[0], ast.Expr) and isinstance(_const(body[0].value), str):
            body = body[1:]
        return body[0].lineno if body else sys.maxsize

    def covers(self, unit, node, code: str) -> bool:
        if code in self.everywhere:
            return True
        stmt = self.file.statement(node)
        first, last = stmt.lineno, stmt.end_lineno
        body = getattr(stmt, "body", None)
        if isinstance(body, list) and body:         # `if`, `for`, `def`: its first lines, not what is inside
            last = max(first, min(last, body[0].lineno - 1))
        first, last = min(first, node.lineno), max(last, node.end_lineno)
        return any(code in self.lines.get((unit.index, n), ()) for n in range(first, last + 1))


# --------------------------------------------------------------------------
# Linting
# --------------------------------------------------------------------------
@dataclass
class _Options:
    select: frozenset = frozenset(RULES)
    notes: bool = True


@_without_gc
def _check(file: _File, options: _Options) -> list:
    """The file's findings, in order, and a note for each cell that didn't parse."""
    out = []
    for unit in file.units:
        if unit.error is not None:
            what = f"cell {unit.cell}" if file.notebook else "file"
            out.append(Finding(None, "note", f"{what} not checked: {unit.error}", "", (), file.path, unit.cell,
                               1, 1, 1, 1))
    if file.other_language:
        out.append(Finding(None, "note", f"file not checked: a notebook in {file.other_language}, not Python", "", (),
                           file.path, None, 1, 1, 1, 1))
    ignores = _Ignores(file)
    try:
        found = _Rules(file).run() + _Flow(file).run()
    except RecursionError:                          # thousands of chained calls: this file, not the whole run
        out.append(Finding(None, "note", "file not checked: an expression is nested too deeply", "", (), file.path, None,
                           1, 1, 1, 1))
        return out
    fitted = {id(node) for _, node, code, *_ in found if code == "L0153" and code in options.select}
    for unit, node, code, severity, message, label, help in found:
        if code == "L0102" and id(node) in fitted:      # `scale(x)` before a split: the finding that names the split
            continue
        if code not in options.select or severity == "note" and not options.notes or ignores.covers(unit, node, code):
            continue
        out.append(Finding(code, severity, message, label, help, file.path, unit.cell, node.lineno,
                           _characters(unit, node.lineno, node.col_offset) + 1, node.end_lineno,
                           _characters(unit, node.end_lineno, node.end_col_offset) + 1))
    return sorted(set(out), key=lambda f: (f.cell or 0, f.line, f.col, f.end_line, f.end_col, f.code or ""))


def _characters(unit, line: int, offset: int) -> int:
    """``ast`` counts a column in UTF-8 bytes."""
    text = unit.parsed.split("\n")[line - 1] if not unit.parsed.isascii() else None
    return offset if text is None else len(text.encode()[:offset].decode(errors="ignore"))


def lint_source(source: str, filename: str = "<source>") -> list:
    """The findings in one source text, as a list of :class:`Finding`. ``filename`` is what they call it; when it ends
    in ``.ipynb``, ``source`` is a notebook's JSON. Nothing is run."""
    try:
        return _check(_File(filename, source, filename.endswith(".ipynb")), _Options())
    except Unreadable as e:
        raise ValueError(f"{filename}: {e}") from None


def lint_paths(paths) -> list:
    """The findings in these ``.py`` and ``.ipynb`` files, and in those under these directories, as a list of
    :class:`Finding` sorted by path and place. Nothing is run. ``pyproject.toml`` is not read. A path that can't be read
    raises ``ValueError``."""
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    out = []
    for path in _files([os.fspath(p) for p in paths]):
        try:
            out += _check(_File.read(path), _Options())
        except Unreadable as e:
            raise ValueError(f"{path}: {e}") from None
    return out


_SKIPPED = {"__pycache__", "site-packages"}


def _files(paths, excluded=lambda path: False, problem=None) -> list:
    """The files to read, sorted, each once. ``problem`` is told of a directory that can't be read; without it, that
    raises. A pipe, or a link to nothing, isn't a file to read."""
    found = {}

    def unread(error):
        message = f"{error.filename}: {error.strerror or error}"
        if problem is None:
            raise ValueError(message)
        problem(message)
    for path in paths:
        if os.path.isdir(path):
            for folder, dirs, names in os.walk(path, onerror=unread):
                dirs[:] = sorted(d for d in dirs if d not in _SKIPPED and not d.startswith(".") and
                                 not excluded(os.path.normpath(os.path.join(folder, d))))
                for name in names:
                    full = os.path.normpath(os.path.join(folder, name))
                    if name.endswith((".py", ".ipynb")) and not excluded(full) and os.path.isfile(full):
                        found.setdefault(os.path.abspath(full), full)
        elif not os.path.exists(path):
            raise ValueError(f"{path}: no such file or directory")
        elif not os.path.isfile(path):
            raise ValueError(f"{path}: not a regular file")
        elif not path.endswith((".py", ".ipynb")):
            raise ValueError(f"{path}: not a .py or .ipynb file")
        else:
            found.setdefault(os.path.abspath(path), os.path.normpath(path))
    return sorted(found.values())


# --------------------------------------------------------------------------
# pyproject.toml
# --------------------------------------------------------------------------

def _settings(start: str) -> tuple:
    """``[tool.weir.lint]`` of the nearest ``pyproject.toml`` at or above ``start``, and that file's folder."""
    import tomllib
    folder = os.path.abspath(start)
    if not os.path.isdir(folder):
        folder = os.path.dirname(folder)
    while True:
        path = os.path.join(folder, "pyproject.toml")
        if os.path.isfile(path):
            try:
                with open(path, "rb") as f:
                    table = tomllib.load(f).get("tool", {}).get("weir", {}).get("lint", {})
            except (tomllib.TOMLDecodeError, UnicodeDecodeError, OSError, AttributeError) as e:
                raise ValueError(f"{path}: {e}") from None
            _check_settings(path, table)
            return table, folder
        up = os.path.dirname(folder)
        if up == folder:
            return {}, folder
        folder = up


def _check_settings(path: str, table) -> None:
    where = f"{path}: [tool.weir.lint]"
    if not isinstance(table, dict):
        raise ValueError(f"{where} must be a table")
    unknown = sorted(set(table) - {"select", "ignore", "exclude", "notes"})
    if unknown:
        raise ValueError(f"{where} has no setting {unknown[0]!r} (there are select, ignore, exclude and notes)")
    for name in ("select", "ignore", "exclude"):
        value = table.get(name, [])
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ValueError(f"{where} {name} must be a list of strings")
    if not isinstance(table.get("notes", True), bool):
        raise ValueError(f"{where} notes must be true or false")


def _codes(names, where: str) -> frozenset:
    codes = {n.strip().upper() for n in names if n.strip()}
    unknown = sorted(codes - set(RULES))
    if unknown:
        raise ValueError(f"{where}: no such code: {unknown[0]} (there are {', '.join(RULES)})")
    return frozenset(codes)


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def _printable(text: str) -> str:
    """Without what would act on the terminal: escape codes, and marks that turn the text's direction."""
    return re.sub("[\x00-\x08\x0a-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]",
                  lambda m: ascii(m[0])[1:-1], text)


def _place(f: Finding) -> str:
    cell = f"cell {f.cell}:" if f.cell is not None else ""
    return f"{_printable(f.path)}:{cell}{f.line}:{f.col}"


def _render(f: Finding, source: str, color: bool) -> str:
    """The layout of a compile error (``weir.diagnostics.render``)."""
    red, yellow, blue, bold, cyan, reset = \
        ("\x1b[31m", "\x1b[33m", "\x1b[34m", "\x1b[1m", "\x1b[36m", "\x1b[0m") if color else ("",) * 6
    hue = yellow if f.severity == "warning" else cyan
    if f.code is None:
        return f"{bold}{hue}note{reset}{bold}: {_printable(f.message)}{reset}\n --> " + \
            _printable(f.path) + (f":cell {f.cell}" if f.cell is not None else "")
    gutter = " " * len(str(f.line))
    end = f.end_col - 1 if f.end_line == f.line else len(source.rstrip())
    before, under = _printable(source[:f.col - 1]), _printable(source[f.col - 1:end])
    carets = re.sub(r"[^\t]", " ", before) + "^" * max(1, len(under))
    source = before + under + _printable(source[max(end, f.col - 1):])
    out = [f"{bold}{hue}{f.severity}[{f.code}]{reset}{bold}: {f.message}{reset}",
           f"{gutter} {blue}-->{reset} {_place(f)}",
           f"{gutter} {blue} |{reset}",
           f"{blue} {f.line} |{reset} {source}",
           f"{gutter} {blue} |{reset} {hue}{carets} {f.label}{reset}",
           f"{gutter} {blue} |{reset}"]
    for i, line in enumerate(map(_printable, f.help)):
        out.append(f"{gutter} {blue} ={reset} {bold}help{reset}: {line}" if i == 0 else f"{gutter}          {line}")
    return "\n".join(out)


def _many(n: int, what: str) -> str:
    return f"{n} {what}{'' if n == 1 else 's'}"


def _summary(findings, files) -> str:
    warned = sum(f.severity == "warning" for f in findings)
    notes = sum(f.severity == "note" and f.code is not None for f in findings)
    places = {f.path for f in findings if f.code is not None}
    scripts = sum(u.error is not None for file in files for u in file.units if not file.notebook)
    cells = sum(u.error is not None for file in files for u in file.units if file.notebook)
    where = f" in {_many(len(places), 'file')}" if places else ""
    codes = list(RULES)
    return (f"weir lint: {_many(warned, 'warning')}, {_many(notes, 'note')}{where} ({_many(len(files), 'file')} "
            f"checked; {_many(cells, 'cell')} not parsed" + (f", {_many(scripts, 'script')} not parsed" if scripts else "")
            + f").\nweir lint looks for {len(codes)} common patterns ({', '.join(codes)}). A clean run does not mean the "
            "code has no lookahead (`weir explain L0100`).")


def _text_report(findings, files, color: bool) -> str:
    source = {file.path: {u.cell: u.lines for u in file.units} for file in files}
    parts = [_render(f, source[f.path][f.cell][f.line - 1] if f.code else "", color) for f in findings]
    return "\n\n".join([*parts, _summary(findings, files)]) + "\n"


class _Positions:
    """The line of the notebook's text that holds each line of a cell. SARIF needs it, JSON's reader doesn't say."""

    _SPACE = re.compile(r"[ \t\r\n]*")
    _PLAIN = re.compile(r"[^ \t\r\n,\]}]+")

    def __init__(self, text: str):
        self.text = text
        self.cells: dict = {}               # the cell's position -> [(line, source line's text)] of its strings
        self.line, self.seen = 1, 0
        self.scan(0, ())

    def line_at(self, offset: int) -> int:
        self.line += self.text.count("\n", self.seen, offset)
        self.seen = offset
        return self.line

    def scan(self, i: int, path: tuple) -> int:
        """Read the value at ``i`` and note the strings of cells' sources; returns where it ends."""
        text, skip = self.text, self._SPACE.match
        i = skip(text, i).end()
        c = text[i]
        if c == '"':
            value, end = json.decoder.scanstring(text, i + 1)
            cell, key = self.source_of(path)
            if key:
                self.cells.setdefault(cell, []).append((self.line_at(i), value))
            return end
        if c not in "[{":
            return self._PLAIN.match(text, i).end()
        close, n = "]" if c == "[" else "}", 0
        i = skip(text, i + 1).end()
        while text[i] != close:
            key = n
            if c == "{":
                key, i = json.decoder.scanstring(text, i + 1)
                i = skip(text, i).end() + 1             # the colon
            i = skip(text, self.scan(i, (*path, key))).end()
            if text[i] == ",":
                i = skip(text, i + 1).end()
            n += 1
        return i + 1

    @staticmethod
    def source_of(path) -> tuple:
        """``("worksheets", 0, "cells", 3, "input", 5)``: cell 3 of sheet 0, and that it is in its source."""
        if "cells" in path[:3:2]:
            at = path.index("cells")
            if len(path) > at + 2 and path[at + 2] in ("source", "input"):
                return path[:at + 2], True
        return None, False

    def lines(self) -> list:
        """For each cell, in order: the notebook's line of each of the cell's lines."""
        out = {}
        for cell, strings in self.cells.items():
            rows, text = [], ""
            for line, value in strings:
                value = _newlines(value)
                if not text or text.endswith("\n"):
                    rows.append(line)
                rows += [line] * (value.count("\n") - value.endswith("\n"))
                text = value or text
            out[cell] = rows or [1]
        return out


def _notebook_lines(file: _File) -> dict:
    """``{cell number: [the .ipynb line of each source line]}``, or an empty dict if the text can't be followed."""
    try:
        found = _Positions(file.text).lines()
        book = json.loads(file.text)
        if "cells" in book:
            paths = [("cells", i) for i in range(len(book["cells"]))]
        else:
            paths = [("worksheets", s, "cells", i) for s, sheet in enumerate(book["worksheets"])
                     for i in range(len(sheet.get("cells", [])))]
        return {u.cell: found[paths[u.index]] for u in file.units if paths[u.index] in found}
    except (ValueError, KeyError, IndexError, AttributeError, TypeError, RecursionError):
        return {}


def _uri(path: str) -> str:
    from urllib.parse import quote
    try:
        relative = os.path.relpath(path)
    except ValueError:                      # another drive on Windows
        relative = path
    return quote(os.fsencode(relative.replace(os.sep, "/")))     # bytes: a name needn't be text


def _sarif(findings, files) -> str:
    """SARIF 2.1.0 (OASIS), which GitHub's code scanning and other CI tools read."""
    from . import __version__
    by_path = {file.path: file for file in files}
    lines: dict = {}
    index = {code: i for i, code in enumerate(RULES)}
    results, not_checked = [], []
    for f in findings:
        file = by_path[f.path]
        location: dict = {"artifactLocation": {"uri": _uri(f.path)}}
        message = f.message
        if file.notebook:
            # a column of a notebook's JSON isn't the cell's: lines only
            if f.path not in lines:
                lines[f.path] = _notebook_lines(file)
            rows = lines[f.path].get(f.cell)
            if rows:
                first = rows[f.line - 1] if f.line <= len(rows) else rows[0]
                last = rows[f.end_line - 1] if f.end_line <= len(rows) else first
                location["region"] = {"startLine": first, "endLine": max(first, last)}
            if f.code:
                message = f"cell {f.cell}, line {f.line}, column {f.col}: {message}"
        elif f.code:
            location["region"] = {"startLine": f.line, "startColumn": f.col, "endLine": f.end_line,
                                  "endColumn": f.end_col}
        if f.code is None:
            not_checked.append({"level": "note", "message": {"text": message},
                                "locations": [{"physicalLocation": location}]})
            continue
        results.append({"ruleId": f.code, "ruleIndex": index[f.code], "level": f.severity,
                        "message": {"text": "\n".join([message, *f.help])},
                        "locations": [{"physicalLocation": location}]})
    rules = [{"id": code, "shortDescription": {"text": text}, "fullDescription": {"text": EXPLANATIONS[code]},
              "help": {"text": EXPLANATIONS[code]}, "defaultConfiguration": {"level": "warning" if code in WARNS else "note"}}
             for code, text in RULES.items()]
    log = {"$schema": "https://json.schemastore.org/sarif-2.1.0.json", "version": "2.1.0", "runs": [{
        "tool": {"driver": {"name": "weir lint", "version": __version__,
                            "informationUri": "https://github.com/Dodaflop1/weir", "rules": rules}},
        "columnKind": "unicodeCodePoints",
        "invocations": [{"executionSuccessful": True, "toolExecutionNotifications": not_checked}],
        "results": results}]}
    return json.dumps(log, indent=2) + "\n"      # ASCII: right in any encoding the output has


# --------------------------------------------------------------------------
# The command
# --------------------------------------------------------------------------

def add_parser(sub) -> None:
    p = sub.add_parser(
        "lint", help="Find common lookahead mistakes in pandas code and notebooks, without running them.",
        description=("Look for common lookahead mistakes in pandas research code: negative shifts, full-sample "
                     "statistics, back-fills and the like. The files are read, never imported or run. A clean run does "
                     "not mean the code has no lookahead (`weir explain L0100`). Silence a finding with "
                     "`# weir: ignore[L0102]` on its line, or `# weir: ignore-file[L0102]` at the top of the file. "
                     "[tool.weir.lint] in pyproject.toml can set select, ignore, exclude and notes. L0101 and L0105 give "
                     "warnings. The other rules are less sure and give notes, which don't fail the run without "
                     "--strict."),
        epilog="Exit codes: 0 no warnings; 1 at least one warning; 2 a bad argument, or a file that can't be read.")
    p.add_argument("paths", nargs="+", metavar="PATH", help="A .py or .ipynb file, or a directory to search for both.")
    p.add_argument("--format", choices=("text", "sarif"), default="text",
                   help="text, or SARIF 2.1.0 for GitHub code scanning and other CI tools (default: text).")
    p.add_argument("--output", metavar="FILE", help="Write the report to FILE instead of the screen.")
    p.add_argument("--select", metavar="CODES", help="Only these codes, e.g. L0101,L0102.")
    p.add_argument("--ignore", metavar="CODES", help="Not these codes.")
    p.add_argument("--no-notes", action="store_true", help="Leave out the notes: the less sure rules, and forward returns.")
    p.add_argument("--strict", action="store_true", help="Notes fail the run too, and so do cells that don't parse.")


def _use_color(stream) -> bool:
    """The rules of ``weir.diagnostics``, for the stream the report goes to."""
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("WEIR_COLOR") or os.environ.get("FORCE_COLOR"):
        return True
    return hasattr(stream, "isatty") and stream.isatty()


def command(args) -> int:
    """``weir lint``: 0 without warnings, 1 with one, 2 for a bad argument or a file that can't be read."""
    failed = False

    def fail(message) -> int:
        nonlocal failed
        failed = True
        print(f"weir lint: {_printable(str(message))}", file=sys.stderr)
        return 2
    try:
        table, folder = _settings(args.paths[0])
        select = _codes(args.select.split(","), "--select") if args.select is not None else \
            _codes(table["select"], "pyproject.toml select") if "select" in table else frozenset(RULES)
        ignore = _codes(args.ignore.split(","), "--ignore") if args.ignore is not None else \
            _codes(table.get("ignore", ()), "pyproject.toml ignore")
        if not select:
            raise ValueError(f"{'--select' if args.select is not None else 'pyproject.toml select'} names no code")

        def excluded(path) -> bool:
            relative = os.path.relpath(os.path.abspath(path), folder).replace(os.sep, "/")
            parts = relative.split("/")
            heads = ["/".join(parts[:n]) for n in range(1, len(parts) + 1)]
            return any(fnmatch.fnmatchcase(h, g.strip("/")) for g in table.get("exclude", ())
                       for h in (heads if "/" in g.strip("/") else parts))      # `old` anywhere, `src/old` there
        paths = _files(args.paths, excluded, fail)
    except ValueError as e:
        return fail(e)
    options = _Options(select - ignore, table.get("notes", True) and not args.no_notes)
    findings, files = [], []
    for path in paths:
        try:
            file = _File.read(path)
            found = _check(file, options)
        except Unreadable as e:
            fail(f"{path}: {e}")
            continue
        except Exception as e:                      # a bug of the linter's: this file's findings, not the others'
            fail(f"{path}: not checked, by a fault in weir lint: {type(e).__name__}: {e}")
            continue
        files.append(file)
        findings += found
    if args.format == "sarif":
        text = _sarif(findings, files)
    else:
        text = _text_report(findings, files, args.output is None and _use_color(sys.stdout))
    if args.output is not None:
        try:
            with open(args.output, "w", encoding="utf-8", errors="backslashreplace", newline="\n") as f:
                f.write(text)
        except OSError as e:
            return fail(f"{args.output}: {e.strerror or e}")
    else:
        if hasattr(sys.stdout, "reconfigure"):      # a character the console can't show must not lose the report
            sys.stdout.reconfigure(errors="backslashreplace")
        sys.stdout.write(text)
    if failed:
        return 2
    return int(any(f.severity == "warning" or args.strict for f in findings))
