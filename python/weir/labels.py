"""Training sets: features and labels from one function, kept apart by the compiler (design 0030).

A label looks ahead: the next five rows' return. ``@weir.training_set`` is the only place where ``lead`` is legal,
and what it returns is a **label**, a type that remembers how many rows later it is known and spreads through every
op. A label can't become a feature, a signal's output, an order or a filter (W0108), and a training set's labels are
never saved or run live (W0110). The features are an ordinary :class:`weir.Signal`.

How a label is computed (D4, §3.2): it is a causal program, evaluated on the row where the label becomes known and
moved back on its own instrument's rows. ``lead(close, 5) / close`` at row *t* is ``close / lag(close, 5)`` at row
*t* + 5. So labels run on the same engines as signals, with no kernel that reads ahead.
"""

from __future__ import annotations

import ast
import functools
import inspect
import linecache
import numbers
import sys
import textwrap
import warnings

import numpy as np

from . import panel, ticks
from . import expr as _expr
from .compiler import Layout, Signal, _adjusted_output, _engine, lower
from .diagnostics import Diagnostic, WeirError, WeirWarning, caller_loc
from .expr import (BAR, CS_OPS, MAX_WINDOW, STATEFUL, Expr, _as_float, _binary, _need_series, _poison, _public_name,
                   _report_once, _unary_num, lead, report)
from .units import CASH_ADJ, Bool, Price, Ratio

__all__ = ["fwd_return"]


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
def _rows(k: int) -> str:
    return f"{k} row{'s' if k != 1 else ''}"


def _source(loc) -> str | None:
    """The source text a location covers, on one line."""
    if loc is None or loc.col is None or loc.end_col is None:
        return None
    lines = [linecache.getline(loc.filename, n).rstrip("\n").encode()
             for n in range(loc.lineno, (loc.end_lineno or loc.lineno) + 1)]
    if len(lines) == 1:
        lines = [lines[0][loc.col:loc.end_col]]
    else:
        lines = [lines[0][loc.col:], *lines[1:-1], lines[-1][:loc.end_col]]
    return " ".join(ln.decode(errors="replace").strip() for ln in lines) or None


def _label_text(e: Expr) -> tuple:
    """``(source text, label)`` of the label that ``e`` reads: the operand as its author wrote it (``fwd`` in ``fwd /
    vol``), or the text of ``e`` itself when it is the label."""
    text = _source(e.loc)
    tree = None
    if text is not None:
        try:
            tree = ast.parse(textwrap.dedent(text), mode="eval").body
        except (SyntaxError, ValueError):
            pass
    hits = [i for i, a in enumerate(e.args) if a.leads]
    if tree is not None and hits and e.op != "lead":
        a, side = e.args[hits[0]], None
        if isinstance(tree, ast.BinOp):
            side = (tree.left, tree.right)[hits[0]] if len(e.args) == 2 else None
        elif isinstance(tree, ast.Compare) and len(tree.comparators) == 1 and len(e.args) == 2:
            side = (tree.left, tree.comparators[0])[hits[0]]
        elif isinstance(tree, ast.UnaryOp):
            side = tree.operand
        elif isinstance(tree, ast.Call) and tree.args and isinstance(tree.args[0], ast.Name) and hits[0] == 0:
            side = tree.args[0]
        if side is not None and a.horizon:
            return ast.unparse(side), a
    return text, e


def leak(e: Expr, what: str, loc=None) -> Diagnostic:
    """W0108: the label ``e`` where a value known on its own row is needed (``what``)."""
    text, lab = _label_text(e)
    h, name = max(lab.horizon, 1), text if text is not None and len(text) <= 60 else None
    if not e.horizon:  # lowered to an ordinary value, but in another program than the one it was made in
        return Diagnostic("W0108", f"label leak: {what} is a value made inside a training set", loc or e.loc,
                          "from a training set", ["a training set's values belong to its own function: compute this "
                                                  "one from the program's own inputs"])
    reads = (f"`{name}` is a label, known {_rows(h)} later" if lab is e and name else
             f"reads `{name}`, a label known {_rows(h)} later" if name else f"a label, known {_rows(h)} later")
    hints = [("features must be known when their row ends" if what == "a feature" else
              f"{what} must be known when the row ends") + "; a label is known only after its horizon"]
    if e.pinned == "cs":
        hints.append("`lag` never makes a cross-sectional label known: rows on another instrument may lie further "
                     "ahead. Compare past values instead, e.g. `cs_rank(close / lag(close, 5) - 1)`")
    else:
        hints.append(f"`lag({name or 'x'}, {h})` is known on this row, if the past "
                     f"{'return' if 'return' in (_source(lab.loc) or '') else 'value'} is what you meant")
    return Diagnostic("W0108", f"label leak: {what} is computed from a label", loc or e.loc, reads, hints)


def refuse(e: Expr, what: str, loc=None) -> None:
    report(leak(e, what, loc))


def refuse_timeframe(e: Expr) -> None:
    """W0109: a label where the rows of a higher timeframe (or of events) are counted."""
    if e.op == "tf":
        message, label = "a higher timeframe can't aggregate a label", "buckets are spans of time, not rows"
    else:
        clock = next(iter(e.clocks), None)
        message = (f"`{_public_name(e)}` steps on the {getattr(clock, 'label', 'higher timeframe')} clock, but reads "
                   "a label")
        label = "a label's horizon counts the base rows"
    _report_once(Diagnostic("W0109", message, e.loc, label,
                            ["purging needs a horizon that is a fixed number of base rows",
                             "aggregate first and look ahead on the base rows, or label with `fwd_return(close, h)`"]))


def _no_horizon(message, loc, label, hints) -> Expr:
    report(Diagnostic("W0109", message, loc, label, hints))
    return _poison(loc)


def lead_label(x, k, loc) -> Expr:
    """``lead`` inside a training set (D1, D3)."""
    if isinstance(k, bool) or not isinstance(k, numbers.Integral) or not 1 <= k < MAX_WINDOW:
        shown = "a series" if isinstance(k, Expr) else f"`{k!r}`"
        return _no_horizon(f"`lead` needs a positive whole number of rows, found {shown}", loc,
                           "a label's horizon is a constant",
                           ["the splits drop the training rows whose labels overlap the test rows, so the horizon "
                            "must be fixed when the training set is compiled", "for past data use `lag(x, k)`"])
    x = _need_series(x, "lead", loc, allow_time=True)
    if x is None:
        return _poison(loc)
    if x.in_step:
        return _no_horizon("`lead` of a `scan`'s state inside its step", loc, "the state's future",
                           ["the step computes the state row by row, so its next value doesn't exist yet",
                            "take the `lead` of what `scan` returns, outside the step"])
    if x.clocks - {BAR}:
        c = next(iter(sorted((c for c in x.clocks if c != BAR), key=lambda c: c.label)))
        events = _expr._is_event_clock(c)
        return _no_horizon(
            f"`lead` of a value on {'the ' + c.label + ' events' if events else 'the ' + c.label + ' clock'}", loc,
            "how many rows ahead?",
            ["the next event has no horizon in rows" if events else
             "a higher timeframe's next bar has no fixed horizon in base rows",
             "a label's horizon counts the base rows: take the `lead` of a base-row value, e.g. `lead(close, 5)`"])
    return Expr("lead", (x,), (int(k),), x.ty, loc)


def check_program(name: str, out) -> list:
    """W0108 for the outputs of a compiled program that hold a label, or any value of a training set's trace, however
    it got there (through a global, an ``Orders`` field, a portfolio's weights)."""
    values = out.items() if isinstance(out, dict) else [(None, out)]
    bad = next((v for _, v in values if isinstance(v, Expr) and v.leads), None)
    return [] if bad is None else [leak(_origin(bad), f"`{name}`")]


def _origin(e: Expr) -> Expr:
    """The first node with a source location on the way from ``e`` down to its label (an ``Orders`` field reaches the
    outputs through the broker's own nodes, which have none)."""
    while e.loc is None:
        below = [a for a in e.args if a.leads]
        if not below:
            break
        e = max(below, key=lambda a: a.horizon)
    return e


class LabelsNotLive(WeirError):
    """W0110, raised by a call: a sweep never records it as one setting's error."""


def live_error(name: str, what: str, instead: str = "`{name}.features` is the signal that runs live") -> WeirError:
    """W0110: a training set where a program that can run live is needed."""
    return LabelsNotLive([Diagnostic(
        "W0110", f"{what} of the training set `{name}`: its labels don't exist live", None, "",
        ["a label is known only after its horizon", instead.format(name=name)])])


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------
def fwd_return(price, h: int, skip: int = 0, log: bool = False) -> Expr:
    """The return of ``price`` over the next ``h`` rows, a label for a training set: ``lead(price, skip + h) /
    lead(price, skip) - 1``, known ``skip + h`` rows later. ``log=True`` gives its logarithm instead.

    * ``fwd_return(open, h, skip=1)`` is what a Weir strategy earns by entering on this row's signal, at the next
      open, and holding ``h`` bars. It is the label to train a trading model on.
    * ``fwd_return(close, h)`` is the close-to-close return of the research literature. No order gets it: a signal
      computed at a close fills at the next open.

    When an instrument of a panel delists inside the horizon, the return ends at the delisting bar's close (from the
    ``close`` input), so instruments that disappear keep their labels. When the data ends first, the label is
    unknown (NaN), never a shorter return; ``frame().censored`` counts those rows."""
    loc = caller_loc()
    if isinstance(skip, bool) or not isinstance(skip, numbers.Integral) or skip < 0:
        return _no_horizon(f"`skip=` of `fwd_return` must be a whole number of rows, at least 0, found `{skip!r}`", loc,
                           "skip=", ["`skip=1` enters at the next row, as an order does"])
    if isinstance(h, bool) or not isinstance(h, numbers.Integral) or h < 1:
        shown = "a series" if isinstance(h, Expr) else f"`{h!r}`"
        return _no_horizon(f"`fwd_return` needs a positive whole number of rows, found {shown}", loc,
                           "a label's horizon is a constant", ["e.g. `fwd_return(open, 5, skip=1)`"])
    price = _need_series(price, "fwd_return", loc)
    if price is None:
        return _poison(loc)
    skip, h, base = int(skip), int(h), price
    if not (_expr._TRAINING and _expr._TRAINING[-1] is not None):
        return lead(price, skip + h)  # W0101
    while base.op == "lead":  # the return of a price some rows ahead: the same return, from those rows on
        skip, base = skip + int(base.params[0]), base.args[0]
    base, end = _with_delisting(base, loc)
    last = lead(end, skip + h)
    first = lead(base, skip) if skip else base
    ratio = _binary("div", last, first, loc)
    return _unary_num("log", ratio, loc, need_ratio=True) if log else _binary("sub", ratio, 1.0, loc)


def _with_delisting(price: Expr, loc) -> tuple:
    """``(price, its exit)``: the exit also holds, past an instrument's delisting, the delisting bar's close (D5): a
    ``carry`` node, which the label program reads as that and the features as the price itself."""
    ctx = _expr._TRAINING[-1]
    if price.horizon or price.clocks - {BAR} or not price.ty.is_num or \
            (price.ty.unadjusted() != Price and price.ty.tick is None):
        return price, price
    close = ctx["close"]
    if close is None or (close.ty.unadjusted() != Price and close.ty.tick is None):
        ctx["no_close"] = ctx["no_close"] or loc
        return price, price
    if price.ty.adjusted and not price.ty.vendor and not close.ty.adjusted:
        close = _expr.adjusted(close, dividends=price.ty == Price * CASH_ADJ)
        if close.ty != price.ty:
            return price, price
    if price.ty != close.ty:
        if price.ty.adjusted or close.ty.adjusted:
            ctx["no_close"] = ctx["no_close"] or loc
            return price, price
        price, close = _as_float(price), _as_float(close)
    return price, Expr("carry", (price, close), (), price.ty, loc)


# ---------------------------------------------------------------------------
# The rewrite (D4, §3.2)
# ---------------------------------------------------------------------------
def _copy(e: Expr, args, ty=None) -> Expr:
    """``e`` with other arguments: its clock and gate stay, as they were inferred where it was written."""
    new = object.__new__(Expr)
    for name in Expr.__slots__:
        setattr(new, name, getattr(e, name))
    new.args = tuple(args)
    new.horizon, new.pinned, new.leads = 0, None, False
    if ty is not None:
        new.ty = ty
    return new


def _rebuild(e: Expr, args) -> Expr:
    """``e`` with other arguments, its step rewritten to read them when it is a ``scan``."""
    new = _copy(e, args)
    if e.op != "scan":
        return new
    states, outputs = e.scan
    memo = {id(old): n for old, n in zip(e.args, args)}
    memo.update((id(s), s) for s in states)
    stack = list(outputs)
    while stack:
        n = stack[-1]
        if id(n) in memo:
            stack.pop()
            continue
        todo = [a for a in n.args if id(a) not in memo]
        if todo:
            stack += todo
            continue
        memo[id(n)] = n if n.op in ("const", "state") else _rebuild(n, [memo[id(a)] for a in n.args])
        stack.pop()
    new.scan = (states, tuple(memo[id(o)] for o in outputs))
    return new


def _lagged(e: Expr, d: int) -> Expr:
    """``e``'s value ``d`` base rows ago. A constant is the same on every row, those before the first included."""
    if d == 0 or (not e.clocks and not e.in_step):
        return e
    _expr._ON.append(BAR)  # rows of the program, whatever clock the value is held from
    try:
        return Expr("lag", (e,), (int(d),), e.ty, e.loc)
    finally:
        _expr._ON.pop()


class _Rewrite:
    """``rewrite(e, d)``: a causal expression whose value at row *u* is ``e``'s at row *u* - *d*, for ``d`` at least
    ``e``'s horizon. ``lead(x, k)`` read *d* rows late is ``x`` read *d* - *k* rows late, and a value known on its
    own row is a leaf, lagged as a whole.

    ``leaf`` gives the expression that stands for a leaf (a column already computed, in a label's program), or None
    to keep it: the features' own program. ``carry`` likewise stands for a ``carry`` node."""

    def __init__(self, leaf=None, carry=None):
        self.leaf, self.carry, self.memo = leaf, carry, {}

    def _plan(self, e: Expr, d: int):
        """``(children, build)``: the ``(expression, delay)`` pairs it needs, and how to put them together."""
        if e.op == "carry":
            if self.carry is not None:
                return [], lambda: _lagged(self.carry(e), d)
            return [(e.args[0], d)], lambda x: x
        if e.horizon:
            if e.op == "lead":
                return [(e.args[0], d - int(e.params[0]))], lambda x: x
            if e.op == "lag":
                return [(e.args[0], d + int(e.params[0]))], lambda x: x
            return [(a, d) for a in e.args], lambda *xs: _rebuild(e, xs)
        if not e.clocks and not e.leads:
            return [], lambda: e
        if self.leaf is not None:
            return [], lambda: _lagged(self.leaf(e), d)
        if not e.leads:
            return [], lambda: _lagged(e, d)
        if e.op == "lag" and e.args[0].horizon:  # a lowered label (§3.1)
            return [(e.args[0], int(e.params[0]) + d)], lambda x: x
        return [(a, 0) for a in e.args], lambda *xs: _lagged(_rebuild(e, xs), d)

    def __call__(self, root: Expr, delay: int) -> Expr:
        memo, stack = self.memo, [(root, delay)]
        while stack:  # iterative: a long chain of ops must not reach Python's recursion limit
            e, d = stack[-1]
            if (id(e), d) in memo:
                stack.pop()
                continue
            assert d >= 0, "a label read before its horizon"
            children, build = self._plan(e, d)
            todo = [c for c in children if (id(c[0]), c[1]) not in memo]
            if todo:
                stack += todo
                continue
            memo[(id(e), d)] = build(*[memo[(id(c), k)] for c, k in children])
            stack.pop()
        return memo[(id(root), delay)]


class _Part:
    """A column a label's program reads or gives: ``kind`` is ``"leaf"`` (a causal value, output ``index`` of the
    leaves' signal), ``"lane"`` (a label computed on each instrument's own rows, then moved back ``horizon`` rows),
    ``"cs"`` (computed at the row, across instruments, §3.3) or ``"shift"`` (a cross-sectional label ``horizon`` rows
    ahead)."""

    def __init__(self, kind, e, ir=None, inputs=(), horizon=0, index=None):
        self.kind, self.e, self.ir, self.inputs, self.horizon, self.index = kind, e, ir, inputs, horizon, index


DEAD = -1  # the input of a label program that is true past an instrument's delisting


class LabelPlan:
    """How a training set's labels are computed, built from one trace of its function: ``leaves``, the causal values
    they read, and one part per column, each after the parts it reads."""

    def __init__(self, labels: dict, no_close):
        self.no_close = no_close
        self.leaves: list = []
        self.parts: list = []
        self.keep: list = []  # the expressions the memo's ids name
        self.memo: dict = {}
        self.causal = _Rewrite()
        self.labels = {name: (e, self.column(e)) for name, e in labels.items()}
        self.horizons = {name: e.horizon for name, e in labels.items()}

    def _add(self, part: _Part) -> int:
        self.parts.append(part)
        self.memo[id(part.e)] = len(self.parts) - 1
        self.keep.append(part.e)
        return len(self.parts) - 1

    def _leaf(self, e: Expr) -> int:
        if id(e) not in self.memo:
            out = self.causal(e, 0)
            if out.ty.adjusted:  # an adjusted level may be read here: only ratios of it reach a label
                out = _copy(out, out.args, out.ty.unadjusted())
            self.leaves.append(out)
            self._add(_Part("leaf", e, index=len(self.leaves) - 1))
        return self.memo[id(e)]

    def column(self, e: Expr) -> int:
        """The part that gives ``e``'s value on its own row."""
        if id(e) in self.memo:
            return self.memo[id(e)]
        if not e.horizon:
            return self._leaf(e)
        if e.pinned == "cs":
            self._masks(e)  # before the part itself, whose `known_at` reads them
            if id(e) in self.memo:
                return self.memo[id(e)]
        if e.pinned == "cs" and e.op == "lead":
            return self._add(_Part("shift", e, inputs=(self.column(e.args[0]),), horizon=int(e.params[0])))
        inputs: list = []  # the parts the program reads, in input order

        def read(part, ty) -> Expr:
            if part not in inputs:
                inputs.append(part)
            return Expr("input", (), (float(inputs.index(part)),), ty, None)

        if e.pinned == "cs":
            root, kind, horizon = self._across(e, read), "cs", 0
        else:
            def carry(node) -> Expr:
                price, close = (read(self._leaf(a), a.ty) for a in node.args)
                held = Expr("ffill", (close,), (), close.ty, None)
                return Expr("where", (read(DEAD, Bool), held, price), (), price.ty, None)
            root = _Rewrite(lambda leaf: read(self._leaf(leaf), leaf.ty), carry)(e, e.horizon)
            kind, horizon = "lane", e.horizon
        ir = lower([_as_float(root)], len(inputs))
        ir.inputs = [(f"c{i}", self._type(p)) for i, p in enumerate(inputs)]
        return self._add(_Part(kind, e, ir, tuple(inputs), horizon))

    def _type(self, part):
        ty = Bool if part == DEAD else self.parts[part].e.ty
        return ty if ty.tick is not None else Ratio

    def _across(self, root: Expr, read) -> Expr:
        """``root`` as a program of its row: cross-sectional ops, and what is computed from them (§3.3)."""
        memo, stack = {}, [root]
        while stack:
            e = stack[-1]
            if id(e) in memo:
                stack.pop()
                continue
            if not e.horizon and not e.clocks and not e.leads:
                memo[id(e)] = e
            elif e.pinned != "cs" or e.op == "lead":
                memo[id(e)] = read(self.column(e), e.ty)
            else:
                todo = [a for a in e.args if id(a) not in memo]
                if todo:
                    stack += todo
                    continue
                memo[id(e)] = _rebuild(e, [memo[id(a)] for a in e.args])
            stack.pop()
        return memo[id(root)]

    def _masks(self, root: Expr) -> None:
        """The columns that say who is compared in each cross-section below ``root``, for its ``known_at``."""
        seen, stack = set(), [root]
        while stack:
            e = stack.pop()
            if id(e) in seen or not e.horizon:
                continue
            seen.add(id(e))
            if e.op in CS_OPS:
                for a in e.args:
                    if a.op != "const":
                        self.column(a)
            stack += e.args

    # --- running ---------------------------------------------------------------------------------------------
    def run(self, rows: "Rows", leaves: np.ndarray, eng) -> dict:
        """Each label's ``(values, known_at in µs)``, one per long row: ``known_at`` is infinite, and the value NaN,
        where the label isn't known by the end of the data."""
        known = _KnownAt(self, rows)
        values: list = []
        known.values = values
        for part in self.parts:
            if part.kind == "leaf":
                values.append(self._counts(leaves[part.index], part.e))
                continue
            if part.kind == "shift":
                got = rows.ahead(values[part.inputs[0]], part.horizon)
            elif part.kind == "cs":
                got = rows.across(part.ir, [values[p] for p in part.inputs], eng)
            else:
                cols = [rows.dead(part.horizon) if p == DEAD else rows.padded(values[p], part.horizon)
                        for p in part.inputs]
                got = rows.along(part.ir, cols, part.horizon, eng)
            if part.kind != "shift":
                got = self._counts(got, part.e)
            values.append(np.where(np.isfinite(known.of(part.e)), got, np.nan))
        return {name: (self._prices(values[p], e), known.of(e)) for name, (e, p) in self.labels.items()}

    @staticmethod
    def _counts(x, e):
        """An engine's output (prices) as a program's input: whole ticks for a ticked price."""
        return x if e.ty.tick is None else ticks.tick_counts(np.asarray(x), e.ty.tick, "a label")

    @staticmethod
    def _prices(x, e):
        return x if e.ty.tick is None else ticks.prices(np.asarray(x, dtype=np.float64), e.ty.tick)


class Rows:
    """The rows of the data, by instrument: ``us`` (R,) each long row's start, ``bar`` the bar's length, ``lane`` and
    ``t`` each row's instrument and grid row, ``delisted`` (N,) whether each instrument's rows end before the
    data's. Per-instrument work runs on rows numbered from each instrument's own first one."""

    def __init__(self, us, bar, lane, t, lanes: int, times: int, layout: Layout):
        self.us, self.bar, self.lane, self.t = us, bar, lane, t
        self.lanes, self.times, self.layout = lanes, times, layout
        self.R = len(us)
        self.order = np.lexsort((us, lane))  # lane after lane, each in time order
        self.count = np.bincount(lane, minlength=lanes)
        self.start = np.concatenate([[0], np.cumsum(self.count)])[:-1].astype(np.int64)
        self.last_t = np.full(lanes, -1, dtype=np.int64)
        np.maximum.at(self.last_t, lane, t)
        self.delisted = self.last_t < times - 1
        self.pos = np.empty(self.R, dtype=np.int64)  # each long row's number on its own instrument
        self.pos[self.order] = np.arange(self.R) - np.repeat(self.start, self.count)

    @property
    def end(self) -> np.ndarray:
        return self.us + self.bar

    def _spread(self, pad: int):
        """``(lane, row)`` of every cell when each instrument has ``pad`` more rows, lane after lane."""
        n = self.count + pad
        lane = np.repeat(np.arange(self.lanes), n)
        first = np.concatenate([[0], np.cumsum(n)])[:-1]
        return lane, np.arange(int(n.sum())) - np.repeat(first, n)

    def padded(self, x, pad: int, fill=np.nan) -> np.ndarray:
        """``x`` lane after lane, with ``pad`` rows of ``fill`` after each instrument's last."""
        lane, row = self._spread(pad)
        out = np.full(len(lane), fill, dtype=np.float64)
        out[row < self.count[lane]] = np.asarray(x)[self.order]
        return out

    def dead(self, pad: int) -> np.ndarray:
        lane, row = self._spread(pad)
        return ((row >= self.count[lane]) & self.delisted[lane]).astype(np.float64)

    def along(self, ir, cols: list, h: int, eng) -> np.ndarray:
        """The program ``ir`` on each instrument's own rows, padded by ``h``, moved back ``h`` rows: ``out[t] =
        g[t + h]`` (D4)."""
        lane, row = self._spread(h)
        order = np.lexsort((lane, row))  # the engine's long layout: row after row
        out = np.empty(len(lane))
        got = _program(ir, eng).batch_panel_long([np.ascontiguousarray(c[order]) for c in cols], row[order], lane[order],
                                                 self.lanes, int(row.max()) + 1 if len(row) else 0)
        out[order] = got[0]
        res = np.empty(self.R)
        res[self.order] = out[row >= h]  # each instrument's rows h, h + 1, ...: one per row of the data
        return res

    def across(self, ir, cols: list, eng) -> np.ndarray:
        """The program ``ir`` on the data's own rows, as a backtest runs it."""
        if self.layout.kind is None:
            return np.array(_program(ir, eng).batch([np.ascontiguousarray(c) for c in cols])[0])
        g = self.layout.g
        arrays, t, lane, cells = panel.to_engine(g, cols)
        out = _program(ir, eng).batch_panel_long([np.ascontiguousarray(c) for c in arrays], t, lane, len(g.lanes),
                                                 g.shape[0], cells)
        return np.array(panel.from_engine(out, cells)[0])

    def ahead(self, x, k: int, past=np.nan, own=None) -> np.ndarray:
        """``x`` ``k`` rows ahead on each instrument (behind, for a negative ``k``), ``past`` where there is none."""
        at = self.pos + k
        ok = (at >= 0) & (at < self.count[self.lane])
        out = np.broadcast_to(np.asarray(past, dtype=np.float64), (self.R,)).copy()
        out[ok] = np.asarray(x)[self.order[self.start[self.lane[ok]] + at[ok]]]
        return out


def _program(ir, eng):
    from . import engine_py
    return eng.RustProgram(ir) if eng is not None else engine_py.PyProgram(ir)


class _KnownAt:
    """When each label is known (D7), in µs: the end of the last row it reads, infinite where the data ends first.

    ``lead(x, k)`` is known when ``x`` is, ``k`` rows on; a delisting's carried close at the end of the delisting bar;
    an op when the last of its inputs is; and a stateful op no earlier than on any row before (it carries them). A
    cross-section is known when the last of the instruments it compares is (§3.3)."""

    def __init__(self, plan: LabelPlan, rows: Rows):
        self.plan, self.rows, self.memo, self.values = plan, rows, {}, []

    def of(self, e: Expr) -> np.ndarray:
        """(R,): ``e``'s known_at on each long row."""
        return self._at(e, 0)

    def _at(self, root: Expr, ahead: int) -> np.ndarray:
        memo, stack = self.memo, [(root, ahead)]
        while stack:
            e, k = stack[-1]
            if (id(e), k) in memo:
                stack.pop()
                continue
            need = self._needs(e, k)
            todo = [n for n in need if (id(n[0]), n[1]) not in memo]
            if todo:
                stack += todo
                continue
            memo[(id(e), k)] = self._combine(e, k, [memo[(id(a), j)] for a, j in need])
            stack.pop()
        return memo[(id(root), ahead)]

    def _needs(self, e, k) -> list:
        if not e.horizon or e.op in CS_OPS and k:
            return [(e, 0)] if e.horizon else []
        if e.op == "lead":
            return [(e.args[0], k + int(e.params[0]))]
        if e.op == "lag" and k >= int(e.params[0]):
            return [(e.args[0], k - int(e.params[0]))]
        if k and (e.op in STATEFUL):
            return [(e, 0)]
        return [(a, k) for a in e.args if a.op != "const"]

    def _combine(self, e, k, got) -> np.ndarray:
        rows, end = self.rows, self.rows.end
        if not e.horizon:  # known at the end of its own row, or, past a delisting, of the delisting bar's
            if not e.clocks:  # a constant
                return end
            if e.op != "carry":
                return rows.ahead(end, k, np.inf)
            last = end[rows.order[(rows.start + rows.count - 1)[rows.lane]]]
            return rows.ahead(end, k, np.where(rows.delisted[rows.lane], last, np.inf))
        if k and (e.op in STATEFUL and not (e.op == "lag" and k >= int(e.params[0])) or e.op in CS_OPS):
            return rows.ahead(got[0], k, np.inf)
        if e.op == "lead":
            return np.maximum(got[0], end)
        if e.op == "lag" and k >= int(e.params[0]):
            return np.maximum(got[0], end)
        out = functools.reduce(np.maximum, got, end)
        if e.op == "lag":
            return np.maximum(rows.ahead(out, -int(e.params[0]), -np.inf), end)
        if e.op in STATEFUL:
            lane_major = out[rows.order]
            for s, n in zip(rows.start, rows.count):
                np.maximum.accumulate(lane_major[s:s + n], out=lane_major[s:s + n])
            out = np.empty_like(out)
            out[rows.order] = lane_major
            return out
        if e.op in CS_OPS:
            return self._across(e, got[0])
        return out

    def _across(self, e, known) -> np.ndarray:
        rows = self.rows
        x, by, among = e.args
        val = self.values[self.plan.memo[id(x)]] if x.op != "const" else np.zeros(rows.R)
        in_it = ~np.isnan(val)
        key = rows.t.astype(np.int64)
        if by.op != "const":
            group = self.values[self.plan.memo[id(by)]]
            in_it &= ~np.isnan(group)
            _, codes = np.unique(np.where(np.isnan(group), -np.inf, group), return_inverse=True)
            key = key * (int(codes.max(initial=0)) + 1) + codes
        if among.op != "const":
            in_it &= self.values[self.plan.memo[id(among)]] == 1.0
        _, key = np.unique(key, return_inverse=True)
        latest = np.full(int(key.max(initial=-1)) + 1, -np.inf)
        np.maximum.at(latest, key[in_it], known[in_it])
        return np.where(in_it, latest[key], known)


# ---------------------------------------------------------------------------
# @training_set
# ---------------------------------------------------------------------------
class TrainingSet:
    """What a ``@training_set`` function returns, ``TrainingSet(features={...}, labels={...})``, and what the
    decorator gives back: the compiled training set.

    A compiled training set has ``features``, the :class:`weir.Signal` that computes the features and runs live
    beside the model, ``horizons``, how many rows later each label is known, and ``frame(data)``."""

    def __init__(self, features: dict, labels: dict):
        for what, d in (("features", features), ("labels", labels)):
            if not isinstance(d, dict):
                raise TypeError(f"TrainingSet({what}=) takes a dict of name -> series, not {type(d).__name__}")
        self.features = features
        self.labels = labels
        self.name = None
        self.horizons = None
        self._leaves = self._plan = None

    @classmethod
    def _compile(cls, fn, name, annotation_locals):
        holder: dict = {}
        features = Signal(_features_of(fn), name or fn.__name__, annotation_locals=annotation_locals)
        leaves = Signal(_leaves_of(fn, holder), name or fn.__name__, annotation_locals=annotation_locals)
        self = cls.__new__(cls)
        self.name, self.features, self._leaves, self._plan = features.name, features, leaves, holder["plan"]
        self.horizons = dict(self._plan.horizons)
        self.labels = tuple(self.horizons)
        self.__doc__, self.__wrapped__ = fn.__doc__, fn
        return self

    def __repr__(self) -> str:
        if self.name is None:
            return f"<TrainingSet: features {list(self.features)}, labels {list(self.labels)}>"
        labels = ", ".join(f"{n} (known {_rows(h)} later)" for n, h in self.horizons.items())
        return f"<training set {self.name}: features {', '.join(self.features.output_names)}; labels {labels}>"

    def _need_compiled(self):
        if self.name is None:
            raise TypeError("TrainingSet(features=, labels=) is what a @weir.training_set function returns: decorate "
                            "the function, then call `.frame(data)` on it")

    def __call__(self, *args):
        self._need_compiled()
        if not _expr._TRACES:
            raise TypeError(f"`{self.name}` is a training set; use `{self.name}.frame(data)`")
        loc = caller_loc()
        report(Diagnostic("W0110", f"the training set `{self.name}` is called inside another program", loc,
                          "its labels don't exist live", [f"`{self.name}.features(...)` gives its features"]))
        return _poison(loc)

    # --- what needs a program that can run live (W0110) --------------------------------------------------------
    def save(self, *args, **kwargs):
        """Always an error (W0110): labels are never saved. Save ``features``."""
        self._need_compiled()
        raise live_error(self.name, "`save()`", "save the features: `{name}.features.save(path)`")

    def live(self, *args, **kwargs):
        """Always an error (W0110): labels don't exist live. Run ``features`` live."""
        self._need_compiled()
        raise live_error(self.name, "`live()`", "run the features: `{name}.features.live()`")

    def warmup(self, *args, **kwargs):
        """Always an error (W0110): labels don't exist live. Warm up ``features.live()``."""
        self._need_compiled()
        raise live_error(self.name, "`warmup()`", "warm up the features: `{name}.features.live()`, then `.warmup(data)`")

    def backtest(self, *args, **kwargs):
        """Always an error (W0110): a training set isn't a signal. Backtest ``features``, or export ``frame()``."""
        self._need_compiled()
        raise live_error(self.name, "`backtest()`", "`{name}.frame(data)` gives features and labels, and "
                                                   "`{name}.features.backtest(data)` the features alone")

    # --- the export (D11) ------------------------------------------------------------------------------------
    def frame(self, data=None, *, engine: str | None = None, bar=None, **cols):
        """The training data: a :class:`weir.ml.TrainingFrame`, with the features, the labels in a frame of their own,
        and when each label is known. ``data`` and the other arguments are ``backtest``'s, a panel or one instrument;
        the rows need times (a ``DatetimeIndex`` or a ``Time`` input).

        ``bar``: the bar's length (``"1D"``). By default the one the function's own timeframes or event inputs
        declare, or else the shortest time between two rows of an instrument."""
        self._need_compiled()
        from .ml import TrainingFrame
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            X, layout = self._outputs(self.features, data, cols, engine)
            leaves, _ = self._outputs(self._leaves, data, cols, engine)
        said = set()
        for w in caught:  # both programs read the data: each warning once
            if (w.category, str(w.message)) not in said:
                said.add((w.category, str(w.message)))
                warnings.warn(w.message, w.category, stacklevel=2)
        rows, labels, tz = self._lay_out(layout, data, cols, bar)
        if self._plan.no_close is not None and rows.delisted.any():
            raise ValueError(f"`{self.name}`: an instrument delists, and `fwd_return` ends its return at the delisting "
                             "bar's close: add an input `close: Price` (adjusted as the return's price is)")
        y = self._plan.run(rows, leaves, _engine(engine))
        return TrainingFrame(self, layout, rows, labels, tz, X, y)

    @staticmethod
    def _outputs(sig: Signal, data, cols, engine):
        """``(outputs (k, R) in the data's row order, the layout)``."""
        if not any(d.actions for _, d in sig.event_inputs):  # only the program that adjusts prices takes them
            cols = {k: v for k, v in cols.items() if k not in ("actions", "reserve_actions") or k in dict(sig.inputs)}
        kind = panel.kind(data, sig._bar_cols(cols))
        if kind is not None:
            return sig._run_panel(kind, data, cols, engine)
        eng = _engine(engine, sig.ir)
        sig._program(eng)
        layout = sig._prepare_single(data, cols)
        out = sig._run(layout, eng)
        sig._adjust_warnings(layout, out)
        return out, layout

    def _lay_out(self, layout, data, cols, bar):
        """``(rows, index, time zone)``: the data's rows and their times."""
        import pandas as pd
        from . import clock
        inputs = self.features.inputs
        if layout.kind is not None:
            g, index = layout.g, layout.long.index
            level = index.levels[0]
            us, lane, t, lanes, times = layout.long.us, np.asarray(g.lane), np.asarray(g.t), len(g.lanes), g.shape[0]
        else:
            index = layout.index if isinstance(layout.index, pd.DatetimeIndex) else None
            level = index
            names = [i for i, (n, ty) in enumerate(inputs) if ty.is_time]
            if index is not None:
                us = clock.to_us(index, "the index")
                clock.check_order(us, "the index")
            elif names:
                us = np.asarray(layout.arrays[names[0]])
                index = level = pd.to_datetime(us.astype(np.int64), unit="us", utc=True)
            else:
                raise ValueError(f"`{self.name}` needs its rows' times, to know when each label is known: pass a "
                                 "DataFrame with a DatetimeIndex, or add an input `t: Time`")
            lane, t, lanes, times = np.zeros(len(us), dtype=np.int64), np.arange(len(us)), 1, len(us)
        us = np.asarray(us, dtype=np.float64)
        rows = Rows(us, 0.0, lane, t, lanes, times, layout)
        rows.bar = self._bar(rows, bar)
        return rows, index, getattr(level, "tz", None)

    def _bar(self, rows: Rows, bar) -> float:
        from . import durations
        declared = {float(n.params[4]) for sig in (self.features, self._leaves) for n in sig.ir.nodes if n.op == "tf"}
        declared |= {float(d.bar) for _, d in self.features.event_inputs if d.bar}
        if bar is not None:
            try:
                us = float(durations.parse(bar))
            except durations.DurationError as e:
                raise ValueError(f"bar= must be a duration such as \"1D\", not {bar!r}: {e.hint}") from None
            if declared and declared != {us}:
                raise ValueError(f"bar={bar!r}, but `{self.name}` declares another bar in its timeframes or events")
            return us
        if declared:
            return declared.pop()
        us, lane = rows.us[rows.order], rows.lane[rows.order]
        gaps = np.diff(us)[np.diff(lane) == 0]
        if not len(gaps):
            raise ValueError("the bar's length can't be read from one row per instrument: pass bar=\"1D\"")
        return float(gaps.min())


def _declared(fn, args) -> tuple:
    """``(the TrainingSet fn returns, its trace's context)``, with ``lead`` legal while ``fn`` runs."""
    named = dict(zip(inspect.signature(fn).parameters, args))
    close = named.get("close")
    ctx = {"close": close if isinstance(close, Expr) else None, "no_close": None}
    _expr._TRAINING.append(ctx)
    try:
        out = fn(*args)
    finally:
        _expr._TRAINING.pop()
    if not isinstance(out, TrainingSet) or out.name is not None:
        if _expr._TRACES[-1]:  # its own errors say why
            raise WeirError([])
        raise WeirError([Diagnostic(
            "W0401", f"`{fn.__name__}` must return a `TrainingSet`, but returned `{type(out).__name__}`", None, "",
            ["`return TrainingSet(features={\"mom\": ...}, labels={\"fwd\": fwd_return(open, 5, skip=1)})`"])])
    return out, ctx


def _features_of(fn):
    """The function of the features' signal: ``fn``'s features, checked and rewritten to causal expressions."""
    @functools.wraps(fn)
    def features(*args):
        with _OnlyItsOwnAdjustments() as own:
            out, _ = _declared(fn, args)
            _check_declared(out)
            rewrite = _Rewrite()
            own.outputs = {name: v if not isinstance(v, Expr) or v.horizon else rewrite(v, 0)
                           for name, v in out.features.items()}
        return own.outputs
    return features


def _leaves_of(fn, holder):
    """The function of the signal that computes what the labels read, and, in ``holder``, the plan that reads it."""
    @functools.wraps(fn)
    def leaves(*args):
        with _OnlyItsOwnAdjustments() as own:
            out, ctx = _declared(fn, args)
            plan = holder["plan"] = LabelPlan(out.labels, ctx["no_close"])
            series = plan.leaves or [a for a in args if isinstance(a, Expr)][:1]
            own.outputs = {f"leaf{i}": e for i, e in enumerate(series)}
        return own.outputs
    return leaves


class _OnlyItsOwnAdjustments:
    """While a training set's function runs for one of its two programs: `adjusted()` in the other one's part alone (in a
    label, say) must not give this program, which may run live, an ``actions`` input."""

    outputs: dict = {}

    def __enter__(self):
        self.ctx = _expr._ADJUST[-1] if _expr._ADJUST else None
        self.before = None if self.ctx is None else (list(self.ctx["uses"]), dict(self.ctx["cache"]))
        return self

    def __exit__(self, kind, *_):
        if self.ctx is not None and kind is None and not _adjusts(self.outputs.values()):
            self.ctx["uses"][:] = self.before[0]
            self.ctx["cache"].clear()
            self.ctx["cache"].update(self.before[1])


def _adjusts(roots) -> bool:
    from .events import ADJUST
    seen, stack = set(), [r for r in roots if isinstance(r, Expr)]
    while stack:
        e = stack.pop()
        if id(e) in seen:
            continue
        seen.add(id(e))
        if e.op == "ev" and int(e.params[1]) == ADJUST:
            return True
        stack += e.args
    return False


def _check_declared(ts: TrainingSet) -> None:
    for name, v in ts.features.items():
        if isinstance(v, Expr) and v.horizon:
            report(leak(v, "a feature"))
    if not ts.labels:
        report(Diagnostic("W0401", "a training set needs at least one label", None, "",
                          ["for features alone, write a `@signal` that returns a dict"]))
    for name, v in ts.labels.items():
        if not isinstance(name, str) or not name.isidentifier():
            report(Diagnostic("W0401", f"label names must be identifiers, found `{name!r}`", None, "",
                              ['use names like `"fwd_5"`']))
        elif name in ts.features:
            report(Diagnostic("W0401", f"`{name}` names a feature and a label", None, "",
                              ["give the label its own name: features and labels are never in one frame"]))
        if not isinstance(v, Expr):
            if not _expr._TRACES[-1]:
                report(Diagnostic("W0401", f"label `{name}` must be a series, but is a `{type(v).__name__}`", None, "",
                                  ["build every label from the inputs, e.g. `fwd_return(open, 5, skip=1)`"]))
        elif v.ty.adjusted:
            report(_adjusted_output(name, v, v.loc))


def training_set(fn=None, *, name: str | None = None):
    """Compile a function that returns ``TrainingSet(features={...}, labels={...})`` into a training set (design
    0030): the data to train a model on, from one definition, with the labels kept out of the features.

    Inputs are annotated with units, as a ``@signal``'s. Inside the function, and only there, ``lead(x, k)`` is legal
    and gives a label, known ``k`` rows later (``weir.labels.fwd_return`` builds the usual ones). A feature computed
    from a label is a compile error (W0108).

    Returns a :class:`TrainingSet`: ``.frame(data)`` exports features and labels, and ``.features`` is the signal
    that runs live beside the model."""
    def build(f, annotation_locals=None):
        if annotation_locals is None:
            annotation_locals = sys._getframe(1).f_locals
        try:
            return TrainingSet._compile(f, name, annotation_locals)
        except WeirError as e:
            raise e.with_traceback(None) from None

    return build if fn is None else build(fn, sys._getframe(1).f_locals)
