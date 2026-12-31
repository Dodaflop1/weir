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
import dataclasses
import functools
import inspect
import linecache
import numbers
import sys
import textwrap
import typing
import warnings

import numpy as np

from . import checks, frames, panel, ticks
from . import expr as _expr
from .compiler import Layout, Signal, _adjusted_output, _engine, lower
from .diagnostics import Diagnostic, WeirError, WeirWarning, caller_loc
from .expr import (BAR, CS_OPS, MAX_WINDOW, STATEFUL, Expr, _as_float, _binary, _need_series, _poison, _public_name,
                   _report_once, _unary_num, lead, report)
from .units import CASH_ADJ, Bool, Price, Ratio

__all__ = ["fwd_return", "triple_barrier", "TripleBarrier"]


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
    if e.pinned == "barrier":
        hints.append("`lag` never makes a triple-barrier label known: it is computed apart from the program that runs "
                     "live. For the past, use a past return, e.g. `lag(fwd_return(close, 5), 5)`")
    elif e.pinned == "cs":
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

    When an instrument delists inside the horizon, the return ends at the delisting bar's close (from the ``close``
    input). The data must say so, in a ``_delist`` column that is 1 on the instrument's last row: an instrument whose
    rows just stop may be delisted, halted or missing from the download. Where they stop with no ``_delist``, the
    label is unknown (NaN), never a shorter return; ``frame().censored`` counts those rows."""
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


def _is_price(ty) -> bool:
    return ty.is_num and (ty.unadjusted() == Price or ty.tick is not None)


def _close_of(ty, loc) -> Expr | None:
    """The training set's ``close`` input, adjusted as a price of type ``ty`` is, on its own grid; None without a usable
    one, which ``frame()`` refuses if an instrument delists."""
    ctx = _expr._TRAINING[-1]
    close = ctx["close"]
    if close is not None and _is_price(close.ty):
        if ty.adjusted and not ty.vendor and not close.ty.adjusted:
            close = _expr.adjusted(close, dividends=ty == Price * CASH_ADJ)
        if close.ty == ty or not (close.ty.adjusted or ty.adjusted):
            return close
    ctx["no_close"] = ctx["no_close"] or loc
    return None


def _with_delisting(price: Expr, loc) -> tuple:
    """``(price, its exit)``: the exit also holds, past an instrument's delisting, the delisting bar's close (D5): a
    ``carry`` node, which the label program reads as that and the features as the price itself."""
    if price.horizon or price.clocks - {BAR} or not _is_price(price.ty):
        return price, price
    close = _close_of(price.ty, loc)
    if close is None:
        return price, price
    if price.ty != close.ty:
        price, close = _as_float(price), _as_float(close)
    return price, Expr("carry", (price, close), (), price.ty, loc)


# --- the triple barrier (D6) ---------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class _Barriers:
    """What a ``triple_barrier`` call fixes: the time limit, whether the label is a meta-label, whether the time limit's
    label is 0, whether only closes are read, and the costs as the broker's params: the adverse move per unit (whole
    ticks on a grid), its off-grid part, the percents as one fraction, and the commission's rate and amount per unit."""
    max_bars: int
    meta: bool
    zero: bool
    closes: bool
    adv: float = 0.0
    off: float = 0.0
    fsum: float = 0.0
    rate: float = 0.0
    unit: float = 0.0
    tick: tuple = ()

    @property
    def horizon(self) -> int:
        return self.max_bars if self.closes else self.max_bars + 1


class TripleBarrier(typing.NamedTuple):
    """The outcome of the trade each row would place, from :func:`triple_barrier`: four labels.

    * ``label``: 1 when the target was reached first, -1 for the stop; at the time limit (or a delisting) the sign of
      the return, or 0 with ``vertical="zero"``. With ``side=``, the meta-label: 1 when that side's trade made money,
      0 when it didn't.
    * ``ret``: the trade's return, after ``costs``.
    * ``bars``: how many bars the trade was held, from the entry's to the exit's.
    * ``barrier``: what ended it: 1 the target, -1 the stop, 0 the time limit, 2 a delisting."""
    label: Expr
    ret: Expr
    bars: Expr
    barrier: Expr


def triple_barrier(open, high, low, *, upper, lower, max_bars, side=None, costs=None, vertical: str = "sign",
                   entry: str = "open", path: str = "bar") -> TripleBarrier:
    """Triple-barrier labels (López de Prado, *Advances in Financial Machine Learning*, ch. 3), with the fills of a Weir
    strategy: the outcome of the trade this row's signal would place. Known at most ``max_bars + 1`` rows later.

    The trade enters at the next open. Its target is ``upper`` above the entry price and its stop ``lower`` below it, as
    fractions; both act from the bar after the entry. A bar that opens past a level fills at the open, and a bar that
    reaches both goes to the extreme nearer its open first. With neither reached, the trade ends at the open after
    ``max_bars`` bars, whatever that open is. This is what ``Orders(frozen=True, stop=from_entry(-lower),
    target=from_entry(upper))`` does with a market exit at the end of the last bar, to the bit.

    * ``upper``, ``lower``: numbers, or ratios known on the row (a volatility). ``float("inf")`` leaves one out.
    * ``side``: 1 or -1 per row, the side a primary model chose, or 0 for no trade; -1 mirrors the barriers. The label
      is then the **meta-label** (§3.6): did that trade make money? By default every row is a long.
    * ``costs``: a :class:`weir.Costs` of constants, without ``commission_per_order``, which a trade of no given size
      can't be charged. Slippage moves the entry, and so its levels, as in a backtest.
    * ``vertical``: at the time limit, ``"sign"`` labels the return's sign and ``"zero"`` labels 0.
    * ``entry="close", path="close"``: the book's own version, for replication: entered at the row's close and tested
      on closes alone. No order fills like that, so don't trade a model trained on it.

    A trade still open when an instrument delists (a ``_delist`` column that is 1 on its last row) closes at its last
    close. One still open when the instrument's rows end without it is unknown (NaN), and so is a row where a width or
    the side is missing."""
    from .orders import _diag
    loc = caller_loc()
    if not (_expr._TRAINING and _expr._TRAINING[-1] is not None):
        lead(open, max_bars if isinstance(max_bars, numbers.Integral) and max_bars > 0 else 1)  # W0101
        return TripleBarrier(*[_poison(loc)] * 4)
    bad = TripleBarrier(*[_poison(loc)] * 4)

    def refused(message, label, hints):
        report(_diag(message, loc, label, hints))
        return bad

    if isinstance(max_bars, bool) or not isinstance(max_bars, numbers.Integral) or not 1 <= max_bars < MAX_WINDOW - 1:
        shown = "a series" if isinstance(max_bars, Expr) else f"`{max_bars!r}`"
        _no_horizon(f"`triple_barrier` needs `max_bars=`, a positive whole number, found {shown}", loc,
                    "when does the trade end?", ["a label must end: with no time limit, a price that reaches neither "
                                                 "barrier is never labelled, e.g. `max_bars=10`"])
        return bad
    if vertical not in ("sign", "zero"):
        return refused(f"unknown vertical={vertical!r}", "vertical=", ['use "sign" (the default) or "zero"'])
    if (entry, path) not in (("open", "bar"), ("close", "close")):
        return refused(f"entry={entry!r} with path={path!r}", "entry= and path=",
                       ['`entry="open", path="bar"` (the default) is the trade a strategy places; `entry="close", '
                        'path="close"` is the version in the literature'])
    prices = [_need_series(p, "triple_barrier", loc) for p in (open, high, low)]
    if any(p is None for p in prices):
        return bad
    ty = prices[0].ty
    for p in prices:
        if p.horizon:
            refuse(p, "a triple barrier's price", loc)
            return bad
        if p.clocks - {BAR}:
            _no_horizon("`triple_barrier` of a higher timeframe's prices", loc, "how many rows ahead?",
                        ["the trade is walked over the base rows: pass the inputs `open`, `high` and `low`"])
            return bad
        if not _is_price(p.ty) or p.ty != ty:
            found = ", ".join(q.ty.name for q in prices)
            return refused(f"`triple_barrier` takes the bars' open, high and low, found {found}", "prices",
                           ["three prices of one unit, on one tick grid"])
    widths = []
    for name, w in (("upper", upper), ("lower", lower)):
        if isinstance(w, Expr):
            if w.ty.is_error:
                return bad
            if w.horizon:
                refuse(w, "a barrier's width", loc)
                return bad
            if not w.ty.is_ratio:
                return refused(f"`{name}=` of `triple_barrier` must be a ratio, found {w.ty.name}", f"{name}=",
                               ["a fraction of the entry price: `2 * vol`, or `0.02` for 2%"])
            widths.append(w)
        elif isinstance(w, numbers.Real) and not isinstance(w, bool) and w > 0:
            widths.append(Expr("const", (), (float(w),), Ratio, loc))
        else:
            return refused(f"`{name}=` of `triple_barrier` must be a positive fraction, found `{w!r}`", f"{name}=",
                           ["a fraction of the entry price: `0.02` for 2%, `float(\"inf\")` for no barrier there"])
    nan = Expr("const", (), (float("nan"),), Ratio, loc)
    if side is None:
        way = nan
    elif isinstance(side, Expr):
        if side.ty.is_error:
            return bad
        if side.horizon:
            refuse(side, "a meta-label's side", loc)
            return bad
        if not side.ty.is_ratio:
            return refused(f"`side=` of `triple_barrier` must be a ratio, found {side.ty.name}", "side=",
                           ["1 for a long, -1 for a short, 0 for no trade: `where(mom > 0, 1.0, -1.0)`"])
        way = side
    elif isinstance(side, numbers.Real) and not isinstance(side, bool) and side in (1, -1):
        way = Expr("const", (), (float(side),), Ratio, loc)
    else:
        return refused(f"`side=` of `triple_barrier` must be a series, 1 or -1, found `{side!r}`", "side=",
                       ["`side=where(mom > 0, 1.0, -1.0)`"])
    paid = _barrier_costs(costs, ty, loc)
    if paid is None:
        return bad
    spec = _Barriers(int(max_bars), side is not None, vertical == "zero", path == "close", *paid,
                     tick=() if ty.tick is None else (ty.tick.numerator, ty.tick.denominator))
    close = _close_of(ty, loc)
    if close is not None and close.ty != ty:  # another grid than the bars': no exit of theirs
        close, _expr._TRAINING[-1]["no_close"] = None, _expr._TRAINING[-1]["no_close"] or loc
    if close is None and spec.closes:
        return refused('`entry="close"` needs the closes', "no close",
                       ["add an input `close: Price`, in the unit of the other prices"])
    args = (*prices, close if close is not None else nan, *widths, way)
    return TripleBarrier(*[Expr("barrier", args, (spec, j), Ratio, loc) for j in range(4)])


def _barrier_costs(costs, ty, loc) -> tuple | None:
    """``costs`` as the broker reads them: (adverse move, off-grid part, percent fraction, commission rate, commission
    per unit); None after a report."""
    from .orders import Costs, _adverse_cost, _diag, _percent_costs
    if costs is None:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    if not isinstance(costs, Costs):
        report(_diag(f"`costs=` of `triple_barrier` must be a `Costs`, found `{type(costs).__name__}`", loc, "costs=",
                     ["`costs=Costs(commission_pct=0.1, slippage_pct=0.05)`"]))
        return None
    if costs._over_time() or costs.max_age is not None:
        report(_diag("`costs=` of `triple_barrier` takes constants only", loc, "costs=",
                     ["a series or a timetable isn't supported in a label yet: give a typical cost"]))
        return None
    if costs.commission_per_order:
        report(_diag("`commission_per_order` has no size to be spread over in a label", loc, "costs=",
                     ["a label is the return of a trade of any size: give the commission as a percent or per unit"]))
        return None
    percent = _percent_costs(costs, loc, "triple_barrier")
    if percent is None:
        return None
    amounts = [costs.slippage, costs.half_spread, costs.commission_per_unit]
    if any(not 0.0 <= x < float("inf") for x in [*amounts, costs.commission_pct, costs.slippage_ticks,
                                                 costs.half_spread_ticks]):
        report(_diag("`costs=` of `triple_barrier` must be finite and at least 0", loc, "costs=", []))
        return None
    if ty.adjusted and any(amounts):
        report(_diag(f"an amount per unit on `{ty.name}`", loc, "costs=",
                     ["an adjusted price has no fixed scale, so a cost in its units means nothing: use "
                      "`slippage_pct`, `half_spread_pct` and `commission_pct`"]))
        return None
    adverse = _adverse_cost(costs, ty.tick, loc, off_grid=bool(percent))
    if adverse is None:
        return None
    whole, slip, spread = adverse
    return (float(whole), slip + spread, percent[0] + percent[1] if percent else 0.0, costs.commission_pct / 100.0,
            float(costs.commission_per_unit))


def _walk(spec: _Barriers, rows: "Rows", o, h, l, c, up, lo, side) -> dict:
    """Each row's trade (D6), by the broker's rules (0014 §3, 0016 §1): the four labels, ``known_at`` in µs, and the
    entry and exit prices. ``o`` ... ``c`` are prices, or tick counts on a grid; ``c`` may be None.

    Every open trade steps one bar at a time, together: the bars after the entry against the frozen levels, then the
    time limit's open. A delisting closes at its bar's close, after that bar's levels. A row without prices fills
    nothing, as in the broker; one at the entry, at the last bar held or at the time limit leaves the trade unknown."""
    order, tick = rows.order, spec.tick
    n = rows.R
    o, h, l, up, lo, side = (np.broadcast_to(np.asarray(x, dtype=np.float64), (n,))[order]
                             for x in (o, h, l, up, lo, side))
    c = np.full(n, np.nan) if c is None else np.asarray(c, dtype=np.float64)[order]
    lane = rows.lane[order]
    last = (rows.start + rows.count - 1)[lane]
    gone, end = rows.delisted[lane], rows.end[order]
    priced = ~np.isnan(c) if spec.closes else ~(np.isnan(o) | np.isnan(h) | np.isnan(l))
    if not spec.closes and not np.isnan(c).all():
        priced &= ~np.isnan(c)
    s = np.where(side > 0, 1.0, np.where(side < 0, -1.0, np.nan)) if spec.meta else np.ones(n)
    i = np.arange(n)
    first = i if spec.closes else i + 1

    def price(x):
        return x if not tick else (x * tick[0]) / tick[1]

    def adverse(raw):
        """The broker's adverse move per unit of a fill at ``raw`` (``engine_py.percent_adverse``)."""
        r = np.abs(price(raw)) * spec.fsum
        if not tick:
            return spec.adv + r
        x = spec.off + r
        return spec.adv + np.where(x > 0.0, ticks.levels_to_ticks(np.where(x > 0.0, x, 0.0), *tick, True), 0.0)

    def level(p, v, rises):
        """``from_entry(v)`` of a fill at ``p`` for a position on ``s`` (``Broker._level``)."""
        with np.errstate(invalid="ignore"):
            x = np.where(p < 0.0, p * (1.0 - s * v), p * (1.0 + s * v))
        return x if not tick else np.where(rises, ticks.levels_to_ticks(x, *tick, True),
                                           ticks.levels_to_ticks(x, *tick, False))

    asked = priced & ~np.isnan(up) & ~np.isnan(lo) & ~np.isnan(s)
    known = np.where(asked, np.inf, end)
    enters = asked & (first <= last)
    at = np.minimum(first, last)
    known[enters & ~priced[at]] = end[at][enters & ~priced[at]]  # nothing to enter at: no trade, and never one
    active = enters & priced[at]
    raw = (c if spec.closes else o)[at]
    paid = raw + s * adverse(raw)
    target, stop = level(price(paid), up, s > 0), level(price(paid), -lo, s < 0)
    out, how, when = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, dtype=np.int64)

    def leave(who, px, why, row):
        out[who], how[who], when[who] = px, why, row
        known[who] = end[row]
        active[who] = False

    def delist(row):
        """The trades still open after the delisting bar's levels."""
        who = np.flatnonzero(active & gone & (row == last))
        fine = priced[last[who]] & ~np.isnan(c[last[who]])
        leave(who[fine], c[last[who[fine]]], 2.0, last[who[fine]])
        known[who[~fine]] = end[last[who[~fine]]]
        active[who[~fine]] = False

    if not spec.closes:
        delist(first)
    for k in range(1, spec.max_bars + (1 if spec.closes else 0)):
        who = np.flatnonzero(active)
        if not len(who):
            break
        row = first[who] + k
        who, row = who[row <= last[who]], row[row <= last[who]]
        some = priced[row]
        who, row = who[some], row[some]
        long, t, b = s[who] > 0, target[who], stop[who]
        has_t, has_b = np.isfinite(t), np.isfinite(b)
        if spec.closes:
            x = c[row]
            hit_t = has_t & np.where(long, x >= t, x <= t)
            hit_b = has_b & np.where(long, x <= b, x >= b) & ~hit_t
            leave(who[hit_t], x[hit_t], 1.0, row[hit_t])
            leave(who[hit_b], x[hit_b], -1.0, row[hit_b])
        else:
            x, hi, low = o[row], h[row], l[row]
            gap_b = has_b & np.where(long, x <= b, x >= b)
            gap_t = has_t & np.where(long, x >= t, x <= t) & ~gap_b
            high_first = (hi - x < x - low) | (hi == low)
            in_t = has_t & np.where(long, hi >= t, low <= t)
            in_b = has_b & np.where(long, low <= b, hi >= b)
            t_first = high_first == long
            in_t, in_b = in_t & (t_first | ~in_b), in_b & (~t_first | ~in_t)
            gap = gap_b | gap_t
            leave(who[gap_b], x[gap_b], -1.0, row[gap_b])
            leave(who[gap_t], x[gap_t], 1.0, row[gap_t])
            leave(who[in_t & ~gap], t[in_t & ~gap], 1.0, row[in_t & ~gap])
            leave(who[in_b & ~gap], b[in_b & ~gap], -1.0, row[in_b & ~gap])
        if not spec.closes or k < spec.max_bars:
            delist(first + k)
    limit = first + spec.max_bars
    who = np.flatnonzero(active & (limit <= last))
    row = limit[who]
    fine = priced[row] & (True if spec.closes else priced[row - 1])  # the exit is decided on the last bar held
    leave(who[fine], (c if spec.closes else o)[row[fine]], 0.0, row[fine])
    known[who[~fine]] = end[row[~fine]]
    active[who[~fine]] = False

    got = out - s * adverse(out)
    move = s * (got - paid) if not tick else (s * ((got - paid) * tick[0])) / tick[1]
    pay, take = np.abs(price(paid)), np.abs(price(got))
    ret = ((move - (take * spec.rate + spec.unit)) - (pay * spec.rate + spec.unit)) / pay
    if spec.meta:
        label = np.where(np.isnan(ret), np.nan, (ret > 0.0).astype(np.float64))
    else:
        by_time = (how == 0.0) | (how == 2.0)
        label = np.where(by_time, 0.0 if spec.zero else np.sign(ret), how)
    label = np.where(np.isnan(how), np.nan, label)
    held = np.where(np.isnan(how), np.nan, when - first)
    res = {}
    for name, x in (("label", label), ("ret", ret), ("bars", held), ("barrier", how), ("known", known),
                    ("entry_price", price(paid)), ("exit_price", price(got))):
        res[name] = np.empty(n)
        res[name][order] = x
    return res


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
    to keep it: the features' own program. ``carry`` and ``barrier`` likewise stand for those nodes."""

    def __init__(self, leaf=None, carry=None, barrier=None):
        self.leaf, self.carry, self.barrier, self.memo = leaf, carry, barrier, {}

    def _plan(self, e: Expr, d: int):
        """``(children, build)``: the ``(expression, delay)`` pairs it needs, and how to put them together."""
        if e.op == "carry":
            if self.carry is not None:
                return [], lambda: _lagged(self.carry(e), d)
            return [(e.args[0], d)], lambda x: x
        if e.op == "barrier":  # walked in Python, and read here on the row where it is known at the latest
            return [], lambda: _lagged(self.barrier(e), d - e.horizon)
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
    leaves' signal), ``"barrier"`` (a triple barrier's output), ``"lane"`` (a label computed on each instrument's own
    rows, then moved back ``horizon`` rows),
    ``"cs"`` (computed at the row, across instruments, §3.3) or ``"shift"`` (a cross-sectional label ``horizon`` rows
    ahead)."""

    def __init__(self, kind, e, ir=None, inputs=(), horizon=0, index=None):
        self.kind, self.e, self.ir, self.inputs, self.horizon, self.index = kind, e, ir, inputs, horizon, index


# where each rolling op keeps its number of rows, or its span of time, in its params
WINDOWS = {"rsum": 0, "rmean": 0, "rvar": 0, "rstd": 0, "rmin": 0, "rmax": 0, "rcount": 0, "irsum": 0, "rmdev": 0,
           "rwsum": 0, "rmom": 0, "rargext": 0, "rord": 1, "rco": 1}
SPANS = {"trsum": 0, "trmean": 0, "trvar": 0, "trstd": 0, "trmin": 0, "trmax": 0, "trord": 1, "trco": 1}
# The deviations (so `zscore` too) and the regressions keep a rounding residue of the rows that left their window. A label
# of theirs waits for every earlier row: a comparison would turn the last bit of a tie into a whole rank
RESIDUE = frozenset({"rvar", "rstd", "rco", "trvar", "trstd", "trco"})


class _Column(int):
    """A part's number, where a constant could stand instead."""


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
        self._masks(e)  # before the part itself, whose `known_at` reads them
        if id(e) in self.memo:
            return self.memo[id(e)]
        if e.pinned == "cs" and e.op == "lead":
            return self._add(_Part("shift", e, inputs=(self.column(e.args[0]),), horizon=int(e.params[0])))
        if e.op == "barrier":
            return self._add(_Part("barrier", e, inputs=tuple(
                a.params[0] if a.op == "const" else _Column(self.column(a)) for a in e.args)))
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

            def barrier(node) -> Expr:
                return read((self.column(node), node.horizon), node.ty)
            root = _Rewrite(lambda leaf: read(self._leaf(leaf), leaf.ty), carry, barrier)(e, e.horizon)
            kind, horizon = "lane", e.horizon
        ir = lower([_as_float(root)], len(inputs))
        ir.inputs = [(f"c{i}", self._type(p)) for i, p in enumerate(inputs)]
        return self._add(_Part(kind, e, ir, tuple(inputs), horizon))

    def _type(self, part):
        ty = Bool if part == DEAD or isinstance(part, tuple) else self.parts[part].e.ty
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
        """The columns that ``root``'s ``known_at`` reads: who is compared in each cross-section below it (``by=``,
        ``among=``), and which rows have a value for each ``ffill`` to hold."""
        seen, stack = set(), [root]
        while stack:
            e = stack.pop()
            if id(e) in seen or not e.horizon:
                continue
            seen.add(id(e))
            if e.op in CS_OPS:
                for a in e.args[1:]:
                    if a.op != "const":
                        self.column(a)
            elif e.op == "ffill":
                self.column(e.args[0])
            stack += e.args

    # --- running ---------------------------------------------------------------------------------------------
    def run(self, rows: "Rows", leaves: np.ndarray, eng) -> dict:
        """``(labels, known)``. Each label's ``(values, known_at, settled)``, one per long row and in µs: ``known_at`` is
        infinite, and the value NaN, where the label isn't known by the end of the data; ``settled`` is when it is known
        or can no longer be, as past a delisting. ``known``: the ``_KnownAt`` that says so."""
        values: list = []
        known = _KnownAt(self, rows, values)
        for part in self.parts:
            if part.kind == "leaf":
                values.append(self._counts(leaves[part.index], part.e))
                continue
            if part.kind == "shift":
                got = rows.ahead(values[part.inputs[0]], part.horizon)
            elif part.kind == "barrier":
                got = known.walk(part)[TripleBarrier._fields[part.e.params[1]]]
            elif part.kind == "cs":
                got = rows.across(part.ir, [values[p] for p in part.inputs], eng)
            else:
                cols = [rows.dead(part.horizon) if p == DEAD else
                        rows.padded(values[p[0]], part.horizon, late=p[1]) if isinstance(p, tuple) else
                        rows.padded(values[p], part.horizon) for p in part.inputs]
                got = rows.along(part.ir, cols, part.horizon, eng)
            if part.kind != "shift":
                got = self._counts(got, part.e)
            values.append(np.where(np.isfinite(known.of(part.e)), got, np.nan))
        labels = {name: (self._prices(values[p], e), known.of(e), known.settled.of(e)) for name, (e, p) in self.labels.items()}
        return labels, known

    @staticmethod
    def _counts(x, e):
        """An engine's output (prices) as a program's input: whole ticks for a ticked price."""
        return x if e.ty.tick is None else ticks.tick_counts(np.asarray(x), e.ty.tick, "a label")

    @staticmethod
    def _prices(x, e):
        return x if e.ty.tick is None else ticks.prices(np.asarray(x, dtype=np.float64), e.ty.tick)


class Rows:
    """The rows of the data, by instrument: ``us`` (R,) each long row's start, ``bar`` the bar's length, ``lane`` and
    ``t`` each row's instrument and grid row, ``delisted`` (N,) whether the data says that each instrument
    delists on its last row (its ``_delist`` column): rows that stop prove nothing, since the data may just be cut there. Per-instrument work runs on rows numbered from each instrument's own first one."""

    def __init__(self, us, bar, lane, t, lanes: int, times: int, layout: Layout, delisted=None):
        self.us, self.bar, self.lane, self.t = us, bar, lane, t
        self.lanes, self.times, self.layout = lanes, times, layout
        self.R = len(us)
        self.order = np.lexsort((us, lane))  # lane after lane, each in time order
        self.count = np.bincount(lane, minlength=lanes)
        self.start = np.concatenate([[0], np.cumsum(self.count)])[:-1].astype(np.int64)
        self.delisted = np.zeros(lanes, dtype=bool) if delisted is None else delisted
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

    def padded(self, x, pad: int, late: int = 0) -> np.ndarray:
        """``x`` lane after lane, ``late`` rows after its own, with ``pad`` rows in all after each instrument's last."""
        lane, row = self._spread(pad)
        out = np.full(len(lane), np.nan)
        out[(row >= late) & (row < self.count[lane] + late)] = np.asarray(x)[self.order]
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
    cross-section is known when the labels of all the instruments it compares are settled (§3.3).

    ``settled`` is the same, but for what a delisting leaves unknown for good: that is settled at the end of the
    delisting bar. An instrument whose rows just stop is never settled, since more may come. ``ended``: the instruments
    for which it is, the delisted ones by default."""

    def __init__(self, plan: LabelPlan, rows: Rows, values: list, known=None, ended=None):
        self.plan, self.rows, self.memo, self.values = plan, rows, {}, values
        self.walks: dict = {} if known is None else known.walks
        self.waiting: list = []
        last = rows.end[rows.order[(rows.start + rows.count - 1)[rows.lane]]]
        self.carried = np.where((rows.delisted if ended is None else ended)[rows.lane], last, np.inf)  # what is read past an instrument's end
        self.past = np.full(rows.R, np.inf) if known is None else self.carried
        self.settled = _KnownAt(plan, rows, values, self) if known is None else self

    def lost_to(self, lanes) -> dict:
        """Per label, the rows it is unknown on only because a comparison waits for the instruments ``lanes``."""
        ended = self.rows.delisted.copy()
        ended[lanes] = True
        other = _KnownAt(self.plan, self.rows, self.values)
        other.settled = _KnownAt(self.plan, self.rows, self.values, other, ended)
        return {name: np.isinf(self.of(e)) & np.isfinite(other.of(e)) for name, (e, _) in self.plan.labels.items()}

    def walk(self, part: _Part) -> dict:
        """The trades of a ``triple_barrier`` call, walked once for its four outputs."""
        spec, key = part.e.params[0], id(part.e.params[0])
        if key not in self.walks:
            o, h, l, c, *rest = [self.values[p] if isinstance(p, _Column) else p for p in part.inputs]
            self.walks[key] = _walk(spec, self.rows, o, h, l, c if isinstance(c, np.ndarray) else None, *rest)
        return self.walks[key]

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
        if not e.horizon or (e.op in CS_OPS or e.op == "barrier") and k:
            return [(e, 0)] if e.horizon else []
        if e.op == "barrier":
            return []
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
            return rows.ahead(end, k, self.carried if e.op == "carry" else self.past)
        if k and (e.op in STATEFUL and not (e.op == "lag" and k >= int(e.params[0])) or e.op in CS_OPS
                  or e.op == "barrier"):
            return rows.ahead(got[0], k, self.past)
        if e.op == "barrier":
            known = self.walk(self.plan.parts[self.plan.column(e)])["known"]
            return np.where(np.isinf(known), self.past, known)
        if e.op == "lead":
            return np.maximum(got[0], end)
        if e.op == "lag" and k >= int(e.params[0]):
            return np.maximum(got[0], end)
        out = functools.reduce(np.maximum, got, end)
        if e.op == "lag":
            return np.maximum(rows.ahead(out, -int(e.params[0]), -np.inf), end)
        if e.op in STATEFUL:
            lane_major = out[rows.order]
            fills = e.op == "ffill" and ~np.isnan(self._value(e.args[0]))[rows.order]
            for s, n in zip(rows.start, rows.count):
                own = slice(s, s + n)
                lane_major[own] = self._carried(e, lane_major[own], rows.us[rows.order[own]], fills if fills is False else fills[own])
            out = np.empty_like(out)
            out[rows.order] = lane_major
            return out
        if e.op in CS_OPS:
            return self._across(e, out)
        return out

    @staticmethod
    def _carried(e, known, us, fills) -> np.ndarray:
        """When a stateful op is known on each of an instrument's rows, ``known`` its inputs: when the last row its state
        still holds is. ``ffill`` holds the last row with a value (``fills``) and what came after it: a row not yet known
        there may turn out to have one. A window holds its own rows, but for those of ``RESIDUE``. The others hold every row
        before."""
        n = len(known)
        if e.op == "ffill":  # the running maximum starts again at each row with a value
            part = np.cumsum(fills)
            order = np.unique(known, return_inverse=True)
            rank = np.maximum.accumulate(part * (len(order[0]) + 1) + order[1]) - part * (len(order[0]) + 1)
            return order[0][rank]
        if e.op in RESIDUE:
            return np.maximum.accumulate(known)
        if e.op in WINDOWS:
            first = np.maximum(np.arange(n) - int(e.params[WINDOWS[e.op]]) + 1, 0)
        elif e.op in SPANS:
            first = np.minimum(np.searchsorted(us, us - e.params[SPANS[e.op]], "right"), np.arange(n))
        else:
            return np.maximum.accumulate(known)
        # `most`: the maximum of the 1, 2, 4, ... rows up to each; two of them that overlap cover any window
        row, step, most, best = np.arange(n), 1, known, known.copy()
        size = row - first + 1
        while 2 * step <= size.max(initial=0):
            most = np.r_[most[:step], np.maximum(most[step:], most[:-step])]
            step *= 2
            at = (size >= step) & (size < 2 * step)
            best[at] = np.maximum(most[at], most[first[at] + step - 1])
        return best

    def _across(self, e, own) -> np.ndarray:
        """A cross-section's: on the rows compared (``among=``, with a group in ``by=``), when every one of their labels is
        settled, those that turn out missing included. ``own``: when the row's own inputs are known."""
        rows = self.rows
        x, by, among = e.args[:3]
        # a regression across instruments (design 0024's `cs_reg`: y, by, among, absorb, x1 .. xp) uses every exposure of
        # the rows it fits, and only the rows with a group to absorb
        read = [a for a in (x, *e.args[4:]) if a.op != "const"]
        compared = np.ones(rows.R, dtype=bool) if among.op == "const" else self._value(among) == 1.0
        settled = functools.reduce(np.maximum, [self.settled.of(a) for a in read], rows.end)
        _, key = np.unique(rows.t, return_inverse=True)
        if by.op != "const":
            group = self._value(by)  # a `Category` input, known on its row
            _, codes = np.unique(np.where(np.isnan(group), -np.inf, group), return_inverse=True)
            _, key = np.unique(key * (int(codes.max(initial=0)) + 1) + codes, return_inverse=True)
            compared &= ~np.isnan(group)
        if len(e.args) > 3 and e.args[3].op != "const":
            compared &= ~np.isnan(self._value(e.args[3]))
        if self.settled is self:
            for a in read:
                self.waiting.append(np.flatnonzero(compared & np.isinf(self.of(a))))
        return np.where(compared, np.maximum(own, self._latest(key, settled, compared)[key]), own)

    def _value(self, e) -> np.ndarray:
        return self.values[self.plan.memo[id(e)]]

    @staticmethod
    def _latest(key, when, rows) -> np.ndarray:
        """Per ``key``, the latest ``when`` of ``rows``."""
        out = np.full(int(key.max(initial=-1)) + 1, -np.inf)
        np.maximum.at(out, key[rows], when[rows])
        return out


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
            raise TypeError(f"`{self.name}` is a training set; use `{self.name}.frame(data, bar=...)`")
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

        ``bar``: the bar's length (``"1D"``), which says when a row, and so a label, is known. Needed unless the
        function's own timeframes or event inputs declare it; it is never guessed from the spacing of the rows, which
        would end the longer bars too early where lengths differ. Give the longest one there (``"31D"`` for monthly
        bars): the shorter bars then end late, never early.

        A ``_delist`` column that is 1 on an instrument's last row says that it delisted there, which is what lets
        its last labels end at that bar's close. Without it they are unknown: rows that stop may mean anything. A label that
        compares instruments (``cs_rank``) is then unknown for all of them on those rows (W0979)."""
        self._need_compiled()
        from . import ledger
        from .ml import TrainingFrame
        data, recorder = ledger.enter(self.features, data, cols)  # a tracked dataset (design 0027): a run of the features
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            X, layout = self._outputs(self.features, data, cols, engine)
            if layout.kind is not None:
                self._refuse_times_of_day(layout, data, cols)
                # a backtest looks at the index's unit only for a program that reads the time: here the rows' times are
                # read whatever the program does
                found = checks.safely(checks.units, "the index", layout.long.index.levels[0], layout.g.times)
                if found is not None:
                    checks.warn(found)
            leaves, leaves_layout = self._outputs(self._leaves, data, cols, engine)
        said = set()
        for w in caught:  # both programs read the data: each warning once
            if (w.category, str(w.message)) not in said:
                said.add((w.category, str(w.message)))
                warnings.warn(w.message, w.category, stacklevel=2)
        rows, labels, tz = self._lay_out(layout, data, cols, bar)
        names = None if layout.kind is None else layout.g.lanes
        checks.warn(checks.safely(_short_bar, self.name, rows, names, tz))
        if names is None:  # a panel refuses a repeated (timestamp, instrument) pair
            checks.warn(checks.safely(_repeated_rows, rows, layout, {**frames.source(data)[0], **cols}))
        if self._plan.no_close is not None and rows.delisted.any():
            raise ValueError(f"`{self.name}`: an instrument delists, and `fwd_return` ends its return at the delisting "
                             "bar's close: add an input `close: Price` (adjusted as the return's price is)")
        y, known = self._plan.run(rows, leaves, _engine(engine))
        if names is not None:
            checks.warn(checks.safely(_ends_early, self.name, rows, names, known, layout.long))
        return ledger.done(recorder, TrainingFrame(self, layout, rows, labels, tz, X, y, (leaves_layout, leaves)))

    def _refuse_dates_alone(self, rows, times, zone, data) -> None:
        """One instrument's intraday bars that all carry their date alone: every bar of a day would be known ``bar`` after
        midnight. Refused only where it is certain: ticks may share a timestamp, but not all of them at midnight."""
        import pandas as pd

        from . import evaluation, index_order
        if rows.bar >= 86_400e6 or not (np.diff(rows.us) == 0).any():
            return
        own = times if zone is None or times.tz is None else times.tz_convert(zone)
        dates = next((t for t in (own, times if times.tz is None else times.tz_convert("UTC")) if (t == t.normalize()).all()),
                     None)
        if dates is None:
            return
        fixes = []
        if isinstance(data, pd.DataFrame) and dates is own:  # `data`: only where the times are its index
            for name, col in data.items():
                level = pd.Index(col.unique())
                clock = evaluation._clock_times(level)
                if clock or index_order._says(name, evaluation._CLOCK_NAME) and evaluation._clock_numbers(level.tolist()):
                    fixes.append(_dated(data, times, level, clock, column=name))
        fix = f": `data.index = {fixes[0]}`" if len(fixes) == 1 and fixes[0] else ""
        raise ValueError(f"`{self.name}`: the times of day are missing. Rows share a timestamp, and every timestamp is a date "
                         f"alone, such as {dates[0]:%Y-%m-%d}, so with bars shorter than a day every row would count as known "
                         f"one bar after midnight. Give each row its bar's date and time of day{fix}")

    def _refuse_times_of_day(self, layout, data, cols) -> None:
        """One instrument's rows indexed by (date, time of day), or a table of dates by times, would be laid out as a
        panel whose instruments are 09:30, 12:30, ...: the next row would be the same time on the next day, and every row
        known a bar after its day began. ``weir.research.forward_returns`` tells these apart, by the same test."""
        import pandas as pd

        from . import evaluation
        wide, dates = layout.kind == panel.WIDE, layout.long.index.levels[0]
        name = layout.long.index.names[1]
        if wide:
            tables = [*(data.values() if isinstance(data, dict) else ()), *cols.values()]
            name = next((v.columns.name for v in tables if isinstance(v, pd.DataFrame) and v.columns.name is not None), None)
        level = pd.Index(layout.g.lanes)
        if not len(level):
            return
        clock, sure = evaluation._clock_times(level), True
        if not clock:
            try:
                if not evaluation._named_a_time(level, name):
                    return
            except ValueError:  # numbers such as 930, and no name that says what they are
                sure = False
        where = "the tables' columns hold" if wide else "the second level of the index holds"
        some = " and ".join(str(v) for v in level[[0, -1]])
        fix = None if wide else _dated(data, dates, level, clock)
        how = "give one table indexed by the bars' times" if wide else (
            "make its index the bars' times" + (f": `data.index = {fix}`" if fix else ", a DatetimeIndex"))
        if sure:
            raise ValueError(f"`{self.name}`: {where} times of day, such as {some}, where a panel has its instruments. For one "
                             f"instrument, {how}")
        say = 'columns.name = "instrument"' if wide else 'index.names = ["date", "instrument"]'
        raise ValueError(f"`{self.name}` can't tell what {where}: numbers such as {some} can be times of day or instruments. "
                         f"If they are instruments, say so with `data.{say}`. For one instrument, {how}")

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
        sig._data_warnings(layout)
        sig._adjust_warnings(layout, out)
        return out, layout

    def _lay_out(self, layout, data, cols, bar):
        """``(rows, index, time zone)``: the data's rows and their times. The times are read as everywhere in Weir
        (``clock.time_index``), and the index is the data's own, as a signal's output has it."""
        import pandas as pd
        from . import clock
        inputs = self.features.inputs
        if layout.kind is not None:
            g, index = layout.g, layout.long.own_index
            level = layout.long.index.levels[0]
            us, lane, t, lanes, times = layout.long.us, np.asarray(g.lane), np.asarray(g.t), len(g.lanes), g.shape[0]
        else:
            index = layout.index if isinstance(layout.index, pd.DatetimeIndex) else None
            level = index
            names = [i for i, (n, ty) in enumerate(inputs) if ty.is_time]
            if index is not None:
                us = clock.to_us(index, "the index")
                clock.check_order(us, "the index")
                index = layout.cache["labels"]
            elif names:
                us = np.asarray(layout.arrays[names[0]])
                index = level = pd.to_datetime(us.astype(np.int64), unit="us", utc=True)
            else:
                raise ValueError(f"`{self.name}` needs its rows' times, to know when each label is known: pass a "
                                 "DataFrame with a DatetimeIndex, or add an input `t: Time`")
            lane, t, lanes, times = np.zeros(len(us), dtype=np.int64), np.arange(len(us)), 1, len(us)
        us = np.asarray(us, dtype=np.float64)
        rows = Rows(us, 0.0, lane, t, lanes, times, layout, self._delistings(layout, data, cols, us, lane, lanes))
        rows.bar = self._bar(bar)
        if layout.kind is None:  # a panel with a repeated (timestamp, instrument) pair has been refused
            zone = getattr(level, "tz", None)
            if layout.index is not level and names:  # from a column, whose own time zone `level` no longer has
                kind = getattr(frames.source(data)[0].get(inputs[names[0]][0], cols.get(inputs[names[0]][0])), "dtype", None)
                zone = getattr(kind, "tz", None) or getattr(kind, "time_zone", None)
            self._refuse_dates_alone(rows, level, zone, data if layout.index is level else None)
        return rows, index, getattr(level, "tz", None)

    def _delistings(self, layout, data, cols, us, lane, lanes: int) -> np.ndarray:
        """(N,): whether each instrument delists on its last row, as the data's ``_delist`` column says (the one a
        strategy reads). A blank isn't a delisting, as live."""
        from .orders import Strategy
        name = Strategy.DELIST_INPUT
        src = layout.long.src if layout.kind is not None else {**frames.source(data)[0], **cols}
        gone = np.zeros(lanes, dtype=bool)
        if name not in src:
            return gone
        flag = frames.as_float64(src[name], name)
        flag = ~np.isnan(flag) & (flag != 0.0)
        last = np.full(lanes, -np.inf)
        np.maximum.at(last, lane, us)
        early = np.flatnonzero(flag & (us < last[lane]))
        if len(early):
            who = f" of {layout.g.lanes[lane[early[0]]]!r}" if layout.kind is not None else ""
            raise ValueError(f"`{self.name}`: `{name}` is set on row {early[0]}{who}, which has later rows: it is 1 on an "
                             "instrument's last row and 0 on every other. An instrument listed again is another one: "
                             "give it a name of its own")
        gone[lane[flag]] = True
        return gone

    def _bar(self, bar) -> float:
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
        raise ValueError(f"`{self.name}.frame` needs bar=, the bar's length, to know when each label is known: e.g. "
                         "bar=\"1D\". If the bars differ in length, give the longest (\"31D\" for monthly bars)")


_USUAL = 0.2  # a gap this common is the data's spacing; a stock that trades in under a tenth of its minutes has none


def _short_bar(name: str, rows: Rows, names, zone):
    """W0978 when ``bar`` looks too short: at least 90% of an instrument's rows, and 10 of them, are followed by a wider
    gap, and one gap is usual. Not for a day's bar stamped when its session opens, which is hours long and a day apart."""
    us = rows.us[rows.order]
    bad = []
    for j, (s, n) in enumerate(zip(rows.start, rows.count)):
        gap = np.diff(us[s:s + n])
        wide = np.count_nonzero(gap > rows.bar)
        if wide < 10 or wide < 0.9 * len(gap):
            continue
        sizes, count = np.unique(gap[gap > rows.bar], return_counts=True)
        usual = sizes[np.argmax(count)]
        if count.max() < _USUAL * len(gap) or _a_session(us[s:s + n], rows.bar, usual, zone):
            continue
        bad.append((j, int(100 * wide / len(gap)), usual))
    if not bad:
        return None
    j, share, usual = bad[0]
    whose = "the rows" if names is None else f"the rows of {names[j]!r}"
    more = f" ({len(bad) - 1} more instrument{'s' if len(bad) > 2 else ''} like it)" if len(bad) > 1 else ""
    return checks.Finding("W0978", len(bad), (
        f"a bar of {_length(rows.bar)} looks too short for the data of `{name}`: {share}% of {whose} are followed by a longer "
        f"gap, most often {_length(usual)}{more}"), (
        "If the bars are longer than that, labels count as known before they are, and a model can train on the future. Give "
        "`bar=` their real length, the longest where they differ. If they really are that short and that far apart, silence "
        "this code"), np.zeros(0, dtype=np.int64))


def _ends_early(name: str, rows: Rows, names, known: _KnownAt, long):
    """W0979 when labels are unknown because a comparison waits for the label of an instrument whose rows stop before the
    data does, without a ``_delist``: how many instruments, and at how many timestamps each label is lost."""
    waiting = np.unique(np.concatenate([np.zeros(0, dtype=np.int64), *known.settled.waiting]))
    us = rows.us[rows.order]
    last = rows.start + rows.count - 1
    early = [j for j in np.unique(rows.lane[waiting])
             if not rows.delisted[j] and us.max() - us[last[j]] >= _longest_gap(us[rows.start[j]:last[j] + 1], rows.bar)]
    if not early:
        return None
    lost = {label: len(np.unique(rows.t[at])) for label, at in known.lost_to(early).items()}
    lost = sorted(((label, n) for label, n in lost.items() if n), key=lambda x: -x[1])
    if not lost:
        return None
    first = min(early, key=lambda j: us[last[j]])
    n, one, of = len(early), len(early) == 1, len(np.unique(rows.t))
    where = ", ".join(f"`{label}` at {k:,}" for label, k in lost[:3]) + (
        f", and {len(lost) - 3} more label{'s' if len(lost) > 4 else ''}" if len(lost) > 3 else "")
    return checks.Finding("W0979", n, (
        f"{n} of the {len(names)} instruments of `{name}` {'stops' if one else 'stop'} before the data ends, with no `_delist` "
        f"({'' if one else 'first '}{names[first]!r}, after {long.level0[rows.order[last[first]]]}). More of "
        f"{'its' if one else 'their'} rows may be missing, so labels that compare {'it' if one else 'them'} with others are "
        f"unknown for every instrument, of {of:,} timestamps: {where}"), (
        "If an instrument delisted, say so with a `_delist` column, 1 on its last row and 0 on every other. If rows are "
        "missing, add them"), np.zeros(0, dtype=np.int64))


def _longest_gap(us, bar: float) -> float:
    """How long an instrument's rows usually pause at most: of the longest gap that ends on each day, the 99th percentile.
    Counted over all gaps, the nights of one-minute bars would not show."""
    if len(us) < 2:
        return bar
    gap, day = np.diff(us), us[1:] // 86_400e6
    return np.quantile(np.maximum.reduceat(gap, np.flatnonzero(np.r_[True, np.diff(day) != 0])), 0.99, method="higher")


def _a_session(us, bar: float, usual: float, zone) -> bool:
    """Whether the rows can be daily bars as long as a trading session: 3 to 24 hours, a day apart, none at midnight in
    the data's own time zone, or in UTC without one. Tokyo opens at midnight UTC."""
    hour, day = 3600e6, 86_400e6
    if not (3 * hour <= bar < day and abs(usual - day) <= hour):
        return False
    import pandas as pd
    t = pd.DatetimeIndex(us.astype(np.int64).astype("datetime64[us]"), tz="UTC")
    t = t if zone is None else t.tz_convert(zone)
    return not (t == t.normalize()).any()


def _length(us: float) -> str:
    """A length of time in words: 1 hour, 390 minutes, 7 days."""
    for size, unit in ((86_400e6, "day"), (3600e6, "hour"), (60e6, "minute"), (1e6, "second"), (1e3, "millisecond")):
        if us >= size and us % size == 0:
            return f"{int(us // size)} {unit}{'s' if us != size else ''}"
    return f"{int(us)} microseconds"


def _repeated_rows(rows: Rows, layout, src: dict):
    """W0930 for the rows of one instrument that repeat a whole earlier one, its time and every value. Ticks may share
    a time, so other rows at one time say nothing."""
    import pandas as pd
    same = np.flatnonzero(np.diff(rows.us) == 0)
    if not len(same):
        return None
    at = np.union1d(same, same + 1)  # every row that shares its time with another
    values = {"time": rows.us[at]}
    for k, col in enumerate(src.values()):
        col = np.asarray(col)
        if col.shape == (rows.R,):
            values[k] = col[at]
    again = at[pd.DataFrame(values).duplicated().to_numpy()]
    return checks.w0930(again, checks.Where.single(layout.index)) if len(again) else None


def _dated(data, dates, times, clock: bool, column=None) -> str | None:
    """The code that makes the times of a (date, time of day) index ``data.index``, or None without one that is certain:
    it has been run on ``data``, and gave each row its own date and the data's times of day."""
    import pandas as pd
    line = _date_line(dates, times, clock, column)
    if line is None:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got = eval(line, {"pd": pd, "data": data})  # our own text, with the column's name quoted
        own = data.index if column is not None else data.index.get_level_values(0)
        same_day = all(a.date() == pd.Timestamp(b).date() for a, b in zip(got, own, strict=True))
        # as many times of day as the data has: a duration added across a clock change is an hour off on that day
        return line if same_day and len(set(got.time)) == len(times) else None
    except Exception:  # noqa: BLE001 - whatever pandas raises on the user's times: then no line is printed
        return None


def _date_line(dates, times, clock: bool, column) -> str | None:
    """``_dated``'s code, not yet tried. ``column``: the times of day are in that column, beside an index of dates."""
    import pandas as pd

    from .evaluation import _clock_numbers
    if not isinstance(dates, pd.DatetimeIndex):
        return None
    zone = "" if dates.tz is None else f'.tz_localize("{dates.tz}")'
    if clock and times.dtype.kind == "m":
        return ("pd.to_datetime(data.index.get_level_values(0)) + data.index.get_level_values(1)" if column is None else
                f"pd.DatetimeIndex(data.index) + pd.to_timedelta(data[{checks._quoted(column)}].to_numpy())")
    pairs = "data.index" if column is None else f"zip(data.index, data[{checks._quoted(column)}])"
    if clock:
        return f'pd.to_datetime([f"{{d:%Y-%m-%d}} {{t}}" for d, t in {pairs}]){zone}'
    if not _clock_numbers(times.tolist()):
        return None
    digits, form = (6, "%H%M%S") if max(map(float, times)) >= 10_000 else (4, "%H%M")
    return (f'pd.to_datetime([f"{{d:%Y-%m-%d}} {{int(t):0{digits}d}}" for d, t in {pairs}], '
            f'format="%Y-%m-%d {form}"){zone}')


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
