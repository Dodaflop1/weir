"""Series expressions and the operators that build them.

Inside a ``@signal`` function the inputs are symbolic ``Expr`` objects, not
data. Every operator records a node in an expression graph *and* type-checks
it on the spot: units, booleans, window sizes and lookahead. Errors are
collected (rather than raised one at a time) so you see every problem in a
signal at once, each pointing at the exact source that caused it.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import ast
import functools
import linecache
import math
import numbers
import re
from fractions import Fraction
from typing import NamedTuple

import numpy as np

from . import _numpy_calls, durations
from .diagnostics import Diagnostic, Loc, WeirError, caller_loc
from .durations import is_duration as _is_duration
from .ticks import MAX_TICKS, NEAREST_TIES_UP, ticks_to_price
from .units import (BACK_ADJUSTED, CASH_ADJ, ERROR, MAX_TICK_PART, SPLIT_ADJ, Bool, Category, Duration, Price, Ratio, Time, Type,
                    Volume, decimal_fraction, tick_fits, tick_text)

# ---------------------------------------------------------------------------
# Trace context: collects diagnostics while a signal is being compiled.
# ---------------------------------------------------------------------------
_TRACES: list[list[Diagnostic]] = []
# The `Time` inputs of the signal being traced (innermost call last): a time
# window written without `t=` reads the only one.
_TIME_INPUTS: list[list] = []
# The `weir.ta` functions called while a signal is traced (innermost signal
# last), for `explain()` (design 0019, D10).
_TA_USES: list[set] = []
# Design 0030: whether `lead` is legal in the function being traced (innermost trace last): a dict while a training
# set's own function runs (`weir.labels`), None in every signal, strategy and portfolio.
_TRAINING: list = []
# The cross-sectional ops of the signal being traced (innermost last) whose groups may hold too few members, or a
# singular regression, to do what they say: a `CsCheck` each (design 0024, D9 and D11; W0921, W0922).
_CS_CHECKS: list[list] = []


def report(diag: Diagnostic) -> None:
    if _TRACES:
        _TRACES[-1].append(diag)
    else:
        raise WeirError([diag])


class Expr:
    """A symbolic time series. Build these with operators and weir functions.

    Its methods are public. The fields of its node (``op``, ``args``, ``params``, ``ty`` and the others the
    reference lists) are private."""

    __slots__ = ("op", "args", "params", "ty", "loc", "scan", "out_types", "clocks", "dev", "gate", "in_step",
                 "restated", "level", "coef", "horizon", "pinned", "leads")
    __array_priority__ = 1000  # make numpy scalars defer to our operators
    __hash__ = object.__hash__

    def __init__(self, op: str, args: tuple, params: tuple, ty: Type, loc: Loc | None):
        self.op = op
        self.args = args
        self.params = params
        self.ty = ty
        self.loc = loc
        # Only on `scan` nodes: (state placeholders, step outputs). `args` are
        # then the captures, the state-free values the step reads, computed
        # outside the scan every tick.
        self.scan = None
        self.out_types = None  # only on multi-output ops (MULTI_OUT): the unit of each output
        # Clocks (design 0018, §3.5): `clocks` is the set of clocks the value
        # reads (`BAR` for the base rows, a timeframe's `Clock`); `dev` marks a
        # value derived from a developing bar (`so_far`); `gate` is the `tf
        # closed` node a stateful op on a timeframe steps on; `in_step` marks a
        # node inside a scan step that reads the state (it steps with its scan).
        # `restated` marks a value computed from a `vintage="restated"` event table (design 0023, D6).
        _infer_clock(self)
        # `level` (design 0038, §3.5): in a futures program, the raw input a value is a contract-level price of
        # (`"low"`), or None. Only a futures program's raw inputs are marked, so nothing else changes.
        _infer_level(self)
        # `horizon` (design 0030, D1): a label's rows until it is known, 0 for an ordinary value; `pinned`, why `lag`
        # never lowers it (`"cs"`: it compares instruments; `"barrier"`: a triple barrier), or None; `leads`, whether a
        # `lead` is anywhere below it.
        _infer_label(self)

    def __repr__(self) -> str:
        ty = f"Label[{self.ty.name}, {self.horizon}]" if self.horizon else self.ty.name
        return f"<weir series {self.op} : {ty}>"

    def __array_function__(self, func, types, args, kwargs):
        """NumPy's functions, such as ``np.median(close)``: refused, unless they work value by value."""
        return _numpy_calls.call(func, args, kwargs)

    # --- arithmetic -------------------------------------------------------
    def __add__(self, o):
        return _binary("add", self, o, caller_loc())

    def __radd__(self, o):
        return _binary("add", o, self, caller_loc())

    def __sub__(self, o):
        return _binary("sub", self, o, caller_loc())

    def __rsub__(self, o):
        return _binary("sub", o, self, caller_loc())

    def __mul__(self, o):
        return _binary("mul", self, o, caller_loc())

    def __rmul__(self, o):
        return _binary("mul", o, self, caller_loc())

    def __truediv__(self, o):
        return _binary("div", self, o, caller_loc())

    def __rtruediv__(self, o):
        return _binary("div", o, self, caller_loc())

    def __neg__(self):
        return _unary_num("neg", self, caller_loc(), keep_unit=True)

    def __pos__(self):
        return self

    def __abs__(self):
        return _unary_num("abs", self, caller_loc(), keep_unit=True)

    def __pow__(self, k):
        return _pow(self, k, caller_loc())

    # --- remainder and rounding (design 0040) ------------------------------
    def __mod__(self, o):
        return _binary("mod", self, o, caller_loc())

    def __rmod__(self, o):
        return _binary("mod", o, self, caller_loc())

    def __floor__(self):
        return _rounding("floor", self, caller_loc())

    def __ceil__(self):
        return _rounding("ceil", self, caller_loc())

    def __round__(self, ndigits=None):
        return _round(self, 0 if ndigits is None else ndigits, caller_loc())

    def round(self, decimals=0):
        """pandas' ``Series.round``: halves to the even neighbour, as builtin ``round(x, decimals)``.

        numpy's method, ``rint(x * 10**d) / 10**d``: so ``round(2.675, 2)`` is 2.68, and a value so large that
        ``x * 10**d`` overflows rounds to infinity (``round(1e300, 15)`` is ``inf``), as in numpy and pandas."""
        return _round(self, decimals, caller_loc())

    # --- comparisons ------------------------------------------------------
    def __gt__(self, o):
        return _binary("gt", self, o, caller_loc())

    def __ge__(self, o):
        return _binary("ge", self, o, caller_loc())

    def __lt__(self, o):
        return _binary("lt", self, o, caller_loc())

    def __le__(self, o):
        return _binary("le", self, o, caller_loc())

    def __eq__(self, o):  # type: ignore[override]
        return _binary("eq", self, o, caller_loc())

    def __ne__(self, o):  # type: ignore[override]
        return _binary("ne", self, o, caller_loc())

    # --- boolean logic ----------------------------------------------------
    def __and__(self, o):
        return _logic("and", self, o, caller_loc())

    def __rand__(self, o):
        return _logic("and", o, self, caller_loc())

    def __or__(self, o):
        return _logic("or", self, o, caller_loc())

    def __ror__(self, o):
        return _logic("or", o, self, caller_loc())

    def __invert__(self):
        loc = caller_loc()
        if self.ty.is_error:
            return _poison(loc)
        if not self.ty.is_bool:
            report(Diagnostic("W0302", f"`~` needs a boolean series, found {self.ty.name}", loc,
                              f"this is {self.ty.name}", ["build a condition first, e.g. `~(x > 0)`"]))
            return _poison(loc)
        return Expr("not", (self,), (), Bool, loc)

    def __bool__(self):
        loc = caller_loc()
        raise WeirError([Diagnostic(
            "W0304", "a series has no single truth value at compile time", loc,
            "Python `if` / `and` / `or` / `not` on a series",
            ["use `where(cond, a, b)` to choose values, and `&`, `|`, `~` to combine conditions",
             "e.g. `where(close > open, 1.0, -1.0)` instead of `1.0 if close > open else -1.0`"])])

    def __iter__(self):
        loc = caller_loc()
        raise WeirError([Diagnostic("W0303", "a series cannot be iterated inside a signal", loc,
                                    "loops run before any data exists",
                                    ["use the built-in rolling functions, which run in O(1) per tick"])])

    def __getitem__(self, key):
        loc = caller_loc()
        if isinstance(key, int) and key < 0:
            report(Diagnostic("W0301", "use `lag(x, k)` to look back, not indexing", loc,
                              f"`x[{key}]`", [f"write `lag(x, {-key})` for the value {-key} ticks ago"]))
        elif isinstance(key, int) and key > 0:
            report(_lookahead(self, loc, key))
        else:
            report(Diagnostic("W0303", "series cannot be indexed or sliced inside a signal", loc,
                              "indexing", ["use `lag(x, k)` for past values"]))
        return _poison(loc)

    # --- pandas-style methods (with the lookahead traps turned into errors) --
    def shift(self, k: int = 1):
        return _lag(self, k, caller_loc(), "shift")

    def lag(self, k: int = 1):
        return _lag(self, k, caller_loc(), "lag")

    def diff(self, k: int = 1):
        loc = caller_loc()
        return _binary("sub", self, _lag(self, k, loc, "diff"), loc)

    def pct_change(self, k: int = 1):
        return pct_change(self, k)

    def where(self, cond, other=float("nan")):
        return _where(cond, self, other, caller_loc())

    def ffill(self):
        return ffill(self)

    def bfill(self):
        loc = caller_loc()
        report(_lookahead_bfill(loc))
        return _poison(loc)

    def fillna(self, value=None, method: str | None = None):
        loc = caller_loc()
        if method in ("bfill", "backfill"):
            report(_lookahead_bfill(loc))
            return _poison(loc)
        if method in ("ffill", "pad"):
            return ffill(self)
        return _where(isnan(self), value, self, loc)

    def rolling(self, window, center: bool = False, min_periods=None, t=None):
        return Rolling(self, window, center, caller_loc(), t, min_periods)

    def ewm(self, *args, span=None, adjust=None, halflife=None, times=None, **kw):
        return _Ewm(self, span, halflife, times, caller_loc(), adjust, kw, args)

    # full-sample reductions: always lookahead inside a signal
    def mean(self):
        return _full_sample(self, "mean", "rolling_mean(x, n)` or `expanding_mean(x)")

    def std(self):
        return _full_sample(self, "std", "rolling_std(x, n)` or `expanding_std(x)")

    def var(self):
        return _full_sample(self, "var", "rolling_var(x, n)")

    def sum(self):
        return _full_sample(self, "sum", "rolling_sum(x, n)` or `cumsum(x)")

    def max(self):
        return _full_sample(self, "max", "rolling_max(x, n)` or `cummax(x)")

    def min(self):
        return _full_sample(self, "min", "rolling_min(x, n)` or `cummin(x)")

    def median(self):
        return _full_sample(self, "median", "rolling_median(x, n)")

    def rank(self, *args, **kwargs):
        return _full_sample(self, "rank", "rolling_rank(x, n)` (`pct=True` for a percentile rank)")

    def quantile(self, q=0.5, *args, **kwargs):
        return _full_sample(self, "quantile", f"rolling_quantile(x, n, {q!r})" if _is_number(q)
                            else "rolling_quantile(x, n, q)")

    def count(self):
        return _full_sample(self, "count", "rolling_count(~isnan(x), n)` or a causal `among=` filter")

    def all(self):
        return _full_sample(self, "all", "rolling_count(cond, n) == n")

    def any(self):
        return _full_sample(self, "any", "rolling_count(cond, n) > 0` or `bars_since(cond)")

    def isna(self):
        return isnan(self)

    def notna(self):
        loc = caller_loc()
        return _unary_bool_not(isnan(self), loc)


class Rolling:
    """``x.rolling(n).mean()`` etc., for people coming from pandas.

    ``x``, ``window``, ``t`` and ``loc`` are private."""

    def __init__(self, x, window, center, loc, t=None, min_periods=None):
        self.x, self.window, self.loc, self.t = x, window, loc, t
        if center:
            report(Diagnostic("W0104", "lookahead bias: centred window uses future ticks", loc,
                              "center=True", ["Weir windows always end at the current tick; drop `center=True`"]))
        if min_periods is not None:
            _check_min_periods(window, min_periods, loc)

    def _go(self, op):
        return _rolling(op, self.x, self.window, caller_loc() or self.loc, self.t)

    def sum(self):
        return self._go("rsum")

    def mean(self):
        return self._go("rmean")

    def var(self):
        return self._go("rvar")

    def std(self):
        return self._go("rstd")

    def min(self):
        return self._go("rmin")

    def max(self):
        return self._go("rmax")

    # design 0019: order statistics and co-moments, pandas-style
    def median(self):
        return _order("rolling_median", ORDER_MEDIAN, self.x, self.window, caller_loc() or self.loc, self.t)

    def quantile(self, q, interpolation="linear"):
        return _order("rolling_quantile", ORDER_QUANTILE, self.x, self.window, caller_loc() or self.loc, self.t,
                      q=q, interpolation=interpolation)

    def rank(self, method="average", ascending=True, pct=False):
        return _order("rolling_rank", ORDER_RANK, self.x, self.window, caller_loc() or self.loc, self.t,
                      method=method, ascending=ascending, pct=pct)

    def cov(self, other):
        return _co("rolling_cov", CO_COV, other, self.x, self.window, caller_loc() or self.loc, self.t)

    def corr(self, other):
        return _co("rolling_corr", CO_CORR, other, self.x, self.window, caller_loc() or self.loc, self.t)

    # design 0040
    def skew(self):
        return _moment(MOMENT_SKEW, self.x, self.window, caller_loc() or self.loc, self.t)

    def kurt(self):
        return _moment(MOMENT_KURT, self.x, self.window, caller_loc() or self.loc, self.t)


def _is_count(v) -> bool:
    """A number (Python's or numpy's), not a bool."""
    return isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_))


def _check_min_periods(window, min_periods, loc) -> None:
    """``rolling(n, min_periods=)``: Weir's windows have one rule, pandas'
    default: a tick window is NaN until it holds ``n`` ticks, a time window
    skips NaNs and needs one value. ``min_periods`` may only restate it
    (LUC-115: it used to be accepted and ignored)."""
    timed = _is_duration(window)
    want = 1 if timed else window
    if _is_count(min_periods) and min_periods == want:
        return
    rule = ("a time window skips NaNs and is NaN only when it holds no value (`min_periods=1`)" if timed else
            f"a window of {window!r} ticks is NaN until it holds {window!r} ticks (`min_periods={window!r}`)")
    report(Diagnostic("W0301", f"`rolling(min_periods={min_periods!r})` is not supported", loc,
                      f"min_periods = {min_periods!r}",
                      [f"Weir has pandas' default rule only: {rule}; drop `min_periods`",
                       "for a warm-up that ends earlier, use a shorter window, or `expanding_mean(x)` / "
                       "`cumsum(x)` until the window fills (`where(bars_since(...) < n, ..., ...)`)"]))


class _Ewm:
    """``x.ewm(span=n).mean()`` is ``ema(x, n)`` (pandas ``adjust=False``), and
    ``x.ewm(halflife=h, times=t).mean()`` is ``ema(x, halflife=h, t=t)``
    (pandas ``adjust=True``). Neither has a warm-up, so ``min_periods`` may be
    0 (pandas' default) or 1. Any other setting is refused, never ignored
    (LUC-115).

    **NaN.** ``ewm(span=n)`` steps over a NaN as if the tick weren't there:
    pandas' ``ignore_na=True``, not its default. Its output on a NaN tick is
    NaN, where pandas repeats the previous average. ``ewm(halflife=, times=)``
    decays over the time a NaN tick spans and repeats the average on it:
    pandas' default ``ignore_na=False``. Writing the ``ignore_na`` each one
    computes compiles to the same program; the other is refused.

    **A positional argument is refused** (LUC-127): ``x.ewm(10)`` is ``com=10``
    in pandas, but Weir read it as ``span=10``, so ``span=`` must be written.

    Its attributes are private; ``mean()`` is public."""

    def __init__(self, x, span, halflife, times, loc, adjust=None, kw=None, args=()):
        self.x, self.span, self.halflife, self.times, self.loc = x, span, halflife, times, loc
        kw = dict(kw or {})
        self.refused = bool(args)
        if args:
            report(Diagnostic("W0301", f"`ewm({', '.join(_short(a) for a in args)})`: a positional argument is ambiguous",
                              loc, "positional argument", _positional_ewm_hints(args[0])))
        if "min_periods" in kw and _is_count(kw["min_periods"]) and kw["min_periods"] in (0, 1):
            del kw["min_periods"]
        if "ignore_na" in kw:
            timed = halflife is not None
            if isinstance(kw["ignore_na"], (bool, np.bool_)) and bool(kw["ignore_na"]) != timed:
                del kw["ignore_na"]  # restates what Weir computes
            else:
                report(Diagnostic("W0301", f"`ewm(ignore_na={kw.pop('ignore_na')!r})` is not supported with "
                                  + ("`halflife=`" if timed else "`span=`"), loc, "ignore_na",
                                  ["Weir's `ewm(halflife=, times=)` is pandas' default `ignore_na=False`: the "
                                   "weights decay over the time a NaN tick spans; drop `ignore_na`, or write "
                                   "`ignore_na=False`" if timed else
                                   "Weir's `ewm(span=)` is pandas' `ignore_na=True`: a NaN tick is stepped over, "
                                   "as if it weren't there (its own output is NaN); drop `ignore_na`, or write "
                                   "`ignore_na=True`"]))
        if kw:
            names = ", ".join(f"`{k}=`" for k in kw)
            hint = ("write the span: `alpha = 2 / (span + 1)`, so `span = 2 / alpha - 1`; `com = (span - 1) / 2`"
                    if {"alpha", "com"} & set(kw) else
                    "an `ema` is NaN on a NaN tick and carries on after it; it has no warm-up period "
                    "(`min_periods` 0 or 1)")
            report(Diagnostic("W0301", f"`ewm` does not support {names}", loc, ", ".join(kw),
                              [hint, "use `span=` or `halflife=` with `times=`"]))
        if adjust is not None:
            timed = halflife is not None
            if bool(adjust) != timed:
                report(Diagnostic("W0301", f"`ewm(adjust={adjust!r})` is not supported with "
                                  + ("`halflife=`" if timed else "`span=`"), loc, f"adjust = {adjust!r}",
                                  ["Weir's `ewm(halflife=, times=)` is pandas' `adjust=True`" if timed else
                                   "Weir's `ewm(span=)` is pandas' `adjust=False` (the recursive form, "
                                   "`ema(x, span)`); drop `adjust`, or write `adjust=False`"]))

    def mean(self):
        if self.refused:
            return _poison(self.loc)
        return ema(self.x, self.span, halflife=self.halflife, t=self.times)


# The engines' bound on a count (a window, a span, `cs_top`'s n): below 10^9 (`window` in engine/src/ir.rs).
MAX_WINDOW = 10 ** 9
WINDOW_RULE = "a whole number from 1 to 999,999,999"


def _short(v) -> str:
    """``repr(v)``, or the size of a whole number or a fraction with too many digits to quote in a message."""
    text = repr(v)
    if len(text) <= 24:
        return text
    if isinstance(v, numbers.Integral) or (isinstance(v, Fraction) and v.denominator == 1):
        return f"<a {len(str(abs(int(v))))}-digit number>"
    if isinstance(v, Fraction):
        return f"<a fraction of {len(str(abs(v.numerator)))} and {len(str(v.denominator))} digits>"
    return text


def _whole_value(v) -> int | None:
    """The whole number a non-integer type stands for (``1e9``, ``Fraction(10**400, 1)``), else None."""
    if isinstance(v, numbers.Rational):
        return int(v) if v.denominator == 1 else None
    if _is_number(v) and math.isfinite(float(v)) and float(v).is_integer():
        return int(float(v))
    return None


def _positional_ewm_hints(v) -> list:
    """W0301's help for ``ewm(v)``: both readings of ``v``, in the value written, in exact arithmetic (LUC-127).
    A span must also be a valid window (``WINDOW_RULE``)."""
    w = _short(v)
    head = (f"in pandas, `ewm({w})` means `com={w}`; Weir used to read it as `span={w}`, a different average, "
            "so it is refused rather than silently giving one of them")
    rule = f"Weir's span is {WINDOW_RULE}"
    try:  # bools aren't counts; NaN and infinities raise
        c = None if not _is_count(v) else Fraction(v) if isinstance(v, numbers.Rational) else Fraction(float(v))
    except (ValueError, OverflowError, TypeError):
        c = None
    if c is None or c < 0:
        return [head, f"{rule}; pandas' `com=c` (at least 0) is `span = 2·c + 1`"]
    old = (f"write the keyword: `ewm(span={c})` for Weir's old meaning" if c.denominator == 1 and 1 <= c < MAX_WINDOW
           else rule)
    span = 2 * c + 1
    if span.denominator == 1 and span < MAX_WINDOW:
        new = f"pandas' `com={w}` is `ewm(span={span})` (`span = 2·com + 1`)"
    else:
        new = f"pandas' `com={w}` would be `span = 2·com + 1`, which isn't a valid span"
    return [head, f"{old}; {new}"]


# ---------------------------------------------------------------------------
# Clocks (design 0018, §3.5)
# ---------------------------------------------------------------------------
BAR = "bar"  # the base clock: the signal's own rows
_BAR_SET = frozenset((BAR,))
_NO_CLOCK = frozenset()
# The `on=` clock of the stateful op being built, innermost last (None: inferred).
_ON: list = []
# Ops that keep state from row to row: on a timeframe they step only where it ticks.
STATEFUL = {"lag", "rsum", "rmean", "rvar", "rstd", "rmin", "rmax", "ema", "cumsum", "cummax", "cummin",
            "expmean", "expstd", "ffill", "barssince", "rcount", "icumsum", "irsum",
            "trsum", "trmean", "trvar", "trstd", "trmin", "trmax", "tema", "scan",
            "rord", "trord", "rco", "trco", "rmdev", "rwsum", "cumprod", "rmom", "rargext", "valuewhen"}
# Time windows: the timestamp is the last arg ((x, t), or (y, x, t) for `trco`).
_TIMED = {"trsum", "trmean", "trvar", "trstd", "trmin", "trmax", "tema", "trord", "trco"}
# Ops that always run on the base rows, whatever clocks their inputs read.
_BASE_ONLY = {"input", "cal", "broker", "portfolio", "cs_account", "cs_rank", "cs_mean", "cs_demean", "cs_zscore",
              "cs_count", "cs_top", "cs_bottom", "cs_sum", "cs_quantile", "cs_std", "cs_winsorize", "cs_bucket",
              "cs_reg", "ev", "barrier", "trade"}
_PUBLIC = {"lag": "lag", "rsum": "rolling_sum", "rmean": "rolling_mean", "rvar": "rolling_var", "rstd": "rolling_std",
           "rmin": "rolling_min", "rmax": "rolling_max", "ema": "ema", "cumsum": "cumsum", "cummax": "cummax",
           "cummin": "cummin", "expmean": "expanding_mean", "expstd": "expanding_std", "ffill": "ffill",
           "barssince": "bars_since", "rcount": "rolling_count", "icumsum": "cumsum", "irsum": "rolling_sum",
           "trsum": "rolling_sum", "trmean": "rolling_mean", "trvar": "rolling_var", "trstd": "rolling_std",
           "trmin": "rolling_min", "trmax": "rolling_max", "tema": "ema", "scan": "scan",
           "rord": "rolling_quantile", "trord": "rolling_quantile", "rco": "rolling_regression",
           "trco": "rolling_regression", "rmdev": "rolling_meandev", "rwsum": "rolling_weighted",
           "cumprod": "cumprod", "valuewhen": "valuewhen"}


def _public_name(e) -> str:
    """The public function that built stateful node ``e``, for messages."""
    if e.op in ("rord", "trord"):
        return ("rolling_median", "rolling_quantile", "rolling_rank")[int(e.params[0])]
    if e.op in ("rco", "trco"):
        kind = int(e.params[0])
        return "rolling_cov" if kind == 0 else "rolling_corr" if kind == 1 else "rolling_regression"
    if e.op == "rmom":
        return ("rolling_skew", "rolling_kurt")[int(e.params[1])]
    if e.op == "rargext":
        return "bars_since_highest" if e.params[1] else "bars_since_lowest"
    return _PUBLIC.get(e.op, e.op)


def _is_event_clock(c) -> bool:
    return getattr(c, "key", (None,))[0] == "events"


def _clock_names(clocks) -> str:
    names = sorted("the base bars" if c == BAR else f"the {c.label} events" if _is_event_clock(c)
                   else f"the {c.label} clock" for c in clocks)
    return " and ".join(names)


def _report_once(diag: Diagnostic) -> None:
    """Report ``diag`` unless the same code was already reported at the same place
    (one call such as `zscore` builds several stateful nodes)."""
    if _TRACES and any(d.code == diag.code and d.loc == diag.loc for d in _TRACES[-1]):
        return
    report(diag)


def _infer_clock(e: Expr) -> None:
    """Set ``e``'s clocks, developing flag and gate (design 0018, D7 and §3.5)."""
    op, args = e.op, e.args
    e.gate = None
    e.in_step = op == "state" or any(a.in_step for a in args)
    e.dev = any(a.dev for a in args)
    e.restated = any(a.restated for a in args)
    if op in ("const", "state"):
        e.clocks = _NO_CLOCK  # adopts any clock
        return
    if op in _BASE_ONLY or op == "tf":  # `tf` nodes get their clock from `Clock.node`
        e.clocks = _BAR_SET
        return
    if op == "slot":
        e.clocks = args[0].clocks
        return
    read = args[:-1] if op in _TIMED else args  # a time window's timestamps follow its clock
    union = frozenset().union(*(a.clocks for a in read))
    if op in STATEFUL and e.in_step and _ON and _ON[-1] is not None:
        # a scan's step runs when the scan steps: an op in it can't step on a clock of its own
        _report_once(Diagnostic(
            "W0211", f"`{_public_name(e)}(..., on=...)` inside a `scan` step", e.loc, "on= inside the step",
            ["the step runs once each time the scan steps, and every op in it steps with it: `on=` can't give "
             "one of them another clock",
             "give the scan itself the clock, `scan(init, step, on=day)`, or compute the op outside the step"]))
        e.clocks = union
        return
    if op not in STATEFUL or e.in_step:
        e.clocks = union
        return
    on = _ON[-1] if _ON else None
    name = _public_name(e)
    if on is None:
        if len(union) > 1:
            frames = sorted((c for c in union if c != BAR), key=lambda c: c.label)
            events = [c for c in frames if _is_event_clock(c)]
            if events:  # design 0023, §3.7
                hints = [f"say which clock it steps on: `on={events[0].label}` (once per event, from its fields "
                         "only: a price there is W0224) or `on=\"bar\"` (every base bar, reading the value after "
                         "the last visible event)"]
            else:
                hints = [f"say which clock it steps on: `on={'day' if frames[0].label.startswith('1D') else 'tf'}` "
                         f"(once per {frames[0].label} bar, reading the others' held values) or `on=\"bar\"` "
                         "(every base bar, reading the held higher-timeframe value)"]
            _report_once(Diagnostic("W0211", f"`{name}` mixes clocks: its input reads {_clock_names(union)}", e.loc,
                                    "20 of what?" if op in ("rmean", "rsum", "rstd", "rvar") else "which clock?",
                                    hints))
            e.clocks = _BAR_SET
            return
        step = next(iter(union)) if union else BAR
    else:
        step = on
    if step == BAR:
        e.clocks = _BAR_SET
        return
    if _is_event_clock(step):
        # design 0023, D4: a stateful op on an event clock steps once per event, in the event program; it reads
        # only that event input's values (W0224 otherwise)
        others = union - {step}
        if others:
            what = _clock_names(others)
            _report_once(Diagnostic(
                "W0224", f"`{name}` steps on `{step.label}`'s events, but its input reads {what}", e.loc,
                "the value when?",
                [f"an op on `{step.label}`'s clock steps once per event and may read only its fields: \"the price "
                 "when?\" has no answer the engine can replay",
                 f"compute it from the event's fields alone, or step on the bars with `on=\"bar\"`, reading "
                 f"`{step.label}`'s value after the last visible event"]))
        if op in _TIMED:  # a time window on events spans the events' effective times
            e.args = (*args[:-1], step.handle.known_at)
        e.clocks = frozenset((step,))
        return
    if e.dev:
        _report_once(Diagnostic(
            "W0213", f"`{name}` on the {step.label} clock reads a developing bar (`so_far`)", e.loc,
            "a `so_far` value where a completed bar is meant",
            [f"`so_far[{step.label}]` is the bar still open; on a closing row it equals the completed value, but "
             "after a gap it is already the next bar's",
             "use the completed accessor instead, e.g. `day.last(close)` rather than `day.so_far.last(close)`"]))
    e.gate = step.node("closed", loc=e.loc)
    if op in _TIMED:
        e.args = (*args[:-1], step.node("start", loc=e.loc))  # windows on a timeframe span its bars' labels
    e.clocks = frozenset((step,))
    e.dev = False


# --- design 0038, §3.5: the contract-level mark of a futures program's raw prices (W0240) ----------------------
# While > 0, a stateful op on a marked value isn't refused: the compiler's own lowering (a dividend's previous close,
# `_m_cash`) carries the raw close across rows for a reason the user didn't write.
_LEVEL_EXEMPT = [0]


def _infer_level(e: Expr) -> None:
    """Set ``e.level``: the raw input whose contract-level price ``e`` still is, or None (design 0038, §3.5), and
    ``e.coef``: the sum of the raw prices' coefficients in it, when ``e`` is a linear combination of them (None when
    it isn't, which still counts as a level).

    A linear combination whose coefficients sum to non-zero is a level, which a roll moves by its factor:
    ``close * 1.5``, ``(high + low) / 2``, ``2 * close - open``, a pivot ``2 * (high + low + close) / 3 - low``,
    ``close + (close - stop) * 1.5``. One whose coefficients sum to zero is a range in points, which a roll changes
    by at most its factor, with no jump: ``high - low``, ``close - open``. Also dropped: by a comparison (a `Bool`),
    a ratio (a division with no unit left) and an adjusted value (`adjusted()`). A stateful op on a marked value
    carries it across rows: W0240, and the result is unmarked, so one mistake reports once."""
    e.level, e.coef = None, None
    marked = [a for a in e.args if getattr(a, "level", None) is not None]
    if not marked:
        return
    op, args = e.op, e.args
    if op in STATEFUL or (op == "tf" and getattr(args[0], "level", None) is not None):
        if not _LEVEL_EXEMPT[0]:
            _report_once(_contract_level(e, marked[0].level))
        return
    ty = e.ty
    if ty.kind != "num" or ty.adjusted or ty.is_ratio and op == "div":
        return
    c = _level_coef(e)
    if _is_range(c):  # a range in points (`isub`: on a tick grid)
        return
    e.level, e.coef = marked[0].level, c


def _coef(a):
    """``a``'s price coefficients: {} when it isn't a raw price's level, None when unknown."""
    return {} if getattr(a, "level", None) is None else a.coef


def _number(a):
    """The value of a constant (through `t2p`), or None."""
    while a.op == "t2p":
        a = a.args[0]
    return float(a.params[0]) if a.op == "const" else None


def _scaled(c: dict, k: float) -> dict:
    return {f: v * k for f, v in c.items()}


def _times(c: dict, factor, power: int) -> dict:
    """``c`` with every term multiplied by the series ``factor`` raised to ``power`` (the terms' factor keys are
    sorted ``(id, power)`` tuples, empty for a number)."""
    out = {}
    for f, v in c.items():
        pw = dict(f)
        pw[id(factor)] = pw.get(id(factor), 0) + power
        key = tuple(sorted((i, p) for i, p in pw.items() if p))
        out[key] = out.get(key, 0.0) + v
    return out


def _sum(ca: dict, cb: dict, sign: float) -> dict:
    out = dict(ca)
    for f, v in cb.items():
        out[f] = out.get(f, 0.0) + sign * v
    return out


def _is_range(c) -> bool:
    """A linear combination whose coefficients sum to zero, for every common factor: a range, not a level."""
    return c is not None and all(abs(v) < 1e-9 for v in c.values())


def _level_coef(e: Expr):
    """The coefficients of a linear combination of raw prices (``_infer_level``), or None (not one: a level).

    A map from a common factor to the sum of the raw prices' coefficients that carry it: ``2 * close - open`` is
    ``{1: 1}``, ``close * fx - open * fx`` (``fx`` a series) is ``{fx: 0}``, a range."""
    op, args = e.op, e.args
    if op in ("add", "iadd", "sub", "isub"):
        ca, cb = _coef(args[0]), _coef(args[1])
        if ca is None or cb is None:
            return None
        return _sum(ca, cb, 1.0 if op in ("add", "iadd") else -1.0)
    if op == "imul":
        c = _coef(args[0])
        return None if c is None else _scaled(c, float(e.params[0]))
    if op in ("mul", "div"):
        x, y = args
        if op == "mul" and getattr(x, "level", None) is None:
            x, y = y, x
        if getattr(x, "level", None) is None or getattr(y, "level", None) is not None:
            return None  # a level over a level, or a product of two levels
        c = _coef(x)
        if c is None:
            return None
        k = _number(y)
        if k is not None:
            return _scaled(c, k) if op == "mul" else (_scaled(c, 1.0 / k) if k else None)
        return _times(c, y, 1 if op == "mul" else -1)
    if op in ("neg", "t2p", "p2t"):
        c = _coef(args[0])
        return None if c is None else (_scaled(c, -1.0) if op == "neg" else c)
    if op in ("min2", "max2", "where"):
        vals = args[1:] if op == "where" else args
        cs = [_coef(v) for v in vals]
        same = all(getattr(v, "level", None) is not None for v in vals) and all(c == cs[0] for c in cs)
        return cs[0] if same else None
    return None


def _infer_label(e: Expr) -> None:
    """Set ``e``'s label fields (design 0030, D1 and §3.1): the taint spreads through every op, with the largest
    horizon of the inputs; ``lead`` adds to it, and only ``lag`` takes away from it. The diagnostics are in
    ``weir.labels``."""
    e.horizon, e.pinned, e.leads = 0, None, False
    for a in e.args:
        if a.leads:
            e.leads = True
            e.horizon = max(e.horizon, a.horizon)
            if a.pinned is not None and e.pinned != "cs":
                e.pinned = a.pinned
    op = e.op
    if op == "lead":
        e.horizon, e.leads = e.horizon + int(e.params[0]), True
    elif op == "barrier":  # `weir.labels.triple_barrier`, which has no form that runs live
        e.horizon, e.pinned, e.leads = e.params[0].horizon, "barrier", True
    elif e.horizon:
        if op == "lag" and e.pinned is None and not e.in_step:
            e.horizon = max(0, e.horizon - int(e.params[0]))
        elif op in CS_OPS:
            e.pinned = "cs"
        if e.gate is not None or op == "tf":
            from . import labels
            labels.refuse_timeframe(e)


def _mark_raw(e: Expr, name: str) -> None:
    """Mark a futures program's raw input ``e`` (design 0038, §3.5): a level of coefficient 1."""
    e.level, e.coef = name, {(): 1.0}


def _source_text(loc) -> str | None:
    """The source of a one-line call at ``loc`` (Python 3.11+ gives its columns), or None."""
    if loc is None or loc.col is None or loc.end_col is None or loc.end_lineno not in (None, loc.lineno):
        return None
    import linecache
    line = linecache.getline(loc.filename, loc.lineno)
    text = line[loc.col:loc.end_col].strip() if line else ""
    return text or None


_CALL = re.compile(r"^([\w.]+)\(\s*(open|high|low|close|volume)\s*(,.*)?\)$", re.S)


def _contract_level(e: Expr, inp: str) -> Diagnostic:
    """W0240: a raw futures price carried across rows by ``e`` (design 0038, §3.5)."""
    name = "timeframe accessor" if e.op == "tf" else _public_name(e)
    text = _source_text(e.loc)
    call = text or f"{name}({inp}, ...)"
    k = e.params[0] if e.op == "lag" and e.params else None
    if k is not None and float(k) == int(k) and int(k) > 0:
        what = f"the {inp} {int(k)} bar{'s' if int(k) > 1 else ''} ago is the old contract's"
    else:
        what = f"it mixes the old contract's `{inp}` with the new contract's"
    m = _CALL.match(text or "")
    if inp == "volume":
        hints = ["use `chain_volume` (an input `chain_volume: Volume`): the held and the next contracts' volume "
                 "together, which has no jump at a roll",
                 "or carry a ratio of volumes from one row, which has no contract's scale"]
    else:
        fix = (f"as_traded({m.group(1)}(adjusted({m.group(2)}){m.group(3) or ''}))" if m
               else f"as_traded(lag(adjusted({inp}), 5))")
        hints = [f"carry the adjusted price and convert at the end: `{fix}`",
                 "this is the same level when no roll happened in the window, and that level in today's contract "
                 "when one did",
                 "or carry what one row makes of its own prices: a comparison (`close < open`), a ratio "
                 "(`(close - open) / open`) or a range (`high - low`)",
                 "`adjusted` and `as_traded` need an input `t: Time`"]
    return Diagnostic("W0240", f"`{call}` mixes contracts: after a roll, {what}", e.loc,
                      "a raw futures price carried across rows", hints)


def _on_clock(on, loc):
    """The clock an ``on=`` argument names, or None after reporting why it is not one."""
    if isinstance(on, str) and on == "bar":
        return BAR
    if getattr(on, "_is_timeframe", False):  # a `Timeframe`; None if its declaration failed (already reported)
        return on._clock
    if getattr(on, "_is_events", False):  # an event input (design 0023): once per event
        return on._clock
    if isinstance(on, Expr) and on.horizon:  # design 0030, D3
        from . import labels
        labels.refuse(on, "`on=`", loc)
        return None
    report(Diagnostic("W0211", f"`on=` must be a timeframe, an event input or \"bar\", found `{on!r}`", loc, "on=",
                      ['e.g. `day = timeframe("1D", bar="15min")`, then `rolling_mean(x, 20, on=day)`, '
                       'or `on="bar"` for the base rows']))
    return None


def _takes_on(fn):
    """Give a stateful public function the ``on=`` keyword (design 0018, D7):
    every stateful node it builds steps on that clock."""
    @functools.wraps(fn)
    def wrapped(*args, on=None, **kwargs):
        if on is None:
            return fn(*args, **kwargs)
        clock = _on_clock(on, caller_loc())
        if clock is None:
            return _poison(caller_loc())
        _ON.append(clock)
        try:
            return fn(*args, **kwargs)
        finally:
            _ON.pop()
    return wrapped


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
_ADDITIVE = {"add", "sub"}
# Binary ops whose sides share a unit, which the result keeps; `mod` of two tick counts on one grid is exact
# (design 0040, §3.6), so a ticked remainder stays on the grid without an integer op of its own.
_SAME_UNIT = {"min2", "max2", "mod"}
_COMPARE = {"gt", "ge", "lt", "le", "eq", "ne"}
_SYMBOL = {"add": "+", "sub": "-", "mul": "*", "div": "/", "gt": ">", "ge": ">=", "lt": "<", "le": "<=",
           "eq": "==", "ne": "!=", "min2": "minimum", "max2": "maximum", "and": "&", "or": "|", "mod": "%"}


def _unary_bool_not(x: Expr, loc) -> Expr:
    return x if x.ty.is_error else Expr("not", (x,), (), Bool, loc)


def _bucket_misuse(loc, message: str, label: str, k: int) -> Diagnostic:
    """W0228: a bucket of `cs_bucket` used as anything but a label from 1 to k (design 0024, D4)."""
    return Diagnostic("W0228", message, loc, label,
                      [f"a bucket is a label from 1 (the lowest) to {k} (the highest): compare it, `bucket == {k}`, or "
                       "pass it as `by=`; pandas' `qcut(labels=False)` counts from 0",
                       "a bucket is a label: use `cs_rank(x, pct=True)` for a number"])


def _category_misuse(loc, what: str, label: str = "this is a category", ty: Type | None = None) -> Diagnostic:
    """W0209: a `Category` (group codes such as a sector) used as a number; W0228 when ``ty`` is a bucket's."""
    if ty is not None and ty.ordinal is not None:
        return _bucket_misuse(loc, f"cannot use a bucket {what}", "this is a bucket, not a number", ty.ordinal)
    return Diagnostic("W0209", f"cannot use a `Category` {what}", loc, label,
                      ["a Category holds group codes (a sector, a country): it can only be compared with `==` / `!=` "
                       "and passed as `by=` to a `cs_*` operator",
                       "if the codes really are numbers, declare the input as `Ratio` instead"])


def _poison(loc) -> Expr:
    return Expr("const", (), (float("nan"),), ERROR, loc)


def _is_number(x) -> bool:
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def _literal_loc(loc, value):
    """Find a unique numeric literal inside the caller's expression span."""
    if loc is None or loc.col is None or loc.end_col is None or loc.lineno != loc.end_lineno:
        return loc
    source = linecache.getline(loc.filename, loc.lineno).encode()[loc.col:loc.end_col]
    try:
        root = ast.parse(source, mode="eval")
    except SyntaxError:
        return loc
    matches = []
    for node in ast.walk(root):
        try:
            literal = ast.literal_eval(node) if isinstance(node, (ast.Constant, ast.UnaryOp)) else None
        except (ValueError, TypeError):
            continue
        if _is_number(literal) and literal == value:
            matches.append(node)
    if len(matches) == 1:
        node = matches[0]
        return Loc(loc.filename, loc.lineno, loc.lineno, loc.col + node.col_offset, loc.col + node.end_col_offset)
    return loc


def _const(value, ty: Type, loc) -> Expr | None:
    if _is_number(value):
        if ty.tick is not None and not math.isnan(value):
            count = decimal_fraction(value) / ty.tick if math.isfinite(value) else None
            if count is not None and count.denominator != 1 and not isinstance(value, numbers.Rational):
                # A non-terminating tick can only be written as a rounded float literal.
                nearest = round(count)
                if ticks_to_price(nearest, ty.tick.numerator, ty.tick.denominator) == value:
                    count = decimal_fraction(nearest)
            if count is None or count.denominator != 1 or abs(count) > MAX_TICKS:
                tick = tick_text(ty.tick)
                report(Diagnostic("W0208", f"`{value}` is not a representable whole number of ticks of `{ty.name}`",
                                  _literal_loc(loc, value),
                                  f"{tick_text(count)} ticks" if count is not None else "non-finite price",
                                  [f"use a multiple of {tick} within ±2^53 ticks, or leave fixed point "
                                   f"on purpose: `as_float(x) + {value}`"]))
                return _poison(loc)
            value = count.numerator
        return Expr("const", (), (float(value),), ty, loc)
    if isinstance(value, bool):
        return Expr("const", (), (1.0 if value else 0.0,), Bool, loc)
    kind = type(value).__name__
    report(Diagnostic("W0303", f"cannot use a `{kind}` inside a signal", loc,
                      f"this is a {kind}, not a series or number",
                      ["signals are compiled before they see data; pass data to `.backtest()` / `.live().update()`"]))
    return None


def _lift_pair(a, b, loc, literal_adopts_unit: bool, op=None):
    """Turn Python numbers into constants. In + - compare min/max a bare number
    takes the unit of the other side (``close - 1`` is a price); in * and / it
    is a dimensionless ratio. ``op`` names the operation for W0214's message."""
    if isinstance(a, Expr) and isinstance(b, Expr):
        return a, b
    if isinstance(a, Expr):
        if a.ty.is_error:
            return a, None
        ty = _literal_type(a.ty, b, literal_adopts_unit, loc, op)
        return a, (_poison(loc) if ty.is_error else _const(b, ty, loc))
    if isinstance(b, Expr):
        if b.ty.is_error:
            return None, b
        ty = _literal_type(b.ty, a, literal_adopts_unit, loc, op)
        return (_poison(loc) if ty.is_error else _const(a, ty, loc)), b
    # two bare numbers, e.g. where(cond, 1.0, -1.0): dimensionless constants
    return _const(a, Ratio, loc), _const(b, Ratio, loc)


def _scale_free(value) -> bool:
    """0, NaN and ±inf: the numbers that mean the same at every scale (design 0020, D2)."""
    return value == 0 or math.isnan(value) or math.isinf(value)


def _literal_type(other: Type, value, adopts: bool, loc, op=None) -> Type:
    """The unit a bare number takes next to a series of unit ``other``."""
    if not adopts or not _is_number(value):
        return Ratio
    if other.is_point:  # design 0020, §4.6: 0 is a fixed level too, on a price known up to an offset
        if math.isnan(value) or math.isinf(value):
            return other
        _report_once(_adj_level(other, value, op, loc))
        return ERROR
    if other.adjusted and not _scale_free(value):  # design 0020, D3
        _report_once(_adj_level(other, value, op, loc))  # one call (`ta.stdev`) may compare twice
        return ERROR
    if other.is_time:  # only a NaN may stand for a timestamp (e.g. the default branch of `where`)
        return Time if math.isnan(value) else Ratio
    if other.has_time and not math.isnan(value):
        report(Diagnostic("W0205", f"a bare number next to a `{other.name}` is ambiguous", loc,
                          f"{value!r} of what?", ["write the unit: `minutes(5)`, `seconds(30)`, `hours(1)`, `days(1)`"]))
        return ERROR
    return other if other.is_num else Ratio


_ADJ_VERB = {"gt": "compared with", "ge": "compared with", "lt": "compared with", "le": "compared with",
             "eq": "compared with", "ne": "compared with", "add": "added to", "sub": "combined with",
             "min2": "combined with", "max2": "combined with", "mod": "combined with", "where": "chosen against"}


def _adj_level(ty: Type, value, op, loc) -> Diagnostic:
    """W0214: an adjusted quantity next to a fixed number (design 0020, D3, §5)."""
    verb = _ADJ_VERB.get(op, "combined with")
    lit = repr(value) if not isinstance(value, float) or not value.is_integer() or ty.vendor else str(int(value))
    if ty.is_point:
        head, why = (("lookahead bias: ", "its offset is the sum of later rolls' gaps") if ty.vendor else
                     ("", "its offset depends on where the data starts"))
        return Diagnostic("W0214", f"{head}`{ty.name}` {verb} the fixed level `{lit}`: a back-adjusted level is not a "
                          "price that traded", loc, why,
                          ["take a difference first, which has no offset: `p - lag(p, 1) > 5`" if ty.vendor else
                           f"compare the price that traded: `close {_SYMBOL.get(op, '>')} {lit}`, or `as_traded(p)`",
                           "or compare two back-adjusted values: `p > ema(p, 50)`; only NaN and ±inf mean the same at "
                           "every offset"])
    if ty.vendor:
        return Diagnostic("W0214", f"lookahead bias: `{ty.name}` {verb} the fixed level `{lit}`: its scale depends on "
                          "later splits", loc, "on that day the stock never traded at this adjusted price",
                          ["load raw prices and an actions table (`weir.actions.unadjust`), then compare the raw "
                           "`close`", "or compare two adjusted values, or a ratio of them, which have no scale"])
    return Diagnostic("W0214", f"`{ty.name}` {verb} the fixed level `{lit}`: an adjusted level is not a price that "
                      "traded", loc, "its scale depends on where the data starts",
                      [f"compare the price that traded: `close {_SYMBOL.get(op, '>')} {lit}`",
                       "or turn the adjusted value into the shares trading on that row first: `as_traded(x)`, which needs no "
                       "fixed scale", "0, NaN and ±inf are allowed: they mean the same at every scale"])


def _adj_clash(a: Type, b: Type, op, loc) -> bool:
    """W0214 when two sides that must share a unit differ in their adjustment (design 0020, D3): a raw price
    against an adjusted one, two different adjustments. Reported ahead of W0201 / W0202; True if reported."""
    if a == b or not (a.adjusted or b.adjusted) or a.unadjusted() != b.unadjusted():
        return False
    sym = _SYMBOL.get(op, op)
    if a.adjusted and b.adjusted:
        why, hint = "they carry different adjustments", "use one adjustment on both sides"
    else:
        raw = b if a.adjusted else a
        why = f"the `{raw.name}` traded, the other side is adjusted"
        hint = ("compare like with like: both raw (`close`), both adjusted (`adjusted(close)`), or the adjusted side "
                "in the shares trading on that row (`as_traded(x)`)")
        if a.is_point or b.is_point:
            hint = ("compare like with like: both raw (`close`), or both back-adjusted"
                    + ("" if a.vendor or b.vendor else " (`adjusted(close, method=\"difference\")`), or the back-adjusted "
                       "side in the contract trading on that row (`as_traded(x)`)"))
    vendor = a.vendor or b.vendor
    head = "lookahead bias: " if vendor else ""
    what = "compare" if op in _COMPARE else "choose between" if op == "where" else f"use `{sym}` on"
    report(Diagnostic("W0214", f"{head}cannot {what} `{a.name}` and `{b.name}`: {why}", loc,
                      f"left is {a.name}, right is {b.name}", [hint]))
    return True


def _adj_factor(ty: Type, op, a: Type, b: Type, loc) -> bool:
    """W0214 when a product or quotient leaves only an adjustment: `adjusted(close) / close` is `1 / M`, and
    `adjusted(close, dividends=True) / adjusted(close)` the cumulative dividend factor (design 0020, D3)."""
    if not ty.adjusted or ty.unadjusted() != Ratio:
        return False
    sym = _SYMBOL.get(op, op)
    report(Diagnostic("W0214", f"cannot use `{sym}` on `{a.name}` and `{b.name}`: the result is an adjustment "
                      "factor, not a ratio of prices", loc, f"this is {ty.name}",
                      ["use one adjustment on both sides: `adjusted(close) / lag(adjusted(close), 1)` is a return",
                       "the factor itself depends on where the data starts (or, on a vendor's series, on later "
                       "events)"]))
    return True


def _time_binary(op: str, a: Expr, b: Expr, loc) -> Expr:
    """Instants subtract to durations, shift by durations, and compare; nothing else."""
    ta, tb = a.ty, b.ty
    if op == "sub" and ta.is_time and tb.is_time:
        return Expr("sub", (a, b), (), Duration, loc)
    if op == "sub" and ta.is_time and tb == Duration:
        return Expr("sub", (a, b), (), Time, loc)
    if op == "add" and {ta.name, tb.name} == {"time", "duration"}:
        return Expr("add", (a, b), (), Time, loc)
    if (op in _COMPARE or op in ("min2", "max2")) and ta.is_time and tb.is_time:
        return Expr(op, (a, b), (), Bool if op in _COMPARE else Time, loc)
    sym = _SYMBOL.get(op, op)
    hints = {"add": ["two instants cannot be added; add a duration: `t + minutes(30)`"],
             "sub": ["`t - lag(t, 1)` is the elapsed time (a duration); `t - minutes(5)` is an instant"]}
    report(Diagnostic("W0205", f"cannot use `{sym}` on `{ta.name}` and `{tb.name}`", loc,
                      f"left is {ta.name}, right is {tb.name}",
                      hints.get(op, ["timestamps can only be subtracted, shifted by a duration and compared; "
                                     "use calendar fields such as `hour(t, tz)` for arithmetic"])))
    return _poison(loc)


# design 0020, §4.6: the functions that may take a back-adjusted price, a price up to an offset. Weights that sum to 1
# keep the offset, so these are back-adjusted prices too; a spread, a rank or a count drops it.
_POINT_KEEPS = {"lag", "diff", "ffill", "valuewhen", "ema", "rolling_mean", "expanding_mean", "rolling_min",
                "rolling_max", "highest", "lowest", "cummax", "cummin", "rolling_median", "rolling_quantile",
                "rolling_weighted", "rolling_regression", "crossover", "crossunder", "as_float", "first", "last", "max",
                "min"}
_POINT_DROPS = {"isnan", "rolling_std", "rolling_var", "expanding_std", "rolling_meandev", "rolling_rank", "rolling_cov",
                "rolling_corr", "rolling_skew", "rolling_kurt", "bars_since_highest", "bars_since_lowest", "count"}
# these say why themselves (W0214, W0215, W0216)
_POINT_REPORTS = {"adjusted", "as_traded", "retick", *("cs_rank", "cs_zscore", "cs_demean", "cs_mean", "cs_sum", "cs_std",
                                                       "cs_top", "cs_bottom", "cs_count")}


def _spread(ty: Type) -> Type:
    """The unit of a difference or a spread of values of type ``ty``: a back-adjusted price's offset cancels."""
    return Price if ty.is_point else ty


def _point_misuse(what: str, ty: Type, loc) -> Diagnostic:
    """W0214: a back-adjusted price where its unknown offset doesn't cancel (design 0020, §4.6)."""
    return Diagnostic("W0214", f"{what} depends on the unknown offset of a `{ty.name}`", loc, f"this is {ty.name}",
                      ["a ratio, a logarithm or a multiple of it changes with where the data starts (or, on a vendor's "
                       "series, with later rolls), and it can be negative; its differences don't change",
                       "take a difference first (`p - lag(p, 1)`, `ema(p, 20) - p` are prices), or adjust by ratio for "
                       "returns: `adjusted(close)`"])


def _point_binary(op: str, a: Expr, b: Expr, loc) -> Expr:
    """Back-adjusted prices subtract to prices, shift by prices, and compare; nothing else (design 0020, §4.6), as
    ``_time_binary`` does for instants."""
    ta, tb = a.ty, b.ty
    if ta.is_point and tb == ta:
        if op == "sub":
            return Expr("sub", (a, b), (), Price, loc)
        if op in _COMPARE or op in ("min2", "max2"):
            return Expr(op, (a, b), (), Bool if op in _COMPARE else ta, loc)
    if op == "sub" and ta.is_point and tb == Price:
        return Expr("sub", (a, b), (), ta, loc)
    if op == "add" and {ta.kind, tb.kind} == {"point", "num"} and Price in (ta, tb):
        return Expr("add", (a, b), (), ta if ta.is_point else tb, loc)
    sym = _SYMBOL.get(op, op)
    if ta.is_point and tb == ta:
        hints = {"add": ["two back-adjusted prices have two offsets: a midpoint is `low + (high - low) / 2`"],
                 "div": ["a ratio of back-adjusted prices is not causal: divide a difference by a raw price, "
                         "`(p - lag(p, 1)) / lag(close, 1)`, or adjust by ratio, `adjusted(close)`"]}
        report(Diagnostic("W0214", f"cannot use `{sym}` on `{ta.name}` and `{tb.name}`: the result depends on the "
                          "unknown offset", loc, f"both are {ta.name}",
                          hints.get(op, ["they can only be subtracted, shifted by a price and compared"])))
        return _poison(loc)
    if (op in _COMPARE or op in _SAME_UNIT) and _adj_clash(ta, tb, op, loc):
        return _poison(loc)
    if ta.is_point and tb.is_point and _adj_clash(ta, tb, op, loc):
        return _poison(loc)
    report(Diagnostic("W0214", f"cannot use `{sym}` on `{ta.name}` and `{tb.name}`: the result depends on the unknown "
                      "offset", loc, f"left is {ta.name}, right is {tb.name}",
                      ["a back-adjusted price can only be subtracted from another, shifted by a price and compared with "
                       "another; take a difference first, e.g. `p - lag(p, 1)`"]))
    return _poison(loc)


def _unit_hint(a: Type, b: Type, compare: bool = False) -> list[str]:
    names = {a.name, b.name}
    if compare:
        return ["comparing different units is usually the wrong column; compare like with like, "
                "or normalise both sides to ratios (e.g. `vol / rolling_mean(vol, n) > 1.5`)"]
    if names == {"price", "volume"}:
        return ["multiply them to get notional (`price * volume`), or divide for price per unit volume"]
    if names == {"price", "ratio"}:
        return ["to apply a return to a price write `close * (1 + r)`; to compare, use `close / ref - 1`"]
    if "price^2" in names and "price" in names:
        return ["`rolling_var` is in price²; did you mean `rolling_std` (in price)?"]
    return ["convert one side so both have the same unit (divide by a reference to get a ratio)"]


def _tick_size_error(ty, loc, label: str) -> Diagnostic | None:
    """W0210 if ``ty`` is a ticked price whose tick the engines cannot represent, else None."""
    if not isinstance(ty, Type) or ty.tick is None or tick_fits(ty.tick):
        return None
    return Diagnostic("W0210", f"tick size `{tick_text(ty.tick)}` is out of range for fixed-point prices", loc, label,
                      [f"a tick is a fraction p/q in lowest terms with p and q at most 2^53 ({MAX_TICK_PART}), "
                       "e.g. 0.01, 5 or 1/3",
                       "for a finer or coarser grid, use plain `Price` (floating point)"])


def _tick_mismatch(a: Type, b: Type, loc, action: str) -> Diagnostic:
    coarse, fine = max(a.tick, b.tick), min(a.tick, b.tick)
    target = tick_text(fine)
    if (coarse / fine).denominator == 1:
        hint = f"convert the coarser side explicitly: `retick(x, {target})` is exact"
    else:
        hint = f'convert one side explicitly: `retick(x, {target}, rounding="nearest")`'
    return Diagnostic("W0208", f"cannot {action} `{a.name}` and `{b.name}`", loc,
                      f"one is {a.name}, the other is {b.name}", [hint])


def _as_float(x: Expr, loc=None) -> Expr:
    if x.ty.tick is None:
        return x
    tick = x.ty.tick
    return Expr("t2p", (x,), (tick.numerator, tick.denominator), Price, loc or x.loc)


def as_float(x) -> Expr:
    """Convert a ticked price to an ordinary floating price."""
    loc = caller_loc()
    x = _need_series(x, "as_float", loc, allow_time=True)
    return _poison(loc) if x is None else _as_float(x, loc)


def retick(x, tick, rounding=None) -> Expr:
    """Change the tick size. Non-exact conversions require rounding="nearest"."""
    loc = caller_loc()
    x = _need_series(x, "retick", loc)
    if x is None:
        return _poison(loc)
    if x.ty.adjusted:
        report(adjusted_misplaced("`retick`", x.ty, loc, "an adjusted price is on no grid"))
        return _poison(loc)
    if x.ty != Price and x.ty.tick is None:
        report(Diagnostic("W0208", "`retick` needs a price series", loc, f"this is {x.ty.name}",
                          ["pass a `Price` or a `Price(tick=...)` series"]))
        return _poison(loc)
    try:
        ty = Price(tick=tick)
    except (TypeError, ValueError) as exc:
        report(Diagnostic("W0208", str(exc), loc, f"tick={tick!r}", ["use a positive number such as 0.01"]))
        return _poison(loc)
    if (err := _tick_size_error(ty, loc, f"tick={tick!r}")) is not None:
        report(err)
        return _poison(loc)
    target = ty.tick
    source = x.ty.tick
    if rounding is not None and (not isinstance(rounding, str) or rounding != "nearest"):
        report(Diagnostic("W0208", "unsupported `retick` rounding mode", loc, f"rounding={rounding!r}",
                          ['use `rounding="nearest"` (ties round up)']))
        return _poison(loc)
    if source == target:
        return x
    if source is not None:
        scale = source / target
        if scale.denominator == 1:
            return Expr("imul", (x,), (scale.numerator,), ty, loc)
    if rounding is None:
        report(Diagnostic("W0208", f"`retick` cannot convert `{x.ty.name}` to `{ty.name}` exactly", loc,
                          "conversion may be off-grid", ['pass `rounding="nearest"` to round explicitly']))
        return _poison(loc)
    params = (target.numerator, target.denominator, NEAREST_TIES_UP)
    if source is not None:
        params += (source.numerator, source.denominator)
    return Expr("p2t", (x,), params, ty, loc)


def _category_binary(op: str, a, b, loc) -> Expr:
    """`==` / `!=` between categories, or a category and a whole-number code; anything else is W0209."""
    sym = _SYMBOL.get(op, op)
    ordinal = next((v.ty.ordinal for v in (a, b) if isinstance(v, Expr) and v.ty.ordinal is not None), None)
    if ordinal is not None:
        out = _bucket_binary(op, a, b, ordinal, loc)
        if out is not None:
            return out
    if op not in ("eq", "ne"):
        report(_category_misuse(loc, f"with `{sym}`", "a category is a group code, not a number"))
        return _poison(loc)
    sides = []
    for v in (a, b):
        if isinstance(v, Expr):
            if v.ty.is_error:
                return _poison(loc)
            if not v.ty.is_category:
                report(Diagnostic("W0209", f"cannot compare a `Category` with `{v.ty.name}`", loc,
                                  f"one side is {v.ty.name}",
                                  ["compare a category with another category or a whole-number code, "
                                   "e.g. `sector == 3`"]))
                return _poison(loc)
            sides.append(v)
        elif _is_number(v) and (math.isnan(v) or float(v).is_integer()):
            sides.append(Expr("const", (), (float(v),), Category, loc))
        else:
            report(Diagnostic("W0209", f"a `Category` code must be a whole number, found `{v!r}`", loc,
                              "not a category code", ["categories are integer codes, e.g. `sector == 3`"]))
            return _poison(loc)
    return Expr(op, tuple(sides), (), Bool, loc)


def _bucket_binary(op: str, a, b, k: int, loc) -> Expr | None:
    """A bucket with a constant, or in arithmetic or an ordering (design 0024, §3.3): W0228 unless it is compared
    with a whole constant from 1 to k. None for ``==`` / ``!=`` between two series, a `Category`'s own rule."""
    sym = _SYMBOL.get(op, op)
    for v in (a, b):
        if isinstance(v, Expr) and v.ty.is_error:
            return _poison(loc)
    if op not in _COMPARE:
        report(_bucket_misuse(loc, f"cannot use a bucket with `{sym}`", "arithmetic on a label", k))
        return _poison(loc)
    other = b if isinstance(a, Expr) else a
    if isinstance(other, Expr):
        if op in ("eq", "ne"):
            return None
        report(_bucket_misuse(loc, f"a bucket can only be ordered (`{sym}`) against a whole number, not a series",
                              "ordered against a series", k))
        return _poison(loc)
    if not _is_number(other) or not (1 <= other <= k and float(other).is_integer()):
        report(_bucket_misuse(loc, f"a bucket of {k} is a whole number from 1 to {k}, never `{other!r}`",
                              f"compared with {other!r}", k))
        return _poison(loc)
    sides = [v if isinstance(v, Expr) else Expr("const", (), (float(v),), Category, loc) for v in (a, b)]
    return Expr(op, tuple(sides), (), Bool, loc)


def _binary(op: str, a, b, loc) -> Expr:
    if (isinstance(a, Expr) and a.ty.is_category) or (isinstance(b, Expr) and b.ty.is_category):
        return _category_binary(op, a, b, loc)
    is_cmp = op in _COMPARE
    multiplier = None
    if op == "mul":
        literal = b if isinstance(a, Expr) else a
        if isinstance(literal, numbers.Integral) and not isinstance(literal, bool):
            multiplier = int(literal)
    a, b = _lift_pair(a, b, loc, literal_adopts_unit=op in _ADDITIVE or is_cmp or op in _SAME_UNIT, op=op)
    if a is None or b is None or a.ty.is_error or b.ty.is_error:
        return _poison(loc)
    sym = _SYMBOL.get(op, op)
    if a.ty.is_time or b.ty.is_time:
        return _time_binary(op, a, b, loc)
    if a.ty.is_bool or b.ty.is_bool:
        side = "left" if a.ty.is_bool else "right"
        report(Diagnostic("W0302", f"cannot use a boolean series with `{sym}`", loc,
                          f"{side} side is a condition (bool)",
                          ["use `where(cond, a, b)` to pick values, or `where(cond, 1.0, 0.0)` for a 0/1 series"]))
        return _poison(loc)
    if a.ty.is_point or b.ty.is_point:
        return _point_binary(op, _as_float(a, loc), _as_float(b, loc), loc)
    if a.ty.tick is not None or b.ty.tick is not None:
        a, b, tick_op = _tick_operands(op, a, b, multiplier, loc)
        if tick_op is not None:
            return tick_op
    if (op in _ADDITIVE or op in _SAME_UNIT or is_cmp) and _adj_clash(a.ty, b.ty, op, loc):
        return _poison(loc)
    if op in _ADDITIVE or op in _SAME_UNIT:
        if a.ty != b.ty:
            verb = {"add": "add", "sub": "subtract", "min2": "take the minimum of", "max2": "take the maximum of",
                    "mod": "take the remainder of"}[op]
            report(Diagnostic("W0201", f"cannot {verb} `{a.ty.name}` and `{b.ty.name}`", loc,
                              f"left is {a.ty.name}, right is {b.ty.name}", _unit_hint(a.ty, b.ty)))
            return _poison(loc)
        return Expr(op, (a, b), (), a.ty, loc)
    if is_cmp:
        if a.ty != b.ty:
            report(Diagnostic("W0202", f"cannot compare `{a.ty.name}` with `{b.ty.name}`", loc,
                              f"left is {a.ty.name}, right is {b.ty.name}", _unit_hint(a.ty, b.ty, compare=True)))
            return _poison(loc)
        return Expr(op, (a, b), (), Bool, loc)
    ty = a.ty * b.ty if op == "mul" else a.ty / b.ty
    if _adj_factor(ty, op, a.ty, b.ty, loc):
        return _poison(loc)
    return Expr(op, (a, b), (), ty, loc)


def _tick_operands(op, a, b, multiplier, loc):
    same_unit = op in _ADDITIVE or op in _COMPARE or op in _SAME_UNIT
    ta, tb = a.ty, b.ty
    if ta.tick is not None and tb.tick is not None and ta != tb:
        action = {"add": "add", "sub": "subtract", "min2": "take the minimum of", "max2": "take the maximum of",
                  "mod": "take the remainder of", "mul": "multiply", "div": "divide"}.get(op, "compare")
        report(_tick_mismatch(ta, tb, loc, action))
        return a, b, _poison(loc)
    if same_unit and ta == tb:
        if op in _ADDITIVE:
            return a, b, Expr("i" + op, (a, b), (), ta, loc)
        return a, b, None
    if op == "mul" and multiplier is not None:
        fixed = a if ta.tick is not None else b
        return a, b, Expr("imul", (fixed,), (multiplier,), fixed.ty, loc)
    return _as_float(a), _as_float(b), None


def _logic(op: str, a, b, loc) -> Expr:
    if isinstance(a, bool) or isinstance(b, bool):
        a = _const(a, Bool, loc) if isinstance(a, bool) else a
        b = _const(b, Bool, loc) if isinstance(b, bool) else b
    for side, v in (("left", a), ("right", b)):
        if not isinstance(v, Expr):
            if v is not None:
                _const(v, Bool, loc)  # reports W0303 for odd types
            report(Diagnostic("W0302", f"`{_SYMBOL[op]}` needs two conditions", loc,
                              f"{side} side is not a condition", ["compare first, e.g. `(x > 0) & (y < 1)`"]))
            return _poison(loc)
    if a.ty.is_error or b.ty.is_error:
        return _poison(loc)
    for side, v in (("left", a), ("right", b)):
        if not v.ty.is_bool:
            report(Diagnostic("W0302", f"`{_SYMBOL[op]}` needs boolean series, found {v.ty.name}", loc,
                              f"{side} side is {v.ty.name}",
                              ["compare first, e.g. `(x > 0) & (y < 1)`; mind the parentheses: "
                               "`&` binds tighter than `>`"]))
            return _poison(loc)
    return Expr(op, (a, b), (), Bool, loc)


_POINT_OP = {"neg": "-", "pow": "**"}


def _need_series(x, fname, loc, allow_time=False) -> Expr | None:
    if isinstance(x, Expr) and x.ty.is_category:
        report(_category_misuse(loc, f"in `{fname}`", ty=x.ty))
        return None
    if isinstance(x, Expr):
        if x.ty.is_time and not allow_time:
            report(Diagnostic("W0205", f"`{fname}` cannot take a timestamp", loc, "this is a time",
                              ["use the elapsed time `t - lag(t, 1)` (a duration), or a calendar field "
                               "such as `hour(t, tz)`"]))
            return None
        if x.ty.is_point and not allow_time:
            # a timeframe's accessor may be `so_far.max`; `weir.ta` is built from these functions, which each check
            name = fname.rsplit(".", 1)[-1]
            if not fname.startswith("ta.") and name not in _POINT_KEEPS | _POINT_DROPS | _POINT_REPORTS:
                report(_point_misuse(f"`{_POINT_OP.get(fname, fname)}`", x.ty, loc))
                return None
        return None if x.ty.is_error else x
    if _is_number(x):
        return _const(x, Ratio, loc)
    _const(x, Ratio, loc)
    return None


def _unary_num(op: str, x, loc, keep_unit=False, need_ratio=False, out: Type | None = None) -> Expr:
    x = _need_series(x, op, loc)
    if x is None:
        return _poison(loc)
    if x.ty.is_bool:
        report(Diagnostic("W0302", f"`{op}` needs a numeric series, found a condition (bool)", loc, "bool",
                          ["use `where(cond, 1.0, 0.0)` to turn a condition into numbers"]))
        return _poison(loc)
    if need_ratio and not x.ty.is_ratio:
        hint = (f"try `{op}(x / lag(x, 1))` (a log return) or divide by a reference level first"
                if op == "log" else "divide by a reference level first to make a dimensionless ratio")
        report(Diagnostic("W0203", f"`{op}` needs a dimensionless ratio, found `{x.ty.name}`", loc,
                          f"input is {x.ty.name}", [hint]))
        return _poison(loc)
    ty = out if out is not None else (x.ty if keep_unit else Ratio)
    return Expr(op, (x if keep_unit else _as_float(x),), (), ty, loc)


def _pow(x, k, loc) -> Expr:
    x = _need_series(x, "pow", loc)
    if x is None:
        return _poison(loc)
    if not _is_number(k):
        report(Diagnostic("W0301", "the exponent must be a constant number", loc, "series exponent",
                          ["use `exp(k * log(x))` for a varying exponent on a ratio"]))
        return _poison(loc)
    k = float(k)
    if x.ty.is_bool:
        report(Diagnostic("W0302", "cannot raise a condition (bool) to a power", loc, "bool", []))
        return _poison(loc)
    x = _as_float(x)
    if k == 2.0:  # x*x is exact and cheaper than pow
        return Expr("mul", (x, x), (), x.ty.pow(2), loc)
    if k == 0.5:
        return Expr("sqrt", (x,), (), x.ty.pow(0.5), loc)
    return Expr("pow", (x,), (k,), x.ty.pow(k), loc)


def _window(n, fname: str, loc, minimum: int = 1, what: str = "window") -> int | None:
    if isinstance(n, Expr):
        report(Diagnostic("W0301", f"`{fname}` {what} must be a constant, not a series", loc,
                          f"variable {what}",
                          ["windows are fixed at compile time so live state has a fixed size"]))
        return None
    counts = "instruments" if fname.startswith("cs_") else "ticks"
    whole = None if isinstance(n, bool) or not _is_number(n) else _whole_value(n)
    too_large = (n if isinstance(n, numbers.Integral) and not isinstance(n, bool) else whole or 0) >= MAX_WINDOW
    if not too_large and (isinstance(n, bool) or not isinstance(n, numbers.Integral)):
        hint = [f"write `{whole}` instead of `{_short(n)}`" if whole is not None else
                f"the {what} counts {counts}, so it must be a whole number"]
        report(Diagnostic("W0301", f"`{fname}` {what} must be a whole number, found `{_short(n)}`", loc,
                          f"{what} = {_short(n)}", hint))
        return None
    if too_large:  # the engines' bound: the Rust parser refuses it, the Python engine can't hold it
        report(Diagnostic("W0301", f"`{fname}` {what} is too large: {_short(n)}", loc, f"{what} = {_short(n)}",
                          [f"a {what} counts {counts}: {WINDOW_RULE}"]))
        return None
    n = int(n)
    if n < minimum:
        extra = " (sample std/var need at least 2 points)" if minimum == 2 else ""
        report(Diagnostic("W0301", f"`{fname}` {what} must be at least {minimum}{extra}, found {_short(n)}", loc,
                          f"{what} = {_short(n)}", [f"use a {what} of {minimum} or more"]))
        return None
    return n


def _fold(e: Expr):
    """The value of a constant expression (e.g. `minutes(5) * 2`), else None."""
    from . import engine_py
    if e.op == "const":
        return e.params[0]
    if e.op not in engine_py.UNARY and e.op not in engine_py.BINARY and e.op not in ("where", "pow"):
        return None
    vals = [_fold(a) for a in e.args]
    if any(v is None for v in vals):
        return None
    return engine_py._node_fn(e.op, e.params)(*vals)


def _duration_us(w, fname: str, loc, what: str = "window", *, zero: bool = False) -> float | None:
    """A duration as whole microseconds (a float), or None after reporting why not (W0301)."""
    try:
        return float(durations.parse(w, zero=zero))
    except durations.DurationError as e:
        if e.kind == "form":
            message, label = f"{w!r} is not a duration", f"{what} = {w!r}"
        elif e.kind == "type" and isinstance(w, Expr):
            series = w.ty == Duration
            message = "must be a constant, not a series" if series else f"must be a duration, found `{w.ty.name}`"
            label = f"variable {what}" if series else f"{what} is {w.ty.name}"
        elif e.kind == "type":
            message, label = f"must be a duration, found {w!r}", f"{what} = {w!r}"
        else:
            found = "" if e.us is None else f", found {float(e.us):g} us"
            least = f"must be a whole number of microseconds, at least {0 if zero else 1}"
            message = ("is too long" if e.kind == "long" else least) + found
            label = f"{what} = {w!r}"
        report(Diagnostic("W0301", f"`{fname}` {what} {message}", loc, label, [e.hint]))
        return None


def _time_input(t, fname: str, loc):
    """The timestamp a time window reads: ``t=`` if given, else the signal's only `Time` input."""
    if t is None:
        found = _TIME_INPUTS[-1] if _TIME_INPUTS else []
        if len(found) == 1:
            return found[0]
        if not found:
            report(Diagnostic("W0207", f"`{fname}` with a time window needs a timestamp input", loc,
                              "no `Time` input in this signal",
                              ["add an input `t: Time` (a DataFrame's DatetimeIndex fills it) and the window "
                               "reads it; for a window that counts ticks, give a whole number instead"]))
        else:
            report(Diagnostic("W0207", f"`{fname}` has a time window, but the signal has {len(found)} `Time` inputs",
                              loc, "which timestamp?", [f"pass the one to use: `{fname}(..., t=t)`"]))
        return None
    if isinstance(t, Expr) and t.ty.is_error:
        return None
    if not isinstance(t, Expr) or not t.ty.is_time or t.op != "input":
        what = ("a timestamp computed from the input" if isinstance(t, Expr) and t.ty.is_time
                else f"a {t.ty.name} series" if isinstance(t, Expr) else f"a `{type(t).__name__}`")
        report(Diagnostic("W0207", f"`t=` of `{fname}` must be the timestamp input itself, not {what}", loc,
                          "`t=` here", ["pass the signal's `Time` input, e.g. `t=t`"]))
        return None
    return t


def _lookahead_lag(loc, k: int) -> Diagnostic:
    return Diagnostic(
        "W0101", "lookahead bias: this reads data from the future", loc,
        f"value from {k} tick{'s' if k != 1 else ''} in the future",
        [f"use a positive lag for past data, e.g. `lag(x, {k})`",
         "to judge a signal against future returns, do it outside the signal: "
         "`weir.research.forward_returns(prices, k)`"])


def _reads_only_the_clock(x) -> bool:
    """True if ``x`` is built from the timestamp input and calendar fields only
    (and constants): a date, a weekday, a time of day."""
    clock, stack, seen = False, [x], set()
    while stack:
        e = stack.pop()
        if not isinstance(e, Expr) or id(e) in seen:
            continue
        seen.add(id(e))
        if e.op == "cal" or (e.op == "input" and e.ty.is_time):
            clock = True
        elif e.op in ("input", "state"):
            return False
        else:
            stack.extend(e.args)
    return clock


def _lookahead(x, loc, k: int) -> Diagnostic:
    """W0105 when the future value is the clock's (the next row's date or time), else W0101."""
    if isinstance(x, Expr) and not x.ty.is_error and _reads_only_the_clock(x):
        return Diagnostic(
            "W0105", "lookahead bias: this reads the next row's timestamp", loc,
            f"the date or time {k} row{'s' if k != 1 else ''} ahead",
            ["whether the next row starts a new day is only known once it arrives (live, it never has yet)",
             'ask the clock instead: `session_close(t, "16:00", tz, bar="1h")` is true on the bar that ends '
             "at the session close",
             'for the first bar of a session: `session_open(t, "09:30", tz)`'])
    return _lookahead_lag(loc, k)


def _lookahead_bfill(loc) -> Diagnostic:
    return Diagnostic("W0103", "lookahead bias: back-fill copies future values into the past", loc,
                      "back-fill", ["use `ffill(x)` (carry the last known value forward) or `fillna(x, value)`"])


def _full_sample(x: Expr, name: str, alt: str) -> Expr:
    loc = caller_loc()
    if x.ty.is_error:  # what made it has been reported
        return _poison(loc)
    report(Diagnostic("W0102", f"lookahead bias: `.{name}()` summarises the whole history, including the future",
                      loc, "full-sample statistic",
                      [f"use a causal version: `{alt}`"]))
    return _poison(loc)


def _lag(x, k, loc, fname) -> Expr:
    if isinstance(k, numbers.Integral) and not isinstance(k, bool) and k < 0 and isinstance(x, Expr) \
            and not x.ty.is_error and _reads_only_the_clock(x):
        report(_lookahead(x, loc, -int(k)))
        return _poison(loc)
    x = _need_series(x, fname, loc, allow_time=fname == "lag")
    if x is None:
        return _poison(loc)
    if isinstance(k, numbers.Integral) and not isinstance(k, bool) and k < 0:
        report(_lookahead_lag(loc, -int(k)))
        return _poison(loc)
    k = _window(k, fname, loc, minimum=1, what="lag")
    if k is None:
        return _poison(loc)
    return Expr("lag", (x,), (k,), x.ty, loc)


def _rolling_type(op, ty: Type) -> Type:
    return _spread(ty).pow(2) if op == "rvar" else _spread(ty) if op == "rstd" else ty


def _rolling(op, x, n, loc, t=None, fname=None) -> Expr:
    fname = fname or {"rsum": "rolling_sum", "rmean": "rolling_mean", "rvar": "rolling_var", "rstd": "rolling_std",
                      "rmin": "rolling_min", "rmax": "rolling_max"}[op]
    x = _need_series(x, fname, loc)
    if _is_duration(n):  # a time window: (t - w, t], like pandas' rolling("5min")
        w = _duration_us(n, fname, loc)
        ts = _time_input(t, fname, loc)
        if x is None or w is None or ts is None:
            return _poison(loc)
        if x.ty.is_bool:
            report(Diagnostic("W0302", f"`{fname}` needs a numeric series, found a condition (bool)", loc, "bool",
                              ["use `where(cond, 1.0, 0.0)` to count how often a condition held"]))
            return _poison(loc)
        if op not in ("rmin", "rmax"):
            x = _as_float(x)
        return Expr("t" + op, (x, ts), (w,), _rolling_type(op, x.ty), loc)
    if t is not None:
        report(Diagnostic("W0207", f"`t=` only applies to time windows, but this `{fname}` counts ticks", loc,
                          "`t=` given", [f"write a duration for a time window, e.g. `{fname}(x, \"5min\", t=t)`, "
                                         "or drop `t=`"]))
        return _poison(loc)
    n = _window(n, fname, loc, minimum=2 if op in ("rvar", "rstd") else 1)
    if x is None or n is None:
        return _poison(loc)
    if x.ty.is_bool:
        report(Diagnostic("W0302", f"`{fname}` needs a numeric series, found a condition (bool)", loc, "bool",
                          ["use `where(cond, 1.0, 0.0)` to count how often a condition held"]))
        return _poison(loc)
    if x.ty.tick is not None:
        if op == "rsum":
            op = "irsum"
        elif op not in ("rmin", "rmax"):
            x = _as_float(x)
    return Expr(op, (x,), (n,), _rolling_type(op, x.ty), loc)


def _where(cond, a, b, loc) -> Expr:
    if isinstance(cond, bool):
        cond = _const(cond, Bool, loc)
    if not isinstance(cond, Expr):
        report(Diagnostic("W0302", "the condition of `where` must be a boolean series", loc,
                          "not a condition", ["compare first, e.g. `where(x > 0, a, b)`"]))
        return _poison(loc)
    if cond.ty.is_error:
        return _poison(loc)
    if not cond.ty.is_bool:
        report(Diagnostic("W0302", f"the condition of `where` must be boolean, found {cond.ty.name}", loc,
                          f"condition is {cond.ty.name}", ["compare first, e.g. `where(x > 0, a, b)`"]))
        return _poison(loc)
    if any(isinstance(v, Expr) and v.ty.is_category for v in (a, b)):
        ty = next(v.ty for v in (a, b) if isinstance(v, Expr) and v.ty.is_category)
        report(_category_misuse(loc, "as a branch of `where`", ty=ty))
        return _poison(loc)
    a, b = _lift_pair(a, b, loc, literal_adopts_unit=True, op="where")
    if a is None or b is None or a.ty.is_error or b.ty.is_error:
        return _poison(loc)
    if a.ty.tick is not None and b.ty.tick is not None and a.ty != b.ty:
        report(_tick_mismatch(a.ty, b.ty, loc, "choose between"))
        return _poison(loc)
    if a.ty != b.ty and (a.ty == Price or b.ty == Price or (
            (a.ty.tick is not None or b.ty.tick is not None) and (a.ty.adjusted or b.ty.adjusted))):
        a, b = _as_float(a), _as_float(b)
    if _adj_clash(a.ty, b.ty, "where", loc):
        return _poison(loc)
    if a.ty != b.ty:
        report(Diagnostic("W0201", f"`where` branches have different units: `{a.ty.name}` and `{b.ty.name}`", loc,
                          f"then-branch is {a.ty.name}, else-branch is {b.ty.name}", _unit_hint(a.ty, b.ty)))
        return _poison(loc)
    return Expr("where", (cond, a, b), (), a.ty, loc)


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------
@_takes_on
def lag(x, k: int = 1) -> Expr:
    """Value of ``x`` from ``k`` ticks ago (NaN for the first ``k`` ticks)."""
    return _lag(x, k, caller_loc(), "lag")


def lead(x, k: int = 1) -> Expr:
    """Value of ``x`` from ``k`` ticks ahead: lookahead by definition, so an error (W0101) in every signal, strategy
    and portfolio.

    Only a training set (``@weir.training_set``, design 0030) may look ahead, for its labels: there ``lead(x, k)``,
    with ``k`` a positive whole number, is a label known ``k`` rows later, which no feature can read (W0108)."""
    loc = caller_loc()
    if _TRAINING and _TRAINING[-1] is not None:
        from . import labels
        return labels.lead_label(x, k, loc)
    diag = _lookahead(x, loc, int(k) if isinstance(k, numbers.Integral) else 1)
    diag.help.append("to train on future values, make them labels in a `@weir.training_set`")
    report(diag)
    return _poison(loc)


@_takes_on
def diff(x, k: int = 1) -> Expr:
    loc = caller_loc()
    return _binary("sub", x, _lag(x, k, loc, "diff"), loc)


@_takes_on
def pct_change(x, k: int = 1) -> Expr:
    """Simple return over ``k`` ticks: ``x / lag(x, k) - 1`` (a ratio)."""
    loc = caller_loc()
    return _binary("sub", _binary("div", x, _lag(x, k, loc, "pct_change"), loc), 1.0, loc)


@_takes_on
def log_return(x, k: int = 1) -> Expr:
    loc = caller_loc()
    return _unary_num("log", _binary("div", x, _lag(x, k, loc, "log_return"), loc), loc, need_ratio=True)


@_takes_on
def rolling_sum(x, n, t=None) -> Expr:
    return _rolling("rsum", x, n, caller_loc(), t)


@_takes_on
def rolling_mean(x, n, t=None) -> Expr:
    return _rolling("rmean", x, n, caller_loc(), t)


@_takes_on
def rolling_var(x, n, t=None) -> Expr:
    """Sample variance (ddof=1) over the last ``n`` ticks, in unit².

    Every rolling function also takes a time window, a duration such as
    ``"5min"`` or ``minutes(5)``: it then covers the ticks in ``(t - 5min, t]``
    and skips NaNs, like pandas' ``rolling("5min")``. The timestamps are the
    signal's ``Time`` input, or ``t=`` if it has several."""
    return _rolling("rvar", x, n, caller_loc(), t)


@_takes_on
def rolling_std(x, n, t=None) -> Expr:
    """Sample standard deviation (ddof=1) over the last ``n`` ticks, or a time window."""
    return _rolling("rstd", x, n, caller_loc(), t)


@_takes_on
def rolling_min(x, n, t=None) -> Expr:
    return _rolling("rmin", x, n, caller_loc(), t)


@_takes_on
def rolling_max(x, n, t=None) -> Expr:
    return _rolling("rmax", x, n, caller_loc(), t)


def _need_condition(cond, fname, loc) -> Expr | None:
    """A boolean series argument (a `True`/`False` literal becomes a constant), else None after a W0302."""
    if isinstance(cond, bool):
        return _const(cond, Bool, loc)
    if isinstance(cond, Expr) and cond.ty.is_error:
        return None
    if not isinstance(cond, Expr) or not cond.ty.is_bool:
        what = cond.ty.name if isinstance(cond, Expr) else ("a number" if _is_number(cond) else type(cond).__name__)
        example = {"rolling_count": "close > open, 20", "either": "close > open, rsi < 30",
                   "both": "close > open, rsi < 30", "valuewhen": "close > open, close"}.get(fname, "close > open")
        report(Diagnostic("W0302", f"`{fname}` needs a condition (bool), found {what}", loc,
                          f"this is {what}", [f"compare first, e.g. `{fname}({example})`"]))
        return None
    return cond


@_takes_on
def bars_since(cond) -> Expr:
    """Ticks since ``cond`` was last true: 0 on a tick where it holds, 1 on the next, and so on.

    * NaN until ``cond`` has been true once (the warm-up, as for other kernels).
    * NaN on a tick where ``cond`` is NaN. That tick still counts as a tick that
      passed without ``cond`` being true, so ``[True, NaN, False]`` gives
      ``[0, NaN, 2]``.
    """
    loc = caller_loc()
    cond = _need_condition(cond, "bars_since", loc)
    if cond is None:
        return _poison(loc)
    return Expr("barssince", (cond,), (), Ratio, loc)


@_takes_on
def rolling_count(cond, n) -> Expr:
    """How many of the last ``n`` ticks had ``cond`` true (a ratio, 0..n).

    Same window rules as ``rolling_sum``: NaN until ``n`` ticks have been seen,
    and while a NaN ``cond`` is inside the window. Equal to
    ``rolling_sum(where(cond, 1.0, 0.0), n)``, computed exactly with integers."""
    loc = caller_loc()
    if _is_duration(n):
        report(Diagnostic("W0301", "`rolling_count` window counts ticks; time windows are not supported", loc,
                          f"window = {n!r}", ["give a whole number of ticks, e.g. `rolling_count(cond, 20)`"]))
        return _poison(loc)
    n = _window(n, "rolling_count", loc)
    cond = _need_condition(cond, "rolling_count", loc)
    if cond is None or n is None:
        return _poison(loc)
    return Expr("rcount", (cond,), (n,), Ratio, loc)


@_takes_on
def highest(x, n, t=None) -> Expr:
    """Pine's name for ``rolling_max``: the same node and the same results, a time window included.

    It is NaN while a NaN is inside the window, as every Weir window is; Pine's
    ``ta.highest`` may skip ``na`` values instead."""
    return _rolling("rmax", x, n, caller_loc(), t, "highest")


@_takes_on
def lowest(x, n, t=None) -> Expr:
    """Pine's name for ``rolling_min``: the same node and the same results (see ``highest``)."""
    return _rolling("rmin", x, n, caller_loc(), t, "lowest")


def _bool_const(v: float, loc) -> Expr:
    return Expr("const", (), (v,), Bool, loc)


def _either2(a: Expr, b: Expr, loc) -> Expr:
    """Kleene's or: true if either is true, false if both are false, else NaN (design 0040, §3.1)."""
    true = _bool_const(1.0, loc)
    return _where(Expr("isnan", (a,), (), Bool, loc), _where(b, true, _bool_const(math.nan, loc), loc),
                  _where(a, true, b, loc), loc)


def _both2(a: Expr, b: Expr, loc) -> Expr:
    """Kleene's and: false if either is false, true if both are true, else NaN (design 0040, §3.1)."""
    false = _bool_const(0.0, loc)
    return _where(Expr("isnan", (a,), (), Bool, loc), _where(b, _bool_const(math.nan, loc), false, loc),
                  _where(a, b, false, loc), loc)


def _kleene(combine, fname: str, conds: tuple, loc) -> Expr:
    if len(conds) < 2:
        report(Diagnostic("W0302", f"`{fname}` needs two or more conditions, found {len(conds)}", loc,
                          f"{len(conds)} condition{'' if len(conds) == 1 else 's'}",
                          [f"e.g. `{fname}(close > open, rsi < 30)`"]))
        return _poison(loc)
    checked = [_need_condition(c, fname, loc) for c in conds]
    if any(c is None for c in checked):
        return _poison(loc)
    return functools.reduce(lambda a, b: combine(a, b, loc), checked)


def either(*conds) -> Expr:
    """True if any condition is true, false if all are false, NaN otherwise (Kleene's logic).

    Unlike ``a | b``, which is NaN whenever a side is NaN, ``either(a, b)`` is true as
    soon as one side is true, so a condition still warming up can't hide another
    that already holds. pandas' nullable booleans follow the same rule."""
    return _kleene(_either2, "either", conds, caller_loc())


def both(*conds) -> Expr:
    """False if any condition is false, true if all are true, NaN otherwise (Kleene's logic).

    Unlike ``a & b``, which is NaN whenever a side is NaN, ``both(a, b)`` is false as
    soon as one side is false."""
    return _kleene(_both2, "both", conds, caller_loc())


def _cross(now: str, before: str, a, b, fname: str, loc) -> Expr:
    crossed = _binary(now, a, b, loc)
    if crossed.ty.is_error:
        return crossed
    prev = [_lag(v, 1, loc, fname) if isinstance(v, Expr) else v for v in (a, b)]
    was = _binary(before, prev[0], prev[1], loc)
    return was if was.ty.is_error else _both2(crossed, was, loc)


@_takes_on
def crossover(a, b) -> Expr:
    """True on the bar where ``a`` goes above ``b``: ``a > b`` now and ``a <= b`` on the previous bar (Pine's rule).

    Equality on this bar is never a cross; a touch followed by a move above is.
    The two parts combine as ``both``: NaN only while the answer could be true
    (Pine gives false there), false as soon as either part is false. ``b`` may
    be a number."""
    return _cross("gt", "le", a, b, "crossover", caller_loc())


@_takes_on
def crossunder(a, b) -> Expr:
    """True on the bar where ``a`` goes below ``b``: ``a < b`` now and ``a >= b`` on the previous bar.

    The mirror of ``crossover``, with the same NaN rule."""
    return _cross("lt", "ge", a, b, "crossunder", caller_loc())


@_takes_on
def zscore(x, n, t=None) -> Expr:
    """``(x - rolling_mean(x, n)) / rolling_std(x, n)``, a dimensionless ratio. ``n`` may be a time window.

    NaN on a window of equal values (0 / 0)."""
    loc = caller_loc()
    return _binary("div", _binary("sub", x, _rolling("rmean", x, n, loc, t), loc), _rolling("rstd", x, n, loc, t),
                   loc)


@_takes_on
def ema(x, span=None, *, halflife=None, t=None) -> Expr:
    """Exponential moving average.

    * ``ema(x, span)``: ``alpha = 2 / (span + 1)`` per tick (pandas ``ewm(span=span, adjust=False)``).
    * ``ema(x, halflife="30s")``: weights halve every 30 seconds of elapsed time,
      exactly pandas' ``ewm(halflife="30s", times=t).mean()``. NaN values are skipped
      (the average carries on), as in pandas. Reads the signal's ``Time`` input, or ``t=``.
    """
    loc = caller_loc()
    x = _need_series(x, "ema", loc)
    if halflife is not None:
        if span is not None:
            report(Diagnostic("W0301", "`ema` takes a span or a half-life, not both", loc, "span and halflife",
                              ["drop one of them"]))
            return _poison(loc)
        if not _is_duration(halflife):
            report(Diagnostic("W0301", f"`ema` half-life must be a duration, found `{halflife!r}`", loc,
                              f"halflife = {halflife!r}",
                              ['write e.g. `halflife="30s"` or `halflife=minutes(5)`; '
                               "for a decay per tick, use `ema(x, span)`"]))
            return _poison(loc)
        h = _duration_us(halflife, "ema", loc, what="half-life")
        ts = _time_input(t, "ema", loc)
        if x is None or h is None or ts is None:
            return _poison(loc)
        if x.ty.is_bool:
            report(Diagnostic("W0302", "`ema` needs a numeric series, found a condition (bool)", loc, "bool", []))
            return _poison(loc)
        x = _as_float(x)
        return Expr("tema", (x, ts), (h,), x.ty, loc)
    if span is None:
        report(Diagnostic("W0301", "`ema` needs a span or a half-life", loc, "no span",
                          ["e.g. `ema(x, 20)` or `ema(x, halflife=\"30s\")`"]))
        return _poison(loc)
    if _is_duration(span):
        report(Diagnostic("W0301", "`ema` span counts ticks; a duration goes in `halflife=`", loc,
                          f"span = {span!r}", [f"write `ema(x, halflife={span!r})`" if isinstance(span, str)
                                               else "write `ema(x, halflife=...)`"]))
        return _poison(loc)
    if t is not None:
        report(Diagnostic("W0207", "`t=` only applies to `ema(x, halflife=...)`", loc, "`t=` given",
                          ["drop `t=`, or give a half-life"]))
        return _poison(loc)
    span = _window(span, "ema", loc, minimum=1, what="span")
    if x is None or span is None:
        return _poison(loc)
    if x.ty.is_bool:
        report(Diagnostic("W0302", "`ema` needs a numeric series, found a condition (bool)", loc, "bool", []))
        return _poison(loc)
    x = _as_float(x)
    return Expr("ema", (x,), (span,), x.ty, loc)


def _stateful_unary(op, fname, x, loc, out=None) -> Expr:
    x = _need_series(x, fname, loc, allow_time=op == "ffill")
    if x is None:
        return _poison(loc)
    if x.ty.is_bool:
        report(Diagnostic("W0302", f"`{fname}` needs a numeric series, found a condition (bool)", loc, "bool", []))
        return _poison(loc)
    if x.ty.tick is not None:
        if op == "cumsum":
            op = "icumsum"
        elif op in ("expmean", "expstd"):
            x = _as_float(x)
    return Expr(op, (x,), (), out if out is not None else _spread(x.ty) if op == "expstd" else x.ty, loc)


@_takes_on
def cumsum(x) -> Expr:
    return _stateful_unary("cumsum", "cumsum", x, caller_loc())


@_takes_on
def cummax(x) -> Expr:
    return _stateful_unary("cummax", "cummax", x, caller_loc())


@_takes_on
def cummin(x) -> Expr:
    return _stateful_unary("cummin", "cummin", x, caller_loc())


@_takes_on
def expanding_mean(x) -> Expr:
    """Mean of everything seen so far: the causal replacement for ``x.mean()``."""
    return _stateful_unary("expmean", "expanding_mean", x, caller_loc())


@_takes_on
def expanding_std(x) -> Expr:
    """Sample std of everything seen so far: the causal replacement for ``x.std()``."""
    return _stateful_unary("expstd", "expanding_std", x, caller_loc())


@_takes_on
def ffill(x) -> Expr:
    """Replace NaN with the last valid value (forward fill)."""
    return _stateful_unary("ffill", "ffill", x, caller_loc())


def bfill(x) -> Expr:
    loc = caller_loc()
    report(_lookahead_bfill(loc))
    return _poison(loc)


def isnan(x) -> Expr:
    loc = caller_loc()
    x = _need_series(x, "isnan", loc, allow_time=True)
    if x is None:
        return _poison(loc)
    return Expr("isnan", (x,), (), Bool, loc)


def fillna(x, value) -> Expr:
    loc = caller_loc()
    return _where(isnan(x), value, x, loc)


def where(cond, a, b=float("nan")) -> Expr:
    """``a`` where ``cond`` holds, else ``b`` (NaN while ``cond`` is NaN)."""
    return _where(cond, a, b, caller_loc())


def minimum(a, b) -> Expr:
    return _binary("min2", a, b, caller_loc())


def maximum(a, b) -> Expr:
    return _binary("max2", a, b, caller_loc())


def clip(x, lo, hi) -> Expr:
    loc = caller_loc()
    typed = [v.ty for v in (x, lo, hi) if isinstance(v, Expr)]
    if any(ty.is_error for ty in typed):
        return _poison(loc)
    fixed = [ty for ty in typed if ty.tick is not None]
    if fixed and any(ty != fixed[0] for ty in fixed[1:]):
        report(_tick_mismatch(min(fixed, key=lambda ty: ty.tick), max(fixed, key=lambda ty: ty.tick),
                              loc, "clip with mismatched ticks"))
        return _poison(loc)
    return _binary("min2", _binary("max2", x, lo, loc), hi, loc)


def log(x) -> Expr:
    return _unary_num("log", x, caller_loc(), need_ratio=True)


def exp(x) -> Expr:
    return _unary_num("exp", x, caller_loc(), need_ratio=True)


def sqrt(x) -> Expr:
    loc = caller_loc()
    x = _need_series(x, "sqrt", loc)
    if x is None:
        return _poison(loc)
    return _unary_num("sqrt", x, loc, out=x.ty.pow(0.5) if x.ty.is_num else None)


def sign(x) -> Expr:
    return _unary_num("sign", x, caller_loc(), out=Ratio)


def _priced_volume(price, volume, loc):
    """``volume`` (a series or a number) where ``price`` isn't NaN, else NaN: the volume that a VWAP's denominator
    counts, so that a bar without a price leaves out both its price and its volume."""
    if not (isinstance(price, Expr) and price.ty.is_num
            and (_is_number(volume) or isinstance(volume, Expr) and volume.ty.is_num)):
        return volume  # a price that is a number is never missing; the callers report anything else
    return _where(Expr("isnan", (price,), (), Bool, loc), float("nan"), volume, loc)


@_takes_on
def vwap(price, volume) -> Expr:
    """Cumulative volume-weighted average price, over the bars that have both a price and a volume.

    A bar where either is NaN counts for nothing. The result is NaN on it, and carries on past it."""
    loc = caller_loc()
    if isinstance(price, Expr) and price.ty.is_point:
        return _point_vwap("vwap", price, volume, lambda x: Expr("cumsum", (x,), (), x.ty, loc), loc)
    paid = _binary("mul", price, volume, loc)
    return _binary("div", _stateful_unary("cumsum", "vwap", paid, loc),
                   _stateful_unary("cumsum", "vwap", _priced_volume(price, volume, loc), loc), loc)


@_takes_on
def rolling_vwap(price, volume, n, t=None) -> Expr:
    """Volume-weighted average price over the last ``n`` ticks, or a time window.

    A count window is NaN while a price or a volume in it is NaN, as every count window is. In a time window, a bar
    where either is NaN counts for nothing, and on such a bar the result is the average of the window's other bars
    (NaN if none has both)."""
    loc = caller_loc()
    if isinstance(price, Expr) and price.ty.is_point:
        return _point_vwap("rolling_vwap", price, volume, lambda x: _rolling("rsum", x, n, loc, t), loc, not _is_duration(n))
    paid = _binary("mul", price, volume, loc)
    if _is_duration(n):
        volume = _priced_volume(price, volume, loc)
    return _binary("div", _rolling("rsum", paid, n, loc, t), _rolling("rsum", volume, n, loc, t), loc)


def _point_vwap(fname, p, volume, total, loc, per_row=False) -> Expr:
    """A volume-weighted average of a back-adjusted price: weights that sum to 1, so the average carries the same
    offset (design 0020, §4.6). The sums ``total`` makes are never seen on their own. ``per_row``: over a count of
    rows, which is NaN while a price is missing; any other leaves out the volume of a bar without a price."""
    v = _need_series(volume, fname, loc)
    if v is None:
        return _poison(loc)
    if not v.ty.is_num:
        report(Diagnostic("W0302", f"`{fname}` needs a numeric volume, found {v.ty.name}", loc, v.ty.name, []))
        return _poison(loc)
    v = _as_float(v, loc)
    top = total(Expr("mul", (p, v), (), Price * v.ty, loc))
    bottom = total(v if per_row else _where(Expr("isnan", (p,), (), Bool, loc), float("nan"), v, loc))  # _priced_volume
    if top.ty.is_error or bottom.ty.is_error:
        return _poison(loc)
    return Expr("div", (top, bottom), (), p.ty, loc)


# ---------------------------------------------------------------------------
# Rolling order statistics, co-moments and filters (design 0019)
# ---------------------------------------------------------------------------
# `rord` / `trord` params: kind, n (or the window in us), q, interpolation, rank
# method, ascending, pct. `rco` / `trco`: kind, n (or w), has_x; args (y, x)
# (x a constant NaN without `x=`), then the timestamp for `trco`. `rmdev`: n.
# `rwsum`: n, then the n weights, oldest first.
ORDER_MEDIAN, ORDER_QUANTILE, ORDER_RANK = 0, 1, 2
INTERPOLATIONS = ("linear", "lower", "higher", "nearest", "midpoint", "nearest_rank")
_SELECTING = {"lower", "higher", "nearest", "nearest_rank"}  # pick a window value: a ticked price keeps its tick
RANK_METHODS = ("average", "min", "max")
CO_COV, CO_CORR, CO_SLOPE, CO_INTERCEPT, CO_FITTED, CO_RESIDUAL, CO_R2 = range(7)
CO_KINDS = ("cov", "corr", "slope", "intercept", "fitted", "residual", "r2")
# The ops of design 0019: IR 14 (its phase 2 added the Rust kernels and the IR).
ROLLING_0019 = frozenset({"rord", "trord", "rco", "trco", "rmdev", "rwsum"})


def _numeric_input(x, fname, loc) -> Expr | None:
    """``x`` as a numeric series, else None after reporting why (a bool is W0302)."""
    x = _need_series(x, fname, loc)
    if x is not None and x.ty.is_bool:
        report(Diagnostic("W0302", f"`{fname}` needs a numeric series, found a condition (bool)", loc, "bool",
                          ["use `where(cond, 1.0, 0.0)` to turn a condition into numbers"]))
        return None
    return x


def _window_of(n, fname, loc, t, minimum: int):
    """A count window ``("n", n)`` or a time window ``("w", us, timestamp)``, else None after reporting why."""
    if _is_duration(n):
        w = _duration_us(n, fname, loc)
        ts = _time_input(t, fname, loc)
        return None if w is None or ts is None else ("w", w, ts)
    if t is not None:
        report(Diagnostic("W0207", f"`t=` only applies to time windows, but this `{fname}` counts ticks", loc,
                          "`t=` given", [f"write a duration for a time window, e.g. `{fname}(x, \"5min\", ...)`, "
                                         "or drop `t=`"]))
        return None
    n = _window(n, fname, loc, minimum=minimum)
    return None if n is None else ("n", n)


def _choice(value, options, fname, what, loc) -> int | None:
    """The index of ``value`` in ``options``, else None after a W0301 that lists them."""
    if isinstance(value, str) and value in options:
        return options.index(value)
    listed = ", ".join(f'"{o}"' for o in options)
    hints = [f"one of {listed}"]
    if what == "method" and value in ("first", "dense"):
        hints.append(f'`method="{value}"` is not supported: "first" depends on arrival order within ties, and '
                     '"dense" on a count of distinct values (design 0019, D4)')
    report(Diagnostic("W0301", f"unknown `{what}=` of `{fname}`: `{value!r}`", loc, f"{what}={value!r}", hints))
    return None


def _flag(value, fname, what, loc) -> bool | None:
    if isinstance(value, bool):
        return value
    report(Diagnostic("W0301", f"`{what}=` of `{fname}` must be True or False, found `{value!r}`", loc, f"{what}=", []))
    return None


def _quantile_q(q, fname, loc) -> float | None:
    if isinstance(q, Expr):
        op = "cs_quantile" if fname.startswith("cs_") else "rolling_quantile"
        report(Diagnostic("W0301", f"`q` of `{fname}` must be a constant, not a series", loc, "series q",
                          ["the quantile is fixed at compile time; for several quantiles, write one "
                           f"`{op}` each"]))
        return None
    if not _is_number(q) or not 0.0 <= float(q) <= 1.0:
        report(Diagnostic("W0301", f"`q` of `{fname}` must be a number from 0 to 1, found `{q!r}`", loc, f"q = {q!r}",
                          [f"e.g. `{'cs_quantile(x, 0.9)' if fname.startswith('cs_') else 'rolling_quantile(x, 50, 0.9)'}` "
                           "for the 90th percentile"]))
        return None
    return float(q)


def _order(fname, kind, x, n, loc, t=None, q=0.5, interpolation="linear", method="average", ascending=True,
           pct=False) -> Expr:
    """An order statistic of the window (design 0019, §3.1): one `rord` / `trord` node."""
    x = _numeric_input(x, fname, loc)
    win = _window_of(n, fname, loc, t, minimum=1)
    interp = meth = 0
    asc, pc = True, False
    ok = x is not None and win is not None
    if kind == ORDER_QUANTILE:
        q = _quantile_q(q, fname, loc)
        interp = _choice(interpolation, INTERPOLATIONS, fname, "interpolation", loc)
        ok = ok and q is not None and interp is not None
    elif kind == ORDER_RANK:
        meth = _choice(method, RANK_METHODS, fname, "method", loc)
        asc = _flag(ascending, fname, "ascending", loc)
        pc = _flag(pct, fname, "pct", loc)
        ok = ok and meth is not None and asc is not None and pc is not None
    if not ok:
        return _poison(loc)
    if kind == ORDER_RANK:
        ty = Ratio  # ranks compare only: a ticked price's tick counts rank like its prices
    elif kind == ORDER_QUANTILE and INTERPOLATIONS[interp] in _SELECTING:
        ty = x.ty  # selects a window value: keeps the tick, as `rolling_max` does (D3)
    else:
        x = _as_float(x, loc)  # a median or an interpolated quantile: a plain `Price`, whatever `n` (D3)
        ty = x.ty
    rest = (float(q) if kind == ORDER_QUANTILE else 0.0, float(interp), float(meth), 1.0 if asc else 0.0,
            1.0 if pc else 0.0)
    if win[0] == "w":
        return Expr("trord", (x, win[2]), (float(kind), win[1]) + rest, ty, loc)
    return Expr("rord", (x,), (float(kind), float(win[1])) + rest, ty, loc)


@_takes_on
def rolling_median(x, n, t=None) -> Expr:
    """Median of the last ``n`` ticks, or of a time window, as pandas' ``rolling(n).median()``.

    The same window rules as ``rolling_mean``: a count window is NaN until ``n``
    ticks have been seen and while a NaN is inside it; a time window ``(t - w, t]``
    skips NaNs and is NaN only when empty. Infinities are values (the mean of
    ``-inf`` and ``inf`` is NaN, of ``inf`` and ``inf`` is ``inf``). An even count
    is the mean of the two middle values. A ticked price becomes a plain ``Price``
    (for a median on the grid, ``rolling_quantile(x, n, 0.5, interpolation="lower")``)."""
    return _order("rolling_median", ORDER_MEDIAN, x, n, caller_loc(), t)


@_takes_on
def rolling_quantile(x, n, q, interpolation="linear", t=None) -> Expr:
    """The ``q`` quantile (0 to 1) of the last ``n`` ticks, or of a time window.

    ``interpolation`` is pandas': ``"linear"`` (the default, numpy's), ``"lower"``,
    ``"higher"``, ``"nearest"``, ``"midpoint"``, plus ``"nearest_rank"``
    (Hyndman–Fan type 1, Pine's ``ta.percentile_nearest_rank``: the value at
    sorted index ``ceil(q·k) - 1``, reading ``q`` as the decimal written). The
    modes that select a window value keep a ticked price's tick; ``"linear"`` and
    ``"midpoint"`` give a plain ``Price``. Window rules as ``rolling_median``.
    Infinities are values, but an interpolation between two of them is NaN,
    equal ones included (``[inf, inf]`` at ``q=0.3``: ``inf + (inf - inf) * 0.3``);
    the selecting modes return the infinity."""
    return _order("rolling_quantile", ORDER_QUANTILE, x, n, caller_loc(), t, q=q, interpolation=interpolation)


@_takes_on
def rolling_rank(x, n, method="average", ascending=True, pct=False, t=None) -> Expr:
    """Rank of the current value among the last ``n`` ticks' values, itself
    included, as pandas' ``rolling(n).rank()``: 1 is the smallest; ties take the
    average rank (``method="min"`` / ``"max"`` for the lowest / highest);
    ``pct=True`` divides by the number of values. A ratio. NaN when the current
    value is NaN; otherwise the window rules of ``rolling_median``."""
    return _order("rolling_rank", ORDER_RANK, x, n, caller_loc(), t, method=method, ascending=ascending, pct=pct)


def _co_units(kind, y, x, timed) -> Type:
    if kind == CO_COV:
        return _spread(x.ty) * _spread(y.ty)
    if kind in (CO_CORR, CO_R2):
        return Ratio
    if kind == CO_SLOPE:
        return _spread(y.ty) / (x.ty if x is not None else Duration if timed else Ratio)
    return _spread(y.ty) if kind == CO_RESIDUAL else y.ty


def _co_nodes(fname, kinds, y, x, n, loc, t) -> tuple | None:
    """One `rco` / `trco` node per kind in ``kinds`` over (y, x) (design 0019, §3.2), or None after reporting."""
    y = _numeric_input(y, fname, loc)
    has_x = x is not None
    if has_x:
        x = _numeric_input(x, fname, loc)
    win = _window_of(n, fname, loc, t, minimum=2)
    if y is None or (has_x and x is None) or win is None:
        return None
    if has_x and x.ty.is_point and fname == "rolling_regression":
        report(Diagnostic("W0214", f"`x=` of `rolling_regression` is a `{x.ty.name}`: the intercept is the line's value "
                          "at x = 0, which depends on the unknown offset", loc, f"x is {x.ty.name}",
                          ["regress on a difference: `x=p - lag(p, 1)`"]))
        return None
    y = _as_float(y, loc)
    x = _as_float(x, loc) if has_x else None
    slot = x if has_x else Expr("const", (), (float("nan"),), Ratio, loc)  # no `x=`: the kernel counts rows
    timed = win[0] == "w"
    out = []
    for kind in kinds:
        ty = _co_units(kind, y, x, timed)
        if timed:
            out.append(Expr("trco", (y, slot, win[2]), (float(kind), win[1], 1.0 if has_x else 0.0), ty, loc))
        else:
            out.append(Expr("rco", (y, slot), (float(kind), float(win[1]), 1.0 if has_x else 0.0), ty, loc))
    return tuple(out)


def _co(fname, kind, y, x, n, loc, t=None) -> Expr:
    nodes = _co_nodes(fname, (kind,), y, x, n, loc, t)
    return _poison(loc) if nodes is None else nodes[0]


@_takes_on
def rolling_cov(x, y, n, t=None) -> Expr:
    """Sample covariance (ddof=1) of ``x`` and ``y`` over the last ``n`` ticks,
    or a time window, in unit ``x·y``. A tick where either is NaN is a missing
    pair: a count window is NaN while one is inside it (pandas' complete pairs
    with ``min_periods=n``); a time window skips it and needs two pairs. NaN
    while an infinity is in the window. Computed by Welford updates on shifted
    values with an exact recompute every ``n`` ticks, so prices far from zero
    keep their precision."""
    return _co("rolling_cov", CO_COV, y, x, n, caller_loc(), t)


@_takes_on
def rolling_corr(x, y, n, t=None) -> Expr:
    """Pearson correlation of ``x`` and ``y`` over the last ``n`` ticks, or a
    time window: a ratio in [-1, 1]. NaN when either series is constant in the
    window (undefined, as pandas). Window rules as ``rolling_cov``."""
    return _co("rolling_corr", CO_CORR, y, x, n, caller_loc(), t)


class Regression(tuple):
    """The ordinary least-squares fit of ``rolling_regression``: ``.slope``,
    ``.intercept``, ``.fitted``, ``.residual`` and ``.r2``, each a series. It
    unpacks in that order: ``slope, intercept, fitted, residual, r2 = reg``."""

    __slots__ = ()
    _fields = ("slope", "intercept", "fitted", "residual", "r2")

    def __new__(cls, parts):
        return tuple.__new__(cls, parts)

    slope = property(lambda self: self[0], doc="y per unit of x (per bar without `x=`, per Duration on a time window)")
    intercept = property(lambda self: self[1], doc="the line's value at x = 0 (the current bar without `x=`)")
    fitted = property(lambda self: self[2], doc="the line's value at the current x")
    residual = property(lambda self: self[3], doc="y - fitted")
    r2 = property(lambda self: self[4], doc="the coefficient of determination, a ratio in [0, 1]")

    def __repr__(self) -> str:
        return "<weir Regression: slope, intercept, fitted, residual, r2>"


def rolling_regression(y, n, x=None, t=None, on=None) -> Regression:
    """Ordinary least squares of ``y`` over the last ``n`` ticks, or a time window.

    With ``x=``, ``y`` on ``x``: the intercept is at ``x = 0``, ``fitted`` at the
    current ``x``. Without it, ``x`` is the bar offset (0 now, -1 the bar before),
    so ``intercept == fitted`` is Pine's ``ta.linreg(y, n, 0)`` and ``slope`` is
    per bar; on a time window ``x`` is the time, and ``slope`` is ``y`` per
    ``Duration``. Returns a :class:`Regression` (``.slope``, ``.intercept``,
    ``.fitted``, ``.residual``, ``.r2``). ``slope`` is NaN when ``x`` is constant in
    the window, ``r2`` when either is (exactly: a window that becomes constant by
    sliding is recognised, as pandas' ``roll_var`` does, not left to rounding). ``r2``
    is at most 1. Window rules as ``rolling_cov``."""
    loc = caller_loc()
    clock = None if on is None else _on_clock(on, loc)
    nodes = None
    if on is None or clock is not None:
        if clock is not None:
            _ON.append(clock)
        try:
            nodes = _co_nodes("rolling_regression", (CO_SLOPE, CO_INTERCEPT, CO_FITTED, CO_RESIDUAL, CO_R2),
                              y, x, n, loc, t)
        finally:
            if clock is not None:
                _ON.pop()
    return Regression(nodes if nodes is not None else tuple(_poison(loc) for _ in range(5)))


def _counts_ticks(n, fname, loc) -> bool:
    """False (after a W0301) when ``n`` is a duration: the op counts ticks only."""
    if _is_duration(n):
        report(Diagnostic("W0301", f"`{fname}` window counts ticks; time windows are not supported", loc,
                          f"window = {n!r}", [f"give a whole number of ticks, e.g. `{fname}(x, 20)`"]))
        return False
    return True


@_takes_on
def rolling_meandev(x, n) -> Expr:
    """Mean absolute deviation around the window's mean, ``Σ|xᵢ - m| / n`` over
    the last ``n`` ticks (Pine's ``ta.dev``, used by CCI). Same unit as ``x`` (a
    plain ``Price`` for a ticked one). NaN until ``n`` ticks have been seen and
    while a NaN is inside the window. O(n) per tick: two compensated passes."""
    loc = caller_loc()
    if not _counts_ticks(n, "rolling_meandev", loc):
        return _poison(loc)
    x = _numeric_input(x, "rolling_meandev", loc)
    n = _window(n, "rolling_meandev", loc)
    if x is None or n is None:
        return _poison(loc)
    x = _as_float(x, loc)
    return Expr("rmdev", (x,), (float(n),), _spread(x.ty), loc)


@_takes_on
def rolling_weighted(x, weights) -> Expr:
    """A fixed-weight moving sum, ``Σ wᵢ · x[t - n + 1 + i]`` with ``n = len(weights)``
    and the weights oldest first: the filter behind WMA, SWMA, ALMA and
    triangular averages. Summed newest first, as Pine's reference loops. The
    weights aren't normalised: weights that sum to 1 give an average, others a
    weighted sum, in the unit of ``x`` either way (a plain ``Price`` for a ticked
    one). NaN until ``n`` ticks have been seen and while a NaN is inside the window."""
    loc = caller_loc()
    if not _counts_ticks(weights, "rolling_weighted", loc):
        return _poison(loc)
    x = _numeric_input(x, "rolling_weighted", loc)
    ws = None
    if isinstance(weights, Expr) or isinstance(weights, (str, bytes)) or not hasattr(weights, "__len__"):
        report(Diagnostic("W0301", "`rolling_weighted` weights must be a list of constant numbers", loc,
                          f"weights = {weights!r}" if not isinstance(weights, Expr) else "a series",
                          ["e.g. `rolling_weighted(x, [1/6, 2/6, 3/6])`, oldest first"]))
    else:
        ws = list(weights)
        bad = next((w for w in ws if not _is_number(w) or not math.isfinite(float(w))), None)
        if not ws or bad is not None:
            what = "no weights" if not ws else f"`{bad!r}`"
            report(Diagnostic("W0301", f"`rolling_weighted` needs at least one finite number as weights, found {what}",
                              loc, "weights", ["e.g. `rolling_weighted(x, [1/6, 2/6, 3/6])`, oldest first"]))
            ws = None
    if x is None or ws is None:
        return _poison(loc)
    x = _as_float(x, loc)
    ty = x.ty
    if ty.is_point:  # design 0020, §4.6: the offset stays with weights that sum to 1, and cancels at 0
        total, size = math.fsum(map(float, ws)), math.fsum(abs(float(w)) for w in ws)
        if abs(total) <= 1e-9 * size:
            ty = Price
        elif not abs(total - 1.0) <= 1e-9 * size:
            report(Diagnostic("W0214", f"`rolling_weighted` of a `{ty.name}` with weights that sum to {total:g}: the "
                              "result depends on the unknown offset", loc, f"this is {ty.name}",
                              ["give weights that sum to 1 (an average, again back-adjusted) or to 0 (a difference, a "
                               "price)"]))
            return _poison(loc)
    return Expr("rwsum", (x,), (float(len(ws)), *(float(w) for w in ws)), ty, loc)


# ---------------------------------------------------------------------------
# Design 0040: everyday operators that need kernels of their own (IR 20)
# ---------------------------------------------------------------------------
OPERATORS_0040 = frozenset({"mod", "floor", "ceil", "round", "cumprod", "rmom", "rargext", "valuewhen"})
MOMENT_SKEW, MOMENT_KURT = 0, 1
MAX_DECIMALS = 15  # 10**15 is exact, so `round` scales without rounding (design 0040, §3.7)
MAX_OCCURRENCE = 65_535  # `valuewhen`'s ring is reserved whole at load: 512 KiB at most (§3.5)


def _rounding(op, x, loc, params=()) -> Expr:
    """``floor``, ``ceil`` or ``round`` of ``x``, in ``x``'s unit (a plain ``Price`` for a ticked one)."""
    x = _numeric_input(x, op, loc)
    if x is None:
        return _poison(loc)
    if x.ty.has_time:
        report(Diagnostic("W0205", f"`{op}` cannot take a duration", loc, "a duration is held in microseconds",
                          [f"divide by a unit first, e.g. `{op}((t - lag(t, 1)) / seconds(1))` for whole seconds"]))
        return _poison(loc)
    x = _as_float(x, loc)
    return Expr(op, (x,), params, x.ty, loc)


def _round(x, decimals, loc) -> Expr:
    if isinstance(decimals, bool) or not isinstance(decimals, numbers.Integral) \
            or not -MAX_DECIMALS <= decimals <= MAX_DECIMALS:
        report(Diagnostic("W0301", f"`round` decimals must be a whole number from -{MAX_DECIMALS} to {MAX_DECIMALS}, "
                          f"found `{decimals!r}`", loc, f"decimals = {decimals!r}",
                          ["e.g. `round(x, 2)` for cents, `round(x, -2)` for hundreds"]))
        return _poison(loc)
    return _rounding("round", x, loc, (float(decimals),))


def floor(x) -> Expr:
    """The largest whole number at or below ``x``, in ``x``'s unit; ``math.floor(x)`` too.

    A ticked price becomes a plain price first; to snap onto another tick grid use ``retick``."""
    return _rounding("floor", x, caller_loc())


def ceil(x) -> Expr:
    """The smallest whole number at or above ``x``, in ``x``'s unit; ``math.ceil(x)`` too (see ``floor``)."""
    return _rounding("ceil", x, caller_loc())


@_takes_on
def cumprod(x) -> Expr:
    """The running product of a ratio, e.g. ``cumprod(1 + r)`` compounds returns (pandas' ``cumprod``).

    A NaN gives NaN on its tick and the product carries on past it; NaN before the first value."""
    loc = caller_loc()
    x = _numeric_input(x, "cumprod", loc)
    if x is None:
        return _poison(loc)
    if not x.ty.is_ratio:
        report(Diagnostic("W0203", f"`cumprod` needs a dimensionless ratio, found `{x.ty.name}`", loc,
                          f"input is {x.ty.name}",
                          ["compound returns with `cumprod(1 + r)`, or a price's growth with "
                           "`cumprod(close / lag(close, 1))`"]))
        return _poison(loc)
    return Expr("cumprod", (x,), (), Ratio, loc)


def _moment(kind, x, n, loc, t=None) -> Expr:
    fname = ("rolling_skew", "rolling_kurt")[kind]
    if t is not None:
        report(Diagnostic("W0207", f"`t=` only applies to time windows, and `{fname}` counts ticks", loc,
                          "`t=` given", ["drop `t=`"]))
        return _poison(loc)
    if not _counts_ticks(n, fname, loc):
        return _poison(loc)
    x = _numeric_input(x, fname, loc)
    n = _window(n, fname, loc, minimum=3 + kind)
    if x is None or n is None:
        return _poison(loc)
    return Expr("rmom", (_as_float(x, loc),), (float(n), float(kind)), Ratio, loc)


@_takes_on
def rolling_skew(x, n) -> Expr:
    """Sample skewness over the last ``n`` ticks, bias-corrected as pandas' ``rolling(n).skew()`` (``n >= 3``).

    A ratio whatever the unit of ``x``. NaN until ``n`` ticks have been seen, while
    a NaN is inside the window, and on a window of identical values (pandas gives
    0 there). Within 1e-12 of exact arithmetic (absolute below 1, relative above),
    near-flat windows and extreme scales included, and never past its bound, ``|skew| <= sqrt(n)``. O(n)
    per tick: compensated passes over the window, as ``rolling_meandev``."""
    return _moment(MOMENT_SKEW, x, n, caller_loc())


@_takes_on
def rolling_kurt(x, n) -> Expr:
    """Excess kurtosis over the last ``n`` ticks, bias-corrected as pandas' ``rolling(n).kurt()`` (``n >= 4``).

    The same rules as ``rolling_skew``; a window of identical values is NaN (pandas gives -3), and the result
    stays within its bounds, ``-2(n-1)/(n-3) <= kurt <= n``."""
    return _moment(MOMENT_KURT, x, n, caller_loc())


def _arg_extreme(is_max, x, n, loc) -> Expr:
    fname = "bars_since_highest" if is_max else "bars_since_lowest"
    if not _counts_ticks(n, fname, loc):
        return _poison(loc)
    x = _numeric_input(x, fname, loc)
    n = _window(n, fname, loc)
    if x is None or n is None:
        return _poison(loc)
    return Expr("rargext", (x,), (float(n), 1.0 if is_max else 0.0), Ratio, loc)


@_takes_on
def bars_since_highest(x, n) -> Expr:
    """Ticks since the highest ``x`` of the last ``n`` ticks: 0 if it is this tick, at most ``n - 1``.

    When the highest value occurs more than once, the most recent counts. The
    window rule of ``rolling_max``: NaN until ``n`` ticks have been seen and while
    a NaN is inside the window. Pine's ``ta.highestbars`` counts the same way but
    negative, and may differ on ties and on ``na``."""
    return _arg_extreme(True, x, n, caller_loc())


@_takes_on
def bars_since_lowest(x, n) -> Expr:
    """Ticks since the lowest ``x`` of the last ``n`` ticks (see ``bars_since_highest``)."""
    return _arg_extreme(False, x, n, caller_loc())


@_takes_on
def valuewhen(cond, x, occurrence=0) -> Expr:
    """The value ``x`` had the last time ``cond`` was true (``occurrence=0``), the time before (1), and so on.

    Pine's ``ta.valuewhen``. This tick counts if ``cond`` is true on it. NaN until
    ``cond`` has been true ``occurrence + 1`` times; NaN if ``x`` was NaN on that
    tick (never an older value); NaN on a tick where ``cond`` is NaN, which records
    nothing. ``x`` keeps its type: a ticked price, a condition or a timestamp."""
    loc = caller_loc()
    cond = _need_condition(cond, "valuewhen", loc)
    k = occurrence
    if isinstance(k, Expr) or isinstance(k, bool) or not isinstance(k, numbers.Integral) \
            or not 0 <= k <= MAX_OCCURRENCE:
        report(Diagnostic("W0301", f"`valuewhen` occurrence must be a whole number from 0 to {MAX_OCCURRENCE}, found "
                          f"`{'a series' if isinstance(k, Expr) else repr(k)}`", loc, "occurrence",
                          ["0 is the latest time `cond` was true, 1 the time before, and so on; it is fixed when the "
                           "signal compiles, so live state has a fixed size"]))
        k = None
    x = _need_series(x, "valuewhen", loc, allow_time=True)
    if cond is None or k is None or x is None:
        return _poison(loc)
    return Expr("valuewhen", (cond, x), (float(int(k)),), x.ty, loc)


# ---------------------------------------------------------------------------
# Time (#3): durations and calendar fields
# ---------------------------------------------------------------------------
def _duration(n, unit, fname) -> Expr:
    loc = caller_loc()
    if not _is_number(n):
        report(Diagnostic("W0301", f"`{fname}` needs a constant number", loc, "not a number", []))
        return _poison(loc)
    return Expr("const", (), (float(round(float(n) * durations.US[unit])),), Duration, loc)


def microseconds(n) -> Expr:
    return _duration(n, "us", "microseconds")


def milliseconds(n) -> Expr:
    return _duration(n, "ms", "milliseconds")


def seconds(n) -> Expr:
    """A duration constant, for timestamp arithmetic: ``t - lag(t, 1) > seconds(30)``."""
    return _duration(n, "s", "seconds")


def minutes(n) -> Expr:
    return _duration(n, "min", "minutes")


def hours(n) -> Expr:
    return _duration(n, "h", "hours")


def days(n) -> Expr:
    return _duration(n, "d", "days")


# Calendar fields are computed from the timestamp *input* in Python (see
# weir.clock), and reach the engines as extra input columns. The timezone
# is a string, so it lives in this table and the node keeps its index.
CALENDAR_FIELDS = ("year", "month", "day_of_month", "weekday", "hour", "minute", "minute_of_day", "local_date",
                   "time_of_day", "session_end", "to_session_end")
# `session_end` / `to_session_end` (`session_close(..., calendar=)`): the close of the calendar's session
# holding the row, and the µs left to it (NaN outside every session). Their "time zone" names the calendar,
# `"<name>@<digest of its key>"` (`calendars.register_session_table`), so it reaches the program's text and
# fingerprint without the process-local table id.
TIMEZONES: list[str] = []


def _calendar(field, t, tz, loc=None) -> Expr:
    loc = loc or caller_loc()
    from .clock import check_timezone
    if not isinstance(t, Expr) or t.ty.is_error:
        if not isinstance(t, Expr):
            report(Diagnostic("W0206", f"`{field}` needs the timestamp input", loc, "not a series",
                              ["declare an input `t: Time` and pass it: `" + field + "(t, tz)`"]))
        return _poison(loc)
    if not t.ty.is_time or t.op != "input":
        what = "a timestamp computed from the input" if t.ty.is_time else f"a {t.ty.name} series"
        report(Diagnostic("W0206", f"`{field}` needs the timestamp input itself, not {what}", loc, "here",
                          [f"pass the `Time` input directly; for an earlier bar write `lag({field}(t, tz), k)`"]))
        return _poison(loc)
    problem = check_timezone(tz)
    if problem:
        report(Diagnostic("W0206", problem, loc, "time zone", ['use an IANA name such as "America/New_York" or "UTC"']))
        return _poison(loc)
    if tz not in TIMEZONES:
        TIMEZONES.append(tz)
    return Expr("cal", (t,), (float(CALENDAR_FIELDS.index(field)), float(TIMEZONES.index(tz))), Ratio, loc)


def year(t, tz="UTC") -> Expr:
    """Calendar fields of the timestamp in a time zone (IANA name), as ratios.
    ``weekday`` is 0 for Monday; ``local_date`` counts days since 1970-01-01
    in that zone, so it changes exactly at local midnight."""
    return _calendar("year", t, tz)


def month(t, tz="UTC") -> Expr:
    return _calendar("month", t, tz)


def day_of_month(t, tz="UTC") -> Expr:
    return _calendar("day_of_month", t, tz)


def weekday(t, tz="UTC") -> Expr:
    return _calendar("weekday", t, tz)


def hour(t, tz="UTC") -> Expr:
    return _calendar("hour", t, tz)


def minute(t, tz="UTC") -> Expr:
    return _calendar("minute", t, tz)


def minute_of_day(t, tz="UTC") -> Expr:
    return _calendar("minute_of_day", t, tz)


def local_date(t, tz="UTC") -> Expr:
    return _calendar("local_date", t, tz)


# Sessions (#3 phase 3). Both are decided by the clock: the bar's own start
# time, and its length for the close. Neither ever looks at the next row.
_HHMM = re.compile(r"^\s*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*$")


def _time_of_day_us(at, fname, loc) -> float | None:
    m = _HHMM.match(at) if isinstance(at, str) else None
    if not m or int(m.group(1)) > 24 or int(m.group(2)) > 59 or int(m.group(3) or 0) > 59 \
            or (int(m.group(1)) == 24 and (int(m.group(2)) or int(m.group(3) or 0))):
        report(Diagnostic("W0301", f"`{fname}` needs a local time of day such as \"09:30\", not {at!r}", loc,
                          f"time = {at!r}", ['write "HH:MM" or "HH:MM:SS", e.g. "16:00"']))
        return None
    return float(((int(m.group(1)) * 60 + int(m.group(2))) * 60 + int(m.group(3) or 0)) * 1_000_000)


def _first_today(t, reached, tz, loc) -> Expr:
    """``reached``, on the first bar of each local day where it holds: the bar
    before it was on another day, or had not reached it yet."""
    d = _calendar("local_date", t, tz, loc)
    prev_d, prev = _lag(d, 1, loc, "lag"), _lag(reached, 1, loc, "lag")
    new_day = _where(Expr("isnan", (prev_d,), (), Bool, loc), True, _binary("ne", d, prev_d, loc), loc)
    before = _where(Expr("isnan", (prev,), (), Bool, loc), False, prev, loc)
    return _logic("and", reached, _logic("or", new_day, Expr("not", (before,), (), Bool, loc), loc), loc)


def session_open(t, at, tz="UTC") -> Expr:
    """True on the first bar of each local day that starts at or after ``at``
    (``"09:30"``) in time zone ``tz``. Decided by the bar's own timestamp, so it
    is known when the bar opens."""
    loc = caller_loc()
    at_us = _time_of_day_us(at, "session_open", loc)
    tod = _calendar("time_of_day", t, tz, loc)
    if at_us is None or tod.ty.is_error:
        return _poison(loc)
    from .calendars import clock_change_matters
    if clock_change_matters(tz, at_us, 0):  # else the program keeps its text, and so its fingerprint
        return _across_changes(t, at_us, 0, tz, loc)
    return _first_today(t, _binary("ge", tod, at_us, loc), tz, loc)


def session_close(t, at=None, tz="UTC", *, bar, calendar=None) -> Expr:
    """True on the last bar of the session: the first bar of each local day whose
    end (its start plus ``bar``, the bar length: ``"1h"``, ``"15min"``,
    ``hours(1)``) reaches ``at`` (``"16:00"``) in time zone ``tz``. Decided by
    the clock, never by the next row, so it is known before the bar closes.

    A fixed ``at`` knows nothing about half days: on a day that closes early no
    bar reaches ``at``, and that day has no session close. Pass ``calendar=``
    instead of ``at`` (an exchange code such as ``"XNYS"``, ``"FX"`` or a
    :class:`weir.Calendar`) to close each session at the calendar's own close,
    13:00 on an NYSE half day: then it is true on the first bar of a session
    whose end reaches that session's close, a session seen only in part
    included. A row outside every session (pre-market, a lunch break) is never
    a close, and a timestamp outside the calendar's range is an error. Like
    the fixed form, it reads hidden calendar fields; ``save()`` writes what the
    Rust engine needs to compute them into the file. A backtest warns W0244 once when
    no row can ever close a session, though the data spans one (daily bars
    stamped at midnight, ``bar=`` shorter than the rows' spacing)."""
    loc = caller_loc()
    if calendar is not None:
        return _calendar_close(t, at, tz, bar, calendar, loc)
    if at is None:
        report(Diagnostic("W0301", "`session_close` needs the closing time `at` or a `calendar=`", loc,
                          "no closing time", ['e.g. `session_close(t, "16:00", tz, bar="1h")`, or '
                                              '`session_close(t, bar="1h", calendar="XNYS")` for exchange hours '
                                              "with their half days"]))
        return _poison(loc)
    at_us = _time_of_day_us(at, "session_close", loc)
    bar_us = _duration_us(bar, "session_close", loc, "bar length")
    tod = _calendar("time_of_day", t, tz, loc)
    if at_us is None or bar_us is None or tod.ty.is_error:
        return _poison(loc)
    from .calendars import clock_change_matters
    if bar_us >= 86_400_000_000.0 or not clock_change_matters(tz, at_us, bar_us):
        # a bar of days ends at the same local time, however long the day; and where no clock change can alter the
        # answer, a program keeps its text, and so its fingerprint
        return _first_today(t, _binary("ge", _binary("add", tod, bar_us, loc), at_us, loc), tz, loc)
    return _across_changes(t, at_us, bar_us, tz, loc)


def _across_changes(t, at_us, bar_us, tz, loc) -> Expr:
    """``session_close(t, at, tz, bar=)`` where a clock change can alter it: the first bar of each local day whose end,
    the local time at ``t + bar``, reaches ``at``. The first, also when an hour repeats and ``at`` comes twice. With
    ``bar_us`` 0, ``session_open(t, at, tz)``: the bar's start."""
    d = _calendar("local_date", t, tz, loc)
    if bar_us:
        from .clock import later
        end = later(tz, bar_us)
        if end not in TIMEZONES:
            TIMEZONES.append(end)

        def field(f):
            return Expr("cal", (t,), (float(CALENDAR_FIELDS.index(f)), float(TIMEZONES.index(end))), Ratio, loc)
        tod = _binary("add", _binary("mul", _binary("sub", field("local_date"), d, loc), 86_400_000_000.0, loc),
                      field("time_of_day"), loc)  # from the bar's own day: past 24:00 when the bar ends on the next
    else:
        tod = _calendar("time_of_day", t, tz, loc)
    reached = _binary("ge", tod, at_us, loc)
    # the last day on which a bar has reached `at`, or none yet
    last = Expr("cummax", (_where(reached, d, -1e9, loc),), (), Ratio, loc)
    last = _lag(last, 1, loc, "lag")
    done = _where(Expr("isnan", (last,), (), Bool, loc), False, _binary("ge", last, d, loc), loc)
    return _logic("and", reached, Expr("not", (done,), (), Bool, loc), loc)


def _calendar_close(t, at, tz, bar, calendar, loc) -> Expr:
    """``session_close(t, bar=, calendar=)``: true on the first bar of each
    session whose end (``t + bar``) reaches that session's close, the end of
    the calendar's ``"1D"`` bucket holding ``t``. Two hidden calendar fields,
    computed in Python like ``time_of_day``, carry the close and the time left
    to it, so a session seen only in part (data or a live process starting
    mid-session, a lane listing mid-session) closes too, and a row outside
    every session (or a session whose last bars are missing) never does."""
    if at is not None:
        report(Diagnostic("W0301", "`session_close` takes either `at` or `calendar=`, not both", loc,
                          f"at = {at!r}", ["with `calendar=`, each session closes at the calendar's own close "
                                           "(13:00 on an NYSE half day): drop `at`"]))
        return _poison(loc)
    if not isinstance(t, Expr) or t.ty.is_error or not t.ty.is_time or t.op != "input":
        if not (isinstance(t, Expr) and t.ty.is_error):
            what = (f"a `{type(t).__name__}`" if not isinstance(t, Expr) else
                    "a timestamp computed from the input" if t.ty.is_time else f"a {t.ty.name} series")
            report(Diagnostic("W0206", f"`session_close` needs the timestamp input itself, not {what}", loc, "here",
                              ["pass the `Time` input directly; for an earlier bar write "
                               "`lag(session_close(t, bar=..., calendar=...), k)`"]))
        return _poison(loc)
    from . import calendars as cals
    bar_us = _duration_us(bar, "session_close", loc, "bar length")
    try:
        tab = cals.table_for(cals.resolve(calendar, tz), "1D", 86_400_000_000.0)
        tab.bounds()                                   # an empty or broken calendar fails now
    except cals.CalendarError as e:
        report(Diagnostic("W0212", str(e), loc, "calendar=", e.hints or
                          ['e.g. `calendar="XNYS"`, `calendar="FX"` or a `Calendar` object']))
        return _poison(loc)
    if bar_us is None:
        return _poison(loc)
    key = cals.register_session_table(tab)   # "<calendar>@<digest>": the calendar's identity, no process-local id
    if key not in TIMEZONES:
        TIMEZONES.append(key)
    tz_i = float(TIMEZONES.index(key))
    close = Expr("cal", (t,), (float(CALENDAR_FIELDS.index("session_end")), tz_i), Ratio, loc)
    left = Expr("cal", (t,), (float(CALENDAR_FIELDS.index("to_session_end")), tz_i), Ratio, loc)
    # both fields are NaN outside every session (pre- and post-market, a break): never a close there
    reached = _where(Expr("isnan", (left,), (), Bool, loc), False, _binary("le", left, bar_us, loc), loc)
    prev_close, prev = _lag(close, 1, loc, "lag"), _lag(reached, 1, loc, "lag")
    new_session = _where(Expr("isnan", (prev_close,), (), Bool, loc), True, _binary("ne", close, prev_close, loc), loc)
    before = _where(Expr("isnan", (prev,), (), Bool, loc), False, prev, loc)
    fired = _logic("and", reached, _logic("or", new_session, Expr("not", (before,), (), Bool, loc), loc), loc)
    return _where(Expr("isnan", (close,), (), Bool, loc), False, fired, loc)


# ---------------------------------------------------------------------------
# Recursive state
# ---------------------------------------------------------------------------
def _scan_error(loc, message, label, help_) -> Diagnostic:
    return Diagnostic("W0305", message, loc, label, help_)


def _captures(outputs, states) -> tuple:
    """Split the step's graph: nodes that depend on the state form the loop
    body; the state-free nodes they read are captures. Constants are never
    captured (they are copied into the body), so a NaN literal in the step
    cannot freeze the scan."""
    phs = {id(s) for s in states}
    dep: dict[int, bool] = {}
    stack = [(o, False) for o in outputs]
    while stack:
        e, ready = stack.pop()
        if id(e) in dep:
            continue
        if not ready:
            stack.append((e, True))
            stack.extend((a, False) for a in e.args if id(a) not in dep)
            continue
        dep[id(e)] = id(e) in phs or any(dep[id(a)] for a in e.args)
    caps, seen = [], set()

    def take(e):
        if not dep[id(e)] and e.op != "const" and id(e) not in seen:
            seen.add(id(e))
            caps.append(e)

    seen_dep = set()
    stack = list(outputs)
    for o in outputs:
        take(o)
    while stack:
        e = stack.pop()
        if not dep[id(e)] or id(e) in seen_dep:
            continue
        seen_dep.add(id(e))
        for a in e.args:
            take(a)
            stack.append(a)
    return tuple(caps)


def scan(init, step, *, unit=None, on=None):
    """Recursive state: a value that depends on its own previous value.

    ``s[t] = step(s[t-1])`` with ``s[-1] = init``; returns ``s``. The step can
    read any series in the signal, so this expresses latches, trend states and
    trailing stops::

        zone = scan(False, lambda z: where(rsi < 30, True, where(buy, False, z)))
        stop = scan(0.0, lambda prev: maximum(prev, close - 3 * atr), unit=Price)

    For several state variables pass a tuple: ``init=(a0, b0)``; the step then
    takes and returns one value per variable, and ``scan`` returns a tuple.

    * ``unit`` is the state's unit (a tuple for several variables). It defaults
      to ``Bool`` for a ``True``/``False`` initial value and ``Ratio`` otherwise.
    * The step runs once, at compile time, on symbolic values. Anything in it
      that does not depend on the state is computed outside the scan, every tick.
    * If any of those state-free inputs is NaN on a tick (e.g. during warm-up),
      the scan outputs NaN and keeps its state, like ``ema`` and ``cumsum``.
    * O(1) work and state per tick, and causal by construction: the step only
      ever sees the previous state and current values.
    * On a higher timeframe (design 0018): a scan whose captures all tick on
      ``day`` steps once per completed day; ``on=`` says which clock it steps
      on when they mix (``on=day`` or ``on="bar"``).
    """
    loc = caller_loc()
    clock = None
    if on is not None:
        clock = _on_clock(on, loc)
        if clock is None:
            return _poison(loc)
    multi = isinstance(init, tuple)
    inits = init if multi else (init,)
    if not inits:
        report(_scan_error(loc, "`scan` needs at least one state variable", "empty initial value",
                           ["pass an initial value, e.g. `scan(0.0, step)`"]))
        return _poison(loc)
    units = unit if isinstance(unit, tuple) else (unit,) * len(inits)
    poison = (lambda: tuple(_poison(loc) for _ in inits) if multi else _poison(loc))
    if len(units) != len(inits):
        report(_scan_error(loc, f"`scan` has {len(inits)} state variables but {len(units)} units", "unit=",
                           ["give one unit per state variable, e.g. `unit=(Price, Ratio)`"]))
        return poison()
    if not callable(step):
        report(_scan_error(loc, "the second argument of `scan` must be a step function", "not callable",
                           ["e.g. `scan(0.0, lambda prev: prev + 1)`"]))
        return poison()

    values, types = [], []
    for v, u in zip(inits, units):
        if isinstance(v, Expr) or not (_is_number(v) or isinstance(v, bool)):
            report(_scan_error(loc, "the initial value of `scan` must be a constant number or bool", "initial value",
                               ["the state starts before any data arrives; to start from data, write the step "
                                "so it picks the data on the first tick, e.g. "
                                "`where(isnan(prev), close, ...)` with `init=float('nan')`"]))
            return poison()
        if u is not None and not isinstance(u, Type):
            report(_scan_error(loc, f"`unit` must be a unit such as `Price`, found `{u!r}`", "unit=",
                               ["one of Price, Volume, Notional, Ratio, Bool"]))
            return poison()
        ty = u if u is not None else (Bool if isinstance(v, bool) else Ratio)
        if ty.adjusted and _is_number(v) and (not _scale_free(v) or ty.is_point and v == 0):
            # design 0020: a fixed start for a scaled state (or for one known up to an offset, §4.6)
            report(_adj_level(ty, v, "where", loc))
            return poison()
        if ty.is_category or ty.is_time:
            report(_scan_error(loc, f"a `scan` state cannot be a `{ty.name}`", "unit=",
                               ["one of Price, Volume, Notional, Ratio, Bool"]))
            return poison()
        if (err := _tick_size_error(ty, loc, "unit=")) is not None:
            report(err)
            return poison()
        if isinstance(v, bool) != ty.is_bool:
            report(_scan_error(loc, f"initial value `{v!r}` does not match the state unit `{ty.name}`", "initial value",
                               ["use `True`/`False` for a `Bool` state and a number otherwise"]))
            return poison()
        init_expr = _const(v, ty, loc)
        if init_expr.ty.is_error:
            return poison()
        values.append(init_expr.params[0])
        types.append(ty)

    states = tuple(Expr("state", (), (float(j),), ty, loc) for j, ty in enumerate(types))
    out = step(*states)
    outs = out if isinstance(out, tuple) else (out,)
    if len(outs) != len(states):
        report(_scan_error(loc, f"the step of `scan` must return {len(states)} value{'s' if len(states) > 1 else ''}, "
                                f"one per state variable, but returned {len(outs)}", "step",
                           ["return a tuple with one new value per state variable"]))
        return poison()
    lifted = []
    for j, (o, ty) in enumerate(zip(outs, types)):
        if not isinstance(o, Expr):
            if isinstance(o, bool) and ty.is_bool:
                o = _const(o, Bool, loc)
            elif _is_number(o) and ty.is_point and (math.isnan(o) or math.isinf(o)):
                o = _const(o, ty, loc)
            elif _is_number(o) and ty.is_point:
                report(_adj_level(ty, o, "where", loc))
                return poison()
            elif _is_number(o) and ty.is_num:
                o = _const(o, ty, loc)  # a bare number takes the state's unit, like `close - 1`
            elif isinstance(o, bool) or _is_number(o):
                got = "a bool" if isinstance(o, bool) else "a number"
                report(Diagnostic("W0204", f"`scan` step returns {got} for a `{ty.name}` state", loc, "step",
                                  ["return the same kind of value as the initial value"]))
                return poison()
            else:
                _const(o, ty, loc)  # reports W0303 for an unsupported value
                return poison()
        if o.ty.is_error:
            return poison()
        if o.ty != ty:
            which = f"state variable {j}" if len(types) > 1 else "the state"
            if o.ty.tick is not None and ty.tick is not None:
                report(_tick_mismatch(o.ty, ty, o.loc or loc, f"use the same tick for the step output and {which}"))
                return poison()
            hint = (f"pass `unit={o.ty.name.capitalize()}`" if o.ty.name in ("price", "volume", "notional", "ratio")
                    else "pass the state's unit with `unit=`")
            if ty.tick is not None and o.ty == Price:
                hint = f'convert the step output with `retick(x, {tick_text(ty.tick)}, rounding="nearest")`'
            report(Diagnostic("W0204", f"`scan` step returns `{o.ty.name}` but {which} is `{ty.name}`",
                              o.loc or loc, f"this is {o.ty.name}",
                              [f"the state keeps one unit for its whole life; {hint} "
                               "if that is the unit you meant (the default is ratio, or bool for True/False)"]))
            return poison()
        lifted.append(o)

    outputs = tuple(lifted)
    inner = _cs_in_step(outputs, states)
    if inner is not None:
        report(Diagnostic("W0306", f"`{inner.op}` inside a `scan` step", inner.loc or loc,
                          "cross-sectional op on the scan's state",
                          ["a scan runs per instrument, so its step cannot compare instruments with each other "
                           "(not yet supported)",
                           "apply the `cs_*` op to the value `scan` returns, outside the step"]))
        return poison()
    inner = _tf_in_step(outputs, states)
    if inner is not None:
        report(Diagnostic("W0211", "a timeframe accessor inside a `scan` step", inner.loc or loc,
                          "aggregates the scan's state",
                          ["a timeframe aggregates the base bars on every row, but a scan's step runs only when "
                           "the scan steps", "aggregate outside the scan and read the result inside the step"]))
        return poison()
    if clock is not None:
        _ON.append(clock)
    try:
        node = Expr("scan", _captures(outputs, states), tuple(values), types[0], loc)
    finally:
        if clock is not None:
            _ON.pop()
    node.scan = (states, outputs)
    results = (node,) + tuple(Expr("slot", (node,), (float(j),), ty, loc) for j, ty in enumerate(types) if j > 0)
    return results if multi else node


# ---------------------------------------------------------------------------
# Cross-sectional operators (design 0004, phase 2)
# ---------------------------------------------------------------------------
# Every cs node has three args: the value, the group key (`by=`) and the
# filter (`among=`). An empty `by` or `among` slot is a constant NaN.
CS_OPS = ("cs_rank", "cs_mean", "cs_demean", "cs_zscore", "cs_count", "cs_top", "cs_bottom", "cs_sum",
          "cs_quantile", "cs_std", "cs_winsorize", "cs_bucket", "cs_reg")
# The ops design 0024 added: IR 32.
CS_0024 = frozenset({"cs_quantile", "cs_std", "cs_winsorize", "cs_bucket", "cs_reg"})
# Ops that only compare values: on a ticked price they read the tick counts,
# which order exactly like the prices. The others do arithmetic, so they
# convert to a plain `Price` first (see design 0004, "Ticked prices").
_CS_ORDER_ONLY = {"cs_rank", "cs_count", "cs_top", "cs_bottom", "cs_bucket"}
# Ops whose result is a member's value: a ticked price stays on its grid (design 0024, §3.1 and §3.2; a quantile
# only with an interpolation that selects).
_CS_SELECTS = {"cs_winsorize", "cs_quantile"}
MAX_BUCKETS = 1000
MAX_EXPOSURES = 16
# `cs_reg`'s params: (kind, exposure, p, min), args (y, by, among, absorb, x1 .. xp)
REG_KINDS = ("slope", "intercept", "fitted", "residual", "r2", "status")


def _tf_in_step(outputs, states):
    """The first `tf` node that depends on a scan's state, else None."""
    stack, seen = list(outputs), set()
    while stack:
        e = stack.pop()
        if id(e) in seen or not e.in_step:
            continue
        seen.add(id(e))
        if e.op == "tf":
            return e
        stack.extend(e.args)
    return None


def _cs_in_step(outputs, states):
    """The first `cs_*` node that depends on a scan's state, else None (W0306)."""
    phs = {id(s) for s in states}
    dep: dict[int, bool] = {}
    stack = [(o, False) for o in outputs]
    found = None
    while stack:
        e, ready = stack.pop()
        if id(e) in dep:
            continue
        if not ready:
            stack.append((e, True))
            stack.extend((a, False) for a in e.args if id(a) not in dep)
            continue
        dep[id(e)] = id(e) in phs or any(dep[id(a)] for a in e.args)
        if dep[id(e)] and e.op in CS_OPS and found is None:
            found = e
    return found


class CsCheck(NamedTuple):
    """What a backtest reads to count the groups an op couldn't serve (design 0024, D9 and D11): the op's
    ``result`` (the check counts only if an output reads it), the public name, the kind of check, the node of the
    group's member count and, for each kind, its bound: ``CHECK_SHORT``, the ``min_count``; ``CHECK_CLIP``, the
    ``min_count`` of a ``cs_winsorize`` and its non-zero tails; ``CHECK_FIT``, a regression's least number of members,
    its exposures and whether it absorbs groups, with its ``status`` node: 1 for a fit, 0 for collinear exposures
    (W0922), NaN for a group below its floor. ``CHECK_NAME`` counts nothing: it only says which function was called
    (W0938)."""
    result: Expr
    name: str
    kind: int
    count: Expr | None = None
    bound: tuple = ()
    status: Expr | None = None


CHECK_SHORT, CHECK_CLIP, CHECK_FIT, CHECK_NAME = 0, 1, 2, 3


def _add_check(check: CsCheck) -> None:
    if _CS_CHECKS:
        _CS_CHECKS[-1].append(check)


def _cs_group_key(fname: str, by, loc, what: str = "by"):
    """``by=`` (or ``absorb=``) as a `Category` series; None after reporting why it isn't one."""
    if isinstance(by, Expr) and by.ty.is_error:
        return None
    if not isinstance(by, Expr) or not by.ty.is_category:
        got = by.ty.name if isinstance(by, Expr) else type(by).__name__
        report(Diagnostic("W0209", f"`{what}=` of `{fname}` must be a `Category` input, found {got}", loc,
                          f"{what}= is {got}",
                          ["declare the group key as an input `sector: Category` (integer codes or labels)"]))
        return None
    if by.horizon:  # design 0030, D3: a bucket of a label (design 0024) would group rows by their future
        from . import labels
        labels.refuse(by, f"`{what}=`", loc)
        return None
    return by


def _cs_among(fname: str, among, loc):
    """``(ok, among, nobody)``: the filter as a condition (None when it keeps everyone), and whether it keeps no one."""
    among = _need_condition(among, fname, loc)
    if among is None:
        return False, None, False
    if among.horizon:  # design 0030, D3: who is compared must be known on the row
        from . import labels
        labels.refuse(among, "`among=`", loc)
        return False, None, False
    if among.op == "const":
        # a constant filter: True keeps everyone (no filter), False / NaN keeps no one
        return True, None, among.params[0] != 1.0
    return True, among, False


def _cs_adjusted(fname: str, x: Expr, loc) -> bool:
    """W0214 (design 0020, D3) if ``x`` is an adjusted level: each instrument has its own adjustment."""
    if not x.ty.adjusted:
        return False
    report(Diagnostic("W0214", f"`{fname}` of `{x.ty.name}` compares instruments with different adjustments",
                      loc, f"input is {x.ty.name}",
                      [f"{fname} a ratio, e.g. `{fname}(adjusted(close) / lag(adjusted(close), 252))`"
                       if not x.ty.is_point else f"{fname} a ratio of a difference to a price that traded, e.g. "
                       f"`{fname}((p - lag(p, 20)) / close)`",
                       "each instrument's adjusted level has its own scale, set by its own splits and "
                       "dividends"]))
    return True


def _min_count(fname: str, min_count, floor: int, loc) -> int | None:
    """``min_count=`` as a whole number of at least ``floor``, the op's arithmetic minimum (W0301 otherwise)."""
    n = _window(min_count, fname, loc, minimum=1, what="`min_count`")
    if n is not None and n < floor:
        report(Diagnostic("W0301", f"`min_count` of `{fname}` must be at least {floor}, found {n}", loc,
                          f"min_count = {n}", [f"with fewer than {floor} members `{fname}` is NaN whatever "
                                               "`min_count` says; leave it out, or raise it"]))
        return None
    return n


def _cs(op: str, x, by, among, params: tuple, loc, min_count=None, name: str | None = None) -> Expr:
    fname = name or op
    x = _need_series(x, fname, loc)
    ok = x is not None
    if ok and x.ty.is_bool and op != "cs_count":
        report(Diagnostic("W0302", f"`{fname}` needs a numeric series, found a condition (bool)", loc, "bool",
                          ["use `where(cond, 1.0, 0.0)` to turn a condition into numbers"]))
        ok = False
    nan = False
    if by is not None and _cs_group_key(fname, by, loc) is None:
        ok = False
    if among is not None:
        known, among, nan = _cs_among(fname, among, loc)
        ok = ok and known
    if min_count is not None:
        min_count = _min_count(fname, min_count, 2 if op in ("cs_zscore", "cs_std") else 1, loc)
        ok = ok and min_count is not None
    if ok and _cs_adjusted(fname, x, loc):
        ok = False
    if not ok:
        return _poison(loc)
    raw = x
    if op == "cs_bucket":
        ty = Type("category", ordinal=int(params[0]))
    elif op in _CS_ORDER_ONLY:
        ty = Bool if op in ("cs_top", "cs_bottom") else Ratio
    elif op in _CS_SELECTS and (op != "cs_quantile" or INTERPOLATIONS[int(params[1])] in _SELECTING):
        ty = x.ty
    else:
        x = _as_float(x, loc)
        ty = Ratio if op == "cs_zscore" else x.ty
    if nan:
        return Expr("const", (), (float("nan"),), ty, loc)
    slots = _cs_slots(by, among, loc)
    out = Expr(op, (x, *slots), params, ty, loc)
    _add_check(CsCheck(out, fname, CHECK_NAME))
    short = min_count is not None and min_count > 1  # a group always has a member
    clips = tuple(t for t in params if t > 0.0) if op == "cs_winsorize" else ()
    if not (short or clips):
        return out
    # `raw`: the count reads what the op was given, so it is one node with a `cs_count(x)` written beside it
    count = Expr("cs_count", (raw, *slots), (), Ratio, loc)
    if short:
        out = _at_least(count, min_count, out, loc)
        _add_check(CsCheck(out, fname, CHECK_SHORT, count, (min_count,)))
    if clips:
        _add_check(CsCheck(out, fname, CHECK_CLIP, count, (min_count or 1, *clips)))
    return out


def _cs_slots(by, among, loc) -> tuple:
    """The ``by`` and ``among`` args of a cs node: an empty slot is a constant NaN."""
    return (by if by is not None else Expr("const", (), (float("nan"),), Category, loc),
            among if among is not None else Expr("const", (), (float("nan"),), Bool, loc))


def _at_least(count: Expr, n: int, out: Expr, loc) -> Expr:
    """``where(count >= n, out, NAN)`` (design 0024, D2): what ``min_count=`` compiles to."""
    enough = Expr("ge", (count, Expr("const", (), (float(n),), Ratio, loc)), (), Bool, loc)
    return Expr("where", (enough, out, Expr("const", (), (float("nan"),), out.ty, loc)), (), out.ty, loc)


def cs_rank(x, *, by=None, among=None, pct: bool = False, min_count=None) -> Expr:
    """Rank of each instrument's ``x`` among the instruments at the same timestamp
    (1 = smallest), ties averaged like pandas ``rank(method="average")``.
    ``pct=True`` gives ``rank / count``. A ratio.

    * ``by=`` (a ``Category`` input such as a sector) ranks within each group.
    * ``among=`` (a condition) keeps only the instruments where it is true.
    * ``min_count=n``, on every ``cs_*`` function, gives NaN in a group with
      fewer than ``n`` instruments (a sector with one instrument has
      ``pct=True`` rank 1.0 without it). A backtest counts them (W0921).

    Instruments with NaN ``x``, a NaN group, or ``among`` false or NaN are left
    out of the cross-section and get NaN."""
    loc = caller_loc()
    if not isinstance(pct, bool):
        report(Diagnostic("W0301", f"`pct=` of `cs_rank` must be True or False, found `{pct!r}`", loc, "pct=", []))
        return _poison(loc)
    return _cs("cs_rank", x, by, among, (1.0 if pct else 0.0,), loc, min_count)


def cs_mean(x, *, by=None, among=None, min_count=None) -> Expr:
    """Mean of ``x`` over the instruments at the same timestamp (per group with
    ``by=``), summed in lane order with compensation. Keeps the unit; a ticked
    price becomes a plain ``Price`` (a mean of ticks is usually off the grid)."""
    return _cs("cs_mean", x, by, among, (), caller_loc(), min_count)


def cs_demean(x, *, by=None, among=None, min_count=None) -> Expr:
    """``x - cs_mean(x)`` with the same ``by=`` and ``among=``. Keeps the unit (a plain ``Price`` for a ticked one)."""
    return _cs("cs_demean", x, by, among, (), caller_loc(), min_count)


def cs_zscore(x, *, by=None, among=None, min_count=None) -> Expr:
    """``(x - cs_mean(x)) / std`` across instruments, with the sample std
    (``ddof=1``, like pandas). Fewer than 2 instruments or zero spread gives
    NaN. A ratio."""
    return _cs("cs_zscore", x, by, among, (1.0,), caller_loc(), min_count)


def cs_count(x, *, by=None, among=None, min_count=None) -> Expr:
    """How many instruments are in the cross-section (per group with ``by=``):
    present, with non-NaN ``x``, and passing ``among=``. A ratio."""
    return _cs("cs_count", x, by, among, (), caller_loc(), min_count)


def cs_sum(x, *, by=None, among=None, min_count=None) -> Expr:
    """Sum of ``x`` over the instruments at the same timestamp (per group with
    ``by=``), in lane order with compensation. Keeps the unit (a plain
    ``Price`` for a ticked one); NaN for an empty cross-section."""
    return _cs("cs_sum", x, by, among, (), caller_loc(), min_count)


def _cs_select(op, x, n, by, among, loc, min_count) -> Expr:
    n = _window(n, op, loc, minimum=1, what="count `n`")
    if n is None:
        return _poison(loc)
    return _cs(op, x, by, among, (float(n),), loc, min_count)


def cs_top(x, n, *, by=None, among=None, min_count=None) -> Expr:
    """True for the ``n`` instruments with the largest ``x`` at each timestamp
    (per group with ``by=``), false for the rest of the cross-section. Ties are
    broken by lane order (the order instruments first appear), so exactly
    ``min(n, count)`` are selected. NaN outside the cross-section."""
    return _cs_select("cs_top", x, n, by, among, caller_loc(), min_count)


def cs_bottom(x, n, *, by=None, among=None, min_count=None) -> Expr:
    """True for the ``n`` instruments with the smallest ``x``; see ``cs_top``."""
    return _cs_select("cs_bottom", x, n, by, among, caller_loc(), min_count)


# --- design 0024: quantiles, spread, winsorising and buckets across instruments ---------------------------------
def _cs_quantile(fname, x, q, interpolation, by, among, min_count, loc) -> Expr:
    q = _quantile_q(q, fname, loc)
    interp = _choice(interpolation, INTERPOLATIONS, fname, "interpolation", loc)
    if q is None or interp is None:
        return _poison(loc)
    return _cs("cs_quantile", x, by, among, (q, float(interp)), loc, min_count, fname)


def cs_quantile(x, q, interpolation="linear", *, by=None, among=None, min_count=None) -> Expr:
    """The ``q`` quantile (0 to 1) of ``x`` over the instruments at the same
    timestamp (per group with ``by=``), the same value for each of them, as
    pandas' ``groupby(...).quantile(q)``.

    ``interpolation`` is ``rolling_quantile``'s: ``"linear"`` (the default),
    ``"lower"``, ``"higher"``, ``"nearest"``, ``"midpoint"`` or
    ``"nearest_rank"``. Halfway between two values, ``"nearest"`` takes the one
    whose position, counted from 0, is even, as pandas' ``Series.quantile``;
    before pandas 3, its ``groupby`` takes the other. The modes that select a
    value keep a ticked price's tick; ``"linear"`` and ``"midpoint"`` give a
    plain ``Price``. ``by=``, ``among=`` and ``min_count=`` are ``cs_rank``'s."""
    return _cs_quantile("cs_quantile", x, q, interpolation, by, among, min_count, caller_loc())


def cs_median(x, *, by=None, among=None, min_count=None) -> Expr:
    """Median of ``x`` over the instruments at the same timestamp (per group
    with ``by=``): ``cs_quantile(x, 0.5)``."""
    return _cs_quantile("cs_median", x, 0.5, "linear", by, among, min_count, caller_loc())


def cs_std(x, *, by=None, among=None, min_count=None) -> Expr:
    """Sample standard deviation of ``x`` (``ddof=1``, like pandas) over the
    instruments at the same timestamp (per group with ``by=``): the one
    ``cs_zscore`` divides by. NaN with fewer than 2 instruments, exactly 0 when
    they are all equal, and NaN with an infinity among them. Keeps the unit (a plain ``Price`` for a ticked one)."""
    return _cs("cs_std", x, by, among, (1.0,), caller_loc(), min_count)


def cs_winsorize(x, q=0.01, *, lower=None, upper=None, by=None, among=None, min_count=None) -> Expr:
    """``x`` with its extreme values across instruments pulled in: the ``floor(q * n)``
    lowest of the ``n`` instruments (per group with ``by=``) are raised to the
    next value up, and as many of the highest lowered to the next one down.

    ``lower=`` and ``upper=`` set the two tails apart. Each tail is a fraction
    in [0, 0.5), and the two must sum to less than 1; 0 leaves that side alone.
    The rule is ``scipy.stats.mstats.winsorize``'s, except that a product a
    rounding error below a whole number counts as that number: ``0.29 * 100``
    clips 29 values, not 28. Both bounds are values in the group, so an outlier
    can't move them, and a ticked price stays on its grid.

    With ``q * n < 1`` nothing is clipped (1% of 20 values is less than one
    value), and the values pass through; a backtest counts those groups
    (W0921).

    Other rules are compositions:

    * ``clip(x, cs_quantile(x, q), cs_quantile(x, 1 - q))`` is pandas' idiom. Its
      bounds are interpolated, so one value of 1e6 among 19 normal ones is
      clipped to 8.1e5 at ``q=0.01``.
    * ``clip(x, m - 3 * s, m + 3 * s)`` with ``m = cs_mean(x)`` and ``s = cs_std(x)``
      clips at 3 standard deviations. The outlier widens the band it is measured
      with: the same value is clipped to 7.2e5.
    * ``clip(x, med - z * mad, med + z * mad)`` with ``med = cs_median(x)`` and
      ``mad = cs_median(abs(x - med))`` is the median and its absolute deviation."""
    loc = caller_loc()
    tails = []
    for what, v in (("lower", lower), ("upper", upper)):
        if v is None:
            what, v = "q", q
        if not _is_number(v) or not 0.0 <= float(v) < 0.5:
            found = "a series" if isinstance(v, Expr) else f"`{v!r}`"
            if not tails or tails[-1] is not None or what != "q":  # one report for a bad `q`
                report(Diagnostic("W0301", f"`{what}` of `cs_winsorize` must be a fraction of the instruments, from 0 "
                                           f"up to 0.5, found {found}", loc, f"{what} = {found}",
                                  ["a tail is a fraction, not a percentage: `cs_winsorize(x, 0.01)` clips 1% on "
                                   "each side"]))
            tails.append(None)
        else:
            tails.append(float(v))
    if None in tails:
        return _poison(loc)
    return _cs("cs_winsorize", x, by, among, tuple(tails), loc, min_count)


def cs_bucket(x, k=5, *, by=None, among=None, min_count=None) -> Expr:
    """The quantile bucket of each instrument's ``x`` among the instruments at the
    same timestamp (per group with ``by=``): 1 for the lowest up to ``k`` for the
    highest. ``cs_bucket(-x, k)`` numbers them the other way round.

    Bucket ``b`` holds the instruments whose ``cs_rank(x, pct=True)`` is above
    ``(b - 1) / k`` and at most ``b / k``, so ``cs_bucket(x, 5) == 5`` is
    ``cs_rank(x, pct=True) > 0.8``. Equal values always share a bucket (pandas'
    ``qcut`` raises on many of those). Without ties the buckets' sizes differ by
    at most one, and the top one may be the larger; with ties a bucket can be
    empty.

    ``min_count=`` is ``k`` unless given: a group with fewer instruments than
    buckets is NaN, and a backtest counts them (W0921).

    A bucket is a ``Category``, a label: use it as ``by=`` (``cs_bucket(mom, 5,
    by=cs_bucket(size, 3))`` is a double sort) or compare it with a whole number
    from 1 to ``k``. Arithmetic on it is W0228."""
    loc = caller_loc()
    k = _window(k, "cs_bucket", loc, what="number of buckets `k`")
    if k is not None and not 2 <= k <= MAX_BUCKETS:
        report(Diagnostic("W0301", f"`cs_bucket` makes 2 to {MAX_BUCKETS} buckets, found {k}", loc, f"k = {k}",
                          ["for a finer order use `cs_rank(x, pct=True)`"]))
        k = None
    if k is None:
        return _poison(loc)
    return _cs("cs_bucket", x, by, among, (float(k),), loc, k if min_count is None else min_count)


def _exposure(fname: str, x, loc) -> Expr | None:
    """One exposure of a regression as a float series (a `Bool` is a 0/1 dummy), None after reporting."""
    if isinstance(x, Expr) and x.ty.is_category and x.ty.ordinal is None:
        report(Diagnostic("W0209", f"cannot use a `Category` as an exposure of `{fname}`", loc, "this is a category",
                          ["for an intercept per group with shared slopes, use `absorb=sector`; for a separate "
                           "regression in each group, `by=sector`"]))
        return None
    x = _need_series(x, fname, loc)
    if x is None or _cs_adjusted(fname, x, loc):
        return None
    return _as_float(x, loc)


def _structures(exprs) -> list:
    """For each of ``exprs``, ``(key, constant)``: two expressions written the same way have equal keys, and
    ``constant`` says whether the value is known when the signal compiles."""
    from . import engine_py
    pure = {*engine_py.UNARY, *engine_py.BINARY, "where", "pow", "t2p", "p2t", "imul"}
    keys, memo = {}, {}
    stack = [(e, False) for e in exprs]
    while stack:
        e, ready = stack.pop()
        if id(e) in memo:
            continue
        if not ready:
            stack.append((e, True))
            stack.extend((a, False) for a in e.args)
            continue
        own = id(e) if e.scan is not None else tuple(map(repr, e.params))
        key = (e.op, own, tuple(memo[id(a)][0] for a in e.args), None if e.gate is None else id(e.gate))
        const = e.op == "const" or (e.op in pure and all(memo[id(a)][1] for a in e.args))
        memo[id(e)] = (keys.setdefault(key, len(keys)), const)
    return [memo[id(e)] for e in exprs]


def _collinear(fname: str, y: Expr, xs: list, loc) -> bool:
    """W0226: exposures collinear by construction, whatever the data (design 0024, D11). True if reported."""
    (ykey, _), *found = _structures([y, *xs])
    seen: dict = {}
    for i, (key, const) in enumerate(found):
        if const:
            what, label = f"exposure {i} of `{fname}` is a constant", "a constant exposure"
            hint = "the regression already has an intercept, which takes up any constant: leave this exposure out"
        elif key == ykey:
            what, label = f"exposure {i} of `{fname}` is `y` itself", "y among its own exposures"
            hint = "regressing a series on itself leaves a residual of 0: leave it out of the exposures"
        elif key in seen:
            what, label = f"exposures {seen[key]} and {i} of `{fname}` are the same series", "the same exposure twice"
            hint = "two equal exposures have no slopes of their own: leave one out"
        else:
            seen[key] = i
            continue
        report(Diagnostic("W0226", what, loc, label, [hint]))
        return True
    return False


class CsRegression:
    """The fit of ``cs_regression``: ``.residual``, ``.fitted``, ``.intercept``,
    ``.r2``, ``.slope`` with one exposure and ``.slopes`` (in the order given)
    with several, each a series."""

    __slots__ = ("_name", "_y", "_xs", "_slots", "_least", "_empty", "_absorbs", "_nodes", "_loc")

    def __init__(self, name, y, xs, slots, least, empty, absorbs, loc):
        self._name, self._y, self._xs, self._slots, self._least = name, y, xs, slots, least
        self._empty, self._absorbs, self._loc = empty, absorbs, loc
        self._nodes: dict = {}

    def _node(self, kind: str, i: int = 0) -> Expr:
        if (kind, i) in self._nodes:
            return self._nodes[kind, i]
        loc = self._loc
        if self._y is None:  # already reported
            out = _poison(loc)
        else:
            y, xs = self._y, self._xs
            ty = y.ty / xs[i].ty if kind == "slope" else Ratio if kind in ("r2", "status") else y.ty
            if self._empty:
                out = Expr("const", (), (float("nan"),), ty, loc)
            else:
                params = (float(REG_KINDS.index(kind)), float(i), float(len(xs)), float(self._least))
                out = Expr("cs_reg", (y, *self._slots, *xs), params, ty, loc)
                if kind != "status":
                    _add_check(CsCheck(out, self._name, CHECK_NAME))
                    _add_check(CsCheck(out, self._name, CHECK_FIT, self._members(),
                                       (self._least, len(xs), self._absorbs), self._node("status")))
        self._nodes[kind, i] = out
        return out

    def _members(self) -> Expr:
        """The number of members of each group: instruments where ``y`` and every exposure are there."""
        if "count" not in self._nodes:
            loc, v = self._loc, self._y
            by, among, absorb = self._slots
            for x in (*self._xs, *([absorb] if self._absorbs else [])):
                v = Expr("where", (Expr("isnan", (x,), (), Bool, loc),
                                   Expr("const", (), (float("nan"),), self._y.ty, loc), v), (), self._y.ty, loc)
            self._nodes["count"] = Expr("cs_count", (v, by, among), (), Ratio, loc)
        return self._nodes["count"]

    @property
    def residual(self) -> Expr:
        """``y - fitted``, in the unit of ``y``."""
        return self._node("residual")

    @property
    def fitted(self) -> Expr:
        """The fit's value at each instrument's own exposures, in the unit of ``y``."""
        return self._node("fitted")

    @property
    def intercept(self) -> Expr:
        """The fit's value where every exposure is 0, in the unit of ``y``. W0301 with ``absorb=``, which has one
        intercept per group."""
        if self._absorbs:
            loc = caller_loc()
            report(Diagnostic("W0301", f"`.intercept` of `{self._name}` with `absorb=` isn't one number", loc,
                              "one intercept per absorbed group",
                              ["each `absorb=` group has its own intercept: use `.fitted` or `.residual`, or `by=` "
                               "for a separate regression in each group"]))
            return _poison(loc)
        return self._node("intercept")

    @property
    def r2(self) -> Expr:
        """The share of ``y``'s variation the exposures explain, a ratio from 0 to 1; with ``absorb=``, of its
        variation within the groups."""
        return self._node("r2")

    @property
    def slope(self) -> Expr:
        """``y`` per unit of the one exposure; use ``slopes[i]`` with several."""
        if self._xs is not None and len(self._xs) != 1:
            loc = caller_loc()
            report(Diagnostic("W0301", f"`.slope` of a `{self._name}` on {len(self._xs)} exposures", loc,
                              "which slope?", ["use `.slopes[i]`, in the order of the exposures"]))
            return _poison(loc)
        return self._node("slope")

    @property
    def slopes(self) -> tuple:
        """The slope of each exposure, in the order given: ``y`` per unit of that exposure."""
        return tuple(self._node("slope", i) for i in range(len(self._xs) if self._xs is not None else MAX_EXPOSURES))

    def __repr__(self) -> str:
        return "<weir CsRegression: residual, fitted, intercept, r2, slope, slopes>"


def _cs_fit(fname: str, y, x, by, among, absorb, min_count, loc) -> CsRegression:
    failed = CsRegression(fname, None, None, None, None, None, absorb is not None, loc)
    many = isinstance(x, (list, tuple))
    given = list(x) if many else [x]
    if not given:
        report(Diagnostic("W0301", f"`{fname}` needs at least one exposure", loc, "no exposures",
                          ["to take out the mean alone, use `cs_demean(y)`"]))
        return failed
    if len(given) > MAX_EXPOSURES:
        report(Diagnostic("W0227", f"`{fname}` takes at most {MAX_EXPOSURES} exposures, found {len(given)}", loc,
                          f"{len(given)} exposures",
                          ["for an intercept per sector or country, use `absorb=sector` instead of one 0/1 exposure "
                           "per group"]))
        return failed
    y = _numeric_input(y, fname, loc)
    ok = y is not None and not _cs_adjusted(fname, y, loc)
    xs = [_exposure(fname, v, loc) for v in given]
    ok = ok and all(v is not None for v in xs)  # not `in`: a series has no truth value
    for what, key in (("by", by), ("absorb", absorb)):
        if key is not None and _cs_group_key(fname, key, loc, what) is None:
            ok = False
    empty = False
    if among is not None:
        known, among, empty = _cs_among(fname, among, loc)
        ok = ok and known
    least = len(xs) + 1
    if min_count is not None:
        least = _min_count(fname, min_count, least, loc)
        ok = ok and least is not None
    if not ok:
        return failed
    if by is not None and absorb is not None:
        (a, _), (b, _) = _structures([by, absorb])
        if a == b:
            report(Diagnostic("W0229", f"`by=` and `absorb=` of `{fname}` are the same groups", loc,
                              "the same Category twice",
                              ["`by=` already fits each group on its own, with its own intercept, so `absorb=` does "
                               "nothing: leave out `absorb=` for slopes of each group's own, or `by=` for shared "
                               "ones"]))
            return failed
    y = _as_float(y, loc)
    if _collinear(fname, y, xs, loc):
        return failed
    slots = (*_cs_slots(by, among, loc), absorb if absorb is not None else
             Expr("const", (), (float("nan"),), Category, loc))
    return CsRegression(fname, y, xs, slots, least, empty, absorb is not None, loc)


def cs_regression(y, x, *, by=None, among=None, absorb=None, min_count=None) -> CsRegression:
    """Ordinary least squares of ``y`` on ``x`` across the instruments at the same
    timestamp, with an intercept. ``x`` is one series or a list of up to 16; a
    condition counts as 0 or 1.

    Returns a handle: ``.residual``, ``.fitted``, ``.intercept``, ``.r2``, and
    ``.slope`` for one exposure or ``.slopes[i]`` for several.
    ``cs_residual(y, x)`` is ``cs_regression(y, x).residual``.

    * ``by=`` (a ``Category``) fits each group on its own.
    * ``absorb=`` (a ``Category``) gives each group its own intercept and shares
      the slopes: sector fixed effects. The only instrument of its group has a
      residual of exactly 0. A sector column that holds today's sectors for all of
      history is lookahead that Weir can't see.
    * ``among=`` (a condition) keeps only the instruments where it is true.
    * ``min_count=`` raises the least number of instruments, which is one more
      than the exposures (with ``absorb=``, the exposures plus the groups). A
      smaller group is NaN, and a backtest counts it (W0921).

    An instrument with NaN ``y``, any NaN exposure, or outside ``among=`` is left
    out of the fit and gets NaN. Exposures that are collinear at a timestamp give
    NaN there, and a backtest counts them (W0922). An infinite value gives NaN for
    its whole group."""
    return _cs_fit("cs_regression", y, x, by, among, absorb, min_count, caller_loc())


def cs_residual(y, x, *, by=None, among=None, absorb=None, min_count=None) -> Expr:
    """What is left of ``y`` after a regression on ``x`` across the instruments at
    the same timestamp: ``cs_regression(y, x, ...).residual``, in the unit of
    ``y``. For example, momentum with the market and size taken out, neutral to
    sectors: ``cs_residual(mom, [beta, size], absorb=sector)``."""
    return _cs_fit("cs_residual", y, x, by, among, absorb, min_count, caller_loc()).residual


# Lookahead along the instrument axis (survivorship): W0107.
def _survivorship(fname: str) -> Expr:
    loc = caller_loc()
    report(Diagnostic(
        "W0107", "lookahead bias: this knows whether the instrument has a next row (survivorship)", loc,
        f"`{fname}` reads the instrument's future",
        ["whether an instrument delists is only known once it has; a universe chosen that way keeps only survivors",
         "filter with a causal condition instead: `cs_rank(x, among=rolling_count(~isnan(close), 20) == 20)`"]))
    return _poison(loc)


def has_next(x=None) -> Expr:
    """Always an error (W0107): whether an instrument has a next row is lookahead."""
    return _survivorship("has_next")


def is_last_bar(x=None) -> Expr:
    """Always an error (W0107): "this is the instrument's last bar" is lookahead."""
    return _survivorship("is_last_bar")


def will_delist(x=None) -> Expr:
    """Always an error (W0107): selecting instruments by their delisting is survivorship bias."""
    return _survivorship("will_delist")


# ---------------------------------------------------------------------------
# Adjusted prices (design 0020)
# ---------------------------------------------------------------------------
# The compiler pushes one context per trace: ``{"k": the index the `actions` event input will take, "close": the
# raw close input or None, "uses": [locs of `adjusted()` / `as_traded()` calls], "cache": {}}``. The adjustment
# factors are `ev` reads of that input (kind ``ADJUST``, events.py); the compiler adds the input only if a call
# used them, so a program without `adjusted()` compiles exactly as before (D10).
_ADJUST: list[dict] = []


def adjusted_misplaced(what: str, ty: Type, loc, why: str | None = None) -> Diagnostic:
    """W0215, the one builder: an adjusted quantity (``ty``) where a price that traded is needed (design 0020, D3,
    §5): an order level, a strategy input, ``retick``, a signal's output."""
    if ty.vendor:
        hints = ["load raw prices and an actions table (`weir.actions.unadjust` turns the vendor's bars back): Weir "
                 "then derives the adjustment, and the broker trades what traded",
                 "adjust inside the signal where a ratio is wanted: `adjusted(close)`"]
    else:
        hints = ["`as_traded(x)` turns it back into a price in the shares trading on that bar",
                 "or use a ratio, which has no scale: `adjusted(close) / lag(adjusted(close), 1)`, or "
                 "`from_entry(-0.02)` for an order level"]
    if ty.is_point:
        hints = (["load the contracts' raw prices and a table of their rolls: Weir then derives the adjustment "
                  "(`adjusted(close, method=\"difference\")`), and the broker trades what traded"] if ty.vendor else
                 ["`as_traded(x)` turns it back into a price of the contract trading on that bar",
                  "or use a difference, which has no offset: `p - lag(p, 1)` is a price"])
    noun = "volume" if ty.unadjusted() == Volume else "price"
    return Diagnostic("W0215", f"{what} is {'a' if ty.is_point else 'an'} `{ty.name}`, but it needs a {noun} that traded", loc,
                      why or "adjusted", hints)


def _adj_misuse(message, loc, label, hints) -> Expr:
    report(Diagnostic("W0216", message, loc, label, hints))
    return _poison(loc)


def _adjust_read(ctx, channel, ty, loc) -> Expr:
    """A read of the adjust kernel's ``channel`` (``events.ADJUST_CHANNELS``)."""
    from .events import ADJUST
    key = ("read", channel)
    if key not in ctx["cache"]:
        ctx["cache"][key] = Expr("ev", (), (float(ctx["k"]), float(ADJUST), -1.0, float(channel), 0.0), ty, loc)
    return ctx["cache"][key]


def dividend_factor(d, prev, step):
    """A dividend's factor on its row (design 0020, §4.3), elementwise on floats or numpy arrays: ``1 - D / (prev /
    step)``, with ``D`` the cash per share due on the row, ``prev`` the previous raw close and ``step`` the row's
    split and roll step (q / roll, 1 when none). ``D`` is per share trading on the row, so a split taking effect on
    the same row first puts the previous close in the new shares (``prev / step``). The compiled program
    (``_m_cash``) and the runtime check (W0218) compute it with these operations in this order, so they agree to
    the bit; it is applied only where it is finite and positive."""
    return 1.0 - d / (prev / step)


def _m_cash(ctx, loc) -> Expr:
    """``M_cash(t)``: the product of the dividends' factors (``dividend_factor``) over the rows since the lane's
    first (§4.3); 1 on a row with none. A factor that isn't finite and positive (a dividend at or above the
    previous close, or no previous close) is left out, so it damages that row's return only, never the rows
    after it; the backtest and live warn W0218 for it."""
    if "m_cash" not in ctx["cache"]:
        _LEVEL_EXEMPT[0] += 1
        try:
            ctx["cache"]["m_cash"] = _m_cash_node(ctx, loc)
        finally:
            _LEVEL_EXEMPT[0] -= 1
    return ctx["cache"]["m_cash"]


def _m_cash_node(ctx, loc) -> Expr:
    """``_m_cash``'s nodes; the previous raw close is carried across rows here by the lowering itself (W0240's
    exemption)."""
    from .events import CASH, STEP
    close = _as_float(ctx["close"], loc)
    d = _adjust_read(ctx, CASH, Price, loc)
    prev = Expr("lag", (Expr("ffill", (close,), (), Price, loc),), (1.0,), Price, loc)
    basis = Expr("div", (prev, _adjust_read(ctx, STEP, Ratio, loc)), (), Price, loc)
    one = Expr("const", (), (1.0,), Ratio, loc)
    f = Expr("sub", (one, Expr("div", (d, basis), (), Ratio, loc)), (), Ratio, loc)
    f = Expr("where", (Expr("isnan", (f,), (), Bool, loc), one, f), (), Ratio, loc)  # no previous close
    ok = Expr("and", (Expr("gt", (f, Expr("const", (), (0.0,), Ratio, loc)), (), Bool, loc),
                      Expr("lt", (f, Expr("const", (), (math.inf,), Ratio, loc)), (), Bool, loc)), (), Bool, loc)
    return Expr("cumprod", (Expr("where", (ok, f, one), (), Ratio, loc),), (), Ratio, loc)


def _adjust_ctx(fname, loc):
    if not _ADJUST:
        report(Diagnostic("W0216", f"`{fname}` is only available inside a signal, strategy or portfolio", loc, fname, []))
        return None
    ctx = _ADJUST[-1]
    ctx["uses"].append(loc)
    return ctx


def _one_method(ctx, method, loc) -> bool:
    """A program adjusts its rolls one way, by ratio or by difference: its actions table holds one kind of roll
    (design 0020, phase 5). False after a W0216."""
    if ctx.setdefault("method", method) == method:
        return True
    if ctx.setdefault("mixed", loc) is not loc:
        return False  # reported once per program
    _adj_misuse("a program adjusts by ratio or by difference, not both", loc, f"method=\"{method}\"",
                ["its `actions` table gives each roll as a ratio (new / old) or as a gap (new - old): use one "
                 "`method=` in every `adjusted()`, or two programs"])
    return False


def adjusted(x, dividends: bool = False, method: str = "ratio") -> Expr:
    """The adjusted value of a raw price or volume (design 0020): ``x / M(t)`` for a price, ``x · M_split(t)``
    for a volume, where ``M(t)`` is the product of the adjustment factors that have taken effect by the row
    (``1 / q`` for a split of ``q`` new shares per old, ``new / old`` for a roll, and with ``dividends=True``
    ``1 - D / previous close`` for a cash dividend ``D``), starting at 1 at each instrument's first row.

    Causal: a factor applies from the first row at or after its effective time on which it is known (design
    0023's rule). Its type is ``adjusted price`` (or ``adjusted volume``): ratios and returns of it are ordinary
    ratios, the same whatever date the data was adjusted to, and anything that would read its level as a price
    is refused (W0214, W0215). ``as_traded(x)`` turns it back into a price in the shares trading on that
    bar.

    ``method="difference"`` is for futures whose rolls are given as price gaps (Panama adjustment): ``x - G(t)``,
    where ``G(t)`` is the sum of the gaps ``new - old`` of the rolls that have taken effect by the row, starting at 0.
    Its type is ``back-adjusted price``, a price up to an offset: a difference of two is a ``Price``, a price shifts
    one, averages of it are back-adjusted prices and two compare, but it has no ratio, logarithm or fixed level
    (W0214). Its actions table holds difference rolls only.

    The program gains an event input, ``actions``: ``backtest(..., actions=table)`` (``weir.actions``) and
    ``live.event("actions", instrument, known_at=..., effective=..., split=...)`` feed it."""
    loc = caller_loc()
    ctx = _adjust_ctx("adjusted", loc)
    x = _need_series(x, "adjusted", loc)
    if ctx is None or x is None:
        return _poison(loc)
    if not isinstance(dividends, (bool, np.bool_)):
        return _adj_misuse(f"`dividends=` of `adjusted` must be True or False, found {dividends!r}", loc,
                           "dividends=", ["`adjusted(close, dividends=True)` adjusts for cash dividends too"])
    if not isinstance(method, str) or method not in ("ratio", "difference"):
        return _adj_misuse(f"`method=` of `adjusted` must be \"ratio\" or \"difference\", found {method!r}", loc,
                           "method=", ["`\"ratio\"` (the default) multiplies by the rolls' new / old; `\"difference\"` "
                                       "subtracts their gaps, new - old (Panama)"])
    base = x.ty if x.ty.tick is None else Price
    if x.ty.adjusted:
        return _adj_misuse(f"`adjusted` of `{x.ty.name}`: the value is already adjusted", loc, "already adjusted",
                           ["`adjusted()` takes a raw `Price` or `Volume`; a vendor's adjusted series is turned "
                            "back into raw prices with `weir.actions.unadjust` before the signal"])
    if base not in (Price, Volume):
        return _adj_misuse(f"`adjusted` takes a raw price or volume, found `{x.ty.name}`", loc,
                           f"this is {x.ty.name}", ["a ratio has no scale to adjust: use it as it is"])
    if method == "difference":
        if ctx.get("chain"):
            return _adj_misuse("`adjusted(..., method=\"difference\")` in a program that trades a futures chain", loc,
                               "method=", ["a chain's rolls are ratios (design 0038): use `adjusted(close)`"])
        if base == Volume or dividends:
            what = "of a volume" if base == Volume else "with `dividends=True`"
            return _adj_misuse(f"`adjusted(..., method=\"difference\")` {what}: it moves futures prices by their rolls' "
                               "gaps only", loc, "method=", ["a roll leaves the volume alone: use `volume` itself"
                                                             if base == Volume else "a future pays no dividend: drop "
                                                             "`dividends=`"])
    if not _one_method(ctx, method, loc):
        return _poison(loc)
    if base == Volume and dividends:
        return _adj_misuse("`adjusted(volume, dividends=True)`: a dividend doesn't change the share count", loc,
                           "dividends=True", ["adjust the volume for splits only: `adjusted(volume)`"])
    if dividends and ctx["close"] is None:
        return _adj_misuse("`adjusted(..., dividends=True)` needs the signal's raw `close: Price` input", loc,
                           "no close", ["a dividend's factor is `1 - D / previous close`, from the instrument's "
                                        "own raw close: add an input `close: Price`"])
    from .events import GAP, ROLL, SPLIT
    x = _as_float(x, loc)
    if method == "difference":
        return Expr("sub", (x, _adjust_read(ctx, GAP, Price, loc)), (), BACK_ADJUSTED, loc)
    q = _adjust_read(ctx, SPLIT, Ratio, loc)
    if base == Volume:  # volume / prod q: `adjusted volume`, volume / adj_split
        return Expr("div", (x, q), (), Volume / Type.unit(adj_split=1), loc)
    r = _adjust_read(ctx, ROLL, Ratio, loc)
    scaled = Expr("mul", (x, q), (), Price, loc)
    if not dividends:
        return Expr("div", (scaled, r), (), Price * SPLIT_ADJ, loc)
    rolled = Expr("div", (scaled, r), (), Price, loc)
    return Expr("div", (rolled, _m_cash(ctx, loc)), (), Price * CASH_ADJ, loc)


def as_traded(x) -> Expr:
    """An adjusted value as a price in the shares trading on that row (design 0020): ``x`` multiplied by ``M(t)`` raised
    to the exponents it carries, so ``as_traded(ema(adjusted(close), 20))`` is the 20-row EMA across splits as a
    chart drawn on that row shows it. Causal, since ``M(t)`` is known at the row, and accepted wherever a price
    that traded is (a stop, a fixed level). A back-adjusted price (``method="difference"``) comes back as ``x + G(t)``,
    in the contract trading on that row. ``as_traded(adjusted(close))`` is ``close`` up to one rounding: use
    ``close`` itself where the raw value is meant."""
    loc = caller_loc()
    ctx = _adjust_ctx("as_traded", loc)
    x = _need_series(x, "as_traded", loc)
    if ctx is None or x is None:
        return _poison(loc)
    if x.ty.vendor:
        report(Diagnostic("W0215", f"`as_traded` of `{x.ty.name}`: Weir doesn't know the factors a vendor applied",
                          loc, "adjusted by the vendor",
                          ["give the contracts' raw prices and a table of their rolls in `actions=`, and derive the "
                           "adjustment: `adjusted(close, method=\"difference\")`"] if x.ty.is_point else
                          ["give raw prices and `actions=` so Weir can derive the adjustment: "
                           "`weir.actions.unadjust(bars, actions, as_of=...)` turns the vendor's bars back"]))
        return _poison(loc)
    if not x.ty.adjusted:
        return _adj_misuse(f"`as_traded` of `{x.ty.name}`: nothing to convert", loc, "not adjusted",
                           ["`as_traded(x)` takes a value derived with `adjusted()`; a raw price already is in the "
                            "shares that trade"])
    from .events import GAP, ROLL, SPLIT
    if x.ty.is_point:
        if not _one_method(ctx, "difference", loc):
            return _poison(loc)
        return Expr("add", (x, _adjust_read(ctx, GAP, Price, loc)), (), Price, loc)
    exps = x.ty.adj()
    out = x
    factors = ((exps.get("adj_split", 0), lambda: _adjust_read(ctx, SPLIT, Ratio, loc), True),
               (exps.get("adj_roll", 0), lambda: _adjust_read(ctx, ROLL, Ratio, loc), False),
               (exps.get("adj_cash", 0), lambda: _m_cash(ctx, loc), False))
    for k, factor, inverse in factors:
        if k != 0:
            # M_split = 1 / prod q, M_roll = prod roll, M_cash: multiply by M^k
            out = _times_power(out, factor(), -k if inverse else k, loc)
    out.ty = x.ty.unadjusted()
    return out


def _times_power(x: Expr, f: Expr, k, loc) -> Expr:
    """``x · f^k``: whole exponents by repeated ``*`` or ``/`` (exact, the same bits in every engine), others by
    ``pow``."""
    if k.denominator != 1:
        return Expr("mul", (x, Expr("pow", (f,), (float(k),), Ratio, loc)), (), Ratio, loc)
    for _ in range(abs(k.numerator)):
        x = Expr("mul" if k > 0 else "div", (x, f), (), Ratio, loc)
    return x
