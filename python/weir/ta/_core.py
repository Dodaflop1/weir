"""The machinery every ``weir.ta`` function shares: conventions, ``on=``,
argument checks and the frozen-definition warning W0920 (design 0019, D8 to D10).

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ta``.
"""

from __future__ import annotations

import functools
import math
import warnings

from ..diagnostics import Diagnostic, WeirWarning, caller_loc
from ..expr import _ON, _TA_USES, Expr, _as_float, _is_number, _numeric_input, _on_clock, _poison, _window, report

DEFAULT = "tradingview"

# Every convention a definition can follow, with the reference it names. A
# convention is never removed or redefined: a definition found wrong keeps its
# name and output, and the corrected one gets a new name (D10).
CONVENTIONS = {
    "tradingview": "TradingView's `ta.*` built-ins, as Pine Script v6's reference manual defines them",
}

# (function, convention) -> (corrected convention, what the old definition gets wrong).
# A call to an entry here still computes the old definition, and warns W0920 at
# compile time. Empty: no definition of this release has been found wrong.
SUPERSEDED: dict[tuple[str, str], tuple[str, str]] = {}


def _conventions_text() -> str:
    return ", ".join(f'"{c}"' for c in CONVENTIONS)


def _resolve(fname: str, convention, loc) -> str | None:
    """The convention a call follows, else None after a W0301 that lists them. Warns W0920
    for a definition found wrong (D10)."""
    conv = DEFAULT if convention is None else convention
    if not isinstance(conv, str) or conv not in CONVENTIONS:
        report(Diagnostic("W0301", f"unknown convention for `ta.{fname}`: `{convention!r}`", loc,
                          f"convention={convention!r}",
                          [f"one of {_conventions_text()} (the default is \"{DEFAULT}\")"]))
        return None
    fixed = SUPERSEDED.get((fname, conv))
    if fixed is not None:
        corrected, why = fixed
        how = "by default" if convention is None else f'with convention="{conv}"'
        message = (f"W0920: `ta.{fname}` {how} follows a definition found wrong: {why}. Its output is unchanged; "
                   f'write `convention="{corrected}"` for the corrected one (see `weir.explain_error("W0920")`)')
        if loc is not None:
            warnings.warn_explicit(message, WeirWarning, loc.filename, loc.lineno)
        else:
            warnings.warn(message, WeirWarning, stacklevel=3)
    return conv


def indicator(outputs=None):
    """Decorate a ``ta`` function: adds ``convention=`` and ``on=`` (design 0018, D7: every
    stateful op it builds steps on that clock), and records the call for ``explain()``.
    ``outputs`` is the NamedTuple class of a multi-output indicator."""
    def wrap(fn):
        fname = fn.__name__

        @functools.wraps(fn)
        def wrapped(*args, convention=None, on=None, **kwargs):
            loc = caller_loc()

            def poison():
                if outputs is None:
                    return _poison(loc)
                return outputs(*(_poison(loc) for _ in outputs._fields))

            conv = _resolve(fname, convention, loc)
            clock = None
            if on is not None:
                clock = _on_clock(on, loc)
                if clock is None:
                    return poison()
            if conv is None:
                return poison()
            if _TA_USES:
                _TA_USES[-1].add(f"{fname} ({conv})")
            if clock is not None:
                _ON.append(clock)
            try:
                out = fn(*args, **kwargs)
            finally:
                if clock is not None:
                    _ON.pop()
            return poison() if out is None else out

        wrapped.__wrapped_indicator__ = True
        return wrapped
    return wrap


def series(x, fname):
    """``x`` as a numeric series (a ticked price becomes a plain one), else None after a diagnostic."""
    loc = caller_loc()
    x = _numeric_input(x, f"ta.{fname}", loc)
    return None if x is None else _as_float(x, loc)


def bar_count(n, fname, what="length", minimum=1):
    """A bar count, else None after a W0301. Indicators count bars: a duration is refused."""
    return _window(n, f"ta.{fname}", caller_loc(), minimum=minimum, what=what)


def number(v, fname, what):
    """A finite constant number, else None after a W0301."""
    if isinstance(v, Expr) or isinstance(v, bool) or not _is_number(v) or not math.isfinite(float(v)):
        report(Diagnostic("W0301", f"`ta.{fname}` {what} must be a finite constant number, found `{v!r}`",
                          caller_loc(), f"{what} = {v!r}" if not isinstance(v, Expr) else "a series",
                          ["parameters are fixed at compile time"]))
        return None
    return float(v)


def flag(v, fname, what):
    if not isinstance(v, bool):
        report(Diagnostic("W0301", f"`ta.{fname}` {what} must be True or False, found `{v!r}`", caller_loc(),
                          f"{what} = {v!r}", []))
        return None
    return v


def choice(v, options, fname, what):
    if isinstance(v, str) and v in options:
        return v
    listed = ", ".join(f'"{o}"' for o in options)
    report(Diagnostic("W0301", f"unknown `{what}=` of `ta.{fname}`: `{v!r}`", caller_loc(), f"{what}={v!r}",
                      [f"one of {listed}"]))
    return None


def ok(*values) -> bool:
    return all(v is not None for v in values)


__all__ = ["CONVENTIONS", "DEFAULT", "SUPERSEDED", "indicator", "series", "bar_count", "number", "flag", "choice",
           "ok"]
