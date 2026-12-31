"""``weir.pine``: strategies written in Pine Script, imported as Weir source (design 0033).

    from weir import pine

    t = pine.translate(open("script.pine", encoding="utf-8").read())
    print(t.report())          # what was refused, and why; the coverage line
    t.source                   # the Weir file's text, or None if the script was refused
    t.make()                   # the strategy, compiled from that text

``weir import-pine script.pine`` does the same from the command line and writes the
file. ``pine.validate`` compares a translation, trade for trade, with TradingView's own
list of trades, exported by you. The importer reads Pine v5 and v6 strategies. What it can't translate
faithfully it refuses, with the line and the reason; it never guesses, and it
never runs or downloads a script.

``known`` and ``hist`` are the two helpers an imported file uses. Their
definitions are frozen: a file means the same under a later Weir.

Weir is not affiliated with TradingView. "Pine Script" is TradingView's trademark.

**Public** (design 0042): the names in ``__all__``. Everything else in this package is
private and may change in any release.
"""

from __future__ import annotations

from ..diagnostics import caller_loc
from ..expr import Expr, _const, fillna, lag
from ..units import Bool
from .importer import Coverage, Translation, translate
from .validate import ExportError, Validation, validate


def known(condition):
    """``condition`` with NaN read as false, as Pine reads a condition on values that are ``na``.

    The result is never NaN, so ``~known(a > b)`` is true while ``a`` warms up, as Pine's ``not (a > b)`` is."""
    if isinstance(condition, bool):
        return _const(condition, Bool, caller_loc())
    return fillna(condition, False)


def hist(x, n, *, on=None):
    """Pine's ``x[n]`` for a constant ``n``: ``x`` itself for 0, else ``lag(x, n)`` (``on=`` is ``lag``'s)."""
    return x if isinstance(x, Expr) and n == 0 else lag(x, n, on=on)


__all__ = ["translate", "Translation", "Coverage", "validate", "Validation", "ExportError", "known", "hist"]
