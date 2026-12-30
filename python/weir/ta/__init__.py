"""``weir.ta``: TradingView-style indicators written in Weir (design 0019, D8 to D11).

    from weir import ta

    @signal
    def port(high: Price, low: Price, close: Price) -> {"rsi": Ratio, "atr": Price, "upper": Price}:
        mid, upper, lower = ta.bb(close, 20, 2.0)        # as Pine's ta.bb
        return {"rsi": ta.rsi(close, 14), "atr": ta.atr(high, low, close, 14), "upper": upper}

Each function builds ordinary Weir expressions from public operators, so it runs
on both engines, backtest and live alike, and adds nothing to the IR: a saved
program holds the expanded formula, not a call.

**Conventions.** An indicator is a formula plus a convention (its seed, its
warm-up, what it does on a flat start). Every function follows TradingView's
``ta.*`` by default, and its docstring names the convention (Pine's reference
manual, or where it differs, such as RSI's flat start, what TradingView computes),
the warm-up, what a NaN input does and the reference it is tested against.
``convention=`` picks another convention; this release has ``"tradingview"`` only
(TA-Lib's and pandas' follow, D9). Parameters have Pine's names and order (snake_case
for its camelCase ones, such as ``use_true_range``).

**References.** Each function is checked against a transcription of Pine's reference
manual and, where the definitions agree, against TA-Lib. It is **not yet checked
against TradingView's own values**: ``tests/fixtures/ta/tradingview_reference.pine``
plots them, and the tests compare an export of it when one is present. Three choices
depart from the manual, and each docstring that inherits one says so:

- ``ta.rsi`` is 100 on a flat start (the RSI indicator script's ``down == 0 ? 100``
  guard); the manual's ``pine_rsi`` gives ``na`` there.
- ``ta.cci`` is NaN on a window of equal values (0 / 0, the mean being exact); the
  manual's pseudo-code gives ±66.67 there.
- After the warm-up, a NaN input gives NaN on its bar and ``ta.ema`` and ``ta.rma``
  carry on (design 0019, §3.5); the manual's recursion restarts.

**Frozen definitions.** Each definition's compiled program, outputs and default
arguments are golden files (``tests/golden/ta/``), so no change to one goes unseen.
Until the first release that ships ``weir.ta``, a definition may still be corrected,
with the owner's approval, by re-pinning its goldens. From that release on it never
changes: a definition found wrong keeps its output, every call to it warns **W0920**
at compile time and names the corrected convention, which a program opts into with
``convention=``. One exception was made before 1.0, allowed by the owner on 25 December
2026: ``stoch_kd``'s outputs moved by one last digit on 16 values, when windows of equal
values became exact (design 0019, §13).

**Clocks.** Every function takes ``on=`` and passes it to every stateful op it
builds: ``ta.rsi(day.last(close), 14)`` is a daily RSI (design 0018).

Functions whose high, low and close Pine reads from the chart (``tr``, ``atr``,
``kc``, ``dmi``) take them as arguments here, in that order.

**Public** (design 0042): the names in ``__all__``. Everything else in this package is
private and may change in any release.
"""

from ._core import CONVENTIONS, DEFAULT, SUPERSEDED
from .averages import ema, rma, sma, wma
from .bands import Bands, atr, bb, kc, stdev, tr
from .oscillators import MACD, Stoch, cci, macd, rsi, stoch, stoch_kd
from .statistics import percentile_nearest_rank
from .trend import DMI, dmi

# The library's version, printed by `explain()` for programs that use it. It
# names the set of definitions; a definition, once released, never changes.
__version__ = "1"

__all__ = ["sma", "ema", "rma", "wma", "tr", "atr", "stdev", "bb", "kc", "rsi", "macd", "stoch", "stoch_kd", "cci",
           "dmi", "percentile_nearest_rank", "Bands", "MACD", "Stoch", "DMI", "CONVENTIONS", "DEFAULT", "SUPERSEDED",
           "__version__"]
