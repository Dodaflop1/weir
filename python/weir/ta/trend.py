"""Trend strength: ``dmi`` (design 0019, §3.6).

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ta``.
"""

from __future__ import annotations

from typing import NamedTuple

from ..expr import Expr, ffill, isnan, lag, where
from ._core import bar_count, indicator, ok, series
from .averages import seeded
from .bands import true_range


class DMI(NamedTuple):
    """``ta.dmi``'s three lines, in Pine's order: ``plus, minus, adx = ta.dmi(high, low, close, 14, 14)``."""
    plus: Expr
    minus: Expr
    adx: Expr


@indicator(DMI)
def dmi(high, low, close, di_length=14, adx_smoothing=14):
    """Directional movement index: +DI, -DI and ADX, through Wilder's averages.

    ``up = high - high[1]``, ``down = low[1] - low``; ``+DM = up > down and up > 0 ? up : 0``
    and ``-DM`` likewise; ``+DI = fixnan(100 · ta.rma(+DM, di_length) / ta.rma(ta.tr, di_length))``
    (``ta.tr`` NaN on the first bar), ``-DI`` likewise; ``ADX = 100 · ta.rma(|+DI - -DI| /
    (+DI + -DI, or 1 where that is 0), adx_smoothing)``.

    **Convention:** TradingView's ``ta.dmi(diLength, adxSmoothing)``, as its reference
    manual writes it (Wilder's definitions). ``fixnan`` is ``ffill``: a DI that is
    0 / 0 (no range over the window) keeps its last value.
    **Warm-up:** the DIs from bar ``di_length``, the ADX from bar ``di_length + adx_smoothing - 1``.
    **NaN:** NaN in a high or low gives NaN directional movement on that bar and the
    next; the averages carry on and the DIs keep their last value.
    **Unverified** against TradingView's built-ins: the NaN rule (``ta.rma``'s), and that ``ta.dmi``
    follows the manual's definition, which the Pine script checks on a chart's own bars.
    **Reference test:** ``tests/test_ta.py``: TradingView's export when one is present (and a check of
    ``ta.dmi`` against this definition on the chart's own bars), the Pine transcription.
    Returns ``DMI(plus, minus, adx)``."""
    high, low, close = series(high, "dmi"), series(low, "dmi"), series(close, "dmi")
    di, smooth = bar_count(di_length, "dmi", "di_length"), bar_count(adx_smoothing, "dmi", "adx_smoothing")
    if not ok(high, low, close, di, smooth):
        return None
    up = high - lag(high, 1)
    down = lag(low, 1) - low
    plus_dm = where(isnan(up), up, where((up > down) & (up > 0.0), up, 0.0))
    minus_dm = where(isnan(down), down, where((down > up) & (down > 0.0), down, 0.0))
    trur = seeded(true_range(high, low, close, False), di, 1.0 / di)
    plus = ffill(100.0 * seeded(plus_dm, di, 1.0 / di) / trur)
    minus = ffill(100.0 * seeded(minus_dm, di, 1.0 / di) / trur)
    total = plus + minus
    adx = 100.0 * seeded(abs(plus - minus) / where(total == 0.0, 1.0, total), smooth, 1.0 / smooth)
    return DMI(plus, minus, adx)
