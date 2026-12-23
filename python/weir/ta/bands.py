"""True range, ATR, standard deviation and bands: ``tr``, ``atr``, ``stdev``,
``bb`` and ``kc`` (design 0019, §3.6).

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ta``.
"""

from __future__ import annotations

import math
from typing import NamedTuple

from ..expr import (Expr, ema, isnan, lag, maximum, rolling_max, rolling_mean, rolling_min, rolling_std,
                    rolling_weighted, where)
from ._core import bar_count, choice, flag, indicator, number, ok, series
from ._core import series as as_series
from .averages import seeded, wma_weights


class Bands(NamedTuple):
    """A band indicator's three lines, in Pine's order: ``mid, upper, lower = ta.bb(close, 20, 2)``."""
    mid: Expr
    upper: Expr
    lower: Expr


def true_range(high, low, close, handle_na):
    pc = lag(close, 1)
    full = maximum(maximum(high - low, abs(high - pc)), abs(low - pc))
    return where(isnan(pc), high - low, full) if handle_na else full


def within_snap(x, n):
    """True where every value of the last ``n`` is within 1e-10 of their mean: there Pine's
    ``ta.stdev``, whose ``SUM`` snaps each deviation within 1e-10 to 0, is exactly 0
    (NaN while a NaN is among them)."""
    mean = rolling_mean(x, n)
    return (rolling_max(x, n) - mean <= SNAP) & (mean - rolling_min(x, n) <= SNAP)


SNAP = 1e-10  # the reference manual's `isZero` tolerance in `ta.stdev`


def biased_stdev(x, n):
    """The population std, 0 where the whole window is within 1e-10 of its mean."""
    if n == 1:  # one value: no spread (rolling_std, the sample std, is NaN there)
        return x - x
    return where(within_snap(x, n), x - x, rolling_std(x, n) * math.sqrt((n - 1) / n))


def unbiased_stdev(x, n):
    return where(within_snap(x, n), x - x, rolling_std(x, n))


@indicator()
def tr(high, low, close, handle_na=False):
    """True range: ``max(high - low, |high - close[1]|, |low - close[1]|)``.

    **Convention:** TradingView's ``ta.tr(handle_na)``. With ``handle_na=False`` (the
    default, as Pine's bare ``ta.tr``, which is ``ta.tr(false)``) it is NaN when the
    previous close is NaN, so on the first bar; with ``True`` (``ta.tr(true)``, which
    ``ta.atr`` uses) it is ``high - low`` there. Pine reads the chart's high, low and
    close; here they are the first three arguments.
    **Warm-up:** the first bar is NaN with ``handle_na=False``; none with ``True``.
    **NaN:** NaN when this bar's high or low is NaN.
    **Reference test:** ``tests/test_ta.py``: TradingView's export when one is present, the Pine transcription, TA-Lib ``TRANGE``."""
    high, low, close = series(high, "tr"), series(low, "tr"), series(close, "tr")
    handle_na = flag(handle_na, "tr", "handle_na")
    if not ok(high, low, close, handle_na):
        return None
    return true_range(high, low, close, handle_na)


@indicator()
def atr(high, low, close, length):
    """Average true range: ``ta.rma(ta.tr(true), length)``.

    **Convention:** TradingView's ``ta.atr(length)``. The first bar's true range is
    ``high - low``, so the first value is on bar ``length - 1``, one bar before TA-Lib's.
    **Warm-up:** NaN until ``length`` bars (first value on bar ``length - 1``), the mean of the first ``length`` true ranges.
    **NaN:** as ``ta.rma``: a NaN bar gives NaN and the average carries on.
    **Unverified** against TradingView's built-ins: the NaN rule (``ta.rma``'s), and ``ta.atr``'s
    use of ``ta.tr(true)``, which the Pine script checks on a chart's own bars.
    **Reference test:** ``tests/test_ta.py``: TradingView's export when one is present (and a check of ``ta.atr``
    against this definition on the chart's own bars), the Pine transcription."""
    high, low, close = series(high, "atr"), series(low, "atr"), series(close, "atr")
    n = bar_count(length, "atr")
    if not ok(high, low, close, n):
        return None
    return seeded(true_range(high, low, close, True), n, 1.0 / n)


@indicator()
def stdev(source, length, biased=True):
    """Standard deviation over the last ``length`` bars.

    **Convention:** TradingView's ``ta.stdev(source, length, biased)``. ``biased=True``
    (Pine's default) is the population std, dividing by ``length``: ``rolling_std(source, length)``
    (the sample std, dividing by ``length - 1``) times ``sqrt((length - 1) / length)``.
    ``biased=False`` is ``rolling_std`` (``length`` at least 2). Pine's manual sums the
    squared deviations from the mean, snapping each deviation within 1e-10 to 0.
    Here both are exactly 0 where every value of the window is within 1e-10 of the
    mean (a window of equal prices, where ``rolling_std``'s running update would
    leave about 1e-8 of the price). A window where only some deviations are that
    small isn't snapped: those terms add at most 1e-20 each to the sum of squares.
    **Warm-up:** NaN until ``length`` bars have been seen.
    **NaN:** NaN while a NaN is among the last ``length`` bars.
    **Reference test:** ``tests/test_ta.py``: TradingView's export when one is present, the Pine transcription, TA-Lib ``STDDEV``."""
    x, n = series(source, "stdev"), bar_count(length, "stdev")
    biased = flag(biased, "stdev", "biased")
    if not ok(x, n, biased):
        return None
    return biased_stdev(x, n) if biased else unbiased_stdev(x, n)


_BB_MA = ("sma", "ema", "rma", "wma")


@indicator(Bands)
def bb(series, length=20, mult=2.0, ma="sma"):
    """Bollinger bands: ``mid = ma(series, length)``, ``mid ± mult · ta.stdev(series, length)`` (population std).

    **Convention:** TradingView's ``ta.bb(series, length, mult)``, whose basis is the
    SMA. ``ma=`` is the basis of TradingView's Bollinger Bands indicator dialog:
    ``"sma"`` (the default), ``"ema"``, ``"rma"`` (SMMA) or ``"wma"``; the deviation is
    always the population std of ``series``. Not ``rolling_std``, which is the sample std.
    **Warm-up:** NaN until ``length`` bars have been seen.
    **NaN:** NaN while a NaN is among the last ``length`` bars.
    **Reference test:** ``tests/test_ta.py``: TradingView's export when one is present, the Pine transcription, TA-Lib ``BBANDS``.
    Returns ``Bands(mid, upper, lower)``."""
    x, n = as_series(series, "bb"), bar_count(length, "bb")
    mult = number(mult, "bb", "mult")
    ma = choice(ma, _BB_MA, "bb", "ma")
    if not ok(x, n, mult, ma):
        return None
    mid = (rolling_mean(x, n) if ma == "sma" else ema(x, n) if ma == "ema" else seeded(x, n, 1.0 / n)
           if ma == "rma" else rolling_weighted(x, wma_weights(n)))
    dev = mult * biased_stdev(x, n)
    return Bands(mid, mid + dev, mid - dev)


@indicator(Bands)
def kc(high, low, close, length=20, mult=2.0, use_true_range=True, series=None):
    """Keltner channels: ``mid = ta.ema(series, length)``, ``mid ± mult · ta.ema(range, length)``.

    **Convention:** TradingView's ``ta.kc(series, length, mult, useTrueRange)``. The
    range is the true range (Pine's ``ta.tr``, NaN on the first bar) with
    ``use_true_range=True``, else ``high - low``. ``series`` is Pine's first argument,
    by default ``close``. Pine reads the chart's high, low and close; here they are the
    first three arguments, so ``ta.kc(close, 20, 2)`` ports as
    ``ta.kc(high, low, close, 20, 2)`` (or ``series=`` for another basis). Both averages
    are ``ta.ema``, seeded with their first value.
    **Warm-up:** none for the basis; the bands start on the second bar with the true range.
    **NaN:** as ``ta.ema``.
    **Unverified** against TradingView's built-ins: ``ta.ema``'s seed and NaN rule.
    **Reference test:** ``tests/test_ta.py``: TradingView's export when one is present (and a check of
    ``ta.kc`` against this definition on the chart's own bars), the Pine transcription.
    Returns ``Bands(mid, upper, lower)``."""
    high, low, close = as_series(high, "kc"), as_series(low, "kc"), as_series(close, "kc")
    src = close if series is None else as_series(series, "kc")
    n, mult = bar_count(length, "kc"), number(mult, "kc", "mult")
    use_true_range = flag(use_true_range, "kc", "use_true_range")
    if not ok(high, low, close, src, n, mult, use_true_range):
        return None
    mid = ema(src, n)
    span = true_range(high, low, close, False) if use_true_range else high - low
    width = ema(span, n) * mult
    return Bands(mid, mid + width, mid - width)
