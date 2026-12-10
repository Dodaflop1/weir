"""True range, ATR, standard deviation and bands: ``tr``, ``atr``, ``stdev``,
``bb`` and ``kc`` (design 0019, §3.6)."""

from __future__ import annotations

import math
from typing import NamedTuple

from ..expr import (Expr, ema, isnan, lag, maximum, rolling_max, rolling_mean, rolling_min, rolling_std,
                    rolling_weighted, where)
from ._core import choice, flag, indicator, length, number, ok, series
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


def constant(x, n):
    """True where the last ``n`` values are all equal (NaN while a NaN is among them)."""
    return rolling_max(x, n) == rolling_min(x, n)


def biased_stdev(x, n):
    """The population std, exactly 0 on a constant window (as Pine's ``ta.stdev``, whose
    sum snaps deviations within 1e-10 to 0; ``rolling_std``'s running update can
    leave an ulp-sized variance there, whose root is about 1e-8 of the price)."""
    if n == 1:  # one value: no spread (rolling_std, the sample std, is NaN there)
        return x - x
    return where(constant(x, n), x - x, rolling_std(x, n) * math.sqrt((n - 1) / n))


def unbiased_stdev(x, n):
    return where(constant(x, n), x - x, rolling_std(x, n))


@indicator()
def tr(high, low, close, handle_na=True):
    """True range: ``max(high - low, |high - close[1]|, |low - close[1]|)``.

    **Convention:** TradingView's ``ta.tr(handle_na)``. With ``handle_na=True`` (the
    default, ``ta.tr(true)``, which ``ta.atr`` uses) it is ``high - low`` when the
    previous close is NaN, so on the first bar; with ``False`` (Pine's ``ta.tr``
    variable) it is NaN there.
    **Warm-up:** none with ``handle_na=True``; the first bar is NaN with ``False``.
    **NaN:** NaN when this bar's high or low is NaN.
    **Reference test:** ``tests/test_ta.py``: TradingView's export, the Pine transcription, TA-Lib ``TRANGE``."""
    high, low, close = series(high, "tr"), series(low, "tr"), series(close, "tr")
    handle_na = flag(handle_na, "tr", "handle_na")
    if not ok(high, low, close, handle_na):
        return None
    return true_range(high, low, close, handle_na)


@indicator()
def atr(high, low, close, n):
    """Average true range: ``ta.rma(ta.tr(true), n)``.

    **Convention:** TradingView's ``ta.atr(length)``. The first bar's true range is
    ``high - low``, so the first value is on bar ``n - 1``, one bar before TA-Lib's.
    **Warm-up:** NaN until ``n`` bars (first value on bar ``n - 1``), the mean of the first ``n`` true ranges.
    **NaN:** as ``ta.rma``: a NaN bar gives NaN and the average carries on.
    **Reference test:** ``tests/test_ta.py``: TradingView's export (and a check of ``ta.atr``
    against this definition on the chart's own bars), the Pine transcription."""
    high, low, close = series(high, "atr"), series(low, "atr"), series(close, "atr")
    n = length(n, "atr")
    if not ok(high, low, close, n):
        return None
    return seeded(true_range(high, low, close, True), n, 1.0 / n)


@indicator()
def stdev(x, n, biased=True):
    """Standard deviation over the last ``n`` bars.

    **Convention:** TradingView's ``ta.stdev(source, length, biased)``. ``biased=True``
    (Pine's default) is the population std, dividing by ``n``: ``rolling_std(x, n)``
    (the sample std, dividing by ``n - 1``) times ``sqrt((n - 1) / n)``.
    ``biased=False`` is ``rolling_std`` (``n`` at least 2). Both are exactly 0 on a
    window of equal values, as Pine's.
    **Warm-up:** NaN until ``n`` bars have been seen.
    **NaN:** NaN while a NaN is among the last ``n`` bars.
    **Reference test:** ``tests/test_ta.py``: TradingView's export, the Pine transcription, TA-Lib ``STDDEV``."""
    x, n = series(x, "stdev"), length(n, "stdev")
    biased = flag(biased, "stdev", "biased")
    if not ok(x, n, biased):
        return None
    return biased_stdev(x, n) if biased else unbiased_stdev(x, n)


_BB_MA = ("sma", "ema", "rma", "wma")


@indicator(Bands)
def bb(x, n=20, mult=2.0, ma="sma"):
    """Bollinger bands: ``mid = ma(x, n)``, ``mid ± mult · ta.stdev(x, n)`` (population std).

    **Convention:** TradingView's ``ta.bb(series, length, mult)``, whose basis is the
    SMA. ``ma=`` is the basis of TradingView's Bollinger Bands indicator dialog:
    ``"sma"`` (the default), ``"ema"``, ``"rma"`` (SMMA) or ``"wma"``; the deviation is
    always the population std of ``x``. Not ``rolling_std``, which is the sample std.
    **Warm-up:** NaN until ``n`` bars have been seen.
    **NaN:** NaN while a NaN is among the last ``n`` bars.
    **Reference test:** ``tests/test_ta.py``: TradingView's export, the Pine transcription, TA-Lib ``BBANDS``.
    Returns ``Bands(mid, upper, lower)``."""
    x, n = series(x, "bb"), length(n, "bb")
    mult = number(mult, "bb", "mult")
    ma = choice(ma, _BB_MA, "bb", "ma")
    if not ok(x, n, mult, ma):
        return None
    mid = (rolling_mean(x, n) if ma == "sma" else ema(x, n) if ma == "ema" else seeded(x, n, 1.0 / n)
           if ma == "rma" else rolling_weighted(x, wma_weights(n)))
    dev = mult * biased_stdev(x, n)
    return Bands(mid, mid + dev, mid - dev)


@indicator(Bands)
def kc(high, low, close, n=20, mult=2.0, use_true_range=True, source=None):
    """Keltner channels: ``mid = ta.ema(source, n)``, ``mid ± mult · ta.ema(range, n)``.

    **Convention:** TradingView's ``ta.kc(series, length, mult, useTrueRange)``. The
    range is the true range (Pine's ``ta.tr``, NaN on the first bar) with
    ``use_true_range=True``, else ``high - low``. ``source`` is Pine's ``series``,
    by default ``close``. Both averages are ``ta.ema``, seeded with their first value.
    **Warm-up:** none for the basis; the bands start on the second bar with the true range.
    **NaN:** as ``ta.ema``.
    **Reference test:** ``tests/test_ta.py``: TradingView's export (and a check of
    ``ta.kc`` against this definition on the chart's own bars), the Pine transcription.
    Returns ``Bands(mid, upper, lower)``."""
    high, low, close = series(high, "kc"), series(low, "kc"), series(close, "kc")
    src = close if source is None else series(source, "kc")
    n, mult = length(n, "kc"), number(mult, "kc", "mult")
    use_true_range = flag(use_true_range, "kc", "use_true_range")
    if not ok(high, low, close, src, n, mult, use_true_range):
        return None
    mid = ema(src, n)
    span = true_range(high, low, close, False) if use_true_range else high - low
    width = ema(span, n) * mult
    return Bands(mid, mid + width, mid - width)
