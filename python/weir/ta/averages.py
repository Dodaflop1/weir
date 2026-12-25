"""Moving averages: ``sma``, ``ema``, ``rma`` and ``wma`` (design 0019, §3.5).

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ta``.
"""

from __future__ import annotations

import math

from ..expr import ffill, rolling_mean, rolling_weighted, scan, where
from ..expr import ema as _ema
from ..units import Bool
from ._core import bar_count, indicator, ok, series


def seeded(x, n, alpha):
    """``s = alpha * x + (1 - alpha) * s[1]``, seeded with the simple average of
    the first ``n`` values, NaN before it (Pine's ``ta.rma`` recursion with any
    ``alpha``). ``x`` is a plain numeric series and ``n`` a checked length.

    A NaN ``x`` after the seed makes the output NaN for that bar and keeps the
    state, as Weir's ``ema`` does; Pine's manual would re-seed after ``n`` clean
    bars (§3.5)."""
    seed = ffill(rolling_mean(x, n))  # NaN until the first full window, then never NaN
    keep = 1.0 - alpha
    if x.ty.is_point:  # a back-adjusted price (design 0020, §4.6): the same average, written with differences

        def step(is_seeded, s):
            return True, where(is_seeded, s + alpha * (x - s), seed)

        _, s = scan((False, math.nan), step, unit=(Bool, x.ty))
        return s

    def step(is_seeded, s):
        return True, where(is_seeded, alpha * x + keep * s, seed)

    _, s = scan((False, 0.0), step, unit=(Bool, x.ty))
    return s


@indicator()
def sma(source, length):
    """Simple moving average: the mean of the last ``length`` bars.

    **Convention:** TradingView's ``ta.sma(source, length)``.
    **Warm-up:** NaN until ``length`` bars have been seen (first value on bar ``length - 1``).
    **NaN:** NaN while a NaN is among the last ``length`` bars.
    **Reference test:** ``tests/test_ta.py``: TradingView's export when one is present, the Pine transcription, TA-Lib ``SMA``."""
    x, n = series(source, "sma"), bar_count(length, "sma")
    if not ok(x, n):
        return None
    return rolling_mean(x, n)


@indicator()
def ema(source, length):
    """Exponential moving average, ``alpha = 2 / (length + 1)``, seeded with the first value.

    **Convention:** TradingView's ``ta.ema(source, length)``, as the reference
    manual's ``pine_ema`` writes it: ``na(sum[1]) ? src : alpha * src + (1 - alpha) * nz(sum[1])``.
    It is Weir's ``ema(source, length)``, bit for bit.
    **Warm-up:** none: the first value is the first non-NaN input.
    **NaN:** a NaN input gives NaN on that bar and the average carries on unchanged.
    This departs from the manual, whose recursion restarts from the next value
    (design 0019, §3.5).
    **Unverified** against TradingView's built-ins: the seed (the manual's first value; some
    ports seed with an SMA) and the NaN rule follow the manual and §3.5 only.
    **Reference test:** ``tests/test_ta.py``: TradingView's export when one is present, the Pine transcription."""
    x, n = series(source, "ema"), bar_count(length, "ema")
    if not ok(x, n):
        return None
    return _ema(x, n)


@indicator()
def rma(source, length):
    """Wilder's moving average (RMA, SMMA): ``alpha = 1 / length``, seeded with the
    simple average of the first ``length`` values.

    **Convention:** TradingView's ``ta.rma(source, length)``, the reference manual's
    ``pine_rma``: ``na(sum[1]) ? ta.sma(src, length) : alpha * src + (1 - alpha) * nz(sum[1])``.
    **Warm-up:** NaN until the first window of ``length`` bars without NaN (first value
    on bar ``length - 1`` of a gap-free series), which is the simple average.
    **NaN:** after the seed, a NaN input gives NaN on that bar and the average carries
    on unchanged. This departs from the manual, which re-seeds after ``length`` clean
    bars (design 0019, §3.5).
    **Unverified** against TradingView's built-ins: the NaN rule.
    **Reference test:** ``tests/test_ta.py``: TradingView's export when one is present, the Pine
    transcription, TA-Lib (``ATR`` on TA-Lib's own true range is this average)."""
    x, n = series(source, "rma"), bar_count(length, "rma")
    if not ok(x, n):
        return None
    return seeded(x, n, 1.0 / n)


def wma_weights(n):
    """Pine's ``ta.wma`` weights, oldest first: ``1 … n``, each divided by ``n (n + 1) / 2``."""
    total = n * (n + 1) // 2
    return [k / total for k in range(1, n + 1)]


@indicator()
def wma(source, length):
    """Linearly weighted moving average: weight ``length`` on this bar, ``length - 1`` on the
    one before, … ``1`` on the oldest, normalised.

    **Convention:** TradingView's ``ta.wma(source, length)``. The weights are
    divided by their sum once, at compile time (``rolling_weighted``); Pine's manual
    divides the weighted sum, so values agree to rounding (§3.4).
    **Warm-up:** NaN until ``length`` bars have been seen (first value on bar ``length - 1``).
    **NaN:** NaN while a NaN is among the last ``length`` bars.
    **Reference test:** ``tests/test_ta.py``: TradingView's export when one is present, the Pine transcription, TA-Lib ``WMA``."""
    x, n = series(source, "wma"), bar_count(length, "wma")
    if not ok(x, n):
        return None
    return rolling_weighted(x, wma_weights(n))
