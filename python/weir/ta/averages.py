"""Moving averages: ``sma``, ``ema``, ``rma`` and ``wma`` (design 0019, §3.5)."""

from __future__ import annotations

from ..expr import ffill, rolling_mean, rolling_weighted, scan, where
from ..expr import ema as _ema
from ..units import Bool
from ._core import indicator, length, ok, series


def seeded(x, n, alpha):
    """``s = alpha * x + (1 - alpha) * s[1]``, seeded with the simple average of
    the first ``n`` values, NaN before it (Pine's ``ta.rma`` recursion with any
    ``alpha``). ``x`` is a plain numeric series and ``n`` a checked length.

    A NaN ``x`` after the seed makes the output NaN for that bar and keeps the
    state, as Weir's ``ema`` does; Pine's manual would re-seed after ``n`` clean
    bars (§3.5)."""
    seed = ffill(rolling_mean(x, n))  # NaN until the first full window, then never NaN
    keep = 1.0 - alpha

    def step(is_seeded, s):
        return True, where(is_seeded, alpha * x + keep * s, seed)

    _, s = scan((False, 0.0), step, unit=(Bool, x.ty))
    return s


@indicator()
def sma(x, n):
    """Simple moving average: the mean of the last ``n`` bars.

    **Convention:** TradingView's ``ta.sma(source, length)``.
    **Warm-up:** NaN until ``n`` bars have been seen (first value on bar ``n - 1``).
    **NaN:** NaN while a NaN is among the last ``n`` bars.
    **Reference test:** ``tests/test_ta.py``: TradingView's export, the Pine transcription, TA-Lib ``SMA``."""
    x, n = series(x, "sma"), length(n, "sma")
    if not ok(x, n):
        return None
    return rolling_mean(x, n)


@indicator()
def ema(x, n):
    """Exponential moving average, ``alpha = 2 / (n + 1)``, seeded with the first value.

    **Convention:** TradingView's ``ta.ema(source, length)``, as the reference
    manual's ``pine_ema`` writes it: ``na(sum[1]) ? src : alpha * src + (1 - alpha) * nz(sum[1])``.
    It is Weir's ``ema(x, n)``, bit for bit.
    **Warm-up:** none: the first value is the first non-NaN input.
    **NaN:** a NaN input gives NaN on that bar and the average carries on unchanged
    (the manual would restart from the next value).
    **Reference test:** ``tests/test_ta.py``: TradingView's export, the Pine transcription."""
    x, n = series(x, "ema"), length(n, "ema")
    if not ok(x, n):
        return None
    return _ema(x, n)


@indicator()
def rma(x, n):
    """Wilder's moving average (RMA, SMMA): ``alpha = 1 / n``, seeded with the
    simple average of the first ``n`` values.

    **Convention:** TradingView's ``ta.rma(source, length)``, the reference manual's
    ``pine_rma``: ``na(sum[1]) ? ta.sma(src, length) : alpha * src + (1 - alpha) * nz(sum[1])``.
    **Warm-up:** NaN until the first window of ``n`` bars without NaN (first value
    on bar ``n - 1`` of a gap-free series), which is the simple average.
    **NaN:** after the seed, a NaN input gives NaN on that bar and the average carries
    on unchanged (the manual would re-seed after ``n`` clean bars).
    **Reference test:** ``tests/test_ta.py``: TradingView's export, the Pine
    transcription, TA-Lib (``ATR`` on TA-Lib's own true range is this average)."""
    x, n = series(x, "rma"), length(n, "rma")
    if not ok(x, n):
        return None
    return seeded(x, n, 1.0 / n)


def wma_weights(n):
    """Pine's ``ta.wma`` weights, oldest first: ``1 … n``, each divided by ``n (n + 1) / 2``."""
    total = n * (n + 1) // 2
    return [k / total for k in range(1, n + 1)]


@indicator()
def wma(x, n):
    """Linearly weighted moving average: weight ``n`` on this bar, ``n - 1`` on the
    one before, … ``1`` on the oldest, normalised.

    **Convention:** TradingView's ``ta.wma(source, length)``. The weights are
    divided by their sum once, at compile time (``rolling_weighted``); Pine's manual
    divides the weighted sum, so values agree to rounding (§3.4).
    **Warm-up:** NaN until ``n`` bars have been seen (first value on bar ``n - 1``).
    **NaN:** NaN while a NaN is among the last ``n`` bars.
    **Reference test:** ``tests/test_ta.py``: TradingView's export, the Pine transcription, TA-Lib ``WMA``."""
    x, n = series(x, "wma"), length(n, "wma")
    if not ok(x, n):
        return None
    return rolling_weighted(x, wma_weights(n))
