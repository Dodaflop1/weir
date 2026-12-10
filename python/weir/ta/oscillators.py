"""Oscillators: ``rsi``, ``macd``, ``stoch``, ``stoch_kd`` and ``cci`` (design 0019, §3.6)."""

from __future__ import annotations

from typing import NamedTuple

from ..expr import Expr, ema, lag, maximum, rolling_max, rolling_mean, rolling_meandev, rolling_min, where
from ._core import indicator, length, ok, series
from .averages import seeded


class MACD(NamedTuple):
    """``ta.macd``'s three lines, in Pine's order: ``macd, signal, hist = ta.macd(close, 12, 26, 9)``."""
    macd: Expr
    signal: Expr
    hist: Expr


class Stoch(NamedTuple):
    """The stochastic oscillator's two lines: ``k, d = ta.stoch_kd(close, high, low, 14, 1, 3)``."""
    k: Expr
    d: Expr


@indicator()
def rsi(x, n):
    """Relative strength index, 0 to 100.

    ``up = ta.rma(max(x - x[1], 0), n)``, ``down = ta.rma(max(x[1] - x, 0), n)``, then
    ``down == 0 ? 100 : up == 0 ? 0 : 100 - 100 / (1 + up / down)``.

    **Convention:** TradingView's ``ta.rsi(source, length)``: Wilder's averages
    seeded with a simple average, and **100** when nothing fell over the seed and
    since (a flat start included; TA-Lib gives 50 there).
    **Warm-up:** the first change is on bar 1, so the first value is on bar ``n``.
    **NaN:** a NaN input gives NaN on that bar and on the next (its change), and the
    averages carry on.
    **Reference test:** ``tests/test_ta.py``: TradingView's export (whose series starts
    flat), the Pine transcription, TA-Lib ``RSI`` away from flat starts."""
    x, n = series(x, "rsi"), length(n, "rsi")
    if not ok(x, n):
        return None
    prev = lag(x, 1)
    up = seeded(maximum(x - prev, 0.0), n, 1.0 / n)
    down = seeded(maximum(prev - x, 0.0), n, 1.0 / n)
    return rsi_value(up, down)


def rsi_value(up, down):
    return where(down == 0.0, 100.0, where(up == 0.0, 0.0, 100.0 - 100.0 / (1.0 + up / down)))


@indicator(MACD)
def macd(x, fast=12, slow=26, signal=9):
    """Moving average convergence divergence: ``macd = ta.ema(x, fast) - ta.ema(x, slow)``,
    ``signal = ta.ema(macd, signal)``, ``hist = macd - signal``.

    **Convention:** TradingView's ``ta.macd(source, fastlen, slowlen, siglen)``: EMAs
    seeded with their first value (TA-Lib seeds with an SMA and aligns them at
    ``slow - 1``, so the two differ over the first few hundred bars).
    **Warm-up:** none: every line starts on the first bar.
    **NaN:** as ``ta.ema``.
    **Reference test:** ``tests/test_ta.py``: TradingView's export, the Pine transcription.
    Returns ``MACD(macd, signal, hist)``."""
    x = series(x, "macd")
    fast, slow, signal = length(fast, "macd", "fast length"), length(slow, "macd", "slow length"), \
        length(signal, "macd", "signal length")
    if not ok(x, fast, slow, signal):
        return None
    line = ema(x, fast) - ema(x, slow)
    sig = ema(line, signal)
    return MACD(line, sig, line - sig)


def raw_stoch(source, high, low, n):
    lowest = rolling_min(low, n)
    return 100.0 * (source - lowest) / (rolling_max(high, n) - lowest)


@indicator()
def stoch(source, high, low, n):
    """Stochastic %K, unsmoothed: ``100 · (source - lowest(low, n)) / (highest(high, n) - lowest(low, n))``.

    **Convention:** TradingView's ``ta.stoch(source, high, low, length)``.
    **Warm-up:** NaN until ``n`` bars have been seen.
    **NaN:** NaN while a NaN is among the last ``n`` highs or lows, and where the
    highest high equals the lowest low (0 / 0, Pine's ``na``).
    **Reference test:** ``tests/test_ta.py``: TradingView's export, the Pine transcription, TA-Lib ``STOCHF``."""
    source, high, low = series(source, "stoch"), series(high, "stoch"), series(low, "stoch")
    n = length(n, "stoch")
    if not ok(source, high, low, n):
        return None
    return raw_stoch(source, high, low, n)


@indicator(Stoch)
def stoch_kd(source, high, low, n=14, smooth_k=1, d=3):
    """The stochastic oscillator of TradingView's indicator dialog:
    ``k = ta.sma(ta.stoch(source, high, low, n), smooth_k)``, ``d = ta.sma(k, d)``.

    **Convention:** TradingView's built-in "Stochastic" indicator (%K length 14,
    %K smoothing 1, %D smoothing 3 by default). TA-Lib's ``STOCH`` has other
    defaults (a slow %K): pass its arguments explicitly to compare.
    **Warm-up:** ``k`` from bar ``n + smooth_k - 2``, ``d`` from bar ``n + smooth_k + d - 3``.
    **NaN:** as ``ta.stoch`` and ``ta.sma``.
    **Reference test:** ``tests/test_ta.py``: TradingView's export, the Pine transcription.
    Returns ``Stoch(k, d)``."""
    source, high, low = series(source, "stoch_kd"), series(high, "stoch_kd"), series(low, "stoch_kd")
    n, smooth_k, d = length(n, "stoch_kd"), length(smooth_k, "stoch_kd", "smooth_k"), length(d, "stoch_kd", "d")
    if not ok(source, high, low, n, smooth_k, d):
        return None
    k = rolling_mean(raw_stoch(source, high, low, n), smooth_k)
    return Stoch(k, rolling_mean(k, d))


@indicator()
def cci(x, n=20):
    """Commodity channel index: ``(x - ta.sma(x, n)) / (0.015 · ta.dev(x, n))``, with
    ``ta.dev`` the mean absolute deviation around the window's mean (``rolling_meandev``).

    **Convention:** TradingView's ``ta.cci(source, length)``. TradingView's CCI
    indicator passes ``hlc3``: write ``ta.cci((high + low + close) / 3, 20)``.
    **Warm-up:** NaN until ``n`` bars have been seen.
    **NaN:** NaN while a NaN is among the last ``n`` bars, and on a constant window (0 / 0).
    **Reference test:** ``tests/test_ta.py``: TradingView's export, the Pine transcription, TA-Lib ``CCI``."""
    x, n = series(x, "cci"), length(n, "cci")
    if not ok(x, n):
        return None
    return (x - rolling_mean(x, n)) / (0.015 * rolling_meandev(x, n))
