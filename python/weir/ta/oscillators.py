"""Oscillators: ``rsi``, ``macd``, ``stoch``, ``stoch_kd`` and ``cci`` (design 0019, §3.6).

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ta``.
"""

from __future__ import annotations

from typing import NamedTuple

from ..expr import Expr, ema, lag, maximum, rolling_max, rolling_mean, rolling_meandev, rolling_min, where
from ._core import bar_count, indicator, ok, series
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
def rsi(source, length):
    """Relative strength index, 0 to 100.

    ``up = ta.rma(max(source - source[1], 0), length)``, ``down = ta.rma(max(source[1] - source, 0), length)``,
    then ``down == 0 ? 100 : up == 0 ? 0 : 100 - 100 / (1 + up / down)``.

    **Convention:** TradingView's ``ta.rsi(source, length)``: Wilder's averages
    seeded with a simple average. Where ``down`` is 0 the value is **100** (a flat
    start included), and where only ``up`` is 0 it is 0: the guard of TradingView's
    "Relative Strength Index" indicator script. The reference manual's ``pine_rsi``
    has no guard, so its flat start is 0 / 0, ``na``; TA-Lib gives 50 there. The
    guard is a departure from the manual, chosen as the value TradingView's RSI
    indicator shows.
    **Unverified** against TradingView's built-ins: the flat start (the guard) and the NaN rule (``ta.rma``'s).
    **Warm-up:** the first change is on bar 1, so the first value is on bar ``length``.
    **NaN:** a NaN input gives NaN on that bar and on the next (its change), and the
    averages carry on.
    **Reference test:** ``tests/test_ta.py``: TradingView's export when one is present (whose series starts
    flat), the Pine transcription, TA-Lib ``RSI`` away from flat starts."""
    x, n = series(source, "rsi"), bar_count(length, "rsi")
    if not ok(x, n):
        return None
    prev = lag(x, 1)
    up = seeded(maximum(x - prev, 0.0), n, 1.0 / n)
    down = seeded(maximum(prev - x, 0.0), n, 1.0 / n)
    return rsi_value(up, down)


def rsi_value(up, down):
    return where(down == 0.0, 100.0, where(up == 0.0, 0.0, 100.0 - 100.0 / (1.0 + up / down)))


@indicator(MACD)
def macd(source, fastlen=12, slowlen=26, siglen=9):
    """Moving average convergence divergence: ``macd = ta.ema(source, fastlen) - ta.ema(source, slowlen)``,
    ``signal = ta.ema(macd, siglen)``, ``hist = macd - signal``.

    ``fastlen``, ``slowlen`` and ``siglen`` default to 12, 26 and 9, TradingView's MACD
    indicator's inputs (Pine's ``ta.macd`` has no defaults).

    **Convention:** TradingView's ``ta.macd(source, fastlen, slowlen, siglen)``: EMAs
    seeded with their first value (TA-Lib seeds with an SMA and aligns them at
    ``slowlen - 1``, so the two differ over the first few hundred bars).
    **Warm-up:** none: every line starts on the first bar.
    **NaN:** as ``ta.ema``.
    **Unverified** against TradingView's built-ins: ``ta.ema``'s seed and NaN rule.
    **Reference test:** ``tests/test_ta.py``: TradingView's export when one is present, the Pine transcription.
    Returns ``MACD(macd, signal, hist)``."""
    x = series(source, "macd")
    fast, slow, signal = (bar_count(fastlen, "macd", "fastlen"), bar_count(slowlen, "macd", "slowlen"),
                          bar_count(siglen, "macd", "siglen"))
    if not ok(x, fast, slow, signal):
        return None
    line = ema(x, fast) - ema(x, slow)
    sig = ema(line, signal)
    return MACD(line, sig, line - sig)


def raw_stoch(source, high, low, n):
    lowest = rolling_min(low, n)
    return 100.0 * (source - lowest) / (rolling_max(high, n) - lowest)


@indicator()
def stoch(source, high, low, length):
    """Stochastic %K, unsmoothed: ``100 · (source - lowest(low, length)) / (highest(high, length) - lowest(low, length))``.

    **Convention:** TradingView's ``ta.stoch(source, high, low, length)``.
    **Warm-up:** NaN until ``length`` bars have been seen.
    **NaN:** NaN while a NaN is among the last ``length`` highs or lows, and where the
    highest high equals the lowest low (0 / 0, Pine's ``na``).
    **Reference test:** ``tests/test_ta.py``: TradingView's export when one is present, the Pine transcription, TA-Lib ``STOCHF``."""
    source, high, low = series(source, "stoch"), series(high, "stoch"), series(low, "stoch")
    n = bar_count(length, "stoch")
    if not ok(source, high, low, n):
        return None
    return raw_stoch(source, high, low, n)


@indicator(Stoch)
def stoch_kd(source, high, low, period_k=14, smooth_k=1, period_d=3):
    """The stochastic oscillator of TradingView's indicator dialog:
    ``k = ta.sma(ta.stoch(source, high, low, period_k), smooth_k)``, ``d = ta.sma(k, period_d)``.

    **Convention:** TradingView's built-in "Stochastic" indicator, whose inputs
    ``periodK``, ``smoothK`` and ``periodD`` default to 14, 1 and 3. TA-Lib's ``STOCH`` has other
    defaults (a slow %K): pass its arguments explicitly to compare.
    **Warm-up:** ``k`` from bar ``period_k + smooth_k - 2``, ``d`` from bar ``period_k + smooth_k + period_d - 3``.
    **NaN:** as ``ta.stoch`` and ``ta.sma``.
    **Reference test:** ``tests/test_ta.py``: TradingView's export when one is present, the Pine transcription.
    Returns ``Stoch(k, d)``."""
    source, high, low = series(source, "stoch_kd"), series(high, "stoch_kd"), series(low, "stoch_kd")
    n, smooth_k = bar_count(period_k, "stoch_kd", "period_k"), bar_count(smooth_k, "stoch_kd", "smooth_k")
    d = bar_count(period_d, "stoch_kd", "period_d")
    if not ok(source, high, low, n, smooth_k, d):
        return None
    k = rolling_mean(raw_stoch(source, high, low, n), smooth_k)
    return Stoch(k, rolling_mean(k, d))


@indicator()
def cci(source, length=20):
    """Commodity channel index: ``(source - ta.sma(source, length)) / (0.015 · ta.dev(source, length))``, with
    ``ta.dev`` the mean absolute deviation around the window's mean (``rolling_meandev``).

    **Convention:** TradingView's ``ta.cci(source, length)``. TradingView's CCI
    indicator passes ``hlc3``: write ``ta.cci((high + low + close) / 3, 20)``.
    **Warm-up:** NaN until ``length`` bars have been seen.
    **NaN:** NaN while a NaN is among the last ``length`` bars, and on a window of equal
    values, where the CCI is 0 / 0 because the mean is exact. This departs from the
    manual's pseudo-code, whose ``sum + x[i] / y`` mean is an ulp off there, giving
    ±66.67 (1 / 0.015).
    **Unverified** against TradingView's built-ins: the window of equal values.
    **Reference test:** ``tests/test_ta.py``: TradingView's export when one is present, the Pine transcription, TA-Lib ``CCI``."""
    x, n = series(source, "cci"), bar_count(length, "cci")
    if not ok(x, n):
        return None
    return (x - rolling_mean(x, n)) / (0.015 * rolling_meandev(x, n))
