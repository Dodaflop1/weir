"""The bull flag, as Ross Cameron's video defines it, in Weir.

Every rule reads the current candle and earlier ones only, so a setup is known at the close
of the breakout candle. The numbers are named parameters (README: "The pattern").

A setup at candle t, for a flag of k = 2, 3 or 4 pullback candles (t-k .. t-1):

- **Pole** ends at candle p = t-k-1: a run of candles that are green and close above the
  previous close ("green candles moving up"). It needs POLE_MIN (3) candles, or one HUGE
  green candle (a body at least HUGE_BODY times the average body of the AVG_BODY_BARS candles
  before it). Its start is the low of its first candle, its top the highest high in it.
- **Flag**: the k candles after the pole. The first is not part of the pole (it does not close
  green and higher), at least FLAG_MIN_RED (2) are red, and none after the first makes a new
  high over the candle before it (such a candle would itself be "the first candle to make a
  new high", the entry). k is at most FLAG_MAX (4): a fifth pullback candle leaves no pole
  right before the flag, so the pattern is gone.
- **No false breakout**: no flag candle's high is above the pole's top.
- **Retrace**: the flag's lowest low is no more than RETRACE_MAX (50%) of the way back from the
  pole's top to its start.
- **Volume**: the flag's average volume per candle is below the pole's.
- **Entry candle** t: its high is above the previous candle's high.
- Optional: **9 EMA** (every flag candle closes at or above the 9-period EMA) and **no doji or
  shooting star** at the top (the pole's last candle and the first flag candle).
"""

from __future__ import annotations

import math

from weir import fillna, isnan, lag, maximum, rolling_max, rolling_mean, rolling_min, rolling_sum, scan, where, ema, cummax
from weir import Price, Ratio, Volume

POLE_MIN = 3            # pole candles needed, unless one of them is huge
HUGE_BODY = 3.0         # "one huge green candle": body >= 3 x the average body before it
AVG_BODY_BARS = 20      # ... averaged over the 20 candles before it
FLAG_MIN, FLAG_MAX = 2, 4   # pullback candles ("when you get to five, six pullback candles traders are just not interested")
FLAG_MIN_RED = 2        # "2 or more red candles"
RETRACE_MAX = 0.5       # of the pole, "measured from where it started and the top"
EMA_LEN = 9
DOJI_BODY = 0.1         # doji: body <= 10% of the candle's range
STAR_WICK = 2.0         # shooting star: upper wick >= 2 x body, and lower wick <= body
CONTROL_STOP_BARS = 3   # the stop where there is no flag (random entries): the low of the last 3 candles


def _f(cond):
    """A condition as 1.0 / 0.0, for rolling sums."""
    return where(cond, 1.0, 0.0)


def pole_state(open, high, low, close, volume):
    """Per candle: whether it is a pole candle (`up`), and the run of pole candles ending here:
    (length, start low, top, volume sum, 1.0 if one of them is huge)."""
    up = fillna((close > open) & (close > lag(close, 1)), False)
    body = abs(close - open)
    huge = up & fillna(body >= HUGE_BODY * lag(rolling_mean(body, AVG_BODY_BARS), 1), False)
    hugef = _f(huge)

    def step(n, start, top, vol, big):
        new = n < 0.5
        return (where(up, n + 1.0, 0.0),
                where(up, where(new, low, start), start),
                where(up, where(new, high, maximum(top, high)), top),
                where(up, where(new, volume, vol + volume), vol),
                where(up, where(new, hugef, maximum(big, hugef)), big))

    n, start, top, vol, big = scan((0.0, math.nan, math.nan, 0.0, 0.0), step,
                                   unit=(Ratio, Price, Price, Volume, Ratio))
    return up, n, start, top, vol, big


def doji_or_star(open, high, low, close):
    body = abs(close - open)
    rng = high - low
    upper = high - maximum(open, close)
    lower = where(open < close, open, close) - low
    return (body <= DOJI_BODY * rng) | ((upper >= STAR_WICK * body) & (lower <= body) & (rng > 0.0))


def bull_flag(open, high, low, close, volume, *, need_ema: bool = False, no_doji: bool = False) -> dict:
    """The setup at each candle's close. Returns expressions: `setup` (Bool), `flag_low` (the stop: the
    flag's lowest low; NaN without a setup), `k` (flag length), and `stop` (the flag low on a setup, else the
    low of the last CONTROL_STOP_BARS candles, for random entries)."""
    up, n, start, top, vol, big = pole_state(open, high, low, close, volume)
    red = _f(close < open)
    newhigh = _f(high > lag(high, 1))
    above_ema = close - ema(close, EMA_LEN)
    dj = doji_or_star(open, high, low, close)
    breakout = high > lag(high, 1)
    setup = None
    flag_low = None
    k_used = None
    for k in range(FLAG_MIN, FLAG_MAX + 1):
        p = k + 1                                         # the pole's last candle is p candles back
        p_top, p_start, p_n = lag(top, p), lag(start, p), lag(n, p)
        lo = lag(rolling_min(low, k), 1)
        ok = (lag(up, p) & ((p_n >= POLE_MIN) | (lag(big, p) > 0.5))      # a pole ends right before the flag
              & ~lag(up, k)                                                # ... and the flag's first candle isn't in it
              & (lag(rolling_sum(red, k), 1) >= FLAG_MIN_RED)              # 2+ red candles
              & (lag(rolling_sum(newhigh, k - 1), 1) < 0.5)                # no new high inside the flag
              & (lag(rolling_max(high, k), 1) <= p_top)                    # no false breakout over the pole
              & (lo >= p_top - RETRACE_MAX * (p_top - p_start))            # retrace <= 50%
              & (lag(rolling_mean(volume, k), 1) < lag(vol, p) / p_n))     # lighter volume than the pole
        if need_ema:
            ok = ok & (lag(rolling_min(above_ema, k), 1) >= 0.0)
        if no_doji:
            ok = ok & ~lag(dj, p) & ~lag(dj, k)
        ok = fillna(ok, False)        # NaN (not enough candles yet for this k) must not hide another k's match
        # the shortest matching flag wins (it has the most recent pole). isnan, not x == x: in Weir a comparison
        # with NaN is NaN, which `where` would pass on
        setup = ok if setup is None else setup | ok
        lo_k, k_k = where(ok, lo, math.nan), where(ok, float(k), math.nan)
        flag_low = lo_k if flag_low is None else where(isnan(flag_low), lo_k, flag_low)
        k_used = k_k if k_used is None else where(isnan(k_used), k_k, k_used)
    setup = setup & fillna(breakout, False)
    stop = where(setup, flag_low, lag(rolling_min(low, CONTROL_STOP_BARS), 1))
    return {"setup": setup, "flag_low": flag_low, "k": k_used, "stop": stop, "pole_n": n, "up": up}


def high_of_day_before(high):
    """The target: the high of the day before this candle (each instrument is one stock-day)."""
    return lag(cummax(high), 1)


FUNNEL = ("pole", "flag starts after it", "2+ red", "no new high inside", "no false breakout", "retrace <= 50%",
          "lighter volume", "breakout candle")


def funnel(open, high, low, close, volume) -> dict:
    """The rules applied one after another, any flag length: {stage name: Bool}. The last stage is `setup`."""
    up, n, start, top, vol, big = pole_state(open, high, low, close, volume)
    red = _f(close < open)
    newhigh = _f(high > lag(high, 1))
    breakout = high > lag(high, 1)
    out = {}
    for k in range(FLAG_MIN, FLAG_MAX + 1):
        p = k + 1
        p_top, p_start, p_n = lag(top, p), lag(start, p), lag(n, p)
        lo = lag(rolling_min(low, k), 1)
        rules = [lag(up, p) & ((p_n >= POLE_MIN) | (lag(big, p) > 0.5)), ~lag(up, k),
                 lag(rolling_sum(red, k), 1) >= FLAG_MIN_RED, lag(rolling_sum(newhigh, k - 1), 1) < 0.5,
                 lag(rolling_max(high, k), 1) <= p_top, lo >= p_top - RETRACE_MAX * (p_top - p_start),
                 lag(rolling_mean(volume, k), 1) < lag(vol, p) / p_n, breakout]
        acc = None
        for name, r in zip(FUNNEL, rules):
            acc = fillna(r, False) if acc is None else acc & fillna(r, False)
            out[name] = acc if name not in out else out[name] | acc
    return out
