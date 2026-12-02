"""UT Bot's ATR trailing stop, written fully in Weir with `scan`.

    python ut_bot.py      # checks the Weir port against a Pine transcription

UT Bot was one of the most-boosted strategies the case study had to leave out:
its stop is defined in terms of its own previous value, which needed recursive
state. This file ports the signal logic of the open-source "UT Bot Alerts"
script by QuantNomad, and checks it, bar by bar, against a plain-Python loop
that transcribes the Pine source line for line. Like strategies.py it
reimplements a TradingView script published under the Mozilla Public License
2.0, so this file is MPL-2.0 (https://mozilla.org/MPL/2.0/).

It is not re-tested here: that needs the script's published report and data.

As in strategies.py, ATR uses Wilder's RMA seeded with the first value (Pine
seeds it with a simple average of the first `period` values), so the first few
dozen bars differ from TradingView's; the port and the reference loop below
share that convention, so they must agree exactly.
"""

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))

from strategies import rma, true_range  # noqa: E402
from weir import Price, Ratio, fillna, lag, maximum, minimum, scan, signal, where  # noqa: E402

KEY, ATR_PERIOD = 1.0, 10  # the script's defaults: "key value" and ATR period


@signal
def ut_bot(high: Price, low: Price, close: Price) -> Ratio:
    """+1 = buy, -1 = sell, 0 = nothing. Signals fire when the close crosses
    its ATR trailing stop, which ratchets in the direction of the trend."""
    loss = KEY * rma(true_range(high, low, close), ATR_PERIOD)
    prev_close = lag(close, 1)

    def trail(stop):  # `stop` is the previous bar's stop: Pine's nz(xATRTrailingStop[1], 0)
        up = (close > stop) & (prev_close > stop)
        down = (close < stop) & (prev_close < stop)
        return where(up, maximum(stop, close - loss),
                     where(down, minimum(stop, close + loss),
                           where(close > stop, close - loss, close + loss)))

    stop = scan(0.0, trail, unit=Price)
    prev_stop = lag(stop, 1)
    buy = (close > stop) & (prev_close <= prev_stop)   # crossover(ema(src, 1), stop)
    sell = (close < stop) & (prev_close >= prev_stop)  # crossunder(ema(src, 1), stop)
    return fillna(where(buy, 1.0, where(sell, -1.0, 0.0)), 0.0)


def pine_reference(high, low, close):
    """The Pine script transcribed into a loop, NaN for Pine's `na`."""
    n = len(close)
    pc = np.concatenate([[math.nan], close[:-1]])
    tr = np.fmax.reduce([high - low, np.abs(high - pc), np.abs(pc - low)]) if n else close
    tr[np.isnan(pc)] = math.nan
    alpha, atr, m = 2.0 / (2 * ATR_PERIOD), np.full(n, math.nan), math.nan
    for i in range(n):  # Wilder RMA with the same seeding as strategies.rma
        if not math.isnan(tr[i]):
            m = tr[i] if math.isnan(m) else (1.0 - alpha) * m + alpha * tr[i]
            atr[i] = m
    stop, out, prev_stop_out = 0.0, np.zeros(n), math.nan
    for i in range(n):
        src, src1, loss = close[i], pc[i], KEY * atr[i]
        if math.isnan(src1) or math.isnan(loss):
            stop_out = math.nan  # na while warming up; nz() turns it back into the last stop
        else:
            if src > stop and src1 > stop:
                stop = max(stop, src - loss)
            elif src < stop and src1 < stop:
                stop = min(stop, src + loss)
            else:
                stop = src - loss if src > stop else src + loss
            stop_out = stop
        if not (math.isnan(stop_out) or math.isnan(prev_stop_out)):
            if src > stop_out and src1 <= prev_stop_out:
                out[i] = 1.0
            elif src < stop_out and src1 >= prev_stop_out:
                out[i] = -1.0
        prev_stop_out = stop_out
    return out


def synthetic(seed, T=5000):
    rng = np.random.default_rng(seed)
    vol = np.repeat(rng.choice([0.002, 0.006, 0.015], T // 250 + 1), 250)[:T]
    c = 100 * np.exp(np.cumsum(vol * rng.standard_normal(T)))
    o = np.concatenate([[c[0]], c[:-1]])
    h = np.maximum(o, c) * (1 + np.abs(0.002 * rng.standard_normal(T)))
    l = np.minimum(o, c) * (1 - np.abs(0.002 * rng.standard_normal(T)))
    return h, l, c


def main():
    bars = signals = 0
    for seed in range(40):
        h, l, c = synthetic(seed)
        ref = pine_reference(h, l, c)
        for engine in ("python", "rust"):
            got = ut_bot.backtest(high=h, low=l, close=c, engine=engine)
            assert np.array_equal(got, ref), (seed, engine, np.flatnonzero(got != ref)[:5])
        live = ut_bot.live()
        assert np.array_equal([live.update(*r) for r in zip(h, l, c)], ref), seed
        bars, signals = bars + len(c), signals + int(np.count_nonzero(ref))
    print(f"UT Bot: Weir port == Pine transcription on {bars:,} bars ({signals:,} signals), "
          f"backtest == live bit for bit")
    print(ut_bot.explain())


if __name__ == "__main__":
    main()
