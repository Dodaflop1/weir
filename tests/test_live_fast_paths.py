"""The live update's fast paths (audit 0.8, S1, S2, S4 and S5) against the code they bypass.

Each fast path must give the same result as the column code it replaces, bit for bit, and fall back to that code,
with its exact error, for anything it doesn't settle itself. The references below are the old code, kept verbatim:
``tick_counts`` / ``to_us`` on a one-element array, the strategy's names re-derived from its IR, and the stream's
``weir_stream_update`` with its second call for a NaN output. Inputs are built from integers only, so the expected
values are the same on every platform.
"""

from __future__ import annotations

import datetime as dt
import math
import struct
import unittest
from fractions import Fraction

import numpy as np
import pandas as pd

from weir import Price, Ratio, Volume, clock, engine_rust, signal, ticks, zscore

ENGINES = ["python", "rust"] if engine_rust.available() else ["python"]
TICKS = [Fraction(1, 100), Fraction(1, 4), Fraction(5), Fraction(1, 3), Fraction(3, 8), Fraction(1, 2**20),
         Fraction(1, 10**8), Fraction(25, 2)]


def bits(x):
    return struct.pack("<d", x)


def outcome(fn, *args, **kw):
    """``("ok", bits)`` or ``(exception type, message)``: equal outcomes mean the same float or the same error."""
    try:
        v = fn(*args, **kw)
    except Exception as e:  # noqa: BLE001 (the type and text are what is compared)
        return type(e).__name__, str(e)
    return "ok", bits(v)


def old_tick_count(value, tick, name, row=0):
    """The live path before S1: the column check on a one-element array."""
    return float(ticks.tick_counts(np.array([value], dtype=np.float64), tick, name, start=row)[0])


def old_scalar_us(v, name="t"):
    """The live path before S2: integer microseconds through the column check on a one-element array."""
    if isinstance(v, (dt.datetime, np.datetime64, pd.Timestamp)):
        return clock.scalar_us(v, name)  # unchanged: the fast path doesn't take these
    return float(clock.to_us(np.array([v], dtype=np.float64), name)[0])


def price_cases(tick: Fraction) -> list:
    """Prices on, near and off the grid, at the rounding and range edges, as several Python and numpy types."""
    p, q = tick.numerator, tick.denominator
    rng = np.random.default_rng(20261219)
    grid = [float(int(k) * p / q) for k in rng.integers(-10**6, 10**6, 400)]
    grid += [float(int(k) * p / q) for k in rng.integers(-2**49, 2**49, 100)]
    out = list(grid)
    for g in grid[:150]:
        for frac in (Fraction(1, 2), Fraction(1, 8), Fraction(1, 10**6), Fraction(9, 10**7), Fraction(11, 10**7),
                     Fraction(3, 25)):
            d = float(frac * tick)
            out += [g + d, g - d, float(np.nextafter(g + d, math.inf)), float(np.nextafter(g - d, -math.inf))]
    for j in range(-40, 41):  # around the 2^48 switch to exact arithmetic, and the 2^53 limit
        for base in (2**48, 2**53):
            out += [float(base + j) * p / q, -float(base + j) * p / q]
    out += [0.0, -0.0, math.nan, -math.nan, math.inf, -math.inf, 1e-7, -1e-7, -3e-7, 5e-324, -5e-324,
            float(p) / q / 2, -float(p) / q / 2, 1.5 * p / q, 2.5 * p / q, -2.5 * p / q, 1e308, -1e308]
    out += [np.float64(-0.0), np.float32(0.25), np.float16(-0.5), np.longdouble(0.25), np.int64(3), np.int8(-1),
            np.uint64(2**63), 7, -12, True, False, 2**60, -(2**60), 2**70, "0.25", "-0.0", None, [1.0]]
    return out


class TickCount(unittest.TestCase):
    """S1: ``ticks.tick_count`` is ``tick_counts`` on one value."""

    def test_same_count_or_error_as_the_column(self):
        for tick in TICKS:
            for v in price_cases(tick):
                with self.subTest(tick=tick, value=repr(v)):
                    self.assertEqual(outcome(ticks.tick_count, v, tick, "close", row=17),
                                     outcome(old_tick_count, v, tick, "close", 17))

    def test_negative_zero_keeps_its_sign(self):
        for tick in TICKS:
            for v in (-0.0, -1e-7 * float(tick), np.float64(-0.0)):
                with self.subTest(tick=tick, value=v):
                    c = ticks.tick_count(v, tick, "x")
                    self.assertEqual(c, 0.0)
                    self.assertEqual(math.copysign(1.0, c), -1.0)
        self.assertEqual(math.copysign(1.0, ticks.tick_count(0.0, Fraction(1, 100), "x")), 1.0)

    def test_near_grid_points_round_like_rint(self):
        # values a hair off each grid point, where round() and np.rint must pick the same count and sign
        tick = Fraction(1, 4)
        for k in range(-20, 21):
            v = (k + 1e-7) / 4
            self.assertEqual(bits(ticks.tick_count(v, tick, "x")), bits(old_tick_count(v, tick, "x")))

    def test_errors_name_the_live_row(self):
        @signal
        def f(close: Price(tick=0.01)) -> Price(tick=0.01):
            return close

        for engine in ENGINES:
            with self.subTest(engine=engine):
                live = f.live(engine=engine)
                live.update(1.0)
                live.update(1.01)
                with self.assertRaises(ValueError) as e:
                    live.update(1.005)
                self.assertEqual(str(e.exception), "input `close` at row 2: 1.005 is off the tick grid for tick 0.01")
                with self.assertRaises(ValueError) as e:
                    live.update(2.0 ** 60)
                self.assertIn("at row 2: 1.152921504606847e+18 is outside ±2^53 ticks", str(e.exception))

    def test_live_equals_backtest_on_both_engines(self):
        @signal
        def g(close: Price(tick=0.25), vol: Volume) -> {"c": Price(tick=0.25), "z": Ratio}:
            return {"c": close, "z": zscore(close, 5)}

        k = np.arange(-300, 300)
        close = np.concatenate([k / 4, [-0.0, np.nan, 2.0 ** 50, -(2.0 ** 50) + 0.25, (2**51 + 1) / 4, 1e-7, -1e-7]])
        vol = np.ones(len(close))
        for engine in ENGINES:
            with self.subTest(engine=engine):
                hist = g.backtest(close=close, vol=vol, engine=engine)
                live = g.live(engine=engine)
                rows = [live.update(c, v) for c, v in zip(close.tolist(), vol.tolist())]
                for name in ("c", "z"):
                    a = np.array([r[name] for r in rows])
                    b = np.asarray(hist[name], dtype=np.float64)
                    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
                    ok = ~np.isnan(b)
                    np.testing.assert_array_equal(a[ok].view(np.uint64), b[ok].view(np.uint64))
                # numpy scalars and ints give the same outputs as floats
                live2 = g.live(engine=engine)
                for c, v, r in zip(close, vol, rows):
                    self.assertEqual({n: bits(x) for n, x in live2.update(np.float64(c), int(v)).items()},
                                     {n: bits(x) for n, x in r.items()})


if __name__ == "__main__":
    unittest.main()
