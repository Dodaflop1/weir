"""`rolling_corr` and `r2` where the product of the two variances is too small for a float: against the same data at an
ordinary scale, since neither depends on the scale. And `fragility(shifts=)`'s fraction of a bar, exactly."""

import os
import sys
import unittest
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import (Orders, Price, Ratio, Time, fragility, research, rolling_corr, rolling_regression,  # noqa: E402
                  signal, strategy, units)

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]


@signal
def fits(t: Time, x: Ratio, y: Ratio):
    return {"corr": rolling_corr(x, y, 5), "r2": rolling_regression(y, 5, x=x).r2,
            "corr_time": rolling_corr(x, y, "5min"), "r2_time": rolling_regression(y, "5min", x=x).r2}


class ExtremeScales(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(0)
        self.t = pd.date_range("2024-01-02", periods=60, freq="1min")
        self.x = g.normal(size=60)
        self.y = 0.5 * self.x + g.normal(size=60)

    def test_the_scale_does_not_matter(self):
        want = fits.backtest(t=self.t, x=self.x, y=self.y, engine="python").to_numpy()
        for a, b in ((1e-60, 1e-60), (1e-78, 1e-78), (1e-85, 1e-85), (1e-120, 1e-60), (1e-150, 1e-150), (1e60, 1e60)):
            bits = set()
            for engine in ENGINES:
                got = fits.backtest(t=self.t, x=self.x * a, y=self.y * b, engine=engine).to_numpy()
                np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-13, err_msg=f"{engine} {a} {b}")
                bits.add(got.tobytes())
            self.assertEqual(len(bits), 1)

    def test_a_variance_that_is_itself_too_small_is_nan(self):
        for scale in (1e-170,):
            bits = {fits.backtest(t=self.t, x=self.x * scale, y=self.y * scale, engine=e).to_numpy().tobytes()
                    for e in ENGINES}
            self.assertEqual(len(bits), 1)
            self.assertTrue(np.isnan(np.frombuffer(bits.pop())).all())


@strategy(size=units(1))
def rises(open: Price, high: Price, low: Price, close: Price):
    return Orders(entry=close > open, exit=close < open)


class Shifts(unittest.TestCase):
    def first_bar(self, shift):
        """When the first bar starts that `fragility(shifts=(shift,))` rebuilds from 1-minute data, for daily bars."""
        g = np.random.default_rng(1)
        c = 100 + np.cumsum(g.normal(0, 0.02, 8 * 1440))
        o = np.r_[c[0], c[:-1]]
        base = pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c},
                            index=pd.date_range("2024-01-02", periods=len(c), freq="1min", tz="UTC"))
        daily = base.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        seen = []

        def prepare(frame):
            seen.append(frame.index[0] - daily.index[0])
            return {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", weir.WeirWarning)
            research.fragility(rises, daily, base=base, shifts=(shift,), prepare=prepare, freq="D", periods=365)
        self.assertEqual(seen[0], pd.Timedelta(0))  # the row `shift_0`
        self.assertEqual(len(seen), 2)
        return seen[1]

    def test_fragility_moves_the_bars_by_the_fraction_given(self):
        for shift, want in ((0.7, "16:48"), (0.29, "06:57"), (0.35, "08:24"), (1 / 3, "08:00"), (2 / 3, "16:00")):
            self.assertEqual(self.first_bar(shift), pd.Timedelta(want + ":00"), shift)

    def test_a_shift_just_under_a_whole_bar_is_not_the_bars_themselves(self):
        """It is read as the nearest simple fraction, which is 1: it moves the bars by all but one step."""
        self.assertEqual(self.first_bar(0.9999999), pd.Timedelta("23:59:00"))

    def test_a_fraction_of_a_bar_in_whole_base_steps(self):
        """The helper alone, on more fractions: the exact product, rounded down to whole steps."""
        day, minute = 86_400_000_000, 60_000_000
        for shift in (0.7, 0.35, 0.1, 0.29, 0.58, 1 / 3, 2 / 3, 1 / 7, 0.5):
            steps = Fraction(shift).limit_denominator(1000) * day // minute
            self.assertEqual(fragility._offset(shift, day, minute), steps * minute, shift)
        self.assertEqual(fragility._offset(0.0, day, minute), 0)


if __name__ == "__main__":
    unittest.main()
