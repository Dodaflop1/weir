"""`rolling_corr` and `r2` where the product of the two variances is too small for a float: against the same data at an
ordinary scale, since neither depends on the scale. And `fragility(shifts=)`'s fraction of a bar, exactly."""

import os
import sys
import unittest
from fractions import Fraction

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import Ratio, Time, rolling_corr, rolling_regression, signal  # noqa: E402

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


class Shifts(unittest.TestCase):
    def test_a_fraction_of_a_bar_in_whole_base_steps(self):
        """The number of base steps cut from the first rebuilt bar, read from the rebuilt frame's timestamps."""
        from weir import fragility
        day, minute = 86_400_000_000, 60_000_000
        for shift in (0.7, 0.35, 0.1, 0.29, 0.58, 1 / 3, 2 / 3, 1 / 7, 0.5):
            steps = Fraction(shift).limit_denominator(1000) * day // minute
            self.assertEqual(fragility._offset(shift, day, minute), steps * minute, shift)
        self.assertEqual(fragility._offset(0.0, day, minute), 0)
        self.assertEqual(fragility._offset(0.7, day, minute), 1008 * minute)


if __name__ == "__main__":
    unittest.main()
