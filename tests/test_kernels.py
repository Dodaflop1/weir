"""Each operator against pandas (the de-facto reference) and against exact
recomputation for numerical stability."""

import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import Ratio  # noqa: E402
from weir.compiler import Signal  # noqa: E402

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]


def unary_signal(f, name):
    def prog(x: Ratio):
        return f(x)

    return Signal(prog, name=name)


def data(T=400, nan_frac=0.05, seed=0):
    rng = np.random.default_rng(seed)
    x = 100 + np.cumsum(rng.normal(0, 1, T))
    x[rng.random(T) < nan_frac] = np.nan
    return x


CASES = [
    # (name, weir function, pandas function, data has NaN?)
    ("lag3", lambda x: weir.lag(x, 3), lambda s: s.shift(3), True),
    ("rsum7", lambda x: weir.rolling_sum(x, 7), lambda s: s.rolling(7).sum(), True),
    ("rmean20", lambda x: weir.rolling_mean(x, 20), lambda s: s.rolling(20).mean(), True),
    ("rvar9", lambda x: weir.rolling_var(x, 9), lambda s: s.rolling(9).var(), True),
    ("rstd30", lambda x: weir.rolling_std(x, 30), lambda s: s.rolling(30).std(), True),
    ("rmin5", lambda x: weir.rolling_min(x, 5), lambda s: s.rolling(5).min(), True),
    ("rmax13", lambda x: weir.rolling_max(x, 13), lambda s: s.rolling(13).max(), True),
    ("ema10", lambda x: weir.ema(x, 10), lambda s: s.ewm(span=10, adjust=False).mean(), False),
    ("cumsum", weir.cumsum, lambda s: s.cumsum(), True),
    ("cummax", weir.cummax, lambda s: s.cummax(), True),
    ("cummin", weir.cummin, lambda s: s.cummin(), True),
    ("expmean", weir.expanding_mean, lambda s: s.expanding().mean(), False),
    ("expstd", weir.expanding_std, lambda s: s.expanding().std(), False),
    ("ffill", weir.ffill, lambda s: s.ffill(), True),
    ("diff2", lambda x: weir.diff(x, 2), lambda s: s.diff(2), True),
    ("pct1", lambda x: weir.pct_change(x, 1), lambda s: s / s.shift(1) - 1, True),
    ("zscore15", lambda x: weir.zscore(x, 15),
     lambda s: (s - s.rolling(15).mean()) / s.rolling(15).std(), True),
]


class AgainstPandas(unittest.TestCase):
    def test_operators(self):
        for name, wf, pf, nans in CASES:
            sig = unary_signal(wf, name)
            for seed in range(5):
                x = data(seed=seed, nan_frac=0.05 if nans else 0.0)
                expect = pf(pd.Series(x)).to_numpy()
                for engine in ENGINES:
                    got = sig.backtest(x=x, engine=engine)
                    with self.subTest(op=name, seed=seed, engine=engine):
                        np.testing.assert_allclose(got, expect, rtol=1e-9, atol=1e-9, equal_nan=True)


class NumericalStability(unittest.TestCase):
    def test_rolling_std_on_large_offset_long_series(self):
        """Prices around 1e6 with tiny moves over 200k ticks: naive sum-of-squares
        would lose most digits; Welford + periodic recompute should not."""
        rng = np.random.default_rng(42)
        T, n = 200_000, 50
        x = 1e6 + np.cumsum(rng.normal(0, 1e-3, T))
        sig = unary_signal(lambda s: weir.rolling_std(s, n), "rstd")
        exact = np.full(T, np.nan)
        win = np.lib.stride_tricks.sliding_window_view(x, n)
        exact[n - 1:] = win.std(axis=1, ddof=1)
        for engine in ENGINES[-1:]:
            got = sig.backtest(x=x, engine=engine)
            rel = np.nanmax(np.abs(got - exact) / exact)
            self.assertLess(rel, 1e-10, f"max relative error {rel:.2e}")
        # For the record: pandas' rolling std is ~5e-3 off on this data.

    def test_expanding_std_on_large_offset(self):
        rng = np.random.default_rng(3)
        x = 1e7 + rng.normal(0, 1e-2, 50_000)
        sig = unary_signal(weir.expanding_std, "expstd")
        got = sig.backtest(x=x, engine=ENGINES[-1])[-1]
        exact = np.std(x - x[0], ddof=1)
        self.assertLess(abs(got - exact) / exact, 1e-10)

    def test_rolling_sum_does_not_drift(self):
        rng = np.random.default_rng(7)
        T, n = 300_000, 100
        x = rng.normal(0, 1, T) * 1e8 + 1e-3
        sig = unary_signal(lambda s: weir.rolling_sum(s, n), "rsum")
        got = sig.backtest(x=x, engine=ENGINES[-1])
        exact = np.convolve(x, np.ones(n), "valid")
        np.testing.assert_allclose(got[n - 1:], exact, rtol=0, atol=1e-6 * np.abs(x).max())


class InfinitePowers(unittest.TestCase):
    """A power whose answer is infinite has IEEE's sign on both engines, in a backtest and live: negative for a
    negative base, -0.0 too, with an odd whole exponent. The Python engine gave +inf there."""

    def test_the_sign_of_an_infinite_power(self):
        inf, nan = np.inf, np.nan
        x = [-0.0, 0.0, -1e200, 1e200, -5e-324, -2.0, nan]
        expected = {-1.0: [-inf, inf, -1e-200, 1e-200, -inf, -0.5, nan],
                    -3.0: [-inf, inf, -0.0, 0.0, -inf, -0.125, nan],
                    -2.0: [inf, inf, 0.0, 0.0, inf, 0.25, nan],
                    -0.5: [inf, inf, nan, 1e-100, nan, nan, nan],
                    3.0: [-0.0, 0.0, -inf, inf, -0.0, -8.0, nan],
                    4.0: [0.0, 0.0, inf, inf, 0.0, 16.0, nan],
                    1.5: [0.0, 0.0, nan, 1e300, nan, nan, nan]}
        for k, want in expected.items():
            sig = unary_signal(lambda s, k=k: s ** k, "power")
            for engine in ENGINES:
                live = sig.live(engine=engine)
                for how, got in (("backtest", sig.backtest(x=np.array(x), engine=engine)),
                                 ("live", [live.update(v) for v in x])):
                    with self.subTest(exponent=k, engine=engine, how=how):
                        np.testing.assert_allclose(got, want, rtol=1e-12)  # finite answers are the maths library's
                        np.testing.assert_array_equal(np.signbit(got)[:-1], np.signbit(want)[:-1])


if __name__ == "__main__":
    unittest.main()
