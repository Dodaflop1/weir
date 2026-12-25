"""Windows whose values are all equal (design 0019, §13): the mean is that value and the spread is exactly 0, so
`zscore` and `ta.cci` are NaN. The running sums can end an ulp away, which made them infinite and ±66.67.

Every other window keeps every bit: the kernels are compared with themselves without the rule. Both engines, live,
and states saved by 0.8.1, whose kernels didn't have it."""

import base64
import os
import sys
import unittest
import zlib
from fractions import Fraction as F
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import (Price, Time, engine_py, rolling_mean, rolling_meandev, rolling_regression, rolling_std,  # noqa: E402
                  rolling_var, signal, ta, zscore)

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
NAN = float("nan")

# `flat` below after the first 9 rows of `HISTORY`, two rows into the flat stretch: written by the 0.8.1 wheel from
# PyPI, and byte for byte the same by main before this rule.
SAVED_BY_0_8_1 = (
    "eNorT80s0i0uSSxJZWRgYGBhYwADxjLV1OuXZtttZ4TwGTgZcACOY8fvmks4MzCxQgVE1rk/rAqxdJBvfR24456Fw5vAHXKtry3h"
    "NEhYjtXSgQWqnhXNwKUFtlzXD8c7QHgCe5mpZTCMP2smEEhaOki1i9089/2yPcuFuiUdPO/tQXK8UKscCoGOWFzACXWFhEMQyI5A"
    "LihfxgEoCVQBk1dA4ws4VINdy4XTMeiOQg/fh1UgAzjg9nt15zz/vfKgPYSv4lAzv/Chg0ebvVNM/6GvGnv2o7sDFm9MUHrYeoxB"
    "Du6CGb19oKQISwcMW27PAfFh6YbhguZqEB+WfhjelO8E8WHpB5aUYfzFqAnRFt2HzFBanlYOQLcIZg9Yf5ylwxm9uypsjUvt2RAJ"
    "WBndLTAaFm0wN8FoeHKAug1Gw5MF1I0wGp4cYPkeSqMmE0w3M7gsTgapMwYDbrC6xQ83Ol77WZe1p+TwfoaGX6eKf8Y7w6JfASgf"
    "oBt5EN189OgfcR7mo1ZxCASmD/78UFTcHgIAF+qSEg=="
)


@signal
def flat(t: Time, x: Price, y: Price):
    out = {}
    for name, w in (("count", 5), ("time", "5min")):
        fit = rolling_regression(y, w)
        out.update({name + "_mean": rolling_mean(x, w), name + "_std": rolling_std(x, w), name + "_z": zscore(x, w),
                    name + "_fitted": fit.fitted, name + "_residual": fit.residual})
    return {**out, "dev": rolling_meandev(x, 5), "cci": ta.cci(x, 5)}


X = np.r_[25.1, 25.37, 24.9, 25.61, 25.02, 25.33, 24.87, np.full(9, 25.92)]
Y = np.r_[3.11, 3.4, 3.2, 3.05, 3.31, 3.18, 3.29, np.full(9, 3.23)]
HISTORY = {"t": pd.date_range("2024-01-02 14:30", periods=16, freq="1min"), "x": X, "y": Y}
FIRST = 7 + 4  # the first row whose windows of 5 are flat
EXACT = {**{f"{w}_{k}": v for w in ("count", "time")
            for k, v in (("mean", 25.92), ("std", 0.0), ("z", NAN), ("fitted", 3.23), ("residual", 0.0))},
         "dev": 0.0, "cci": NAN}


def without_the_rule():
    """The Python kernels as they were: no window is ever recognised as flat."""
    return mock.patch.object(engine_py._Run, "covers", lambda self, k: False)


def segments(prices, n):
    """Each price held for n rows, one after the other: the last row of each has a flat window that just formed."""
    return np.repeat(prices, n), np.arange(1, len(prices) + 1) * n - 1


class FlatWindows(unittest.TestCase):
    def assert_exact(self, frame, engine):
        for name, want in EXACT.items():
            np.testing.assert_array_equal(np.asarray(frame[name], dtype=float), want, err_msg=f"{engine} {name}")

    def test_every_cent_from_1_to_30000(self):
        """Moving, then flat, at every price: the mean is the price, the spread 0, `zscore` and `ta.cci` NaN."""
        cents = np.random.default_rng(1).permutation(np.arange(1, 30_001)) / 100
        for n in (3, 5, 14, 20, 30):
            @signal
            def f(x: Price):
                return {"mean": rolling_mean(x, n), "std": rolling_std(x, n), "var": rolling_var(x, n),
                        "dev": rolling_meandev(x, n), "z": zscore(x, n), "cci": ta.cci(x, n),
                        "above": x > rolling_mean(x, n), "below": x < rolling_mean(x, n)}

            for engine in ENGINES:
                prices = cents if engine == "rust" else cents[::40]  # the Python engine is slower, and the same
                x, at = segments(prices, n)
                got = f.backtest(x=x, engine=engine).iloc[at]
                np.testing.assert_array_equal(got["mean"], prices, err_msg=f"{engine}, {n}")
                for name in ("std", "var", "dev", "above", "below"):
                    self.assertFalse(got[name].any(), f"{engine}, {n}: {name}")
                self.assertTrue(got[["z", "cci"]].isna().all(axis=None), f"{engine}, {n}")

    def test_every_cent_over_a_time_window(self):
        @signal
        def f(t: Time, x: Price):
            return {"mean": rolling_mean(x, "20min"), "std": rolling_std(x, "20min"), "z": zscore(x, "20min")}

        cents = np.random.default_rng(2).permutation(np.arange(1, 30_001)) / 100
        for engine in ENGINES:
            prices = cents if engine == "rust" else cents[::40]
            x, at = segments(prices, 20)
            t = pd.date_range("2024-01-01", periods=len(x), freq="1min")
            got = f.backtest(t=t, x=x, engine=engine).iloc[at]
            np.testing.assert_array_equal(got["mean"], prices, err_msg=engine)
            self.assertFalse(got["std"].any(), engine)
            self.assertTrue(got["z"].isna().all(), engine)

    def test_a_series_that_moves_then_stops(self):
        for engine in ENGINES:
            self.assert_exact(flat.backtest(**HISTORY, engine=engine).iloc[FIRST:], engine)

    def test_a_regression_on_a_y_that_moves_then_stops(self):
        """Many cent prices, since the running mean of `y` is off on only some of them: 7 rows that move, then 17
        that don't. Windows of 14: at 5 the running mean happens to be exact."""
        @signal
        def f(t: Time, x: Price, y: Price):
            out = {}
            for name, w in (("count", 14), ("time", "14min")):
                fit = rolling_regression(y, w)
                on_x = rolling_regression(y, w, x=x)
                out.update({f"{name}_fitted": fit.fitted, f"{name}_residual": fit.residual,
                            f"{name}_x_fitted": on_x.fitted, f"{name}_x_intercept": on_x.intercept,
                            f"{name}_x_residual": on_x.residual, f"{name}_intercept": fit.intercept})
            return out

        g = np.random.default_rng(7)
        price = g.integers(1, 30_001, 400) / 100
        moving = np.round(price[:, None] * (1 + g.normal(0, 0.01, (400, 7))), 2)
        y = np.c_[moving, np.repeat(price[:, None], 17, axis=1)].ravel()
        x = np.round(50 + g.normal(size=len(y)), 2)
        t = pd.date_range("2024-01-01", periods=len(y), freq="1min")
        flat_rows = np.flatnonzero(np.arange(len(y)) % 24 >= 7 + 13)
        for engine in ENGINES:
            got = f.backtest(t=t, x=x, y=y, engine=engine).iloc[flat_rows]
            for name in got:
                want = 0.0 if name.endswith("residual") else y[flat_rows]
                np.testing.assert_array_equal(got[name], want, err_msg=f"{engine} {name}")

    def test_a_price_that_stops_has_no_zscore_at_any_length(self):
        """The running deviation kept a tiny remainder after the price stopped, so `zscore` was a number there."""
        for n in (20, 50, 100, 200):
            @signal
            def f(x: Price):
                return {"z": zscore(x, n), "std": rolling_std(x, n)}

            g = np.random.default_rng(n)
            for _ in range(5):
                moving = np.round(100 + np.cumsum(g.normal(0, 0.3, 3 * n + 7)), 2)
                x = np.r_[moving, np.full(2 * n, moving[-1])]
                for engine in ENGINES:
                    got = f.backtest(x=x, engine=engine).iloc[len(moving) + n - 2:]
                    self.assertTrue(got["z"].isna().all(), (engine, n))
                    self.assertFalse(got["std"].any(), (engine, n))

    def test_a_nan_in_the_window(self):
        """A count window is NaN while it holds one, and flat again after; a time window skips it."""
        x = np.r_[25.1, 24.8, np.full(4, 25.92), NAN, np.full(6, 25.92)]
        t = pd.date_range("2024-01-02 14:30", periods=len(x), freq="1min")
        for engine in ENGINES:
            got = flat.backtest(t=t, x=x, y=x, engine=engine)
            for name in ("count_mean", "count_std", "dev", "count_fitted"):
                self.assertTrue(got[name].iloc[6:11].isna().all(), (engine, name))
            self.assertEqual(set(got["count_mean"].iloc[11:]), {25.92})
            self.assertEqual(set(got["count_fitted"].iloc[11:]), {25.92})
            self.assertEqual(set(got["count_std"].iloc[11:]) | set(got["dev"].iloc[11:]), {0.0})
            self.assertEqual(set(got["time_mean"].iloc[6:]), {25.92})  # on the NaN's own row too
            self.assertEqual(set(got["time_std"].iloc[6:]), {0.0})

    def test_zeros_and_infinities_stay_as_they_were(self):
        for x in (np.zeros(9), np.full(9, -0.0), np.r_[0.0, -0.0, 0.0, -0.0, 0.0, 0.0, -0.0],
                  np.full(9, np.inf), np.full(9, -np.inf)):
            t = pd.date_range("2024-01-02 14:30", periods=len(x), freq="1min")
            with without_the_rule(), np.errstate(invalid="ignore"):
                old = flat.backtest(t=t, x=x, y=x, engine="python")
            for engine in ENGINES:
                new = flat.backtest(t=t, x=x, y=x, engine=engine)
                for name in ("count_mean", "count_std", "time_mean", "time_std", "dev"):
                    self.assertEqual(new[name].to_numpy().tobytes(), old[name].to_numpy().tobytes(), (engine, name, x))

    def test_every_other_window_keeps_its_bits(self):
        """Against the kernels without the rule: only rows with a flat window change, and to the exact value."""
        changed = 0
        for seed in range(12):
            g = np.random.default_rng(seed)
            x = np.repeat(np.round(100 + g.normal(size=300), 2), g.integers(1, 9, 300))[:300]
            x[g.random(300) < 0.03] = NAN
            us = np.cumsum(g.choice([0, 30, 60, 60, 200], 300)) * 1_000_000
            t = pd.to_datetime(us + 1_700_000_000_000_000, unit="us")
            with without_the_rule():
                old = flat.backtest(t=t, x=x, y=x, engine="python")
            for engine in ENGINES:
                new = flat.backtest(t=t, x=x, y=x, engine=engine)
                for name in ("count_mean", "count_std", "time_mean", "time_std"):
                    a, b = old[name].to_numpy(), new[name].to_numpy()
                    for i in np.flatnonzero((a != b) & ~(np.isnan(a) & np.isnan(b))):
                        rows = (range(i - 4, i + 1) if name.startswith("count") else
                                [j for j in range(i + 1) if us[j] > us[i] - 300_000_000])
                        window = [x[j] for j in rows if x[j] == x[j]]
                        self.assertEqual(len(set(window)), 1, (engine, name, i))
                        mean = float(sum(map(F, window)) / len(window))
                        self.assertEqual(b[i], mean if name.endswith("mean") else 0.0)
                        changed += 1
        self.assertGreater(changed, 100)

    def test_live_and_restored_states_give_the_backtest(self):
        want = flat.backtest(**HISTORY, engine="python").to_numpy()
        for engine in ENGINES:
            self.assertEqual(flat.backtest(**HISTORY, engine=engine).to_numpy().tobytes(), want.tobytes())
            for other in ENGINES:
                for cut in range(1, 16):
                    live = flat.live(engine=engine)
                    rows = []
                    for i in range(16):
                        if i == cut:
                            live = weir.load_state(flat, live.state_bytes(), engine=other)
                        rows.append(list(live.update(**{k: v[i] for k, v in HISTORY.items()}).values()))
                    self.assertEqual(np.array(rows, dtype=float).tobytes(), want.tobytes(), (engine, other, cut))

    def test_a_state_saved_by_0_8_1_inside_the_flat_stretch(self):
        """It loads, the layout being the same, and the run of equal values is counted again from its window."""
        state = zlib.decompress(base64.b64decode(SAVED_BY_0_8_1))
        want = flat.backtest(**HISTORY, engine="python").iloc[9:]
        for engine in ENGINES:
            live = weir.load_state(flat, state, engine=engine)
            got = pd.DataFrame([live.update(**{k: v[i] for k, v in HISTORY.items()}) for i in range(9, 16)])
            self.assert_exact(got.iloc[FIRST - 9:], engine)
            self.assertEqual(got.to_numpy(dtype=float).tobytes(), want.to_numpy().tobytes(), engine)


if __name__ == "__main__":
    unittest.main()
