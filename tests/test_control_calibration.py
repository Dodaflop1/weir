"""Calibration of the best-vs-best random-entry control (design 0017 D12, §4.6, §17; LUC-79).

    python -m unittest tests/test_control_calibration.py
    WEIR_SLOW=1 python -m unittest tests/test_control_calibration.py   # more settings, runs and repetitions

The settings here have no edge, and their real entries are themselves random
(``sweep_factories.planted_entries_factory``: entries at bars drawn as the
control draws them, on a driftless random walk), so every real Sharpe ratio
is a draw from the control's own null. A calibrated control then ranks the
real best of a sweep of them at a uniform percentile: 50 on average.

* **Independent settings:** the control as built is calibrated, and this test
  passes. It shows the test can tell.
* **Correlated settings** (18 of 20 entries shared, returns correlated about
  0.9): the control as built gives every setting its own random entries
  (a generator per seed, run and setting), so within a run the random
  settings are independent while the real ones are not. The runs' maxima
  are over more effective trials than the real best, and the real best is
  ranked low. **Expected to fail** until the owner decides LUC-79 (§17).
* **Identical settings** (distinct programs that trade alike): a
  best-vs-best control must then say what the single-setting control says.
  As built, each run's maximum is the maximum of m independent draws.
  **Expected to fail**, for the same reason.

The sweeps and controls run in ``setUpClass``, so an error there is reported
as an error, not taken for the expected failure.
"""

import math
import os
import sys
import unittest
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import sweep_factories as F  # noqa: E402
import weir  # noqa: E402
from weir import WeirWarning  # noqa: E402
from weir.research import random_entry_control  # noqa: E402

SLOW = bool(os.environ.get("WEIR_SLOW"))
M, RUNS, REPS = (10, 30, 100) if SLOW else (6, 12, 20)  # settings, control runs, repetitions
T, K, START = 300, 20, 5  # bars, entries per setting, the control's warm-up skip
PERIODS, FREQ = 365, "D"
SD_UNIFORM = 100 / math.sqrt(12)  # a uniform percentile's standard deviation


def quiet(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return fn(*args, **kw)


def sweep(settings, seed):
    return quiet(weir.sweep, F.planted_entries_factory, F.walk_data(T, seed), settings=settings,
                 periods=PERIODS, freq=FREQ, workers=1, keep=0)


def best_percentile(shared, rep):
    """The control's percentile for the real best of M no-edge settings sharing ``shared`` of K entries."""
    sw = sweep([{"n": n, "seed": rep, "T": T, "k": K, "shared": shared} for n in range(M)], rep)
    return quiet(sw.random_entry_control, runs=RUNS, sample=None, seed=rep, start=START, workers=1)["percentile"]


class Calibration(unittest.TestCase):
    """The real best's mean percentile over REPS random walks is 50 within three standard errors."""

    @classmethod
    def setUpClass(cls):
        cls.pct = {shared: np.array([best_percentile(shared, rep) for rep in range(REPS)])
                   for shared in (0, 18)}

    def assert_calibrated(self, pct):
        tolerance = 3 * SD_UNIFORM / math.sqrt(len(pct))
        self.assertLessEqual(abs(pct.mean() - 50.0), tolerance,
                             f"the real best's mean percentile is {pct.mean():.1f} over {len(pct)} no-edge sweeps; "
                             f"a calibrated control gives 50 within {tolerance:.1f}")

    def test_independent_settings(self):
        self.assert_calibrated(self.pct[0])

    @unittest.expectedFailure  # LUC-79: the random settings are independent within a run, the real ones are not
    def test_correlated_settings(self):
        self.assert_calibrated(self.pct[18])


class IdenticalSettings(unittest.TestCase):
    """M distinct programs that trade alike: the best-vs-best control must agree with the single-setting
    control on one of them. Compared by the median of the runs (each run's best, or the single runs), in
    units of the single runs' standard deviation; a maximum of M independent draws sits about
    e(8) = 1.4 of them higher."""

    M = 8
    SEEDS = (0, 1, 2) if SLOW else (0, 1)
    RUNS = 100 if SLOW else 40

    @classmethod
    def setUpClass(cls):
        cls.got = []
        for seed in cls.SEEDS:
            params = {"seed": seed, "T": T, "k": K}
            sw = sweep([{"tag": tag, **params} for tag in range(cls.M)], seed)
            assert sw.table["same_as"].isna().all()  # distinct programs: all of them are sampled
            c = quiet(sw.random_entry_control, runs=cls.RUNS, sample=None, seed=seed, start=START, workers=1)
            strat, cols = F.planted_entries_factory(**params)
            one = quiet(random_entry_control, strat, F.walk_data(T, seed), runs=cls.RUNS, seed=seed, start=START,
                        periods=PERIODS, freq=FREQ, **cols)
            cls.got.append((c, one))

    def test_same_sharpe(self):
        """Not the expected failure: the real best is the one setting's Sharpe ratio."""
        for c, one in self.got:
            self.assertEqual(c["sharpe"], one["sharpe"])

    @unittest.expectedFailure  # LUC-79: each run's statistic is the best of M independent draws
    def test_agrees_with_the_single_setting_control(self):
        for c, one in self.got:
            sd = float(np.std(one["runs"], ddof=1))
            self.assertLessEqual(abs(c["median"] - one["median"]), 0.7 * sd,
                                 f"runs' median {c['median']:+.2f} against the single control's "
                                 f"{one['median']:+.2f} (sd {sd:.2f})")


if __name__ == "__main__":
    unittest.main()
