"""Scores on overlapping forward returns (design 0030, phase 2: D9 and D12).

    python -m pytest -q tests/test_overlap_intervals.py
    WEIR_SLOW=1 python -m pytest -q -s tests/test_overlap_intervals.py   # full calibration, printed

An IC against *H*-period forward returns overlaps its *H* - 1 neighbours on
each side. These tests check the horizon on ``ic_series``, the Hansen–Hodrick
interval, walk-forward's purge of periods not yet known, W0977, and the
no-edge rates of the interval, DSR, the max-statistic p-value and PBO.

By default the calibration runs fewer repetitions on smaller panels, with
tolerances to match, so the suite stays fast; ``WEIR_SLOW=1`` runs the sizes
of design 0030 §14 and prints what it measured. Every draw is seeded
(``numpy.random.default_rng``), and the data uses only + - * / and sqrt, so
the inputs are the same bits on every platform; the assertions are rates
with a binomial tolerance, not exact counts.
"""

import importlib
import math
import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import weir  # noqa: E402
from weir import overfitting as ov  # noqa: E402
from weir.diagnostics import EXPLANATIONS, WeirWarning  # noqa: E402
from weir.research import deflated_sharpe, ic_series, pbo, walk_forward  # noqa: E402

import sweep_factories as F  # noqa: E402

sw_mod = importlib.import_module("weir.sweep")  # the module: weir.sweep is also the function

SLOW = bool(os.environ.get("WEIR_SLOW"))


# ----------------------------------------------------------------------------- data


def returns(rng, T, n, kind):
    """Independent, AR(1) (phi 0.1) or GARCH(1,1) (alpha 0.10, beta 0.85) returns, T x n."""
    e = rng.standard_normal((T, n))
    if kind == "ar":
        x = np.empty_like(e)
        x[0] = e[0]
        for t in range(1, T):
            x[t] = 0.1 * x[t - 1] + e[t]
        return x
    if kind == "garch":
        x = np.empty_like(e)
        h = np.full(n, 1.0)
        for t in range(T):
            x[t] = np.sqrt(h) * e[t]
            h = 0.05 + 0.10 * x[t] * x[t] + 0.85 * h
        return x
    return e


def moving_sum(x, w):
    """Sum of the last w rows (NaN for the first w - 1)."""
    c = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    out = np.full_like(x, np.nan)
    out[w - 1:] = c[w:] - c[:-w]
    return out


def forward_sum(r, H):
    """Sum of the next H rows' returns (NaN for the last H)."""
    c = np.vstack([np.zeros((1, r.shape[1])), np.cumsum(r, axis=0)])
    T = r.shape[0]
    out = np.full_like(r, np.nan)
    out[:T - H] = c[H + 1:T + 1] - c[1:T + 1 - H]
    return out


def spearman_rows(a, b):
    """Spearman correlation per row (no NaN, no ties: continuous draws)."""
    a = np.argsort(np.argsort(a, axis=1), axis=1).astype(np.float64)
    b = np.argsort(np.argsort(b, axis=1), axis=1).astype(np.float64)
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


def no_edge_ics(rng, T, n, H, kind="iid", windows=(5, 10, 20, 40, 80), sources=2):
    """T - H daily ICs of persistent no-edge signals (moving sums of noise, one
    column per window and source) against H-period forward returns: the
    columns of a sweep of a signal with no edge, scored on overlapping labels."""
    W = max(windows)
    f = forward_sum(returns(rng, T + W, n, kind)[W:], H)[:T - H]
    cols = []
    for _ in range(sources):
        z = rng.standard_normal((T + W, n))
        for w in windows:
            cols.append(spearman_rows(moving_sum(z, w)[W:][:T - H], f))
    return np.column_stack(cols)


def lo_hi(rng, lo, hi):
    """A uniform draw on [lo, hi): lo + (hi - lo) * rng.random(), the same bits on every platform."""
    return lo + (hi - lo) * rng.random()


def tolerance(p, reps, z=3.0):
    """p plus z binomial standard errors."""
    return p + z * math.sqrt(p * (1 - p) / reps)


# ----------------------------------------------------------------- the variance ratio


class OverlapRatio(unittest.TestCase):
    @staticmethod
    def reference(x, H, kind):
        x = np.asarray(x, dtype=float)
        ok = np.isfinite(x)
        n = ok.sum()
        m = x[ok].mean()
        d = [xi - m if okk else None for xi, okk in zip(x, ok)]

        def g(j):
            return sum(d[t] * d[t - j] for t in range(j, len(d)) if d[t] is not None and d[t - j] is not None) / n

        if kind == "hansen_hodrick":
            return (g(0) + 2 * sum(g(j) for j in range(1, H))) / g(0)
        return (g(0) + 2 * sum((1 - j / (H + 1)) * g(j) for j in range(1, H + 1))) / g(0)

    def test_against_the_formula(self):
        rng = np.random.default_rng(1)
        x = moving_sum(rng.standard_normal((300, 1)), 5)[4:, 0]
        for H in (2, 5, 20):
            q, method = ov._overlap_ratio(x, H)
            self.assertEqual(method, "hansen_hodrick")
            self.assertAlmostEqual(q, self.reference(x, H, "hansen_hodrick"), places=10)
        # a moving sum of 5 overlaps 4 neighbours: its ratio is near 5
        self.assertAlmostEqual(ov._overlap_ratio(x, 5)[0], 5.0, delta=1.0)

    def test_newey_west_when_hansen_hodrick_is_negative(self):
        x = np.array([1.0, -1.0] * 50)  # gamma_1 = -gamma_0: Hansen-Hodrick at H = 2 is negative
        q, method = ov._overlap_ratio(x, 2)
        self.assertEqual(method, "newey_west")
        self.assertGreater(q, 0)
        self.assertAlmostEqual(q, self.reference(x, 2, "newey_west"), places=12)

    def test_missing_periods_pair_by_position(self):
        rng = np.random.default_rng(2)
        x = moving_sum(rng.standard_normal((200, 1)), 3)[2:, 0]
        x[[10, 11, 50, 120]] = np.nan
        q, _ = ov._overlap_ratio(x, 3)
        self.assertAlmostEqual(q, self.reference(x, 3, "hansen_hodrick"), places=10)

    def test_no_overlap(self):
        self.assertEqual(ov._overlap_ratio(np.arange(10.0), 1), (1.0, "hansen_hodrick"))
        self.assertEqual(ov._overlap_ratio(np.array([1.0]), 5), (1.0, "hansen_hodrick"))
        self.assertEqual(ov._overlap_block(None), 1)
        self.assertEqual(ov._overlap_block(1), 1)
        self.assertEqual(ov._overlap_block(20), 60)


# ------------------------------------------------------------------------- ic_series


class IcSeriesHorizon(unittest.TestCase):
    def test_attributes_and_checks(self):
        fwd = pd.DataFrame(np.ones((5, 3)))
        s = ic_series(fwd)
        self.assertIsNone(s.horizon)
        self.assertEqual(s.overlap, "hansen_hodrick")
        s = ic_series(fwd, horizon=20, overlap="skip")
        self.assertEqual((s.horizon, s.overlap), (20, "skip"))
        for bad in (0, -1, 2.5, True, "20"):
            with self.subTest(horizon=bad), self.assertRaises(ValueError):
                ic_series(fwd, horizon=bad)
        with self.assertRaises(ValueError):
            ic_series(fwd, horizon=5, overlap="nw")
        with self.assertRaises(ValueError):
            ic_series(fwd, overlap="skip")  # skip needs a horizon

    def test_the_series_itself_is_unchanged(self):
        rng = np.random.default_rng(4)
        sig = pd.DataFrame(rng.standard_normal((40, 6)))
        fwd = pd.DataFrame(rng.standard_normal((40, 6)))
        pd.testing.assert_series_equal(ic_series(fwd)(sig), ic_series(fwd, horizon=5)(sig))


# ------------------------------------------------------------------- the row's interval


class ScoreStats(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.x = pd.Series(moving_sum(rng.standard_normal((500, 1)), 10)[9:, 0] * 0.01 + 0.001)

    def test_without_a_horizon_the_interval_is_the_old_one(self):
        x = self.x
        n = len(x)
        sr = x.mean() / x.std(ddof=1)
        se = math.sqrt((1 + 0.5 * sr ** 2) / n)
        k = math.sqrt(252)
        old = {"sharpe": float(sr * k), "sharpe_lo": float((sr - 1.96 * se) * k),
               "sharpe_hi": float((sr + 1.96 * se) * k), "score_mean": float(x.mean()), "periods": n}
        self.assertEqual(sw_mod._score_stats(x, 252), old)  # bit for bit
        self.assertEqual(sw_mod._score_stats(x, 252, 1), old)
        self.assertEqual(sw_mod._score_stats(x, 252, 10, "iid"), old)

    def test_hansen_hodrick_widens_by_the_ratio(self):
        x = self.x
        old = sw_mod._score_stats(x, 252)
        new = sw_mod._score_stats(x, 252, 10)
        self.assertEqual(new["sharpe"], old["sharpe"])
        self.assertEqual(new["score_mean"], old["score_mean"])
        q, _ = ov._overlap_ratio(x.to_numpy(), 10)
        n = len(x)
        q /= 1 - 19 / n  # the small-sample correction, 2H - 1 = 19
        sr = new["sharpe"] / math.sqrt(252)
        se = math.sqrt((q + 0.5 * sr ** 2) / n) * math.sqrt(252)
        crit = ov._t_quantile(0.975, n / 10 - 1)
        self.assertAlmostEqual(new["sharpe_hi"] - new["sharpe_lo"], 2 * crit * se, places=12)
        self.assertGreater(new["sharpe_hi"] - new["sharpe_lo"], 2.5 * (old["sharpe_hi"] - old["sharpe_lo"]))

    def test_skip_is_the_row_of_every_horizonth_period(self):
        x = self.x.copy()
        x.iloc[20] = np.nan  # a missing period is skipped over, not re-phased
        self.assertEqual(sw_mod._score_stats(x, 252, 10, "skip"),
                         sw_mod._score_stats(pd.Series(x.to_numpy()[::10]), 252))


class ShortScores(unittest.TestCase):
    """A score with no more periods than its horizon has no interval: every
    period overlaps every other, and the variance sum is 0 up to rounding."""

    def test_no_interval_at_or_below_the_horizon(self):
        rng = np.random.default_rng(30)
        for n, H in ((2, 20), (15, 20), (20, 20), (5, 5), (2, 2)):
            x = pd.Series(rng.standard_normal(n) * 0.01)
            if n == 2:
                x = pd.Series([0.1, 0.2])
            with self.subTest(n=n, H=H):
                row = sw_mod._score_stats(x, 252, H)
                self.assertTrue(math.isnan(row["sharpe_lo"]) and math.isnan(row["sharpe_hi"]))
                self.assertEqual(row["sharpe"], sw_mod._score_stats(x, 252)["sharpe"])  # the estimate stays
                self.assertEqual(row["periods"], n)
                row = sw_mod._score_stats(x, 252, H, "skip")
                self.assertTrue(math.isnan(row["sharpe_lo"]) and math.isnan(row["sharpe_hi"]))

    def test_two_horizons_is_the_minimum(self):
        rng = np.random.default_rng(31)
        for H in (2, 5, 20):
            with self.subTest(H=H):
                for n in (H + 1, 2 * H - 1):  # above the horizon, but the correction is undefined below 2H
                    row = sw_mod._score_stats(pd.Series(rng.standard_normal(n) * 0.01), 252, H)
                    self.assertTrue(math.isnan(row["sharpe_lo"]) and math.isnan(row["sharpe_hi"]))
                row = sw_mod._score_stats(pd.Series(rng.standard_normal(2 * H) * 0.01), 252, H)
                self.assertTrue(math.isfinite(row["sharpe_lo"]) and math.isfinite(row["sharpe_hi"]))
                self.assertLess(row["sharpe_lo"], row["sharpe_hi"])

    def test_t_quantiles_against_the_table(self):
        # two-sided 95% critical values of Student's t (any statistics table)
        table = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 10: 2.2281, 20: 2.0860, 30: 2.0423,
                 60: 2.0003, 120: 1.9799}
        for df, want in table.items():
            with self.subTest(df=df):
                self.assertAlmostEqual(ov._t_quantile(0.975, float(df)), want, places=4)
        self.assertAlmostEqual(ov._t_quantile(0.975, 1e6), 1.959966, places=5)
        self.assertAlmostEqual(ov._t_quantile(0.995, 10.0), 3.1693, places=4)
        self.assertAlmostEqual(ov._t_quantile(0.75, 1.0), 1.0, places=10)  # Cauchy: tan(pi/4)
        a, b = ov._t_quantile(0.975, 2.5), (ov._t_quantile(0.975, 2.0), ov._t_quantile(0.975, 3.0))
        self.assertTrue(b[1] < a < b[0])  # fractional degrees of freedom sit between their neighbours
        for bad in ((0.4, 5.0), (1.0, 5.0), (0.975, 0.0)):
            with self.assertRaises(ValueError):
                ov._t_quantile(*bad)

    def test_calibration_by_length(self):
        """No-edge scores with full overlap (moving sums of H independent draws) at
        n = 2H, 3H, 5H, 10H and 20H: the corrected interval rejects 0-7% at each
        (design 0030 §14: 6.6% at 5H is the highest), where the uncorrected one
        reached 50% at 2H."""
        reps = 4000 if SLOW else 600
        for H in (5, 20):
            rng = np.random.default_rng(50 + H)
            for mult in (2, 3, 5, 10, 20):
                n = mult * H
                hits = plain = 0
                for _ in range(reps):
                    x = pd.Series(moving_sum(rng.standard_normal((n + H - 1, 1)), H)[H - 1:, 0])
                    row = sw_mod._score_stats(x, 252, H)
                    hits += not (row["sharpe_lo"] <= 0 <= row["sharpe_hi"])
                    q, _ = ov._overlap_ratio(x.to_numpy(), H)  # the planted bug: no small-sample correction
                    sr = row["sharpe"] / math.sqrt(252)
                    plain += abs(sr) > 1.96 * math.sqrt((q + 0.5 * sr * sr) / n)
                if SLOW:
                    print(f"\n  H={H}, n={n}: corrected {hits / reps:.1%}, uncorrected {plain / reps:.1%}", end="")
                with self.subTest(H=H, n=n):
                    self.assertLessEqual(hits / reps, tolerance(0.07, reps))
                    if mult <= 5:
                        self.assertGreater(plain / reps, 0.12)

    def test_missing_periods_dont_count(self):
        x = pd.Series([0.1, np.nan, 0.2, np.nan, 0.05] + [np.nan] * 30)  # 3 finite periods, 35 in all
        row = sw_mod._score_stats(x, 252, 5)
        self.assertTrue(math.isnan(row["sharpe_lo"]))

    def test_walk_forward_out_of_sample_too_short(self):
        rng = np.random.default_rng(32)
        R = pd.DataFrame(rng.standard_normal((30, 3)) * 0.01)
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            st = walk_forward(R, train=20, test=10, horizon=20)["stats"]  # 10 out-of-sample periods
        self.assertTrue(math.isnan(st["sharpe_lo"]) and math.isnan(st["sharpe_hi"]))
        self.assertTrue(any("W0977" in str(w.message) and "out-of-sample" in str(w.message) for w in got))
        st = walk_forward(R, train=20, test=10, horizon=5)["stats"]
        self.assertTrue(math.isfinite(st["sharpe_lo"]))

    def test_a_sweep_warns_once(self):
        df = F.a_panel(21, n=10, T=260)
        close = df["close"].unstack(level=1)
        fwd = close.shift(-5) / close - 1.0
        H = 400  # more than the sweep's periods
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            sw = weir.sweep(F.momentum_signal, df, grid={"n": [1, 2, 3]}, score=ic_series(fwd, horizon=H), workers=1)
        msgs = [str(w.message) for w in got if "W0977" in str(w.message)]
        self.assertEqual(len(msgs), 1)
        self.assertIn("in 3 rows", msgs[0])
        self.assertTrue(sw.table["sharpe_lo"].isna().all() and sw.table["sharpe_hi"].isna().all())
        self.assertTrue(sw.table["sharpe"].notna().all())

    def test_skip_with_gaps(self):
        """"skip" strides from the first finite period, and its interval is NaN
        exactly when ``_score_short`` says so, gaps or not."""
        H = 20
        x = np.full(300, np.nan)
        for i in range(61, 201):
            if i % H:  # finite except at multiples of 20: a stride from position 0 would find nothing
                x[i] = 0.01 * math.sin(i) + 0.002
        row = sw_mod._score_stats(pd.Series(x), 252, H, "skip")
        self.assertFalse(sw_mod._score_short(x, H, "skip"))
        self.assertTrue(math.isfinite(row["sharpe_lo"]))
        self.assertEqual(row["periods"], 7)  # 61, 81, ..., 181
        y = np.full(300, np.nan)
        y[10] = 0.01
        for i in range(31, 201):
            if i % H != 10:  # the stride from 10 lands on 30, 50, ...: all missing
                y[i] = 0.01 * math.cos(i)
        self.assertGreaterEqual(int(np.isfinite(y).sum()), 2 * H)
        self.assertTrue(sw_mod._score_short(y, H, "skip"))
        self.assertTrue(math.isnan(sw_mod._score_stats(pd.Series(y), 252, H, "skip")["sharpe_lo"]))
        self.assertFalse(sw_mod._score_short(y, H))  # the Hansen-Hodrick interval has its 2H periods
        rng = np.random.default_rng(33)
        for _ in range(300):  # NaN exactly when short, on random gappy scores
            z = rng.standard_normal(int(lo_hi(rng, 30, 200))) * 0.01
            z[rng.random(len(z)) < 0.6 * rng.random()] = np.nan
            h = int(lo_hi(rng, 2, 25))
            for ov_ in ("hansen_hodrick", "skip"):
                lo = sw_mod._score_stats(pd.Series(z), 252, h, ov_)["sharpe_lo"]
                self.assertEqual(math.isnan(lo), sw_mod._score_short(z, h, ov_), (h, ov_))

    def test_a_skip_sweep_warns_on_exactly_its_nan_rows(self):
        df = F.a_panel(21, n=10, T=260)
        close = df["close"].unstack(level=1)
        fwd = close.shift(-5) / close - 1.0
        for H, grid in ((40, [1, 60]), (20, [1, 30, 60])):
            with warnings.catch_warnings(record=True) as got:
                warnings.simplefilter("always")
                sw = weir.sweep(F.momentum_signal, df, grid={"n": grid},
                                score=ic_series(fwd, horizon=H, overlap="skip"), workers=1)
            nan_rows = int(sw.table["sharpe_lo"].isna().sum())
            msgs = [str(w.message) for w in got if "W0977" in str(w.message)]
            with self.subTest(H=H):
                self.assertEqual(sw._short, list(sw.table["sharpe_lo"].isna()))
                self.assertEqual(len(msgs), 1 if nan_rows else 0)
                if nan_rows > 1:
                    self.assertIn(f"in {nan_rows} rows", msgs[0])

    def test_skip_warns_on_its_own_length(self):
        """With overlap="skip" the table's `periods` counts every H-th period; the
        warning reads the score's own length, as the NaN rule does."""
        df = F.a_panel(21, n=10, T=260)
        close = df["close"].unstack(level=1)
        fwd = close.shift(-5) / close - 1.0

        def run(H):
            with warnings.catch_warnings(record=True) as got:
                warnings.simplefilter("always")
                sw = weir.sweep(F.momentum_signal, df, grid={"n": [1, 2, 3]},
                                score=ic_series(fwd, horizon=H, overlap="skip"), workers=1)
            return sw, [str(w.message) for w in got if "W0977" in str(w.message)]

        sw, msgs = run(20)  # about 99 periods >= 2H = 40, skipped to a handful
        self.assertTrue((sw.returns.notna().sum() >= 40).all())
        self.assertTrue((sw.table["periods"] < 40).all())
        self.assertTrue(sw.table["sharpe_lo"].notna().all())
        self.assertEqual(msgs, [])
        sw, msgs = run(70)  # 120-122 periods, below 2H = 140: NaN, and warned
        self.assertTrue(sw.table["sharpe_lo"].isna().all())
        self.assertEqual(len(msgs), 1)
        self.assertIn("in 3 rows", msgs[0])


# --------------------------------------------------------------- D12: calibration


class IntervalCalibration(unittest.TestCase):
    """No-edge signals scored on H-period forward returns: the share whose 95%
    interval excludes zero, through ``ic_series(fwd, horizon=H)`` and the sweep's row."""

    def rates(self, H, kind, reps, T, n, seed):
        rng = np.random.default_rng(seed)
        hh = iid = 0
        idx = pd.RangeIndex(T)
        for _ in range(reps):
            r = returns(rng, T + 20, n, kind)
            sig = pd.DataFrame(moving_sum(rng.standard_normal((T + 20, n)), 20)[20:], index=idx)
            fwd = pd.DataFrame(forward_sum(r[20:], H), index=idx)
            ic = ic_series(fwd, horizon=H)(sig)
            a = sw_mod._score_stats(ic, 252, H)
            b = sw_mod._score_stats(ic, 252)
            hh += not (a["sharpe_lo"] <= 0 <= a["sharpe_hi"])
            iid += not (b["sharpe_lo"] <= 0 <= b["sharpe_hi"])
        return hh / reps, iid / reps

    def test_no_edge_rates(self):
        reps, T, n = (300, 2000, 50) if SLOW else (60, 600, 20)
        for H in (5, 20):
            for kind in ("iid", "ar", "garch"):
                hh, iid = self.rates(H, kind, reps, T, n, seed=1000 + 10 * H + len(kind))
                if SLOW:
                    print(f"\n  H={H} {kind}: Hansen-Hodrick {hh:.1%}, iid {iid:.1%}", end="")
                with self.subTest(H=H, returns=kind):
                    self.assertLessEqual(hh, tolerance(0.05, reps))
                    self.assertGreater(iid, 0.25)  # the planted bug: the iid interval for a score with a horizon


# ------------------------------------------------------------ D9: walk-forward's purge


class WalkForwardPurge(unittest.TestCase):
    def test_training_rows_are_known_at_the_window_start(self):
        rng = np.random.default_rng(7)
        R = pd.DataFrame(rng.standard_normal((120, 4)) * 0.01)
        for H in (1, 5, 20):
            out = walk_forward(R, train=40, test=10, horizon=H)
            w = out["windows"]
            for _, row in w.iterrows():
                a = int(row["test_start"])
                self.assertEqual(row["train_end"], a - H - 1)  # t < a - H: t + H <= a - 1
                self.assertEqual(row["purged_periods"], H)
            base = walk_forward(R, train=40, test=10)
            self.assertNotIn("purged_periods", base["windows"].columns)
            self.assertTrue((base["windows"]["train_end"] == base["windows"]["test_start"] - 1).all())

    def test_the_purged_periods_dont_change_the_pick(self):
        rng = np.random.default_rng(8)
        R = rng.standard_normal((200, 6)) * 0.01
        H = 10
        out = walk_forward(pd.DataFrame(R), train=50, test=25, horizon=H)
        for _, row in out["windows"].iterrows():
            a = int(row["test_start"])
            X = R.copy()
            X[a - H:a] = rng.standard_normal((H, 6)) * 0.01  # the periods not yet known at a: anything
            X[a - H:a, 3] += 0.05  # a lure: setting 3 is best in them by far
            got = walk_forward(pd.DataFrame(X[:a + 25]), train=50, test=25, horizon=H)["windows"]
            row2 = got[got["test_start"] == a].iloc[0]
            self.assertEqual(row2["pick"], row["pick"])
            unpurged = walk_forward(pd.DataFrame(X[:a + 25]), train=50, test=25)["windows"]
            self.assertEqual(unpurged[unpurged["test_start"] == a].iloc[0]["pick"], 3)  # the leak, without

    def test_the_horizon_counts_input_periods(self):
        rng = np.random.default_rng(9)
        R = rng.standard_normal((100, 3)) * 0.01
        R[66:69] = np.nan  # periods with no score at all: dropped by the matrix, still periods for the horizon
        out = walk_forward(pd.DataFrame(R), train=50, test=20, horizon=5)["windows"]
        row = out.iloc[0]
        self.assertEqual(int(row["test_start"]), 50)
        self.assertEqual(int(row["train_end"]), 44)
        # the second window is the 70th row kept, period 73: known are t < 68, so the last row is 65 (66-68 are
        # empty). Counting rows instead of periods would end it at 64
        row = out.iloc[1]
        self.assertEqual(int(row["test_start"]), 73)
        self.assertEqual(int(row["train_end"]), 65)
        self.assertEqual(int(row["purged_periods"]), 4)  # rows: periods 69-72

    def test_out_of_sample_interval_reads_the_overlap(self):
        rng = np.random.default_rng(10)
        R = pd.DataFrame(moving_sum(rng.standard_normal((400, 3)), 10)[9:] * 0.01)
        a = walk_forward(R, train=100, test=50)["stats"]
        b = walk_forward(R, train=100, test=50, horizon=1)["stats"]
        c = walk_forward(R, train=100, test=50, horizon=10)["stats"]
        self.assertEqual(c["sharpe"], b["sharpe"])
        self.assertEqual((b["sharpe_lo"], b["sharpe_hi"]), (b["sharpe_lo"], b["sharpe_hi"]))
        self.assertGreater(c["sharpe_hi"] - c["sharpe_lo"], 2 * (b["sharpe_hi"] - b["sharpe_lo"]))
        self.assertEqual(a["sharpe_lo"], walk_forward(R, train=100, test=50)["stats"]["sharpe_lo"])

    def test_the_overlap_leak_on_noise(self):
        """A select that picks the setting with the best IC over its last training
        periods: on no-edge overlapping ICs it gains only through overlap, so its
        out-of-sample mean IC is positive without the purge and near zero with it."""
        reps, T = (40, 1500) if SLOW else (12, 800)
        H = 10
        rng = np.random.default_rng(11)

        def recent(frame):
            return frame.iloc[-H:].mean().idxmax()

        leak, honest = [], []
        for _ in range(reps):
            R = pd.DataFrame(no_edge_ics(rng, T, 20, H, windows=(20,), sources=8))
            leak.append(walk_forward(R, train=100, test=5, anchored=False, select=recent)["returns"].mean())
            honest.append(walk_forward(R, train=100, test=5, anchored=False, select=recent,
                                       horizon=H)["returns"].mean())
        leak, honest = np.array(leak), np.array(honest)
        if SLOW:
            print(f"\n  walk-forward on no-edge ICs: unpurged {leak.mean():.4f} (se "
                  f"{leak.std(ddof=1) / math.sqrt(reps):.4f}), purged {honest.mean():.4f} "
                  f"(se {honest.std(ddof=1) / math.sqrt(reps):.4f})", end="")
        se = honest.std(ddof=1) / math.sqrt(reps)
        self.assertLess(abs(honest.mean()), 4 * se + 1e-3)
        self.assertGreater(leak.mean(), honest.mean() + 6 * se)


# ------------------------------------------------------------------- PBO under overlap


class PboPurge(unittest.TestCase):
    def test_the_left_out_periods_dont_matter(self):
        rng = np.random.default_rng(12)
        R = rng.standard_normal((160, 5)) * 0.01
        H, B = 4, 8
        a = pbo(R, blocks=B, horizon=H)
        X = R.copy()
        for p in np.array_split(np.arange(160), B)[:-1]:
            X[p[-(H - 1):]] = rng.standard_normal((H - 1, 5))
        b = pbo(X, blocks=B, horizon=H)
        np.testing.assert_array_equal(a["logits"], b["logits"])
        self.assertEqual(a["pbo"], b["pbo"])
        self.assertFalse(np.array_equal(pbo(R, blocks=B)["logits"], pbo(X, blocks=B)["logits"]))
        np.testing.assert_array_equal(pbo(R, blocks=B, horizon=1)["logits"], pbo(R, blocks=B)["logits"])
        with self.assertRaises(ValueError):
            pbo(R, blocks=B, horizon=20)  # 20 periods per block: 19 left out leaves 1

    def test_no_edge_rates(self):
        """No-edge scores with the overlap of an IC against H-period returns (each
        a moving sum of H independent draws), 12 blocks of 40 periods, H = 20.
        Unpurged, the in-sample winner's neighbours out of sample share its
        draws, so PBO reads low (about 0.36-0.43); purged, about 0.5 (design 0030 §14)."""
        reps, T, N, H = (1000, 480, 50, 20) if SLOW else (200, 480, 50, 20)
        rng = np.random.default_rng(13)
        plain, purged = [], []
        for _ in range(reps):
            R = moving_sum(rng.standard_normal((T + H - 1, N)), H)[H - 1:]
            plain.append(pbo(R, blocks=12)["pbo"])
            purged.append(pbo(R, blocks=12, horizon=H)["pbo"])
        plain, purged = np.array(plain), np.array(purged)
        d = plain - purged
        se_d, se = d.std(ddof=1) / math.sqrt(reps), purged.std(ddof=1) / math.sqrt(reps)
        if SLOW:
            print(f"\n  PBO on no-edge overlapping scores: unpurged {plain.mean():.3f}, purged {purged.mean():.3f} "
                  f"(se {se:.3f}; paired difference {d.mean():.3f}, se {se_d:.3f})", end="")
        self.assertLess(d.mean(), -4 * se_d)
        self.assertLess(abs(purged.mean() - 0.5), 4 * se)


# -------------------------------------------------------- DSR and the max statistic


class DeflatedSharpeUnderOverlap(unittest.TestCase):
    def test_no_edge_rates(self):
        """p_max with blocks of three horizons reads about 8% at a nominal 5%
        (design 0030 §14: no multiple of the horizon does better, as longer
        blocks leave too few of them); with block=1 it rejects most no-edge
        sweeps (the planted bug). ``dsr_serial`` at that block is conservative.
        The published ``dsr`` assumes i.i.d. periods and is reported, not asserted."""
        reps, T, draws = (400, 1000, 1000) if SLOW else (40, 800, 500)
        for H in (5, 20):
            rng = np.random.default_rng(14 + H)
            block = ov._overlap_block(H)
            p3 = p1 = ser = dsr = 0
            for _ in range(reps):
                R = no_edge_ics(rng, T, 30, H, windows=(5, 10, 20, 40, 60, 80, 100, 120, 160, 200), sources=1)
                d = deflated_sharpe(R, draws=draws, block=block, seed=1)
                p3 += d["p_max"] < 0.05
                ser += d["dsr_serial"] > 0.95
                dsr += d["dsr"] > 0.95
                p1 += deflated_sharpe(R, draws=draws, block=1, seed=1)["p_max"] < 0.05
            if SLOW:
                print(f"\n  H={H}: p_max at block {block} {p3 / reps:.1%}, at block 1 {p1 / reps:.1%}; "
                      f"dsr_serial {ser / reps:.1%}, dsr {dsr / reps:.1%}", end="")
            with self.subTest(H=H):
                self.assertLessEqual(p3 / reps, tolerance(0.08, reps))  # the documented rate
                self.assertLessEqual(ser / reps, tolerance(0.05, reps))
                self.assertGreater(p1 / reps, 0.2)


    @unittest.skipUnless(SLOW, "p_max against sweep length: WEIR_SLOW=1")
    def test_no_edge_rate_by_length(self):
        """p_max at block 3H, H = 20, on sweeps of 1,000, 2,000 and 5,000 periods:
        how its rate moves with more data (design 0030 §14). Printed; each must stay
        within three standard errors of the documented 8%."""
        H, reps = 20, 400
        for T in (1000, 2000, 5000):
            rng = np.random.default_rng(40 + T)
            hits = 0
            for _ in range(reps):
                R = no_edge_ics(rng, T, 30, H, windows=(5, 10, 20, 40, 60, 80, 100, 120, 160, 200), sources=1)
                hits += deflated_sharpe(R, draws=1000, block=ov._overlap_block(H), seed=1)["p_max"] < 0.05
            print(f"\n  H={H}, T={T}: p_max at block {ov._overlap_block(H)} {hits / reps:.1%}", end="")
            with self.subTest(T=T):
                self.assertLessEqual(hits / reps, tolerance(0.08, reps))


# ------------------------------------------------------------------ the sweep and W0977


def _panel_and_forward(H, T=260):
    df = F.a_panel(21, n=10, T=T)
    close = df["close"].unstack(level=1)
    return df, (close.shift(-H) / close - 1.0)


class SweepWithAHorizon(unittest.TestCase):
    def run_sweep(self, score, df):
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            sw = weir.sweep(F.momentum_signal, df, grid={"n": [1, 2, 3, 5, 8, 13]}, score=score, workers=1)
        return sw, [str(w.message) for w in got if issubclass(w.category, WeirWarning) and "W0977" in str(w.message)]

    def test_w0977(self):
        df, fwd = _panel_and_forward(5)
        _, w = self.run_sweep(ic_series(fwd), df)
        self.assertEqual(len(w), 1)  # once per sweep, not per setting
        self.assertIn("horizon", w[0])
        _, w = self.run_sweep(ic_series(fwd, horizon=5), df)
        self.assertEqual(w, [])
        _, w = self.run_sweep(ic_series(fwd, horizon=5, overlap="iid"), df)
        self.assertEqual(len(w), 1)
        self.assertIn("overlap=\"iid\"", w[0])
        _, w = self.run_sweep(ic_series(fwd, horizon=1, overlap="iid"), df)  # no overlap: nothing to warn about
        self.assertEqual(w, [])
        _, w = self.run_sweep(F.NextReturnScore(df["close"]), df)  # a score of the user's own: unknown
        self.assertEqual(w, [])
        self.assertIn("W0977", EXPLANATIONS)
        self.assertIn("horizon", weir.explain_error("W0977"))

    def test_the_statistics_read_the_horizon(self):
        with warnings.catch_warnings():  # an IC of -1 compounds as a ruin in 0017's walk-forward (W0910)
            warnings.filterwarnings("ignore", "W0910", WeirWarning)
            self._statistics_read_the_horizon()

    def _statistics_read_the_horizon(self):
        H = 5
        df, fwd = _panel_and_forward(H, T=420)  # over ten blocks of 3 * H periods
        sw, _ = self.run_sweep(ic_series(fwd, horizon=H), df)
        plain, _ = self.run_sweep(ic_series(fwd), df)
        self.assertEqual(sw.horizon, H)
        self.assertIsNone(plain.horizon)
        pd.testing.assert_frame_equal(sw.returns, plain.returns)
        # the table: the same Sharpe ratios and means, a Hansen-Hodrick interval
        for i in range(len(sw)):
            self.assertEqual(sw.table.at[i, "sharpe"], plain.table.at[i, "sharpe"])
            self.assertEqual(dict(sw.table.loc[i, list(sw_mod.SCORE_STATS)]),
                             dict(pd.Series(sw_mod._score_stats(sw.returns.iloc[:, i], 252, H))))
            self.assertEqual(dict(plain.table.loc[i, list(sw_mod.SCORE_STATS)]),
                             dict(pd.Series(sw_mod._score_stats(plain.returns.iloc[:, i], 252))))
        R = sw.returns
        d = sw.deflated_sharpe(draws=500)
        self.assertEqual(d["p_max"], deflated_sharpe(R, draws=500, block=3 * H)["p_max"])
        self.assertEqual(sw.deflated_sharpe(draws=500, block=1)["p_max"], deflated_sharpe(R, draws=500)["p_max"])
        np.testing.assert_array_equal(sw.pbo(blocks=4)["logits"], pbo(R, blocks=4, horizon=H)["logits"])
        np.testing.assert_array_equal(plain.pbo(blocks=4)["logits"], pbo(R, blocks=4)["logits"])
        wf = sw.walk_forward(train=100, test=40)
        ref = walk_forward(R, train=100, test=40, horizon=H, score=True)  # scores, not compounded (LUC-149)
        pd.testing.assert_series_equal(wf["returns"], ref["returns"])
        self.assertEqual(wf["stats"], ref["stats"])
        self.assertTrue(np.isfinite(ref["stats"]["sharpe_lo"]))
        pd.testing.assert_frame_equal(wf["windows"][list(ref["windows"].columns)], ref["windows"])
        self.assertTrue((wf["windows"]["purged_periods"] > 0).all())
        rep = sw.report(train=100, test=40, draws=500, blocks=4)
        self.assertEqual(rep["horizon"], H)
        self.assertEqual(rep["p_max"], d["p_max"])
        self.assertEqual(rep["dsr_serial"], d["dsr_serial"])
        self.assertEqual(rep["walk_forward_ci"], (ref["stats"]["sharpe_lo"], ref["stats"]["sharpe_hi"]))
        old = plain.report(train=100, test=40, draws=500, blocks=4)
        self.assertNotIn("horizon", old.index)  # no horizon: the report has today's rows
        self.assertNotIn("dsr_serial", old.index)
        self.assertEqual(old["p_max"], deflated_sharpe(R, draws=500)["p_max"])

    def test_a_sweep_too_short_for_its_horizon(self):
        """Fewer than ten blocks of 3 * H periods: no p-value, in the report too, and W0977 says why."""
        df, fwd = _panel_and_forward(5)
        sw, _ = self.run_sweep(ic_series(fwd, horizon=5), df)
        self.assertLess(len(sw.returns), 150)
        with self.assertWarnsRegex(WeirWarning, "W0977: .* blocks of 15: .*Use at least 150 periods"):
            d = sw.deflated_sharpe(draws=200)
        with self.assertWarnsRegex(WeirWarning, "W0977"):
            rep = sw.report(draws=200, blocks=4)
        for name in ("p_max", "n_eff", "dsr_eff", "dsr_serial"):
            self.assertTrue(np.isnan(d[name]) and np.isnan(rep[name]), name)
        self.assertEqual(rep["dsr"], d["dsr"])

    def test_a_score_of_your_own_with_a_horizon(self):
        df, fwd = _panel_and_forward(5)
        score = F.NextReturnScore(df["close"])
        score.horizon = 3
        sw, w = self.run_sweep(score, df)
        self.assertEqual((sw.horizon, w), (3, []))
        score.overlap = "skip"
        sw, _ = self.run_sweep(score, df)
        self.assertEqual(dict(sw.table.loc[0, list(sw_mod.SCORE_STATS)]),
                         dict(pd.Series(sw_mod._score_stats(sw.returns.iloc[:, 0], 252, 3, "skip"))))
        score.overlap = "bad"
        with self.assertRaises(ValueError):
            self.run_sweep(score, df)


if __name__ == "__main__":
    unittest.main()
