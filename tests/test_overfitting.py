"""Overfitting statistics on a returns matrix (design 0017, phase 1; §6 of the design).

    python -m pytest -q tests/test_overfitting.py
    WEIR_SLOW=1 python -m pytest -q tests/test_overfitting.py   # full calibration and timings

By default the calibration runs a reduced version (fewer repetitions and
draws, smaller matrices) so the suite stays fast; ``WEIR_SLOW=1`` runs §6's
sizes (T = 1,000, N = 100, 1,000 repetitions per structure) and the
5,000- and 20,000-setting timings, and prints what it measured.
"""

import itertools
import math
import os
import sys
import time
import unittest
import warnings
from statistics import NormalDist
from typing import ClassVar

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from weir import WeirWarning
from weir import overfitting as ov
from weir.research import (
    choice,
    deflated_sharpe,
    effective_trials,
    ic_series,
    information_coefficient,
    integers,
    loguniform,
    pbo,
    random_settings,
    stats,
    uniform,
    walk_forward,
)

SLOW = bool(os.environ.get("WEIR_SLOW"))
_N = NormalDist()


def no_edge(rng, structure, T, N, phi=0.0):
    """Returns with zero true Sharpe: independent, equicorrelated (rho = 0.9), or
    N/10 blocks of 10 nearly identical settings (rho = 0.98 inside); AR(1) if phi."""
    e = rng.standard_normal((T, N))
    if structure == "equicorrelated":
        e = math.sqrt(0.9) * rng.standard_normal((T, 1)) + math.sqrt(0.1) * e
    elif structure == "blocks":
        e = math.sqrt(0.98) * np.repeat(rng.standard_normal((T, N // 10)), 10, axis=1) + math.sqrt(0.02) * e
    if phi:
        x = np.empty_like(e)
        x[0] = e[0] / math.sqrt(1 - phi * phi)
        for t in range(1, T):
            x[t] = phi * x[t - 1] + e[t]
        e = x
    return 0.01 * e


def binomial_tolerance(p, n):
    return 3 * math.sqrt(p * (1 - p) / n)


# ------------------------------------------------------------------ known distributions


class KnownDistributions(unittest.TestCase):
    def test_psr_agrees_with_stats_interval_on_normal_returns(self):
        # One setting: no selection, so DSR = PSR(0). With normal moments PSR's
        # z-score is Lo's, which stats() uses for its interval.
        rng = np.random.default_rng(7)
        for mu in (0.02, 0.05, -0.03):
            r = rng.normal(mu, 1.0, 2000) * 0.01
            d = deflated_sharpe(r[:, None], draws=100)
            equity = pd.Series(np.concatenate([[1.0], np.cumprod(1 + r)]))
            st = stats(equity, [], capital=1.0, periods=252, freq=None)
            sr = st["sharpe"] / math.sqrt(252)
            se = (st["sharpe"] - st["sharpe_lo"]) / 1.96 / math.sqrt(252)
            self.assertAlmostEqual(d["sharpe_best"], sr, places=10)
            self.assertAlmostEqual(d["sr0"], 0.0)
            self.assertAlmostEqual(d["dsr"], _N.cdf(sr / se), delta=2e-3)

    def test_normal_moments(self):
        # Kurtosis, not excess kurtosis: 3 for a normal distribution.
        r = np.random.default_rng(3).standard_normal(200_000)
        skew, kurt = ov._skew_kurt(r)
        self.assertAlmostEqual(skew, 0.0, delta=0.02)
        self.assertAlmostEqual(kurt, 3.0, delta=0.05)
        d = deflated_sharpe(np.random.default_rng(4).standard_normal((5000, 3)), draws=100)
        self.assertAlmostEqual(d["kurtosis"], 3.0, delta=0.25)
        # With normal moments the denominator is Lo's: 1 + SR^2 / 2.
        for sr in (0.1, 0.5, 1.0):
            z = _N.inv_cdf(ov._psr(sr, 0.0, 5, 0.0, 3.0))
            self.assertAlmostEqual(z, sr * 2 / math.sqrt(1 + sr * sr / 2), places=9)

    def test_expected_maximum_against_integration(self):
        # e(N) against E[max of N standard normals] by numerical integration.
        # Measured relative error of the published approximation: -7.9% at
        # N = 2, at most 2.6% for 3 <= N < 100, under 1% from N = 100, under
        # 0.5% from N = 1,000 (0.15% at 100,000).
        x = np.linspace(-12, 12, 120_001)
        cdf = np.array([_N.cdf(v) for v in x[::100]])
        cdf = np.interp(x, x[::100], cdf)
        pdf = np.exp(-x * x / 2) / math.sqrt(2 * math.pi)
        for n, tol in [(2, 0.08), (3, 0.026), (5, 0.026), (10, 0.026), (50, 0.026), (100, 0.01),
                       (1000, 0.005), (10_000, 0.005), (100_000, 0.005)]:
            exact = getattr(np, "trapezoid", getattr(np, "trapz", None))(x * n * pdf * cdf ** (n - 1), x)
            self.assertLess(abs(ov._expected_max(n) / exact - 1), tol, n)

    def test_published_dsr_example(self):
        # Bailey and López de Prado (2014), section 4's example: 100 trials, the best
        # annualised SR 2.5, V of annualised SRs 1/2, 1,250 daily observations (250 a
        # year), skewness -3, kurtosis 10: SR0 = 0.1132 per day, DSR = 0.9004.
        sr0 = math.sqrt(0.5 / 250) * ov._expected_max(100)
        self.assertEqual(round(sr0, 4), 0.1132)
        self.assertEqual(round(ov._psr(2.5 / math.sqrt(250), sr0, 1250, -3.0, 10.0), 4), 0.9004)

    def test_dsr_known_answer_through_the_public_function(self):
        # Recomputed here from the formulas of §4.2, independently of the module,
        # with duplicate and flat columns that must not count.
        rng = np.random.default_rng(17)
        T = 400
        base = rng.standard_normal((T, 7)) * 0.01 + rng.normal(0.0005, 0.0005, 7)
        R = np.column_stack([base, base[:, [2, 2, 5]], np.zeros(T), np.full(T, 0.001)])
        df = pd.DataFrame(R, columns=[f"c{i}" for i in range(R.shape[1])])
        d = deflated_sharpe(df, draws=3000, seed=4)

        sr = [float(np.mean(base[:, j]) / np.std(base[:, j], ddof=1)) for j in range(7)]
        n = 7
        mean_sr = sum(sr) / n
        V = sum((x - mean_sr) ** 2 for x in sr) / (n - 1)
        g = 0.5772156649015329
        e_n = (1 - g) * _N.inv_cdf(1 - 1 / n) + g * _N.inv_cdf(1 - 1 / (n * math.e))
        sr0 = math.sqrt(V) * e_n
        b = int(np.argmax(sr))
        r = base[:, b]
        m = r.mean()
        m2 = sum((x - m) ** 2 for x in r) / T
        skew = sum((x - m) ** 3 for x in r) / T / m2 ** 1.5
        kurt = sum((x - m) ** 4 for x in r) / T / m2 ** 2

        def psr(star, scale=1.0):
            den = (1 - skew * sr[b] + (kurt - 1) / 4 * sr[b] ** 2) * scale
            return _N.cdf((sr[b] - star) * math.sqrt(T - 1) / math.sqrt(den))

        self.assertEqual(d["n"], 7)
        self.assertEqual(d["best"], f"c{b}")
        self.assertAlmostEqual(d["V"], V, delta=1e-12 * V)
        self.assertAlmostEqual(d["sr0"], sr0, delta=1e-10 * sr0)
        self.assertAlmostEqual(d["dsr"], psr(sr0), places=10)
        self.assertAlmostEqual(d["dsr_eff"], psr(d["expected_max"]), places=10)
        self.assertEqual(d["p_max"], (1 + int(np.sum(d["draws"] >= sr[b]))) / (3000 + 1))
        self.assertEqual(d["dsr_serial"], d["dsr"])  # block=1: no correction

        # block > 1 changes the draws and dsr_serial, never the published dsr.
        z = (r - r.mean()) / r.std(ddof=1)
        sums = [float(np.sum(z[a:a + 10])) for a in range(0, T, 10)]
        lrv = sum(x * x for x in sums) / (T - 1)
        d10 = deflated_sharpe(df, draws=3000, seed=4, block=10)
        self.assertEqual(d10["dsr"], d["dsr"])
        self.assertAlmostEqual(d10["dsr_serial"], psr(sr0, lrv), places=10)
        self.assertAlmostEqual(d10["dsr_eff"], psr(d10["expected_max"]), places=10)

    def test_fewer_than_ten_blocks_give_no_answer(self):
        """So few blocks call noise significant: the four statistics that read them are NaN, and W0977 says why, at
        the caller's line. Ten blocks, or `block=1`, change nothing."""
        blank = {"p_max", "n_eff", "dsr_eff", "dsr_serial"}
        X = np.random.default_rng(5).standard_normal((200, 4)) * 0.01
        for T, block in ((199, 20), (30, 4), (90, 60), (60, 60), (40, 100)):
            with self.assertWarnsRegex(WeirWarning, f"W0977: {T} periods are too few for blocks of {block}: .*"
                                                    f"Use at least {10 * block} periods") as w:
                d = deflated_sharpe(X[:T], draws=200, block=block)
            self.assertEqual(w.filename, __file__)
            self.assertEqual({k for k in d if isinstance(d[k], float) and math.isnan(d[k])}, blank)
            self.assertEqual({k: d[k] for k in ("dsr", "sr0", "best", "sharpe_best")},
                             {k: v for k, v in deflated_sharpe(X[:T], draws=200).items()
                              if k in ("dsr", "sr0", "best", "sharpe_best")})
            with self.assertWarnsRegex(WeirWarning, "so n_eff is NaN"):
                self.assertTrue(math.isnan(effective_trials(X[:T], draws=200, block=block)["n_eff"]))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for T, block in ((200, 20), (30, 3), (30, 1), (200, 1)):
                d = deflated_sharpe(X[:T], draws=200, block=block)
                self.assertFalse(any(math.isnan(d[k]) for k in blank))
                self.assertFalse(math.isnan(effective_trials(X[:T], draws=200, block=block)["n_eff"]))

    def test_p_max_counts_the_observed_statistic(self):
        # (1 + #{M_b >= best}) / (B + 1): never 0, even when no draw reaches the best.
        X = np.random.default_rng(3).standard_normal((300, 10)) * 0.01
        X[:, 4] += 0.01
        d = deflated_sharpe(X, draws=250)
        self.assertEqual(d["p_max"], 1 / 251)

    def test_too_few_periods_are_refused(self):
        X = np.random.default_rng(0).standard_normal((29, 3))
        with self.assertRaisesRegex(ValueError, "at least 30"):
            deflated_sharpe(X)
        with self.assertRaisesRegex(ValueError, "at least 30"):
            effective_trials(X)
        deflated_sharpe(X[:30][:, :2].repeat(2, axis=0)[:30], draws=100)

    def test_multiplier_scale_is_exact(self):
        # The draws are g @ Z / sqrt(T (T - 1)), with g the generator's first chunk.
        R = np.random.default_rng(12).standard_normal((400, 5)) * 0.01
        T = len(R)
        Y = next(ov._multiplier_sums(R, draws=200, block=1, seed=9)).astype(np.float64)
        g = np.random.default_rng(9).standard_normal((200, T), dtype=np.float32).astype(np.float64)
        Z = (R - R.mean(axis=0)) / R.std(axis=0, ddof=1) / math.sqrt(T * (T - 1))
        np.testing.assert_allclose(Y, g @ Z, rtol=1e-4, atol=1e-6)  # a sqrt(T * T) would be off by 0.125%

    def test_effective_trials_on_known_structures(self):
        # Measured medians over 20 seeds (design 0017 §12): about 80 for 100
        # independent settings, 81 equicorrelated, 12 for 10 clusters of 10.
        meds = {}
        for structure in ("independent", "equicorrelated", "blocks"):
            vals = [effective_trials(no_edge(np.random.default_rng(seed), structure, 1000, 100), draws=2000)["n_eff"]
                    for seed in range(8)]
            meds[structure] = float(np.median(vals))
        self.assertTrue(55 <= meds["independent"] <= 100, meds)
        self.assertTrue(55 <= meds["equicorrelated"] <= 100, meds)
        self.assertTrue(7 <= meds["blocks"] <= 25, meds)

    def test_multiplier_covariance_is_correlation_over_T(self):
        rng = np.random.default_rng(11)
        T = 400
        base = rng.standard_normal((T, 3))
        R = np.column_stack([base[:, 0], 0.6 * base[:, 0] + 0.8 * base[:, 1], base[:, 2] - 0.5 * base[:, 0]]) * 0.01
        Y = np.concatenate(list(ov._multiplier_sums(R, draws=60_000, block=1, seed=0))).astype(np.float64)
        target = np.corrcoef(R, rowvar=False) / T
        np.testing.assert_allclose(np.cov(Y, rowvar=False), target, atol=0.03 / T)
        # Blocks: the variance is the long-run variance of the column, over T.
        Yb = np.concatenate(list(ov._multiplier_sums(R[:, :1], draws=60_000, block=8, seed=0))).astype(np.float64)
        self.assertAlmostEqual(Yb.var() * T, ov._lrv_ratio(R[:, 0], 8), delta=0.03)

    def test_deterministic_for_a_seed(self):
        R = np.random.default_rng(2).standard_normal((300, 40)) * 0.01
        a, b = deflated_sharpe(R, seed=5, draws=2000), deflated_sharpe(R, seed=5, draws=2000)
        np.testing.assert_array_equal(a["draws"], b["draws"])
        self.assertEqual(a["p_max"], b["p_max"])
        self.assertNotEqual(a["p_max"], deflated_sharpe(R, seed=6, draws=2000)["p_max"])
        e = effective_trials(R, seed=5, draws=2000)
        np.testing.assert_array_equal(e["draws"], a["draws"])
        self.assertEqual(e["n_eff"], a["n_eff"])
        self.assertEqual(pbo(R)["pbo"], pbo(pd.DataFrame(R))["pbo"])

    def test_layout_and_frame_inputs_agree(self):
        R = np.random.default_rng(9).standard_normal((300, 30)) * 0.01
        a = deflated_sharpe(R, draws=1000)
        b = deflated_sharpe(np.asfortranarray(R), draws=1000)
        c = deflated_sharpe(pd.DataFrame(R, columns=[f"s{i}" for i in range(30)]), draws=1000)
        self.assertAlmostEqual(a["dsr"], b["dsr"], places=12)  # summation order may differ in the last bit
        self.assertAlmostEqual(a["p_max"], c["p_max"], places=3)
        self.assertEqual(c["best"], f"s{a['best']}")


# --------------------------------------------------------------------------- dedupe


class Dedupe(unittest.TestCase):
    def test_identical_columns_count_once_everywhere(self):
        rng = np.random.default_rng(5)
        R = rng.standard_normal((500, 6)) * 0.01
        dup = np.column_stack([R, R[:, [1, 1, 4]], np.zeros(500)])  # three copies and a flat column
        a, b = deflated_sharpe(R, draws=1000), deflated_sharpe(dup, draws=1000)
        self.assertEqual(b["n"], 6)
        for k in ("dsr", "sr0", "V", "n_eff", "dsr_eff", "p_max", "sharpe_best"):
            self.assertEqual(a[k], b[k], k)
        self.assertEqual(effective_trials(dup, draws=1000)["n"], 6)
        pa, pb = pbo(R), pbo(dup)
        self.assertEqual(pa["pbo"], pb["pbo"])
        np.testing.assert_array_equal(pa["logits"], pb["logits"])
        self.assertEqual(pb["n"], 6)
        # -0.0 and 0.0 are the same return.
        z = R.copy()
        z[R[:, 0] == R[:, 0].min(), 0] = 0.0
        neg = z.copy()
        neg[neg == 0.0] = -0.0
        self.assertEqual(deflated_sharpe(np.column_stack([z, neg[:, :1]]), draws=100)["n"], 6)

    def test_fingerprint_collision_never_merges(self):
        R = np.random.default_rng(1).standard_normal((50, 4))
        real = ov._fingerprints

        try:
            ov._fingerprints = lambda X: np.zeros(X.shape[1], dtype=np.uint64)  # every column collides
            self.assertEqual(list(ov._distinct(np.column_stack([R, R[:, :1]]))), [0, 1, 2, 3])
        finally:
            ov._fingerprints = real

    def test_nan_is_a_zero_return_and_all_nan_rows_drop(self):
        R = np.random.default_rng(3).standard_normal((100, 3)) * 0.01
        withnan = np.vstack([np.full((1, 3), np.nan), R])
        withnan[5, 1] = np.nan
        filled = R.copy()
        filled[4, 1] = 0.0
        self.assertEqual(deflated_sharpe(withnan, draws=100)["dsr"], deflated_sharpe(filled, draws=100)["dsr"])


# ---------------------------------------------------------------------------- PBO


def reference_cscv(X, S):
    """CSCV by the paper's recipe, one split at a time, with plain loops."""
    T, N = X.shape
    parts = np.array_split(np.arange(T), S)
    logits, ins_best, oos_best = [], [], []

    def sr(rows):
        m = X[rows]
        sd = m.std(axis=0, ddof=1)
        return np.where(sd > 0, m.mean(axis=0) / np.where(sd > 0, sd, 1), 0.0)

    for J in itertools.combinations(range(S), S // 2):
        ins = np.concatenate([parts[j] for j in J])
        oos = np.concatenate([parts[j] for j in range(S) if j not in J])
        a, b = sr(ins), sr(oos)
        star = int(np.argmax(a))
        rank = sum(1.0 for v in b if v < b[star]) + (sum(1.0 for v in b if v == b[star]) + 1) / 2
        w = rank / (N + 1)
        logits.append(math.log(w / (1 - w)))
        ins_best.append(a[star])
        oos_best.append(b[star])
    return np.array(logits), np.array(ins_best), np.array(oos_best)


class ProbabilityOfOverfitting(unittest.TestCase):
    def test_against_reference_implementation(self):
        rng = np.random.default_rng(21)
        for T, N, S in [(120, 7, 6), (203, 12, 8), (64, 5, 16)]:
            X = rng.standard_normal((T, N)) * 0.01 + rng.normal(0, 0.002, N)
            X[: T // 3, 2] = 0.0  # a half with no variance gets a Sharpe ratio of 0
            got = pbo(X, blocks=S)
            logits, ib, ob = reference_cscv(X, S)
            np.testing.assert_allclose(got["logits"], logits, rtol=1e-9, atol=1e-12)
            np.testing.assert_allclose(got["is_metric"], ib, rtol=1e-9, atol=1e-12)
            np.testing.assert_allclose(got["oos_metric"], ob, rtol=1e-9, atol=1e-12)
            self.assertEqual(got["pbo"], float(np.mean(logits <= 0)))
            self.assertEqual(got["splits"], math.comb(S, S // 2))
            self.assertEqual(got["p_oos_loss"], float(np.mean(ob < 0)))
            slope = float(np.sum((ib - ib.mean()) * (ob - ob.mean())) / np.sum((ib - ib.mean()) ** 2))
            self.assertAlmostEqual(got["degradation"]["slope"], slope, places=9)
            self.assertAlmostEqual(got["degradation"]["intercept"], float(ob.mean() - slope * ib.mean()), places=9)

    def test_default_has_all_12870_splits(self):
        X = np.random.default_rng(0).standard_normal((320, 10))
        self.assertEqual(pbo(X)["splits"], 12_870)

    def test_ties_go_to_the_first_setting(self):
        X = np.random.default_rng(0).standard_normal((64, 3))
        X = np.column_stack([X[:, 0], X[:, 0] * 2.0, X[:, 1]])  # equal Sharpe ratios, different columns
        got = pbo(X, blocks=4)
        logits, _, _ = reference_cscv(X, 4)
        np.testing.assert_allclose(got["logits"], logits, rtol=1e-9)

    def test_no_edge_mean_is_about_half(self):
        rng = np.random.default_rng(31)
        reps = 40 if SLOW else 20
        vals = [pbo(no_edge(rng, "independent", 1000, 50))["pbo"] for _ in range(reps)]
        self.assertLess(abs(np.mean(vals) - 0.5), 0.12, vals)

    def test_strong_edge_is_found(self):
        rng = np.random.default_rng(32)
        X = no_edge(rng, "independent", 1000, 50)
        X[:, 7] += 0.3 * 0.01  # a per-period Sharpe ratio of 0.3
        got = pbo(X)
        self.assertLess(got["pbo"], 0.05)
        self.assertLess(got["p_oos_loss"], 0.05)
        d = deflated_sharpe(X, draws=2000)
        self.assertGreater(d["dsr"], 0.95)
        self.assertEqual(d["best"], 7)
        self.assertLess(d["p_max"], 0.01)

    def test_metric_mean_and_errors(self):
        X = np.random.default_rng(0).standard_normal((100, 4))
        self.assertEqual(pbo(X, blocks=4, metric="mean")["splits"], 6)
        with self.assertRaises(ValueError):
            pbo(X, blocks=5)
        with self.assertRaises(ValueError):
            pbo(X, metric="sortino")
        with self.assertRaises(ValueError):
            pbo(np.column_stack([X[:, 0], X[:, 0]]))


# --------------------------------------------------------- calibration and power (§6)


def calibrate(structure, *, T, N, reps, draws, phi=0.0, block=1, seed=0):
    rng = np.random.default_rng(seed)
    dsr = dsr_eff = dsr_serial = pmax = 0
    for k in range(reps):
        d = deflated_sharpe(no_edge(rng, structure, T, N, phi), draws=draws, block=block, seed=k)
        dsr += d["dsr"] > 0.95
        dsr_eff += d["dsr_eff"] > 0.95
        dsr_serial += d["dsr_serial"] > 0.95
        pmax += d["p_max"] < 0.05
    return dsr / reps, dsr_eff / reps, dsr_serial / reps, pmax / reps


class Calibration(unittest.TestCase):
    """No edge must come out not significant at the stated rate."""

    if SLOW:
        T, N, REPS, DRAWS = 1000, 100, 1000, 2000
    else:
        T, N, REPS, DRAWS = 400, 40, 300, 500

    def check(self, structure, phi=0.0, block=1, seed=0):
        dsr, dsr_eff, dsr_serial, pmax = calibrate(structure, T=self.T, N=self.N, reps=self.REPS,
                                                   draws=self.DRAWS, phi=phi, block=block, seed=seed)
        tol = binomial_tolerance(0.05, self.REPS)
        if SLOW:
            print(f"\n  {structure}, phi={phi}, block={block}, {self.REPS} reps: DSR>0.95 {dsr:.3f}, "
                  f"dsr_eff>0.95 {dsr_eff:.3f}, dsr_serial>0.95 {dsr_serial:.3f}, p_max<0.05 {pmax:.3f} "
                  f"(tolerance ±{tol:.3f})", end="")
        self.assertLessEqual(dsr, 0.05 + tol)
        self.assertLessEqual(dsr_serial, 0.05 + tol)
        self.assertLess(abs(pmax - 0.05), tol)

    def test_independent(self):
        self.check("independent", seed=1)

    def test_equicorrelated(self):
        self.check("equicorrelated", seed=2)

    def test_blocks(self):
        self.check("blocks", seed=3)

    def test_independent_ar1(self):
        self.check("independent", phi=0.2, block=10, seed=4)

    def test_equicorrelated_ar1(self):
        self.check("equicorrelated", phi=0.2, block=10, seed=5)

    def test_blocks_ar1(self):
        self.check("blocks", phi=0.2, block=10, seed=6)

    def test_block_one_on_ar1_over_rejects(self):
        # Why block= exists: i.i.d. multipliers on autocorrelated returns
        # understate the null's spread.
        _, _, _, pmax = calibrate("independent", T=self.T, N=self.N, reps=150, draws=self.DRAWS, phi=0.2, seed=8)
        self.assertGreater(pmax, 0.08)

    def test_walk_forward_interval_excludes_zero_at_the_stated_rate(self):
        rng = np.random.default_rng(41)
        reps = 400 if SLOW else 150
        hits = 0
        for _ in range(reps):
            X = no_edge(rng, "independent", 1000, 30)
            st = walk_forward(X, train=250, test=50, periods=252)["stats"]
            hits += st["sharpe_lo"] > 0 or st["sharpe_hi"] < 0
        if SLOW:
            print(f"\n  walk-forward interval excludes zero: {hits / reps:.3f} of {reps}", end="")
        self.assertLessEqual(hits / reps, 0.05 + binomial_tolerance(0.05, reps))

    def test_power_of_the_max_statistic(self):
        # One setting with a per-period Sharpe ratio of 0.1 among 99 with none,
        # T = 1,000: §7.1 measured 41% detection at 5%.
        reps = 400 if SLOW else 100
        rng = np.random.default_rng(51)
        found = 0
        for k in range(reps):
            X = no_edge(rng, "independent", 1000, 100)
            X[:, 0] += 0.1 * 0.01
            d = deflated_sharpe(X, draws=self.DRAWS, seed=k)
            found += d["p_max"] < 0.05
        if SLOW:
            print(f"\n  power, SR 0.1 among 100: {found / reps:.3f} of {reps}", end="")
        self.assertGreaterEqual(found / reps, 0.40)


# ------------------------------------------------------------------- walk-forward


def frame(R, start="2020-01-01", freq="D"):
    return pd.DataFrame(R, index=pd.date_range(start, periods=len(R), freq=freq),
                        columns=[f"s{i}" for i in range(R.shape[1])])


class WalkForward(unittest.TestCase):
    def test_ties_go_to_the_first_setting(self):
        rng = np.random.default_rng(1)
        a = rng.standard_normal(40) * 0.01 + 0.002
        worse = a - 0.004
        R = np.column_stack([worse, a, a, a])
        w = walk_forward(R, train=20, test=10)
        self.assertEqual(list(w["windows"]["pick"]), [1, 1])
        np.testing.assert_array_equal(w["returns"].to_numpy(), a[20:])

    def test_switching_cost_is_charged_at_the_start_of_the_window(self):
        # Two settings holding opposite positions: whichever did better in the
        # last 10 periods is picked, so the pick alternates with the sign.
        sign = np.repeat([1.0, -1.0, 1.0, -1.0, 1.0], 10)
        base = 0.01 + 0.001 * np.sin(np.arange(50))
        R = np.column_stack([sign * base, -sign * base])
        w = walk_forward(R, train=10, test=10, anchored=False, switch_cost=0.001)
        win = w["windows"]
        self.assertEqual(list(win["pick"]), [0, 1, 0, 1])
        self.assertEqual(list(win["switch_cost"]), [0.0, 0.001, 0.001, 0.001])
        oos = w["returns"].to_numpy()
        expect = np.concatenate([R[10:20, 0], R[20:30, 1], R[30:40, 0], R[40:50, 1]])
        charged = expect.copy()
        for k in (10, 20, 30):  # the first period of the 2nd, 3rd and 4th test windows
            charged[k] = (1 - 0.001) * (1 + expect[k]) - 1
        np.testing.assert_allclose(oos, charged, rtol=0, atol=1e-15)
        # A function of (k, old, new, boundary) works the same way.
        calls = []
        w2 = walk_forward(R, train=10, test=10, anchored=False,
                          switch_cost=lambda k, old, new, at: calls.append((k, old, new, at)) or 0.001)
        np.testing.assert_array_equal(w2["returns"].to_numpy(), oos)
        self.assertEqual(calls, [(1, 0, 1, 20), (2, 1, 0, 30), (3, 0, 1, 40)])

    def test_anchored_and_rolling_windows_in_calendar_time(self):
        R = np.random.default_rng(3).standard_normal((400, 5)) * 0.01
        df = frame(R)
        a = walk_forward(df, train="100D", test="30D")
        win = a["windows"]
        self.assertEqual(win["test_start"].iloc[0], pd.Timestamp("2020-04-10"))
        self.assertEqual(win["test_end"].iloc[0], pd.Timestamp("2020-05-09"))
        self.assertTrue((win["train_start"] == pd.Timestamp("2020-01-01")).all())
        self.assertEqual(len(win), math.ceil(300 / 30))
        self.assertEqual(win["test_periods"].iloc[-1], 300 - 30 * 9)
        self.assertEqual(a["returns"].index[0], pd.Timestamp("2020-04-10"))
        self.assertEqual(len(a["returns"]), 300)
        r = walk_forward(df, train="100D", test="30D", anchored=False)
        rw = r["windows"]
        self.assertTrue((rw["train_periods"] == 100).all())
        self.assertTrue(((rw["test_start"] - rw["train_start"]) == pd.Timedelta("100D")).all())
        # Business days: a window is the periods whose timestamps fall in it.
        b = walk_forward(frame(R, freq="B"), train="140D", test="28D")
        self.assertTrue((b["windows"]["test_periods"] == 20).iloc[:-1].all())

    def test_min_trades_and_cash(self):
        R = np.random.default_rng(5).standard_normal((60, 3)) * 0.01
        R[:, 2] += 0.01  # the best setting by far
        trades = np.zeros((60, 3))
        trades[::5, :2] = 1  # settings 0 and 1 trade every 5 periods, setting 2 never closes one
        w = walk_forward(R, train=20, test=20, trades=trades, min_trades=3)
        self.assertNotIn(2, list(w["windows"]["pick"]))
        w = walk_forward(R, train=20, test=20, trades=trades, min_trades=100)
        self.assertEqual(w["cash_windows"], 2)
        self.assertTrue((w["returns"] == 0).all())
        with self.assertRaises(ValueError):
            walk_forward(R, train=20, test=20, min_trades=1)

    def test_reports_median_and_reference(self):
        R = np.random.default_rng(6).standard_normal((300, 9)) * 0.01
        df = frame(R)
        w = walk_forward(df, train=100, test=50, reference="s3", periods=365)
        win = w["windows"]
        row = win.iloc[1]
        test = R[150:200]
        sr = test.mean(axis=0) / test.std(axis=0, ddof=1) * math.sqrt(365)
        self.assertAlmostEqual(row["median_test_sharpe"], float(np.median(sr)), places=10)
        self.assertAlmostEqual(row["reference_test_sharpe"], float(sr[3]), places=10)
        pick = int(row["pick"][1:])
        self.assertEqual(row["test_rank"], int(np.sum(sr > sr[pick])) + 1)
        self.assertAlmostEqual(row["test_sharpe"], float(sr[pick]), places=10)
        oos = w["returns"].to_numpy()
        self.assertAlmostEqual(w["stats"]["sharpe"], oos.mean() / oos.std(ddof=1) * math.sqrt(365), places=6)
        self.assertNotAlmostEqual(walk_forward(df, train=100, test=50, periods=252)["stats"]["sharpe"],
                                  w["stats"]["sharpe"], places=3)
        self.assertEqual(w["stats"]["trades"], 0)
        self.assertGreaterEqual(w["picks"], 1)

    def test_duration_and_number_mixed_are_refused(self):
        df = frame(np.random.default_rng(0).standard_normal((200, 3)) * 0.01)
        for kw in ({"train": "100D", "test": 30}, {"train": 100, "test": "30D"}):
            with self.assertRaisesRegex(ValueError, "both as durations"):
                walk_forward(df, **kw)

    def test_select_function(self):
        R = np.random.default_rng(8).standard_normal((100, 4)) * 0.01
        w = walk_forward(frame(R), train=50, test=25, select=lambda tr: tr.columns[-1])
        self.assertEqual(list(w["windows"]["pick"]), ["s3", "s3"])
        w = walk_forward(frame(R), train=50, test=25, select=lambda tr: None)
        self.assertEqual(w["cash_windows"], 2)


class NoLookahead(unittest.TestCase):
    """For random sweeps and windows: changing every return after the end of
    training window k leaves picks 1..k unchanged; truncating the data at any
    period leaves every earlier out-of-sample return unchanged; the selection
    function only ever sees training rows."""

    def cases(self, n):
        rng = np.random.default_rng(1234)
        for _ in range(n):
            T = int(rng.integers(120, 400))
            N = int(rng.integers(2, 12))
            R = rng.standard_normal((T, N)) * 0.01 + rng.normal(0, 0.001, N)
            anchored = bool(rng.integers(0, 2))
            if rng.integers(0, 2):
                kw = {"train": int(rng.integers(5, 60)), "test": int(rng.integers(3, 40))}
                data = R
            else:
                kw = {"train": f"{int(rng.integers(5, 90))}D", "test": f"{int(rng.integers(3, 50))}D"}
                data = frame(R, freq=str(rng.choice(["D", "B"])))
            yield rng, R, data, dict(kw, anchored=anchored)

    def test_picks_ignore_later_returns(self):
        for rng, R, data, kw in self.cases(60):
            base = walk_forward(data, **kw)
            win = base["windows"]
            index = np.arange(len(R)) if isinstance(data, np.ndarray) else data.index
            for k in sorted(set(rng.choice(len(win), size=min(4, len(win)), replace=False).tolist())):
                cut = int(np.searchsorted(index, win["test_start"].iloc[k]))  # training window k ends before it
                changed = R.copy()
                changed[cut:] = rng.standard_normal(changed[cut:].shape) * 0.05
                if not isinstance(data, np.ndarray):
                    changed = pd.DataFrame(changed, index=data.index, columns=data.columns)
                got = walk_forward(changed, **kw)["windows"]["pick"]
                self.assertEqual(list(got.iloc[:k + 1]), list(win["pick"].iloc[:k + 1]), (kw, k))

    def test_truncation_leaves_earlier_returns_unchanged(self):
        for rng, R, data, kw in self.cases(60):
            base = walk_forward(data, **kw)["returns"]
            for _ in range(5):
                end = int(rng.integers(len(R) // 2, len(R)))
                cut = data[:end] if isinstance(data, np.ndarray) else data.iloc[:end]
                try:
                    got = walk_forward(cut, **kw)["returns"]
                except ValueError:
                    continue  # no test window left
                pd.testing.assert_series_equal(got, base.iloc[:len(got)], check_freq=False)

    def test_selection_sees_training_rows_only(self):
        for rng, R, data, kw in self.cases(40):
            seen = []

            def guarded(train, seen=seen):
                seen.append(train.index.max())
                return train.columns[int(np.argmax(train.mean().to_numpy()))]

            win = walk_forward(data, select=guarded, **kw)["windows"]
            starts = list(win["test_start"][win["train_periods"] > 0])
            self.assertEqual(len(seen), len(starts))
            for last, start in zip(seen, starts):
                self.assertLess(last, start)


# --------------------------------------------------------------- random settings


class RandomSettings(unittest.TestCase):
    SPACE: ClassVar[dict] = {"key": uniform(0.5, 4.0), "atr_period": integers(5, 30), "comm_pct": choice([0.0, 0.1]),
                             "window": loguniform(5, 500), "fixed": "ema"}

    def test_same_seed_same_table(self):
        a = random_settings(self.SPACE, 1000, seed=1)
        pd.testing.assert_frame_equal(a, random_settings(self.SPACE, 1000, seed=1))
        self.assertFalse(a.equals(random_settings(self.SPACE, 1000, seed=2)))
        self.assertEqual(list(a.columns), list(self.SPACE))
        self.assertEqual(len(a), 1000)

    def test_ranges(self):
        a = random_settings(self.SPACE, 5000, seed=3)
        self.assertTrue(a["key"].between(0.5, 4.0).all())
        self.assertEqual((a["atr_period"].min(), a["atr_period"].max()), (5, 30))  # both ends included
        self.assertEqual(set(a["comm_pct"]), {0.0, 0.1})
        self.assertTrue(a["window"].between(5, 500).all())
        self.assertAlmostEqual(float(np.median(np.log(a["window"]))), math.log(50), delta=0.1)
        self.assertTrue((a["fixed"] == "ema").all())
        with self.assertRaises(TypeError):
            random_settings({"k": [1, 2]}, 3)


class NullableReturns(unittest.TestCase):
    def test_missing_values_read_as_nan(self):
        """``pd.NA`` in a nullable column is NaN, as pandas 3 reads it; pandas before 3 refuses it (LUC-165)."""
        rng = np.random.default_rng(3)
        plain = pd.DataFrame(rng.normal(0, 0.01, (200, 3)))
        plain.iloc[0] = np.nan
        plain.iloc[50, 1] = np.nan
        nullable = plain.astype("Float64")
        self.assertTrue(nullable.isna().equals(plain.isna()))
        self.assertEqual(pbo(nullable)["pbo"], pbo(plain)["pbo"])
        got, want = (walk_forward(r, train=60, test=30)["returns"] for r in (nullable, plain))
        pd.testing.assert_series_equal(got, want)


# --------------------------------------------------------------------- ic_series


def stack(frame):
    """Every cell in long format, NaN ones too. pandas before 2.1 has no ``future_stack=``."""
    try:
        return frame.stack(future_stack=True)
    except TypeError:
        return frame.stack(dropna=False)


class IcSeries(unittest.TestCase):
    def test_against_information_coefficient(self):
        rng = np.random.default_rng(4)
        idx = pd.date_range("2021-01-01", periods=30)
        sig = pd.DataFrame(rng.standard_normal((30, 8)), index=idx, columns=list("abcdefgh"))
        fwd = sig * 0.3 + pd.DataFrame(rng.standard_normal((30, 8)), index=idx, columns=sig.columns)
        sig.iloc[3, :6] = np.nan  # 2 left: NaN
        fwd.iloc[4, 2] = np.nan
        for method in ("spearman", "pearson"):
            ic = ic_series(fwd, method=method)(sig)
            for t in range(30):
                ref = information_coefficient(sig.iloc[t].to_numpy(), fwd.iloc[t].to_numpy(), method)
                if math.isnan(ref):
                    self.assertTrue(math.isnan(ic.iloc[t]))
                else:
                    self.assertAlmostEqual(ic.iloc[t], ref, places=12)
        long = ic_series(stack(fwd))(stack(sig))
        pd.testing.assert_series_equal(long, ic_series(fwd)(sig), check_names=False)


# ------------------------------------------------------------------------ timings


@unittest.skipUnless(SLOW, "timings: WEIR_SLOW=1")
class Timings(unittest.TestCase):
    def test_5000_and_20000_settings(self):
        for N in (5000, 20_000):
            R = np.random.default_rng(0).standard_normal((2520, N)) * 0.01
            t0 = time.perf_counter()
            X, _, _, mom = ov._prepare(R)
            t1 = time.perf_counter()
            ov._null_maxima(X, draws=10_000, block=1, seed=0, moments=mom)
            t2 = time.perf_counter()
            deflated_sharpe(R)
            t3 = time.perf_counter()
            pbo(R)
            t4 = time.perf_counter()
            print(f"\n  {N} settings x 2,520 periods: prepare {t1 - t0:.2f} s, multiplier draws {t2 - t1:.2f} s, "
                  f"deflated_sharpe {t3 - t2:.2f} s, pbo {t4 - t3:.2f} s", end="")
            self.assertLess(t3 - t2, 30.0)
            self.assertLess(t4 - t3, 30.0)


if __name__ == "__main__":
    unittest.main()
