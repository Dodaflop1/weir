"""Cross-sectional regression (design 0024, phase 2): ``cs_regression`` and ``cs_residual``.

* **Oracles.** Exact least squares on ``Fraction``s, with a dummy per group for ``absorb=``, to a tolerance that grows
  with the exposures' conditioning (§6.1); numpy's ``lstsq`` to the same bound; ``absorb=`` against the regression on
  dummies; and with one exposure, the bits of ``rolling_regression`` over the same pairs (design 0019).
* **The guarantees** on random panel programs: two schedules, backtest == live, causal on both axes.
* **Rust == Python** (phase 3): random programs as a backtest and live, and every output against the exact oracle.
* **Hand cases**, the diagnostics W0226, W0227, W0229, W0921 and W0922, and **planted bugs**.
"""

import math
import os
import random
import sys
import unittest
import warnings
from fractions import Fraction
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import weir  # noqa: E402
from test_cross_section import codes, lane_order, mat, program_panel, quiet, row_schedule  # noqa: E402
from test_cs_research import N_RANDOM, check_rust, gen_research, live_run, planted  # noqa: E402
from test_guarantees import N_PROGRAMS, gen_bool, gen_num, same  # noqa: E402
from test_panel import random_panel  # noqa: E402
from weir import (Bool, Category, Price, Ratio, Volume, WeirWarning, cs_bucket, cs_mean, cs_regression,  # noqa: E402
                  cs_residual, engine_py)
from weir.compiler import Signal  # noqa: E402

N_PANELS = max(12, N_PROGRAMS // 12)
XS = ("x1", "x2", "x3", "x4")
TOL = 2.0 ** -26
# (y, x) whose slope has other bits when the moments are summed in the order of x instead of in lane order
ORDERED = ([1.5, 201326592.0, -0.75, 1.5, 2.0 ** 53], [-0.75, 0.5, 1.5 * 2.0 ** 53, -1.5 * 2.0 ** 53, 1.5])


def section(y, *xs, s=None, g=None, f=None) -> pd.DataFrame:
    """One cross-section in lane order."""
    n = len(y)
    index = pd.MultiIndex.from_product([[pd.Timestamp("2024-01-01")], [f"I{j:05d}" for j in range(n)]])
    cols = {"y": y, **dict(zip(XS, xs)), "s": np.zeros(n) if s is None else s, "g": np.zeros(n) if g is None else g,
            "f": np.ones(n) if f is None else f}
    for x in XS[len(xs):]:
        cols[x] = np.zeros(n)
    return pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in cols.items()}, index=index)


def fit_signal(p, by=False, among=False, absorb=False, min_count=None) -> Signal:
    def prog(y: Ratio, x1: Ratio, x2: Ratio, x3: Ratio, x4: Ratio, s: Category, g: Category, f: Bool):
        kw = {**({"by": s} if by else {}), **({"among": f} if among else {}), **({"absorb": g} if absorb else {})}
        reg = cs_regression(y, [x1, x2, x3, x4][:p], min_count=min_count, **kw)
        out = {"residual": reg.residual, "fitted": reg.fitted, "r2": reg.r2}
        out |= {f"b{i}": b for i, b in enumerate(reg.slopes)}
        return out if absorb else {**out, "intercept": reg.intercept}

    return Signal(prog, name=f"fit_{p}")


SIGNALS = {(p, *k): fit_signal(p, *k) for p in (1, 2, 4)
           for k in ((False, False, False), (True, True, False), (False, True, True), (True, False, True))}


def solve(A, b):
    """Exact Gaussian elimination, None if singular."""
    n = len(A)
    M = [[*row, v] for row, v in zip(A, b)]
    for i in range(n):
        at = next((r for r in range(i, n) if M[r][i] != 0), None)
        if at is None:
            return None
        M[i], M[at] = M[at], M[i]
        for r in range(n):
            if r != i and M[r][i] != 0:
                m = M[r][i] / M[i][i]
                M[r] = [a - m * c for a, c in zip(M[r], M[i])]
    return [M[i][n] / M[i][i] for i in range(n)]


def exact(y, xs, g=None):
    """Exact least squares with an intercept (one per group of ``g``): ``(slopes, residuals, r2, pivot)`` with
    ``pivot`` the smallest share of an exposure's variation that the ones before it leave; slopes None if collinear."""
    y, xs = [Fraction(v) for v in y], [[Fraction(v) for v in x] for x in xs]
    parts: dict = {}
    for j in range(len(y)):
        parts.setdefault(None if g is None else g[j], []).append(j)

    def centred(v):
        out = list(v)
        for part in parts.values():
            m = sum(v[j] for j in part) / len(part)
            for j in part:
                out[j] = v[j] - m
        return out

    yc, xc = centred(y), [centred(x) for x in xs]
    p = len(xs)
    C = [[sum(a * b for a, b in zip(xc[i], xc[j])) for j in range(p)] for i in range(p)]
    pivot, M = Fraction(1), [row[:] for row in C]
    for j in range(p):  # the pivots of the elimination in order: LDL's D
        if C[j][j] == 0 or M[j][j] == 0:
            return None, None, None, Fraction(0)
        pivot = min(pivot, M[j][j] / C[j][j])
        for i in range(j + 1, p):
            m = M[i][j] / M[j][j]
            M[i] = [a - m * b for a, b in zip(M[i], M[j])]
    beta = solve(C, [sum(a * b for a, b in zip(x, yc)) for x in xc])
    res = [yc[j] - sum(b * x[j] for b, x in zip(beta, xc)) for j in range(len(y))]
    cyy = sum(v * v for v in yc)
    r2 = None if cyy == 0 else 1 - sum(r * r for r in res) / cyy
    return beta, res, r2, pivot


def dummies(y, xs, g):
    """The same fit written with a 0/1 column per group, solved exactly: the residuals."""
    names = sorted(set(g))
    cols = [[Fraction(int(v == n)) for v in g] for n in names] + [[Fraction(v) for v in x] for x in xs]
    y = [Fraction(v) for v in y]
    A = [[sum(a * b for a, b in zip(u, v)) for v in cols] for u in cols]
    beta = solve(A, [sum(a * b for a, b in zip(u, y)) for u in cols])
    return None if beta is None else [v - sum(b * c[j] for b, c in zip(beta, cols)) for j, v in enumerate(y)]


def bound(pivot, res, y) -> float:
    """§6.1: the largest error allowed in a residual, relative to the largest one (to the spread of ``y`` in a group
    that the exposures fit exactly, where every residual is 0)."""
    scale = max(abs(float(r)) for r in res) or max(abs(float(v - y[0])) for v in y)
    return 1e-13 / float(pivot) * scale + 4 * math.ulp(max(abs(float(v)) for v in y))


def reg_panel(seed) -> pd.DataFrame:
    """A random long panel for regressions: exposures of different sizes, some coarse, some built from others so that
    small groups are often collinear, NaNs everywhere."""
    df = random_panel(seed + 5_000)
    rng = np.random.default_rng(seed)
    R = len(df)
    y = rng.normal(0, 1, R)
    x = {"x1": rng.normal(1, 0.3, R), "x2": rng.normal(20, 2, R), "x3": rng.normal(0, 1, R) * 1e4,
         "x4": rng.normal(0, 1, R)}
    if seed % 3 == 0:
        x = {k: np.round(v * 2) / 2 for k, v in x.items()}
        y = np.round(y * 4) / 4
    if seed % 5 == 1:
        x["x2"] = 2.0 * x["x1"]
    cols = {"y": y, **x, "s": rng.integers(0, 2, R).astype(float), "g": rng.integers(0, 3, R).astype(float),
            "f": (rng.random(R) < 0.8).astype(float)}
    for v in cols.values():
        v[rng.random(R) < 0.02] = np.nan
    return pd.DataFrame(cols, index=df.index)


def check_exact(seeds=range(N_PANELS), engine="python") -> set:
    """Every output against exact least squares, on random panels. Returns what differs."""
    bad, solved, singular, short = set(), 0, 0, 0
    for seed in seeds:
        df = reg_panel(seed)
        r = lane_order(df)
        pos = pd.Series(np.arange(len(df)), index=df.index)
        for (p, by, among, absorb), sig in SIGNALS.items():
            got = quiet(sig.backtest, df, engine=engine)
            m = r[["y", *XS[:p], *(["s"] if by else []), *(["g"] if absorb else [])]].notna().all(axis=1)
            if among:
                m &= r["f"] == 1.0
            inside = np.zeros(len(df), dtype=bool)
            for _, grp in r[m].groupby(["t_", "s"] if by else ["t_"], sort=False):
                at = pos[grp.index].to_numpy()
                inside[at] = True
                out = got.iloc[at]
                g = grp["g"].tolist() if absorb else None
                y, xs = grp["y"].tolist(), [grp[x].tolist() for x in XS[:p]]
                if len(y) < (len(set(g)) if absorb else 1) + p:
                    short += 1
                    if not out.isna().all().all():
                        bad.add("floor")
                    continue
                beta, res, r2, pivot = exact(y, xs, g)
                if float(pivot) < 1.01 * TOL:
                    singular += 1
                    if float(pivot) < 0.99 * TOL and not out.isna().all().all():
                        bad.add("collinear")
                    continue
                solved += 1
                lim = bound(pivot, res, y)
                if not np.all(np.abs(out["residual"].to_numpy() - np.array([float(v) for v in res])) <= lim):
                    bad.add("residual")
                if not np.all(np.abs(out["fitted"].to_numpy() + out["residual"].to_numpy() - y) <= lim):
                    bad.add("fitted")
                for i, b in enumerate(beta):
                    reach = float(max(xs[i]) - min(xs[i]))
                    if not np.all(np.abs(out[f"b{i}"].to_numpy() - float(b)) * reach
                                  <= 20 * lim / float(pivot) ** 0.5 + 1e-14 * abs(float(b)) * reach):
                        bad.add("slope")
                if r2 is not None and not np.all(np.abs(out["r2"] - float(r2)) <= 1e-12 / float(pivot)):
                    bad.add("r2")
                if not absorb:
                    want = (sum(map(Fraction, y)) - sum(b * sum(map(Fraction, x)) for b, x in zip(beta, xs))) / len(y)
                    size = max(1.0, *(abs(float(b)) * max(map(abs, x)) for b, x in zip(beta, xs)))
                    if not np.all(np.abs(out["intercept"] - float(want)) <= 1e-12 / float(pivot) * size):
                        bad.add("intercept")
            if not got[~inside].isna().all().all():
                bad.add("membership")
    if min(solved, singular, short) < 20:
        bad.add(f"coverage: {solved} solved, {singular} singular, {short} short")
    return bad


def check_accuracy(n_sections=1000) -> float:
    """§6.1's accuracy test: a beta near 1 and a log size near 20, the worst residual error over its bound."""
    rng = np.random.default_rng(11)
    worst = 0.0
    frames = []
    for i in range(n_sections):
        n = int(rng.integers(5, 16))
        df = section(rng.normal(0, 1, n), rng.normal(1, 0.3, n), rng.normal(20, 2, n))
        frames.append(df.rename(index={pd.Timestamp("2024-01-01"): pd.Timestamp("2024-01-01") + pd.Timedelta(days=i)}))
    got = quiet(SIGNALS[2, False, False, False].backtest, pd.concat(frames), engine="python")["residual"].to_numpy()
    at = 0
    for df in frames:
        y, xs = df["y"].tolist(), [df["x1"].tolist(), df["x2"].tolist()]
        _, res, _, pivot = exact(y, xs)
        err = max(abs(a - float(b)) for a, b in zip(got[at:at + len(y)], res))
        worst = max(worst, err / bound(pivot, res, y))
        at += len(y)
    return worst


def check_absorb(n_sections=60) -> bool:
    """``absorb=g`` is the regression with a dummy per group (Frisch, Waugh and Lovell)."""
    rng = np.random.default_rng(12)
    ok = True
    for _ in range(n_sections):
        n = int(rng.integers(8, 20))
        g = rng.integers(0, 4, n).astype(float)
        y = rng.normal(size=n) + 5 * g
        xs = [rng.normal(1, 0.3, n) + g, rng.normal(20, 2, n)]
        got = quiet(SIGNALS[2, False, True, True].backtest, section(y, *xs, g=g), engine="python")["residual"]
        _, _, _, pivot = exact(y, xs, g)
        res = dummies(y, xs, g)
        ok = ok and len(set(g)) + 2 <= n and max(abs(a - float(b)) for a, b in zip(got, res)) <= bound(pivot, res, y)
    return ok


def check_one_exposure(n_sections=200) -> bool:
    """One exposure gives the bits of design 0019's recompute over the same pairs, and of ``rolling_regression``."""
    rng = np.random.default_rng(13)
    kinds = {"b0": 2, "intercept": 3, "fitted": 4, "residual": 5, "r2": 6}

    @weir.signal
    def rolled(y: Ratio, x: Ratio):
        return {"slope": weir.rolling_regression(y, 2, x=x).slope}

    for i in range(n_sections):
        n = int(rng.integers(2, 40))
        y, x = rng.normal(100, 5, n), rng.normal(20, 2, n)
        if i % 4 == 0:
            y = 2.0 * x + 1.0  # a perfect fit: r2 is clamped to 1
        got = quiet(SIGNALS[1, False, False, False].backtest, section(y, x), engine="python")
        co = engine_py._CoMoments()
        co.recompute(list(zip(x.tolist(), y.tolist())))
        for name, kind in kinds.items():
            want = [co.value(kind, True, a, b) for a, b in zip(x.tolist(), y.tolist())]
            if not same(got[name].to_numpy(), np.array(want)):
                return False
    return True


# --- random programs -------------------------------------------------------------------------------------------------
def gen_fit(rng, leaves, s, f, d):
    """A random regression over random per-lane programs, with random `by=`, `among=`, `absorb=` and `min_count=`."""
    xs = [rng.choice(leaves) if rng.random() < 0.5 else gen_num(rng, leaves, d) for _ in range(rng.randint(1, 4))]
    y = gen_num(rng, leaves, d)
    (ykey, _), *found = weir.expr._structures([y, *xs])
    kept, seen = [], {ykey}
    for x, (key, const) in zip(xs, found):  # what W0226 refuses
        if not const and key not in seen:
            seen.add(key)
            kept.append(x)
    if not kept:
        return y
    kw = {}
    groups = [s, cs_bucket(leaves[0], 2, min_count=1)]
    rng.shuffle(groups)
    if rng.random() < 0.4:
        kw["by"] = groups[0]
    if rng.random() < 0.4:
        kw["absorb"] = groups[1]
    r = rng.random()
    if r < 0.3:
        kw["among"] = f
    elif r < 0.5:
        kw["among"] = gen_bool(rng, leaves, 2)
    if rng.random() < 0.3:
        kw["min_count"] = len(kept) + rng.randint(1, 3)
    reg = cs_regression(y, kept, **kw)
    out = [reg.residual, reg.fitted, reg.r2, rng.choice(reg.slopes)]
    return rng.choice(out if "absorb" in kw else [*out, reg.intercept])


def random_signal(seed: int) -> Signal:
    def prog(a: Ratio, b: Ratio, c: Ratio, s: Category, f: Bool):
        rng = random.Random(seed)
        inner = gen_fit(rng, [a, b, c], s, f, rng.randint(1, 2))
        outer = gen_num(rng, [a, b, inner], rng.randint(1, 3))
        if rng.random() < 0.5:
            outer = (gen_fit if rng.random() < 0.5 else gen_research)(rng, [outer, inner, c], s, f, 1)
        return {"x": outer, "y": inner, "resid": cs_residual(a, [b, c], absorb=s)}

    return Signal(prog, name=f"regression_{seed}")


class Oracles(unittest.TestCase):
    def test_exact_least_squares(self):
        self.assertEqual(check_exact(), set())

    def test_accuracy_far_from_zero(self):
        self.assertLessEqual(check_accuracy(), 1.0)

    def test_absorb_is_a_dummy_per_group(self):
        self.assertTrue(check_absorb())

    def test_one_exposure_is_the_rolling_regressions_recompute(self):
        self.assertTrue(check_one_exposure())

    def test_the_public_rolling_regression(self):
        """Over one full window: the two operators' values agree to rounding (one updates, the other recomputes)."""
        rng = np.random.default_rng(1)
        y, x = rng.normal(size=30), rng.normal(size=30)

        @weir.signal
        def rolled(y: Ratio, x: Ratio):
            return weir.rolling_regression(y, 30, x=x).slope

        got = quiet(SIGNALS[1, False, False, False].backtest, section(y, x), engine="python")["b0"].iloc[0]
        self.assertAlmostEqual(got, rolled.backtest(y=y, x=x)[-1], places=13)

    def test_numpys_lstsq(self):
        rng = np.random.default_rng(2)
        for p in (1, 2, 4):
            for _ in range(20):
                n = int(rng.integers(p + 2, 60))
                y, xs = rng.normal(size=n), [rng.normal(size=n) for _ in range(p)]
                got = quiet(SIGNALS[p, False, False, False].backtest, section(y, *xs), engine="python")["residual"]
                A = np.column_stack([np.ones(n), *xs])
                want = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
                _, res, _, pivot = exact(y, xs)
                self.assertLessEqual(np.abs(got - want).max(), bound(pivot, res, y) + 1e-13)

    def test_sixteen_exposures(self):
        rng = np.random.default_rng(3)
        n, xs = 60, [f"v{i}" for i in range(16)]
        cols = {k: rng.normal(size=n) for k in ("y", *xs)}
        ns: dict = {}
        exec("def prog(y: Ratio, " + ", ".join(f"{x}: Ratio" for x in xs) + "):\n    return cs_residual(y, ["
             + ", ".join(xs) + "])", {**globals()}, ns)
        df = pd.DataFrame(cols, index=section(cols["y"]).index)
        got = quiet(Signal(ns["prog"]).backtest, df, engine="python")
        A = np.column_stack([np.ones(n), *(cols[x] for x in xs)])
        want = cols["y"] - A @ np.linalg.lstsq(A, cols["y"], rcond=None)[0]
        np.testing.assert_allclose(got, want, atol=1e-12)


class Guarantees(unittest.TestCase):
    def test_both_schedules_and_live(self):
        for seed in range(N_RANDOM):
            sig, df = random_signal(seed), program_panel(seed)
            batch = mat(quiet(sig.backtest, df, engine="python"))
            with self.subTest(seed=seed):
                self.assertTrue(same(batch, quiet(row_schedule, sig, df)[:sig.ir.n_outputs]), sig.explain())
                self.assertTrue(same(batch, mat(live_run(sig, df)[0])), sig.explain())

    def test_causal_along_time_and_instruments(self):
        for seed in range(N_RANDOM):
            sig, df = random_signal(seed), program_panel(seed)
            times = np.unique(df.index.get_level_values(0))
            if len(times) < 3:
                continue
            early = np.asarray(df.index.get_level_values(0) <= times[len(times) // 2])
            before = mat(quiet(sig.backtest, df, engine="python"))[:, early]
            noisy = df.copy()
            rng = np.random.default_rng(seed)
            for c in "abc":
                noisy.loc[~early, c] = rng.normal(0, 5, int((~early).sum()))
            late = times[len(times) // 2 + 1:]
            extra = pd.DataFrame({"a": 1.0, "b": 2.0, "c": 3.0, "s": 1.0, "f": 1.0},
                                 index=pd.MultiIndex.from_product([late, ["NEW"]], names=df.index.names))
            with self.subTest(seed=seed):
                self.assertTrue(same(before, mat(quiet(sig.backtest, noisy, engine="python"))[:, early]))
                more = mat(quiet(sig.backtest, pd.concat([df, extra]), engine="python"))[:, :len(df)]
                self.assertTrue(same(before, more[:, early]))

    def test_one_instrument(self):
        @weir.signal
        def one(a: Ratio, b: Ratio) -> Ratio:
            return cs_residual(a, b)

        self.assertTrue(np.isnan(quiet(one.backtest, a=np.ones(3), b=np.arange(3.0), engine="python")).all())
        self.assertTrue(math.isnan(one.live(engine="python").update(1.0, 2.0)))

    def test_the_generator_covers_the_kinds(self):
        nodes = [n for s in range(N_RANDOM) for n in random_signal(s).ir.nodes if n.op == "cs_reg"]
        self.assertEqual({n.params[0] for n in nodes}, {0.0, 1.0, 2.0, 3.0, 4.0, 5.0})
        self.assertLessEqual({1.0, 2.0, 3.0}, {n.params[2] for n in nodes})


@unittest.skipUnless(weir.engine() == "rust", "Rust engine not built")
class Rust(unittest.TestCase):
    def test_random_programs(self):
        n, bad = check_rust(random_signal, range(2 * N_RANDOM))
        self.assertEqual(bad, [])
        self.assertGreater(n, N_RANDOM)

    def test_every_output(self):
        for seed in range(N_PANELS):
            df = reg_panel(seed)
            for key, sig in SIGNALS.items():
                with self.subTest(seed=seed, case=key):
                    self.assertTrue(same(mat(quiet(sig.backtest, df, engine="python")),
                                         mat(quiet(sig.backtest, df, engine="rust"))))

    def test_moments_in_lane_order(self):
        for cols in (ORDERED, ORDERED[::-1]):
            self.assertTrue(same(mat(fit(*cols)), mat(fit(*cols, engine="rust"))))


def fit(y, *xs, engine="python", **cols):
    """The outputs of the regression on one cross-section, with ``absorb=g`` if ``g`` is given."""
    sig = SIGNALS.get((len(xs), False, True, True) if "g" in cols else (len(xs), False, False, False))
    return quiet(sig.backtest, section(y, *xs, **cols), engine=engine)


class HandCases(unittest.TestCase):
    def test_a_line(self):
        out = fit([3.0, 5.0, 7.0, 10.0], [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(out["b0"].tolist(), [2.3] * 4)
        np.testing.assert_allclose(out["intercept"], 0.5, atol=1e-15)
        np.testing.assert_allclose(out["residual"], [0.2, -0.1, -0.4, 0.3], atol=1e-14)
        self.assertEqual((fit([3.0, 5.0, 7.0], [1.0, 2.0, 3.0])["r2"]).tolist(), [1.0] * 3)

    def test_collinear_exposures(self):
        rng = np.random.default_rng(0)
        y, x, z = (rng.normal(size=30) for _ in range(3))
        self.assertTrue(fit(y, x, np.full(30, 0.1)).isna().all().all())
        self.assertTrue(fit(y, x, x.copy()).isna().all().all())
        self.assertTrue(fit(y, x, 3.0 * x + 0.1).isna().all().all())
        rho = 1 - 1e-9
        self.assertTrue(fit(y, x, rho * x + math.sqrt(1 - rho * rho) * z).isna().all().all())
        rho = 1 - 1e-6
        self.assertFalse(fit(y, x, rho * x + math.sqrt(1 - rho * rho) * z).isna().any().any())

    def test_a_constant_up_to_rounding(self):
        """A constant computed row by row differs in its last digit: a slope fitted to that would be about 1e16."""
        y = np.random.default_rng(0).normal(size=30)
        for level in (0.1, -3e8, 7e-9):
            x = np.where(np.arange(30) % 3 == 0, level, np.nextafter(level, np.inf))
            self.assertNotEqual(x[0], x[1])
            for engine in ("python", "rust"):
                sig = SIGNALS[1, False, False, False]
                self.assertTrue(quiet(sig.backtest, section(y, x), engine=engine)["b0"].isna().all())
                # a small spread around a large level is one: here a billionth of it
                wide = quiet(sig.backtest, section(y, level * (1 + 1e-9 * (np.arange(30) % 3))), engine=engine)
                self.assertFalse(wide["b0"].isna().any())

    def test_a_large_exposure_alone_in_its_group(self):
        """It says nothing about the slope, so its size doesn't make the others' spread look like rounding."""
        rng = np.random.default_rng(4)
        x, g = rng.normal(size=9), np.array([0.0, 0, 0, 0, 1, 1, 1, 1, 2])
        y = 2.0 * x + g + 0.01 * rng.normal(size=9)
        sig = SIGNALS[1, False, True, True]
        for level in (3e12, 1e13, 1e200):
            x[8] = level
            for engine in ("python", "rust"):
                b = quiet(sig.backtest, section(y, x, g=g), engine=engine)["b0"]
                self.assertTrue((abs(b - 2.0) < 0.1).all(), (level, engine))

    def test_groups_named_by_text(self):
        """``absorb=`` and ``by=`` only ask which instruments share a group, so labels do as well as codes."""
        rng = np.random.default_rng(3)
        g = np.arange(12) % 3.0
        g[5] = np.nan
        df = section(rng.normal(size=12), rng.normal(size=12), s=np.arange(12) // 6, g=g)
        text = df.assign(s=df["s"].map({0.0: "US", 1.0: "EU"}), g=df["g"].map({0.0: "tech", 1.0: "bank", 2.0: "oil"}))
        sig = SIGNALS[1, True, False, True]
        for engine in ("python", "rust"):
            want = quiet(sig.backtest, df, engine=engine)
            pd.testing.assert_frame_equal(quiet(sig.backtest, text, engine=engine), want, check_exact=True)
            self.assertEqual(int(want["residual"].isna().sum()), 1)

    def test_a_singleton_absorb_group_has_no_residual(self):
        out = fit([0.1, 0.7, 0.2, 0.5, 0.3], [0.3, 0.1, 0.9, 0.4, 0.8], g=[0, 0, 0, 0, 1.0])
        self.assertEqual(out["residual"].iloc[4], 0.0)
        self.assertEqual(out["fitted"].iloc[4], 0.3)

    def test_an_exposure_constant_in_every_absorbed_group(self):
        """0.1's compensated mean over three is 0.10000000000000002: demeaned without the shift, it leaves a residue
        that a fit would take for signal."""
        y = [0.3, -1.2, 0.4, 0.8, -0.5, 0.9]
        out = fit(y, [0.1, 0.1, 0.1, 0.7, 0.7, 0.7], g=[0, 0, 0, 1, 1, 1.0])
        self.assertTrue(out.isna().all().all())

    def test_the_floor(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(3, 5))
        self.assertTrue(fit(x[0][:2], x[1][:2], x[2][:2]).isna().all().all())
        self.assertFalse(fit(x[0][:3], x[1][:3], x[2][:3]).isna().any().any())
        # 2 exposures and 3 groups need 5 members
        self.assertTrue(fit(x[0][:4], x[1][:4], x[2][:4], g=[0, 0, 1, 2.0]).isna().all().all())
        self.assertFalse(fit(*x, g=[0, 0, 0, 1, 2.0])["residual"].isna().any())

    def test_min_count_at_its_boundary(self):
        sig = fit_signal(1, min_count=4)
        rng = np.random.default_rng(5)
        for n, empty in ((3, True), (4, False)):
            out = quiet(sig.backtest, section(*rng.normal(size=(2, n))), engine="python")
            self.assertEqual(out.isna().all().all(), empty)

    def test_infinite_values(self):
        y, x = [1.0, 2.0, 4.0, 3.0], [1.0, 5.0, 2.0, 4.0]
        for j in range(4):
            for v in (math.inf, -math.inf):
                self.assertTrue(fit([*y[:j], v, *y[j + 1:]], x).isna().all().all())
                self.assertTrue(fit(y, [*x[:j], v, *x[j + 1:]]).isna().all().all())

    def test_a_flat_y(self):
        out = fit([0.1] * 4, [1.0, 5.0, 2.0, 4.0])
        self.assertEqual((out["b0"].tolist(), out["residual"].tolist()), ([0.0] * 4, [0.0] * 4))
        self.assertTrue(out["r2"].isna().all())

    def test_outside_among(self):
        out = quiet(SIGNALS[1, True, True, False].backtest,
                    section([1.0, 2.0, 4.0, 9.0], [1.0, 5.0, 2.0, 3.0], f=[1, 1, 1, 0]), engine="python")
        self.assertEqual(out.isna().all(axis=1).tolist(), [False, False, False, True])

    def test_no_one_passes_a_false_filter(self):
        def prog(y: Ratio, x: Ratio):
            return cs_residual(y, x, among=False)

        self.assertTrue(np.isnan(quiet(Signal(prog).backtest, y=np.ones(2), x=np.ones(2))).all())

    def test_units(self):
        def prog(close: Price(tick=0.25), v: Volume, r: Ratio, up: Bool, s: Category):
            reg = cs_regression(close, [v, r, up], absorb=s)
            one = cs_regression(r, close)
            return {"res": reg.residual, "fit": reg.fitted, "r2": reg.r2, "bv": reg.slopes[0], "br": reg.slopes[1],
                    "bu": reg.slopes[2], "a": one.intercept, "b": one.slope}

        self.assertEqual({k: t.name for k, t in Signal(prog).output_type.items()},
                         {"res": "price", "fit": "price", "r2": "ratio", "bv": "price/volume", "br": "price",
                          "bu": "price", "a": "ratio", "b": "1/price"})

    def test_a_condition_is_a_dummy(self):
        def prog(y: Ratio, x: Ratio):
            return {"flag": cs_residual(y, x > 0), "dummy": cs_residual(y, weir.where(x > 0, 1.0, 0.0))}

        rng = np.random.default_rng(6)
        df = section(*rng.normal(size=(2, 9))).rename(columns={"x1": "x"})[["y", "x"]]
        out = quiet(Signal(prog).backtest, df, engine="python")
        self.assertTrue(same(out["flag"].to_numpy(), out["dummy"].to_numpy()))


class Diagnostics(unittest.TestCase):
    def codes_of(self, body):
        def prog(a: Ratio, b: Ratio, s: Category, f: Bool):
            return body(a, b, s, f)
        return codes(prog)

    def test_w0226(self):
        lag = weir.lag
        for name, body in {"twice": lambda a, b, s, f: cs_residual(a, [b, b]),
                           "rewritten": lambda a, b, s, f: cs_residual(a, [lag(b, 1) * 2, b, lag(b, 1) * 2]),
                           "number": lambda a, b, s, f: cs_residual(a, [b, 1.0]),
                           "constant": lambda a, b, s, f: cs_residual(a, weir.minimum(1.0, 2.0) * 3),
                           "itself": lambda a, b, s, f: cs_residual(lag(a, 1), [b, lag(a, 1)])}.items():
            with self.subTest(name):
                self.assertEqual(self.codes_of(body), ["W0226"])
        for name, body in {"near": lambda a, b, s, f: cs_residual(a, [lag(b, 1), lag(b, 2)]),
                           "market": lambda a, b, s, f: cs_residual(a, [b, b - cs_mean(b)])}.items():
            with self.subTest(name):  # the second is collinear, but only the data shows it (W0922)
                self.assertEqual(self.codes_of(body), [])

    def test_w0227(self):
        self.assertEqual(self.codes_of(lambda a, b, s, f: cs_residual(a, [weir.lag(b, i) for i in range(1, 18)])),
                         ["W0227"])
        self.assertEqual(self.codes_of(lambda a, b, s, f: cs_residual(a, [weir.lag(b, i) for i in range(1, 17)])), [])

    def test_w0229(self):
        self.assertEqual(self.codes_of(lambda a, b, s, f: cs_residual(a, b, by=s, absorb=s)), ["W0229"])
        self.assertEqual(self.codes_of(lambda a, b, s, f: cs_residual(a, b, by=cs_bucket(b, 3), absorb=s)), [])

    def test_other_misuse(self):
        for name, (body, want) in {
                "category": (lambda a, b, s, f: cs_residual(a, s), "W0209"),
                "bucket": (lambda a, b, s, f: cs_residual(a, cs_bucket(b, 5)), "W0228"),
                "absorb": (lambda a, b, s, f: cs_residual(a, b, absorb=b), "W0209"),
                "bool y": (lambda a, b, s, f: cs_residual(f, b), "W0302"),
                "none": (lambda a, b, s, f: cs_residual(a, []), "W0301"),
                "slope": (lambda a, b, s, f: cs_regression(a, [b, weir.lag(b, 1)]).slope, "W0301"),
                "intercept": (lambda a, b, s, f: cs_regression(a, b, absorb=s).intercept, "W0301"),
                "min_count": (lambda a, b, s, f: cs_residual(a, b, min_count=1), "W0301"),
                "among": (lambda a, b, s, f: cs_residual(a, b, among=b), "W0302"),
                "scan": (lambda a, b, s, f: weir.scan(0.0, lambda p: cs_residual(p + a, b)), "W0306"),
                "lead": (lambda a, b, s, f: cs_residual(a, weir.lag(b, -1)), "W0101")}.items():
            with self.subTest(name):
                self.assertEqual(self.codes_of(body), [want])

        def adjusted(t: weir.Time, close: Price, r: Ratio):
            return cs_residual(r, weir.adjusted(close))

        self.assertEqual(codes(adjusted), ["W0214"])

    def test_a_failed_regression_reports_once(self):
        def body(a, b, s, f):
            reg = cs_regression(a, [b, b])
            return reg.residual + reg.slopes[1] * b + reg.intercept + reg.r2
        self.assertEqual(self.codes_of(body), ["W0226"])


class RuntimeWarnings(unittest.TestCase):
    engine = "auto"

    def warned(self, sig, df):
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            sig.backtest(df, engine=self.engine)
        return [str(w.message) for w in got if "W092" in str(w.message)]

    def test_short_and_collinear_are_told_apart(self):
        rng = np.random.default_rng(0)
        y, a, b = rng.normal(size=(3, 5))
        plain, absorbed = fit_signal(2), fit_signal(2, absorb=True)
        self.assertEqual(self.warned(plain, section(y, a, b)), [])
        short = self.warned(plain, section(y[:2], a[:2], b[:2]))
        self.assertEqual(len(short), 1)
        self.assertRegex(short[0], "W0921: `fit_2`: 1 group of.*needs 3.*2024-01-01")
        same_ = self.warned(plain, section(y, a, a))
        self.assertEqual(len(same_), 1)
        self.assertRegex(same_[0], "W0922: `fit_2`: 1 group of.*collinear")
        # 3 groups and 2 exposures: 4 members are too few, not collinear
        floor = self.warned(absorbed, section(y[:4], a[:4], b[:4], g=[0, 0, 1, 2]))
        self.assertEqual(len(floor), 1)
        self.assertRegex(floor[0], "W0921.*needs 2 more than its `absorb=` groups")
        self.assertRegex(self.warned(absorbed, section(y, a, np.ones(5), g=[0, 0, 0, 1, 1]))[0], "W0922")

    def test_groups_are_counted(self):
        rng = np.random.default_rng(1)
        y, a = rng.normal(size=(2, 9))
        df = section(y, a, s=[0, 0, 0, 0, 1, 2, 2, 2, 3])
        sig = fit_signal(1, by=True)
        self.assertRegex(self.warned(sig, df)[0], "W0921.*2 groups")
        flat = df.assign(x1=[*a[:5], 1.0, 1.0, 1.0, a[8]])
        self.assertRegex(self.warned(sig, flat)[1], "W0922.*1 group ")
        live = sig.live(universe=[i for _, i in df.index])
        live.update(pd.Timestamp("2024-01-01"), {i: dict(r) for (_, i), r in flat.iterrows()})
        self.assertEqual((live.short_groups, live.collinear), (2, 1))


class PlantedBugs(unittest.TestCase):
    """§6.3, on the Python kernel."""

    def test_uncentred_moments(self):
        self.assertLessEqual(check_accuracy(200), 1.0)
        with planted("_cs_reg_group", "_lane_dot(xc[a], xc[b], lanes) for b",
                     "_lane_dot(xs[a], xs[b], lanes) - line[a] * line[b] * n for b"):
            self.assertGreater(check_accuracy(200), 1.0)

    def test_no_pivot_test(self):
        with planted("_cs_reg_group", "if not (D[j] > PIVOT_TOL * C[j][j] and C[j][j] > level):", "if D[j] == 0.0:"):
            rng = np.random.default_rng(0)
            y, x, z = rng.normal(size=(3, 30))
            rho = 1 - 1e-9
            out = fit(y, x, rho * x + math.sqrt(1 - rho * rho) * z)
            self.assertGreater(np.abs(out["b0"]).max(), 1e2)

    def test_no_level_test(self):
        with planted("_cs_reg_group", " and C[j][j] > level):", "):"):
            out = fit(np.arange(5.0), np.array([0.1, 0.1, 0.1, np.nextafter(0.1, 1), np.nextafter(0.1, 1)]))
            self.assertGreater(np.abs(out["b0"]).max(), 1e15)

    def test_absorb_demeaned_by_the_pooled_mean(self):
        with planted("_cs_reg_group", "mx = _shifted_mean(x, px, part)", "mx = _shifted_mean(x, px, lanes)"):
            self.assertFalse(check_absorb(10))

    def test_absorb_not_shifted(self):
        with planted("_cs_reg_group", "px = x[part[0]]", "px = 0.0"):
            self.assertFalse(check_one_exposure())
            # the level test turns the rounding this leaves into NaN too, so it is off here
            with mock.patch.object(engine_py, "LEVEL_TOL", 0.0), self.assertRaises(AssertionError):
                HandCases("test_an_exposure_constant_in_every_absorbed_group").\
                    test_an_exposure_constant_in_every_absorbed_group()

    def test_a_residual_outside_the_filter(self):
        with planted("cs_reg_row", "among is not None and (_isnan(among[j]) or among[j] == 0.0)", "False"):
            self.assertIn("membership", check_exact(range(6)))

    def test_members_in_value_order(self):
        before = fit(*ORDERED)
        with planted("_lane_dot", "for j in lanes", "for j in sorted(lanes, key=lambda j: a[j])"):
            self.assertFalse(same(before["b0"].to_numpy(), fit(*ORDERED)["b0"].to_numpy()))

    def test_r2_not_clamped(self):
        with planted("_cs_reg_group", "1.0 if v > 1.0 else v", "v"):
            self.assertFalse(check_one_exposure())

    def test_the_floor_without_the_groups(self):
        """Such a group has no variation left within its groups, so it would be called collinear (W0922)."""
        with planted("_cs_reg_group", "len(parts) + p", "1 + p"):
            with self.assertRaises(AssertionError):
                case = RuntimeWarnings("test_short_and_collinear_are_told_apart")
                case.engine = "python"  # the planted kernel
                case.test_short_and_collinear_are_told_apart()

    def test_min_count_off_by_one(self):
        with planted("_cs_reg_group", "n < max(", "n <= max("):
            self.assertIn("residual", check_exact(range(6)))


if __name__ == "__main__":
    unittest.main()
