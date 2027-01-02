"""Cross-sectional research operators (design 0024): ``cs_quantile``, ``cs_median``, ``cs_std``,
``cs_winsorize``, ``cs_bucket`` and ``min_count=`` on every ``cs_*``.

* **Oracles.** Quantiles against pandas' ``groupby().quantile`` bit for bit (``linear``: see ``linear``), ``nearest_rank`` against exact decimal
  selection; the standard deviation against pandas and a lane-order Neumaier sum; winsorising against a numpy
  transcription of scipy's count rule and, where it is installed, scipy; buckets against the exact ``Fraction``
  formula, the ``cs_rank`` thresholds of case study 2 and ``pd.qcut``.
* **The guarantees** on random panel programs: two schedules, backtest == live, dense == long, causal on both axes.
* **Rust == Python** (phase 3) on the same programs, as a backtest and live, and on every op with every option.
* **Goldens and compatibility.** The files of ``tests/golden/v32_panel_cs_research`` still describe their program, and
  older programs keep their text, fingerprint and bits (``tests/cs_research_compat.py``).
* **Hand cases**, the diagnostics W0228, W0301 and W0921, and **planted bugs**, each caught and reverted.
"""

import inspect
import itertools
import math
import os
import random
import sys
import unittest
import warnings
from decimal import Decimal
from fractions import Fraction
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import weir  # noqa: E402
from test_cross_section import (ORDER_SENSITIVE, codes, cs_panel, lane_order, mat, neumaier, program_panel,  # noqa: E402
                                quiet, row_schedule, rust_live, transcendental)
from test_guarantees import N_PROGRAMS, gen_bool, gen_num, same  # noqa: E402
from weir import (Bool, Category, Price, Ratio, WeirWarning, cs_bucket, cs_count, cs_demean, cs_mean,  # noqa: E402
                  cs_median, cs_quantile, cs_rank, cs_std, cs_sum, cs_top, cs_winsorize, cs_zscore, engine_py, panel)
from weir.compiler import Signal  # noqa: E402
from weir.expr import INTERPOLATIONS  # noqa: E402

try:
    from scipy.stats import mstats
except ImportError:
    mstats = None

N_PANELS = max(8, N_PROGRAMS // 16)
N_RANDOM = max(16, N_PROGRAMS // 4)
QS = (0.0, 0.1, 0.3, 0.5, 0.9)
TAILS = ((0.01, 0.01), (0.1, 0.1), (0.25, 0.0), (0.0, 0.3), (0.29, 0.4))
KS = (2, 3, 5)
# a cross-section with a mean of 0 whose squares have another compensated sum in value order than in lane order
SQUARES = [1.5, 1.5 * 2.0 ** 53, -1.5, -1.5 * 2.0 ** 53, 2.0 ** 27, -2.0 ** 27]


def one_row(xs, by=None, among=None) -> pd.DataFrame:
    """One cross-section: ``xs`` in lane order."""
    n = len(xs)
    names = [f"I{j:05d}" for j in range(n)]
    index = pd.MultiIndex.from_product([[pd.Timestamp("2024-01-01")], names])
    return pd.DataFrame({"a": np.asarray(xs, dtype=float), "s": np.zeros(n) if by is None else np.asarray(by, float),
                         "f": np.ones(n) if among is None else np.asarray(among, float)}, index=index)


def run(body, df, **kw):
    """``body(a, s, f)`` backtested on ``df`` with the Python engine, quietly."""
    def prog(a: Ratio, s: Category, f: Bool):
        return body(a, s, f)

    return quiet(Signal(prog).backtest, df, engine="python", **kw)


def values(body, xs, **kw) -> list:
    return run(body, one_row(xs, **kw)).tolist()


def groups(df, by, among):
    """The cross-sections of ``df``: ``(positions in df, values)`` per group, in lane order."""
    r = lane_order(df)
    mask = r["a"].notna()
    if by:
        mask &= r["s"].notna()
    if among:
        mask &= r["f"] == 1.0
    pos = pd.Series(np.arange(len(df)), index=df.index)
    m = r[mask]
    for _, g in m.groupby(["t_", "s"] if by else ["t_"], sort=False):
        yield pos[g.index].to_numpy(), g["a"].to_numpy()


def expected(df, by, among, fn) -> np.ndarray:
    """``fn(values)`` per group, scattered over ``df``'s rows; NaN outside the cross-sections."""
    out = np.full(len(df), np.nan)
    for pos, x in groups(df, by, among):
        out[pos] = fn(x)
    return out


# --- the oracles, one group at a time ----------------------------------------------------------------------------
def nearest_rank(x, q):
    """The value at rank ``ceil(q n)``, ``q`` read as the decimal written."""
    s = sorted(x, key=lambda v: (v, math.copysign(1.0, v)))
    return s[max(math.ceil(Fraction(repr(q)) * len(s)), 1) - 1]


def fused(a, b, c) -> float:
    from test_rolling_stats import fused_multiply_add
    return fused_multiply_add(float(a), float(b), float(c))


def linear(x, q, multiply_add=lambda a, b, c: a * b + c):
    """pandas' ``lo + (hi - lo) * f``, each operation rounded, as Weir computes it on every platform. Where pandas' C
    compiler contracts that into one fused multiply-add (arm64), its value is the one with ``fused`` here."""
    s = sorted(x, key=lambda v: (v, math.copysign(1.0, v)))
    at = q * (len(s) - 1)
    i = int(at)
    return s[i] if i == at else multiply_add(s[i + 1] - s[i], at - i, s[i])


def nearest(x, q):
    """The value whose position is nearest to ``q (n - 1)``, the even one of two equally near. Not pandas' ``groupby``,
    which takes the odd one before pandas 3, unlike its ``Series.quantile`` and ``rolling().quantile``."""
    s = sorted(x, key=lambda v: (v, math.copysign(1.0, v)))
    return s[round(q * (len(s) - 1))]


def std(x):
    n = len(x)
    if n < 2:
        return np.nan
    if all(v == x[0] for v in x):
        return 0.0
    mean = neumaier(x) / n
    return math.sqrt(neumaier([(v - mean) * (v - mean) for v in x]) / (n - 1))


def clipped(q, n) -> int:
    """How many values a tail of ``q`` clips: ``q`` read as the decimal written, so no rounding is involved."""
    return math.floor(Decimal(repr(q)) * n)


def winsorize(x, lower, upper):
    """``scipy.stats.mstats.winsorize``'s count rule in numpy."""
    n = len(x)
    order = x.argsort(kind="stable")
    lo, up = clipped(lower, n), n - clipped(upper, n)
    y = x.copy()
    if lo:
        y[order[:lo]] = y[order[lo]]
    if up < n:
        y[order[up:]] = y[order[up - 1]]
    return y


def bucket(x, k):
    """``ceil(k r / n)`` in exact arithmetic, ``r`` the average rank."""
    n = len(x)
    out = []
    for v in x:
        r = Fraction(int(np.sum(x < v)) * 2 + int(np.sum(x == v)) + 1, 2)
        out.append(float(math.ceil(k * r / n)))
    return np.array(out)


def close(got, want, tol) -> bool:
    with np.errstate(invalid="ignore"):
        return (np.array_equal(np.isnan(got), np.isnan(want))
                and bool(np.all(np.isnan(want) | (np.abs(got - want) <= tol * np.maximum(1.0, np.abs(want))))))


def equal(got, want) -> bool:
    """Equal values, with -0.0 and 0.0 equal and NaNs in the same places."""
    return np.array_equal(np.asarray(got, float), np.asarray(want, float), equal_nan=True)


def kwargs(by, among, s, f):
    return {**({"by": s} if by else {}), **({"among": f} if among else {})}


CASES = tuple(itertools.product((False, True), (False, True)))


def _op_signal(by, among):
    def prog(a: Ratio, s: Category, f: Bool):
        kw = kwargs(by, among, s, f)
        out = {f"q{i}_{j}": cs_quantile(a, q, m, **kw) for i, q in enumerate(QS) for j, m in enumerate(INTERPOLATIONS)}
        out["median"] = cs_median(a, **kw)
        out["std"], out["mean"], out["z"] = cs_std(a, **kw), cs_mean(a, **kw), cs_zscore(a, **kw)
        out |= {f"w{i}": cs_winsorize(a, lower=lo, upper=up, **kw) for i, (lo, up) in enumerate(TAILS)}
        out |= {f"b{k}": cs_bucket(a, k, min_count=1, **kw) for k in KS}
        out |= {f"b{k}_min": cs_bucket(a, k, **kw) for k in KS}
        out["rank"], out["count"] = cs_rank(a, pct=True, **kw), cs_count(a, **kw)
        return out

    return Signal(prog, name=f"research_by{int(by)}_among{int(among)}")


OPS = {c: _op_signal(*c) for c in CASES}


def check_oracles(seeds=range(N_PANELS), engine="python") -> set:
    """The ops that differ from their oracle on random panels with ties, gaps, groups and a filter."""
    bad = set()
    for seed in seeds:
        df = cs_panel(seed)
        for (by, among), sig in OPS.items():
            got = quiet(sig.backtest, df, engine=engine)
            col = {n: got[n].to_numpy() for n in got}
            gid = np.full(len(df), np.nan)
            for n, (pos, _) in enumerate(groups(df, by, among)):
                gid[pos] = n
            grouped, inside = df["a"].groupby(gid), ~np.isnan(gid)
            for i, q in enumerate(QS):
                for j, m in enumerate(INTERPOLATIONS):
                    if m == "nearest_rank":
                        want = expected(df, by, among, lambda x: nearest_rank(x, q))
                    elif m == "nearest":
                        want = expected(df, by, among, lambda x: nearest(x, q))
                    else:
                        want = np.full(len(df), np.nan)
                        want[inside] = grouped.quantile(q, interpolation=m).to_numpy()[gid[inside].astype(int)]
                    if m == "linear":
                        # as `test_rolling_stats.linear_reference`: Weir bit for bit the unfused value, and pandas
                        # that or exactly the fused one
                        theirs, want = want, expected(df, by, among, lambda x: linear(x, q))
                        if not equal(theirs, want):
                            one = expected(df, by, among, lambda x: linear(x, q, fused))
                            if not equal(theirs, np.where(theirs == one, one, want)):
                                bad.add("pandas' linear")
                    if not equal(col[f"q{i}_{j}"], want):
                        bad.add(f"quantile {m}")
            if not same(col["median"], col[f"q{QS.index(0.5)}_0"]):
                bad.add("median")
            if not same(col["std"], expected(df, by, among, std)):
                bad.add("std")
            if not close(col["std"], expected(df, by, among, lambda x: pd.Series(x).std()), 1e-12):
                bad.add("std pandas")
            with np.errstate(all="ignore"):
                z = (df["a"].to_numpy() - col["mean"]) / col["std"]
            on = ~np.isnan(col["z"])
            if not same(col["z"][on], z[on]) or not np.all(np.isnan(z[~on])):
                bad.add("zscore")
            for i, (lo, up) in enumerate(TAILS):
                if not equal(col[f"w{i}"], expected(df, by, among, lambda x: winsorize(x, lo, up))):
                    bad.add("winsorize")
            for k in KS:
                want = expected(df, by, among, lambda x: bucket(x, k))
                if not same(col[f"b{k}"], want):
                    bad.add("bucket")
                if not same(col[f"b{k}_min"], np.where(col["count"] >= k, want, np.nan)):
                    bad.add("bucket min_count")
    return bad


def check_case_study_rule(n_sections=400) -> int:
    """Case study 2's quintiles, ``rank > 0.8`` and ``rank <= 0.2``, against ``cs_bucket(x, 5, min_count=1)``: how many
    instruments differ, on cross-sections full of ties."""
    rng = np.random.default_rng(7)
    rows = [np.round(rng.normal(size=rng.integers(1, 120)), i % 3) for i in range(n_sections)]
    days = pd.date_range("2024-01-01", periods=n_sections)
    index = pd.MultiIndex.from_tuples([(d, f"I{j:03d}") for d, x in zip(days, rows) for j in range(len(x))])
    df = pd.DataFrame({"a": np.concatenate(rows), "s": 0.0, "f": 1.0}, index=index)
    out = run(lambda a, s, f: {"b": cs_bucket(a, 5, min_count=1), "r": cs_rank(a, pct=True)}, df)
    return int(((out["b"] == 5) != (out["r"] > 0.8)).sum() + ((out["b"] == 1) != (out["r"] <= 0.2)).sum())


def check_min_count(engine="python") -> set:
    """Every ``cs_*`` with ``min_count=3`` is itself in groups of 3 or more and NaN in smaller ones."""
    fns = {"rank": cs_rank, "mean": cs_mean, "demean": cs_demean, "zscore": cs_zscore, "count": cs_count, "sum": cs_sum,
           "median": cs_median, "std": cs_std, "winsorize": lambda a, **kw: cs_winsorize(a, 0.3, **kw),
           "bucket": lambda a, **kw: cs_bucket(a, 2, **{"min_count": 1, **kw}),
           "top": lambda a, **kw: weir.where(cs_top(a, 1, **kw), 1.0, 0.0),
           "quantile": lambda a, **kw: cs_quantile(a, 0.2, **kw)}

    def prog(a: Ratio, s: Category, f: Bool):
        out = {f"{n}_{m}": fn(a, by=s, among=f, **({"min_count": m} if m else {}))
               for n, fn in fns.items() for m in (0, 3)}
        return {**out, "n": cs_count(a, by=s, among=f)}

    sig, bad = Signal(prog), set()
    sizes = set()
    for seed in range(N_PANELS):
        got = quiet(sig.backtest, cs_panel(seed), engine=engine)
        n = got["n"].to_numpy()
        sizes |= set(n[~np.isnan(n)])
        for name in fns:
            if not same(got[f"{name}_3"].to_numpy(), np.where(n >= 3, got[f"{name}_0"].to_numpy(), np.nan)):
                bad.add(name)
    return bad if {2.0, 3.0, 4.0} <= sizes else {"the panels hold no group at the boundary"}


# --- random panel programs with the new ops ------------------------------------------------------------------------
def gen_research(rng, leaves, s, f, d):
    """A random op of design 0024 (or an older one with ``min_count=``) over a random per-lane program."""
    x = gen_num(rng, leaves, d)
    kw = {}
    r = rng.random()
    if r < 0.4:
        kw["by"] = s
    elif r < 0.55:
        kw["by"] = cs_bucket(rng.choice(leaves), rng.randint(2, 4), min_count=rng.choice([None, 1]))
    r = rng.random()
    if r < 0.3:
        kw["among"] = f
    elif r < 0.5:
        kw["among"] = gen_bool(rng, leaves, 2)
    if rng.random() < 0.4:
        kw["min_count"] = rng.randint(2, 5)
    op = rng.choice(["quantile", "median", "std", "winsorize", "bucket", "bucket", "old"])
    if op == "quantile":
        return cs_quantile(x, rng.choice([0.0, 0.05, 0.3, 0.5, 0.75, 1.0]), rng.choice(INTERPOLATIONS), **kw)
    if op == "winsorize":
        return cs_winsorize(x, lower=rng.choice([0.0, 0.01, 0.2, 0.45]), upper=rng.choice([0.0, 0.1, 0.33]), **kw)
    if op == "bucket":
        k = rng.randint(2, 6)
        b = cs_bucket(x, k, **kw)
        j = rng.randint(1, k)
        return weir.where(rng.choice([b == j, b >= j, b < j, b != j]), x, rng.choice(leaves))
    return {"median": cs_median, "std": cs_std, "old": rng.choice([cs_rank, cs_zscore, cs_demean])}[op](x, **kw)


def random_signal(seed: int) -> Signal:
    def prog(a: Ratio, b: Ratio, c: Ratio, s: Category, f: Bool):
        rng = random.Random(seed)
        inner = gen_research(rng, [a, b, c], s, f, rng.randint(1, 3))
        outer = gen_num(rng, [a, b, inner], rng.randint(1, 3))
        if rng.random() < 0.5:
            outer = gen_research(rng, [outer, inner, c], s, f, 2)
        return {"x": outer, "y": inner, "bucket": cs_bucket(a, 3, by=s)}

    return quiet(Signal, prog, name=f"research_{seed}")


def live_run(sig, df, engine="python"):
    """``df`` fed one cross-section at a time to a live panel that lists instruments as they come."""
    live = sig.live(universe=[], engine=engine)
    return quiet(live.warmup, df), live


class Oracles(unittest.TestCase):
    def test_nearest_is_pandas(self):
        """The oracle of ``"nearest"`` against ``Series.quantile`` and ``rolling().quantile``, in every pandas."""
        for q in (*QS, 0.7, 0.25):
            for n in range(1, 41):
                x = pd.Series(np.random.default_rng(n).permutation(n) / 8.0)
                want = nearest(x.to_numpy(), q)
                self.assertEqual(want, x.quantile(q, interpolation="nearest"), (q, n))
                self.assertEqual(want, x.rolling(n).quantile(q, interpolation="nearest").iloc[-1], (q, n))

    def test_every_op_matches_its_oracle(self):
        self.assertEqual(check_oracles(), set())

    def test_pandas_may_fuse_linear_and_weir_may_not(self):
        """On arm64 pandas' ``linear`` is a fused multiply-add: that passes, any other value and a fused Weir don't."""
        real = pd.core.groupby.SeriesGroupBy.quantile

        def quantile(off):
            def of(self, q, interpolation="linear"):
                out = real(self, q, interpolation=interpolation)
                if interpolation == "linear":
                    out[:] = [linear(x.dropna().to_numpy(), q, fused) for _, x in self]
                    out.iloc[:1] += off
                return out
            return mock.patch.object(pd.core.groupby.SeriesGroupBy, "quantile", of)

        with quantile(0.0):
            self.assertEqual(check_oracles(range(4)), set())
        with quantile(1e-9):
            self.assertEqual(check_oracles(range(4)), {"pandas' linear"})
        ours = engine_py.quantile_of
        with mock.patch.object(engine_py, "quantile_of", lambda s, q, interp: linear(s, q, fused) if interp == 0
                               else ours(s, q, interp)):
            self.assertIn("quantile linear", check_oracles(range(4)))

    def test_the_panels_make_the_lane_order_visible(self):
        x = np.array(ORDER_SENSITIVE)
        self.assertNotEqual(neumaier(x), neumaier(np.sort(x)))
        self.assertNotEqual(std(SQUARES), std(sorted(SQUARES)))
        self.assertEqual(values(lambda a, s, f: cs_std(a), SQUARES), [std(SQUARES)] * 6)
        self.assertTrue(any((cs_panel(s)["a"] == ORDER_SENSITIVE[0]).any() for s in range(N_PANELS)))

    def test_the_case_studys_quintiles(self):
        self.assertEqual(check_case_study_rule(), 0)

    def test_buckets_and_qcut_differ_only_at_boundaries(self):
        rng = np.random.default_rng(3)
        differ = 0
        for i in range(300):
            n, k = int(rng.integers(5, 60)), int(rng.integers(2, 6))
            x = rng.normal(size=n)
            got = np.array(values(lambda a, s, f: cs_bucket(a, k, min_count=1), x))
            cut = pd.qcut(x, k, labels=False) + 1
            rank = x.argsort().argsort() + 1
            for r, g, c in zip(rank, got, cut):
                if g != c:
                    differ += 1
                    b = int(min(g, c))
                    self.assertTrue(((n - 1) * b) % k == 0 or abs(Fraction(k * int(r), n) - b) < Fraction(k, n), (n, k, r))
                    self.assertEqual(abs(g - c), 1)
        self.assertGreater(differ, 0)

    def test_min_count_on_every_op(self):
        self.assertEqual(check_min_count(), set())

    def test_the_snap_of_every_two_decimal_tail(self):
        for c in range(50):
            q = c / 100
            for n in range(1, 1001):
                self.assertEqual(engine_py.snap_floor(q * n), clipped(q, n), (q, n))

    @unittest.skipUnless(mstats, "scipy isn't installed")
    def test_scipys_winsorize(self):
        rng = np.random.default_rng(5)
        for lo, up in TAILS:
            for n in (1, 2, 7, 20, 50, 100, 101):
                if int(lo * n) != clipped(lo, n) or int(up * n) != clipped(up, n):
                    continue  # the snap: scipy clips one fewer
                x = np.round(rng.normal(size=n), int(rng.integers(0, 4)))
                want = np.asarray(mstats.winsorize(x, limits=(lo, up)))
                got = values(lambda a, s, f: cs_winsorize(a, lower=lo, upper=up), x)
                self.assertTrue(equal(got, want), (lo, up, n))


class Guarantees(unittest.TestCase):
    def test_both_schedules_and_live(self):
        """The column schedule, a row schedule written apart from it, and a live panel: bit for bit."""
        for seed in range(N_RANDOM):
            sig, df = random_signal(seed), program_panel(seed)
            batch = mat(quiet(sig.backtest, df, engine="python"))
            rows = quiet(row_schedule, sig, df)[:sig.ir.n_outputs]
            live, panel_ = live_run(sig, df)
            with self.subTest(seed=seed):
                self.assertTrue(same(batch, rows), sig.explain())
                self.assertTrue(same(batch, mat(live)), sig.explain())
                self.assertTrue(same(batch, mat(quiet(sig.backtest, panel_.log, engine="python"))[:, :len(df)])
                                if df.index.is_monotonic_increasing and len(df) else True)

    def test_dense_equals_long(self):
        for seed in range(N_RANDOM):
            sig, df = random_signal(seed), program_panel(seed)
            if df.empty:
                continue
            long = mat(quiet(sig.backtest, df, engine="python"))
            g = panel.grid(panel.from_long(df, {}))
            grids = [panel.lay_out(g, df[n].to_numpy(dtype=float)) for n, _ in sig.inputs]
            prog = sig._program(None)
            dense = quiet(prog.batch_panel, grids, g.presence)
            got = np.empty((dense.shape[0], len(df)))
            got[:, g.rows[g.presence]] = dense[:, g.presence]
            with self.subTest(seed=seed):
                self.assertTrue(same(long, got[:sig.ir.n_outputs]))

    def test_causal_along_time_and_instruments(self):
        for seed in range(N_RANDOM):
            sig, df = random_signal(seed), program_panel(seed)
            times = np.unique(df.index.get_level_values(0))
            if len(times) < 3:
                continue
            cut = times[len(times) // 2]
            early = np.asarray(df.index.get_level_values(0) <= cut)
            before = mat(quiet(sig.backtest, df, engine="python"))[:, early]
            rng = np.random.default_rng(seed)
            noisy = df.copy()
            for c in "abc":
                noisy.loc[~early, c] = rng.normal(0, 5, int((~early).sum()))
            noisy.loc[~early, "s"] = rng.integers(0, 3, int((~early).sum()))
            late = times[times > cut]
            extra = pd.DataFrame({"a": 1.0, "b": 2.0, "c": 3.0, "s": 1.0, "f": 1.0},
                                 index=pd.MultiIndex.from_product([late, ["NEW"]], names=df.index.names))
            with self.subTest(seed=seed):
                self.assertTrue(same(before, mat(quiet(sig.backtest, noisy, engine="python"))[:, early]))
                more = mat(quiet(sig.backtest, pd.concat([df, extra]), engine="python"))[:, :len(df)]
                self.assertTrue(same(before, more[:, early]))

    def test_the_generator_covers_the_ops(self):
        ops = {n.op for s in range(N_RANDOM) for n in random_signal(s).ir.nodes}
        self.assertLessEqual({"cs_quantile", "cs_std", "cs_winsorize", "cs_bucket"}, ops)


def check_rust(make, seeds) -> tuple:
    """``(programs compared, failures)``: the Rust engine's backtest and live panel against the Python engine's
    backtest on random programs, bit for bit, hidden outputs included."""
    n, bad = 0, []
    for seed in seeds:
        sig, df = make(seed), program_panel(seed)
        if transcendental(sig):
            continue
        n += 1
        layout = quiet(sig._prepare, df)
        want = quiet(sig._run_raw, layout, None)
        got = quiet(sig._run_raw, layout, weir.engine_rust)
        if not same(want, got):
            bad.append((seed, "backtest"))
        if not same(got, quiet(rust_live, sig, df)):
            bad.append((seed, "stream"))
        if not same(got[:sig.ir.n_outputs], mat(live_run(sig, df, "rust")[0])):
            bad.append((seed, "live"))
    return n, bad


@unittest.skipUnless(weir.engine() == "rust", "Rust engine not built")
class Rust(unittest.TestCase):
    def test_random_programs(self):
        n, bad = check_rust(random_signal, range(2 * N_RANDOM))
        self.assertEqual(bad, [])
        self.assertGreater(n, N_RANDOM)

    def test_every_op_and_option(self):
        for seed in range(N_PANELS):
            df = cs_panel(seed)
            for case, sig in OPS.items():
                with self.subTest(seed=seed, case=case):
                    self.assertTrue(same(mat(quiet(sig.backtest, df, engine="python")),
                                         mat(quiet(sig.backtest, df, engine="rust"))))

    def test_the_default_engine_is_rust(self):
        sig = OPS[False, False]
        self.assertEqual(type(sig._program(weir.compiler._engine("auto", sig.ir))).__name__, "RustProgram")

    def test_one_instrument(self):
        for seed in range(N_RANDOM):
            sig, df = random_signal(seed), program_panel(seed)
            if transcendental(sig) or df.empty:
                continue
            one = df.xs(df.index.get_level_values(1)[0], level=1)
            cols = {c: one[c].to_numpy() for c in one}
            want = mat(quiet(sig.backtest, engine="python", **cols))
            self.assertTrue(same(want, mat(quiet(sig.backtest, engine="rust", **cols))))
            live = sig.live(engine="rust")
            rows = [list(live.update(**{c: v[t] for c, v in cols.items()}).values()) for t in range(len(one))]
            self.assertTrue(same(want, np.array(rows).T))

    def test_snapshots_cross_engines(self):
        """A live panel saved by one engine and restored by the other goes on with the same bits."""
        for seed in range(6):
            sig, df = random_signal(seed), program_panel(seed)
            times = np.unique(df.index.get_level_values(0)) if len(df) else []
            if len(times) < 4 or transcendental(sig):
                continue
            first = np.asarray(df.index.get_level_values(0) < times[len(times) // 2])
            whole = mat(live_run(sig, df)[0])
            for a, b in (("python", "rust"), ("rust", "python")):
                old = sig.live(universe=[], engine=a)
                quiet(old.warmup, df[first])
                new = weir.load_state(sig, old.state_bytes(), engine=b, universe=old.universe,
                                      instruments=old.instruments)
                self.assertTrue(same(whole[:, ~first], mat(quiet(new.warmup, df[~first]))), (seed, a, b))


class OtherBuild:
    """numpy's generator as another platform may build it: ``normal`` fused, and the draws from the distribution's tail,
    which go through the C library, one unit in the last place off."""

    def __init__(self, rng):
        self.rng = rng

    def __getattr__(self, name):
        return getattr(self.rng, name)

    def standard_normal(self, size=None):
        z = self.rng.standard_normal(size)
        return np.where(np.abs(z) > 3.654, np.nextafter(z, np.inf), z)

    def normal(self, loc=0.0, scale=1.0, size=None):
        return np.vectorize(fused, otypes=[float])(scale, self.standard_normal(size), loc)


class Goldens(unittest.TestCase):
    """``tests/golden/v32_panel_cs_research*`` were written once from ``cs_research_golden_program`` by the Python
    engine; the Rust engine is checked against them by ``cargo test``."""

    def lines(self, name) -> list:
        with open(os.path.join(os.path.dirname(__file__), "golden", name), encoding="utf-8") as f:
            return [x for x in f.read().splitlines() if x and not x.startswith("#")]

    def test_the_program_still_compiles_to_the_file(self):
        import cs_research_golden_program as g
        old = [x for x in self.lines(f"{g.v32_panel_cs_research.name}.weir-ir") if not x.startswith("writer ")]
        new = [x for x in g.v32_panel_cs_research.saved_ir().splitlines() if not x.startswith("writer ")]
        self.assertEqual(new, old)

    def test_one_instrument_still_gives_the_bits(self):
        import cs_research_golden_program as g
        sig = g.v32_panel_cs_research
        cols = g.single()
        out = engine_py.PyProgram(sig.ir, sig.program_text).batch(cols)
        golden = self.lines(f"{sig.name}.golden")
        self.assertEqual(len(golden), g.ROWS)
        for i, line in enumerate(golden):
            ins, outs = line.split("->")
            self.assertEqual(ins.split(), [g._hex(c[i]) for c in cols])
            self.assertEqual(outs.split(), [g._hex(v) for v in out[:, i]], i)

    def test_the_inputs_are_the_same_bits_on_every_platform(self):
        import cs_research_golden_program as g
        (cols, presence), real = g.panel(), np.random.default_rng
        with mock.patch.object(np.random, "default_rng", lambda seed: OtherBuild(real(seed))):
            others, there = g.panel()
            drawn = np.random.default_rng(2800).normal(1, 0.3, 1000)
        self.assertTrue(same(np.array(cols), np.array(others)) and np.array_equal(presence, there))
        self.assertFalse(same(drawn, g.normal(real(2800), 1, 0.3, 1000)))  # the other build is another one

    def test_the_python_engine_still_gives_the_bits(self):
        self.still_the_bits(lambda sig: engine_py.PyProgram(sig.ir, sig.program_text))

    @unittest.skipUnless(weir.engine() == "rust", "the Rust engine is not built")
    def test_the_rust_engine_gives_the_bits(self):
        """``cargo test`` checks this too, but not on every platform a wheel is made for."""
        self.still_the_bits(lambda sig: weir.engine_rust.RustProgram(sig.ir, sig.program_text()))

    def still_the_bits(self, program):
        import cs_research_golden_program as g
        sig = g.v32_panel_cs_research
        cols, presence = g.panel()
        cube = g.run(program(sig))
        golden = self.lines(f"{sig.name}.panel-golden")
        self.assertEqual(golden[0].split(), ["lanes", str(g.LANES), "rows", str(g.ROWS)])
        self.assertEqual(len(golden) - 1, int(presence.sum()))
        for line in golden[1:]:
            at, rest = line.split(":")
            r, lane = map(int, at.split())
            ins, outs = rest.split("->")
            self.assertEqual(ins.split(), [g._hex(c[lane, r]) for c in cols])
            self.assertEqual(outs.split(), [g._hex(v) for v in cube[:, r, lane]], line[:12])


class Compatibility(unittest.TestCase):
    def test_older_programs_are_unchanged(self):
        import json

        import cs_research_compat
        with open(os.path.join(os.path.dirname(__file__), "fixtures", "cs_research_compat.json"), encoding="utf-8") as f:
            before = json.load(f)
        now = cs_research_compat.digests()
        self.assertEqual(sorted(now), sorted(before))
        for name, d in now.items():
            with self.subTest(name):
                self.assertEqual(d, {k: v for k, v in before[name].items() if k in d})
        self.assertGreater(sum("out_python" in d for d in now.values()), 40)


class HandCases(unittest.TestCase):
    def test_one_member(self):
        nan = math.nan
        for body, want in ((lambda a, s, f: cs_quantile(a, 0.3), 4.0), (lambda a, s, f: cs_median(a), 4.0),
                           (lambda a, s, f: cs_std(a), nan), (lambda a, s, f: cs_winsorize(a, 0.4), 4.0),
                           (lambda a, s, f: cs_bucket(a, 5), nan), (lambda a, s, f: cs_bucket(a, 5, min_count=1), 5.0),
                           (lambda a, s, f: cs_rank(a, pct=True, min_count=2), nan)):
            self.assertTrue(equal(values(body, [4.0]), [want]))

    def test_all_equal(self):
        x = [0.1] * 3
        self.assertEqual(values(lambda a, s, f: cs_std(a), x), [0.0] * 3)
        self.assertEqual(values(lambda a, s, f: cs_bucket(a, 3), x), [2.0] * 3)
        self.assertEqual(values(lambda a, s, f: cs_winsorize(a, 0.4), x), x)
        self.assertTrue(np.isnan(values(lambda a, s, f: cs_zscore(a), x)).all())

    def test_zeros_of_both_signs_are_one_tie(self):
        self.assertEqual(values(lambda a, s, f: cs_bucket(a, 2), [0.0, -0.0, 1.0, 2.0]), [1.0, 1.0, 2.0, 2.0])
        self.assertEqual(values(lambda a, s, f: cs_std(a), [0.0, -0.0]), [0.0, 0.0])
        for inf in (math.inf, -math.inf):  # infinities have no spread to measure (inf - inf), as in pandas
            self.assertTrue(all(map(math.isnan, values(lambda a, s, f: cs_std(a), [inf] * 3))))
        lowest = values(lambda a, s, f: cs_quantile(a, 0.0), [0.0, -0.0])
        self.assertEqual([math.copysign(1.0, v) for v in lowest], [-1.0, -1.0])

    def test_a_tie_across_a_boundary(self):
        """Ranks 1, 2, 4, 4, 4, 6 of 6: the tie's average rank, 4, is in the second half."""
        self.assertEqual(values(lambda a, s, f: cs_bucket(a, 2), [1, 2, 3, 3, 3, 4]), [1, 1, 2, 2, 2, 2])
        # ranks 1.5, 1.5, 3 of 3 with k = 2: the pair is at 1.5 of 3, exactly the boundary, so in the first
        self.assertEqual(values(lambda a, s, f: cs_bucket(a, 2), [1, 1, 2]), [1, 1, 2])

    def test_the_sizes_in_the_design(self):
        for n, want in ((5, [1, 1, 1, 1, 1]), (6, [1, 1, 1, 1, 2]), (7, [1, 1, 2, 1, 2]), (11, [2, 2, 2, 2, 3]),
                        (23, [4, 5, 4, 5, 5])):
            b = values(lambda a, s, f: cs_bucket(a, 5), range(n))
            self.assertEqual([b.count(k) for k in range(1, 6)], want)

    def test_fewer_members_than_buckets(self):
        self.assertTrue(np.isnan(values(lambda a, s, f: cs_bucket(a, 5), [1, 2, 3, 4])).all())
        self.assertEqual(values(lambda a, s, f: cs_bucket(a, 5, min_count=4), [1, 2, 3, 4]), [2, 3, 4, 5])

    def test_the_tail_just_below_and_above_one_member(self):
        x = np.arange(100.0)
        self.assertEqual(values(lambda a, s, f: cs_winsorize(a, 0.01), x[:99]), x[:99].tolist())
        self.assertEqual(values(lambda a, s, f: cs_winsorize(a, 0.01), x), [1.0, *x[1:99], 98.0])
        clipped29 = values(lambda a, s, f: cs_winsorize(a, lower=0.29, upper=0.0), x)  # scipy clips 28
        self.assertEqual(clipped29, [29.0] * 29 + x[29:].tolist())

    def test_an_outlier(self):
        """§9's comparison: the count rule clips one huge value to its neighbour, or says it clipped nothing."""
        rng = np.random.default_rng(1)
        for n, q, clips in ((20, 0.01, False), (20, 0.05, True), (250, 0.01, True)):
            x = np.append(rng.normal(size=n - 1), 1e6)
            got = values(lambda a, s, f: cs_winsorize(a, q), x)
            self.assertEqual(got[-1], np.sort(x)[-1 - math.floor(q * n)])
            self.assertEqual(got[-1] < 10.0, clips)
        x = np.append(rng.normal(size=19), 1e6)
        pandas_way = values(lambda a, s, f: weir.clip(a, cs_quantile(a, 0.01), cs_quantile(a, 0.99)), x)[-1]
        self.assertAlmostEqual(pandas_way / 1e6, 0.81, places=2)

    def test_the_masking_bound(self):
        x = np.append(np.random.default_rng(1).normal(size=19), 1e6)
        m3 = values(lambda a, s, f: weir.minimum(a, cs_mean(a) + 3 * cs_std(a)), x)[-1]
        self.assertAlmostEqual(m3 / 1e6, 0.72, places=2)

    def test_units_and_ticks(self):
        tick = Price(tick=0.25)

        def prog(close: tick, s: Category):
            return {"w": cs_winsorize(close, 0.2), "lower": cs_quantile(close, 0.5, "lower"), "median": cs_median(close),
                    "std": cs_std(close, by=s), "bucket": cs_bucket(close, 3), "least": cs_winsorize(close, min_count=2)}

        sig = Signal(prog)
        self.assertEqual({n: t.name for n, t in sig.output_type.items()},
                         {"w": "price[tick=0.25]", "lower": "price[tick=0.25]", "median": "price", "std": "price",
                          "bucket": "category", "least": "price[tick=0.25]"})
        df = one_row([1.25, 3.0, 2.0, 9.75, 2.25]).rename(columns={"a": "close"})
        got = quiet(sig.backtest, df, engine="python")
        self.assertEqual(got["w"].tolist(), [2.0, 3.0, 2.0, 3.0, 2.25])
        self.assertEqual(got["bucket"].tolist(), [1.0, 3.0, 2.0, 3.0, 2.0])

    def test_a_bucket_is_a_category(self):
        @weir.signal
        def inner(a: Ratio, s: Category) -> Category:
            return cs_bucket(a, 3, by=s)

        def prog(a: Ratio, s: Category):
            b = inner(a, s)
            return {"b": b, "high": weir.where(b >= 2, 1.0, 0.0), "same": weir.where(b == s, 1.0, 0.0),
                    "double": cs_bucket(a, 2, by=b)}

        self.assertEqual(codes(prog), [])
        self.assertEqual(Signal(prog).output_type["double"], Category)


class Diagnostics(unittest.TestCase):
    def codes_of(self, body):
        def prog(a: Ratio, s: Category, f: Bool):
            return body(a, s, f)
        return codes(prog)

    def test_w0228(self):
        where = weir.where
        for name, body in {
                "zero": lambda a, s, f: where(cs_bucket(a, 5) == 0, a, a),
                "above": lambda a, s, f: where(cs_bucket(a, 5) >= 6, a, a),
                "between": lambda a, s, f: where(cs_bucket(a, 5) == 2.5, a, a),
                "nan": lambda a, s, f: where(cs_bucket(a, 5) == math.nan, a, a),
                "reversed": lambda a, s, f: where(0 < cs_bucket(a, 5), a, a),
                "times": lambda a, s, f: cs_bucket(a, 5) * 0.2, "minus": lambda a, s, f: 6 - cs_bucket(a, 5),
                "neg": lambda a, s, f: -cs_bucket(a, 5), "mean": lambda a, s, f: weir.rolling_mean(cs_bucket(a, 5), 3),
                "rank": lambda a, s, f: cs_rank(cs_bucket(a, 5)), "branch": lambda a, s, f: where(f, cs_bucket(a, 5), 1),
                "ordered": lambda a, s, f: where(cs_bucket(a, 5) < cs_bucket(a, 3), a, a)}.items():
            with self.subTest(name):
                self.assertEqual(self.codes_of(body), ["W0228"])
        for name, body in {"edge": lambda a, s, f: where((cs_bucket(a, 5) == 1) | (cs_bucket(a, 5) <= 5), a, a),
                           "numpy": lambda a, s, f: where(cs_bucket(a, 5) == np.int64(5), a, a),
                           "by": lambda a, s, f: cs_demean(a, by=cs_bucket(a, 5)),
                           "category": lambda a, s, f: where(cs_bucket(a, 5) != s, a, a)}.items():
            with self.subTest(name):
                self.assertEqual(self.codes_of(body), [])
        self.assertIn("label", weir.explain_error("W0228"))

    def test_a_plain_category_is_still_w0209(self):
        self.assertEqual(self.codes_of(lambda a, s, f: s * 2), ["W0209"])
        self.assertEqual(self.codes_of(lambda a, s, f: cs_std(s)), ["W0209"])
        self.assertEqual(self.codes_of(lambda a, s, f: cs_bucket(a, 5, by=a)), ["W0209"])

    def test_ranges(self):
        for name, body in {
                "q": lambda a, s, f: cs_quantile(a, 1.1), "q series": lambda a, s, f: cs_quantile(a, a),
                "interpolation": lambda a, s, f: cs_quantile(a, 0.5, "cubic"),
                "percent": lambda a, s, f: cs_winsorize(a, 1), "ninety-nine": lambda a, s, f: cs_winsorize(a, 99),
                "half": lambda a, s, f: cs_winsorize(a, 0.5), "lower": lambda a, s, f: cs_winsorize(a, lower=-0.1),
                "upper": lambda a, s, f: cs_winsorize(a, upper=0.7), "tail series": lambda a, s, f: cs_winsorize(a, a),
                "k": lambda a, s, f: cs_bucket(a, 1), "big k": lambda a, s, f: cs_bucket(a, 1001),
                "frac k": lambda a, s, f: cs_bucket(a, 2.5), "min 0": lambda a, s, f: cs_rank(a, min_count=0),
                "min std": lambda a, s, f: cs_std(a, min_count=1), "min z": lambda a, s, f: cs_zscore(a, min_count=1),
                "min text": lambda a, s, f: cs_mean(a, min_count="5")}.items():
            with self.subTest(name):
                self.assertEqual(self.codes_of(body), ["W0301"])
        self.assertEqual(self.codes_of(lambda a, s, f: cs_winsorize(a, lower=0.49, upper=0.0)), [])
        self.assertEqual(self.codes_of(lambda a, s, f: cs_quantile(a, 1, "nearest_rank", min_count=1)), [])
        self.assertEqual(self.codes_of(lambda a, s, f: cs_std(f)), ["W0302"])

    def test_adjusted_levels_and_scans(self):
        def level(t: weir.Time, close: Price):
            return cs_bucket(weir.adjusted(close), 5)

        def ratio(t: weir.Time, close: Price):
            return cs_bucket(weir.adjusted(close) / weir.lag(weir.adjusted(close), 5), 5)

        self.assertEqual((codes(level), codes(ratio)), (["W0214"], []))
        self.assertEqual(self.codes_of(lambda a, s, f: weir.scan(0.0, lambda p: cs_std(p + a))), ["W0306"])
        self.assertEqual(self.codes_of(lambda a, s, f: cs_bucket(weir.lag(a, -1), 5)), ["W0101"])


class ShortGroups(unittest.TestCase):
    """W0921, and what carries it: hidden outputs that a backtest and a live panel count and drop."""

    def warned(self, body, df):
        def prog(a: Ratio, s: Category, f: Bool):
            return body(a, s, f)

        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            out = Signal(prog, name="factor").backtest(df)
        return out, [str(w.message) for w in got if "W0921" in str(w.message)]

    @staticmethod
    def two_days():
        """Day 1: sector 0 has 3 members, sector 1 has 1. Day 2: 2 and 2."""
        t = pd.to_datetime(["2024-01-01"] * 4 + ["2024-01-02"] * 4)
        return pd.DataFrame({"a": np.arange(8.0), "s": [0, 0, 0, 1, 0, 0, 1, 1.0], "f": 1.0},
                            index=pd.MultiIndex.from_arrays([t, list("ABCD") * 2]))

    def test_the_hidden_outputs_names_are_taken(self):
        def prog(a: Ratio):
            return {"_cs_check0": cs_mean(a, min_count=2)}

        def free(a: Ratio):  # no hidden output, so the name is the program's to use
            return {"_cs_check0": cs_mean(a)}

        with self.assertRaisesRegex(weir.WeirError, r"W0401.*can't have an output named `_cs_check0`"):
            Signal(prog, name="prog")
        self.assertEqual(list(Signal(free, name="free").backtest(self.two_days()[["a"]])), ["_cs_check0"])

    def test_one_instruments_warning_names_the_function(self):
        """W0938 says what the signal calls, not the op it compiles to."""
        df = pd.DataFrame({"a": [1.0, 2.0], "b": [2.0, 5.0]}, index=pd.to_datetime(["2024-01-01", "2024-01-02"]))
        for name, body in {"cs_bucket": lambda a, b: weir.where(cs_bucket(a, 2) == 2, 1.0, 0.0),
                           "cs_zscore": lambda a, b: cs_zscore(a, min_count=3), "cs_median": lambda a, b: cs_median(a),
                           "cs_regression": lambda a, b: weir.cs_regression(a, b).slope,
                           "cs_residual": lambda a, b: weir.cs_residual(a, b), "cs_count": lambda a, b: cs_count(a),
                           "cs_winsorize": lambda a, b: cs_winsorize(a, 0.1)}.items():
            def prog(a: Ratio, b: Ratio):
                return body(a, b)

            with self.subTest(name), warnings.catch_warnings(record=True) as got:
                warnings.simplefilter("always")
                Signal(prog, name="prog").backtest(df)
                text = [str(w.message) for w in got if "W0938" in str(w.message)]
                self.assertEqual(len(text), 1)
                self.assertIn(f"compares instruments (`{name}`)", text[0])

    def test_min_count_counts_groups_not_rows(self):
        out, said = self.warned(lambda a, s, f: cs_rank(a, by=s, min_count=3), self.two_days())
        self.assertEqual(len(said), 1)
        self.assertIn("`factor`: 3 groups", said[0])
        self.assertIn("`cs_rank` needs 3", said[0])
        self.assertIn("2024-01-01", said[0])
        self.assertTrue(equal(out, [1, 2, 3, *[math.nan] * 5]))

    def test_the_first_timestamp(self):
        _, said = self.warned(lambda a, s, f: cs_rank(a, by=s, min_count=2, among=a > 1), self.two_days())
        self.assertIn("2 groups", said[0])
        _, said = self.warned(lambda a, s, f: cs_bucket(a, 3, by=s, among=(a > 5) | (a < 3)), self.two_days())
        self.assertIn("1 group of", said[0])
        self.assertIn("2024-01-02", said[0])

    def test_a_tail_of_less_than_one_member(self):
        out, said = self.warned(lambda a, s, f: cs_winsorize(a, 0.1), self.two_days())
        self.assertEqual(out.tolist(), list(range(8)))
        self.assertEqual(len(said), 1)
        self.assertIn("2 groups", said[0])
        self.assertIn("clip", said[0])

    def test_silent_near_misses(self):
        for body in (lambda a, s, f: cs_bucket(a, 4), lambda a, s, f: cs_bucket(a, 9, min_count=1),
                     lambda a, s, f: cs_winsorize(a, 0.25), lambda a, s, f: cs_winsorize(a, 0.0),
                     lambda a, s, f: cs_zscore(a, by=s), lambda a, s, f: cs_rank(a, by=s, min_count=1)):
            self.assertEqual(self.warned(body, self.two_days())[1], [])

    def test_an_op_no_output_reads_is_not_counted(self):
        def body(a, s, f):
            cs_bucket(a, 5)
            return a
        self.assertEqual(self.warned(body, self.two_days())[1], [])

    def test_live_counts_what_a_backtest_warns_of(self):
        def prog(a: Ratio, s: Category, f: Bool):
            return cs_rank(a, by=s, min_count=3) + weir.where(cs_bucket(a, 5) == 1, 1.0, 0.0)

        sig, df = Signal(prog), self.two_days()
        with warnings.catch_warnings():
            warnings.simplefilter("error", WeirWarning)
            live = sig.live(universe=list("ABCD"))
            row = df.loc[pd.Timestamp("2024-01-01")]
            out = live.update(pd.Timestamp("2024-01-01"), {i: dict(r) for i, r in row.iterrows()})
        self.assertEqual(live.short_groups, 2)
        self.assertEqual(set(out), set("ABCD"))
        with self.assertRaises(ValueError):  # a refused history leaves the count as it was
            live.warmup(df.assign(s=[0, 0, 0, 1, 0, 0, 1, 1.5]).loc[pd.Timestamp("2024-01-02"):])
        self.assertEqual(live.short_groups, 2)

    def test_hidden_outputs_stay_hidden(self):
        def prog(a: Ratio, s: Category, f: Bool):
            return {"b": cs_bucket(a, 3), "w": cs_winsorize(a, 0.1)}

        sig = Signal(prog)
        self.assertEqual((sig.ir.hidden, sig.ir.n_outputs), (2, 2))
        self.assertEqual(list(quiet(sig.backtest, self.two_days())), ["b", "w"])
        live = sig.live()
        self.assertEqual(list(live.update(a=1.0, s=0, f=True)), ["b", "w"])
        self.assertEqual(list(live.warmup(a=[1.0], s=[0], f=[True])), ["b", "w"])

    def test_one_output_live(self):
        @weir.signal
        def one(a: Ratio) -> Category:
            return cs_bucket(a, 2)

        self.assertTrue(math.isnan(one.live().update(1.0)))
        self.assertEqual(one.live().warmup({"a": [1.0, 2.0]}).shape, (2,))

    def test_saved_with_a_calendar_field(self):
        """The hidden outputs are declared in the file too, whose fingerprint is the running program's."""
        def prog(t: weir.Time, a: Ratio):
            return {"b": cs_bucket(a, 2, among=weir.hour(t, "UTC") > 1), "h": weir.hour(t, "America/New_York")}

        sig = Signal(prog)
        text = sig.saved_ir()
        self.assertTrue(text.startswith("weir-ir 32\n"))
        self.assertIn("\nlabel 0 b\n", text)
        self.assertEqual(weir.snapshot.fingerprint(text), weir.snapshot.fingerprint(sig.program_text()))
        if weir.engine() == "rust":
            self.assertEqual(weir.engine_rust.RustProgram(sig.ir, text).n_out, 3)

    def test_min_count_alone_keeps_the_ir_version(self):
        def prog(a: Ratio):
            return cs_rank(a, min_count=3)

        self.assertTrue(Signal(prog).ir.to_text().startswith("weir-ir 6\n"))
        self.assertTrue(Signal(prog).saved_ir().startswith("weir-ir 7\n"))

        def new(a: Ratio):
            return cs_std(a)

        self.assertTrue(Signal(new).ir.to_text().startswith("weir-ir 32\n"))

    def test_strategies_portfolios_and_sweeps(self):
        rng = np.random.default_rng(0)
        index = pd.MultiIndex.from_product([pd.date_range("2024-01-01", periods=40, tz="UTC"), list("ABCDEF")])
        px = 100 * np.exp(rng.normal(0, 0.02, len(index)).reshape(40, 6).cumsum(axis=0)).ravel()
        df = pd.DataFrame({"open": px, "high": px * 1.01, "low": px * 0.99, "close": px}, index=index)

        def make(k=3):
            @weir.portfolio(capital=1.0, long_only=False, max_gross=2.0)
            def book(open: Price, close: Price) -> weir.Weights:
                b = cs_bucket(weir.pct_change(close, 3), k)
                return weir.Weights(weir.where(b == k, 0.5, 0.0) - weir.where(b == 1, 0.5, 0.0))
            return book

        book = make()
        with self.assertWarnsRegex(WeirWarning, "W0921.*`cs_bucket` needs 7"):
            make(7).backtest(df)
        bt = quiet(book.backtest, df)
        live = book.live(universe=list("ABCDEF"))
        self.assertTrue(quiet(live.warmup, df).equity.equals(bt.equity))
        self.assertNotIn("_cs_check0", bt.bars.columns)

        @weir.strategy(sleeves=6, capital=600.0)
        def legs(open: Price, high: Price, low: Price, close: Price) -> weir.Orders:
            return weir.Orders(entry=weir.where(cs_bucket(weir.pct_change(close, 3), 3) == 3, 1.0, 0.0),
                               exit=cs_rank(close, min_count=2) < 3)

        res = quiet(legs.backtest, df)
        self.assertGreater(len(res.trades), 0)
        self.assertTrue(quiet(legs.live(universe=list("ABCDEF")).warmup, df).equity.equals(res.equity))
        sw = quiet(weir.sweep, make, df, grid={"k": [2, 3]}, workers=1)
        self.assertEqual(len(sw.table), 2)
        self.assertTrue(sw.table["error"].isna().all() or (sw.table["error"] == "").all())
        self.assertAlmostEqual(float(sw.table["return_pct"].iloc[1]), bt.stats()["return_pct"], places=12)


def planted(name: str, old: str, new: str):
    """``engine_py.<name>`` with ``old`` replaced by ``new`` in its source."""
    src = inspect.getsource(getattr(engine_py, name))
    assert src.count(old) >= 1, old
    space: dict = {}
    exec(src.replace(old, new), vars(engine_py), space)  # noqa: S102
    return mock.patch.object(engine_py, name, space[name])


class PlantedBugs(unittest.TestCase):
    """§6.3: each bug is caught by a check above, and the checks pass without it."""

    def caught(self, patch, *ops, check=lambda: check_oracles(range(10))):
        with patch:
            found = check()
        self.assertTrue(set(ops) <= set(found) if ops else found, found)

    def test_bucket_by_floor(self):
        with planted("_cs_group", "(b * twice + 2 * n - 1) // (2 * n)", "(b * twice) // (2 * n)"):
            self.assertGreater(check_case_study_rule(), 0)

    def test_bucket_ties_split_by_lane(self):
        self.caught(planted("_cs_group", "while k < n and x[order[k]] == x[order[i]]:\n                k += 1\n"
                                         "            twice", "k = i + 1\n            twice"), "bucket")

    def test_winsorize_counts_present_lanes(self):
        self.caught(planted("_cs_group", "snap_floor(params[0] * n)", "min(snap_floor(params[0] * len(x)), n - 1)"),
                    "winsorize")

    def test_winsorize_with_scipys_int(self):
        with mock.patch.object(engine_py, "snap_floor", int):
            self.assertNotEqual(values(lambda a, s, f: cs_winsorize(a, lower=0.29, upper=0.0), np.arange(100.0))[0], 29)

    def test_winsorize_bounds_interpolated(self):
        with planted("_cs_group", "hi = x[order[n - 1 - snap_floor(params[1] * n)]]",
                     "hi = quantile_of([x[j] for j in order], 1.0 - params[1], 0)"):
            x = np.append(np.random.default_rng(1).normal(size=19), 1e6)
            self.assertGreater(values(lambda a, s, f: cs_winsorize(a, 0.05), x)[-1], 10.0)

    def test_quantile_by_the_other_formula(self):
        self.caught(planted("quantile_of", "lo + (hi - lo) * (f - i)", "(1.0 - (f - i)) * lo + (f - i) * hi"),
                    "quantile linear")

    def test_std_nan_at_zero_spread(self):
        self.caught(planted("_cs_group", 'if op == "cs_std" and n > ddof and', "if False and"), "std")

    def test_std_summed_in_value_order(self):
        with planted("_cs_group", "acc = _Neumaier()\n            for j in lanes:",
                     "acc = _Neumaier()\n            for j in sorted(lanes, key=lambda j: x[j]):"):
            self.assertNotEqual(values(lambda a, s, f: cs_std(a), SQUARES)[0], std(SQUARES))

    def test_min_count_compared_with_greater(self):
        real = weir.expr._at_least
        with mock.patch.object(weir.expr, "_at_least", lambda count, n, out, loc: real(count, n + 1, out, loc)):
            self.assertTrue(check_min_count())


if __name__ == "__main__":
    unittest.main()
