"""Design 0040: everyday operators, in the Python reference engine and the Rust engine.

- **Sugar** (no new op): ``crossover``, ``crossunder``, ``highest``, ``lowest``,
  ``either`` and ``both`` build existing nodes only, so a program using them keeps
  its IR version and text.
- **Kernels** (IR 20): ``%``, ``floor``, ``ceil``, ``round``, ``cumprod``,
  ``rolling_skew``, ``rolling_kurt``, ``bars_since_highest``, ``bars_since_lowest``
  and ``valuewhen``.
- **Oracles:** numpy and pandas bit for bit for ``%``, ``floor``, ``ceil``,
  ``round`` and ``cumprod``; pandas to 1e-9 for skew and kurtosis (NaN on flat
  windows, §D10); straightforward loops of the definitions for crossovers,
  ``valuewhen``, bars since the high or low and the Kleene logic.
- **Hand cases** worked out on paper: the truth tables, a touch then a cross,
  ``valuewhen`` on NaN conditions and values, remainders of negative numbers,
  rounding halves, flat windows, ticked prices.
- **Guarantees**, on random programs built from the new operators (in scan steps
  too): backtest == live through ``update`` and ``warmup``, no lookahead, snapshots
  split at random ticks and restored, panels lane by lane, a timeframe (``on=``).
- **Engines:** Rust == Python bit for bit on random programs, on panels and with
  snapshots restored in the other engine; ``save()`` writes IR 20; the oracles,
  hand cases and guarantees on the Rust engine.
- **Front end:** units, ticks and every diagnostic of §5.3.
- **Goldens and compatibility:** ``tests/golden/v20_operators*`` still describe
  their program; older programs keep their version, texts, fingerprint and
  outputs, as recorded on main before LUC-116 (``tests/operators_compat.py``).
"""

import math
import os
import random
import sys
import unittest
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import weir  # noqa: E402
from weir import Bool, Price, Ratio, Time, WeirError, signal  # noqa: E402
from weir.compiler import Signal  # noqa: E402
from weir.diagnostics import WeirWarning  # noqa: E402

ENGINE = "python"  # the engine the oracles, hand cases and guarantees run on; Rust in the `...Rust` subclasses
N_PROGRAMS = int(os.environ.get("WEIR_PROPTEST_N", "300"))
NAN = float("nan")
T0 = 1_700_000_000_000_000
SEC = 1_000_000
NEW_OPS = ("mod", "floor", "ceil", "round", "cumprod", "rmom", "rargext", "valuewhen")


# --- helpers ------------------------------------------------------------------------
def bits_equal(a, b) -> bool:
    """Bit for bit, NaNs included: every output NaN is the same NaN (LUC-137)."""
    a, b = np.ascontiguousarray(a, dtype=np.float64), np.ascontiguousarray(b, dtype=np.float64)
    return a.shape == b.shape and bool(np.all(a.view(np.int64) == b.view(np.int64)))


def as_output(a) -> np.ndarray:
    """``a`` as Weir writes an output: every NaN as ``np.nan`` (LUC-137). pandas' NaNs are the platform's."""
    a = np.array(a, dtype=np.float64)
    a[np.isnan(a)] = np.nan
    return a


def check(ok, message="") -> None:
    if not ok:
        raise AssertionError(message)


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return fn(*args, **kwargs)


def run(build, **cols):
    """``build(*inputs)`` as a one-output signal of ratio inputs named after ``cols``, backtested on ``ENGINE``."""
    names = list(cols)
    ns = {"build": build, "Ratio": Ratio}
    exec(f"def prog({', '.join(n + ': Ratio' for n in names)}):\n    return build({', '.join(names)})", ns)
    sig = Signal(ns["prog"], name="s")
    return np.asarray(quiet(sig.backtest, {n: np.asarray(v, dtype=np.float64) for n, v in cols.items()},
                            engine=ENGINE), dtype=np.float64)


def as_num(c):
    """A condition as a ratio that keeps its NaN visible: 1, 0, or -1 for NaN."""
    return weir.where(weir.isnan(c), -1.0, weir.where(c, 1.0, 0.0))


def grid(seed, T, nan_rate=0.08, step=0.5):
    """Values on a coarse grid (ties, runs, -0.0) with NaNs."""
    rng = np.random.default_rng(seed)
    x = np.round(rng.normal(0.0, 3.0, T) / step) * step
    x[rng.random(T) < 0.05] = -0.0
    for _ in range(T // 30):
        i = int(rng.integers(0, max(T - 6, 1)))
        x[i:i + int(rng.integers(2, 6))] = x[i]
    x[rng.random(T) < nan_rate] = np.nan
    return x


def times(seed, T, gaps=(1, 2, 3, 7)):
    rng = np.random.default_rng(seed)
    return (T0 + np.cumsum(rng.choice(gaps, T)) * SEC).astype(np.float64)


# --- reference loops ------------------------------------------------------------------
def kleene_or(a, b):
    if a == 1.0 or b == 1.0:
        return 1.0
    if a == 0.0 and b == 0.0:
        return 0.0
    return NAN


def kleene_and(a, b):
    if a == 0.0 or b == 0.0:
        return 0.0
    if a == 1.0 and b == 1.0:
        return 1.0
    return NAN


def cmp(f, a, b):
    return NAN if math.isnan(a) or math.isnan(b) else float(f(a, b))


def cross_reference(a, b, over=True):
    out = []
    for i in range(len(a)):
        now = cmp((lambda u, v: u > v) if over else (lambda u, v: u < v), a[i], b[i])
        was = cmp((lambda u, v: u <= v) if over else (lambda u, v: u >= v), a[i - 1], b[i - 1]) if i else NAN
        out.append(kleene_and(now, was))
    return np.array(out)


def valuewhen_reference(c, x, k):
    caps, out = [], []
    for ci, xi in zip(c, x):
        if math.isnan(ci):
            out.append(NAN)
            continue
        if ci != 0.0:
            caps.append(xi)
        out.append(caps[-1 - k] if len(caps) > k else NAN)
    return np.array(out)


def bars_since_extreme_reference(x, n, is_max=True):
    out = []
    for i in range(len(x)):
        w = x[i - n + 1:i + 1] if i + 1 >= n else None
        if w is None or np.isnan(w).any():
            out.append(NAN)
            continue
        best = w.max() if is_max else w.min()
        out.append(float(n - 1 - max(j for j in range(n) if w[j] == best)))  # the most recent tie
    return np.array(out)


def exact_moment(w, kind) -> float:
    """pandas' bias-corrected skew (kind 0) or excess kurtosis (1) of window ``w``, in exact rationals."""
    w = [Fraction(float(v)) for v in w]
    n = len(w)
    m = sum(w) / n
    m2, m3, m4 = (sum((v - m) ** p for v in w) / n for p in (2, 3, 4))
    if kind:
        return float(((n * n - 1) * m4 / (m2 * m2) - 3 * (n - 1) ** 2) / ((n - 2) * (n - 3)))
    # m3 / m2^1.5 from the exact ratio m3² / m2³, so no power of a tiny or huge spread is ever a float
    return math.copysign(math.sqrt(n * (n - 1)) / (n - 2) * math.sqrt(float(m3 * m3 / m2 ** 3)), m3)


# --- oracles ------------------------------------------------------------------------
class Oracles(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        T = 400
        self.a = np.concatenate([rng.normal(0, 7, T - 12), [0.0, -0.0, 2.5, -2.5, 0.125, -0.125, 1e300, -1e300,
                                                            np.inf, -np.inf, np.nan, 3.0]])
        self.b = np.concatenate([np.round(rng.normal(0, 3, T - 12)), [3.0, 3.0, -3.0, 0.0, -0.0, np.inf, -np.inf,
                                                                     2.0, 2.0, 1.0, 1.0, np.nan]])

    def test_remainder_equals_numpy(self):
        with np.errstate(all="ignore"):
            want = np.where((self.b == 0) | np.isinf(self.a), np.nan, np.remainder(self.a, self.b))
        self.assertTrue(bits_equal(run(lambda a, b: a % b, a=self.a, b=self.b), want))
        with np.errstate(all="ignore"):
            self.assertTrue(bits_equal(run(lambda a: 5.0 % a, a=self.b),
                                       np.where(self.b == 0, np.nan, np.remainder(5.0, self.b))))
        self.assertTrue(bits_equal(run(lambda a: a % -0.75, a=self.a),
                                   np.where(np.isinf(self.a), np.nan, np.remainder(self.a, -0.75))))

    def test_remainder_equals_python(self):
        rng = random.Random(0)
        for _ in range(300):
            x, y = rng.uniform(-50, 50), rng.choice([rng.uniform(-9, 9), 1.0, -1.0, 0.1, -0.1])
            self.assertTrue(bits_equal(run(lambda a, b: a % b, a=[x], b=[y]), [x % y]), (x, y))

    def test_rounding_equals_numpy(self):
        halves = np.arange(-20, 21) / 4  # every quarter: halves and exact values
        x = np.concatenate([self.a, halves, halves / 100])
        self.assertTrue(bits_equal(run(lambda a: weir.floor(a), a=x), np.floor(x)))
        self.assertTrue(bits_equal(run(lambda a: math.ceil(a), a=x), np.ceil(x)))
        for d in (-3, -1, 0, 1, 2, 5, 15):
            with np.errstate(all="ignore"):
                want = np.round(x, d)
            self.assertTrue(bits_equal(run(lambda a, d=d: round(a, d), a=x), want), d)
            self.assertTrue(bits_equal(run(lambda a, d=d: a.round(d), a=x), pd.Series(x).round(d)), d)

    def test_cumprod_equals_pandas(self):
        r = 1.0 + np.where(np.random.default_rng(1).random(400) < 0.1, np.nan, self.a[:400] / 100)
        self.assertTrue(bits_equal(run(lambda a: weir.cumprod(a), a=r), as_output(pd.Series(r).cumprod())))
        x = np.array([NAN, 2.0, NAN, -3.0, 0.5, np.inf, 0.0, 4.0])
        self.assertTrue(bits_equal(run(lambda a: weir.cumprod(a), a=x), as_output(pd.Series(x).cumprod())))

    def test_skew_and_kurtosis_equal_pandas(self):
        for seed, scale, offset in ((0, 1.0, 0.0), (1, 3.0, 100.0), (2, 0.01, 1e4)):
            rng = np.random.default_rng(seed)
            x = offset + scale * rng.standard_t(4, 500)
            x[rng.random(500) < 0.03] = np.nan
            for n in (3, 4, 5, 10, 37):
                for kind, f in ((0, weir.rolling_skew), (1, weir.rolling_kurt)):
                    if n < 3 + kind:
                        continue
                    got = run(lambda a, f=f, n=n: f(a, n), a=x)
                    roll = pd.Series(x).rolling(n)
                    want = (roll.skew() if kind == 0 else roll.kurt()).to_numpy()
                    self.assertTrue(np.array_equal(np.isnan(got), np.isnan(want)), (seed, n, kind))
                    ok = ~np.isnan(want)
                    err = np.abs(got[ok] - want[ok]) / np.maximum(1.0, np.abs(want[ok]))
                    # pandas' power sums drift, by far the most on values far from zero
                    self.assertLess(err.max(initial=0.0), 1e-6 if offset / scale < 1e5 else 1e-2, (seed, n, kind))
                    # exact rationals: Weir's compensated passes, the mean's rounding removed, are far closer
                    for i in np.flatnonzero(ok)[::23]:
                        exact = exact_moment(x[i - n + 1:i + 1], kind)
                        self.assertLess(abs(got[i] - exact) / max(1.0, abs(exact)), 1e-12, (seed, n, kind, i))

    def test_near_flat_windows_are_exact(self):
        """A window whose spread is one ulp: the mean's own rounding is the whole spread, and is removed."""
        skew = run(lambda a: weir.rolling_skew(a, 3), a=[100.0, 100.0, math.nextafter(100.0, 200.0)])[-1]
        self.assertAlmostEqual(skew, math.sqrt(3.0), places=14)  # the largest skew three values can have
        kurt = run(lambda a: weir.rolling_kurt(a, 4), a=[1.0, 1.0, 1.0, 1.0 + 2.0 ** -52])[-1]
        self.assertAlmostEqual(kurt, 4.0, places=13)
        rng = np.random.default_rng(12)
        x = 1e6 + rng.normal(0.0, 1e-3, 2_000)
        for kind, f in ((0, weir.rolling_skew), (1, weir.rolling_kurt)):
            got = run(lambda a, f=f: f(a, 20), a=x)
            for i in range(19, len(x), 41):
                exact = exact_moment(x[i - 19:i + 1], kind)
                self.assertLess(abs(got[i] - exact) / max(1.0, abs(exact)), 1e-12, (kind, i))

    def test_skew_and_kurtosis_stay_within_their_bounds(self):
        """|G1| <= sqrt(n) and -2(n-1)/(n-3) <= G2 <= n for any window of n values, exactly: the upper bounds are
        reached by a window of one odd value out, which rounding could otherwise pass by a few ulps."""
        rng = np.random.default_rng(13)
        for n in (3, 4, 5, 7):
            x = np.where(rng.random(3_000) < 0.85, 1.0, 1.0 + rng.choice([2.0 ** -52, 1e-9, 5.0, -3.0], 3_000))
            skew = run(lambda a, n=n: weir.rolling_skew(a, n), a=x)
            self.assertLessEqual(np.nanmax(np.abs(skew)), math.sqrt(n), n)
            self.assertIn(math.sqrt(n), np.abs(skew), n)  # reached
            if n >= 4:
                kurt = run(lambda a, n=n: weir.rolling_kurt(a, n), a=x)
                self.assertLessEqual(np.nanmax(kurt), float(n), n)
                self.assertGreaterEqual(np.nanmin(kurt), -2.0 * (n - 1) / (n - 3), n)
                self.assertIn(float(n), kurt, n)
        self.assertEqual(run(lambda a: weir.rolling_skew(a, 3), a=[100.0, 100.0, math.nextafter(100.0, 200.0)])[-1],
                         math.sqrt(3.0))

    def test_extreme_scales(self):
        """Spreads of an ulp of 1e300 and of a subnormal step near 1e-300: the deviations are scaled by the largest,
        so no fourth power overflows and no square underflows."""
        big = 1e300
        x = [big, big, math.nextafter(big, math.inf), big, math.nextafter(big, 0.0)]
        tiny = 1e-300
        y = [tiny, tiny + 5e-316, tiny - 3e-316, tiny, tiny + 1e-316]
        for data in (x, y, [-v for v in y]):
            for kind, f in ((0, weir.rolling_skew), (1, weir.rolling_kurt)):
                got = run(lambda a, f=f: f(a, 5), a=data)[-1]
                self.assertTrue(math.isfinite(got), (data, kind))
                self.assertAlmostEqual(got, exact_moment(data, kind), delta=1e-12)

    def test_flat_windows_are_nan(self):
        x = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 1.0, 2.0, 3.0, 3.0, 3.0, 3.0])
        for f in (weir.rolling_skew, weir.rolling_kurt):
            got = run(lambda a, f=f: f(a, 4), a=x)
            self.assertTrue(np.isnan(got[[3, 4, 10]]).all(), got)
            self.assertFalse(np.isnan(got[[5, 6, 7, 8, 9]]).any(), got)

    def test_crossovers_equal_their_definition(self):
        a, b = grid(3, 300), grid(4, 300)
        self.assertTrue(bits_equal(run(lambda a, b: as_num(weir.crossover(a, b)), a=a, b=b),
                                   np.nan_to_num(cross_reference(a, b), nan=-1.0)))
        self.assertTrue(bits_equal(run(lambda a, b: as_num(weir.crossunder(a, b)), a=a, b=b),
                                   np.nan_to_num(cross_reference(a, b, over=False), nan=-1.0)))
        self.assertTrue(bits_equal(run(lambda a: as_num(weir.crossover(a, 1.0)), a=a),
                                   np.nan_to_num(cross_reference(a, np.ones_like(a)), nan=-1.0)))

    def test_kleene_logic_equals_its_definition(self):
        a, b, c = grid(5, 300), grid(6, 300), grid(7, 300)

        def conds(a, b, c):
            return (a > 0.0), (b > 0.0), (c > 0.0)

        ca, cb, cc = (np.array([cmp(lambda u, v: u > v, v, 0.0) for v in x]) for x in (a, b, c))
        got = run(lambda a, b, c: as_num(weir.either(*conds(a, b, c))), a=a, b=b, c=c)
        want = [kleene_or(kleene_or(u, v), w) for u, v, w in zip(ca, cb, cc)]
        self.assertTrue(bits_equal(got, np.nan_to_num(want, nan=-1.0)))
        got = run(lambda a, b, c: as_num(weir.both(*conds(a, b, c))), a=a, b=b, c=c)
        want = [kleene_and(kleene_and(u, v), w) for u, v, w in zip(ca, cb, cc)]
        self.assertTrue(bits_equal(got, np.nan_to_num(want, nan=-1.0)))

    def test_valuewhen_equals_its_definition(self):
        a, b = grid(8, 300), grid(9, 300)
        c = np.array([cmp(lambda u, v: u > v, v, 1.0) for v in b])
        for k in (0, 1, 3):
            self.assertTrue(bits_equal(run(lambda a, b, k=k: weir.valuewhen(b > 1.0, a, k), a=a, b=b),
                                       valuewhen_reference(c, a, k)), k)

    def test_bars_since_extremes_equal_brute_force(self):
        x = grid(10, 300)
        for n in (1, 2, 5, 13):
            for is_max, f in ((True, weir.bars_since_highest), (False, weir.bars_since_lowest)):
                self.assertTrue(bits_equal(run(lambda a, f=f, n=n: f(a, n), a=x),
                                           bars_since_extreme_reference(x, n, is_max)), (n, is_max))

    def test_highest_and_lowest_are_rolling_max_and_min(self):
        x = grid(11, 200)
        self.assertTrue(bits_equal(run(lambda a: weir.highest(a, 7), a=x), pd.Series(x).rolling(7).max()))
        self.assertTrue(bits_equal(run(lambda a: weir.lowest(a, 7), a=x), pd.Series(x).rolling(7).min()))


class HandCases(unittest.TestCase):
    def test_truth_tables(self):
        a = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, NAN, NAN, NAN]
        b = [1.0, 0.0, NAN, 1.0, 0.0, NAN, 1.0, 0.0, NAN]
        either = run(lambda a, b: as_num(weir.either(a > 0.5, b > 0.5)), a=a, b=b)
        both = run(lambda a, b: as_num(weir.both(a > 0.5, b > 0.5)), a=a, b=b)
        self.assertEqual(either.tolist(), [1, 1, 1, 1, 0, -1, 1, -1, -1])
        self.assertEqual(both.tolist(), [1, 0, -1, 0, 0, 0, -1, 0, -1])
        old = run(lambda a, b: as_num((a > 0.5) | (b > 0.5)), a=a, b=b)  # `|` is unchanged
        self.assertEqual(old.tolist(), [1, 1, -1, 1, 0, -1, -1, -1, -1])

    def test_a_touch_then_a_cross(self):
        a = [1.0, 2.0, 3.0, 3.0, 2.0, 2.0, 3.0]
        b = [2.0] * 7
        # bar 0: above? no -> false; bar 2: from equal to above -> cross; bar 6: above, equal, above -> cross
        self.assertEqual(run(lambda a, b: as_num(weir.crossover(a, b)), a=a, b=b).tolist(), [0, 0, 1, 0, 0, 0, 1])
        self.assertEqual(run(lambda a, b: as_num(weir.crossunder(a, b)), a=a, b=b).tolist(), [-1, 0, 0, 0, 0, 0, 0])
        self.assertEqual(run(lambda a: as_num(weir.crossover(a, 2.0)), a=[3.0, NAN, 3.0]).tolist(), [-1, 0, -1])
        self.assertEqual(run(lambda a: as_num(weir.crossover(a, 2.0)), a=[1.0, NAN, 1.0]).tolist(), [0, -1, 0])

    def test_valuewhen(self):
        c = [0.0, 1.0, NAN, 0.0, 1.0, 1.0, 0.0]
        x = [10.0, 11.0, 12.0, 13.0, NAN, 15.0, 16.0]
        self.assertTrue(bits_equal(run(lambda c, x: weir.valuewhen(c > 0.5, x), c=c, x=x),
                                   [NAN, 11, NAN, 11, NAN, 15, 15]))
        self.assertTrue(bits_equal(run(lambda c, x: weir.valuewhen(c > 0.5, x, 1), c=c, x=x),
                                   [NAN, NAN, NAN, NAN, 11, NAN, NAN]))
        self.assertTrue(bits_equal(run(lambda c, x: weir.valuewhen(c > 0.5, x, 2), c=c, x=x),
                                   [NAN, NAN, NAN, NAN, NAN, 11, 11]))

    def test_remainders_of_negative_numbers(self):
        got = run(lambda a, b: a % b, a=[-5.0, 5.0, -5.0, 5.0, 5.5, -0.0, 3.0, np.inf],
                  b=[3.0, -3.0, -3.0, 0.0, 2.0, 3.0, -3.0, 2.0])
        self.assertTrue(bits_equal(got, [1.0, -1.0, -2.0, NAN, 1.5, 0.0, -0.0, NAN]))

    def test_rounding_halves(self):
        x = [0.5, 1.5, 2.5, -0.5, -2.5, 0.125, 2.675, -0.4]
        self.assertTrue(bits_equal(run(lambda a: round(a), a=x), [0.0, 2.0, 2.0, -0.0, -2.0, 0.0, 3.0, -0.0]))
        self.assertTrue(bits_equal(run(lambda a: round(a, 2), a=x)[5:7], [0.12, 2.68]))
        self.assertTrue(bits_equal(run(lambda a: round(a, -1), a=[15.0, 25.0, -15.0]), [20.0, 20.0, -20.0]))
        self.assertTrue(bits_equal(run(lambda a: weir.floor(a), a=[-0.5, -0.0, 0.5]), [-1.0, -0.0, 0.0]))
        self.assertTrue(bits_equal(run(lambda a: weir.ceil(a), a=[-0.5, -0.0, 0.5]), [-0.0, -0.0, 1.0]))

    def test_bars_since_ties_go_to_the_most_recent(self):
        x = [3.0, 1.0, 3.0, 2.0, 2.0, 1.0]
        self.assertTrue(bits_equal(run(lambda a: weir.bars_since_highest(a, 4), a=x), [NAN, NAN, NAN, 1, 2, 3]))
        self.assertTrue(bits_equal(run(lambda a: weir.bars_since_lowest(a, 4), a=x), [NAN, NAN, NAN, 2, 3, 0]))

    def test_skew_by_hand(self):
        # [1, 2, 3, 10]: mean 4, deviations -3 -2 -1 6; m2 = 12.5, m3 = 45; G1 = sqrt(12)/2 * 45 / 12.5^1.5
        got = run(lambda a: weir.rolling_skew(a, 4), a=[1.0, 2.0, 3.0, 10.0])[3]
        self.assertAlmostEqual(got, math.sqrt(12) / 2 * 45 / 12.5 ** 1.5, places=14)
        self.assertAlmostEqual(got, pd.Series([1.0, 2.0, 3.0, 10.0]).skew(), places=12)

    def test_cumprod(self):
        self.assertTrue(bits_equal(run(lambda a: weir.cumprod(1.0 + a), a=[NAN, 0.1, NAN, -0.5, 1.0]),
                                   [NAN, 1.1, NAN, 0.55, 1.1]))


# --- random programs ---------------------------------------------------------------
def gen_new(rng, x, y, t):
    """One operator of design 0040 over x and y, as a ratio."""
    n = rng.randint(1, 8)
    k = rng.randrange(14)
    if k == 0:
        return x % y if rng.random() < 0.6 else x % rng.choice([0.75, -2.0, 1.0])
    if k == 1:
        return weir.floor(x)
    if k == 12:
        return weir.ceil(x)
    if k == 13:
        return round(x, rng.choice([-1, 0, 1, 2]))
    if k == 2:
        return weir.cumprod(1.0 + x / 16.0)
    if k == 3:
        return weir.rolling_skew(x, max(3, n))
    if k == 4:
        return weir.rolling_kurt(x, max(4, n))
    if k == 5:
        return (weir.bars_since_highest if rng.random() < 0.5 else weir.bars_since_lowest)(x, n)
    if k == 6:
        return weir.valuewhen(y > 0.0, x, rng.randint(0, 3))
    if k == 7:
        return as_num(weir.valuewhen(x > y, y < 0.0, rng.randint(0, 2)))
    if k == 8:
        return as_num((weir.crossover if rng.random() < 0.5 else weir.crossunder)(x, y))
    if k == 9:
        conds = [x > 0.0, y < 0.0, x > y][:rng.randint(2, 3)]
        return as_num((weir.either if rng.random() < 0.5 else weir.both)(*conds))
    if k == 10:
        return (weir.highest if rng.random() < 0.5 else weir.lowest)(x, n)
    return weir.valuewhen(x > 0.0, t - weir.lag(t, 1), rng.randint(0, 2)) / weir.seconds(1)


def gen(rng, leaves, d, t):
    if d <= 0 or rng.random() < 0.1:
        return rng.choice(leaves)
    sub = lambda: gen(rng, leaves, d - 1, t)  # noqa: E731
    k = rng.randrange(10)
    if k <= 4:
        return gen_new(rng, sub(), sub(), t)
    if k == 5:
        return sub() + sub()
    if k == 6:
        return weir.lag(sub(), rng.randint(1, 3))
    if k == 7:
        return weir.rolling_mean(sub(), rng.randint(1, 5))
    if k == 8:  # the new ops inside a scan step, reading the state
        return weir.scan(0.0, lambda s: weir.fillna(gen_new(rng, s + sub(), sub(), t), 0.0) * 0.5 + s * 0.1)
    return weir.where(sub() > 0.0, sub(), sub())


def random_program(seed) -> Signal:
    def prog(a: Ratio, b: Ratio, t: Time):
        rng = random.Random(seed)
        d = rng.randint(2, 4)
        if seed % 3 == 2:
            return {f"o{j}": gen(rng, [a, b], d, t) for j in range(rng.randint(2, 3))}
        return gen(rng, [a, b], d, t)
    return Signal(prog, name=f"operators_0040_{seed}")


def random_columns(seed, T=None):
    rng = np.random.default_rng(seed)
    if T is None:
        T = int(rng.choice([0, 1, 5, 40, 120, 250]))
    cols = []
    for _ in range(2):
        c = np.round(rng.normal(0.0, 2.0, T) * 4) / 4
        c[rng.random(T) < 0.05] = np.nan
        if T and rng.random() < 0.3:
            c[rng.integers(0, T)] = rng.choice([np.inf, -np.inf, -0.0])
        cols.append(c)
    return {"a": cols[0], "b": cols[1], "t": times(seed, T)}


def mat(sig, res) -> np.ndarray:
    if isinstance(res, pd.DataFrame):
        return res.to_numpy().T
    return np.asarray(res, dtype=np.float64).reshape(1, -1)


def check_batch_equals_live(n=N_PROGRAMS // 3):
    for seed in range(n):
        sig, cols = random_program(seed), random_columns(seed)
        hist = mat(sig, quiet(sig.backtest, cols, engine=ENGINE))
        live = sig.live(engine=ENGINE)
        rows = [quiet(live.update, a, b, t) for a, b, t in zip(cols["a"], cols["b"], cols["t"])]
        k = len(sig.ir.outputs)
        ticks = np.array([list(r.values()) if isinstance(r, dict) else [r] for r in rows],
                         dtype=np.float64).reshape(len(rows), k).T
        check(bits_equal(hist, ticks), f"{sig.name}: backtest != live\n{sig.explain()}")
        fed = mat(sig, quiet(sig.live(engine=ENGINE).warmup, **cols))
        check(bits_equal(hist, fed), f"{sig.name}: backtest != warmup")


def check_no_lookahead(n=N_PROGRAMS // 3):
    for seed in range(n):
        sig, cols = random_program(seed), random_columns(seed + 7_000)
        T = len(cols["a"])
        if T < 2:
            continue
        k = T // 2
        rng = np.random.default_rng(seed)
        changed = {"a": np.concatenate([cols["a"][:k], rng.normal(0, 50, T - k)]),
                   "b": np.concatenate([cols["b"][:k], rng.normal(0, 50, T - k)]), "t": cols["t"]}
        before = mat(sig, quiet(sig.backtest, cols, engine=ENGINE))
        after = mat(sig, quiet(sig.backtest, changed, engine=ENGINE))
        check(bits_equal(before[:, :k], after[:, :k]), f"{sig.name}: future data changed a past output")
        prefix = mat(sig, quiet(sig.backtest, {c: v[:k] for c, v in cols.items()}, engine=ENGINE))
        check(bits_equal(before[:, :k], prefix), f"{sig.name}: a prefix's outputs differ")


def split_mismatch(sig, cols, k) -> str | None:
    """Run all ticks; or run k, snapshot, restore, run the rest: the same outputs and final snapshot."""
    T = len(cols["a"])
    a = sig.live(engine=ENGINE)
    out_a = mat(sig, quiet(a.warmup, **cols)) if T else np.empty((len(sig.ir.outputs), 0))
    b = sig.live(engine=ENGINE)
    if k:
        quiet(b.warmup, **{c: v[:k] for c, v in cols.items()})
    saved = b.state_bytes()
    c = weir.load_state(sig, saved, engine=ENGINE)
    if c.state_bytes() != saved:
        return "the restored stream's snapshot differs from the one it came from"
    if k < T:
        out_c = mat(sig, quiet(c.warmup, **{n: v[k:] for n, v in cols.items()}))
        if not bits_equal(out_a[:, k:], out_c):
            return f"outputs after the split differ (k={k})"
    if T and a.state_bytes() != c.state_bytes():
        return f"final snapshots differ (k={k})"
    return None


def check_snapshot_splits(n=N_PROGRAMS // 4):
    for seed in range(n):
        sig, cols = random_program(seed), random_columns(seed + 11_000, T=int(np.random.default_rng(seed).choice(
            [1, 40, 130])))
        T = len(cols["a"])
        rng = np.random.default_rng(seed)
        for k in sorted({0, T, *(int(v) for v in rng.integers(0, T + 1, 3))}):
            bad = split_mismatch(sig, cols, k)
            check(bad is None, f"{sig.name}: {bad}\n{sig.explain()}")


class Guarantees(unittest.TestCase):
    def test_backtest_equals_live(self):
        check_batch_equals_live()

    def test_no_lookahead(self):
        check_no_lookahead()

    def test_snapshot_split_points(self):
        check_snapshot_splits()

    def test_generator_covers_every_op(self):
        seen = {op: 0 for op in NEW_OPS}
        in_body = 0
        for seed in range(N_PROGRAMS // 3):
            ir = random_program(seed).ir
            for op in seen:
                seen[op] += any(n.op == op for n in ir.walk())
            in_body += any(m.op in seen for n in ir.nodes if n.op == "scan" for m in n.body.nodes)
        for op, k in seen.items():
            self.assertGreater(k, N_PROGRAMS // 60, op)
        self.assertGreater(in_body, 0)

    def test_on_a_timeframe(self):
        """Each new operator on daily closes, `on=day` and on `day.last(close)`, against pandas on the daily bars."""
        T = 24 * 4 * 30
        us = (T0 // (86_400 * SEC) * 86_400 * SEC + np.arange(T) * 15 * 60 * SEC).astype(np.float64)
        close = np.round(np.random.default_rng(0).normal(100, 3, T) * 4) / 4

        @signal
        def s(close: Ratio, t: Time):
            day = weir.timeframe("1D", bar="15min")
            last = day.last(close)
            return {"skew": weir.rolling_skew(close, 5, on=day), "cp": weir.cumprod(last / 100.0),
                    "hb": weir.bars_since_highest(last, 4), "vw": weir.valuewhen(last > 100.0, last, 1, on=day),
                    "x": as_num(weir.crossover(close, weir.highest(close, 3, on=day), on=day)),
                    "r": round(last, -1)}
        res = s.backtest({"close": close, "t": us})
        daily = pd.Series(close, index=pd.to_datetime(us.astype(np.int64), unit="us")).resample("1D").last()
        at_close = slice(95, None, 96)
        got = res["skew"].to_numpy()[at_close]
        want = daily.rolling(5).skew().to_numpy()
        self.assertTrue(np.allclose(got, want, equal_nan=True, rtol=1e-9, atol=1e-12), f"{got[:8]} {want[:8]}")
        self.assertTrue(bits_equal(res["cp"].to_numpy()[at_close], (daily / 100.0).cumprod()))
        self.assertTrue(bits_equal(res["hb"].to_numpy()[at_close],
                                   bars_since_extreme_reference(daily.to_numpy(), 4)))
        d = daily.to_numpy()
        self.assertTrue(bits_equal(res["vw"].to_numpy()[at_close], valuewhen_reference((d > 100.0) * 1.0, d, 1)))
        live = s.live()
        rows = [live.update(c, t) for c, t in zip(close, us)]
        self.assertTrue(bits_equal(pd.DataFrame(rows).to_numpy(), res.to_numpy()))

    def test_panels_keep_state_per_lane(self):
        rng = np.random.default_rng(3)
        rows = []
        for inst in ("A", "B", "C"):
            T = int(rng.integers(30, 60))
            for ts in times(int(rng.integers(0, 99)), T):
                rows.append((pd.Timestamp(int(ts), unit="us"), inst, float(np.round(rng.normal() * 4) / 4),
                             float(rng.normal())))
        df = pd.DataFrame(rows, columns=["t", "inst", "a", "b"]).sort_values(["t", "inst"]).set_index(["t", "inst"])

        @signal
        def s(a: Ratio, b: Ratio):
            return {"k": weir.rolling_kurt(a, 6), "cp": weir.cumprod(1.0 + b / 10.0), "m": a % 0.75,
                    "hb": weir.bars_since_lowest(b, 4), "vw": weir.valuewhen(a > 0.0, b, 1),
                    "x": as_num(weir.crossunder(a, b)), "e": as_num(weir.either(a > 0.0, b > 0.0))}
        for engine in ("python", "rust") if rust_built() else ("python",):
            panel = quiet(s.backtest, df, engine=engine)
            for inst in ("A", "B", "C"):
                one = df.xs(inst, level="inst")
                alone = s.backtest({"a": one["a"].to_numpy(), "b": one["b"].to_numpy()}, engine=engine)
                self.assertTrue(bits_equal(panel.xs(inst, level="inst").to_numpy(), alone.to_numpy()), inst)


class FrontEnd(unittest.TestCase):
    def codes(self, fn) -> list:
        try:
            Signal(fn)
        except WeirError as e:
            return e.codes
        return []

    def test_units(self):
        @signal
        def s(p: Price, v: weir.Volume, c: Bool, t: Time):
            return {"mod": p % 0.25, "rmod": 10.0 % p, "floor": weir.floor(p), "round": round(v, -2),
                    "cp": weir.cumprod(p / weir.lag(p, 1)), "skew": weir.rolling_skew(p, 5),
                    "kurt": v.rolling(5).kurt(), "hb": weir.bars_since_highest(p, 5), "vw": weir.valuewhen(c, p),
                    "vwc": weir.valuewhen(c, p > 1.0), "vwt": weir.valuewhen(c, t), "hi": weir.highest(p, 3),
                    "x": weir.crossover(p, 3.0), "e": weir.either(c, p > 1.0)}
        ty = s.output_type
        self.assertEqual((ty["mod"], ty["rmod"], ty["floor"], ty["round"]), (Price, Price, Price, weir.Volume))
        self.assertEqual((ty["cp"], ty["skew"], ty["kurt"], ty["hb"]), (Ratio, Ratio, Ratio, Ratio))
        self.assertEqual((ty["vw"], ty["vwc"], ty["vwt"], ty["hi"]), (Price, Bool, Time, Price))
        self.assertEqual((ty["x"], ty["e"]), (Bool, Bool))

    def test_ticked_prices(self):
        """A ticked remainder stays on the grid, exactly; `floor` and `round` give a plain price; `valuewhen`,
        `highest` and the crossovers keep ticks."""
        P = Price(tick="0.25")

        @signal
        def s(p: P, q: P):
            return {"m": p % q, "m1": p % 1.5, "f": weir.floor(p), "r": round(p, 1), "vw": weir.valuewhen(p > q, p),
                    "hi": weir.highest(p, 3), "hb": weir.bars_since_highest(p, 3), "x": weir.crossover(p, q)}
        ty = s.output_type
        self.assertEqual((ty["m"], ty["m1"], ty["vw"], ty["hi"]), (P, P, P, P))
        self.assertEqual((ty["f"], ty["r"], ty["hb"]), (Price, Price, Ratio))
        self.assertIn("mod", [n.op for n in s.ir.nodes])
        self.assertNotIn("t2p", [s.ir.nodes[n.args[0]].op for n in s.ir.nodes if n.op == "mod"])
        rng = np.random.default_rng(0)
        p = np.round(rng.normal(100, 5, 80) * 4) / 4
        q = np.round(rng.uniform(0.25, 4, 80) * 4) / 4
        for engine in ("python", "rust") if rust_built() else ("python",):
            res = s.backtest(p=p, q=q, engine=engine)
            self.assertTrue(bits_equal(res["m"], np.remainder(p, q)), engine)
            self.assertTrue(bits_equal(res["m1"], np.remainder(p, 1.5)), engine)
            self.assertTrue(bits_equal(res["f"], np.floor(p)), engine)

        def off_grid(p: P):
            return p % 0.3
        self.assertEqual(self.codes(off_grid), ["W0208"])

    def test_diagnostics(self):
        def mod_units(p: Price, v: weir.Volume):
            return p % v

        def mod_bool(p: Price):
            return (p > 0) % 2.0

        def mod_time(t: Time):
            return t % weir.minutes(5)

        def cumprod_price(p: Price):
            return weir.cumprod(p)

        def floor_duration(t: Time):
            return weir.floor(t - weir.lag(t, 1))

        def floor_bool(p: Price):
            return weir.floor(p > 0)

        def round_fraction(p: Price):
            return round(p, 1.5)

        def round_far(p: Price):
            return p.round(16)

        def skew_two(p: Price):
            return weir.rolling_skew(p, 2)

        def kurt_three(p: Price):
            return weir.rolling_kurt(p, 3)

        def skew_time(p: Price, t: Time):
            return weir.rolling_skew(p, "1h")

        def skew_series(p: Price):
            return weir.rolling_skew(p, p)

        def argext_zero(p: Price):
            return weir.bars_since_highest(p, 0)

        def argext_time(p: Price, t: Time):
            return weir.bars_since_lowest(p, "1h")

        def valuewhen_number_cond(p: Price):
            return weir.valuewhen(p, p)

        def valuewhen_negative(p: Price):
            return weir.valuewhen(p > 0, p, -1)

        def valuewhen_too_far(p: Price):
            return weir.valuewhen(p > 0, p, 65_536)

        def valuewhen_fraction(p: Price):
            return weir.valuewhen(p > 0, p, 0.5)

        def either_one(p: Price):
            return weir.either(p > 0)

        def either_number(p: Price):
            return weir.both(p > 0, p)

        def cross_bool(p: Price):
            return weir.crossover(p > 0, p > 1)

        def cross_units(p: Price, v: weir.Volume):
            return weir.crossunder(p, v)

        def highest_time_no_t(p: Price):
            return weir.highest(p, "5min")

        cases = {mod_units: "W0201", mod_bool: "W0302", mod_time: "W0205", cumprod_price: "W0203",
                 floor_duration: "W0205", floor_bool: "W0302", round_fraction: "W0301", round_far: "W0301",
                 skew_two: "W0301", kurt_three: "W0301", skew_time: "W0301", skew_series: "W0301",
                 argext_zero: "W0301", argext_time: "W0301", valuewhen_number_cond: "W0302",
                 valuewhen_negative: "W0301", valuewhen_fraction: "W0301", valuewhen_too_far: "W0301", either_one: "W0302",
                 either_number: "W0302", cross_bool: "W0302", cross_units: "W0202", highest_time_no_t: "W0207"}
        for fn, code in cases.items():
            self.assertEqual(self.codes(fn), [code], fn.__name__)

        def fine(p: Price, t: Time):
            return weir.highest(p, "1h") - weir.lowest(p, 20) + p % 0.5 + round(p, 2)
        self.assertEqual(self.codes(fine), [])

    def test_explain_names_the_operators(self):
        @signal
        def s(p: Price):
            return {"s": weir.rolling_skew(p, 5), "h": weir.bars_since_lowest(p, 3), "r": round(p, 2)}
        text = s.explain()
        for part in ("rolling_skew(%0, 5)", "bars_since_lowest(%0, 3)", "round(%0, 2)", "O(n) for `rolling_skew`"):
            self.assertIn(part, text)


# --- engines ---------------------------------------------------------------------------
def rust_built() -> bool:
    return weir.engine() == "rust"


class Engines(unittest.TestCase):
    @staticmethod
    def sig():
        @signal
        def s(x: Price, y: Price):
            return {"m": x % y, "k": weir.rolling_kurt(x, 4), "vw": weir.valuewhen(x > y, y)}
        return s

    def test_save_writes_ir_20(self):
        s = self.sig()
        self.assertTrue(s.saved_ir().startswith("weir-ir 20\n"))
        self.assertTrue(s.ir.to_text().startswith("weir-ir 20\n"))
        self.assertTrue(s.ir.operators_0040)

    def test_sugar_keeps_the_version(self):
        """The sugar builds existing nodes only: the program keeps IR 4 text and IR 7 saved."""
        @signal
        def s(x: Price, y: Price):
            return {"x": weir.crossover(x, y), "u": weir.crossunder(x, 1.0), "h": weir.highest(x, 3),
                    "l": weir.lowest(y, 3), "e": weir.either(x > y, y > 0.0), "b": weir.both(x > y, y > 0.0)}
        self.assertFalse(s.ir.operators_0040)
        self.assertTrue(s.ir.to_text().startswith("weir-ir 4\n"))
        self.assertTrue(s.saved_ir().startswith("weir-ir 7\n"))

        @signal
        def plain(x: Price):
            return weir.rolling_max(x, 3)

        @signal
        def alias(x: Price):
            return weir.highest(x, 3)
        self.assertEqual(plain.ir.to_text(), alias.ir.to_text())

    @unittest.skipUnless(rust_built(), "the Rust engine is not built")
    def test_auto_runs_rust_and_a_saved_program_loads(self):
        import tempfile
        from weir import engine_rust
        s = self.sig()
        rng = np.random.default_rng(0)
        x, y = np.round(rng.normal(100, 1, 60) * 4) / 4, np.round(rng.normal(100, 1, 60) * 4) / 4
        py = s.backtest(x=x, y=y, engine="python")
        for engine in (None, "auto", "rust"):
            self.assertTrue(bits_equal(s.backtest(x=x, y=y, engine=engine).to_numpy(), py.to_numpy()))
        self.assertIn("engine_rust", {k.rsplit(".", 1)[-1] for k in s._programs})
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.weir-ir")
            s.save(path)
            with open(path, encoding="utf-8") as f:
                prog = engine_rust.RustProgram(s.ir, f.read())
        self.assertTrue(bits_equal(prog.batch([x, y]), mat(s, py)))

    def test_the_largest_occurrence_runs_on_both_engines(self):
        """`valuewhen`'s occurrence is 0 to 65,535 in the front end and in both engines (the ring is reserved at
        load); Rust refuses a file asking for more, naming the occurrence."""
        @signal
        def s(x: Price):
            return weir.valuewhen(x > 0.0, x, 65_535)
        x = np.arange(1.0, 65_540.0)
        engines = ("python", "rust") if rust_built() else ("python",)
        for engine in engines:
            out = np.asarray(s.backtest(x=x, engine=engine))
            self.assertTrue(np.isnan(out[:65_535]).all() and out[65_535] == 1.0 and out[-1] == 4.0, engine)
        if rust_built():
            from weir import engine_rust
            text = s.saved_ir().replace("1 65535.0\n", "1 65536.0\n")
            with self.assertRaises(Exception) as e:
                engine_rust.RustProgram(s.ir, text)
            self.assertIn("invalid occurrence 65536", str(e.exception))

    @unittest.skipUnless(rust_built(), "the Rust engine is not built")
    def test_older_versions_refuse_the_new_ops(self):
        from weir import engine_rust
        s = self.sig()
        text = s.saved_ir().replace("weir-ir 20", "weir-ir 16", 1)
        with self.assertRaises(Exception) as e:
            engine_rust.RustProgram(s.ir, text)
        self.assertIn("needs IR 20", str(e.exception))

    def test_strategies_run_on_both_engines(self):
        @weir.strategy(size=weir.units(1))
        def s(open: Price, high: Price, low: Price, close: Price) -> weir.Orders:
            fast, slow = weir.rolling_mean(close, 5), weir.rolling_mean(close, 20)
            return weir.Orders(entry=weir.where(weir.crossover(fast, slow), 1.0, 0.0),
                               exit=weir.either(weir.crossunder(fast, slow), weir.bars_since_highest(close, 10) > 5))
        rng = np.random.default_rng(0)
        c = 100 + np.cumsum(rng.normal(0, 1, 300))
        df = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c})
        py = s.backtest(df, engine="python")
        self.assertGreater(len(py.trades), 0)
        if rust_built():
            rs = s.backtest(df, engine="rust")
            self.assertTrue(bits_equal(py.bars.to_numpy(dtype=np.float64), rs.bars.to_numpy(dtype=np.float64)))
        self.assertTrue(s.saved_ir().startswith("weir-ir 20\n"))


def check_rust_equals_python(n=N_PROGRAMS):
    for seed in range(n):
        sig, cols = random_program(seed), random_columns(seed)
        py = mat(sig, quiet(sig.backtest, cols, engine="python"))
        rs = mat(sig, quiet(sig.backtest, cols, engine="rust"))
        check(bits_equal(py, rs), f"{sig.name}: Rust != Python\n{sig.explain()}")
        if seed % 4 == 0 and len(cols["a"]):
            live = mat(sig, quiet(sig.live(engine="rust").warmup, **cols))
            check(bits_equal(py, live), f"{sig.name}: Rust live != Python backtest")


def check_snapshots_across_engines(n=N_PROGRAMS // 4):
    for seed in range(n):
        sig = random_program(seed)
        cols = random_columns(seed + 11_000, T=int(np.random.default_rng(seed).choice([1, 40, 130])))
        T = len(cols["a"])
        rng = np.random.default_rng(seed)
        for src, dst in (("python", "rust"), ("rust", "python")):
            for k in sorted({0, T, *(int(v) for v in rng.integers(0, T + 1, 2))}):
                full = sig.live(engine=src)
                out = mat(sig, quiet(full.warmup, **cols))
                part = sig.live(engine=src)
                if k:
                    quiet(part.warmup, **{c: v[:k] for c, v in cols.items()})
                data = part.state_bytes()
                other = weir.load_state(sig, data, engine=dst)
                check(other.state_bytes() == data, f"{sig.name}: {src} -> {dst} at {k}: the bytes differ")
                if k < T:
                    rest = mat(sig, quiet(other.warmup, **{c: v[k:] for c, v in cols.items()}))
                    check(bits_equal(out[:, k:], rest), f"{sig.name}: {src} -> {dst} at {k}: outputs differ")
                check(other.state_bytes() == full.state_bytes(), f"{sig.name}: {src} -> {dst} at {k}: final bytes")


@unittest.skipUnless(rust_built(), "the Rust engine is not built")
class RustEqualsPython(unittest.TestCase):
    def test_random_programs(self):
        check_rust_equals_python()

    def test_snapshots_restore_in_the_other_engine(self):
        check_snapshots_across_engines()


@unittest.skipUnless(rust_built(), "the Rust engine is not built")
class OraclesRust(Oracles):
    """Every oracle, on the Rust engine."""

    def setUp(self):
        global ENGINE
        ENGINE = "rust"
        super().setUp()

    def tearDown(self):
        global ENGINE
        ENGINE = "python"


@unittest.skipUnless(rust_built(), "the Rust engine is not built")
class HandCasesRust(HandCases):
    """Every hand case, on the Rust engine."""

    def setUp(self):
        global ENGINE
        ENGINE = "rust"

    tearDown = OraclesRust.tearDown


@unittest.skipUnless(rust_built(), "the Rust engine is not built")
class GuaranteesRust(unittest.TestCase):
    """Backtest == live, no lookahead and snapshot splits, on the Rust engine."""

    setUp, tearDown = HandCasesRust.setUp, OraclesRust.tearDown

    def test_backtest_equals_live(self):
        check_batch_equals_live()

    def test_no_lookahead(self):
        check_no_lookahead()

    def test_snapshot_split_points(self):
        check_snapshot_splits()


class Goldens(unittest.TestCase):
    """``tests/golden/v20_operators*`` (IR 20) were written once from ``operators_golden_program`` by the Python
    engine: its program and data still match them. (``cargo test`` checks that Rust reproduces them.)"""

    @staticmethod
    def lines(name):
        with open(os.path.join(os.path.dirname(__file__), "golden", name), encoding="utf-8") as f:
            return [ln for ln in f if not ln.startswith("#")]

    @staticmethod
    def unhex(v):
        return np.uint64(int(v, 16)).view(np.float64)

    def test_the_files_describe_the_program(self):
        import operators_golden_program as g
        strip = lambda text: [ln for ln in text.splitlines() if not ln.startswith(("#", "writer "))]  # noqa: E731
        with open(os.path.join(os.path.dirname(__file__), "golden", "v20_operators.weir-ir"), encoding="utf-8") as f:
            self.assertEqual(strip(f.read()), strip(g.v20_operators.saved_ir()))
        self.assertTrue(g.v20_operators.saved_ir().startswith("weir-ir 20\n"))
        ops = {n.op for n in g.v20_operators.ir.walk()}
        self.assertTrue(set(NEW_OPS) <= ops, set(NEW_OPS) - ops)

    def test_one_instrument(self):
        import operators_golden_program as g
        cols = g.engine_columns(g.data())
        out = np.asarray(quiet(g.v20_operators._program(None).batch, cols))
        golden = self.lines("v20_operators.golden")
        self.assertEqual(len(golden), g.ROWS)
        for i, line in enumerate(golden):
            ins, outs = line.split("->")
            self.assertTrue(bits_equal([self.unhex(v) for v in ins.split()], [c[i] for c in cols]), i)
            self.assertTrue(bits_equal([self.unhex(v) for v in outs.split()], out[:, i]), i)

    def test_panel(self):
        import operators_golden_program as g
        pcols, presence = g.panel()
        grids = [c.reshape(g.LANES, g.PANEL_ROWS).T.copy() for c in pcols]
        cube = np.asarray(quiet(g.v20_operators._program(None).batch_panel, grids,
                                presence.reshape(g.LANES, g.PANEL_ROWS).T.copy()))
        golden = self.lines("v20_operators.panel-golden")
        self.assertEqual(golden[0].split(), ["lanes", str(g.LANES), "rows", str(g.PANEL_ROWS)])
        self.assertEqual(len(golden) - 1, int(presence.sum()))
        for line in golden[1:]:
            at, rest = line.split(":")
            r, lane = map(int, at.split())
            ins, outs = rest.split("->")
            self.assertTrue(bits_equal([self.unhex(x) for x in ins.split()], [c[r, lane] for c in grids]))
            self.assertTrue(bits_equal([self.unhex(x) for x in outs.split()], cube[:, r, lane]))


class Compatibility(unittest.TestCase):
    """IR 20 leaves every older program as it was (0006 D2): its version, its saved text, its IR text, its
    fingerprint and its outputs on both engines, as recorded on main before LUC-116 (`tests/operators_compat.py`,
    `tests/fixtures/operators_compat.json`)."""

    def test_older_programs_are_unchanged(self):
        import json
        import operators_compat
        with open(os.path.join(os.path.dirname(__file__), "fixtures", "operators_compat.json"), encoding="utf-8") as f:
            want = json.load(f)
        got = operators_compat.digests()
        self.assertEqual(set(got), set(want))
        for name, d in got.items():
            for key, value in d.items():
                if key in want[name]:
                    self.assertEqual(value, want[name][key], f"{name}: {key}")
            self.assertEqual(set(want[name]) - set(d), set(), name)


if __name__ == "__main__":
    unittest.main()
