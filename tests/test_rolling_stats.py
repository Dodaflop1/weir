"""Design 0019, phases 1 and 2: rolling order statistics, co-moments and regression,
``rolling_meandev`` and ``rolling_weighted``, in the Python reference engine
and (phase 2) in the Rust engine.

- **Oracles** (§6.1): pandas for order statistics, bit for bit with -0.0 and
  +0.0 compared as equal, count and time windows; exact decimal arithmetic for
  the nearest rank on every ``q`` with two decimals and ``k`` from 1 to 1,000;
  a brute-force re-sort of every window for the sign of a selected zero (D2's
  total order); exact rational arithmetic for co-moments and regression (to
  1e-12), pandas (to its own drift) and ``numpy.polyfit``; numpy per window and
  ``np.convolve`` for ``rolling_meandev`` and ``rolling_weighted``.
- **Hand cases**, worked out on paper: ties, even windows, ``q = 0`` and ``1``,
  infinities, constant windows, a NaN entering and leaving, the first tick on
  which a time window holds two pairs, the nearest rank's snap.
- **Accuracy:** correlation and regression on prices near 1e6 with noise of
  1e-3, over 200k ticks, against exact arithmetic.
- **Guarantees**, on random programs built from the new operators (and the old
  ones, in scan bodies, on a timeframe): backtest == live through ``update``
  and ``warmup``, no lookahead (future noise, prefix equality), snapshots split
  at random ticks and restored, panels lane by lane.
- **Front end:** units, ticks, every diagnostic of §3.8, the pandas-style
  methods.
- **Phase 2** (the Rust kernels, IR 14): ``engine="auto"`` picks Rust and
  ``save()`` writes IR 14; Rust == Python bit for bit on random programs, on
  panels (and each lane alone), on a timeframe (``on=``), with snapshots taken
  in one engine at random ticks and restored in the other; every oracle, hand
  case and guarantee above on the Rust engine; the IR 14 golden still describes
  its program; a snapshot phase 1's Python engine wrote restores in both
  engines; and older programs keep their version, texts, fingerprint and
  outputs (``tests/rolling_compat.py``).
- **Planted bugs** (§6.4, Python's): each caught by the check named in the design.

pandas turns infinities into NaN before every rolling operation, so its
order statistics are NaN wherever an infinity is in the window. Design 0019
keeps infinities as values (D7, as ``rolling_min`` / ``rolling_max`` do), so
the pandas comparisons use finite data and the hand cases cover infinities.
"""

import math
import os
import random
import sys
import unittest
import warnings
from decimal import ROUND_CEILING, Decimal
from fractions import Fraction
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import weir  # noqa: E402
from weir import Duration, Price, Ratio, Time, WeirError, engine_py, signal  # noqa: E402
from weir import snapshot as snap  # noqa: E402
from weir.compiler import Signal  # noqa: E402
from weir.diagnostics import WeirWarning  # noqa: E402

E = engine_py
# The engine the oracles, hand cases and guarantees run on: Python, and Rust in their `...Rust` subclasses
# (design 0019, phase 2). The planted bugs patch the Python engine, so they run on it.
ENGINE = "python"
N_PROGRAMS = int(os.environ.get("WEIR_PROPTEST_N", "300"))
NAN = float("nan")
T0 = 1_700_000_000_000_000  # a timestamp in us
SEC = 1_000_000


# --- helpers ------------------------------------------------------------------------
def bits_equal(a, b) -> bool:
    """Bit for bit, every NaN equal."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and bool(np.all((np.isnan(a) & np.isnan(b)) | (a.view(np.int64) == b.view(np.int64))))


def zeros_equal(a, b) -> bool:
    """Exactly equal, -0.0 and +0.0 equal (pandas leaves the sign of a zero undefined, D3), every NaN equal."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and bool(np.all((np.isnan(a) & np.isnan(b)) | (a == b)))


def first_difference(a, b, eq=zeros_equal) -> str:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    for i, (u, v) in enumerate(zip(a, b)):
        if not eq(np.array([u]), np.array([v])):
            return f"row {i}: {u!r} != {v!r}"
    return "shapes differ"


def outputs(res) -> dict:
    """A backtest's outputs by name (one output: under "out")."""
    if isinstance(res, pd.DataFrame):
        return {c: res[c].to_numpy() for c in res.columns}
    return {"out": np.asarray(res, dtype=np.float64)}


def make_signal(build, timed=False, name="s"):
    """A signal of inputs x, y (ratios) and, with ``timed``, t, returning ``build(x, y[, t])``."""
    if timed:
        def prog(x: Ratio, y: Ratio, t: Time):
            return build(x, y, t)
    else:
        def prog(x: Ratio, y: Ratio):
            return build(x, y)
    return Signal(prog, name=name)


def backtest(sig, x, y, t=None) -> dict:
    cols = {"x": x, "y": y}
    if t is not None:
        cols["t"] = t
    return outputs(sig.backtest(cols, engine=ENGINE))


def grid_data(seed, T, nan_rate=0.05, grid=0.25, spread=2.0):
    """Values on a coarse grid (many ties, runs, -0.0 and +0.0) with NaNs."""
    rng = np.random.default_rng(seed)
    x = np.round(rng.normal(0.0, spread, T) / grid) * grid
    x[rng.random(T) < 0.05] = 0.0
    x[rng.random(T) < 0.05] = -0.0
    for _ in range(T // 40):  # runs of equal values
        i = int(rng.integers(0, max(T - 6, 1)))
        x[i:i + int(rng.integers(2, 6))] = x[i]
    x[rng.random(T) < nan_rate] = np.nan
    return x


def times(seed, T, gaps=(1, 2, 3, 7)):
    rng = np.random.default_rng(seed)
    return (T0 + np.cumsum(rng.choice(gaps, T)) * SEC).astype(np.float64)


def time_series(x, t) -> pd.Series:
    return pd.Series(x, index=pd.to_datetime(np.asarray(t, dtype=np.int64), unit="us"))


def check(ok, message="") -> None:
    if not ok:
        raise AssertionError(message)


# --- oracles: order statistics --------------------------------------------------------
PANDAS_MODES = ("linear", "lower", "higher", "nearest", "midpoint")
QS = (0.0, 0.07, 0.19, 0.25, 0.5, 0.9, 1.0)


def order_signal(n, timed):
    """Every order statistic over window ``n``: the median, each q x mode, each rank variant."""
    def build(x, y, t=None):
        kw = {"t": t} if timed else {}
        out = {"median": weir.rolling_median(x, n, **kw)}
        for j, q in enumerate(QS):
            for mode in PANDAS_MODES + ("nearest_rank",):
                out[f"q{j}_{mode}"] = weir.rolling_quantile(x, n, q, interpolation=mode, **kw)
        for method in ("average", "min", "max"):
            for asc in (True, False):
                for pct in (False, True):
                    out[f"rank_{method}_{asc}_{pct}"] = weir.rolling_rank(x, n, method=method, ascending=asc,
                                                                          pct=pct, **kw)
        return out
    return make_signal(build, timed, name=f"order_{n}")


def pandas_orders(x, n, t=None) -> dict:
    s = pd.Series(x) if t is None else time_series(x, t)
    r = s.rolling(n)
    out = {"median": r.median().to_numpy()}
    for j, q in enumerate(QS):
        for mode in PANDAS_MODES:
            out[f"q{j}_{mode}"] = r.quantile(q, interpolation=mode).to_numpy()
    for method in ("average", "min", "max"):
        for asc in (True, False):
            for pct in (False, True):
                out[f"rank_{method}_{asc}_{pct}"] = r.rank(method=method, ascending=asc, pct=pct).to_numpy()
    return out


def fused_multiply_add(a, b, c) -> float:
    """``a * b + c`` rounded once, as a fused multiply-add: exact rationals, then CPython's correctly
    rounded ``float(Fraction)``, so it needs no ``math.fma`` (Python 3.13+) and matches it bit for bit."""
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)):
        return a * b + c  # an infinity or NaN: the same either way
    out = float(Fraction(a) * Fraction(b) + Fraction(c))
    if hasattr(math, "fma"):
        assert out == math.fma(a, b, c) or (out == 0.0 and math.fma(a, b, c) == 0.0)
    return out


def linear_reference(x, n, q, t=None) -> tuple:
    """The `linear` quantile of every window, re-sorted from scratch: ``(unfused, fused)``.

    pandas computes it as ``lo + (hi - lo) * f``. Where its C compiler contracts that into a fused
    multiply-add (CI's aarch64 wheels, Linux and macOS), pandas' value is ``fma(hi - lo, f, lo)``,
    rounded once instead of twice. The two differ by rounding, and by more than one ulp of the result
    where the subtraction cancels (``lo < 0 < result``: the product's error is relative to ``|lo|``;
    4 ulps on CI's macOS row). Weir never fuses, on any platform, and phase 2's Rust mustn't either
    (design 0019, §11). So `linear` is checked bit for bit against the unfused value here, and pandas
    may differ from it only where pandas equals the fused value exactly."""
    T = len(x)
    us = None if t is None else float(pd.Timedelta(n) / pd.Timedelta(microseconds=1))
    unfused, fused = np.full(T, NAN), np.full(T, NAN)
    for i in range(T):
        if us is None:
            w = x[max(0, i - n + 1):i + 1]
            if len(w) < n or np.isnan(w).any():
                continue
        else:
            w = x[(t > t[i] - us) & (t <= t[i])]
            w = w[~np.isnan(w)]
            if not len(w):
                continue
        s = sorted((float(v) for v in w), key=lambda v: (v, math.copysign(1.0, v)))
        k = len(s)
        f = q * (k - 1)
        j = int(f)
        if k == 1 or j == f:
            unfused[i] = fused[i] = s[0] if k == 1 else s[j]
            continue
        lo, hi = s[j], s[j + 1]
        unfused[i] = lo + (hi - lo) * (f - j)
        fused[i] = fused_multiply_add(hi - lo, f - j, lo)
    return unfused, fused


def check_against_pandas(got, want, x, n, t=None, label=""):
    """Every output bit for bit against pandas up to the sign of a zero, except `linear` (see
    `linear_reference`): bit for bit against the unfused reference, and pandas equal to it or exactly
    to the fused value, with no bound in ulps."""
    for key, w in want.items():
        g = got[key]
        if not key.endswith("_linear"):
            check(zeros_equal(g, w), f"{label} {key}: {first_difference(g, w)}")
            continue
        unfused, fused = linear_reference(x, n, QS[int(key[1:key.index("_")])], t)
        check(bits_equal(g, unfused), f"{label} {key} (unfused reference): {first_difference(g, unfused, bits_equal)}")
        w = np.asarray(w, dtype=np.float64)
        same = (np.isnan(g) & np.isnan(w)) | (g == w)
        fma = w == fused
        check(bool(np.all(same | fma)), f"{label} {key}: pandas is neither Weir's value nor the fused one: "
                                         f"{first_difference(g, w)}")


def check_order_oracle(seed=0, T=300, windows=(1, 2, 3, 4, 7, 12), time_windows=("1s", "5s", "20s")):
    """Every order statistic equals pandas', bit for bit up to the sign of a zero (`linear`: see
    `linear_reference`), count and time windows."""
    x = grid_data(seed, T)
    t = times(seed, T)
    y = np.zeros(T)
    for n in windows:
        got, want = backtest(order_signal(n, False), x, y), pandas_orders(x, n)
        check_against_pandas(got, want, x, n, label=f"n={n}")
    for w in time_windows:
        got, want = backtest(order_signal(w, True), x, y, t), pandas_orders(x, w, t)
        check_against_pandas(got, want, x, w, t, label=f"w={w}")


def brute_force_orders(x, n, q, interp):
    """Each full NaN-free window re-sorted from scratch in total order, then the selection: the sign of a
    selected zero follows D2 exactly (pandas leaves it undefined)."""
    out = []
    for i in range(len(x)):
        w = x[max(0, i - n + 1):i + 1]
        if len(w) < n or np.isnan(w).any():
            out.append(NAN)
            continue
        s = sorted((float(v) for v in w), key=lambda v: (v, math.copysign(1.0, v)))
        out.append(E.quantile_of(s, q, interp))
    return np.array(out)


def check_zero_signs(seed=0, T=400):
    """D2's total order decides which zero a selection returns: -0.0 sorts before +0.0."""
    rng = np.random.default_rng(seed)
    x = rng.choice([0.0, -0.0, 1.0, -1.0], T)
    x[rng.random(T) < 0.02] = np.nan
    cases = {f"{m}{j}": (m, q) for m in ("lower", "higher", "nearest_rank") for j, q in enumerate((0.0, 0.3, 0.5, 1.0))}
    for n in (2, 3, 4, 6):
        sig = make_signal(lambda a, b: {key: weir.rolling_quantile(a, n, q, interpolation=m)
                                        for key, (m, q) in cases.items()})
        got = backtest(sig, x, np.zeros(T))
        for key, (mode, q) in cases.items():
            want = brute_force_orders(x, n, q, E_MODES.index(mode))
            check(bits_equal(got[key], want), f"n={n} {key}: {first_difference(got[key], want, bits_equal)}")


def nearest_rank_index(q, k) -> int:
    """Hyndman-Fan type 1 on the decimal ``q`` the user wrote, exactly."""
    rank = int((Decimal(repr(q)) * k).to_integral_value(rounding=ROUND_CEILING))
    return max(rank, 1) - 1


def check_nearest_rank_exhaustive(kmax=1000):
    """The snap of D3: every q with two decimals and every k from 1 to ``kmax``."""
    qs = [round(j / 100, 2) for j in range(101)]
    for k in range(1, kmax + 1):
        s = [float(i) for i in range(k)]
        for q in qs:
            got = int(E.quantile_of(s, q, E.INTERP_NEAREST_RANK))
            check(got == nearest_rank_index(q, k), f"q={q} k={k}: index {got}, want {nearest_rank_index(q, k)}")


# --- oracles: co-moments and regression -------------------------------------------------
def exact_co(xs, ys) -> dict:
    """Every output of design 0019, §3.2 in exact rationals, at the window's last pair (x, y)."""
    X, Y = [Fraction(v) for v in xs], [Fraction(v) for v in ys]
    k = len(X)
    mx, my = sum(X) / k, sum(Y) / k
    cxx = sum((a - mx) ** 2 for a in X)
    cyy = sum((b - my) ** 2 for b in Y)
    cxy = sum((a - mx) * (b - my) for a, b in zip(X, Y))
    out = {"cov": cxy / (k - 1)}
    out["corr"] = None if cxx == 0 or cyy == 0 else float(cxy) / math.sqrt(float(cxx) * float(cyy))
    out["r2"] = None if cxx == 0 or cyy == 0 else cxy * cxy / (cxx * cyy)
    if cxx == 0:
        out.update(slope=None, intercept=None, fitted=None, residual=None)
        return out
    slope = cxy / cxx
    fitted = my + slope * (X[-1] - mx)
    out.update(slope=slope, intercept=my - slope * mx, fitted=fitted, residual=Y[-1] - fitted)
    return out


def close(got, want, scale, tol=1e-12) -> bool:
    """Within ``tol`` of ``want``, relative to ``max(|want|, scale)``."""
    if want is None:
        return math.isnan(got)
    want = float(want)
    return abs(got - want) <= tol * max(abs(want), scale)


def co_signal(n, has_x, timed):
    def build(x, y, t=None):
        kw = {"t": t} if timed else {}
        reg = weir.rolling_regression(y, n, x=x if has_x else None, **kw)
        out = dict(zip(("slope", "intercept", "fitted", "residual", "r2"), reg))
        if has_x:
            out["cov"] = weir.rolling_cov(x, y, n, **kw)
            out["corr"] = weir.rolling_corr(x, y, n, **kw)
        return out
    return make_signal(build, timed, name=f"co_{n}")


def check_co_exact(seed=0, T=240, tol=1e-12):
    """Co-moments and the regression against exact rationals, on sampled windows, count and time windows,
    with and without ``x=``; incomplete pairs (either side NaN) in the data."""
    rng = np.random.default_rng(seed)
    x = rng.normal(5.0, 2.0, T)
    y = 0.7 * x + rng.normal(0.0, 1.0, T)
    x[rng.random(T) < 0.04] = np.nan
    y[rng.random(T) < 0.04] = np.nan
    t = times(seed, T)
    for n in (2, 3, 8, 30):
        for has_x in (True, False):
            got = backtest(co_signal(n, has_x, False), x, y)
            for i in range(n - 1, T, 7):
                xs = x[i - n + 1:i + 1] if has_x else np.arange(i - n + 1, i + 1, dtype=np.float64)
                ys = y[i - n + 1:i + 1]
                if np.isnan(xs).any() or np.isnan(ys).any():
                    check(all(math.isnan(v[i]) for v in got.values()), f"n={n} row {i}: an incomplete pair")
                    continue
                _check_co_window(got, i, xs, ys, tol, f"n={n} has_x={has_x}")
    for w in ("4s", "15s"):
        us = float(pd.Timedelta(w) / pd.Timedelta(microseconds=1))
        for has_x in (True, False):
            got = backtest(co_signal(w, has_x, True), x, y, t)
            for i in range(0, T, 5):
                inside = (t > t[i] - us) & (t <= t[i])
                xs_all = x if has_x else t
                keep = inside & ~np.isnan(y) & ~np.isnan(xs_all)
                if keep.sum() < 2:
                    check(all(math.isnan(v[i]) for v in got.values()), f"w={w} row {i}: fewer than 2 pairs")
                    continue
                cur_x = xs_all[i]
                xs, ys = list(xs_all[keep]), list(y[keep])
                if not keep[i]:  # the current pair is incomplete: the fit is still at the current x
                    _check_co_window(got, i, xs, ys, tol, f"w={w} has_x={has_x}", at=(cur_x, y[i]))
                else:
                    _check_co_window(got, i, xs, ys, tol, f"w={w} has_x={has_x}")


def _check_co_window(got, i, xs, ys, tol, label, at=None):
    e = exact_co(xs, ys)
    if at is not None and e["slope"] is not None:  # fitted and residual at the current (x, y)
        fx = Fraction(sum(Fraction(v) for v in ys)) / len(ys) + e["slope"] * (
            Fraction(at[0]) - sum(Fraction(v) for v in xs) / len(xs)) if not math.isnan(at[0]) else None
        e["fitted"] = fx
        e["residual"] = None if fx is None or math.isnan(at[1]) else Fraction(at[1]) - fx
    sx = max(abs(float(v)) for v in xs) or 1.0
    sy = max(abs(float(v)) for v in ys) or 1.0
    spread_x = max(float(np.ptp(np.asarray(xs, dtype=np.float64))), 1e-300)
    scales = {"cov": float(np.std(xs) * np.std(ys)) or 1.0, "corr": 1.0, "r2": 1.0,
              "slope": sy / spread_x, "fitted": sy, "residual": sy,
              "intercept": sy + (abs(float(e["slope"])) * sx if e["slope"] is not None else 0.0)}
    has_x = "cov" in got
    for key, v in got.items():
        want = e[key] if has_x or key != "intercept" else e["fitted"]  # without x=, x = 0 is now
        check(close(v[i], want, scales[key], tol), f"{label} row {i} {key}: {v[i]!r}, exact {float(want or NAN)!r}")


def check_co_pandas_and_polyfit(seed=0, T=300):
    """Against pandas' `rolling().cov/corr` (to its own drift) and `numpy.polyfit` per window."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, T)
    y = 2.0 * x + rng.normal(0.0, 1.0, T)
    x[rng.random(T) < 0.03] = np.nan
    y[rng.random(T) < 0.03] = np.nan
    t = times(seed, T)
    for n in (2, 5, 20):
        got = backtest(co_signal(n, True, False), x, y)
        X, Y = pd.Series(x), pd.Series(y)
        check(np.allclose(got["cov"], X.rolling(n).cov(Y), rtol=1e-8, atol=1e-10, equal_nan=True), f"cov n={n}")
        check(np.allclose(got["corr"], X.rolling(n).corr(Y), rtol=1e-8, atol=1e-8, equal_nan=True), f"corr n={n}")
        for i in range(n - 1, T, 11):
            xs, ys = x[i - n + 1:i + 1], y[i - n + 1:i + 1]
            if np.isnan(xs).any() or np.isnan(ys).any():
                continue
            slope, intercept = np.polyfit(xs, ys, 1)
            check(abs(got["slope"][i] - slope) <= 1e-9 * max(1.0, abs(slope)), f"slope n={n} row {i}")
            check(abs(got["intercept"][i] - intercept) <= 1e-9 * max(1.0, abs(intercept)), f"intercept n={n} row {i}")
    got = backtest(co_signal("5s", True, True), x, y, t)
    X, Y = time_series(x, t), time_series(y, t)
    check(np.allclose(got["cov"], X.rolling("5s").cov(Y).to_numpy(), rtol=1e-8, atol=1e-10, equal_nan=True), "cov 5s")
    check(np.allclose(got["corr"], X.rolling("5s").corr(Y).to_numpy(), rtol=1e-8, atol=1e-8, equal_nan=True),
          "corr 5s")


def accuracy_data(T=200_000, seed=1):
    """Prices near 1e6 drifting by 100 with noise of 1e-3: the companion of the README's `rolling_std` test."""
    rng = np.random.default_rng(seed)
    walk = 1e6 + np.cumsum(rng.normal(0.0, 1e-3, T)) + np.linspace(0.0, 100.0, T)
    return walk + rng.normal(0.0, 1e-3, T), 0.5 * walk + rng.normal(0.0, 1e-3, T)


def check_accuracy(T=200_000, n=20, tol=1e-12, samples=300):
    """`rolling_corr` and `rolling_regression` on prices against exact arithmetic, over T ticks."""
    x, y = accuracy_data(T)
    sig = make_signal(lambda a, b: {"corr": weir.rolling_corr(a, b, n),
                                    **dict(zip(("slope", "intercept", "fitted", "residual", "r2"),
                                               weir.rolling_regression(b, n, x=a)))})
    got = backtest(sig, x, y)
    worst = 0.0
    for i in list(range(n - 1, T, max(1, T // samples))) + [T - 1]:
        xs, ys = x[i - n + 1:i + 1], y[i - n + 1:i + 1]
        e = exact_co(xs, ys)
        for key in ("corr", "slope", "r2", "fitted"):
            want = float(e[key])
            worst = max(worst, abs(got[key][i] - want) / abs(want))
    check(worst <= tol, f"relative error {worst:.3g} against exact arithmetic")
    return worst


# --- oracles: rolling_meandev and rolling_weighted --------------------------------------
def check_meandev_weighted(seed=0, T=300):
    rng = np.random.default_rng(seed)
    x = rng.normal(100.0, 5.0, T)
    x[rng.random(T) < 0.03] = np.nan
    weights = [[1.0], [0.25, 0.75], [1 / 6, 2 / 6, 3 / 6], list(rng.normal(0.0, 1.0, 9))]
    sig = make_signal(lambda a, b: {**{f"dev{n}": weir.rolling_meandev(a, n) for n in (1, 2, 5, 20)},
                                    **{f"w{j}": weir.rolling_weighted(a, w) for j, w in enumerate(weights)}})
    got = backtest(sig, x, np.zeros(T))
    for n in (1, 2, 5, 20):
        want = np.full(T, NAN)
        for i in range(n - 1, T):
            win = x[i - n + 1:i + 1]
            if not np.isnan(win).any():
                want[i] = np.mean(np.abs(win - np.mean(win)))
        check(np.allclose(got[f"dev{n}"], want, rtol=1e-12, atol=1e-12, equal_nan=True), f"meandev {n}")
    for j, w in enumerate(weights):
        n = len(w)
        conv = np.convolve(np.nan_to_num(x, nan=0.0), np.asarray(w)[::-1], "valid")
        want = np.full(T, NAN)
        for i in range(n - 1, T):
            win = x[i - n + 1:i + 1]
            if not np.isnan(win).any():
                want[i] = float(np.dot(w, win))
                check(abs(conv[i - n + 1] - want[i]) <= 1e-9 * max(1.0, abs(want[i])), "np.convolve agrees")
        check(np.allclose(got[f"w{j}"], want, rtol=1e-12, atol=1e-10, equal_nan=True), f"weighted {j}")


# --- random programs ------------------------------------------------------------------------
WINDOWS = ["1s", "4s", "10s", "30s"]


def gen_new(rng, x, y, t):
    """One operator of design 0019 over x (and y), count or time window."""
    timed = rng.random() < 0.35
    n = rng.choice(WINDOWS) if timed else rng.randint(1, 9)
    m = n if timed else max(2, n)
    kw = {"t": t} if timed else {}
    k = rng.randrange(9)
    if k == 0:
        return weir.rolling_median(x, n, **kw)
    if k == 1:
        return weir.rolling_quantile(x, n, rng.choice([0.0, 0.07, 0.3, 0.5, 0.95, 1.0]),
                                     interpolation=rng.choice(E_MODES), **kw)
    if k == 2:
        return weir.rolling_rank(x, n, method=rng.choice(["average", "min", "max"]),
                                 ascending=rng.random() < 0.5, pct=rng.random() < 0.5, **kw)
    if k == 3:
        return weir.rolling_cov(x, y, m, **kw)
    if k == 4:
        return weir.rolling_corr(x, y, m, **kw)
    if k in (5, 6):
        reg = weir.rolling_regression(y, m, x=x if rng.random() < 0.5 else None, **kw)
        part = reg[rng.randrange(5)]
        return part if part.ty == Ratio else part * weir.seconds(1)  # a slope per us on a time window
    if k == 7:
        return weir.rolling_meandev(x, rng.randint(1, 9))
    return weir.rolling_weighted(x, [rng.choice([0.5, -1.0, 2.0, 0.25]) for _ in range(rng.randint(1, 7))])


E_MODES = ["linear", "lower", "higher", "nearest", "midpoint", "nearest_rank"]


def gen(rng, leaves, d, t):
    if d <= 0 or rng.random() < 0.1:
        return rng.choice(leaves)
    sub = lambda: gen(rng, leaves, d - 1, t)  # noqa: E731
    k = rng.randrange(10)
    if k <= 4:
        out = gen_new(rng, sub(), sub(), t)
        return out if out.ty == Ratio else weir.where(weir.isnan(out), -1.0, 1.0)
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
    return Signal(prog, name=f"rolling_0019_{seed}")


def random_columns(seed, T=None):
    rng = np.random.default_rng(seed)
    if T is None:
        T = int(rng.choice([0, 1, 5, 40, 120, 250]))
    cols = []
    for _ in range(2):
        c = np.round(rng.normal(0.0, 2.0, T) * 4) / 4  # ties
        c[rng.random(T) < 0.05] = np.nan
        if T and rng.random() < 0.3:
            c[rng.integers(0, T)] = rng.choice([np.inf, -np.inf, -0.0])
        cols.append(c)
    return {"a": cols[0], "b": cols[1], "t": times(seed, T)}


def mat(sig, res) -> np.ndarray:
    if isinstance(res, pd.DataFrame):
        return res.to_numpy().T
    return np.asarray(res, dtype=np.float64).reshape(1, -1)


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return fn(*args, **kwargs)


def check_batch_equals_live(n=N_PROGRAMS // 3):
    for seed in range(n):
        sig, cols = random_program(seed), random_columns(seed)
        hist = mat(sig, quiet(sig.backtest, cols, engine=ENGINE))
        live = sig.live(engine=ENGINE)
        rows = [live.update(a, b, t) for a, b, t in zip(cols["a"], cols["b"], cols["t"])]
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


# --- the class of tests -------------------------------------------------------------------
class Oracles(unittest.TestCase):
    def test_order_statistics_equal_pandas(self):
        for seed in range(3):
            check_order_oracle(seed)

    def test_order_statistics_with_few_ties(self):
        rng = np.random.default_rng(9)
        x = rng.normal(0, 1, 200)
        x[rng.random(200) < 0.05] = np.nan
        for n in (2, 5, 10):
            got, want = backtest(order_signal(n, False), x, np.zeros(200)), pandas_orders(x, n)
            check_against_pandas(got, want, x, n, label=f"n={n}")

    def test_pandas_may_fuse_the_linear_quantile(self):
        """The comparison accepts pandas' fused result (aarch64 wheels), however many ulps away, and only
        that: a value one ulp off that isn't the fused one still fails."""
        x = grid_data(0, 300)
        got, want = backtest(order_signal(2, False), x, np.zeros(300)), pandas_orders(x, 2)
        unfused, fused = linear_reference(x, 2, QS[1])
        self.assertEqual((unfused[12], fused[12]), (-4.4175, -4.4174999999999995))  # CI's Linux row: 1 ulp
        u2, f2 = linear_reference(x, 2, QS[2])
        self.assertEqual((u2[2], f2[2]), (0.03500000000000003, 0.035))  # CI's macOS row: 4 ulps (cancellation)
        check_against_pandas(got, dict(want, q2_linear=f2), x, 2)
        fused_pandas = dict(want, q1_linear=fused)
        check_against_pandas(got, fused_pandas, x, 2)
        off = np.array(unfused)
        row = int(np.flatnonzero(~np.isnan(off) & (off == fused))[0])  # a row where fusing changes nothing
        off[row] = np.nextafter(off[row], np.inf)
        with self.assertRaises(AssertionError):
            check_against_pandas(got, dict(want, q1_linear=off), x, 2)

    def test_order_statistics_equal_polars(self):
        """Polars as a second oracle, its arguments explicit: the median, the rank and four quantile modes.
        Its `nearest` rounds an index that falls exactly halfway differently from pandas' (to even), so it
        isn't compared."""
        try:
            import polars as pl
        except ImportError:
            self.skipTest("polars is not installed")
        x = grid_data(4, 300)
        s = pl.Series(x).fill_nan(None)
        got = backtest(order_signal(5, False), x, np.zeros(300))
        same = lambda key, v: self.assertTrue(zeros_equal(got[key], v.fill_null(np.nan).to_numpy()), key)  # noqa: E731
        same("median", s.rolling_median(5, min_samples=5))
        for j, q in enumerate(QS):
            for mode in ("linear", "lower", "higher", "midpoint"):
                same(f"q{j}_{mode}", s.rolling_quantile(q, interpolation=mode, window_size=5, min_samples=5))
        if hasattr(s, "rolling_rank"):
            for method in ("average", "min", "max"):
                same(f"rank_{method}_True_False", s.rolling_rank(5, method=method, min_samples=5))

    def test_a_selected_zero_follows_total_order(self):
        check_zero_signs()

    def test_nearest_rank_against_exact_decimals(self):
        check_nearest_rank_exhaustive()

    def test_co_moments_against_exact_rationals(self):
        for seed in range(2):
            check_co_exact(seed)

    def test_co_moments_against_pandas_and_polyfit(self):
        check_co_pandas_and_polyfit()

    def test_meandev_and_weighted_against_numpy(self):
        check_meandev_weighted()

    def test_accuracy_on_prices_near_1e6(self):
        """The companion of the README's `rolling_std` test: Weir to 1e-12 where pandas' raw sums drift."""
        worst = check_accuracy()
        x, y = accuracy_data(20_000)
        pandas = pd.Series(x).rolling(20).corr(pd.Series(y)).to_numpy()
        e = float(Fraction(exact_co(x[-20:], y[-20:])["corr"]))
        self.assertLess(worst, 1e-12)
        self.assertGreater(abs(pandas[-1] - e) / abs(e), worst)  # pandas is the less accurate of the two here


class HandCases(unittest.TestCase):
    """Worked out on paper."""

    def run1(self, build, x, y=None, t=None):
        sig = make_signal(lambda a, b, *ts: build(a, b, *ts), timed=t is not None)
        x = np.asarray(x, dtype=np.float64)
        y = np.zeros(len(x)) if y is None else np.asarray(y, dtype=np.float64)
        return backtest(sig, x, y, None if t is None else np.asarray(t, dtype=np.float64))["out"]

    def assertSeries(self, got, want):
        self.assertTrue(bits_equal(got, want), f"{list(got)} != {want}")

    def assertNear(self, got, want, tol=4e-16):
        """NaN exactly where ``want`` is; elsewhere within ``tol`` relative (Welford's updates round)."""
        got, want = np.asarray(got), np.asarray(want, dtype=np.float64)
        ok = np.array_equal(np.isnan(got), np.isnan(want)) and np.allclose(got, want, rtol=tol, atol=tol,
                                                                           equal_nan=True)
        self.assertTrue(ok, f"{list(got)} != {list(want)}")

    def test_ties(self):
        x = [2.0, 2.0, 2.0, 1.0, 2.0]
        self.assertSeries(self.run1(lambda a, b: weir.rolling_rank(a, 3), x), [NAN, NAN, 2.0, 1.0, 2.5])
        self.assertSeries(self.run1(lambda a, b: weir.rolling_rank(a, 3, method="min"), x), [NAN, NAN, 1.0, 1.0, 2.0])
        self.assertSeries(self.run1(lambda a, b: weir.rolling_rank(a, 3, method="max"), x), [NAN, NAN, 3.0, 1.0, 3.0])
        self.assertSeries(self.run1(lambda a, b: weir.rolling_rank(a, 3, ascending=False), x),
                          [NAN, NAN, 2.0, 3.0, 1.5])
        self.assertSeries(self.run1(lambda a, b: weir.rolling_rank(a, 3, pct=True), x), [NAN, NAN, 2 / 3, 1 / 3, 2.5 / 3])

    def test_even_window_median(self):
        self.assertSeries(self.run1(lambda a, b: weir.rolling_median(a, 4), [4.0, 1.0, 3.0, 2.0, 10.0]),
                          [NAN, NAN, NAN, 2.5, 2.5])

    def test_q_0_and_1(self):
        x = [3.0, -1.0, 2.0, 5.0]
        for mode in E_MODES:
            self.assertSeries(self.run1(lambda a, b: weir.rolling_quantile(a, 3, 0.0, interpolation=mode), x),
                              [NAN, NAN, -1.0, -1.0])
            self.assertSeries(self.run1(lambda a, b: weir.rolling_quantile(a, 3, 1.0, interpolation=mode), x),
                              [NAN, NAN, 3.0, 5.0])

    def test_infinities_are_values(self):
        inf = math.inf
        x = [-inf, inf, 1.0, 2.0]
        self.assertSeries(self.run1(lambda a, b: weir.rolling_median(a, 2), x), [NAN, NAN, inf, 1.5])  # (-inf+inf)/2
        self.assertSeries(self.run1(lambda a, b: weir.rolling_median(a, 3), x), [NAN, NAN, 1.0, 2.0])
        self.assertSeries(self.run1(lambda a, b: weir.rolling_quantile(a, 2, 0.5), x), [NAN, NAN, inf, 1.5])
        self.assertSeries(self.run1(lambda a, b: weir.rolling_quantile(a, 3, 0.25), x), [NAN, NAN, NAN, 1.5])
        self.assertSeries(self.run1(lambda a, b: weir.rolling_quantile(a, 3, 0.0), x), [NAN, NAN, -inf, 1.0])
        self.assertSeries(self.run1(lambda a, b: weir.rolling_rank(a, 3), x), [NAN, NAN, 2.0, 2.0])
        self.assertSeries(self.run1(lambda a, b: weir.rolling_quantile(a, 2, 0.5, interpolation="midpoint"),
                                    [-inf, inf]), [NAN, NAN])
        # between two equal infinities too: inf + (inf - inf) * 0.3 is NaN (D3's expression); the median of
        # [inf, inf] is (inf + inf) / 2, inf; a selecting mode returns the infinity
        self.assertSeries(self.run1(lambda a, b: weir.rolling_quantile(a, 2, 0.3), [inf, inf]), [NAN, NAN])
        self.assertSeries(self.run1(lambda a, b: weir.rolling_median(a, 2), [inf, inf]), [NAN, inf])
        self.assertSeries(self.run1(lambda a, b: weir.rolling_quantile(a, 2, 0.3, interpolation="lower"),
                                    [inf, inf]), [NAN, inf])
        # co-moments: NaN while an infinity is in the window, as `TimeVar`
        self.assertSeries(self.run1(lambda a, b: weir.rolling_cov(a, b, 2), [1.0, inf, 2.0, 3.0], [1.0, 2.0, 3.0, 5.0]),
                          [NAN, NAN, NAN, 1.0])
        self.assertSeries(self.run1(lambda a, b: weir.rolling_meandev(a, 2), [1.0, inf, 2.0, 4.0]), [NAN, NAN, NAN, 1.0])

    def test_constant_by_sliding(self):
        """The reviewer's case: n = 10, x = 0..13 then 13 held; at row 23 the window is all 13."""
        x = np.concatenate([np.arange(14.0), np.full(20, 13.0)])
        y = np.random.default_rng(0).normal(size=34)
        for build, want in ((lambda a, b: weir.rolling_regression(b, 10, x=a).slope, NAN),
                            (lambda a, b: weir.rolling_regression(b, 10, x=a).r2, NAN),
                            (lambda a, b: weir.rolling_corr(a, b, 10), NAN),
                            (lambda a, b: weir.rolling_cov(a, b, 10), 0.0)):
            got = self.run1(build, x, y)
            self.assertTrue(bits_equal(got[22:], [want] * 12), list(got[20:]))
        # a time window: x holds at 5 from the fourth tick; the 4s window holds only 5s from t = 7s
        t = [T0 + s * SEC for s in range(12)]
        xs = [1.0, 2.0, 4.0] + [5.0] * 9
        ys = list(np.random.default_rng(1).normal(size=12))
        got = self.run1(lambda a, b, ts: weir.rolling_regression(b, "4s", x=a, t=ts).slope, xs, ys, t)
        self.assertTrue(np.isnan(got[6:]).all() and not np.isnan(got[1:6]).any(), list(got))
        check_constant_by_sliding()

    def test_constant_windows(self):
        x, y = [1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 5.0, 7.0]
        self.assertNear(self.run1(lambda a, b: weir.rolling_corr(a, b, 3), x, y), [NAN, NAN, NAN, 0.8660254037844385])
        self.assertNear(self.run1(lambda a, b: weir.rolling_regression(b, 3, x=a).r2, x, y), [NAN, NAN, NAN, 0.75])
        self.assertNear(self.run1(lambda a, b: weir.rolling_regression(b, 3, x=a).slope, x, y), [NAN, NAN, 0.0, 1.0])
        self.assertNear(self.run1(lambda a, b: weir.rolling_regression(b, 3, x=a).slope, y, x), [NAN, NAN, NAN, 0.75])
        self.assertNear(self.run1(lambda a, b: weir.rolling_cov(a, b, 3), x, y), [NAN, NAN, 0.0, 1.0])

    def test_regression_by_hand(self):
        y = [1.0, 3.0, 2.0, 6.0]  # last 3: x = -2, -1, 0 (bars), y = 3, 2, 6: slope 1.5, mean 11/3
        reg = lambda a, b: weir.rolling_regression(a, 3)  # noqa: E731
        self.assertNear(self.run1(lambda a, b: reg(a, b).slope, y), [NAN, NAN, 0.5, 1.5])
        self.assertNear(self.run1(lambda a, b: reg(a, b).intercept, y), [NAN, NAN, 2.5, 31 / 6])
        self.assertNear(self.run1(lambda a, b: reg(a, b).fitted, y), [NAN, NAN, 2.5, 31 / 6])
        self.assertNear(self.run1(lambda a, b: reg(a, b).residual, y), [NAN, NAN, -0.5, 5 / 6], tol=1e-15)
        # with x: y = 2x + 1 exactly, the intercept at x = 0
        x, yy = [10.0, 11.0, 13.0], [21.0, 23.0, 27.0]
        self.assertNear(self.run1(lambda a, b: weir.rolling_regression(b, 3, x=a).intercept, x, yy), [NAN, NAN, 1.0])
        self.assertNear(self.run1(lambda a, b: weir.rolling_regression(b, 3, x=a).fitted, x, yy), [NAN, NAN, 27.0])
        self.assertNear(self.run1(lambda a, b: weir.rolling_regression(b, 3, x=a).r2, x, yy), [NAN, NAN, 1.0])
        self.assertNear(self.run1(lambda a, b: weir.rolling_corr(a, b, 3), x, yy), [NAN, NAN, 1.0])

    def test_a_nan_entering_and_leaving(self):
        x = [1.0, 2.0, NAN, 4.0, 5.0, 6.0]
        for build in (lambda a, b: weir.rolling_median(a, 2), lambda a, b: weir.rolling_rank(a, 2),
                      lambda a, b: weir.rolling_meandev(a, 2), lambda a, b: weir.rolling_weighted(a, [1.0, 1.0]),
                      lambda a, b: weir.rolling_regression(a, 2).slope):
            got = self.run1(build, x)
            self.assertTrue(np.isnan(got[[0, 2, 3]]).all() and not np.isnan(got[[1, 4, 5]]).any(), list(got))
        # a pair with only x NaN is incomplete
        got = self.run1(lambda a, b: weir.rolling_cov(a, b, 2), [1.0, NAN, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])
        self.assertSeries(got, [NAN, NAN, NAN, 0.5])

    def test_time_windows(self):
        t = [T0 + s * SEC for s in (0, 1, 2, 10, 11)]
        x, y = [1.0, NAN, 3.0, 4.0, 6.0], [2.0, 5.0, 6.0, NAN, 10.0]
        run = lambda build: self.run1(build, x, y, t)  # noqa: E731
        # (t - 5s, t]: the first tick on which the window holds two complete pairs is the third
        self.assertSeries(run(lambda a, b, ts: weir.rolling_cov(a, b, "5s", t=ts)), [NAN, NAN, 4.0, NAN, NAN])
        self.assertSeries(run(lambda a, b, ts: weir.rolling_median(a, "5s", t=ts)), [1.0, 1.0, 2.0, 4.0, 5.0])
        self.assertSeries(run(lambda a, b, ts: weir.rolling_rank(a, "5s", t=ts)), [1.0, NAN, 2.0, 1.0, 2.0])
        self.assertSeries(run(lambda a, b, ts: weir.rolling_rank(a, "5s", t=ts, pct=True)), [1.0, NAN, 1.0, 1.0, 1.0])
        # without x=, x is the time: y rises 2 per second, so 2 / 1e6 per us (a Duration is in us)
        slope = run(lambda a, b, ts: weir.rolling_regression(b, "5s", t=ts).slope)
        self.assertSeries(slope, [NAN, 3e-6, 2e-6, NAN, NAN])

    def test_nearest_rank_snap(self):
        """The three cases of D3, and pandas' `nearest` picking another index at k = 10, q = 0.19."""
        for q, k, index in ((0.07, 100, 6), (0.19, 10, 1), (0.5, 10, 4)):
            self.assertEqual(E.quantile_of([float(i) for i in range(k)], q, E.INTERP_NEAREST_RANK), float(index))
        self.assertEqual(E.quantile_of([float(i) for i in range(10)], 0.19, E.INTERP_NEAREST), 2.0)
        self.assertEqual(0.07 * 100, 7.000000000000001)  # why the snap: without it, index 7

    def test_weighted_newest_first(self):
        """One pass newest first, from 0.0: 0.1*3 then + 0.2*2 then + 0.7*1, not the oldest-first sum."""
        got = self.run1(lambda a, b: weir.rolling_weighted(a, [0.7, 0.2, 0.1]), [1.0, 2.0, 3.0])
        self.assertSeries(got, [NAN, NAN, ((0.0 + 0.1 * 3.0) + 0.2 * 2.0) + 0.7 * 1.0])


class Guarantees(unittest.TestCase):
    def test_backtest_equals_live(self):
        check_batch_equals_live()

    def test_no_lookahead(self):
        check_no_lookahead()

    def test_snapshot_split_points(self):
        check_snapshot_splits()

    def test_generator_covers_every_op(self):
        seen = {op: 0 for op in ("rord", "trord", "rco", "trco", "rmdev", "rwsum")}
        in_body = 0
        for seed in range(N_PROGRAMS // 3):
            ir = random_program(seed).ir
            for op in seen:
                seen[op] += any(n.op == op for n in ir.walk())
            in_body += any(m.op in seen for n in ir.nodes if n.op == "scan" for m in n.body.nodes)
        for op, k in seen.items():
            self.assertGreater(k, N_PROGRAMS // 60, op)
        self.assertGreater(in_body, 0)

    def test_panels_keep_state_per_lane(self):
        """A long panel's backtest equals each instrument's own backtest; a live panel equals both."""
        rng = np.random.default_rng(3)
        rows = []
        for inst in ("A", "B", "C"):
            T = int(rng.integers(30, 60))
            for i, ts in enumerate(times(int(rng.integers(0, 99)), T)):
                rows.append((pd.Timestamp(int(ts), unit="us"), inst, float(np.round(rng.normal() * 4) / 4),
                             float(rng.normal())))
        df = pd.DataFrame(rows, columns=["t", "inst", "a", "b"]).sort_values(["t", "inst"]).set_index(["t", "inst"])

        @signal
        def s(a: Ratio, b: Ratio, t: Time):
            reg = weir.rolling_regression(b, 5, x=a)
            return {"med": weir.rolling_median(a, 4), "rk": weir.rolling_rank(a, "10s", pct=True),
                    "corr": weir.rolling_corr(a, b, "20s"), "fit": reg.fitted, "dev": weir.rolling_meandev(b, 3),
                    "w": weir.rolling_weighted(a, [0.5, 0.5])}
        panel = quiet(s.backtest, df)
        for inst in ("A", "B", "C"):
            one = df.xs(inst, level="inst")
            alone = s.backtest({"a": one["a"].to_numpy(), "b": one["b"].to_numpy(),
                                "t": one.index.to_numpy().astype("datetime64[us]").astype(np.int64).astype(float)})
            self.assertTrue(bits_equal(panel.xs(inst, level="inst").to_numpy(), alone.to_numpy()), inst)

    def test_on_a_timeframe(self):
        """`rolling_median(day.last(close), 5)` is a median of 5 completed days' closes; `on=` too."""
        T = 24 * 4 * 30
        us = (T0 // (86_400 * SEC) * 86_400 * SEC + np.arange(T) * 15 * 60 * SEC).astype(np.float64)
        close = np.round(np.random.default_rng(0).normal(100, 3, T) * 4) / 4

        @signal
        def s(close: Price, t: Time):
            day = weir.timeframe("1D", bar="15min")
            last = day.last(close)
            return {"med": weir.rolling_median(last, 5), "on": weir.rolling_rank(close, 3, on=day),
                    "reg": weir.rolling_regression(last, 4).slope, "dev": weir.rolling_meandev(close, 2, on=day)}
        res = s.backtest({"close": close, "t": us})
        daily = pd.Series(close, index=pd.to_datetime(us.astype(np.int64), unit="us")).resample("1D").last()
        closes = res["med"].to_numpy()[95::96]  # the closing row of each day
        want = daily.rolling(5).median().to_numpy()
        self.assertTrue(zeros_equal(closes, want), f"{closes[:8]} {want[:8]}")
        self.assertTrue(zeros_equal(res["on"].to_numpy()[95::96], daily.rolling(3).rank().to_numpy()))
        live = s.live()
        rows = [live.update(c, t) for c, t in zip(close, us)]
        self.assertTrue(bits_equal(pd.DataFrame(rows).to_numpy(), res.to_numpy()))


class FrontEnd(unittest.TestCase):
    def codes(self, fn) -> list:
        try:
            Signal(fn)
        except WeirError as e:
            return e.codes
        return []

    def test_units(self):
        @signal
        def s(p: Price, v: weir.Volume, t: Time):
            reg = weir.rolling_regression(p, 20)
            treg = weir.rolling_regression(p, "1h")
            xreg = weir.rolling_regression(p, 20, x=v)
            return {"med": weir.rolling_median(p, 5), "q": weir.rolling_quantile(p, 5, 0.9),
                    "rank": weir.rolling_rank(p, 5), "cov": weir.rolling_cov(p, v, 20), "corr": weir.rolling_corr(p, v, 20),
                    "slope": reg.slope, "tslope": treg.slope, "xslope": xreg.slope, "fit": reg.fitted, "r2": reg.r2,
                    "dev": weir.rolling_meandev(p, 20), "w": weir.rolling_weighted(p, [0.5, 0.5])}
        ty = s.output_type
        self.assertEqual(ty["med"], Price)
        self.assertEqual(ty["q"], Price)
        self.assertEqual(ty["rank"], Ratio)
        self.assertEqual(ty["cov"], Price * weir.Volume)
        self.assertEqual(ty["corr"], Ratio)
        self.assertEqual(ty["slope"], Price)
        self.assertEqual(ty["tslope"], Price / Duration)
        self.assertEqual(ty["xslope"], Price / weir.Volume)
        self.assertEqual(ty["fit"], Price)
        self.assertEqual(ty["r2"], Ratio)
        self.assertEqual(ty["dev"], Price)
        self.assertEqual(ty["w"], Price)

    def test_ticked_prices(self):
        """Selecting quantiles keep the tick; the median and interpolations become a plain Price (D3)."""
        P = Price(tick="0.25")

        @signal
        def s(p: P):
            return {f"q_{m}": weir.rolling_quantile(p, 5, 0.3, interpolation=m) for m in E_MODES} | {
                "med": weir.rolling_median(p, 5), "rank": weir.rolling_rank(p, 5), "dev": weir.rolling_meandev(p, 3),
                "w": weir.rolling_weighted(p, [0.5, 0.5])}
        ty = s.output_type
        for m in ("lower", "higher", "nearest", "nearest_rank"):
            self.assertEqual(ty[f"q_{m}"], P, m)
        for m in ("linear", "midpoint"):
            self.assertEqual(ty[f"q_{m}"], Price, m)
        self.assertEqual((ty["med"], ty["rank"], ty["dev"], ty["w"]), (Price, Ratio, Price, Price))
        p = np.round(np.random.default_rng(0).normal(100, 2, 60) * 4) / 4
        res = s.backtest(p=p)
        plain = pd.Series(p)
        for m in ("lower", "higher", "nearest"):
            self.assertTrue(zeros_equal(res[f"q_{m}"], plain.rolling(5).quantile(0.3, interpolation=m)), m)
        self.assertTrue(zeros_equal(res["med"], plain.rolling(5).median()))
        self.assertTrue(zeros_equal(res["rank"], plain.rolling(5).rank()))

    def test_diagnostics(self):
        def q_out(x: Price):
            return weir.rolling_quantile(x, 20, 1.5)

        def q_series(x: Price):
            return weir.rolling_quantile(x, 20, x / x)

        def interp(x: Price):
            return weir.rolling_quantile(x, 20, 0.5, interpolation="cubic")

        def method(x: Price):
            return weir.rolling_rank(x, 20, method="dense")

        def flag(x: Price):
            return weir.rolling_rank(x, 20, pct=1)

        def rank_bool(x: Price):
            return weir.rolling_rank(x > 0, 20)

        def meandev_time(x: Price, t: Time):
            return weir.rolling_meandev(x, "1h")

        def weighted_time(x: Price, t: Time):
            return weir.rolling_weighted(x, "1h")

        def weighted_bad(x: Price):
            return weir.rolling_weighted(x, [1.0, float("inf")])

        def weighted_empty(x: Price):
            return weir.rolling_weighted(x, [])

        def weighted_scalar(x: Price):
            return weir.rolling_weighted(x, 20)

        def cov_one(x: Price, y: Price):
            return weir.rolling_cov(x, y, 1)

        def cov_plus_price(p: Price, v: weir.Volume):
            return weir.rolling_cov(p, v, 20) + p

        def slope_vs_number(p: Price, t: Time):
            return weir.rolling_regression(p, "1h").slope > 1.0

        def corr_bool(p: Price):
            return weir.rolling_corr(p, p > 0, 20)

        def time_no_t(p: Price):
            return weir.rolling_median(p, "5min")

        def t_on_count(p: Price, t: Time):
            return weir.rolling_median(p, 5, t=t)

        cases = {q_out: "W0301", q_series: "W0301", interp: "W0301", method: "W0301", flag: "W0301",
                 rank_bool: "W0302", meandev_time: "W0301", weighted_time: "W0301", weighted_bad: "W0301",
                 weighted_empty: "W0301", weighted_scalar: "W0301", cov_one: "W0301", cov_plus_price: "W0201",
                 slope_vs_number: "W0205", corr_bool: "W0302", time_no_t: "W0207", t_on_count: "W0207"}
        for fn, code in cases.items():
            self.assertEqual(self.codes(fn), [code], fn.__name__)

        def fine(p: Price, v: weir.Volume, t: Time):
            return weir.rolling_corr(p, v, 20) + weir.rolling_regression(p, "1h").slope / (p / weir.hours(1))
        self.assertEqual(self.codes(fine), [])

    def test_full_sample_hints(self):
        def median(x: Price):
            return x.median()

        def rank(x: Price):
            return x.rank()

        def quantile(x: Price):
            return x.quantile(0.9)
        for fn, hint in ((median, "rolling_median(x, n)"), (rank, "rolling_rank(x, n)"),
                         (quantile, "rolling_quantile(x, n, 0.9)")):
            name = fn.__name__
            try:
                Signal(fn)
            except WeirError as e:
                self.assertEqual(e.codes, ["W0102"])
                self.assertIn(hint, str(e))
            else:
                self.fail(name)

    def test_pandas_style_methods(self):
        @signal
        def s(x: Ratio, y: Ratio):
            r = x.rolling(5)
            return {"med": r.median(), "q": r.quantile(0.9, interpolation="lower"), "rank": r.rank(pct=True),
                    "corr": r.corr(y), "cov": r.cov(y)}

        @signal
        def f(x: Ratio, y: Ratio):
            return {"med": weir.rolling_median(x, 5), "q": weir.rolling_quantile(x, 5, 0.9, interpolation="lower"),
                    "rank": weir.rolling_rank(x, 5, pct=True), "corr": weir.rolling_corr(x, y, 5),
                    "cov": weir.rolling_cov(x, y, 5)}
        self.assertEqual(s.explain().split("\n")[1:], f.explain().split("\n")[1:])

    def test_regression_unpacks(self):
        @signal
        def s(y: Ratio):
            reg = weir.rolling_regression(y, 5)
            slope, intercept, fitted, residual, r2 = reg
            if (reg.slope, reg.intercept, reg.fitted, reg.residual, reg.r2) != tuple(reg):
                raise AssertionError("the accessors and the unpacking differ")
            return {"slope": slope, "intercept": intercept, "fitted": fitted, "residual": residual, "r2": r2}
        names = [weir.compiler.CO_KINDS[int(s.ir.nodes[o].params[0])] for o in s.ir.outputs]
        self.assertEqual(names, ["slope", "intercept", "fitted", "residual", "r2"])
        self.assertIn("rolling_slope", s.explain())

    def test_on_rejects_what_is_not_a_clock(self):
        def bad(y: Ratio):
            return weir.rolling_regression(y, 5, on="week").slope
        self.assertEqual(self.codes(bad), ["W0211"])


class Engines(unittest.TestCase):
    """Phase 2: both engines run these operators, and `engine="auto"` picks Rust (as 0004 phase 3 and 0018
    phase 3 did). A program with one is IR 14; `save()` writes it and W0504 is no longer raised."""

    @staticmethod
    def sig():
        @signal
        def s(x: Price, y: Price):
            return {"med": weir.rolling_median(x, 3), "corr": weir.rolling_corr(x, y, 3)}
        return s

    def test_auto_runs_rust(self):
        s = self.sig()
        x, y = np.arange(10.0), np.arange(10.0) ** 2
        for engine in (None, "auto", "rust", "python"):
            res = s.backtest(x=x, y=y, engine=engine)
            self.assertTrue(zeros_equal(res["med"], pd.Series(x).rolling(3).median()))
            live = s.live(engine=engine)
            rows = pd.DataFrame([live.update(a, b) for a, b in zip(x, y)])
            self.assertTrue(bits_equal(rows.to_numpy(), res.to_numpy()))
        self.assertEqual({k.rsplit(".", 1)[-1] for k in s._programs}, {"engine_rust", "python"})

    def test_save_writes_ir_14(self):
        s = self.sig()
        text = s.saved_ir()
        self.assertTrue(text.startswith("weir-ir 14\n"))
        self.assertTrue(s.ir.to_text().startswith("weir-ir 14\n"))
        self.assertIn("\nrord 1 0 7 0.0 3.0 0.0 0.0 0.0 1.0 0.0\n", text)
        self.assertIn("W0504", weir.diagnostics.EXPLANATIONS)
        self.assertIn("No longer raised", weir.diagnostics.EXPLANATIONS["W0504"])

    def test_a_saved_program_runs_in_rust_from_its_file(self):
        """`Program::load` of the saved text (through the C ABI) gives the bits of the Python engine."""
        import tempfile
        from weir import engine_rust
        s = self.sig()
        x = np.round(np.random.default_rng(0).normal(100, 1, 60) * 4) / 4
        y = x * 2 + np.random.default_rng(1).normal(0, 0.1, 60)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.weir-ir")
            s.save(path)
            with open(path, encoding="utf-8") as f:
                prog = engine_rust.RustProgram(s.ir, f.read())
        self.assertTrue(bits_equal(prog.batch([x, y]), mat(s, s.backtest(x=x, y=y, engine="python"))))

    def test_timeframes_and_rolling_ops_are_ir_14(self):
        """IR 14 is the highest version a program needs: one with a timeframe (IR 12, or 13 with `fresh`) and an
        operator of design 0019 is IR 14, whatever else it has."""
        @signal
        def s(close: Price, t: Time):
            day = weir.timeframe("1D", bar="1h")
            return {"m": weir.rolling_median(day.last(close), 3), "f": day.fresh}
        self.assertTrue(s.saved_ir().startswith("weir-ir 14\n"))
        self.assertTrue(s.ir.to_text().startswith("weir-ir 14\n"))

    def test_phase_1_snapshots_keep_their_fingerprint(self):
        """Phase 1 fingerprinted the saved lines under the header `weir-ir unreleased`; the fingerprint skips the
        header, so IR 14's text has the same fingerprint, and phase 1's snapshots load (see `PhaseOneSnapshot`)."""
        s = self.sig()
        text = s.program_text()
        self.assertTrue(text.startswith("weir-ir 14\n"))
        self.assertEqual(snap.fingerprint(text), snap.fingerprint(text.replace("weir-ir 14", "weir-ir unreleased", 1)))
        for src, dst in (("python", "rust"), ("rust", "python")):
            live = s.live(engine=src)
            live.update(1.0, 2.0)
            restored = weir.load_state(self.sig(), live.state_bytes(), engine=dst)
            self.assertEqual(restored.state_bytes(), live.state_bytes())

    def test_programs_without_the_new_ops_are_unchanged(self):
        """The routing and the IR text of every other program are as before (saved programs keep their bits)."""
        @signal
        def old(x: Price):
            return weir.rolling_mean(x, 3) + weir.rolling_max(x, 2)
        self.assertFalse(old.ir.rolling_0019)
        self.assertTrue(old.ir.to_text().startswith("weir-ir 4\n"))
        self.assertTrue(old.saved_ir().startswith("weir-ir 7\n"))

    def test_strategies_run_on_both_engines(self):
        @weir.strategy(size=weir.units(1))
        def s(open: Price, high: Price, low: Price, close: Price) -> weir.Orders:
            return weir.Orders(entry=weir.where(close < weir.rolling_quantile(close, 10, 0.1), 1.0, 0.0),
                               exit=close > weir.rolling_median(close, 10))
        rng = np.random.default_rng(0)
        c = 100 + np.cumsum(rng.normal(0, 1, 200))
        df = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c})
        py, rs = s.backtest(df, engine="python"), s.backtest(df, engine="rust")
        self.assertGreater(len(py.trades), 0)
        self.assertTrue(bits_equal(py.bars.to_numpy(dtype=np.float64), rs.bars.to_numpy(dtype=np.float64)))
        self.assertTrue(s.saved_ir().startswith("weir-ir 14\n"))

    def test_sweeps_over_a_window(self):
        """A sweep over a new operator's parameter runs each setting as each one alone (0017, D13)."""
        def make(n, q):
            @weir.strategy(size=weir.units(1))
            def s(open: Price, high: Price, low: Price, close: Price) -> weir.Orders:
                return weir.Orders(entry=weir.where(close < weir.rolling_quantile(close, n, q), 1.0, 0.0),
                                   exit=weir.rolling_rank(close, n, pct=True) > 0.8)
            return s
        rng = np.random.default_rng(1)
        c = 100 + np.cumsum(rng.normal(0, 1, 300))
        df = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c},
                          index=pd.date_range("2024-01-01", periods=300, freq="B"))
        res = quiet(weir.sweep, make, df, grid={"n": [5, 10], "q": [0.1, 0.3]}, workers=1, errors="raise")
        self.assertEqual(len(res.table), 4)
        for engine in ("python", "rust"):
            alone = quiet(make(10, 0.3).backtest, df, engine=engine).stats()
            row = res.table[(res.table["n"] == 10) & (res.table["q"] == 0.3)].iloc[0]
            self.assertEqual(row["trades"], alone["trades"])


# --- phase 2: Rust == Python ---------------------------------------------------------------
def rust_built() -> bool:
    return weir.engine() == "rust"


def check_rust_equals_python(n=N_PROGRAMS):
    """Every random program, its backtest and its live run tick by tick, bit for bit in both engines."""
    for seed in range(n):
        sig, cols = random_program(seed), random_columns(seed)
        py = mat(sig, quiet(sig.backtest, cols, engine="python"))
        rs = mat(sig, quiet(sig.backtest, cols, engine="rust"))
        check(bits_equal(py, rs), f"{sig.name}: Rust != Python\n{sig.explain()}")
        if seed % 4 == 0 and len(cols["a"]):
            live = mat(sig, quiet(sig.live(engine="rust").warmup, **cols))
            check(bits_equal(py, live), f"{sig.name}: Rust live != Python backtest")


def random_panel_frame(seed) -> pd.DataFrame:
    """Three instruments on shared timestamps, each present on its own rows (one listing late)."""
    rng = np.random.default_rng(seed)
    T = int(rng.choice([1, 30, 90]))
    t = times(seed, T)
    rows = []
    for j, inst in enumerate(("A", "B", "C")):
        cols = random_columns(seed * 3 + j, T)
        keep = rng.random(T) < 0.75
        if j == 2:
            keep[:T // 3] = False
        for i in np.flatnonzero(keep):
            rows.append((pd.Timestamp(int(t[i]), unit="us"), inst, cols["a"][i], cols["b"][i]))
    return pd.DataFrame(rows, columns=["t", "inst", "a", "b"]).set_index(["t", "inst"]).sort_index()


def check_panels_rust_equals_python(n=N_PROGRAMS // 4):
    """Random programs on a long panel: Rust == Python, and each lane equals the instrument run alone."""
    checked = 0
    for seed in range(n):
        sig = random_program(seed)
        df = random_panel_frame(seed)
        if df.empty:
            continue
        frame = df.assign(t=df.index.get_level_values(0).to_numpy().astype("datetime64[us]").astype(np.int64)
                          .astype(np.float64))
        py = quiet(sig.backtest, frame, engine="python")
        rs = quiet(sig.backtest, frame, engine="rust")
        check(bits_equal(np.asarray(py, dtype=np.float64), np.asarray(rs, dtype=np.float64)),
              f"{sig.name}: panel Rust != Python")
        inst = frame.index.get_level_values(1)[0]
        one = frame.xs(inst, level=1)
        alone = quiet(sig.backtest, {c: one[c].to_numpy() for c in ("a", "b", "t")}, engine="rust")
        mine = np.asarray(rs, dtype=np.float64)[np.asarray(frame.index.get_level_values(1) == inst)]
        check(bits_equal(mine.reshape(len(one), -1), mat(sig, alone).T), f"{sig.name}: lane {inst} != alone")
        checked += 1
    check(checked > n // 2, f"only {checked} panels checked")


def check_snapshots_across_engines(n=N_PROGRAMS // 4):
    """Snapshots at random split points, restored in the other engine: the same bytes, the same outputs after."""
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
    """Design 0019 phase 2 (§6.1): the Rust kernels against the Python reference, bit for bit."""

    def test_random_programs(self):
        check_rust_equals_python()

    def test_panels(self):
        check_panels_rust_equals_python()

    def test_snapshots_restore_in_the_other_engine(self):
        check_snapshots_across_engines()

    def test_on_a_timeframe(self):
        T = 24 * 4 * 12
        us = (T0 // (86_400 * SEC) * 86_400 * SEC + np.arange(T) * 15 * 60 * SEC).astype(np.float64)
        close = np.round(np.random.default_rng(0).normal(100, 3, T) * 4) / 4
        close[::37] = np.nan

        @signal
        def s(close: Price, t: Time):
            day = weir.timeframe("1D", bar="15min")
            last = day.last(close)
            reg = weir.rolling_regression(last, 4)
            return {"med": weir.rolling_median(last, 5), "rank": weir.rolling_rank(close, 3, on=day),
                    "slope": reg.slope, "dev": weir.rolling_meandev(close, 2, on=day),
                    "corr": weir.rolling_corr(close, weir.lag(close, 1), "2h", t=t, on=day),
                    "w": weir.rolling_weighted(close, [0.25, 0.75], on=day),
                    "q": weir.rolling_quantile(close, "6h", 0.9, t=t, on=day)}
        cols = {"close": close, "t": us}
        py = mat(s, s.backtest(cols, engine="python"))
        self.assertTrue(bits_equal(py, mat(s, s.backtest(cols, engine="rust"))))
        self.assertTrue(bits_equal(py, mat(s, s.live(engine="rust").warmup(**cols))))
        for k in (100, 500, 1001):
            a = s.live(engine="python")
            a.warmup(close=close[:k], t=us[:k])
            b = weir.load_state(s, a.state_bytes(), engine="rust")
            self.assertTrue(bits_equal(py[:, k:], mat(s, b.warmup(close=close[k:], t=us[k:]))), k)


@unittest.skipUnless(rust_built(), "the Rust engine is not built")
class OraclesRust(Oracles):
    """Every oracle of phase 1, on the Rust engine."""

    def setUp(self):
        global ENGINE
        ENGINE = "rust"

    def tearDown(self):
        global ENGINE
        ENGINE = "python"


@unittest.skipUnless(rust_built(), "the Rust engine is not built")
class HandCasesRust(HandCases):
    """Every hand case of phase 1, on the Rust engine."""

    setUp, tearDown = OraclesRust.setUp, OraclesRust.tearDown


@unittest.skipUnless(rust_built(), "the Rust engine is not built")
class GuaranteesRust(unittest.TestCase):
    """Backtest == live, no lookahead and snapshot splits, on the Rust engine."""

    setUp, tearDown = OraclesRust.setUp, OraclesRust.tearDown

    def test_backtest_equals_live(self):
        check_batch_equals_live()

    def test_no_lookahead(self):
        check_no_lookahead()

    def test_snapshot_split_points(self):
        check_snapshot_splits()


class CorruptSnapshots(unittest.TestCase):
    """A regression's snapshot whose row counter or runs of equal values disagree with its window (under a
    valid checksum) is refused by both engines, a counter below the window's count included (Rust's
    `checked_sub`, Python's explicit check)."""

    def test_wrong_counter_or_runs_are_refused(self):
        @signal
        def s(y: Ratio):
            return weir.rolling_regression(y, 5).slope
        y = np.array([1.0, 2.5, 2.0, 4.0, 3.5, 5.0, 4.5, 6.0, 7.0, 6.5, 8.0, 9.5])
        engines = ("python", "rust") if rust_built() else ("python",)
        good = None
        for engine in engines:
            live = s.live(engine=engine)
            live.warmup(y=y)
            data = live.state_bytes()
            self.assertTrue(good is None or data == good)
            good = data
        # the node's state ends with: row (u64), nine f64 moments, rx and ry (u64), then the checksum
        end = len(good) - snap.CHECKSUM
        for back, value in ((8 * 9 + 16 + 8, 3), (8 * 9 + 16 + 8, 0), (8 * 9 + 16 + 8, 13), (16, 0), (16, 7)):
            bad = bytearray(good)
            bad[end - back:end - back + 8] = snap._U64.pack(value)
            bad = _reseal(bytes(bad))
            for engine in engines:
                with self.assertRaises(snap.SnapshotError, msg=f"{engine}: {back} -> {value}"):
                    weir.load_state(s, bad, engine=engine)


class Compatibility(unittest.TestCase):
    """IR 14 leaves every older program as it was (0006 D2): its version, its saved text, its IR text, its
    fingerprint and its outputs on both engines, as recorded on main before LUC-103
    (`tests/rolling_compat.py`, `tests/fixtures/rolling_compat.json`)."""

    def test_older_programs_are_unchanged(self):
        import json
        import rolling_compat
        with open(os.path.join(os.path.dirname(__file__), "fixtures", "rolling_compat.json"), encoding="utf-8") as f:
            want = json.load(f)
        got = rolling_compat.digests()
        self.assertEqual(set(got), set(want))
        for name, d in got.items():
            for key, value in d.items():
                if key in want[name]:
                    self.assertEqual(value, want[name][key], f"{name}: {key}")
        self.assertTrue(all(v["version"] in ("weir-ir 7", "weir-ir 12") for v in want.values()))


class PhaseOneSnapshot(unittest.TestCase):
    """`tests/golden/snapshots/rolling_phase1`: a snapshot the Python engine of phase 1 wrote (main before
    LUC-103) restores in both engines and continues with the outputs phase 1 recorded (§11, amendment 3)."""

    def test_it_restores_and_continues_in_both_engines(self):
        import rolling_golden_program as g
        d = os.path.join(os.path.dirname(__file__), "golden", "snapshots")
        with open(os.path.join(d, "rolling_phase1.weir-state"), "rb") as f:
            data = f.read()
        rows = []
        with open(os.path.join(d, "rolling_phase1.ticks"), encoding="utf-8") as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                ins, outs = line.split("->")
                rows.append(([_unhex(v) for v in ins.split()], np.array([_unhex(v) for v in outs.split()])))
        self.assertEqual(len(rows), g.ROWS - g.SPLIT)
        for engine in ("python", "rust") if rust_built() else ("python",):
            live = weir.load_state(g.v14_rolling, data, engine=engine)
            for i, (ins, want) in enumerate(rows):
                got = np.array(list(quiet(live.update, *ins).values()))
                self.assertTrue(bits_equal(got, want), f"{engine}: tick {i} after the snapshot")

    def test_the_golden_files_describe_the_program(self):
        """`v14_rolling.*` were written once from `rolling_golden_program`; its program and data still match."""
        import rolling_golden_program as g
        gd = os.path.join(os.path.dirname(__file__), "golden")
        with open(os.path.join(gd, "v14_rolling.weir-ir"), encoding="utf-8") as f:
            saved = f.read()
        strip = lambda text: [l for l in text.splitlines() if not l.startswith(("#", "writer "))]  # noqa: E731
        self.assertEqual(strip(saved), strip(g.v14_rolling.saved_ir()))
        cols = g.data()
        with open(os.path.join(gd, "v14_rolling.golden"), encoding="utf-8") as f:
            golden = [l for l in f if not l.startswith("#")]
        self.assertEqual(len(golden), g.ROWS)
        out = mat(g.v14_rolling, quiet(g.v14_rolling.backtest, dict(zip("tabpq", cols)), engine="python"))
        for i, line in enumerate(golden):
            ins, outs = line.split("->")
            self.assertTrue(bits_equal([_unhex(v) for v in ins.split()], [c[i] for c in cols]), i)
            self.assertTrue(bits_equal([_unhex(v) for v in outs.split()], out[:, i]), i)


def _unhex(v: str) -> float:
    return float(np.uint64(int(v, 16)).view(np.float64))


# --- planted bugs (§6.4, Python) -----------------------------------------------------------
def _remove_numeric(s, x):
    """Removal by `<` instead of total order: -0.0 and +0.0 confused."""
    import bisect
    del s[bisect.bisect_left(s, x)]


def _reseal(data: bytes) -> bytes:
    body = len(data) - snap.CHECKSUM
    return data[:body] + snap._U64.pack(snap.fnv1a(data[:body]))


def check_sorted_rebuilt_on_load():
    """A snapshot whose ring was changed (under a valid checksum) loads the sorted window of that ring, never
    one the snapshot claims: the median after the change reads the changed value."""
    @signal
    def s(x: Ratio):
        return weir.rolling_quantile(x, 4, 0.0, interpolation="lower")  # the window's minimum
    live = s.live(engine="python")
    for v in (12345.625, 3.0, 1.0, 2.0):
        live.update(v)
    data = live.state_bytes()
    changed = _reseal(data.replace(snap._F64.pack(3.0), snap._F64.pack(-7.5), 1))  # the ring's second value
    restored = weir.load_state(s, changed, engine="python")
    # the window after the next tick: -7.5, 1, 2, 5 (12345.625 left): its minimum is the changed value
    check(restored.update(5.0) == -7.5, "a sorted window that isn't its ring's")


def check_counter_shift(start=2 ** 40, T=600):
    """Without `x=`, the regression's x is the row counter: shifted by its pivot, the outputs don't depend
    on how many ticks came before, bit for bit (a counter restored from a snapshot at 2^40)."""
    y = np.random.default_rng(0).normal(100.0, 1.0, T)
    for kind in range(7):
        fresh = E.RollCo((float(kind), 20.0, 0.0))
        late = E.RollCo((float(kind), 20.0, 0.0))
        late.row = start
        w = snap.Writer()
        late.save(w)
        late = E.RollCo((float(kind), 20.0, 0.0))
        late.load(snap.Reader(bytes(w.out), 0))
        check(late.row == start, "the counter wasn't restored")
        a = [fresh.step(v, NAN) for v in y]
        b = [late.step(v, NAN) for v in y]
        check(bits_equal(a, b), f"kind {kind}: the outputs depend on the counter's offset")


def check_constant_by_sliding(seed=0):
    """A window that becomes constant by sliding (D7, §3.2): slope, corr and r2 are NaN and cov exactly 0 on
    every row whose window's x (or y) is constant, count and time windows, however the add/remove updates round."""
    rng = np.random.default_rng(seed)
    T = 400
    x = np.round(rng.normal(0, 3, T))
    y = rng.normal(0, 1, T)
    for i in range(0, T, 37):  # stretches where x, then y, holds still for longer than the windows
        x[i:i + 25] = x[i]
        y[i + 12:i + 30] = y[i + 12]
    t = times(seed, T)

    def build(a, b, ts=None):
        kw = {"t": ts} if ts is not None else {}
        n = "12s" if ts is not None else 10
        reg = weir.rolling_regression(b, n, x=a, **kw)
        return {"cov": weir.rolling_cov(a, b, n, **kw), "corr": weir.rolling_corr(a, b, n, **kw),
                "slope": reg.slope, "r2": reg.r2}
    for timed in (False, True):
        got = backtest(make_signal(build, timed), x, y, t if timed else None)
        for i in range(T):
            if timed:
                inside = (t > t[i] - 12 * SEC) & (t <= t[i])
            else:
                inside = np.zeros(T, dtype=bool)
                inside[max(0, i - 9):i + 1] = i >= 9
            if inside.sum() < 2:
                continue
            fx, fy = np.ptp(x[inside]) == 0, np.ptp(y[inside]) == 0
            if fx or fy:
                label = f"timed={timed} row {i}"
                check(got["cov"][i] == 0.0, f"{label}: cov {got['cov'][i]!r}")
                check(math.isnan(got["corr"][i]) and math.isnan(got["r2"][i]), f"{label}: corr/r2 not NaN")
                if fx:
                    check(math.isnan(got["slope"][i]), f"{label}: slope {got['slope'][i]!r}")


def check_corr_clamped():
    """Exactly linear data whose correlation rounds to 1 + 1 ulp unclamped."""
    x = np.random.default_rng(0).normal(size=40)
    got = backtest(make_signal(lambda a, b: {"corr": weir.rolling_corr(a, b, 5),
                                             "r2": weir.rolling_regression(b, 5, x=a).r2}), x, 3.0 * x + 1.0)
    for key in ("corr", "r2"):
        v = got[key][4:]
        check(bool(np.all(v <= 1.0)) and bool(np.all(v >= 0.999999)), f"{key} above 1: {v.max()!r}")


class PlantedBugs(unittest.TestCase):
    """Each bug, planted in the Python engine, is caught by the check the design names for it."""

    def caught(self, check_fn, *args, **kwargs):
        with self.assertRaises((AssertionError, snap.SnapshotError)):
            check_fn(*args, **kwargs)

    def test_the_checks_pass(self):
        check_constant_by_sliding()
        check_counter_shift()
        check_corr_clamped()
        check_sorted_rebuilt_on_load()

    def test_removal_by_numeric_order(self):
        with mock.patch.object(E, "_sorted_remove", _remove_numeric):
            self.caught(check_zero_signs)

    def test_leaving_value_kept_beside_a_duplicate(self):
        real = E._sorted_remove

        def keep_duplicates(s, x):
            if sum(1 for v in s if v == x) > 1:
                return
            real(s, x)
        with mock.patch.object(E, "_sorted_remove", keep_duplicates):
            self.caught(check_order_oracle, windows=(3,), time_windows=())

    def test_a_nan_inserted(self):
        real_step = E.RollOrder.step

        def step(self, x):
            if math.isnan(x):
                self.sorted.append(x)  # never removed: `step` only removes non-NaN values
            return real_step(self, x)
        with mock.patch.object(E.RollOrder, "step", step):
            self.caught(check_order_oracle, windows=(3,), time_windows=())

    def test_pct_counts_nan_ticks_in_a_time_window(self):
        real_step = E.TimeOrder.step

        def value(self, x):
            if self.kind == 2 and self.pct:
                k = len(self.sorted)
                r = E.rank_of(self.sorted, x, self.method, self.ascending, False) if not math.isnan(x) else NAN
                return r / (k + self.nan_ticks)
            return E._Order.value(self, x)

        def tracked(self, x, t):
            edge = t - self.w
            self.nan_times = [s for s in getattr(self, "nan_times", []) if s > edge]
            if math.isnan(x):
                self.nan_times.append(t)
            self.nan_ticks = len(self.nan_times)
            return real_step(self, x, t)
        with mock.patch.object(E.TimeOrder, "step", tracked), mock.patch.object(E.TimeOrder, "value", value):
            self.caught(check_order_oracle, windows=(), time_windows=("5s",))

    def test_linear_interpolation_written_otherwise(self):
        real = E.quantile_of

        def other(s, q, interp):
            if interp == E.INTERP_LINEAR and len(s) > 1:
                f = q * (len(s) - 1)
                i = int(f)
                if i != f:
                    return (1 - (f - i)) * s[i] + (f - i) * s[i + 1]
            return real(s, q, interp)
        with mock.patch.object(E, "quantile_of", other):
            self.caught(check_order_oracle, windows=(4, 7), time_windows=())

    def test_no_recompute(self):
        with mock.patch.object(E._CoMoments, "recompute", lambda self, pairs: None):
            self.caught(check_accuracy, T=200_000, samples=60)

    def test_pivot_not_moved_at_recompute(self):
        real = E._CoMoments.recompute

        def keep_pivot(self, pairs):
            px, py = self.px, self.py
            real(self, pairs)
            if pairs and not math.isnan(px):  # the same two passes, around the old pivots
                k = len(pairs)
                self.px, self.py = px, py
                self.mx, self.my = sum(a - px for a, _ in pairs) / k, sum(b - py for _, b in pairs) / k
                self.cxx = sum(((a - px) - self.mx) ** 2 for a, _ in pairs)
                self.cyy = sum(((b - py) - self.my) ** 2 for _, b in pairs)
                self.cxy = sum(((a - px) - self.mx) * ((b - py) - self.my) for a, b in pairs)
        with mock.patch.object(E._CoMoments, "recompute", keep_pivot):
            self.caught(check_accuracy, T=200_000, samples=60)

    def test_a_pair_with_only_x_nan_complete(self):
        def only_y(x, y):  # an incomplete pair is one whose y is NaN
            if math.isnan(y):
                return 1
            return 0 if math.isfinite(y) and not math.isinf(x) else 2
        with mock.patch.object(E, "_pair_kind", only_y):
            self.caught(check_co_pandas_and_polyfit)

    def test_x_not_shifted_by_its_pivot(self):
        """x's pivot pinned at 0, so x enters the moments as it is. Design 0019 §6.4 names the row counter
        after 2^40 ticks and a long-run test, but the counter can't show it: Welford on consecutive
        integers keeps every mean on a half-integer, exact below 2^52 (`check_counter_shift` passes with
        this bug). Timestamps can: a time window's x is t, about 1.7e15 us, irregularly spaced, and the
        exact oracle catches the drift."""
        real_add, real_recompute = E._CoMoments.add, E._CoMoments.recompute

        def add(self, x, y):
            first = self.k == 0
            real_add(self, x, y)
            if first:
                self.px, self.mx = 0.0, x

        def recompute(self, pairs):
            real_recompute(self, pairs)
            if pairs:
                self.px, self.mx = 0.0, self.mx + self.px
        with mock.patch.object(E._CoMoments, "add", add), mock.patch.object(E._CoMoments, "recompute", recompute):
            check_counter_shift()  # the counter: harmless (see the docstring)
            self.caught(check_co_exact)

    def test_ddof_0_in_cov(self):
        real = E._CoMoments.value

        def value(self, kind, has_x, x, y):
            return self.cxy / self.k if kind == 0 and self.k >= 2 else real(self, kind, has_x, x, y)
        with mock.patch.object(E._CoMoments, "value", value):
            self.caught(check_co_pandas_and_polyfit)

    def _unclamped(self, which):
        real = E._CoMoments.value

        def value(self, kind, has_x, x, y):
            if kind == which and self.k >= 2 and self.cxx > 0 and self.cyy > 0 and min(self.rx, self.ry) < self.k:
                return (self.cxy / math.sqrt(self.cxx * self.cyy) if kind == 1
                        else self.cxy * self.cxy / (self.cxx * self.cyy))
            return real(self, kind, has_x, x, y)
        return mock.patch.object(E._CoMoments, "value", value)

    def test_corr_not_clamped(self):
        with self._unclamped(1):
            self.caught(check_corr_clamped)

    def test_r2_not_clamped(self):
        """r2 <= 1 is an amendment to §3.2 (exactly linear data gives 1 + 1 ulp, as corr does)."""
        with self._unclamped(6):
            self.caught(check_corr_clamped)

    def test_no_run_of_equal_values(self):
        """Without pandas' `num_consecutive_same_value`, a window constant by sliding keeps a residue."""
        with mock.patch.object(E._CoMoments, "_runs", lambda self, x, y: None):
            self.caught(check_constant_by_sliding)

    def test_sorted_window_saved_and_read_back(self):
        """The sorted array written and read instead of rebuilt: a changed ring then loads beside a stale one."""
        real_save, real_load = E.RollOrder.save, E.RollOrder.load

        def save(self, w):
            real_save(self, w)
            w.f64s(self.sorted)

        def load(self, r):
            real_load(self, r)
            n = r.u64()
            self.sorted = [r.f64() for _ in range(n)]
        with mock.patch.object(E.RollOrder, "save", save), mock.patch.object(E.RollOrder, "load", load):
            self.caught(check_sorted_rebuilt_on_load)

    def test_the_regression_counter_not_saved(self):
        real_save, real_load = E.RollCo.save, E.RollCo.load

        def save(self, w):
            row = self.row
            self.row = 0
            real_save(self, w)
            self.row = row

        with mock.patch.object(E.RollCo, "save", save):
            self.caught(check_snapshot_splits_regression)
        del real_load


def check_snapshot_splits_regression():
    @signal
    def s(y: Ratio):
        reg = weir.rolling_regression(y, 6)
        return {"fit": reg.fitted, "slope": reg.slope}
    y = np.random.default_rng(0).normal(size=50)
    cols = {"y": y}
    for k in (10, 25, 49):
        a = s.live(engine="python")
        out_a = mat(s, a.warmup(**cols))
        b = s.live(engine="python")
        b.warmup(y=y[:k])
        c = weir.load_state(s, b.state_bytes(), engine="python")
        out_c = mat(s, c.warmup(y=y[k:]))
        check(bits_equal(out_a[:, k:], out_c), f"outputs after the split differ (k={k})")


if __name__ == "__main__":
    unittest.main()
