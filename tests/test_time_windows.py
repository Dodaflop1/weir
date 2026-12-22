"""Time windows (#3, phase 2): `rolling_*(x, "5min")` and `ema(x, halflife=)`.

Semantics are pandas': a window covers `(t - w, t]` (closed on the right) and
skips NaNs (`min_periods=1`); `ema(halflife=)` is `ewm(halflife=, times=)`.
Checked against pandas and an exact naive reference on irregular timestamps
(gaps, bursts, ticks on the window edge, empty windows), with the guarantees:
backtest == live == warm-up, Rust == Python bit for bit, no lookahead, bounded
live state. Planted bugs (an open/closed boundary slip, an evicted value kept
in the sum, an EMA that stops the clock on NaN ticks) must each be caught."""

import datetime as dt
import math
import os
import random
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

os.environ["NO_COLOR"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import weir  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_guarantees import same  # noqa: E402
from weir import (Bool, Price, Ratio, Time, Volume, WeirError, ema, engine_py, lag, minutes, rolling_max,  # noqa: E402
                  rolling_mean, rolling_min, rolling_std, rolling_sum, rolling_var, rolling_vwap, scan, seconds,
                  signal, where, zscore)
from weir.compiler import Signal  # noqa: E402

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
MIN = 60_000_000.0  # one minute in us
OPS = ["sum", "mean", "var", "std", "min", "max"]


def codes(fn) -> list:
    try:
        Signal(fn)
    except WeirError as e:
        return e.codes
    return []


# --- data: irregular timestamps of every awkward kind ------------------------
T0 = 1_709_251_200_000_000.0  # 2024-03-01 UTC, in us


def times(kind: str, T: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "gaps":      # exponential gaps around the window size, plus long silences
        g = rng.exponential(2 * MIN, T)
        g[rng.random(T) < 0.03] += 30 * MIN
    elif kind == "bursts":  # quiet stretches, then many ticks within microseconds of each other
        g = np.where(rng.random(T) < 0.85, rng.integers(0, 3, T), rng.exponential(10 * MIN, T))
    elif kind == "edge":    # whole minutes and duplicates: ticks land exactly on t - 5min
        g = rng.choice([0, 0, 1, 1, 2, 3, 5, 5, 6, 10], T) * MIN
    elif kind == "sparse":  # most windows hold a single tick or none
        g = rng.exponential(20 * MIN, T)
    else:
        raise ValueError(kind)
    return T0 + np.floor(np.cumsum(g))


def values(T: int, seed: int, nan=0.15, inf=False) -> np.ndarray:
    rng = np.random.default_rng(seed + 1)
    x = rng.normal(0, 1, T) * 10.0 ** rng.integers(-2, 4)
    if T:
        x[rng.random(T) < 0.2] = np.round(x[0], 1)  # runs of one repeated value
    x[rng.random(T) < nan] = np.nan
    if inf and T > 10:
        x[rng.integers(0, T, 3)] = [np.inf, -np.inf, np.inf]
    return x


KINDS = ["gaps", "bursts", "edge", "sparse"]
DATASETS = [(k, T, s) for k in KINDS for T, s in ((400, 1), (900, 2))]


def naive(op, x, t, w):
    """The definition, computed exactly and slowly: the non-NaN values with
    timestamps in (t_i - w, t_i], up to and including row i."""
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        lo = np.searchsorted(t, t[i] - w, side="right")  # first index with t > t_i - w
        v = x[lo:i + 1]
        v = v[~np.isnan(v)]
        if len(v) == 0:
            continue
        if not np.all(np.isfinite(v)):
            s = v.sum()
            out[i] = {"sum": s, "mean": s / len(v), "min": v.min(), "max": v.max()}.get(op, np.nan)
            continue
        if op in ("sum", "mean"):
            s = math.fsum(v)
            out[i] = s if op == "sum" else s / len(v)
        elif op in ("var", "std") and len(v) >= 2:
            m = math.fsum(v) / len(v)
            var = math.fsum((v - m) ** 2) / (len(v) - 1)
            out[i] = math.sqrt(var) if op == "std" else var
        elif op == "min":
            out[i] = v.min()
        elif op == "max":
            out[i] = v.max()
    return out


def pandas_ref(op, x, t, w):
    s = pd.Series(x, index=pd.to_datetime(t.astype(np.int64), unit="us"))
    return getattr(s.rolling(pd.Timedelta(microseconds=w)), op)().to_numpy()


def pandas_ema(x, t, h):
    """pandas' ``ewm(halflife=, times=)`` mean. The times count from the first row: only their differences matter, and
    pandas takes them as float64, which rounds nanoseconds since 1970 to 256 ns (pandas before 3 always counts in
    nanoseconds)."""
    return pd.Series(x).ewm(halflife=pd.Timedelta(microseconds=h),
                            times=pd.to_datetime((t - t[0]).astype(np.int64), unit="us")).mean().to_numpy()


def close(a, b, scale, rtol=1e-9) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return False
    ok = ~np.isnan(a)
    return bool(np.all((a[ok] == b[ok]) | (np.abs(a[ok] - b[ok]) <= rtol * (np.abs(b[ok]) + scale))))


@signal
def windows(t: Time, x: Price) -> {"sum": Price, "mean": Price, "var": Price, "std": Price, "min": Price,
                                   "max": Price, "ema": Price}:
    return {"sum": rolling_sum(x, "5min"), "mean": rolling_mean(x, "5min"), "var": rolling_var(x, "5min") ** 0.5,
            "std": rolling_std(x, "5min"), "min": rolling_min(x, "5min"), "max": rolling_max(x, "5min"),
            "ema": ema(x, halflife="2min")}


def check_against_references(engine) -> list:
    """Every time window on every dataset against pandas and the naive
    definition. Returns a list of failures (empty if all agree)."""
    failures = []
    for kind, T, seed in DATASETS:
        t, x = times(kind, T, seed), values(T, seed)
        out = windows.backtest(t=t, x=x, engine=engine)
        scale = np.nanmax(np.abs(x)) if np.isfinite(x).any() else 1.0
        for op in OPS:
            got = out[op].to_numpy() ** (2 if op == "var" else 1)
            exact, pd_ = naive(op, x, t, 5 * MIN), pandas_ref(op, x, t, 5 * MIN)
            tol = 1e-12 if op in ("sum", "mean", "min", "max") else 1e-7
            sc = scale ** (2 if op == "var" else 1)
            if not close(got, exact, sc, tol):
                failures.append((kind, T, op, "naive"))
            if not close(got, pd_, sc, max(tol, 1e-9)):
                failures.append((kind, T, op, "pandas"))
        if not close(out["ema"].to_numpy(), pandas_ema(x, t, 2 * MIN), scale, 1e-13):
            failures.append((kind, T, "ema", "pandas"))
    return failures


class PandasParity(unittest.TestCase):
    def test_every_window_matches_pandas_and_the_definition(self):
        for engine in ENGINES:
            with self.subTest(engine=engine):
                self.assertEqual(check_against_references(engine), [])

    def test_datasets_exercise_the_hard_cases(self):
        """The parity checks only mean something if the data has ticks exactly
        on the window edge, bursts of duplicates, and empty windows."""
        t = times("edge", 900, 2)
        on_edge = sum(np.searchsorted(t, t - 5 * MIN, side="left") != np.searchsorted(t, t - 5 * MIN, side="right"))
        self.assertGreater(on_edge, 100)
        b = times("bursts", 900, 2)
        self.assertGreater(np.sum(np.diff(b) == 0), 200)
        out = windows.backtest(t=times("sparse", 900, 2), x=values(900, 2))
        self.assertGreater(out["sum"].isna().sum(), 50)        # empty windows
        self.assertGreater(out["std"].isna().sum(), 300)       # windows with < 2 values

    def test_more_windows_and_halflives(self):
        rng = np.random.default_rng(7)
        for w in ["1us", "1s", "45s", "1h", "3D"]:
            @signal
            def f(t: Time, x: Ratio) -> {"m": Ratio, "s": Ratio, "hi": Ratio, "e": Ratio}:
                return {"m": rolling_mean(x, w), "s": rolling_std(x, w), "hi": rolling_max(x, w),
                        "e": ema(x, halflife=w)}

            w_us = pd.Timedelta(w).value / 1000
            for kind in KINDS:
                t, x = times(kind, 500, int(rng.integers(100))), values(500, 3)
                for engine in ENGINES:
                    out = f.backtest(t=t, x=x, engine=engine)
                    with self.subTest(w=w, kind=kind, engine=engine):
                        self.assertTrue(close(out["m"], pandas_ref("mean", x, t, w_us), 1e3, 1e-12))
                        self.assertTrue(close(out["s"], naive("std", x, t, w_us), 1e3, 1e-9))
                        self.assertTrue(same(out["hi"], pandas_ref("max", x, t, w_us)))
                        self.assertTrue(close(out["e"], pandas_ema(x, t, w_us), 1e3, 1e-13))

    def test_infinities_enter_and_leave_the_window(self):
        t, x = times("gaps", 600, 4), values(600, 4, inf=True)
        out = windows.backtest(t=t, x=x)
        for op in ("sum", "mean", "min", "max"):
            with self.subTest(op=op):
                self.assertTrue(close(out[op], naive(op, x, t, 5 * MIN), 1e3, 1e-12))
        self.assertTrue(np.isinf(out["sum"]).sum() > 3)
        self.assertTrue(np.isfinite(out["sum"].to_numpy()[-100:]).any())  # infinities left; no NaN stays behind

    def test_empty_windows_are_nan_and_the_window_refills(self):
        t = T0 + np.array([0, 1, 2, 10, 10, 11, 30, 31, 32]) * MIN
        x = np.array([1.0, 2.0, np.nan, 4.0, np.nan, np.nan, np.nan, 7.0, 8.0])
        out = windows.backtest(t=t, x=x)
        self.assertTrue(same(out["sum"], [1, 3, 3, 4, 4, 4, np.nan, 7, 15]))
        self.assertTrue(same(out["std"], [np.nan, math.sqrt(0.5), math.sqrt(0.5)] + [np.nan] * 5 + [math.sqrt(0.5)]))
        self.assertTrue(same(out["min"], [1, 1, 1, 4, 4, 4, np.nan, 7, 7]))
        # the EMA carries its value over NaN ticks (as pandas does) and starts at the first value
        self.assertTrue(close(out["ema"], pandas_ema(x, t, 2 * MIN), 1.0, 1e-15))

    def test_window_is_closed_on_the_right(self):
        t = T0 + np.array([0.0, 5 * MIN - 1, 5 * MIN, 5 * MIN, 10 * MIN, 10 * MIN + 1])
        x = np.array([1.0, 10.0, 100.0, 1000.0, 1e4, 1e5])
        got = rolling_window_sum(t, x)
        # at 5min the tick at 0 has left (open on the left); ticks in the same us all count;
        # at 10min the two ticks at exactly 5min have left too
        self.assertTrue(same(got, [1, 11, 110, 1110, 1e4, 1e4 + 1e5]))
        self.assertTrue(same(got, pandas_ref("sum", x, t, 5 * MIN)))


def rolling_window_sum(t, x, engine=None):
    return windows.backtest(t=t, x=x, engine=engine)["sum"].to_numpy()


class Guarantees(unittest.TestCase):
    def test_engines_agree_and_backtest_equals_live_and_warmup(self):
        for kind, T, seed in DATASETS:
            t, x = times(kind, T, seed), values(T, seed, inf=seed == 2)
            ref = windows.backtest(t=t, x=x, engine="python").to_numpy()
            for engine in ENGINES:
                out = windows.backtest(t=t, x=x, engine=engine).to_numpy()
                live = windows.live(engine=engine)
                rows = pd.DataFrame([live.update(t=a, x=b) for a, b in zip(t, x)]).to_numpy()
                warm = windows.live(engine=engine)
                k = T // 3
                head = warm.warmup(t=t[:k], x=x[:k]).to_numpy()
                tail = pd.DataFrame([warm.update(t=a, x=b) for a, b in zip(t[k:], x[k:])]).to_numpy()
                with self.subTest(kind=kind, T=T, engine=engine):
                    self.assertTrue(same(out, ref), "Rust != Python")
                    self.assertTrue(same(rows, ref), "live != backtest")
                    self.assertTrue(same(np.vstack([head, tail]), ref), "warm-up then live != backtest")

    def test_timestamps_from_a_datetime_index_and_datetimes(self):
        t, x = times("gaps", 300, 5), values(300, 5)
        ref = windows.backtest(t=t, x=x).to_numpy()
        idx = pd.to_datetime(t.astype(np.int64), unit="us", utc=True).tz_convert("America/New_York")
        self.assertTrue(same(windows.backtest(pd.DataFrame({"x": x}, index=idx)).to_numpy(), ref))
        live = windows.live()
        rows = [live.update(t=ts.to_pydatetime(), x=v) for ts, v in zip(idx, x)]
        self.assertTrue(same(pd.DataFrame(rows).to_numpy(), ref))

    def test_no_lookahead(self):
        for kind, T, seed in DATASETS:
            t, x = times(kind, T, seed), values(T, seed)
            k = T // 2
            t2 = np.r_[t[:k], t[k - 1] + np.floor(np.cumsum(np.random.default_rng(seed).exponential(MIN, T - k)))]
            x2 = np.r_[x[:k], np.random.default_rng(seed + 9).normal(0, 100, T - k)]
            for engine in ENGINES:
                a = windows.backtest(t=t, x=x, engine=engine).to_numpy()[:k]
                b = windows.backtest(t=t2, x=x2, engine=engine).to_numpy()[:k]
                with self.subTest(kind=kind, engine=engine):
                    self.assertTrue(same(a, b))

    def test_live_state_is_bounded_by_the_window(self):
        """Pairs are evicted as they leave: each deque holds at most the ticks
        inside its window, however long the stream runs."""
        t, x = times("gaps", 20_000, 6), values(20_000, 6, nan=0.0)
        stream = windows.live(engine="python")._stream
        kernels = [f.__self__ for f in stream.rows.fns if getattr(f, "__self__", None) is not None
                   and hasattr(f.__self__, "dq")]
        self.assertEqual(len(kernels), 6)
        in_window = np.arange(len(t)) + 1 - np.searchsorted(t, t - 5 * MIN, side="right")
        peak = 0
        for i, (a, b) in enumerate(zip(t, x)):
            stream.update([a, b])
            sizes = [len(k.dq) for k in kernels]
            peak = max(peak, max(sizes))
            for k in kernels:
                self.assertLessEqual(len(k.dq), in_window[i])
                if not isinstance(k, engine_py.TimeExt):
                    self.assertEqual(len(k.dq), in_window[i])
        self.assertLess(peak, 40)

    def test_accuracy_over_a_long_series(self):
        """Neumaier and pivoted Welford with exact recomputes keep the error at
        machine precision on a high-priced, low-volatility series."""
        T = 100_000
        t = T0 + np.floor(np.cumsum(np.random.default_rng(8).exponential(10e6, T)))
        x = 1e6 + np.random.default_rng(9).normal(0, 1e-3, T)

        @signal
        def f(t: Time, x: Price) -> {"m": Price, "s": Price}:
            return {"m": rolling_mean(x, "10min"), "s": rolling_std(x, "10min")}

        out = f.backtest(t=t, x=x, engine=ENGINES[-1])
        pick = np.arange(T - 2000, T)
        exact_s = np.array([sub_std(x, t, i) for i in pick])
        self.assertLess(np.nanmax(np.abs(out["s"].to_numpy()[pick] / exact_s - 1)), 1e-9)
        exact_m = np.array([sub_mean(x, t, i) for i in pick])
        self.assertLess(np.nanmax(np.abs(out["m"].to_numpy()[pick] / exact_m - 1)), 1e-15)


def _window(x, t, i, w=10 * MIN):
    lo = np.searchsorted(t, t[i] - w, side="right")
    return x[lo:i + 1]


def sub_std(x, t, i):
    v = _window(x, t, i)
    m = math.fsum(v) / len(v)
    return math.sqrt(math.fsum((v - m) ** 2) / (len(v) - 1))


def sub_mean(x, t, i):
    v = _window(x, t, i)
    return math.fsum(v) / len(v)


class Language(unittest.TestCase):
    def test_duration_spellings_compile_to_the_same_window(self):
        params = set()
        for w in ["5min", "300s", "300000ms", "5MIN", minutes(5), dt.timedelta(minutes=5), pd.Timedelta("5min")]:
            @signal
            def f(t: Time, x: Price) -> Price:
                return rolling_mean(x, w)
            params.add(f.ir.nodes[-1].params)

        @signal
        def g(t: Time, x: Price) -> Price:
            return rolling_mean(x, minutes(2) + seconds(180)) + rolling_mean(x, minutes(10) / 2.0)

        params |= {n.params for n in g.ir.nodes if n.op == "trmean"}
        self.assertEqual(params, {(300_000_000.0,)})

    def test_the_single_time_input_or_t(self):
        @signal
        def two(t: Time, u: Time, x: Price) -> {"a": Price, "b": Price}:
            return {"a": rolling_max(x, "5min", t=t), "b": rolling_max(x, "5min", t=u)}

        t = times("edge", 300, 3)
        u = t + 3 * MIN  # a second clock, shifted
        x = values(300, 3)
        out = two.backtest(t=t, u=u, x=x)
        self.assertTrue(same(out["a"], pandas_ref("max", x, t, 5 * MIN)))
        self.assertTrue(same(out["b"], pandas_ref("max", x, u, 5 * MIN)))

    def test_pandas_style_methods(self):
        @signal
        def f(t: Time, x: Price) -> {"r": Price, "e": Price}:
            return {"r": x.rolling("5min").mean(), "e": x.ewm(halflife="2min", times=t).mean()}

        t, x = times("gaps", 300, 1), values(300, 1)
        out = f.backtest(t=t, x=x)
        ref = windows.backtest(t=t, x=x)
        self.assertTrue(same(out["r"], ref["mean"]))
        self.assertTrue(same(out["e"], ref["ema"]))

    def test_zscore_vwap_scan_and_composition(self):
        @signal
        def inner(t: Time, x: Price) -> Price:
            return rolling_mean(x, "5min")

        @signal
        def f(t: Time, x: Price, v: Volume) -> {"z": Ratio, "vwap": Price, "trail": Price, "inner": Price,
                                                "fresh": Bool}:
            hi = rolling_max(x, "30min")
            trail = scan(float("nan"), lambda s: where((s != s) | (hi > s), hi, s - 0.0 * rolling_std(x, "1h")),
                         unit=Price)
            return {"z": zscore(x, "5min"), "vwap": rolling_vwap(x, v, "10min"), "trail": trail,
                    "inner": inner(t, x), "fresh": t - lag(t, 1) < seconds(30)}

        t, x = times("gaps", 400, 2), values(400, 2, nan=0.0) + 100
        v = np.abs(values(400, 3, nan=0.0)) + 1
        ref = f.backtest(t=t, x=x, v=v, engine="python")
        for engine in ENGINES:
            live = f.live(engine=engine)
            rows = pd.DataFrame([live.update(t=a, x=b, v=c) for a, b, c in zip(t, x, v)])
            with self.subTest(engine=engine):
                self.assertTrue(same(f.backtest(t=t, x=x, v=v, engine=engine).to_numpy(), ref.to_numpy()))
                self.assertTrue(same(rows.to_numpy(), ref.to_numpy()))
        m, s = pandas_ref("mean", x, t, 5 * MIN), pandas_ref("std", x, t, 5 * MIN)
        self.assertTrue(close(ref["z"], (x - m) / s, 1e3, 1e-7))
        self.assertTrue(close(ref["vwap"], pandas_ref("sum", x * v, t, 10 * MIN) / pandas_ref("sum", v, t, 10 * MIN),
                              1e3, 1e-12))
        self.assertTrue(same(ref["inner"], windows.backtest(t=t, x=x)["mean"]))

    def test_explain_and_ir(self):
        text = windows.ir.to_text()
        self.assertTrue(text.startswith("weir-ir 4\n"))
        self.assertIn("trmean 2 0 1 1 300000000.0", text)
        self.assertIn("tema 2 0 1 1 120000000.0", text)
        self.assertIn("plus 2 floats per tick inside each of the 6 time windows", windows.explain())

    def test_rust_rejects_bad_durations(self):
        if "rust" not in ENGINES:
            self.skipTest("Rust engine not built")
        good = "weir-ir 3\ninputs 2\nnodes 3\ninput 0 1 0.0\ninput 0 1 1.0\ntrsum 2 0 1 1 {}\noutput 2\n"
        for bad in ("0.0", "-5.0", "1.5", "nan", "inf"):
            with self.subTest(bad=bad), self.assertRaises(Exception):
                _compile_text(good.format(bad))
        _compile_text(good.format("1.0"))
        with self.assertRaises(Exception):  # a time window takes (value, timestamp)
            _compile_text("weir-ir 3\ninputs 1\nnodes 2\ninput 0 1 0.0\ntrsum 1 0 1 5.0\noutput 1\n")


def _compile_text(text):
    import ctypes

    from weir import engine_rust
    lib = engine_rust._load()
    err = ctypes.create_string_buffer(512)
    h = lib.weir_compile(text.encode(), err, len(err))
    if not h:
        raise ValueError(err.value.decode())
    lib.weir_program_free(h)


class Errors(unittest.TestCase):
    def test_a_time_window_needs_a_timestamp(self):
        def no_time(x: Price):
            return rolling_mean(x, "5min")

        def no_time_ema(x: Price):
            return ema(x, halflife="30s")

        def two_times(t: Time, u: Time, x: Price):
            return rolling_sum(x, "5min")

        def computed(t: Time, x: Price):
            return rolling_sum(x, "5min", t=lag(t, 1))

        def not_a_time(t: Time, x: Price):
            return rolling_sum(x, "5min", t=x)

        def t_on_count_window(t: Time, x: Price):
            return rolling_sum(x, 20, t=t)

        for fn in (no_time, no_time_ema, two_times, computed, not_a_time, t_on_count_window):
            with self.subTest(fn.__name__):
                self.assertEqual(codes(fn), ["W0207"])
        with self.assertRaises(WeirError) as cm:
            Signal(no_time)
        self.assertIn("add an input `t: Time`", str(cm.exception))
        self.assertIn("timestamp", weir.explain_error("W0207"))

    def test_bad_windows_and_halflives(self):
        def make(w):
            def bad(t: Time, x: Price):
                return rolling_mean(x, w)
            return bad

        for w in ("5 minutes", " 5 MIN ", "5", "-5min", "0s", "0.5us", "5M", "", minutes(0), seconds(1) / 3.0, Price):
            with self.subTest(w=w):
                self.assertEqual(codes(make(w)), ["W0301"])

        def variable(t: Time, x: Price):
            return rolling_mean(x, t - lag(t, 1))

        def wrong_unit(t: Time, x: Price):
            return rolling_mean(x, minutes(5) / minutes(1) * x / x)

        def both(t: Time, x: Price):
            return ema(x, 20, halflife="1min")

        def numeric_halflife(t: Time, x: Price):
            return ema(x, halflife=30)

        def duration_span(t: Time, x: Price):
            return ema(x, "5min")

        def neither(t: Time, x: Price):
            return ema(x)

        for fn in (variable, both, numeric_halflife, duration_span, neither):
            with self.subTest(fn.__name__):
                self.assertEqual(codes(fn), ["W0301"])
        self.assertEqual(codes(wrong_unit), ["W0301"])

    def test_bools_and_timestamps_cannot_be_averaged(self):
        def boolean(t: Time, x: Price):
            return rolling_sum(x > 0.0, "5min")

        def of_time(t: Time, x: Price):
            return rolling_mean(t, "5min") > t

        self.assertEqual(codes(boolean), ["W0302"])
        self.assertEqual(codes(of_time), ["W0205"])

    def test_count_windows_are_unchanged(self):
        @signal
        def f(t: Time, x: Price) -> Price:
            return rolling_mean(x, 5) + ema(x, 3)

        self.assertEqual([n.op for n in f.ir.nodes if n.op not in ("input", "add")], ["rmean", "ema"])


# --- random programs --------------------------------------------------------
def random_windowed(seed):
    from test_guarantees import gen_num

    def prog(t: Time, a: Ratio, b: Ratio):
        rng = random.Random(seed)
        d = rng.randint(3, 7)
        if seed % 3 != 2:
            return gen_num(rng, [a, b], d, t)
        shared = gen_num(rng, [a, b], d - 1, t)
        return {f"o{j}": gen_num(rng, [a, b, shared], d - 1, t) for j in range(rng.randint(2, 3))}

    return Signal(prog, name=f"windowed_{seed}")


N_RANDOM = int(os.environ.get("WEIR_PROPTEST_N", "300")) // 2


class RandomPrograms(unittest.TestCase):
    def test_guarantees_hold_on_random_programs_with_time_windows(self):
        from test_guarantees import live_mat, mat
        n_time = 0
        for seed in range(N_RANDOM):
            s = random_windowed(seed)
            n_time += any(n.op in engine_py.TIME_OPS for n in s.ir.walk())
            T = [0, 1, 9, 120, 300][seed % 5]
            t = times(KINDS[seed % 4], T, seed)
            a, b = values(T, seed, inf=seed % 7 == 0), values(T, seed + 50)
            ref = mat(s, s.backtest(t=t, a=a, b=b, engine="python"))
            libm = any(n.op in ("log", "exp", "pow") for n in s.ir.walk())
            with self.subTest(seed=seed):
                for engine in ENGINES:
                    out = mat(s, s.backtest(t=t, a=a, b=b, engine=engine))
                    live = s.live(engine=engine)
                    rows = live_mat(s, [live.update(x, y, z) for x, y, z in zip(t, a, b)])
                    self.assertTrue(same(rows, out) if T else rows.size == 0, f"live != backtest\n{s.explain()}")
                    if T:
                        self.assertTrue(same(mat(s, s.live(engine=engine).warmup(t=t, a=a, b=b)), out))
                    if not libm:
                        self.assertTrue(same(out, ref), f"Rust != Python\n{s.explain()}")
                if T > 10:
                    k = T // 2
                    t2 = np.r_[t[:k + 1], t[k] + np.floor(np.cumsum(np.random.default_rng(seed).exponential(MIN, T - k - 1)))]
                    a2 = np.r_[a[:k + 1], np.random.default_rng(seed + 1).normal(0, 9, T - k - 1)]
                    after = mat(s, s.backtest(t=t2, a=a2, b=b, engine=ENGINES[-1]))
                    self.assertTrue(same(after[:, :k + 1], mat(s, s.backtest(t=t, a=a, b=b, engine=ENGINES[-1]))[:, :k + 1]))
        self.assertGreater(n_time, N_RANDOM // 2)


# --- planted bugs -----------------------------------------------------------
# Each is a small, plausible slip in the Python reference kernels; the checks
# above must notice it. (The same bugs were planted by hand in the Rust kernels;
# see the PR description for that run.)
def _open_boundary(self, x, t):
    """Evicts with `<` instead of `<=`: the window becomes [t - w, t]."""
    if _isnan(t):
        return NAN
    edge = t - self.w
    while self.dq and self.dq[0][0] < edge:
        self.dq.popleft()
    if not _isnan(x):
        if self.is_max:
            while self.dq and self.dq[-1][1] <= x:
                self.dq.pop()
        else:
            while self.dq and self.dq[-1][1] >= x:
                self.dq.pop()
        self.dq.append((t, x))
    return self.dq[0][1] if self.dq else NAN


def _evicted_kept(self, x, t):
    """Pops an evicted pair but forgets to subtract it from the running sum
    (the periodic exact recompute hides it only some of the time)."""
    edge = t - self.w
    while self.dq and self.dq[0][0] <= edge:
        self.dq.popleft()  # bug: no `self.acc.add(-v)`
    if not _isnan(x):
        self.dq.append((t, x))
        self.acc.add(x)
    self.since += 1
    if self.since >= len(self.dq):
        self.since = 0
        acc = engine_py._Neumaier()
        for _, v in self.dq:
            acc.add(v)
        self.acc = acc
    if not self.dq:
        return NAN
    s = self.acc.value()
    return s / len(self.dq) if self.mean else s


def _clock_stops_on_nan(self, x, t):
    """Skips the decay on NaN ticks, as if no time had passed (pandas' ignore_na=True)."""
    if not _isnan(x) or not self.started or _isnan(self.m):
        return _real_ema_step(self, x, t)
    self.last = t  # bug: the time since the last valid value is lost
    return self.m


_real_ema_step = engine_py.TimeEma.step
_isnan = engine_py._isnan
NAN = engine_py.NAN


class PlantedBugs(unittest.TestCase):
    def assert_caught(self, patch):
        with patch:
            failures = check_against_references("python")
        self.assertNotEqual(failures, [], "the planted bug went unnoticed")
        return failures

    def test_off_by_one_window_boundary(self):
        failures = self.assert_caught(mock.patch.object(engine_py.TimeExt, "step", _open_boundary))
        self.assertTrue(any(f[0] == "edge" for f in failures))

    def test_evicted_pair_kept_in_the_sum(self):
        self.assert_caught(mock.patch.object(engine_py.TimeSum, "step", _evicted_kept))

    def test_ema_clock_stops_on_nan_ticks(self):
        failures = self.assert_caught(mock.patch.object(engine_py.TimeEma, "step", _clock_stops_on_nan))
        self.assertTrue(all(f[2] == "ema" for f in failures))


if __name__ == "__main__":
    unittest.main()
