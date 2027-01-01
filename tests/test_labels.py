"""Design 0030, phase 1: labels, training sets and the export (LUC-90).

The property that matters most: ``lead`` works in a training set only, and a label can never reach a feature, a
signal, an order, a filter, a saved file or a backtest. So most of this file tries to get one there:

- a label through **every op** the compiler knows (the list is checked against the compiler's own), into a feature, and
  carried out of the training set into a ``@signal``, every field of ``Orders`` and a portfolio's weights;
- what lowers a label (``lag`` past its horizon) and what doesn't (one row less, ``diff``, a cross-section on a sparse
  panel, ``lead`` of a label);
- every way to run, save or sweep a training set.

Then what a label's value is. The oracle follows the design's definition (§3.2), without the rewrite's code: the same
expression written by hand as a causal signal, run row by row, moved back with pandas. And when it is known: changing
every value after a label's ``known_at`` must leave it as it was, and changing the row it ends on must not.
"""

import os
import random
import sys
import unittest
import unittest.mock
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "python"), HERE]

import weir  # noqa: E402
from test_guarantees import gen_num  # noqa: E402
from weir import (AdjustedPrice, Bool, Category, Events, Orders, Price, Ratio, Time, TrainingSet, Volume,  # noqa: E402
                  Weights, adjusted, cs_mean, cs_rank, cs_zscore, diff, ema, ffill, fillna, from_entry, isnan, lag,
                  lead, limit, log_return, portfolio, rolling_mean, rolling_std, scan, signal, stop, strategy,
                  timeframe, training_set, units, where)
from weir import compiler, expr  # noqa: E402
from weir.diagnostics import WeirError, WeirWarning  # noqa: E402
from weir.labels import fwd_return, triple_barrier  # noqa: E402

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])


def codes(thunk) -> list:
    try:
        thunk()
    except WeirError as e:
        return [d.code for d in e.diagnostics]
    return []


def error(thunk):
    try:
        thunk()
    except WeirError as e:
        return e
    raise AssertionError("no WeirError")


def underlined(d) -> str:
    import linecache
    assert d.loc is not None and d.loc.lineno == d.loc.end_lineno, d
    return linecache.getline(d.loc.filename, d.loc.lineno)[d.loc.col:d.loc.end_col]


def bars(n, seed=0, start="2024-01-01", freq="D", tz="UTC"):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open = close * np.exp(rng.normal(0, 0.004, n))
    return pd.DataFrame({"open": open, "high": np.maximum(open, close) * 1.002, "low": np.minimum(open, close) * 0.998,
                         "close": close, "volume": rng.lognormal(6, 0.5, n)},
                        index=pd.date_range(start, periods=n, freq=freq, tz=tz))


def gone(df):
    """``df``, an instrument that delists on its last row: the data says so, or nothing does."""
    return df.assign(_delist=np.r_[np.zeros(len(df) - 1), 1.0])


def long(**lanes):
    df = pd.concat(lanes, names=["instrument", "timestamp"]).swaplevel()
    if "_delist" in df:
        df["_delist"] = df["_delist"].fillna(0.0)
    return df.sort_index(level=0, kind="stable", sort_remaining=False)


def lane(frame, name, what):
    """One instrument's rows of a training frame's label, those without a known label included, in time order."""
    j = 0 if frame._instruments is None else list(frame._instruments).index(name)
    return (frame._labels if what in frame._labels else frame._known)[what][frame._lane == j]


def known(frame, name, what):
    j = 0 if frame._instruments is None else list(frame._instruments).index(name)
    return frame._known[what][frame._lane == j]


def same(a, b, msg=""):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b), err_msg=msg)
    ok = ~np.isnan(a)
    np.testing.assert_array_equal(a[ok], b[ok], err_msg=msg)


# --- every op, on a label x (a price ahead), a condition c on it, and ordinary values ------------------------
def _tf_free(t, close, x, c, g):
    """name -> a value computed from the label ``x``. Together they use every op a signal can."""
    r = x / close  # a ratio
    return {
        "add": x + close, "sub": close - x, "mul": x * close, "div": close / x, "neg": -x, "abs": abs(x),
        "pow": r ** 1.5, "log": weir.log(r), "exp": weir.exp(r), "sqrt": weir.sqrt(r), "sign": weir.sign(x),
        "floor": weir.floor(r), "ceil": weir.ceil(r), "round": r.round(2), "mod": r % 0.3,
        "gt": x > close, "ge": close >= x, "lt": x < close, "le": close <= x, "eq": x == close, "ne": x != close,
        "and": c & (close > 1), "or": (close > 1) | c, "not": ~c, "isnan": isnan(x), "fillna": fillna(x, 0.0),
        "min": weir.minimum(x, close), "max": weir.maximum(close, x), "clip": weir.clip(r, 0.5, 1.5),
        "where cond": where(c, close, 0.0), "where then": where(close > 1, x, close),
        "where else": where(close > 1, close, x), "where method": close.where(c),
        "lag": lag(x, 2), "diff": diff(x, 9), "pct_change": weir.pct_change(x, 9), "log_return": log_return(x, 9),
        "sum": weir.rolling_sum(x, 3), "mean": rolling_mean(x, 3), "var": weir.rolling_var(x, 3),
        "std": rolling_std(x, 3), "rmin": weir.rolling_min(x, 3), "rmax": weir.rolling_max(x, 3),
        "zscore": weir.zscore(x, 3), "count": weir.rolling_count(c, 3), "highest": weir.highest(x, 3),
        "lowest": weir.lowest(x, 3), "since high": weir.bars_since_highest(x, 3),
        "since low": weir.bars_since_lowest(x, 3), "skew": weir.rolling_skew(r, 5), "kurt": weir.rolling_kurt(r, 5),
        "median": weir.rolling_median(x, 3), "quantile": weir.rolling_quantile(x, 3, 0.2),
        "rank": weir.rolling_rank(x, 3), "cov x": weir.rolling_cov(x, close, 3), "cov y": weir.rolling_cov(close, x, 3),
        "corr": weir.rolling_corr(close, x, 3), "regression": weir.rolling_regression(x, 5).slope,
        "regression slot": weir.rolling_regression(close, 5, x).residual, "meandev": weir.rolling_meandev(x, 3),
        "weighted": weir.rolling_weighted(x, [1, 2, 3]),
        "expanding_mean": weir.expanding_mean(x),
        "expanding_std": weir.expanding_std(x), "ema": ema(x, 3), "ema time": ema(x, halflife="3D", t=t),
        "cumsum": weir.cumsum(x), "cumprod": weir.cumprod(r), "cummax": weir.cummax(x), "cummin": weir.cummin(x),
        "ffill": ffill(x), "bars_since": weir.bars_since(c), "valuewhen cond": weir.valuewhen(c, close),
        "valuewhen value": weir.valuewhen(close > 1, x), "crossover": weir.crossover(close, x),
        "crossunder": weir.crossunder(x, close), "either": weir.either(close > 1, c), "both": weir.both(c, close > 1),
        "time sum": weir.rolling_sum(x, "3D", t=t), "time mean": rolling_mean(x, "3D", t=t),
        "time var": weir.rolling_var(x, "3D", t=t), "time std": rolling_std(x, "3D", t=t),
        "time min": weir.rolling_min(x, "3D", t=t), "time max": weir.rolling_max(x, "3D", t=t),
        "time median": weir.rolling_median(x, "3D", t=t), "time cov": weir.rolling_cov(close, x, "3D", t=t),
        "scan": scan(0.0, lambda s: 0.5 * s + r), "scan latch": scan(False, lambda s: where(c, True, s)),
        "scan slot": scan((0.0, 0.0), lambda a, b: (a + 1.0, b + r))[1],
        "scan first": scan((0.0, 0.0), lambda a, b: (a + 1.0, b + r))[0],
        "nested scan": scan(0.0, lambda s: s + scan(0.0, lambda q: q + r)),
        "cs_rank": cs_rank(x), "cs_mean": cs_mean(x), "cs_demean": weir.cs_demean(r), "cs_zscore": cs_zscore(r),
        "cs_count": weir.cs_count(x), "cs_sum": weir.cs_sum(x), "cs_top": weir.cs_top(x, 1),
        "cs_bottom": weir.cs_bottom(x, 1), "cs by": cs_rank(x, by=g), "cs of mean": cs_rank(rolling_mean(x, 3)),
        # design 0024's
        "cs_quantile": weir.cs_quantile(x, 0.3), "cs_std": weir.cs_std(r), "cs_winsorize": weir.cs_winsorize(r, 0.2),
        "cs_bucket": where(weir.cs_bucket(x, 2) == 2, 1.0, 0.0), "cs_reg": weir.cs_residual(r, close),
        "cs_reg slot": weir.cs_regression(close, r).fitted, "cs by bucket": cs_rank(x, by=weir.cs_bucket(close, 2)),
        "lead": lead(x, 2), "hour": weir.hour(t) * r, "rolling obj": x.rolling(3).mean(),
        "ewm obj": x.ewm(span=3, adjust=False).mean(), "rsi": weir.ta.rsi(x, 5), "sma": weir.ta.sma(x, 5),
    }


def _ticked(x, close):
    """The ops of a price on a tick grid."""
    return {"iadd": x + close, "isub": close - x, "imul": 2 * x, "icumsum": weir.cumsum(x),
            "irsum": weir.rolling_sum(x, 3), "t2p": weir.as_float(x), "p2t": weir.retick(weir.as_float(x), 0.01, "nearest")}


def every_op() -> dict:
    """name -> how to build it, found by tracing the lists above once."""
    names = {}

    @training_set
    def probe(t: Time, close: Price, tick: Price(tick=0.01), g: Category):
        x = lead(close, 7)
        for k in _tf_free(t, close, x, x > close, g):
            names[k] = "plain"
        for k in _ticked(lead(tick, 7), tick):
            names[k] = "ticked"
        return TrainingSet({"m": close / lag(close, 1)}, {"y": x / close})
    return names


def build(kind, name, t, close, tick, g):
    x = lead(close, 7)
    return (_tf_free(t, close, x, x > close, g) if kind == "plain" else _ticked(lead(tick, 7), tick))[name]


def ops_below(e) -> set:
    seen, ops, stack = set(), set(), [e]
    while stack:
        n = stack.pop()
        if id(n) in seen:
            continue
        seen.add(id(n))
        ops.add(n.op)
        stack += n.args
        if n.op == "scan":
            stack += n.scan[1]
    return ops


class EveryOp(unittest.TestCase):
    """The taint survives every op: one subtest each, so an op that drops it is named."""

    @classmethod
    def setUpClass(cls):
        cls.names = every_op()

    def test_the_list_has_every_op(self):
        used = set()

        @training_set
        def probe(t: Time, close: Price, tick: Price(tick=0.01), g: Category):
            for name, kind in self.names.items():
                used.update(ops_below(build(kind, name, t, close, tick, g)))
            return TrainingSet({"m": close / lag(close, 1)}, {"y": lead(close, 1) / close})
        # an event's reads, a timeframe's and a strategy's account can't take a label at all (tested below)
        missing = set(compiler.ARITY) - used - {"ev", "evper", "tf", "cs_account"}
        self.assertEqual(missing, set())

    def test_a_label_through_any_op_is_not_a_feature(self):
        for name, kind in self.names.items():
            with self.subTest(op=name):
                def make():
                    @training_set
                    def leaky(t: Time, close: Price, tick: Price(tick=0.01), g: Category):
                        y = build(kind, name, t, close, tick, g)
                        self.assertGreater(y.horizon, 0)
                        return TrainingSet({"m": close / lag(close, 1), "leak": y}, {"y": lead(close, 1) / close})
                self.assertEqual(codes(make), ["W0108"])

    def test_nor_a_signals_output_when_carried_out_of_the_training_set(self):
        for name, kind in self.names.items():
            with self.subTest(op=name):
                out = []

                @training_set
                def source(t: Time, close: Price, tick: Price(tick=0.01), g: Category):
                    out.append(build(kind, name, t, close, tick, g))
                    return TrainingSet({"m": close / lag(close, 1)}, {"y": lead(close, 1) / close})

                def make():
                    @signal
                    def thief(t: Time, close: Price, tick: Price(tick=0.01), g: Category):
                        return out[-1]
                self.assertEqual(codes(make), ["W0108"])

                def several():
                    @signal
                    def thief(t: Time, close: Price, tick: Price(tick=0.01), g: Category):
                        return {"ok": close / lag(close, 1), "leak": out[-1]}
                self.assertEqual(codes(several), ["W0108"])

    def test_as_a_label_it_runs_the_same_on_both_engines(self):
        """Every op but the ones a panel's label can't be compared by eye: values, on two instruments, one of which
        delists, engine against engine, and known seven rows later at the least."""
        a, b = bars(60, 1), bars(45, 2)
        panel = long(A=a.assign(g=1), B=gone(b.assign(g=2)))
        panel["tick"] = panel["close"].round(2)
        for name, kind in self.names.items():
            with self.subTest(op=name):
                @training_set
                def one(t: Time, close: Price, tick: Price(tick=0.01), g: Category):
                    return TrainingSet({"m": close / lag(close, 1)}, {"y": build(kind, name, t, close, tick, g)})
                got = [one.frame(panel, engine=e, bar="1D") for e in ENGINES]
                h = one.horizons["y"]
                self.assertGreaterEqual(h, 5 if name == "lag" else 7)
                for n, rows in (("A", a), ("B", b)):
                    v = lane(got[0], n, "y")
                    self.assertTrue(np.isnan(v[len(rows) - h:]).all(), "a value past the data's end")
                    for other in got[1:]:
                        if name in ("pow", "log", "exp", "log_return", "ema time"):  # libm: an ulp apart
                            np.testing.assert_allclose(lane(other, n, "y"), v, rtol=1e-13)
                        else:
                            same(lane(other, n, "y"), v)
                if name not in ("ne", "lag"):
                    self.assertTrue(np.isfinite(lane(got[0], "A", "y")).any() or name in ("isnan",), "all NaN")


class NothingLeaks(unittest.TestCase):
    """The other ways a label could get where it must not."""

    def steal(self, f=lambda x, close: x):
        """A label taken out of a training set."""
        out = []

        @training_set
        def source(t: Time, open: Price, high: Price, low: Price, close: Price):
            out.append(f(lead(close, 3), close))
            return TrainingSet({"m": close / lag(close, 1)}, {"y": lead(close, 3) / close})
        return out[-1]

    def test_every_field_of_orders(self):
        price, cond, ratio = self.steal(), self.steal(lambda x, c: x > c), self.steal(lambda x, c: x / c)
        fields = {"entry": self.steal(lambda x, c: where(x > c, 1.0, 0.0)), "exit": cond, "stop": price,
                  "target": price, "limit": price, "exit_on_close": cond, "stop from_entry": from_entry(ratio),
                  "target from_entry": from_entry(ratio), "entry_type limit": limit(price),
                  "entry_type stop": stop(price), "cancel": cond}
        import inspect
        for name, v in fields.items():
            field = name.split()[0]
            if field not in inspect.signature(Orders).parameters:
                continue
            with self.subTest(field=name):
                def make():
                    @strategy(size=units(1))
                    def thief(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
                        kw = {"entry": where(close > lag(close, 1), 1.0, 0.0), field: v}
                        if field == "cancel":
                            kw["entry_type"] = limit(close)
                        return Orders(**kw)
                got = codes(make)  # `exit_on_close` has a rule of its own, which refuses it first
                self.assertTrue("W0108" in got or name == "exit_on_close" and got == ["W0106"], got)

    def test_a_size_and_a_portfolios_weights(self):
        ratio = self.steal(lambda x, c: x / c)

        def make():
            @portfolio
            def thief(t: Time, open: Price, high: Price, low: Price, close: Price) -> Weights:
                return Weights(ratio)
        self.assertEqual(codes(make), ["W0108"])

    def test_a_lowered_value_from_a_training_set_is_refused_too(self):
        """``lag(fwd, 3)`` is causal, but its nodes belong to another program's inputs."""
        old = self.steal(lambda x, c: lag(x, 3) / c)
        self.assertEqual(old.horizon, 0)

        def make():
            @signal
            def thief(close: Price):
                return old
        self.assertEqual(codes(make), ["W0108"])

    def test_among_and_on_and_by(self):
        def among():
            @training_set
            def f(close: Price):
                up = lead(close, 1) > close
                return TrainingSet({"r": cs_rank(close, among=up)}, {"y": lead(close, 1) / close})
        e = error(among)
        self.assertEqual([d.code for d in e.diagnostics], ["W0108"])
        self.assertIn("cs_rank(close, among=up)", str(e))

        def among_in_a_label():
            @training_set
            def f(close: Price):
                up = lead(close, 1) > close
                return TrainingSet({"r": cs_rank(close)}, {"y": cs_rank(lead(close, 1) / close, among=up)})
        self.assertEqual(codes(among_in_a_label), ["W0108"])

        def on():
            @training_set
            def f(t: Time, close: Price):
                return TrainingSet({"r": rolling_mean(close, 3, on=lead(close, 1)) / close},
                                   {"y": lead(close, 1) / close})
        self.assertEqual(codes(on), ["W0108"])

    def test_lead_is_an_error_everywhere_else(self):
        def in_signal():
            @signal
            def f(close: Price):
                return lead(close, 5) / close
        e = error(in_signal)
        self.assertEqual([d.code for d in e.diagnostics], ["W0101"])
        self.assertEqual(underlined(e.diagnostics[0]), "lead(close, 5)")
        self.assertIn("make them labels in a `@weir.training_set`", str(e))

        def in_strategy():
            @strategy(size=units(1))
            def f(open: Price, high: Price, low: Price, close: Price) -> Orders:
                return Orders(entry=where(lead(close, 1) > close, 1.0, 0.0))
        self.assertEqual(codes(in_strategy), ["W0101"])

        def helper():
            @signal
            def f(close: Price):
                return fwd_return(close, 5)
        self.assertEqual(codes(helper), ["W0101"])
        self.assertEqual(codes(lambda: lead(3.0, 1)), ["W0101"])

    def test_the_other_ways_to_look_ahead_stay_errors_in_a_training_set(self):
        for name, f in {"lag(-5)": lambda c: lag(c, -5), "shift(-5)": lambda c: c.shift(-5),
                        "diff(-1)": lambda c: diff(c, -1), "c[1]": lambda c: c[1]}.items():
            with self.subTest(name):
                def make():
                    @training_set
                    def g(close: Price):
                        return TrainingSet({"m": close / lag(close, 1)}, {"y": f(close) / close})
                self.assertEqual(codes(make), ["W0101"])

        def back():
            @training_set
            def g(close: Price):
                return TrainingSet({"m": close / lag(close, 1)}, {"y": close.bfill() / close})
        self.assertEqual(codes(back), ["W0103"])

    def test_a_signal_compiled_inside_a_training_set_gets_no_lead(self):
        def nested():
            @training_set
            def f(close: Price):
                @signal
                def inner(close: Price):
                    return lead(close, 1) / close
                return TrainingSet({"m": inner(close)}, {"y": lead(close, 1) / close})
        self.assertEqual(codes(nested), ["W0101"])

    def test_and_lead_stops_working_when_its_function_ends_even_by_an_error(self):
        for body in (lambda c: 1 / 0, lambda c: bool(lead(c, 1) > c)):
            with self.assertRaises((ZeroDivisionError, WeirError)):
                @training_set
                def broken(close: Price):
                    body(close)
            self.assertEqual(expr._TRAINING, [])
            self.assertEqual(codes(lambda: lead(3.0, 1)), ["W0101"])

    def test_a_label_passed_through_another_signal_is_still_a_label(self):
        @signal
        def smooth(close: Price):
            return rolling_mean(close, 3) / close

        def make():
            @training_set
            def f(close: Price):
                return TrainingSet({"m": smooth(lead(close, 2))}, {"y": lead(close, 2) / close})
        self.assertEqual(codes(make), ["W0108"])

    def test_odd_routes_into_a_feature(self):
        """Values that hide the label's size, or that Python copies."""
        import copy
        for name, f in {"times zero": lambda c: lead(c, 1) * 0 + c, "to the power 0": lambda c: (lead(c, 1) / c) ** 0,
                        "is it missing": lambda c: where(isnan(lead(c, 1)), 1.0, 0.0),
                        "copied": lambda c: copy.copy(lead(c, 1)), "deep-copied": lambda c: copy.deepcopy(lead(c, 1) / c),
                        }.items():
            with self.subTest(name):
                def make():
                    @training_set
                    def g(close: Price):
                        return TrainingSet({"x": f(close)}, {"y": lead(close, 1) / close})
                self.assertEqual(codes(make), ["W0108"])

    def test_odd_routes_into_a_program(self):
        x = self.steal()

        def scans(c):
            return scan(0.0, lambda s: s + x / c)

        def built(c):
            return expr.Expr("lead", (c,), (1,), c.ty, None) / c

        def resampled(c):
            return timeframe("1W", bar="1D").last(x) / c
        for name, f, want in (("in a scan's step", scans, "W0108"), ("a node built by hand", built, "W0108"),
                              ("in a timeframe", resampled, "W0109")):
            with self.subTest(name):
                def make():
                    @signal
                    def thief(t: Time, open: Price, high: Price, low: Price, close: Price):
                        return f(close)
                self.assertEqual(codes(make), [want])
        gap = self.steal(lambda a, c: abs(a - c))

        def costs():
            @strategy(size=units(1))
            def thief(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
                return Orders(entry=1.0, costs=weir.Costs(slippage=gap))
        self.assertEqual(codes(costs), ["W0108"])

        def returned():
            @strategy(size=units(1))
            def thief(open: Price, high: Price, low: Price, close: Price):
                return TrainingSet({"m": close / close}, {"y": lead(close, 1) / close})
        self.assertEqual(codes(returned)[0], "W0101")

    def test_the_features_composed_into_a_signal_stay_causal(self):
        """``my_set.features(...)`` inlines them, as any signal; a ``lead`` handed to it is still W0101."""
        ts = simple()

        def make(shift):
            @signal
            def uses(open: Price, close: Price):
                return ts.features(open, lead(close, 1) if shift else close)["mom"]
            return uses
        df = bars(40)
        same(make(False).backtest(df), ts.features.backtest(df)["mom"])
        self.assertEqual(codes(lambda: make(True)), ["W0101"])

    def test_a_training_set_is_not_a_program(self):
        ts = simple()
        df = bars(50)
        for name, f in {"save": lambda: ts.save("x.weir"), "live": lambda: ts.live(), "warmup": lambda: ts.warmup(df),
                        "backtest": lambda: ts.backtest(df),
                        "sweep": lambda: weir.sweep(lambda n: ts, df, grid={"n": [1, 2]}, workers=1),
                        "sweep of it": lambda: weir.sweep(ts, df, grid={"n": [1, 2]}, workers=1),
                        "sweep that records errors": lambda: weir.sweep(lambda n: ts, df, grid={"n": [1, 2]},
                                                                        workers=1, errors="record")}.items():
            with self.subTest(name):
                try:
                    self.assertEqual(codes(f), ["W0110"])
                except ValueError as e:  # an errors= this version doesn't have
                    self.assertIn("errors", str(e))
        self.assertFalse(os.path.exists("x.weir"))

        def called():
            @signal
            def f(open: Price, close: Price):
                return ts(open, close)
        self.assertEqual(codes(called), ["W0110"])

    def test_labels_given_as_data_are_refused(self):
        df = bars(80)
        ts = simple().frame(df, bar="1D")

        @signal
        def reads(p: Ratio):
            return p * 2.0

        @strategy(size=units(1))
        def trades(open: Price, high: Price, low: Price, close: Price, fwd: Ratio) -> Orders:
            return Orders(entry=where(fwd > 0, 1.0, 0.0))
        self.assertEqual(codes(lambda: reads.backtest(p=ts.y["fwd"])), ["W0110"])
        self.assertEqual(codes(lambda: reads.backtest(ts.y.rename(columns={"fwd": "p"}))), ["W0110"])
        self.assertEqual(codes(lambda: trades.backtest(df.loc[ts.y.index], fwd=ts.y["fwd"])), ["W0110"])
        self.assertEqual(codes(lambda: reads.live().warmup(ts.y.rename(columns={"fwd": "p"}))), ["W0110"])
        reads.backtest(p=ts.X["mom"])  # a feature is an ordinary column

        panel = simple().frame(long(A=df, B=bars(80, 1)), bar="1D")
        y = panel.y.rename(columns={"fwd": "p"})
        self.assertEqual(codes(lambda: reads.backtest(y)), ["W0110"])
        self.assertEqual(codes(lambda: reads.live(universe=["A", "B"]).warmup(y)), ["W0110"])

    def test_the_features_are_an_ordinary_signal_without_a_trace_of_the_labels(self):
        """The same function with other labels has the same features program: text, fingerprint, inputs."""
        def make(labels):
            @training_set(name="same")
            def f(t: Time, open: Price, close: Price):
                vol = rolling_std(log_return(close), 5)
                return TrainingSet({"vol": vol, "mom": close / lag(close, 5) - 1}, labels(open, close, vol))
            return f.features
        plain = make(lambda o, c, v: {"y": lead(c, 1) / c})
        rich = make(lambda o, c, v: {"y": cs_rank(fwd_return(adjusted(c), 9) / v), "z": ema(lead(o, 2), 3) / c})
        self.assertEqual(plain.saved_ir(), rich.saved_ir())
        self.assertEqual(plain.event_inputs, [])
        self.assertEqual(rich.event_inputs, [], "the labels' `adjusted()` gave the live program an actions input")
        self.assertNotIn("lead", rich.saved_ir())

        @signal(name="same")
        def by_hand(t: Time, open: Price, close: Price):
            return {"vol": rolling_std(log_return(close), 5), "mom": close / lag(close, 5) - 1}
        self.assertEqual(by_hand.saved_ir(), rich.saved_ir())


def simple(h=5):
    @training_set
    def momentum(open: Price, close: Price):
        return TrainingSet({"mom": close / lag(close, 5) - 1}, {"fwd": fwd_return(open, h, skip=1)})
    return momentum


class Horizons(unittest.TestCase):
    def horizon(self, f):
        got = []

        @training_set
        def probe(t: Time, open: Price, close: Price):
            got.append(f(close, open))
            return TrainingSet({"m": close / lag(close, 1)}, {"y": lead(close, 1) / close})
        return got[-1].horizon

    def test_the_arithmetic(self):
        for want, f in [
                (5, lambda c, o: lead(c, 5)), (7, lambda c, o: lead(lead(c, 5), 2)), (6, lambda c, o: fwd_return(o, 5, 1)),
                (6, lambda c, o: fwd_return(o, 5, skip=1)), (6, lambda c, o: lead(fwd_return(c, 5), 1)),
                (5, lambda c, o: lag(lead(fwd_return(c, 5), 1), 1)), (5, lambda c, o: lead(c, 5) / lead(c, 1)),
                (1, lambda c, o: rolling_mean(lead(c, 1), 5)), (1, lambda c, o: lag(lead(c, 5), 4)),
                (0, lambda c, o: lag(lead(c, 5), 5)), (0, lambda c, o: lag(lead(c, 5), 6)),
                (5, lambda c, o: diff(lead(c, 5), 5)), (5, lambda c, o: lag(lead(c, 5), 5) + lead(c, 5)),
                (5, lambda c, o: cs_rank(lead(c, 5))), (5, lambda c, o: lag(cs_rank(lead(c, 5)), 100)),
                (7, lambda c, o: lead(cs_rank(lead(c, 5)), 2)), (0, lambda c, o: cs_rank(lag(lead(c, 5), 5))),
                (5, lambda c, o: lag(cs_rank(lead(c, 5)) + c / o, 9))]:
            self.assertEqual(self.horizon(f), want)

    def test_a_lowered_label_is_the_past_value_bit_for_bit(self):
        df = bars(200)

        @training_set
        def f(open: Price, close: Price):
            r = log_return(close)
            return TrainingSet({
                "past": lag(fwd_return(close, 5), 5), "later": lag(fwd_return(close, 5), 8),
                "nested": lag(lag(fwd_return(close, 5), 2), 3), "log": lag(fwd_return(close, 5, log=True), 5),
                "mean": lag(rolling_mean(lead(r, 2), 10), 2), "ema": lag(ema(lead(close, 3), 10), 3) / close,
                "scan": lag(scan(0.0, lambda s: 0.9 * s + lead(r, 2)), 2),
                "used": rolling_std(lag(fwd_return(close, 3), 3), 5),
            }, {"y": lead(close, 1) / close, "z": lag(fwd_return(close, 5), 5) * lead(close, 1)})

        @signal
        def g(open: Price, close: Price):
            r = log_return(close)
            return {"past": close / lag(close, 5) - 1, "later": lag(close, 3) / lag(close, 8) - 1,
                    "nested": close / lag(close, 5) - 1, "log": weir.log(close / lag(close, 5)),
                    "mean": rolling_mean(r, 10), "ema": ema(close, 10) / close,
                    "scan": scan(0.0, lambda s: 0.9 * s + r), "used": rolling_std(close / lag(close, 3) - 1, 5)}
        for e in ENGINES:
            pd.testing.assert_frame_equal(f.features.backtest(df, engine=e), g.backtest(df, engine=e), check_exact=True)
            z = f.frame(df, engine=e, bar="1D")._labels["z"]
            same(z, (df.close / df.close.shift(5) - 1) * df.close.shift(-1))
        self.assertEqual(f.features.saved_ir().split("nodes", 1)[1], g.saved_ir().split("nodes", 1)[1])

    def test_one_row_short_is_a_label(self):
        for k in range(1, 6):
            def make():
                @training_set
                def f(close: Price):
                    return TrainingSet({"x": lag(fwd_return(close, 5), k)}, {"y": lead(close, 1) / close})
            self.assertEqual(codes(make), ["W0108"] if k < 5 else [], k)

    def test_a_cross_sectional_label_never_lowers_and_why(self):
        """Lane B trades every other day. ``cs_rank`` of 5-row returns, lagged 5 of A's rows, would hold B's return up to
        10 days on: it is still a label, and B's own path shows the number would be the future's."""
        def make():
            @training_set
            def f(close: Price):
                return TrainingSet({"r": lag(cs_rank(fwd_return(close, 5)), 5)}, {"y": lead(close, 1) / close})
        e = error(make)
        self.assertEqual([d.code for d in e.diagnostics], ["W0108"])
        self.assertIn("never makes a cross-sectional label known", str(e))

        a, b = bars(60, 1), bars(60, 2).iloc[::2]

        @training_set
        def g(close: Price):
            return TrainingSet({"m": close / lag(close, 1)}, {"r": cs_rank(fwd_return(close, 5))})
        first = g.frame(long(A=a, B=b), bar="1D")
        t = 20  # a day both trade
        self.assertEqual(known(first, "A", "r")[t], known(first, "B", "r")[t // 2])
        self.assertEqual(known(first, "A", "r")[t], (a.index[t + 10] + pd.Timedelta("1D")).value / 1000)
        later = b.copy()
        later.iloc[t // 2 + 5] *= [100] * 5 if lane(first, "A", "r")[t] == 2 else [0.01] * 5
        second = g.frame(long(A=a, B=later), bar="1D")  # B's price 10 days on, 5 after A's `lag` would have called it known
        self.assertNotEqual(lane(first, "A", "r")[t], lane(second, "A", "r")[t])


class Refusals(unittest.TestCase):
    """§3.7's compile errors, their spans and their help."""

    def features(self, f, **anns):
        def make():
            @training_set
            def g(t: Time, close: Price, eps: Events(actual=Price, bar="1D")):
                feature, label = f(t, close, eps)
                return TrainingSet({"x": feature}, {"y": label})
        return error(make)

    def test_the_first_mistake_reads_as_the_design_shows(self):
        def make():
            @training_set
            def g(open: Price, close: Price):
                fwd = fwd_return(open, 5, skip=1)
                vol = rolling_std(log_return(close), 20)
                return TrainingSet({"surprise": fwd / vol}, {"y": fwd})
        e = error(make)
        text = str(e)
        self.assertEqual(underlined(e.diagnostics[0]), "fwd / vol")
        self.assertIn("error[W0108]: label leak: a feature is computed from a label", text)
        self.assertIn("reads `fwd`, a label known 6 rows later", text)
        self.assertIn("`lag(fwd, 6)` is known on this row, if the past return is what you meant", text)

    def test_every_leak_is_reported_at_once_at_its_own_span(self):
        def make():
            @training_set
            def g(close: Price):
                fwd = lead(close, 2)
                return TrainingSet({"a": fwd - close, "ok": close / lag(close, 1), "b": rolling_mean(fwd, 3)},
                                   {"y": fwd / close})
        self.assertEqual([underlined(d) for d in error(make).diagnostics], ["fwd - close", "rolling_mean(fwd, 3)"])

    def test_horizons_that_are_not_a_number_of_rows(self):
        for k in (0, -1, 2.5, True, None, "5D", 10 ** 9):
            with self.subTest(k=k):
                def make():
                    @training_set
                    def g(close: Price):
                        return TrainingSet({"m": close / lag(close, 1)}, {"y": lead(close, k) / close})
                self.assertEqual(codes(make), ["W0109"])

                def helper():
                    @training_set
                    def g(close: Price):
                        return TrainingSet({"m": close / lag(close, 1)}, {"y": fwd_return(close, k)})
                self.assertEqual(codes(helper), ["W0109"])

        def series():
            @training_set
            def g(close: Price, n: Ratio):
                return TrainingSet({"m": close / lag(close, 1)}, {"y": lead(close, n) / close})
        self.assertEqual(codes(series), ["W0109"])
        for skip in (-1, 1.5, True, "1D"):
            def skipped():
                @training_set
                def g(close: Price):
                    return TrainingSet({"m": close / lag(close, 1)}, {"y": fwd_return(close, 5, skip=skip)})
            self.assertEqual(codes(skipped), ["W0109"])

    def test_events_and_timeframes(self):
        day = "1D"
        for name, f in {
            "next event": lambda t, c, eps: (c / lag(c, 1), lead(eps.actual, 1) / c),
            "next week": lambda t, c, eps: (c / lag(c, 1), lead(timeframe("1W", bar=day).last(c), 1) / c),
            "mixed": lambda t, c, eps: (c / lag(c, 1), lead(c / timeframe("1W", bar=day).last(c), 1)),
            "aggregated": lambda t, c, eps: (c / lag(c, 1), timeframe("1W", bar=day).last(lead(c, 1)) / c),
            "aggregated so far": lambda t, c, eps: (c / lag(c, 1), timeframe("1W", bar=day).so_far.max(lead(c, 1)) / c),
            "on=": lambda t, c, eps: (c / lag(c, 1), rolling_mean(lead(c, 1), 3, on=timeframe("1W", bar=day)) / c),
            "lag on=": lambda t, c, eps: (c / lag(c, 1), lag(lead(c, 1), 3, on=timeframe("1W", bar=day)) / c),
            "scan on=": lambda t, c, eps: (c / lag(c, 1), scan(0.0, lambda s: s + lead(c, 1) / c,
                                                               on=timeframe("1W", bar=day))),
            "a scan's own state": lambda t, c, eps: (c / lag(c, 1), scan(0.0, lambda s: lead(s, 1) + 1.0) * lead(c, 1)),
        }.items():
            with self.subTest(name):
                self.assertIn("W0109", [d.code for d in self.features(f).diagnostics])
        for name, f in {"new_sum": lambda t, c, eps: (c / lag(c, 1), eps.new_sum(lead(c, 1)) / c),
                        "event clock": lambda t, c, eps: (c / lag(c, 1), rolling_mean(lead(c, 1), 3, on=eps) / c)}.items():
            with self.subTest(name):  # design 0023's own refusal: an event's clock reads the event's fields only
                got = [d.code for d in self.features(f).diagnostics]
                self.assertTrue(set(got) & {"W0224", "W0109"}, got)

    def test_what_a_training_set_must_return(self):
        for name, f in {"a series": lambda c: c / lag(c, 1), "a dict": lambda c: {"m": c / lag(c, 1)},
                        "nothing": lambda c: None,
                        "no labels": lambda c: TrainingSet({"m": c / lag(c, 1)}, {}),
                        "no features": lambda c: TrainingSet({}, {"y": lead(c, 1) / c}),
                        "a number for a label": lambda c: TrainingSet({"m": c / lag(c, 1)}, {"y": 1.0}),
                        "a number for a feature": lambda c: TrainingSet({"m": 1.0}, {"y": lead(c, 1) / c}),
                        "one name twice": lambda c: TrainingSet({"m": c / lag(c, 1)}, {"m": lead(c, 1) / c}),
                        "a bad name": lambda c: TrainingSet({"m": c / lag(c, 1)}, {"5d": lead(c, 1) / c}),
                        }.items():
            with self.subTest(name):
                def make():
                    @training_set
                    def g(close: Price):
                        return f(close)
                self.assertEqual(codes(make), ["W0401"])
        with self.assertRaises(TypeError):
            TrainingSet([1], {})
        with self.assertRaises(TypeError):
            TrainingSet({}, {}).frame(bars(5), bar="1D")

    def test_an_adjusted_level_is_no_label(self):
        def make():
            @training_set
            def g(t: Time, close: Price):
                return TrainingSet({"m": close / lag(close, 1)}, {"y": lead(adjusted(close), 1)})
        self.assertEqual(codes(make), ["W0215"])

    def test_a_restated_table_is_refused_in_labels_as_in_signals(self):
        def make():
            @training_set
            def g(t: Time, close: Price, eps: Events(actual=Price, bar="1D", period=True, vintage="restated")):
                return TrainingSet({"m": close / lag(close, 1)}, {"y": fwd_return(close, 5) * (eps.actual / close)})
        self.assertEqual(codes(make), ["W0220"])


# --- what a label's value is ---------------------------------------------------------------------------------
class TheRewrite(unittest.TestCase):
    N = int(os.environ.get("WEIR_LABELS_N", "60"))

    def test_random_labels_against_the_definition(self):
        """The oracle: the same random expression, each ``lead(x, k)`` written ``lag(x, H - k)``, as an ordinary signal,
        run on each instrument's rows, and moved back ``H`` rows with pandas.

        Where a ``lag`` in the expression lowered its horizon below the longest lead, the oracle reads the longest
        one: the same rows after more missing ones, which can move a running sum's last bits, so those compare close."""
        exact = 0
        for seed in range(self.N):
            rng = random.Random(seed)
            ks = sorted(rng.sample(range(1, 9), 3))
            state = rng.getstate()

            def program(leaves):
                rng.setstate(state)
                out = gen_num(rng, leaves, 3)
                return out if isinstance(out, expr.Expr) else out + 0.0 * leaves[0]

            @training_set(name="labels")
            def f(a: Ratio, b: Ratio):
                y = program([lead(a, ks[0]), lead(b, ks[1]), lead(a, ks[2])])
                return TrainingSet({"m": a - lag(a, 1)}, {"y": y})
            h, longest = f.horizons["y"], ks[-1]

            @signal(name="oracle")
            def g(a: Ratio, b: Ratio):
                return program([lag(x, longest - k) if longest > k else x
                                for x, k in ((a, ks[0]), (b, ks[1]), (a, ks[2]))])
            data = np.random.default_rng(seed)
            lanes = {}
            for name, n in (("A", 70), ("B", 40), ("C", 70)):  # B delists
                x = data.normal(0, 1, (n, 2)).round(data.integers(1, 4))
                x[data.random((n, 2)) < 0.08] = np.nan
                lanes[name] = pd.DataFrame(x, columns=["a", "b"], index=pd.date_range("2024-01-01", periods=n))
            lanes["B"] = gone(lanes["B"])
            lanes["C"] = lanes["C"][np.random.default_rng(seed + 1).random(70) < 0.6]  # C has gaps
            for e in ENGINES:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    got = f.frame(long(**lanes), engine=e, bar="1D")
                    for name, df in lanes.items():
                        df = df[["a", "b"]]
                        padded = pd.concat([df, pd.DataFrame(np.nan, columns=df.columns, index=pd.date_range(
                            "2030-01-01", periods=longest))])
                        want = g.backtest(padded, engine=e).to_numpy()[longest:].copy()
                        want[len(df) - h:] = np.nan  # unknown, whatever the program makes of missing rows
                        if h == longest:
                            same(lane(got, name, "y"), want, f"seed {seed}, {e}, {name}")
                            exact += int(np.isfinite(want).sum())
                        else:
                            np.testing.assert_allclose(lane(got, name, "y"), want, rtol=1e-6, atol=1e-9,
                                                       err_msg=f"seed {seed}, {e}, {name}")
        self.assertGreater(exact, 100 * self.N // 4)

    def test_against_pandas(self):
        """Labels with a pandas spelling of their own: leads, a mean, an ``ewm``, a loop for ``scan``, a time window."""
        df = bars(150).drop(bars(150).index[[20, 21, 60]])
        c, o = df["close"], df["open"]
        r = np.log(c / c.shift(1))

        @training_set
        def f(t: Time, open: Price, close: Price):
            r = log_return(close)
            return TrainingSet({"m": r}, {
                "lead": lead(close, 3) / close - 1, "two": lead(close, 5) / lead(open, 2), "up": lead(close, 5) > close,
                "vol": rolling_std(lead(r, 10), 10), "mean": rolling_mean(lead(r, 4), 5), "ema": ema(lead(r, 1), 5),
                "scan": scan(0.0, lambda s: 0.5 * s + lead(r, 2)), "scaled": fwd_return(close, 5) / rolling_std(r, 10),
                "max": weir.rolling_max(lead(close, 5), 5) / close - 1, "clock": lead(weir.hour(t), 1),
                "week": rolling_mean(lead(r, 2), "7D", t=t), "wait": (lead(t, 1) - t) / weir.days(1)})
        fr = f.frame(df, bar="1D")
        y = {n: pd.Series(v, index=df.index) for n, v in fr._labels.items()}
        same(y["lead"], c.shift(-3) / c - 1)
        same(y["two"], c.shift(-5) / o.shift(-2))
        same(y["up"], (c.shift(-5) > c).astype(float).where(c.shift(-5).notna()))
        same(y["max"], c.rolling(5).max().shift(-5) / c - 1)
        same(y["wait"].dropna(), (df.index[1:] - df.index[:-1]) / pd.Timedelta("1D"))
        np.testing.assert_allclose(y["vol"], r.rolling(10).std().shift(-10), rtol=1e-9)
        np.testing.assert_allclose(y["mean"], r.rolling(5).mean().shift(-4), rtol=1e-9, atol=1e-15)
        np.testing.assert_allclose(y["scaled"], (c.shift(-5) / c - 1) / r.rolling(10).std(), rtol=1e-9)
        # the seed is the first value the causal program sees, r[1], not the first of the shifted series (§3.2)
        np.testing.assert_allclose(y["ema"], r.ewm(span=5, adjust=False).mean().shift(-1), rtol=1e-9, atol=1e-15)
        s, want = 0.0, []
        for v in r:
            s = 0.5 * s + v if v == v else s
            want.append(s if v == v else np.nan)
        np.testing.assert_allclose(y["scan"], pd.Series(want, index=df.index).shift(-2), rtol=1e-12)
        # a time window ends at the label's own row: the leads of the rows in (t - 7 days, t]
        ahead, first = r.shift(-2), df.index[0]
        week = ahead.rolling("7D").mean()
        ok = df.index >= first + pd.Timedelta("9D")
        np.testing.assert_allclose(y["week"][ok], week.where(ahead.notna())[ok], rtol=1e-9, atol=1e-15)

    def test_a_lanes_start_reads_the_definition_not_shifted_leads(self):
        r = pd.Series([1.0, 2.0, 4.0, 8.0, 16.0, 32.0], index=pd.date_range("2024-01-01", periods=6))

        @training_set
        def f(r: Ratio):
            return TrainingSet({"m": r}, {"ema": ema(lead(r, 1), 3), "mean": rolling_mean(lead(r, 1), 3)})
        got = f.frame(pd.DataFrame({"r": r}), bar="1D")._labels
        same(got["ema"], [1.5, 2.75, 5.375, 10.6875, 21.34375, np.nan])  # seeded on r[0] = 1
        shifted = r.shift(-1).ewm(span=3, adjust=False).mean()
        self.assertEqual(shifted.iloc[0], 2.0)                           # the other reading seeds on r[1]
        same(got["mean"], [np.nan, 7 / 3, 14 / 3, 28 / 3, 56 / 3, np.nan])  # warm one row earlier than shifted leads

    def test_a_long_chain_of_ops_does_not_reach_the_recursion_limit(self):
        @training_set
        def f(close: Price):
            x = lead(close, 1) / close
            for _ in range(3000):
                x = x + 1.0
            return TrainingSet({"m": close / lag(close, 1), "past": lag(x, 1)}, {"y": x, "z": cs_rank(x) + 1.0})
        self.assertEqual(f.horizons, {"y": 1, "z": 1})
        self.assertTrue(np.isfinite(f.frame(bars(20), bar="1D").y["y"]).all())


class Panels(unittest.TestCase):
    def test_forward_returns_and_a_delisting(self):
        """A (to the end), B (delists on row 24), by hand: B's last returns end at its last close."""
        a, b = bars(40, 1), bars(25, 2)

        @training_set
        def f(open: Price, close: Price):
            return TrainingSet({"one": close / close}, {
                "c": fwd_return(close, 5), "o": fwd_return(open, 5, skip=1), "log": fwd_return(close, 5, log=True),
                "led": lead(fwd_return(close, 5), 1), "plain": lead(close, 5) / close - 1,
                "filled": fillna(lead(close, 5) / close - 1, 0.0), "of_lead": fwd_return(lead(open, 1), 5)})
        for e in ENGINES:
            fr = f.frame(long(A=a, B=gone(b)), engine=e, bar="1D")
            same(lane(fr, "A", "c"), a.close.shift(-5) / a.close - 1)
            same(lane(fr, "A", "o"), a.open.shift(-6) / a.open.shift(-1) - 1)
            end = b.close.iloc[-1]
            same(lane(fr, "B", "c"), b.close.shift(-5).fillna(end) / b.close - 1)
            same(lane(fr, "B", "o"), b.open.shift(-6).fillna(end) / b.open.shift(-1) - 1)  # none from the last bar
            same(lane(fr, "B", "of_lead"), lane(fr, "B", "o"))
            np.testing.assert_allclose(lane(fr, "B", "log"), np.log(b.close.shift(-5).fillna(end) / b.close), rtol=1e-12)
            same(lane(fr, "B", "led"), (b.close.shift(-5).fillna(end) / b.close - 1).shift(-1))
            same(lane(fr, "B", "plain"), b.close.shift(-5) / b.close - 1)  # only the helper carries the close
            same(lane(fr, "B", "filled"), b.close.shift(-5) / b.close - 1)  # and nothing papers over an unknown one
            self.assertEqual(fr.censored.loc["c"].to_dict(), {"data_end": 5, "delisted": 0})
            self.assertEqual(fr.censored.loc["o"].to_dict(), {"data_end": 6, "delisted": 1})
            self.assertEqual(fr.censored.loc["plain"].to_dict(), {"data_end": 5, "delisted": 5})
            day = pd.Timedelta("1D")
            want = [(b.index[min(i + 5, 24)] + day).value / 1000 for i in range(25)]  # the delisting bar's end
            np.testing.assert_array_equal(known(fr, "B", "c"), want)

    def test_the_data_end_is_unknown_never_shorter(self):
        df = bars(30)
        fr = simple().frame(df, bar="1D")
        self.assertTrue(np.isnan(fr._labels["fwd"][-6:]).all())
        self.assertTrue(np.isfinite(fr._labels["fwd"][:-6]).all())
        self.assertEqual(fr.censored.loc["fwd"].tolist(), [6, 0])
        self.assertEqual(fr.dropped, {"features": 5, "labels": 6})
        self.assertEqual(len(fr.X), 30 - 11)
        self.assertEqual(len(fr.X_all), 25)

    def test_a_delisting_needs_a_close(self):
        @training_set
        def f(open: Price):
            return TrainingSet({"m": open / lag(open, 1)}, {"y": fwd_return(open, 5)})
        f.frame(bars(30), bar="1D")
        f.frame(long(A=bars(30), B=bars(20, 1)), bar="1D")  # rows that stop are no delisting
        with self.assertRaisesRegex(ValueError, "delisting bar's close: add an input `close: Price`"):
            f.frame(long(A=bars(30), B=gone(bars(20, 1))), bar="1D")

    def test_only_the_data_says_that_an_instrument_delisted(self):
        """Rows that stop may be a halt, a download that failed or a session that hasn't come yet. Without `_delist` the last
        labels are unknown, never shorter."""
        a, b = bars(40, 1), bars(25, 2)

        @training_set
        def f(open: Price, high: Price, low: Price, close: Price):
            tb = triple_barrier(open, high, low, upper=1.0, lower=0.9, max_bars=5)
            return TrainingSet({"one": close / close}, {"y": fwd_return(close, 5), "tb": tb.ret})
        for e in ENGINES:
            fr = f.frame(long(A=a, B=b), engine=e, bar="1D")
            same(lane(fr, "B", "y"), b.close.shift(-5) / b.close - 1)
            self.assertTrue(np.isinf(known(fr, "B", "y")[-5:]).all())
            self.assertTrue(np.isnan(lane(fr, "B", "tb")[-6:]).all())
            self.assertEqual(fr.censored.loc["y"].to_dict(), {"data_end": 10, "delisted": 0})
        ends = b.close.shift(-5).fillna(b.close.iloc[-1]) / b.close - 1
        one = f.frame(gone(b), bar="1D")  # one instrument, too
        same(one._labels["y"], ends)
        same(f.frame(b, _delist=gone(b)["_delist"].to_numpy(), bar="1D")._labels["y"], ends)
        panel = long(A=a, B=gone(b))
        blank = panel.assign(_delist=panel["_delist"].where(panel["_delist"] == 1.0))  # a blank is no delisting, as live
        wide = {c: panel[c].unstack() for c in ("open", "high", "low", "close", "_delist")}
        for data, kw in ((panel, {}), (blank, {}), (panel.assign(_delist=panel["_delist"] == 1.0), {}), (None, wide)):
            fr = f.frame(data, bar="1D", **kw)
            same(lane(fr, "B", "y"), ends)
            same(lane(fr, "A", "y"), a.close.shift(-5) / a.close - 1)
        early = panel.copy()
        early.loc[(b.index[10], "B"), "_delist"] = 1.0
        with self.assertRaisesRegex(ValueError, "`_delist` is set on row .* of 'B', which has later rows"):
            f.frame(early, bar="1D")
        with self.assertRaisesRegex(ValueError, "`_delist` is set on row 0, which has later rows"):
            f.frame(b.assign(_delist=1.0), bar="1D")

    def test_cross_sectional_labels(self):
        """§3.3: the per-instrument part first, then the comparison at the row's timestamp, once the label of every
        instrument compared there is settled."""
        lanes = {"A": bars(50, 1), "B": bars(50, 2).iloc[::2], "C": gone(bars(30, 3)), "D": bars(40, 4, start="2024-01-11")}
        panel = long(**lanes)
        panel["g"] = panel.index.get_level_values(1).map({"A": 1, "B": 1, "C": 2, "D": 2})

        @training_set
        def f(close: Price, volume: Volume, g: Category):
            fwd = fwd_return(close, 5)
            busy = volume > lag(volume, 1)
            return TrainingSet({"one": close / close}, {
                "fwd": fwd, "rank": cs_rank(fwd), "dem": weir.cs_demean(fwd), "by": cs_mean(fwd, by=g),
                "busy": cs_rank(fwd, among=busy), "z": (cs_rank(fwd) - cs_mean(fwd)) * 2.0,
                "smooth": rolling_mean(cs_rank(fwd), 3), "lagged": lag(cs_rank(fwd), 2), "led": lead(cs_rank(fwd), 2),
                "twice": cs_rank(weir.cs_demean(fwd) * lead(close, 1))})
        for e in ENGINES:
            fr = f.frame(panel, engine=e, bar="1D")
            y = pd.DataFrame(fr._labels, index=fr._index)
            k = pd.DataFrame(fr._known, index=fr._index)
            at = y.groupby(level=0)
            g = panel["g"].reindex(y.index)
            # `fwd` is known when it is settled here (C's last ones end at its last close): the last of those compared
            every = k["fwd"].groupby(level=0).transform("max")
            group = k["fwd"].groupby([y.index.get_level_values(0), g]).transform("max")
            now, now_by = np.isfinite(every), np.isfinite(group)
            self.assertGreater(int((now_by & ~now).sum()), 0)
            self.assertGreater(int((y["fwd"].notna() & ~now).sum()), 5)
            np.testing.assert_allclose(y["rank"], at["fwd"].rank().where(now), rtol=0)
            np.testing.assert_allclose(y["dem"], (y["fwd"] - at["fwd"].transform("mean")).where(now), atol=1e-15)
            np.testing.assert_allclose(y["by"], y["fwd"].groupby([y.index.get_level_values(0), g]).transform("mean")
                                       .where(now_by), atol=1e-15)
            vol = panel["volume"].groupby(level=1).transform(lambda v: v > v.shift(1)).reindex(y.index).astype(bool)
            busy = k["fwd"].where(vol).groupby(level=0).transform("max")  # an instrument left out is not waited for
            np.testing.assert_allclose(y["busy"], y["fwd"].where(vol).groupby(level=0).rank().where(np.isfinite(busy)))
            self.assertGreater(int((y["busy"].notna() & ~now).sum()), 0)
            np.testing.assert_allclose(y["z"], (y["rank"] - at["fwd"].transform("mean")) * 2, atol=1e-13)
            per = y["rank"].groupby(level=1)
            np.testing.assert_allclose(y["lagged"], per.shift(2))
            same(y["led"], per.shift(-2))
            np.testing.assert_allclose(y["smooth"], per.transform(lambda v: v.rolling(3).mean()), atol=1e-14)
            # known when the last instrument compared is: B's five rows are ten days
            np.testing.assert_array_equal(k["rank"], every)
            np.testing.assert_array_equal(k["by"], group)
            np.testing.assert_array_equal(k["busy"][vol], busy[vol])
            self.assertTrue((k["smooth"] >= k["rank"]).all())

    def test_a_comparison_waits_for_every_instrument_in_it(self):
        """By hand: B misses the last two of 8 days, and labels look two rows ahead."""
        d = pd.date_range("2024-01-01", periods=8)
        close = {"A": [100, 101, 103, 102, 105, 104, 107, 108], "B": [100, 103, 102, 104, 103, 109],
                 "C": [100, 102, 101, 106, 107, 105, 109, 108]}
        panel = long(**{n: pd.DataFrame({"close": np.array(c, dtype=float)}, index=d[:len(c)]) for n, c in close.items()})

        @training_set
        def f(close: Price):
            y = fwd_return(close, 2)
            return TrainingSet({"m": close / close}, {
                "y": y, "rank": cs_rank(y), "plain": cs_rank(lead(close, 2) / close), "not_b": cs_rank(y, among=close != 103.0),
                "nested": cs_rank(cs_rank(y) * lead(close, 1)), "papered": fillna(cs_rank(y), 0.0)})

        def look(data):
            with warnings.catch_warnings(record=True) as got:
                warnings.simplefilter("always")
                fr = f.frame(data, bar="1D")
            return fr, {n: pd.Series(v, index=fr._index).unstack() for n, v in fr._labels.items()}, [str(w.message) for w in got]
        # B's labels of 5 and 6 January may still come
        fr, y, said = look(panel)
        for name in ("rank", "plain", "nested", "papered"):
            self.assertTrue(y[name].iloc[4:].isna().all(axis=None), name)
            self.assertTrue(y[name].iloc[:4].notna().all(axis=None), name)
        self.assertEqual(y["rank"].iloc[3].tolist(), [2.0, 3.0, 1.0])
        self.assertEqual(y["not_b"].iloc[4].tolist()[::2], [2.0, 1.0])  # B is left out on the 5th, so not waited for
        self.assertTrue(y["not_b"].iloc[5].isna().all())
        self.assertEqual(y["y"].iloc[4:6].notna().sum().tolist(), [2, 0, 2])
        self.assertEqual(fr.censored.loc["rank"].to_dict(), {"data_end": 10, "delisted": 0})
        self.assertEqual(len(said), 1)
        # delisted: its label ends at its last close, and one written with `lead` never comes, which is settled too
        gone_b = panel.assign(_delist=[float(k == (d[5], "B")) for k in panel.index])
        fr, y, said = look(gone_b)
        self.assertEqual(said, [])
        self.assertEqual(y["rank"].iloc[4].tolist(), [2.0, 3.0, 1.0])
        self.assertEqual(y["rank"].iloc[5].tolist(), [3.0, 1.0, 2.0])
        self.assertEqual(y["plain"].iloc[4].tolist()[::2], [2.0, 1.0])
        self.assertTrue(np.isnan(y["plain"].loc[d[4], "B"]))
        self.assertEqual(fr.censored.loc["plain"].to_dict(), {"data_end": 4, "delisted": 2})
        at = pd.Series(fr._known["plain"], index=fr._index)
        self.assertEqual(at[(d[4], "A")], (d[6] + pd.Timedelta("1D")).value / 1000)
        self.assertTrue(np.isinf(at[(d[4], "B")]))

    def test_an_instrument_that_stops_early_is_named(self):
        @training_set
        def f(close: Price):
            return TrainingSet({"m": close / lag(close, 1)}, {"y": cs_rank(fwd_return(close, 5))})

        @training_set
        def alone(close: Price):
            return TrainingSet({"m": close / lag(close, 1)}, {"y": fwd_return(close, 5)})

        def said(g, bar="1D", **lanes):
            with warnings.catch_warnings(record=True) as got:
                warnings.simplefilter("always")
                g.frame(long(**{n: d[["close", *[c for c in d if c == "_delist"]]] for n, d in lanes.items()}), bar=bar)
            self.assertTrue(all(w.filename == __file__ for w in got))
            return [str(w.message) for w in got]
        a, b, c = bars(60, 1), bars(60, 2), bars(60, 3)
        got = said(f, A=a, B=b.iloc[:40], C=c.iloc[:30])
        self.assertEqual(got, [
            "W0979: 2 of the 3 instruments of `f` stop before the data ends, with no `_delist` (first 'C', after 2024-01-30 "
            "00:00:00+00:00). More of their rows may be missing, so labels that compare them with others are unknown for every "
            "instrument, of 60 timestamps: `y` at 10. If an instrument delisted, say so with a `_delist` column, 1 on its last row and 0 on every other. If "
            "rows are missing, add them"])
        self.assertRegex(said(f, A=a, B=b.iloc[:59])[0], r"^W0979: 1 of the 2 instruments of `f` stops .* \('B', after 2024-02-28")
        self.assertEqual(said(f, A=a, B=gone(b.iloc[:40]), C=gone(c.iloc[:30])), [])
        self.assertRegex(said(f, A=a, B=gone(b.iloc[:40]), C=c.iloc[:30])[0], "^W0979: 1 of the 3")
        self.assertEqual(said(f, A=a, B=b, C=c.iloc[20:]), [])      # all of them end together
        self.assertEqual(said(alone, A=a, B=b.iloc[:40]), [])       # nothing is compared
        # a stock's weekend, or night, while coins trade on
        week = c[c.index.dayofweek < 5]
        sunday = a.index[a.index.dayofweek == 6][-1]
        self.assertEqual(said(f, A=a[:sunday], S=week[:sunday]), [])
        self.assertEqual([m[:5] for m in said(f, A=a, S=week[:sunday - pd.Timedelta("7D")])], ["W0979"])
        hours = bars(24 * 30, 4, freq="1h")
        self.assertEqual(said(f, H=hours, D=bars(30, 5)), [])       # the last day's bar began before the last hour's

    def test_nights_weekends_and_holidays_are_no_stop(self):
        """Session bars beside coins that never stop, and a second exchange, cut at quiet hours: over 99% of the gaps are one
        bar long, and yet no stock stopped. One that ends nine days before does."""
        holidays = pd.DatetimeIndex(["2023-11-23", "2023-12-25", "2024-01-01", "2024-01-15", "2024-02-19"])
        days = pd.bdate_range("2023-11-01", "2024-02-29").difference(holidays)

        def session(opens, closes, freq):
            return days.repeat(len(t := pd.timedelta_range(opens, closes, freq=freq, closed="left"))) + pd.TimedeltaIndex(
                np.tile(t.to_numpy(), len(days)))

        @training_set
        def f(close: Price):
            return TrainingSet({"m": close / close}, {"y": cs_rank(fwd_return(close, 3))})

        def said(cut, bar, **lanes):
            panel = long(**{n: pd.DataFrame({"close": 100.0 + np.arange(len(ix)) % 7}, index=ix) for n, ix in lanes.items()})
            with warnings.catch_warnings(record=True) as got:
                warnings.simplefilter("always")
                f.frame(panel[panel.index.get_level_values(0) < cut], bar=bar)
            return [str(w.message)[:5] for w in got]
        for bar in ("5min", "15min", "30min", "1h"):
            new_york, coin = session("14h30min", "21h", bar), pd.date_range("2023-11-01 00:30", "2024-02-29", freq=bar)
            sydney = session("-1h30min", "5h", bar)  # opens the day before, in UTC
            for name, cut in (("a night", "2024-02-15 04:00"), ("Friday evening", "2024-02-16 23:00"), ("Sunday", "2024-02-18 12:00"),
                              ("a holiday Monday", "2024-02-19 18:00"), ("before Tuesday's open", "2024-02-20 14:30")):
                with self.subTest(bar=bar, cut=name):
                    self.assertEqual(said(cut, bar, S=new_york, C=coin), [])
                    self.assertEqual(said(cut, bar, S=sydney, C=coin), [])
            for stock in (new_york, sydney):
                self.assertEqual(said("2024-02-20 14:30", bar, S=stock[stock < "2024-02-11"], C=coin), ["W0979"])
        for bar in ("1min", "5min"):
            london, new_york = session("8h", "16h30min", bar), session("14h30min", "21h", bar)
            self.assertEqual(said("2024-02-15 19:00", bar, L=london, N=new_york), [])  # London has closed
        minutes = pd.date_range("2024-02-01 00:30", "2024-02-20", freq="1min")
        self.assertEqual(said("2024-02-18 12:00", "1min", S=session("14h30min", "21h", "1min")[-390 * 18:], C=minutes), [])

    def test_a_stop_costs_a_label_only_what_it_must(self):
        """B stops after 100 of 1,000 days. A rank smoothed over 3 rows is lost while those 3 rows hold a lost one, a filled
        one until the next rank, and an `ema` for good; and the warning counts each label's own loss."""
        @training_set
        def f(close: Price):
            q = cs_rank(fwd_return(close, 5))
            return TrainingSet({"m": close / close}, {
                "rank": q, "roll": rolling_mean(q, 3), "ema": ema(q, 3), "ff": ffill(q), "led": lead(q, 2)})
        a, b, c = (bars(1000, k)[["close"]] for k in (1, 2, 3))

        def unknown(engine="python", **lanes):
            with warnings.catch_warnings(record=True) as got:
                warnings.simplefilter("always")
                fr = f.frame(long(**lanes), bar="1D", engine=engine)
            return {n: np.flatnonzero(np.isnan(lane(fr, "A", n))).tolist() for n in f.labels}, fr, [str(w.message) for w in got]
        end = list(range(995, 1000))
        gone_b, _, said = unknown(A=a, B=gone(b.iloc[:100]), C=c)
        self.assertEqual(gone_b, {"rank": end, "roll": [0, 1, *end], "ema": end, "ff": end, "led": [993, 994, *end]})
        self.assertEqual(said, [])
        for e in ENGINES:
            got, fr, said = unknown(e, A=a, B=b.iloc[:100], C=c)
            self.assertEqual(got, {"rank": [*range(95, 100), *end], "roll": [0, 1, *range(95, 102), *end],
                                   "ema": list(range(95, 1000)), "ff": [*range(95, 100), *end],
                                   "led": [*range(93, 98), 993, 994, *end]})
            self.assertEqual(len(said), 1)
            self.assertIn("unknown for every instrument, of 1,000 timestamps: `ema` at 900, `roll` at 7, `rank` at 5, and 2 more "
                          "labels. If", said[0])
        # what is known is what it is with B delisted, but for the ranks that B's last labels are in
        whole = f.frame(long(A=a, B=gone(b.iloc[:100]), C=c), bar="1D")
        for n in ("rank", "roll", "ff"):
            x, y = lane(fr, "A", n), lane(whole, "A", n)
            same(np.where(np.isnan(x), np.nan, y), x, n)

    def test_when_a_window_or_a_fill_is_known(self):
        """Against loops: a window is known when its last row is, `ffill` when every row since the one it holds is."""
        from types import SimpleNamespace

        from weir import labels
        carried, rng = labels._KnownAt._carried, np.random.default_rng(0)
        for _ in range(400):
            n, w, span = int(rng.integers(1, 60)), int(rng.integers(1, 70)), float(rng.integers(1, 30))
            known = np.where(rng.random(n) < 0.1, np.inf, rng.integers(0, 50, n) * 1.0)
            us, fills = np.cumsum(rng.integers(0, 4, n)) * 1.0, (rng.random(n) < 0.6) & np.isfinite(known)
            rows = range(n)

            def look(op, *params):
                return carried(SimpleNamespace(op=op, params=params), known.copy(), us, fills if op == "ffill" else False)
            np.testing.assert_array_equal(look("rmean", w), [known[max(0, i - w + 1): i + 1].max() for i in rows])
            np.testing.assert_array_equal(look("rord", 0.0, w), look("rmean", w))
            np.testing.assert_array_equal(look("trmax", span), [
                max(known[j] for j in range(i + 1) if us[j] > us[i] - span or j == i) for i in rows])
            np.testing.assert_array_equal(look("ema", w), [known[: i + 1].max() for i in rows])
            start = [max((j for j in range(i + 1) if fills[j]), default=0) for i in rows]
            np.testing.assert_array_equal(look("ffill"), [known[start[i]: i + 1].max() for i in rows])

    def test_the_order_of_the_rows_given_does_not_matter(self):
        panel = long(A=bars(40, 1), B=bars(30, 2), C=bars(40, 3).iloc[::3])

        @training_set
        def f(t: Time, open: Price, close: Price):
            week = timeframe("1W", bar="1D")
            return TrainingSet({"m": close / lag(close, 3), "r": cs_rank(close / week.last(close))},
                               {"y": cs_rank(fwd_return(open, 4, 1)), "z": rolling_mean(lead(close, 2), 3)})
        want = f.frame(panel, bar="1D")
        for shuffled in (panel.sort_index(level=1, kind="stable", sort_remaining=False),
                         panel.sort_index(level=0, ascending=False)):
            shuffled = shuffled.groupby(level=1, group_keys=False).apply(lambda d: d.sort_index(level=0))
            got = f.frame(shuffled, bar="1D")
            order = [list(want._instruments).index(i) for i in got._instruments]
            self.assertEqual(order, [0, 1, 2])  # lanes go by first timestamp, then name
            for part in ("X", "y", "t1", "X_all"):
                pd.testing.assert_frame_equal(getattr(got, part), getattr(want, part), check_exact=True)

    def test_a_wide_panel_is_the_same_as_a_long_one(self):
        panel = long(A=bars(40, 1), B=bars(30, 2))
        wide = {c: panel[c].unstack() for c in ("open", "close")}
        a, b = simple().frame(panel[["open", "close"]], bar="1D"), simple().frame(**wide, bar="1D")
        np.testing.assert_array_equal(a.X.to_numpy(), b.X.to_numpy())
        np.testing.assert_array_equal(a.y.to_numpy(), b.y.to_numpy())

    def test_adjusted_prices(self):
        """A 2-for-1 split inside the horizon: the label is the holder's return, the raw one halves. And the live program
        needs no actions when only the labels adjust."""
        df = bars(30)
        df.iloc[15:, :4] /= 2.0
        actions = pd.DataFrame({"effective": [df.index[15]], "known_at": [df.index[10]], "split": [2.0],
                                "cash": [0.0], "roll": [1.0]})

        @training_set
        def f(t: Time, open: Price, close: Price):
            return TrainingSet({"m": close / lag(close, 1)},
                               {"y": fwd_return(adjusted(close), 5), "raw": fwd_return(close, 5)})
        fr = f.frame(df, actions=actions, bar="1D")
        whole = df["close"].copy()
        whole.iloc[15:] *= 2.0
        np.testing.assert_allclose(fr._labels["y"], whole.shift(-5) / whole - 1, atol=1e-12)
        self.assertLess(fr._labels["raw"][12], -0.4)
        f.features.backtest(df)

        @training_set
        def only_features(t: Time, open: Price, close: Price):
            c = adjusted(close)
            return TrainingSet({"m": c / lag(c, 1)}, {"raw": fwd_return(close, 5)})
        for e in ENGINES:
            same(only_features.frame(df, actions=actions, engine=e, bar="1D")._labels["raw"], fr._labels["raw"])
        # and through a delisting: the close carried is the adjusted one
        fr = f.frame(long(A=bars(60, 1), B=gone(df)), actions=actions.assign(instrument="B"), bar="1D")
        np.testing.assert_allclose(lane(fr, "B", "y"), whole.shift(-5).fillna(whole.iloc[-1]) / whole - 1, atol=1e-12)

    def test_a_vendors_adjusted_price(self):
        @training_set
        def f(open: AdjustedPrice, close: AdjustedPrice):
            return TrainingSet({"m": close / lag(close, 1)}, {"y": fwd_return(open, 3, 1)})
        b = bars(20, 2)
        fr = f.frame(long(A=bars(30, 1), B=gone(b)), bar="1D")
        same(lane(fr, "B", "y"), b.open.shift(-4).fillna(b.close.iloc[-1]) / b.open.shift(-1) - 1)

    def test_forward_returns_and_the_index_are_the_researchs(self):
        """`fwd_return(close, k)` is `weir.research.forward_returns(close, k)`, bit for bit, whatever the index holds and
        whatever order a panel's rows are in; it scores a signal the same; and its rows are the signal's."""
        from weir.research import forward_returns, ic_series
        rng = np.random.default_rng(3)
        one = bars(40, 1, tz=None)[["close"]]
        many = pd.concat({n: bars(40, k, tz=None)[["close"]] for k, n in enumerate("ABCD")}, names=["i", "t"]).swaplevel()
        many = many.drop(many.index[rng.choice(160, 12, replace=False)])  # instrument after instrument, with gaps

        @training_set
        def f(close: Price):
            return TrainingSet({"m": close / lag(close, 2)}, {"y": fwd_return(close, 3)})
        days = lambda ix: pd.Index([x.date() for x in ix], dtype=object)
        ways = {"timestamps": lambda ix: ix, "dates": days, "periods": lambda ix: ix.to_period("D"),
                "New York": lambda ix: ix.tz_localize("America/New_York")}
        for name, way in ways.items():
            single = one.set_axis(way(one.index))
            panel = many.set_axis(many.index.set_levels(way(many.index.levels[0]), level=0))
            for df in (single, panel, panel.sort_index()):
                with self.subTest(index=name, rows=len(df)):
                    fr = f.frame(df, bar="25h")
                    y = pd.Series(fr._labels["y"], index=fr._index)
                    want = pd.Series(forward_returns(df["close"], 3), index=df.index)
                    same(y.reindex(df.index), want)
                    signal_ = f.features.backtest(df)["m"]
                    self.assertEqual(type(fr.X.index), type(signal_.index))
                    same(fr.X["m"], signal_.reindex(fr.X.index))
                    self.assertIsInstance(pd.DatetimeIndex(fr.t1["y"]), pd.DatetimeIndex)
                    if df is not single:
                        scores = [ic_series(fwd, horizon=3)(signal_) for fwd in (y, want)]
                        same(*scores)
                        self.assertGreater(np.isfinite(scores[0]).sum(), 20)
        with self.assertRaisesRegex(ValueError, "indexed by instrument, then time"):
            f.frame(many.swaplevel(), bar="1D")
        with self.assertRaisesRegex(ValueError, "newest first"):
            f.frame(one[::-1], bar="1D")
        with self.assertRaisesRegex(ValueError, "2 columns named `_delist`"):
            f.frame(pd.concat([gone(one), gone(one)[["_delist"]]], axis=1), bar="1D")

    def test_dates_by_times_of_day_are_no_panel(self):
        """One instrument's rows indexed by (date, time of day): read as a panel, the next row was the same time a day later,
        and a prediction for 15:30 was known at 01:00. The refusal's own line gives the right index."""
        import datetime as dt
        import re

        from weir.research import forward_returns
        days = pd.date_range("2024-01-01", periods=12)

        @training_set
        def f(close: Price):
            return TrainingSet({"m": close / lag(close, 1)}, {"y": fwd_return(close, 1)})

        def rows(dates, times, names=(None, None)):
            index = pd.MultiIndex.from_product([dates, times], names=names)
            return pd.DataFrame({"close": 100.0 + np.arange(len(index))}, index=index)
        clock = [dt.time(9, 30), dt.time(12, 30), dt.time(15, 30)]
        for name, df, sure in (
                ("times", rows(days, clock), True), ("dates", rows([d.date() for d in days], clock), True),
                ("New York", rows(days.tz_localize("America/New_York"), clock), True),
                ("text", rows(days, ["9:30", "12:30", "15:30"]), True),
                ("durations", rows(days, pd.to_timedelta(["9h", "12h", "15h"])), True),
                ("dates and durations", rows([d.date() for d in days], pd.to_timedelta(["9h", "12h", "15h"])), True),
                ("durations in New York", rows(days.tz_localize("America/New_York"), pd.to_timedelta(["9h", "12h", "15h"])), True),
                ("named", rows(days, [930, 1230, 1530], ("date", "time")), True),
                ("seconds", rows(days, [93000, 123000, 153000], ("date", "bar_time")), True),
                ("numbers", rows(days, [930, 1230, 1530]), False)):
            with self.subTest(name):
                what = "times of day, such as" if sure else "can't tell what the second level of the index holds"
                with self.assertRaisesRegex(ValueError, what) as e:
                    f.frame(df, bar="1h")
                data = df.copy()
                exec(re.search(r"times: `(data\.index = .*)`$", str(e.exception)).group(1), {"pd": pd, "data": data})
                self.assertEqual([(t.hour, t.date()) for t in data.index[:4]],
                                 [(9, days[0].date()), (12, days[0].date()), (15, days[0].date()), (9, days[1].date())])
                self.assertEqual(data.index.tz is None, "New York" not in name)
                fr = f.frame(data, bar="1h")
                if name != "numbers":  # which `forward_returns` doesn't read without a name either
                    same(fr._labels["y"], forward_returns(df["close"], 1))
                self.assertEqual(fr.t1["y"].iloc[0], data.index[2] + pd.Timedelta("1h"))
        for name, times in (("hour", [9, 10, 11]), ("minute", [570, 575, 580])):  # no line, where it isn't certain
            with self.subTest(name), self.assertRaisesRegex(ValueError, "make its index the bars' times, a DatetimeIndex$"):
                f.frame(rows(days, times, ("date", name)), bar="1h")
        york = days.tz_localize("America/New_York")
        for name, dates, times in (("24:00", days, ["09:30", "12:30", "24:00"]), ("mixed", days, ["09:30", "12:30:30", "15:30"]),
                                   ("Z and a zone", york, ["09:30Z", "12:30Z", "15:30Z"]),
                                   ("a clock change", pd.date_range("2024-11-01", periods=5, tz="America/New_York"), ["01:30", "9:30"]),
                                   ("durations over a clock change", pd.date_range("2024-03-08", periods=5, tz="America/New_York"),
                                    pd.to_timedelta(["9h", "12h"])),
                                   ("periods", days.to_period("D"), pd.to_timedelta(["9h", "12h"]))):  # a line would raise
            with self.subTest(name), self.assertRaisesRegex(ValueError, "make its index the bars' times, a DatetimeIndex$"):
                f.frame(rows(dates, times), bar="1h")
        wide = rows(days, clock)["close"].unstack()
        with self.assertRaisesRegex(ValueError, "the tables' columns hold times of day.* give one table indexed by"):
            f.frame(close=wide, bar="1h")
        with self.assertRaisesRegex(ValueError, "times of day"):
            f.frame({"close": wide}, bar="1h")
        # instruments with such names are a panel's once the level says so
        ids = rows(days, [930, 1230, 1530], ("date", "instrument"))
        same(f.frame(ids, bar="1D").y["y"].iloc[:3], np.array([106, 107, 108]) / [103, 104, 105] - 1)
        wide = ids["close"].unstack()
        same(f.frame(close=wide, bar="1D").y["y"].iloc[:3], np.array([106, 107, 108]) / [103, 104, 105] - 1)
        with self.assertRaisesRegex(ValueError, r'can\'t tell .*`data.columns.name = "instrument"`'):
            f.frame(close=wide.rename_axis(columns=None), bar="1D")

    def test_dates_alone_repeated_for_each_bar(self):
        """One instrument indexed by the date, with the time of day in another column or nowhere: the 15:30 bar was known at
        01:00. Refused where it is certain; ticks that share a timestamp are fine."""
        import datetime as dt
        import re
        days = pd.date_range("2024-01-01", periods=12)

        @training_set
        def f(close: Price):
            return TrainingSet({"m": close / lag(close, 1)}, {"y": fwd_return(close, 1)})

        @training_set
        def timed(t: Time, close: Price):
            return TrainingSet({"m": close / lag(close, 1)}, {"y": fwd_return(close, 1)})

        def rows(index, **columns):
            return pd.DataFrame({"close": 100.0 + np.arange(36), **columns}, index=index)
        each = days.repeat(3)
        clock = [dt.time(9, 30), dt.time(12, 30), dt.time(15, 30)] * 12
        for name, df in (
                ("times", rows(each, clock=clock)), ("text", rows(each, at=["9:30", "12:30", "15:30"] * 12)),
                ("numbers", rows(each, time=[930, 1230, 1530] * 12)),
                ("durations", rows(each, since=pd.to_timedelta(["9h", "12h", "15h"] * 12))),
                ("New York", rows(each.tz_localize("America/New_York"), clock=clock)),
                ("date objects", rows(pd.Index([d.date() for d in each], dtype=object), clock=clock)),
                ("another number column", rows(each, clock=clock, volume=[930, 1230, 1530] * 12))):
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, "times of day are missing.*such as 2024-01-01,") as e:
                    f.frame(df, bar="1h")
                data = df.copy()
                exec(re.search(r"time of day: `(data\.index = .*)`$", str(e.exception)).group(1), {"pd": pd, "data": data})
                self.assertEqual([(t.hour, t.date()) for t in data.index[:4]],
                                 [(9, days[0].date()), (12, days[0].date()), (15, days[0].date()), (9, days[1].date())])
                self.assertEqual(data.index.tz is None, name != "New York")
                fr = f.frame(data, bar="1h")
                self.assertEqual(fr.t1["y"].iloc[0], data.index[2] + pd.Timedelta("1h"))
        utc = each.tz_localize("UTC")
        for name, g, df in (  # refused, with no line to give
                ("nothing holds them", f, rows(each)), ("two columns do", f, rows(each, a=clock, b=clock)),
                ("minutes", f, rows(each, minute=[70, 75, 80] * 12)), ("24:00", f, rows(each, at=["9:30", "12:30", "24:00"] * 12)),
                ("mixed", f, rows(each, at=["09:30", "12:30:30", "15:30"] * 12)), ("midnights in UTC", f, rows(utc.tz_convert("America/New_York"))),
                ("a Time column", timed, rows(range(36), t=each)),
                ("a Time column in New York", timed, rows(range(36), t=each.tz_localize("America/New_York")))):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "such as 2024-01-01,.* date and time of day$"):
                g.frame(df, bar="1h")
        minutes = pd.date_range("2024-01-01", periods=12, freq="1min").repeat(3)  # the first is a midnight
        for name, g, df, bar in (
                ("ticks", f, rows(minutes), "1min"), ("ticks in a column", timed, rows(range(36), t=minutes), "1min"),
                ("one row away from midnight", f, rows(each[:-1].append(each[-1:] + pd.Timedelta("1s"))), "1h"),
                ("daily bars, repeated", f, rows(each), "1D"),
                ("one bar a day", f, rows(pd.date_range("2024-01-01", periods=36)), "1h")):
            with self.subTest(name):
                self.assertGreater(len(g.frame(df, bar=bar).X), 30)
        panel = pd.concat({n: rows(each, clock=clock)[["close"]] for n in "AB"}, names=["i", "t"]).swaplevel()
        with self.assertRaisesRegex(ValueError, r"duplicate \(timestamp, instrument\) pair"):  # any repeat, on a panel
            f.frame(panel, bar="1h")

    def said(self, data, bar, **kw):
        @training_set
        def f(close: Price):
            return TrainingSet({"m": close / lag(close, 1)}, {"y": fwd_return(close, 1)})
        if not isinstance(data, pd.DataFrame):
            data = pd.DataFrame({"close": 100.0 + np.arange(len(data)) % 7}, index=data)
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            f.frame(data, bar=bar, **kw)
        self.assertTrue(all(w.filename == __file__ for w in got))
        return [str(w.message) for w in got]

    @staticmethod
    def sessions(freq, days=150):
        """Bars of New York's hours, in UTC: 14:30 to 21:00 on weekdays, with a holiday every 40 days and half days."""
        out = []
        for i, day in enumerate(pd.date_range("2024-01-01", periods=days, freq="B")):
            if i % 40 != 7:
                out.append(pd.date_range(day + pd.Timedelta("14h30min"), day + pd.Timedelta("18h" if i % 40 == 9 else "21h"),
                                         freq=freq, inclusive="left"))
        return out[0].append(out[1:])

    def test_a_bar_too_short_for_the_data(self):
        days, rng = pd.date_range("2024-01-01", periods=200, freq="B"), np.random.default_rng(0)
        months, opens = pd.date_range("2010-01-01", periods=120, freq="MS"), days + pd.Timedelta("14h30min")
        for name, index, bar, usual in (
                ("daily as hourly", days, "1h", "1 day"), ("daily as 12 hours", days, "12h", "1 day"),
                ("daily at the open as hourly", opens, "1h", "1 day"), ("hourly as minutes", self.sessions("1h"), "1min", "1 hour"),
                ("4h as 1h", self.sessions("4h"), "1h", "4 hours"), ("15 minutes as 5", self.sessions("15min"), "5min", "15 minutes"),
                ("weekly as daily", days[::5], "1D", "7 days"), ("months as days", months, "1D", "31 days"),
                ("months as 28 days", months, "28D", "31 days"),
                ("Tokyo's days from midnight as 6 hours", pd.bdate_range("2024-01-01", periods=60, tz="Asia/Tokyo"), "6h", "1 day"),
                ("daily with half the days missing", days[rng.random(200) < 0.5], "1h", "1 day")):
            with self.subTest(name):
                got = self.said(index, bar)
                self.assertEqual([m[:5] for m in got], ["W0978"])
                self.assertIn(f"followed by a longer gap, most often {usual}. If", got[0])
        minutes = self.sessions("1min")
        quiet = {
            **{f"sessions of {b}": (self.sessions(b), b) for b in ("1min", "5min", "15min", "1h", "2h", "4h")},
            **{f"a stock that trades in {p:.1%} of its minutes": (minutes[rng.random(len(minutes)) < p], "1min")
               for p in (0.5, 0.2, 0.1, 0.05, 0.02, 0.005)},
            "daily": (days, "1D"), "daily at the open": (opens, "390min"),
            "in New York": (opens.tz_localize("UTC").tz_convert("America/New_York"), "390min"), "weekly": (days[::5], "7D"),
            **{f"daily at the open in {zone}": (pd.bdate_range("2024-01-01", periods=250, tz=zone) + pd.Timedelta(hours=h), "6h")
               for zone, h in (("Asia/Tokyo", 9), ("Asia/Seoul", 9), ("Australia/Sydney", 10))},  # midnight in UTC
            "months": (months, "31D"), "midnights in New York": (pd.date_range("2024-01-01", periods=300, tz="America/New_York"), "1D"),
            "9 gaps": (days[:10], "1h"),
            "trades": (pd.DatetimeIndex(np.sort(rng.integers(0, 10**12, 3000)).astype("datetime64[us]")), "1s"),
            "months of 31 days as 30, a known miss": (months, "30D")}
        for name, (index, bar) in quiet.items():
            with self.subTest(name):
                self.assertEqual(self.said(index, bar), [])

    def test_a_bar_too_short_for_some_instruments_is_said_once(self):
        panel = long(H=bars(24 * 60, 1, freq="1h"), D=bars(60, 2), E=bars(60, 3))[["close"]]
        got = self.said(panel, "1h")
        self.assertEqual(len(got), 1)
        self.assertRegex(got[0], r"^W0978: a bar of 1 hour looks too short for the data of `f`: 100% of the rows of 'D' are "
                                 r"followed by a longer gap, most often 1 day \(1 more instrument like it\)\. ")
        self.assertEqual(self.said(panel, "1D"), [])

        @training_set
        def declared(t: Time, close: Price):  # the bar can come from the function
            return TrainingSet({"m": close / timeframe("1W", bar="1h").last(close)}, {"y": fwd_return(close, 1)})
        with self.assertWarnsRegex(WeirWarning, "W0978: a bar of 1 hour looks too short for the data of `declared`"):
            declared.frame(bars(60)[["close"]])

    def test_whole_rows_that_repeat(self):
        df = bars(30, 1)[["close", "volume"]]
        twice = df.loc[df.index.repeat(2)]
        got = self.said(twice, "1D")
        self.assertEqual(len(got), 1)
        self.assertRegex(got[0], "^W0930: 30 bars repeat an earlier bar's timestamp, first at 2024-01-01 00:00:00")
        blank = twice.assign(volume=np.nan)
        self.assertEqual([m[:5] for m in self.said(blank, "1D")], ["W0930"])
        some = pd.concat([df, df.iloc[[7, 9]]]).sort_index(kind="stable")
        self.assertRegex(self.said(some, "1D")[0], "^W0930: 2 bars repeat .* first at 2024-01-08")
        ticks = twice.assign(volume=np.arange(60.0))  # one time, other values: trades
        self.assertEqual(self.said(ticks, "1D"), [])
        same_price = df.assign(close=100.0, volume=1.0)  # one value, other times
        self.assertEqual(self.said(same_price, "1D"), [])

    def test_dates_as_whole_numbers_warn_whatever_the_function_reads(self):
        """20240101 counts as 20 seconds after 1970 began. `frame()` reads the rows' times itself, so it says so also for a
        function without a `Time` input, and once for one with it."""
        @training_set
        def timeless(close: Price):
            return TrainingSet({"m": close / lag(close, 1)}, {"y": fwd_return(close, 1)})

        @training_set
        def timed(t: Time, close: Price):
            return TrainingSet({"m": rolling_mean(close, "3D", t=t) / close}, {"y": fwd_return(close, 1)})
        df = long(A=bars(30, 1, tz=None), B=bars(30, 2, tz=None))[["close"]]
        numbers = df.set_axis(df.index.set_levels(df.index.levels[0].strftime("%Y%m%d").astype(int), level=0))
        for f in (timeless, timed):
            for data, kw in ((numbers, {}), (None, {"close": numbers["close"].unstack()})):
                with self.subTest(f=f.name, wide=data is None), warnings.catch_warnings(record=True) as got:
                    warnings.simplefilter("always")
                    f.frame(data, bar="1D", **kw)
                    self.assertEqual([str(w.message)[:5] for w in got], ["W0983"])
                    self.assertIn("dates such as 20240101", str(got[0].message))
                    self.assertEqual(got[0].filename, __file__)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            timeless.frame(df, bar="1D")
            timed.frame(df, bar="1D")

    def test_the_datas_own_warnings_are_said_once(self):
        """A training set runs two programs on the data; what a signal's backtest says of it is said once."""
        def said(run):
            with warnings.catch_warnings(record=True) as got:
                warnings.simplefilter("always")
                run()
            return [str(w.message)[:5] for w in got]

        @training_set
        def f(t: Time, close: Price, eps: Events(actual=Price, bar="1D")):
            return TrainingSet({"e": eps.actual / close}, {"y": fwd_return(close, 2) * (eps.actual / close)})
        df = long(A=bars(30, 1), B=bars(30, 2))
        table = pd.DataFrame({"known_at": [df.index[3][0], df.index[4][0]], "instrument": ["A", "typo"], "actual": [2.0, 3.0]})
        table["known_at"] += pd.Timedelta("1h")
        self.assertEqual(said(lambda: f.features.backtest(df, eps=table)), ["W0918"])
        self.assertEqual(said(lambda: f.frame(df, eps=table, bar="1D")), ["W0918"])
        mixed = bars(30, 1).assign(instrument=["A", "B"] * 15)
        self.assertEqual(said(lambda: simple().features.backtest(mixed)), ["W0939"])
        self.assertEqual(said(lambda: simple().frame(mixed, bar="1D")), ["W0939"])

    def test_ticked_prices(self):
        a, b = bars(40, 1).round(2), bars(25, 2).round(2)

        @training_set
        def f(open: Price(tick=0.01), close: Price(tick=0.01)):
            return TrainingSet({"m": close / lag(close, 1)}, {
                "y": fwd_return(open, 5, 1), "points": lead(close, 3) - close, "led": lead(close, 3),
                "top": weir.rolling_max(lead(close, 3), 3) - close, "cs": cs_mean(lead(close, 3) - close)})
        for e in ENGINES:
            fr = f.frame(long(A=a, B=gone(b)), engine=e, bar="1D")
            same(lane(fr, "A", "y"), a.open.shift(-6) / a.open.shift(-1) - 1)
            same(lane(fr, "B", "y"), b.open.shift(-6).fillna(b.close.iloc[-1]) / b.open.shift(-1) - 1)
            same(lane(fr, "A", "led"), a.close.shift(-3))
            same(lane(fr, "A", "points"), (a.close.shift(-3) - a.close).round(2))
            same(lane(fr, "A", "top"), (a.close.rolling(3).max().shift(-3) - a.close).round(2))


class KnownAt(unittest.TestCase):
    """D7: ``t1`` is when the label is known, no earlier and, for a fixed horizon, no later."""

    @staticmethod
    def program():
        @training_set
        def f(t: Time, open: Price, close: Price):
            r, fwd = log_return(close), fwd_return(open, 4, skip=1)
            return TrainingSet({"one": close / close}, {
                "fwd": fwd, "close": fwd_return(close, 3), "scaled": fwd / rolling_std(r, 5),
                "vol": rolling_std(lead(r, 6), 6), "ema": ema(lead(r, 2), 5), "short": lag(fwd_return(close, 5), 2),
                "scan": scan(0.0, lambda s: 0.8 * s + lead(r, 3)), "rank": cs_rank(fwd), "z": cs_zscore(fwd) * lead(r, 1),
                "smooth": rolling_mean(cs_rank(fwd), 3), "led": lead(cs_rank(fwd), 2),
                "week": rolling_mean(lead(r, 2), "7D", t=t)})
        return f

    def data(self):
        return {"A": bars(60, 1), "B": bars(60, 2).iloc[::2], "C": gone(bars(40, 3))}

    def test_nothing_after_known_at_matters(self):
        f, lanes = self.program(), self.data()
        base = f.frame(long(**lanes), bar="1D")
        rng = np.random.default_rng(0)
        index = base._index
        for cut in (22, 30, 38, 45):
            now = pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta(days=cut)  # the end of row cut - 1
            changed = {}
            for name, df in lanes.items():
                df = df.copy()
                late = df.index + pd.Timedelta("1D") > now
                df.loc[late, ["open", "close"]] *= rng.uniform(0.3, 3.0, (int(late.sum()), 2))
                changed[name] = df
            again = f.frame(long(**changed), bar="1D")
            for name in f.labels:
                with self.subTest(label=name, cut=cut):
                    done = base._known[name] <= now.value / 1000
                    self.assertTrue(done.sum() > 10)
                    same(again._labels[name][done], base._labels[name][done], f"{name}: {index[done][-1]}")
            for name in f.features.output_names:
                pd.testing.assert_frame_equal(again.X_all, base.X_all)

    def test_and_what_happens_at_known_at_does(self):
        """Changing the last row a label reads changes it, so no horizon is longer than it has to be."""
        f, lanes = self.program(), self.data()
        base = f.frame(long(**lanes), bar="1D")
        rows = {n: 0 for n in f.labels}
        for i in range(25, 32):
            t = lanes["A"].index[i]
            changed = {n: df.copy() for n, df in lanes.items()}
            for df in changed.values():
                hit = df.index == t
                df.loc[hit, "open"] *= 1.7
                df.loc[hit, "close"] *= 0.6
            again = f.frame(long(**changed), bar="1D")
            end = (t + pd.Timedelta("1D")).value / 1000
            for n in f.labels:
                at = (base._known[n] == end) & np.isfinite(base._labels[n]) & np.isfinite(again._labels[n])
                rows[n] += int((base._labels[n][at] != again._labels[n][at]).sum())
        for n, k in rows.items():
            self.assertGreater(k, 0, n)

    def test_the_times_by_hand(self):
        df = bars(20)
        fr = simple().frame(df, bar="1D")
        day = pd.Timedelta("1D")
        self.assertEqual(fr.bar, day)
        self.assertEqual(list(fr.t0), list(df.index[5:14]))  # a span opens with its row
        self.assertEqual(list(fr.t0.index), list(df.index[5:14]))
        self.assertEqual(list(fr.t1["fwd"]), list(df.index[11:20] + day))
        self.assertEqual(list(fr.timestamp), list(df.index[5:14]))
        self.assertIsNone(fr.instrument)
        gaps = df.drop(df.index[[8, 9]])
        fr = simple().frame(gaps, bar="1D")
        self.assertEqual(fr.t1["fwd"].iloc[0], gaps.index[5 + 6] + day)  # rows, not days

    def test_the_bar(self):
        df = bars(30, freq="1h")
        self.assertEqual(simple().frame(df, bar="1h").bar, pd.Timedelta("1h"))
        self.assertEqual(simple().frame(df, bar="30min").t1["fwd"].iloc[0], df.index[11] + pd.Timedelta("30min"))
        for bad in ("5 hours", 3600, "0s"):
            with self.assertRaises(ValueError):
                simple().frame(df, bar=bad)

        @training_set
        def f(t: Time, close: Price):
            return TrainingSet({"m": close / timeframe("1D", bar="1h").last(close)}, {"y": fwd_return(close, 2)})
        sparse = df.iloc[::2]
        self.assertEqual(f.frame(sparse).bar, pd.Timedelta("1h"))  # what the program declares, not the spacing
        with self.assertRaisesRegex(ValueError, "declares another bar"):
            f.frame(sparse, bar="2h")
        with self.assertRaisesRegex(ValueError, "needs bar=, the bar's length"):
            simple().frame(df)  # never guessed from the rows' spacing

    def test_rows_need_times(self):
        df = bars(30)
        with self.assertRaisesRegex(ValueError, "needs its rows' times"):
            simple().frame(open=df.open.to_numpy(), close=df.close.to_numpy(), bar="1D")

        @training_set
        def f(t: Time, close: Price):
            return TrainingSet({"m": close / lag(close, 1)}, {"y": fwd_return(close, 2)})
        a = f.frame(df, bar="1D")
        b = f.frame(t=df.index, close=df.close.to_numpy(), bar="1D")
        np.testing.assert_array_equal(a.X.to_numpy(), b.X.to_numpy())
        self.assertEqual(list(a.t1["y"]), list(b.t1["y"]))


class Export(unittest.TestCase):
    def frame(self, **kw):
        return simple().frame(long(A=bars(60, 1), B=bars(45, 2), C=bars(60, 3).iloc[::2]), **kw, bar="1D")

    def test_x_is_the_features_backtest_and_live_bit_for_bit(self):
        lanes = {"A": bars(60, 1), "B": bars(45, 2)}
        ts = simple()
        for e in ENGINES:
            fr = ts.frame(long(**lanes), engine=e, bar="1D")
            back = ts.features.backtest(long(**lanes), engine=e)
            pd.testing.assert_frame_equal(fr.X_all, back.dropna(), check_exact=True)
            pd.testing.assert_frame_equal(fr.X, back.loc[fr.X.index], check_exact=True)
            for name, df in lanes.items():
                live = ts.features.live(engine=e)
                got = pd.DataFrame([live.update(open=r.open, close=r.close) for r in df.itertuples()], index=df.index)
                mine = fr.X_all.xs(name, level=1)
                same(got.loc[mine.index, "mom"], mine["mom"])

    def test_the_parts_line_up_and_share_nothing(self):
        fr = self.frame()
        self.assertFalse(set(fr.X.columns) & set(fr.y.columns))
        for part in (fr.y, fr.t0, fr.t1, fr.timestamp, fr.instrument):
            self.assertTrue(part.index.equals(fr.X.index))
        self.assertEqual(list(fr.instrument), list(fr.X.index.get_level_values(1)))
        self.assertEqual(list(fr.timestamp), list(fr.X.index.get_level_values(0)))
        order = list(zip(fr.timestamp, fr.instrument))
        self.assertEqual(order, sorted(order))  # time, then instrument
        self.assertTrue((fr.t1["fwd"] > fr.t0).all())
        self.assertFalse(fr.X.isna().any().any() or fr.y.isna().any().any())
        X, y = fr.to_numpy()
        np.testing.assert_array_equal(X, fr.X.to_numpy())
        np.testing.assert_array_equal(y, fr.y.to_numpy())
        self.assertFalse(np.isin(y, X).any())
        self.assertIn("rows", repr(fr))
        try:
            import pyarrow  # noqa: F401
        except ImportError:
            return
        a, b = fr.to_arrow()
        self.assertEqual((a.column_names, b.column_names), (["mom"], ["fwd"]))
        np.testing.assert_array_equal(b["fwd"].to_numpy(), y[:, 0])

    def test_polars_and_arrow_data(self):
        try:
            import polars as pl
        except ImportError:
            self.skipTest("polars is not installed")

        @training_set
        def f(t: Time, close: Price):
            return TrainingSet({"m": close / lag(close, 1)}, {"y": fwd_return(close, 2)})
        df = bars(30, tz=None)
        a = f.frame(df, bar="1D")
        b = f.frame(pl.DataFrame({"t": df.index.to_numpy(), "close": df.close.to_numpy()}), bar="1D")
        np.testing.assert_array_equal(a.y.to_numpy(), b.y.to_numpy())

    def test_a_label_brings_its_horizon_to_a_score(self):
        from weir.research import ic_series
        fr = self.frame()
        self.assertEqual(ic_series(fr.y["fwd"]).horizon, 6)
        self.assertEqual(ic_series(fr.y["fwd"], horizon=2).horizon, 2)
        self.assertIsNone(ic_series(pd.Series(fr.y["fwd"].to_numpy(), index=fr.y.index)).horizon)
        self.assertIsNone(ic_series(fr.X["mom"]).horizon)

        def make(n):
            @signal
            def mom(close: Price):
                return cs_rank(close / lag(close, n))
            return mom
        panel = long(**{k: bars(120, i) for i, k in enumerate("ABCDE")})
        y = simple().frame(panel, bar="1D").y["fwd"]
        with warnings.catch_warnings():
            warnings.simplefilter("error", WeirWarning)  # no W0977
            sw = weir.sweep(make, panel, grid={"n": [2, 5]}, score=ic_series(y), workers=1)
        self.assertEqual(sw.horizon, 6)

    def test_the_datas_warnings_come_once(self):
        @training_set
        def f(close: Price):
            return TrainingSet({"r": cs_rank(close)}, {"y": cs_rank(fwd_return(close, 2)), "z": lead(cs_rank(close), 1)})
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            f.frame(long(A=bars(30)), bar="1D")
        self.assertEqual([str(w.message)[:5] for w in got], ["W0902"])
        self.assertEqual(got[0].filename, __file__)

    def test_repr_and_docs(self):
        ts = simple()
        self.assertEqual(ts.horizons, {"fwd": 6})
        self.assertEqual(ts.labels, ("fwd",))
        self.assertIn("fwd (known 6 rows later)", repr(ts))
        self.assertIn("<TrainingSet", repr(TrainingSet({}, {})))
        with self.assertRaises(TypeError):
            ts(1, 2)


class PlantedBugs(unittest.TestCase):
    """Each bug of the design's table (§6) that a patch can plant, and the check above that it breaks."""

    def broken(self, case, *tests):
        """That the named tests of ``case`` fail now."""
        for name in tests:
            res = unittest.TestResult()
            case(name).run(res)
            self.assertTrue(res.failures or res.errors, f"{case.__name__}.{name} missed the bug")

    def infer(self, change):
        real = expr._infer_label

        def bug(e):
            real(e)
            change(e)
        return unittest.mock.patch.object(expr, "_infer_label", bug)

    def test_a_flag_dropped_by_one_op(self):
        for op in ("rmean", "where", "slot", "gt", "cs_rank"):
            def drop(e, op=op):
                if e.op == op:
                    e.horizon, e.pinned, e.leads = 0, None, False
            with self.subTest(op), self.infer(drop):
                self.broken(EveryOp, "test_a_label_through_any_op_is_not_a_feature",
                            "test_nor_a_signals_output_when_carried_out_of_the_training_set")

    def test_lag_lowers_one_row_too_many(self):
        def more(e):
            if e.op == "lag" and e.leads and e.pinned is None:
                e.horizon = max(0, e.horizon - 1)
        with self.infer(more):
            self.broken(Horizons, "test_one_row_short_is_a_label", "test_the_arithmetic")

    def test_lead_of_a_label_forgets_the_labels_own_horizon(self):
        for wrong in (lambda e: int(e.params[0]), lambda e: max(int(e.params[0]), e.args[0].horizon)):
            def forget(e):
                if e.op == "lead":
                    e.horizon = wrong(e)
            with self.infer(forget):
                self.broken(Horizons, "test_the_arithmetic")

    def test_a_cross_sectional_label_lowered(self):
        def unpin(e):
            e.pinned = None
            if e.op == "lag" and e.args[0].horizon:
                e.horizon = max(0, e.args[0].horizon - int(e.params[0]))
        with self.infer(unpin):
            self.broken(Horizons, "test_a_cross_sectional_label_never_lowers_and_why")

    def test_a_lead_allowed_into_a_timeframe(self):
        from weir import labels
        with unittest.mock.patch.object(labels, "refuse_timeframe", lambda e: None):
            self.broken(Refusals, "test_events_and_timeframes")

    def test_the_result_lagged_instead_of_the_leaves(self):
        from weir import labels

        def shifted(self, root, delay, real=labels._Rewrite.__call__):
            return real(self, root, delay) if delay == 0 else labels._lagged(real(self, root, delay), 1)
        with unittest.mock.patch.object(labels._Rewrite, "__call__", shifted):
            self.broken(TheRewrite, "test_random_labels_against_the_definition", "test_against_pandas")

    def test_known_one_row_early(self):
        from weir import labels
        real = labels._KnownAt.of
        with unittest.mock.patch.object(labels._KnownAt, "of", lambda self, e: real(self, e) - self.rows.bar):
            self.broken(KnownAt, "test_nothing_after_known_at_matters", "test_the_times_by_hand")

    def test_a_delisted_instruments_labels_dropped(self):
        from weir import labels
        with unittest.mock.patch.object(labels.Rows, "dead", lambda self, pad: np.zeros(int((self.count + pad).sum()))):
            self.broken(Panels, "test_forward_returns_and_a_delisting")

    def test_a_label_truncated_at_the_data_end(self):
        from weir import labels
        real = labels.Rows.__init__

        def all_delist(self, *a):
            real(self, *a)
            self.delisted = np.ones_like(self.delisted)
        with unittest.mock.patch.object(labels.Rows, "__init__", all_delist):
            self.broken(Panels, "test_the_data_end_is_unknown_never_shorter")


if __name__ == "__main__":
    unittest.main()
