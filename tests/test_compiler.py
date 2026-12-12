"""Front end: unit inference, every error code, and the IR."""

import os
import sys
import unittest

from fractions import Fraction

import numpy as np
import pandas as pd

os.environ["NO_COLOR"] = "1"  # rendering assertions compare plain text
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import (Bool, Notional, Price, Ratio, Volume, WeirError, ema, lag, lead, log, rolling_mean,  # noqa: E402
                  rolling_std, rolling_var, signal, sqrt, vwap, where)
from weir.compiler import Signal  # noqa: E402


def codes(fn) -> list:
    try:
        Signal(fn)
    except WeirError as e:
        return e.codes
    return []


class Units(unittest.TestCase):
    def test_inference(self):
        @signal
        def notional(close: Price, vol: Volume):
            return close * vol

        @signal
        def var(close: Price):
            return rolling_var(close, 10)

        @signal
        def std_from_var(close: Price):
            return sqrt(rolling_var(close, 10))

        @signal
        def vw(close: Price, vol: Volume):
            return vwap(close, vol)

        @signal
        def ret(close: Price):
            return weir.pct_change(close, 5)

        @signal
        def cond(close: Price):
            return close > ema(close, 10)

        self.assertEqual(notional.output_type, Notional)
        self.assertEqual(var.output_type.name, "price^2")
        self.assertEqual(std_from_var.output_type, Price)
        self.assertEqual(vw.output_type, Price)
        self.assertEqual(ret.output_type, Ratio)
        self.assertEqual(cond.output_type, Bool)

    def test_where_with_two_number_branches(self):
        @signal
        def direction(close: Price) -> Ratio:
            up = close > ema(close, 10)
            down = close < ema(close, 10)
            return where(up, 1.0, where(down, -1.0, 0.0))

        out = direction.backtest(close=np.array([1.0, 2.0, 1.0, 1.0]))
        np.testing.assert_array_equal(out, [0.0, 1.0, -1.0, -1.0])

    def test_literals_take_the_other_sides_unit(self):
        @signal
        def f(close: Price) -> Price:
            return close - 1  # 1 is a price here

        @signal
        def g(close: Price) -> Price:
            return 2 * close  # 2 is dimensionless here

        self.assertEqual(f.output_type, Price)
        self.assertEqual(g.output_type, Price)


class Errors(unittest.TestCase):
    def test_lookahead(self):
        def neg_lag(close: Price):
            return lag(close, -1)

        def shift_neg(close: Price):
            return close.shift(-3)

        def use_lead(close: Price):
            return lead(close)

        def full_mean(close: Price):
            return close / close.mean()

        def full_std(close: Price):
            return close / close.std()

        def back_fill(close: Price):
            return close.bfill()

        def fillna_bfill(close: Price):
            return close.fillna(method="bfill")

        def centred(close: Price):
            return close.rolling(5, center=True).mean()

        def index_future(close: Price):
            return close[1]

        self.assertEqual(codes(neg_lag), ["W0101"])
        self.assertEqual(codes(shift_neg), ["W0101"])
        self.assertEqual(codes(use_lead), ["W0101"])
        self.assertEqual(codes(full_mean), ["W0102"])
        self.assertEqual(codes(full_std), ["W0102"])
        self.assertEqual(codes(back_fill), ["W0103"])
        self.assertEqual(codes(fillna_bfill), ["W0103"])
        self.assertEqual(codes(centred), ["W0104"])
        self.assertEqual(codes(index_future), ["W0101"])

    def test_units(self):
        def add(close: Price, vol: Volume):
            return close + vol

        def cmp(close: Price, vol: Volume):
            return vol > close

        def logp(close: Price):
            return log(close)

        def branches(close: Price, vol: Volume):
            return where(close > 0, close, vol)

        def var_vs_price(close: Price):
            return close - rolling_var(close, 10)

        self.assertEqual(codes(add), ["W0201"])
        self.assertEqual(codes(cmp), ["W0202"])
        self.assertEqual(codes(logp), ["W0203"])
        self.assertEqual(codes(branches), ["W0201"])
        self.assertEqual(codes(var_vs_price), ["W0201"])

    def test_windows_and_types(self):
        def float_window(close: Price):
            return rolling_mean(close, 20.5)

        def series_window(close: Price):
            return rolling_mean(close, close)

        def std_of_one(close: Price):
            return rolling_std(close, 1)

        def bool_math(close: Price):
            return (close > 1) + 1

        def python_if(close: Price):
            return close if close > 0 else -close

        def bad_where(close: Price):
            return where(close, close, 0)

        def data_inside(close: Price):
            return close + np.arange(3)

        self.assertEqual(codes(float_window), ["W0301"])
        self.assertEqual(codes(series_window), ["W0301"])
        self.assertEqual(codes(std_of_one), ["W0301"])
        self.assertEqual(codes(bool_math), ["W0302"])
        self.assertEqual(codes(python_if), ["W0304"])
        self.assertEqual(codes(bad_where), ["W0302"])
        self.assertEqual(codes(data_inside), ["W0303"])

    def test_signature(self):
        def no_ann(close):
            return close

        def returns_number(close: Price):
            return 1.0

        def wrong_return(close: Price) -> Ratio:
            return close

        self.assertEqual(codes(no_ann), ["W0402"])
        self.assertEqual(codes(returns_number), ["W0401"])
        self.assertEqual(codes(wrong_return), ["W0403"])

    def test_errors_are_collected_not_cascaded(self):
        def many(close: Price, vol: Volume):
            a = lag(close, -1)
            b = close + vol
            c = a + b  # depends on two broken values: must not add a third error
            return c / log(close)

        self.assertEqual(codes(many), ["W0101", "W0201", "W0203"])

    def test_rendering_points_at_the_expression(self):
        def bad(close: Price, vol: Volume):
            return close + vol

        try:
            Signal(bad)
        except WeirError as e:
            text = str(e)
        self.assertIn("error[W0201]: cannot add `price` and `volume`", text)
        self.assertIn("return close + vol", text)
        self.assertIn("^^^^^^^^^^^ left is price, right is volume", text)
        self.assertIn("help:", text)

    def test_composition_checks_units(self):
        @signal
        def spread(a: Price, b: Price) -> Price:
            return a - b

        @signal
        def uses(close: Price):
            return spread(close, ema(close, 5))

        def misuse(close: Price, vol: Volume):
            return spread(close, vol)

        self.assertEqual(uses.output_type, Price)
        self.assertEqual(codes(misuse), ["W0404"])


class PandasSettings(unittest.TestCase):
    """LUC-115: `rolling(min_periods=)`, `ewm(adjust=)` and other pandas
    settings used to be accepted and ignored. A setting Weir doesn't compute is
    now an error; one that restates what Weir computes still compiles, to the
    same program as without it."""

    def test_min_periods_other_than_the_window_is_refused(self):
        def short_warmup(close: Price):
            return close.rolling(20, min_periods=1).mean()

        def time_window(t: weir.Time, close: Price):
            return close.rolling("5min", min_periods=3).mean()

        def median(close: Price):
            return close.rolling(10, min_periods=5).median()

        for fn in (short_warmup, time_window, median):
            with self.subTest(fn.__name__):
                self.assertEqual(codes(fn), ["W0301"])

    def test_min_periods_restating_the_rule_compiles_the_same(self):
        @signal
        def plain(t: weir.Time, close: Price) -> {"a": Price, "b": Price}:
            return {"a": close.rolling(20).mean(), "b": close.rolling("5min").max()}

        @signal
        def restated(t: weir.Time, close: Price) -> {"a": Price, "b": Price}:
            return {"a": close.rolling(20, min_periods=20).mean(), "b": close.rolling("5min", min_periods=1).max()}

        self.assertEqual(plain.ir, restated.ir)

        @signal
        def numpy_restated(t: weir.Time, close: Price) -> {"a": Price, "b": Price}:
            return {"a": close.rolling(20, min_periods=np.int64(20)).mean(),
                    "b": close.rolling("5min", min_periods=np.float64(1.0)).max()}

        self.assertEqual(plain.ir, numpy_restated.ir)

        def bool_min_periods(t: weir.Time, close: Price):
            return close.rolling("5min", min_periods=True).max()

        self.assertEqual(codes(bool_min_periods), ["W0301"])

    def test_adjust_other_than_what_weir_computes_is_refused(self):
        def span_adjusted(close: Price):
            return close.ewm(span=10, adjust=True).mean()

        def halflife_recursive(t: weir.Time, close: Price):
            return close.ewm(halflife="30s", times=t, adjust=False).mean()

        def alpha(close: Price):
            return close.ewm(alpha=0.1).mean()

        def ewm_min_periods(close: Price):
            return close.ewm(span=10, min_periods=10).mean()

        for fn in (span_adjusted, halflife_recursive, ewm_min_periods):
            with self.subTest(fn.__name__):
                self.assertEqual(codes(fn), ["W0301"])
        self.assertIn("W0301", codes(alpha))

    def test_adjust_restating_what_weir_computes_compiles_the_same(self):
        @signal
        def plain(t: weir.Time, close: Price) -> {"a": Price, "b": Price}:
            return {"a": close.ewm(span=10).mean(), "b": close.ewm(halflife="30s", times=t).mean()}

        @signal
        def restated(t: weir.Time, close: Price) -> {"a": Price, "b": Price}:
            return {"a": close.ewm(span=10, adjust=False).mean(),
                    "b": close.ewm(halflife="30s", times=t, adjust=True).mean()}

        self.assertEqual(plain.ir, restated.ir)

        for mp in (0, 1, np.int64(0), np.float64(1.0)):
            @signal
            def warmup(t: weir.Time, close: Price) -> {"a": Price, "b": Price}:
                return {"a": close.ewm(span=10, min_periods=mp, adjust=np.False_).mean(),
                        "b": close.ewm(halflife="30s", times=t, min_periods=mp, adjust=np.True_).mean()}

            with self.subTest(min_periods=mp):
                self.assertEqual(plain.ir, warmup.ir)

    def test_ignore_na_restating_what_weir_computes_compiles_the_same(self):
        """LUC-127: `ewm(span=)` steps over a NaN (pandas' `ignore_na=True`); `ewm(halflife=, times=)` decays over
        it (pandas' default `ignore_na=False`). Writing that compiles to the same program; the other is refused."""
        @signal
        def plain(t: weir.Time, close: Price) -> {"a": Price, "b": Price}:
            return {"a": close.ewm(span=10).mean(), "b": close.ewm(halflife="30s", times=t).mean()}

        for yes, no in ((True, False), (np.True_, np.False_)):
            @signal
            def restated(t: weir.Time, close: Price) -> {"a": Price, "b": Price}:
                return {"a": close.ewm(span=10, ignore_na=yes).mean(),
                        "b": close.ewm(halflife="30s", times=t, ignore_na=no).mean()}
            self.assertEqual(plain.ir, restated.ir)

        def span_default_na(close: Price):
            return close.ewm(span=10, ignore_na=False).mean()

        def halflife_ignore_na(t: weir.Time, close: Price):
            return close.ewm(halflife="30s", times=t, ignore_na=True).mean()

        def not_a_flag(close: Price):
            return close.ewm(span=10, ignore_na="yes").mean()

        for fn in (span_default_na, halflife_ignore_na, not_a_flag):
            with self.subTest(fn.__name__):
                self.assertEqual(codes(fn), ["W0301"])
        for fn, hint in ((span_default_na, "write `ignore_na=True`"), (halflife_ignore_na, "write `ignore_na=False`")):
            with self.assertRaises(WeirError) as e:
                Signal(fn)
            self.assertIn(hint, str(e.exception))

    def test_ignore_na_matches_pandas(self):
        """The documented equivalences, on data with NaNs: pandas' `ignore_na=True` for a span (NaN on a NaN tick,
        where pandas repeats the average), its default for a half-life."""
        x = np.array([1.0, 2.0, np.nan, np.nan, 4.0, 5.0, np.nan, 7.0])
        us = (np.array([0, 1, 2, 3, 5, 6, 9, 10]) * 1_000_000).astype(np.float64)

        @signal
        def s(t: weir.Time, x: weir.Ratio) -> {"a": weir.Ratio, "b": weir.Ratio}:
            return {"a": x.ewm(span=3).mean(), "b": x.ewm(halflife="1s", times=t).mean()}
        res = s.backtest({"t": us, "x": x})
        xs = pd.Series(x)
        want_a = xs.ewm(span=3, adjust=False, ignore_na=True).mean().where(xs.notna())
        want_b = xs.ewm(halflife="1s", times=pd.to_datetime(us.astype(np.int64), unit="us")).mean()
        np.testing.assert_allclose(res["a"], want_a, rtol=1e-15)
        np.testing.assert_allclose(res["b"], want_b, rtol=1e-12)

    def test_a_positional_ewm_argument_is_refused(self):
        """LUC-127: `x.ewm(10)` is `com=10` in pandas but was `span=10` in Weir; it is refused with both readings."""
        def positional(close: Price):
            return close.ewm(10).mean()

        def positional_and_adjust(close: Price):
            return close.ewm(10, adjust=False).mean()

        for fn in (positional, positional_and_adjust):
            with self.subTest(fn.__name__):
                self.assertEqual(codes(fn), ["W0301"])
        try:
            Signal(positional)
        except WeirError as e:
            text = str(e)
            for part in ("com=10", "span=10", "ewm(span=10)", "ewm(span=21)"):
                self.assertIn(part, text)

        def not_a_span(close: Price):
            return close.ewm(2.5).mean()

        with self.assertRaises(WeirError) as e:
            Signal(not_a_span)
        text = str(e.exception)
        self.assertEqual(e.exception.codes, ["W0301"])  # one error, not a second one about the span
        self.assertIn("ewm(2.5)", text)
        self.assertIn("a whole number from 1 to 999,999,999", text)
        self.assertIn("`com=2.5` is `ewm(span=6)`", text)
        self.assertNotIn("ewm(span=2.5)", text)

        # exact arithmetic, huge values, and values that are no span at all
        for src, parts in (("10**9", ["isn't a valid span", "999,999,999"]),
                           ("499_999_999", ["ewm(span=499999999)", "ewm(span=999999999)"]),
                           ("500_000_000", ["ewm(span=500000000)", "isn't a valid span"]),
                           ("np.float32(10)", ["ewm(span=10)", "ewm(span=21)"]),
                           ("10**400", ["a 401-digit number"]), ("-10**400", ["a 401-digit number"]),
                           ("1e300", ["isn't a valid span"]),
                           ("True", ["`com=c` (at least 0)"]), ("float('nan')", ["`com=c` (at least 0)"]),
                           ("-1", ["`com=c` (at least 0)"])):
            ns = {"Price": Price, "np": np}
            exec(f"def f(close: Price):\n    return close.ewm({src}).mean()", ns)
            with self.subTest(src), self.assertRaises(WeirError) as e:
                Signal(ns["f"])
            self.assertEqual(e.exception.codes, ["W0301"])
            for part in parts:
                self.assertIn(part, str(e.exception))
            self.assertLess(max(len(line) for line in str(e.exception).splitlines()), 400)

        def huge_span(close: Price):
            return close.ewm(span=10**400).mean()

        def huge_fraction(close: Price):
            return weir.rolling_mean(close, Fraction(10**400, 1))

        for fn in (huge_span, huge_fraction):
            with self.subTest(fn.__name__), self.assertRaises(WeirError) as e:
                Signal(fn)
            self.assertEqual(e.exception.codes, ["W0301"])
            self.assertLess(len(str(e.exception)), 1_000)

        @signal
        def keyword(close: Price):
            return close.ewm(span=10).mean()
        self.assertEqual(keyword.ir.nodes[-1].op, "ema")

    def test_the_largest_window_is_the_engines(self):
        """A count (a window, a span, `cs_top`'s n) is 1 to 999,999,999 in the front end, as in the Rust parser: the
        largest compiles and loads in Rust, the next is W0301 (it used to compile, then fail to load)."""
        def at(n):
            def f(close: Price):
                return {"m": weir.rolling_mean(close, n), "e": close.ewm(span=n).mean()}
            return f

        s = Signal(at(999_999_999))
        if weir.engine() == "rust":
            from weir import engine_rust
            engine_rust.RustProgram(s.ir, s.saved_ir())  # loads
        self.assertEqual(codes(at(1_000_000_000)), ["W0301", "W0301"])
        with self.assertRaises(WeirError) as e:
            Signal(at(1_000_000_000))
        self.assertIn("999,999,999", str(e.exception))
        self.assertIn("too large", str(e.exception))

        def far_below(close: Price):
            return weir.rolling_mean(close, -10**400)

        def whole_but_huge(close: Price):
            return weir.rolling_mean(close, 1e9)

        def huge_fraction(close: Price):
            return weir.rolling_mean(close, Fraction(10**400, 1))

        def a_third(close: Price):
            return weir.rolling_mean(close, np.float64(1 / 3))

        def top_far(close: Price):
            return weir.cs_top(close, 10**9)

        for fn, parts in ((far_below, ["a 401-digit number"]), (whole_but_huge, ["too large", "1000000000.0"]),
                          (huge_fraction, ["too large", "a 401-digit number"]), (a_third, ["0.3333333333333333"]),
                          (top_far, ["counts instruments", "999,999,999"])):
            with self.subTest(fn.__name__), self.assertRaises(WeirError) as e:
                Signal(fn)
            self.assertEqual(e.exception.codes, ["W0301"])
            for part in parts:
                self.assertIn(part, str(e.exception))
            self.assertLess(len(str(e.exception)), 1_000)


class IRTests(unittest.TestCase):
    def test_cse_and_const_folding(self):
        @signal
        def f(close: Price):
            m = rolling_mean(close, 20)
            m2 = rolling_mean(close, 20)  # same expression: merged
            return (close - m) / (m2 * (2.0 * 3.0 - 5.0))  # constant folded to 1.0

        ops = [n.op for n in f.ir.nodes]
        self.assertEqual(ops.count("rmean"), 1)
        consts = [n.params[0] for n in f.ir.nodes if n.op == "const"]
        self.assertEqual(consts, [1.0])

    def test_text_roundtrip_shape(self):
        @signal
        def f(close: Price, vol: Volume):
            return vwap(close, vol)

        text = f.ir.to_text()
        self.assertTrue(text.startswith("weir-ir 4\ninputs 2\n"))
        self.assertIn("cumsum 1", text)
        self.assertTrue(text.rstrip().splitlines()[-1].startswith("output "))

    def test_missing_column_suggests_name(self):
        @signal
        def f(close: Price):
            return close

        with self.assertRaises(KeyError) as cm:
            f.backtest({"clsoe": np.ones(3)})
        self.assertIn("did you mean 'clsoe'", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
