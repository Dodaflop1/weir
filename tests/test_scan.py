"""`scan` (recursive state): semantics against plain Python loops, the NaN
rule, nesting, compile errors, and IR validation in the Rust engine."""

import math
import os
import sys
import unittest

import numpy as np

os.environ["NO_COLOR"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import (Bool, Price, Ratio, WeirError, ema, isnan, lag, maximum, minimum, rolling_max,  # noqa: E402
                  rolling_mean, rolling_min, scan, signal, where)
from weir.compiler import Signal  # noqa: E402

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
NAN = float("nan")


def same(a, b) -> bool:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and bool(np.all((np.isnan(a) & np.isnan(b)) | (a.view(np.int64) == b.view(np.int64))))


def prices(T=300, seed=0, nan_frac=0.03):
    rng = np.random.default_rng(seed)
    x = 100 + np.cumsum(rng.normal(0, 1, T))
    x[rng.random(T) < nan_frac] = np.nan
    return x


def codes(fn) -> list:
    try:
        Signal(fn)
    except WeirError as e:
        return e.codes
    return []


def check_all_modes(test, sig, expected, **cols):
    """Python and Rust, backtest and live, all equal to `expected` bit for bit."""
    for engine in ENGINES:
        hist = sig.backtest(engine=engine, **cols)
        live = sig.live(engine=engine)
        names = [n for n, _ in sig.inputs]
        ticks = [live.update(*row) for row in zip(*(cols[n] for n in names))]
        with test.subTest(engine=engine):
            test.assertTrue(same(hist, expected), f"{engine} backtest\n{sig.explain()}")
            test.assertTrue(same(ticks, expected), f"{engine} live\n{sig.explain()}")


class Semantics(unittest.TestCase):
    def test_latch_matches_python_loop(self):
        @signal
        def latch(close: Price) -> Bool:
            low = close < rolling_min(lag(close, 1), 5)
            high = close > rolling_max(lag(close, 1), 5)
            return scan(False, lambda zone: where(low, True, where(high, False, zone)))

        x = prices()  # oracle below: the same rule written as an ordinary loop
        prev = np.concatenate([[np.nan], x[:-1]])
        expected, zone = [], 0.0
        for t in range(len(x)):
            win = prev[max(0, t - 4):t + 1]
            if t < 5 or np.isnan(win).any() or np.isnan(x[t]):
                expected.append(NAN)  # a NaN input: output NaN, keep the state
                continue
            if x[t] < win.min():
                zone = 1.0
            elif x[t] > win.max():
                zone = 0.0
            expected.append(zone)
        check_all_modes(self, latch, np.array(expected), close=x)

    def test_trailing_stop_with_two_state_variables(self):
        @signal
        def trail(close: Price, atr: Price) -> Price:
            up, dn = close - 3.0 * atr, close + 3.0 * atr

            def step(stop, trend):
                long_ = trend > 0.0
                new_stop = where(long_, maximum(stop, up), minimum(stop, dn))
                flip_dn = long_ & (close < new_stop)
                flip_up = ~long_ & (close > new_stop)
                return (where(flip_dn, dn, where(flip_up, up, new_stop)),
                        where(flip_dn, -1.0, where(flip_up, 1.0, trend)))

            stop, trend = scan((0.0, 1.0), step, unit=(Price, Ratio))
            return stop

        x = prices(seed=1)
        atr = np.abs(np.random.default_rng(2).normal(1.0, 0.2, len(x)))
        expected, stop, trend = [], 0.0, 1.0
        for c, a in zip(x, atr):
            if math.isnan(c) or math.isnan(a):
                expected.append(NAN)
                continue
            up, dn = c - 3.0 * a, c + 3.0 * a
            new = max(stop, up) if trend > 0 else min(stop, dn)
            if trend > 0 and c < new:
                stop, trend = dn, -1.0
            elif trend <= 0 and c > new:
                stop, trend = up, 1.0
            else:
                stop = new
            expected.append(stop)
        check_all_modes(self, trail, np.array(expected), close=x, atr=atr)

    def test_counter_and_reset(self):
        @signal
        def bars_since_up(close: Price) -> Ratio:
            return scan(0.0, lambda n: where(close > lag(close, 1), 0.0, n + 1.0))

        x = np.array([1.0, 2.0, 1.5, 1.4, 3.0, 2.0, 2.0])
        check_all_modes(self, bars_since_up, np.array([NAN, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0]), close=x)

    def test_nan_literal_in_step_does_not_freeze_the_scan(self):
        @signal
        def last_cross(close: Price) -> Price:
            # NaN is a constant, so it is copied into the body, not gated on
            return scan(NAN, lambda p: where(close > 2.0, close, where(close < 0.0, NAN, p)), unit=Price)

        x = np.array([1.0, 3.0, 1.0, -1.0, 1.0, 5.0])
        check_all_modes(self, last_cross, np.array([NAN, 3.0, 3.0, NAN, NAN, 5.0]), close=x)

    def test_init_nan_then_first_value(self):
        @signal
        def first(close: Price) -> Price:
            return scan(NAN, lambda p: where(isnan(p), close, p), unit=Price)

        x = np.array([np.nan, 4.0, 5.0, np.nan, 6.0])
        check_all_modes(self, first, np.array([NAN, 4.0, 4.0, NAN, 4.0]), close=x)

    def test_stateful_ops_on_the_state_and_nesting(self):
        @signal
        def nested(close: Price) -> Ratio:
            r = close / lag(close, 1) - 1.0

            def outer(acc):
                # an inner scan that reads the outer state, and an ema of the state
                inner = scan(0.0, lambda c: where(acc > 0.0, c + 1.0, 0.0))
                return acc * 0.9 + r + 0.01 * inner - 0.1 * ema(acc, 3)

            return scan(0.0, outer)

        x = prices(seed=3, nan_frac=0.0)
        r = x[1:] / x[:-1] - 1.0
        expected, acc, cnt, m = [NAN], 0.0, 0.0, None
        a = 2.0 / 4.0
        for rt in r:
            cnt = cnt + 1.0 if acc > 0.0 else 0.0
            m = acc if m is None else (1.0 - a) * m + a * acc
            acc = acc * 0.9 + rt + 0.01 * cnt - 0.1 * m
            expected.append(acc)
        check_all_modes(self, nested, np.array(expected), close=x)
        self.assertIn("scan(", nested.explain())

    def test_identical_scans_are_merged(self):
        @signal
        def f(close: Price) -> Bool:
            up = close > rolling_mean(close, 3)
            a = scan(False, lambda z: where(up, True, z))
            b = scan(False, lambda z: where(up, True, z))
            return a & b

        self.assertEqual([n.op for n in f.ir.nodes].count("scan"), 1)

    def test_explain_shows_body(self):
        @signal
        def f(close: Price) -> Bool:
            return scan(False, lambda z: where(close > lag(close, 1), True, z))

        text = f.explain()
        self.assertIn("scan(", text)
        self.assertIn("input prev0", text)
        self.assertIn("yield", text)


class Errors(unittest.TestCase):
    def test_state_unit_mismatch(self):
        def f(close: Price):
            return scan(0.0, lambda s: maximum(s, close))  # state defaults to ratio

        def g(close: Price):
            return scan(0.0, lambda s: close)

        self.assertEqual(codes(g), ["W0204"])
        try:
            Signal(g)
        except WeirError as e:
            self.assertIn("unit=Price", str(e))
        self.assertEqual(codes(f), ["W0201"])  # caught inside the step, at the `maximum`

    def test_bad_scan_usage(self):
        def init_series(close: Price):
            return scan(close, lambda s: s, unit=Price)

        def wrong_arity(close: Price):
            a, b = scan((0.0, 0.0), lambda s, t: s + t)
            return a

        def bool_unit_mismatch(close: Price):
            return scan(True, lambda s: s, unit=Price)

        def number_for_bool(close: Price):
            return scan(False, lambda s: 1.0)

        def not_callable(close: Price):
            return scan(0.0, 3.0)

        self.assertEqual(codes(init_series), ["W0305"])
        self.assertEqual(codes(wrong_arity), ["W0305"])
        self.assertEqual(codes(bool_unit_mismatch), ["W0305"])
        self.assertEqual(codes(number_for_bool), ["W0204"])
        self.assertEqual(codes(not_callable), ["W0305"])

    def test_state_cannot_escape_the_step(self):
        leaked = []

        def escape(close: Price):
            def step(s):
                leaked.append(s)
                return s
            scan(0.0, step)
            return leaked[0] + 1.0

        self.assertEqual(codes(escape), ["W0305"])

    def test_scan_never_reads_the_future(self):
        # causal by construction: the step only sees past state and current values
        def f(close: Price):
            return scan(0.0, lambda s: s + lag(close, -1))

        self.assertEqual(codes(f), ["W0101"])

    def test_explanations_exist(self):
        for code in ("W0204", "W0305"):
            self.assertNotIn("no explanation", weir.explain_error(code))


@unittest.skipUnless("rust" in ENGINES, "Rust engine not built")
class RustIR(unittest.TestCase):
    def compile(self, text):
        from weir import engine_rust

        class FakeIR:
            def to_text(self):
                return text

        return engine_rust.RustProgram(FakeIR())

    def test_rejects_malformed_scans(self):
        good = ("weir-ir 2\ninputs 1\nnodes 3\ninput 0 1 0.0\nscan 1 0 2 0.0 0.0\n{\n"
                "  input 0 1 0.0\n  input 0 1 1.0\n  input 0 1 2.0\n  yield 2 2 0\n}\nslot 1 1 1 1.0\noutput 1\n")
        self.compile(good)
        bad = {
            "missing slot": good.replace("slot 1 1 1 1.0\n", ""),
            "yield count": good.replace("yield 2 2 0", "yield 1 2"),
            "body input out of range": good.replace("input 0 1 2.0", "input 0 1 3.0"),
            "no brace": good.replace("{\n", ""),
            "unterminated": good.split("}")[0],
        }
        for name, text in bad.items():
            with self.subTest(name), self.assertRaises(RuntimeError):
                self.compile(text)


if __name__ == "__main__":
    unittest.main()
