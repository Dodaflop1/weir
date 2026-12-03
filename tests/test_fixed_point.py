"""Phase 1 fixed-point prices, checked against integer and Fraction oracles."""

from __future__ import annotations

import inspect
import unittest
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd

from weir import (Bool, Price, Time, Volume, WeirError, as_float, clip, cummax, cummin, cumsum, diff,
                  ema, expanding_mean, expanding_std, ffill, fillna, lag, maximum, minimum, retick,
                  rolling_max, rolling_mean, rolling_min, rolling_std, rolling_sum, rolling_var,
                  rolling_vwap, round_to_tick, scan, signal, sqrt, vwap, where)
from weir import engine_rust

CENT = Price(tick="0.01")
NICKEL = Price(tick=0.05)
HUGE = Price(tick=Fraction(1, 10**30))  # out of range: W0209
LIMIT = 2**53
ENGINES = ["python", "rust"] if engine_rust.available() else ["python"]


def assert_exact(actual, expected):
    a, b = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    np.testing.assert_array_equal(a, b)
    valid = ~np.isnan(b)
    np.testing.assert_array_equal(a[valid].view(np.uint64), b[valid].view(np.uint64))


class ExactPrices(unittest.TestCase):
    def test_annotations_and_public_prices(self):
        self.assertEqual(CENT.tick, Fraction(1, 100))
        self.assertEqual(len({CENT, Price(tick=0.01), NICKEL, Price}), 3)
        self.assertEqual(Price(tick=1/32).tick, Fraction(1, 32))
        for tick in [0, -1, "0", float("nan"), float("inf"), "bad", True]:
            with self.subTest(tick=tick), self.assertRaises(ValueError):
                Price(tick=tick)

        def make_sum(tick):
            P = Price(tick=tick)

            @signal(name="total")
            def total(x: P, y: Price(tick=tick)) -> P:
                return x + y

            return total

        total = make_sum(0.1)
        self.assertEqual(total.output_type.tick, Fraction(1, 10))
        self.assertEqual(total.backtest(x=[0.1], y=[0.2])[0], 0.3)
        self.assertEqual(total.live().update(0.1, 0.2), 0.3)
        self.assertIn("price[tick=0.1] (ticks)", total.explain())
        self.assertTrue(total.ir.to_text().startswith("weir-ir 5\n"))
        self.assertEqual(total.ir.nodes[total.ir.output].op, "t2p")

        @signal
        def ordinary(x: Price):
            return x + 1

        self.assertTrue(ordinary.ir.to_text().startswith("weir-ir 4\n"))

    def test_random_exact_programs(self):
        rng = np.random.default_rng(2202)
        for tick in (0.1, 0.01, 0.25, 0.05, 1/32, 5, "1/3"):
            P = Price(tick=tick)
            unit = P.tick

            def price(n):
                return float(n * unit)

            for _ in range(8):
                window, multiplier = map(int, rng.integers([1, -5], [9, 6]))

                @signal
                def exact(x: P, y: P, use_x: Bool):
                    picked = where(use_x, x, y)
                    bounded = clip(picked, minimum(x, y), maximum(x, y))
                    return {"picked": bounded, "distance": abs(-diff(bounded)), "sum": cumsum(bounded),
                            "rolling": rolling_sum(bounded, window), "low": rolling_min(bounded, window),
                            "high": rolling_max(bounded, window), "cum_low": cummin(bounded),
                            "cum_high": cummax(bounded), "scaled": multiplier * bounded,
                            "scan": scan(price(2), lambda prev: prev + bounded, unit=P),
                            "compared": x < y, "add": x + y, "sub": x - y,
                            "lag": lag(bounded, window)}

                x = rng.integers(-10**6, 10**6, 25).tolist()
                y = rng.integers(-10**6, 10**6, 25).tolist()
                cond = rng.integers(0, 2, len(x)).tolist()
                picked = [a if choose else b for a, b, choose in zip(x, y, cond)]
                reference = []
                for i, n in enumerate(picked):
                    seen = picked[:i + 1]
                    recent = seen[-window:]
                    complete = i + 1 >= window
                    reference.append([
                        price(n), price(abs(n - picked[i-1])) if i else np.nan, price(sum(seen)),
                        price(sum(recent)) if complete else np.nan, price(min(recent)) if complete else np.nan,
                        price(max(recent)) if complete else np.nan, price(min(seen)), price(max(seen)),
                        price(multiplier * n), price(2 + sum(seen)), float(x[i] < y[i]), price(x[i] + y[i]),
                        price(x[i] - y[i]), price(picked[i-window]) if i >= window else np.nan,
                    ])
                cols = {"x": list(map(price, x)), "y": list(map(price, y)), "use_x": cond}
                batch = exact.backtest(cols)
                live = exact.live()
                assert_exact(batch, reference)
                assert_exact(pd.DataFrame(live.update(*row) for row in zip(*cols.values())), reference)
                assert_exact(exact.backtest({n: a[:12] for n, a in cols.items()}), reference[:12])

    def test_float_operators_use_prices(self):
        def calculate(x, y, v, t):
            return {"div": x / y, "mul": x * 1.5, "ema": ema(x, 3), "tema": ema(x, halflife="2s", t=t),
                    "mean": rolling_mean(x, 2), "std": rolling_std(x, 2), "var": rolling_var(x, 2),
                    "time_sum": rolling_sum(x, "3s", t), "time_max": rolling_max(x, "3s", t),
                    "exp_mean": expanding_mean(x), "exp_std": expanding_std(x), "sqrt": sqrt(x),
                    "pow": x**2, "vwap": vwap(x, v), "rvwap": rolling_vwap(x, v, 2),
                    "mix": where(x > y, x + 0.01, ema(y, 2)), "explicit": as_float(x)}

        @signal
        def exact(x: CENT, y: CENT, v: Volume, t: Time):
            return calculate(x, y, v, t)

        @signal
        def ordinary(x: Price, y: Price, v: Volume, t: Time):
            return calculate(x, y, v, t)

        cols = {"x": [0.34, 0.45, 0.15, 0.66, 0.73], "y": [0.32, 0.57, 0.51, 0.28, 0.61],
                "v": [1, 2, 3, 2, 3], "t": [0, 1_000_000, 2_000_000, 3_000_000, 4_000_000]}
        self.assertEqual(exact.output_type["time_max"], CENT)
        self.assertEqual(exact.output_type["mean"], Price)
        self.assertEqual(exact.output_type["mix"], Price)
        np.testing.assert_allclose(exact.backtest(cols), ordinary.backtest(cols, engine="python"),
                                   rtol=1e-14, atol=0)
        s = exact.live()
        assert_exact(exact.backtest(cols), pd.DataFrame(s.update(*row) for row in zip(*cols.values())))

    def test_nan_fill_and_retick(self):
        @signal
        def converted(x: NICKEL):
            return {"fine": retick(x, 0.01), "coarse": retick(x, 0.1, rounding="nearest"),
                    "plain": as_float(x), "from_plain": retick(as_float(x), 0.1, rounding="nearest"),
                    "filled": fillna(x, 0.05), "carried": ffill(x)}

        nan = np.nan
        params = [node.params for node in converted.ir.nodes if node.op == "p2t"]
        self.assertEqual(params, [(1, 10, 0, 1, 20), (1, 10, 0)])
        actual = converted.backtest(x=[-0.15, -0.05, 0.05, 0.15, nan, 0.3])
        assert_exact(actual["fine"], [-0.15, -0.05, 0.05, 0.15, nan, 0.3])
        assert_exact(actual["coarse"], [-0.1, 0, 0.1, 0.2, nan, 0.3])
        assert_exact(actual["coarse"], actual["from_plain"])
        assert_exact(actual["plain"], actual["fine"])
        assert_exact(actual["filled"], [-0.15, -0.05, 0.05, 0.15, 0.05, 0.3])
        assert_exact(actual["carried"], [-0.15, -0.05, 0.05, 0.15, 0.15, 0.3])

    @unittest.skipUnless(engine_rust.available(), "Rust engine not built")
    def test_rust_is_used_by_default(self):
        @signal
        def ticked(x: CENT):
            return x - 0.01

        self.assertIsInstance(ticked.live()._stream, engine_rust.RustStream)
        assert_exact(ticked.backtest(x=[0.0, 0.01, np.nan], engine="rust"), [-0.01, 0, np.nan])
        self.assertEqual(ticked.live(engine="rust").update(0.0), -0.01)

    def test_conversions_at_float_precision_boundaries(self):
        # Exercise double rounding, tick components at the 2^53 limit, tick-to-price
        # products beyond 2^53 (rounded once), and retick scales whose numerator or
        # denominator exceeds 2^53 (the engine's 256-bit path), including an
        # integer scale beyond i64.
        near_one = Fraction(LIMIT // 2 - 3, LIMIT // 2 - 5)
        for tick, coarse, values in [
            (Fraction(17, 10), near_one, [0, 2337344715585246, -2337344715585246]),
            (Fraction(LIMIT // 2 - 1, LIMIT // 2 - 47), Fraction(LIMIT - 3, LIMIT // 2 - 5), [0, 1, -1, LIMIT // 3]),
            (Fraction(1, LIMIT), Fraction(3, LIMIT - 1), [0, 1, -1, 5, -5, LIMIT // 7]),
            (Fraction(LIMIT, 1), Fraction(LIMIT - 1, 3), [0, 1, -1]),
        ]:
            P = Price(tick=tick)

            @signal
            def converted(x: P):
                return {"doubled": x * 2, "rounded": retick(x, coarse, rounding="nearest"),
                        "finest": retick(x, Fraction(1, LIMIT), rounding="nearest"),
                        "from_float": retick(as_float(x), tick, rounding="nearest")}

            data = [float(v * tick) for v in values]
            with self.subTest(tick=tick), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # some results overflow ±2^53 ticks on purpose
                reference = converted.backtest(x=data, engine="python")
                assert_exact(converted.backtest(x=data), reference)
                live = converted.live()
                assert_exact(pd.DataFrame(live.update(x) for x in data), reference)
                assert_exact(converted.live().warmup(x=data), reference)


class TickInput(unittest.TestCase):
    def test_input_errors_and_atomic_live_update(self):
        @signal
        def total(x: CENT, t: Time):
            return cumsum(x)

        for invalid in [0.003, 100_000.005, np.inf, -np.inf]:
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, r"`x` at row 1: .*off the tick grid"):
                total.backtest(x=[0.01, invalid], t=[1, 2])

        noisy = np.nextafter(0.07, np.inf)
        assert_exact(total.backtest(x=[noisy, np.nan, 0.01], t=[1, 2, 3]), [0.07, np.nan, 0.08])
        live = total.live()
        self.assertEqual(live.update(0.07, 1), 0.07)
        with self.assertRaisesRegex(ValueError, r"`x` at row 1"):
            live.update(0.023, 100)
        self.assertEqual(live.update(0.01, 2), 0.08)
        assert_exact(live.warmup(x=[0.02, 0.06], t=[3, 4]), [0.10, 0.16])
        with self.assertRaisesRegex(ValueError, r"`x` at row 4"):
            live.update(0.023, 5)
        self.assertEqual(live.update(0.01, 5), 0.17)

    def test_round_helper_preserves_index_and_other_columns(self):
        frame = pd.DataFrame({"close": [-0.125, -0.375, 0.125, np.nan], "vol": [3, 2, 1, 0]}, index=list("abcd"))
        rounded = round_to_tick(frame, {"close": 0.25})
        assert_exact(rounded["close"], [0, -0.25, 0.25, np.nan])
        assert_exact(frame["close"], [-0.125, -0.375, 0.125, np.nan])
        self.assertTrue(rounded.index.equals(frame.index))
        pd.testing.assert_series_equal(rounded["vol"], frame["vol"])

    def test_float_encoded_grid_points_near_the_count_limit(self):
        for tick, n in (("0.01", 1827386698705681), ("5", 2249199577322435)):
            P = Price(tick=tick)

            @signal
            def spread(x: P, y: P):
                return x - y

            positive, negative = (float(n * P.tick), float(-n * P.tick))
            with self.subTest(tick=tick):
                assert_exact(spread.backtest(x=[positive], y=[negative]), [float(2 * n * P.tick)])
                self.assertEqual(spread.live().update(positive, negative), float(2 * n * P.tick))

    def test_round_helper_native_inputs(self):
        try:
            import polars as pl
            import pyarrow as pa
        except ImportError:
            self.skipTest("Polars and Arrow are optional")
        data = {"close": [0.125, None, -0.375], "vol": [3, 2, 1]}

        @signal
        def identity(close: Price(tick=0.25)):
            return close

        for frame in (pl.DataFrame(data), pa.table(data), pa.record_batch(data)):
            with self.subTest(frame=type(frame)):
                rounded = round_to_tick(frame, {"close": 0.25})
                self.assertIs(type(rounded), type(frame))
                assert_exact(identity.backtest(rounded), [0.25, np.nan, -0.25])


class TickOverflow(unittest.TestCase):
    def test_each_checked_operator_at_both_boundaries(self):
        P = Price(tick=1)

        for case, operation, data, expected, overflowed in [
            ("iadd", lambda x: x + 1, [LIMIT-1, LIMIT, -LIMIT], [LIMIT, np.nan, -LIMIT+1], 1),
            ("isub", lambda x: x - 1, [-LIMIT+1, -LIMIT, LIMIT], [-LIMIT, np.nan, LIMIT-1], 1),
            ("imul", lambda x: x * 3, [LIMIT//3, LIMIT//3+1, -LIMIT//3], [LIMIT-2, np.nan, np.nan], 2),
            ("icumsum", cumsum, [LIMIT, 1, -2, -LIMIT, -LIMIT], [LIMIT, np.nan, LIMIT-1, -1, np.nan], 2),
            ("irsum", lambda x: rolling_sum(x, 2), [LIMIT, 1, -LIMIT, -1, 2],
             [np.nan, np.nan, -LIMIT+1, np.nan, 1], 2),
            ("retick", lambda x: retick(x, 0.5), [LIMIT//2, LIMIT//2+1], [LIMIT//2, np.nan], 1),
            ("large multiplier", lambda x: retick(x, Fraction(1, LIMIT)), [0, 2, -2], [0, np.nan, np.nan], 2),
        ]:
            @signal
            def run(x: P):
                return operation(x)

            for engine in ENGINES:
                with self.subTest(case=case, engine=engine):
                    with self.assertWarnsRegex(RuntimeWarning, rf"{overflowed} result\(s\).*first at row 1"):
                        assert_exact(run.backtest(x=data, engine=engine), expected)
                    live = run.live(engine=engine)
                    assert_exact(live.warmup(x=data[:2]), expected[:2])
                    assert_exact([live.update(x) for x in data[2:]], expected[2:])
                    self.assertEqual(live.overflowed, overflowed)
                    self.assertEqual(run.live(engine=engine).overflowed, 0)

    def test_out_of_range_input_and_rounded_result(self):
        @signal
        def ticked(x: Price(tick=1)):
            return x

        @signal
        def rounded(x: Price):
            return retick(x, 0.5, rounding="nearest")

        with self.assertRaisesRegex(ValueError, r"row 1: .*outside ±2\^53"):
            ticked.backtest(x=[LIMIT, LIMIT+2])
        with self.assertWarnsRegex(RuntimeWarning, r"2 result\(s\).*row 1"):
            assert_exact(rounded.backtest(x=[1.25, LIMIT, -np.inf, np.nan]), [1.5, np.nan, np.nan, np.nan])

    def test_scan_overflow_and_first_batch_row(self):
        P = Price(tick=1)

        @signal
        def combined(x: P, y: P):
            state = scan(LIMIT - 1, lambda prev: prev + x, unit=P)
            return {"later": cumsum(y), "earlier": state}

        x, y = [2, 0, 0], [LIMIT, 0, 1]
        for engine in ENGINES:
            with self.subTest(engine=engine):
                with self.assertWarnsRegex(RuntimeWarning, r"2 result\(s\).*row 0"):
                    batch = combined.backtest(x=x, y=y, engine=engine)
                live = combined.live(engine=engine)
                assert_exact(pd.DataFrame(live.update(a, b) for a, b in zip(x, y)), batch)
                self.assertEqual(live.overflowed, 2)


class TickDiagnostics(unittest.TestCase):
    def check_diagnostic(self, f, code, hint, span):
        with self.assertRaises(WeirError) as raised:
            signal(f)
        self.assertEqual(raised.exception.codes, [code])
        diagnostic = raised.exception.diagnostics[0]
        source, first_line = inspect.getsourcelines(f)
        loc = diagnostic.loc
        self.assertEqual(source[loc.lineno-first_line][loc.col:loc.end_col], span)
        self.assertIn(hint, " ".join(diagnostic.help))

    def test_tick_size_beyond_2_pow_53(self):
        # W0209: the engines need a tick's numerator and denominator within 2^53
        def as_input(x: HUGE):
            return x

        def as_return(x: Price) -> HUGE:
            return x

        def as_named_output(x: CENT) -> {"value": HUGE}:
            return {"value": x}

        def retick_target(x: CENT):
            return retick(x, Fraction(1, LIMIT + 1), rounding="nearest")

        def scan_unit(x: Price):
            return scan(0, lambda prev: prev, unit=HUGE)

        for f, span in [(as_input, "x: HUGE"), (as_return, "HUGE"), (as_named_output, '{"value": HUGE}'),
                        (retick_target, 'retick(x, Fraction(1, LIMIT + 1), rounding="nearest")'),
                        (scan_unit, "scan(0, lambda prev: prev, unit=HUGE)")]:
            with self.subTest(case=f.__name__):
                self.check_diagnostic(f, "W0209", "at most 2^53", span)

        # the limit itself is fine, in both directions
        for tick in (Fraction(1, LIMIT), Fraction(LIMIT, 1), Fraction(LIMIT - 1, LIMIT)):
            P = Price(tick=tick)

            @signal
            def ok(x: P):
                return x

            self.assertEqual(ok.backtest(x=[float(tick)])[0], float(tick))
        with self.assertRaisesRegex(ValueError, r"tick 1e-30 for `close` is out of range"):
            round_to_tick(pd.DataFrame({"close": [1.0]}), {"close": Fraction(1, 10**30)})

    def test_mixed_ticks(self):
        def add(x: CENT, y: NICKEL):
            return x + y

        def subtract(x: CENT, y: NICKEL):
            return x - y

        def compare(x: CENT, y: NICKEL):
            return x >= y

        def min_tick(x: CENT, y: NICKEL):
            return minimum(x, y)

        def max_tick(x: CENT, y: NICKEL):
            return maximum(x, y)

        def branch(x: CENT, y: NICKEL, condition: Bool):
            return where(condition, x, y)

        def state(y: NICKEL):
            return scan(0, lambda prev: y, unit=CENT)

        def mismatched_return(x: NICKEL) -> CENT:
            return x

        def mismatched_named_output(x: NICKEL) -> {"value": CENT}:
            return {"value": x}

        def incompatible_division(x: CENT, y: NICKEL):
            return x / y

        def clip_mixed(x: Price, lo: CENT, hi: NICKEL):
            return clip(x, lo, hi)

        for f, span in [(add, "x + y"), (subtract, "x - y"), (compare, "x >= y"), (min_tick, "minimum(x, y)"),
                        (max_tick, "maximum(x, y)"), (branch, "where(condition, x, y)"),
                        (state, "scan(0, lambda prev: y, unit=CENT)"), (mismatched_return, "x"),
                        (mismatched_named_output, '{"value": x}'), (incompatible_division, "x / y"),
                        (clip_mixed, "clip(x, lo, hi)")]:
            with self.subTest(case=f.__name__):
                self.check_diagnostic(f, "W0208", "retick(x, 0.01)", span)

    def test_literal_return_and_no_cascade(self):
        def literal(x: CENT):
            return x + 0.003

        def state(x: CENT):
            return scan(0.003, lambda prev: x + prev, unit=CENT)

        def ret(x: CENT) -> CENT:
            return ema(x, 2)

        def missing_rounding(x: CENT):
            return retick(x, 0.05)

        def non_dividing_tick(x: CENT, y: Price(tick=0.025)):
            return x + y

        def cascade(x: CENT, y: NICKEL):
            failed = x + y
            return maximum(fillna(failed, "invalid"), 0.003)

        @signal
        def multi(x: CENT):
            return {"value": x + 0.01}

        def composed_cascade(x: CENT, y: NICKEL):
            return multi(x + y)["value"]

        self.check_diagnostic(literal, "W0208", "as_float(x) + 0.003", "0.003")
        self.check_diagnostic(state, "W0208", "use a multiple of 0.01", "0.003")
        self.check_diagnostic(ret, "W0403", 'retick(x, 0.01, rounding="nearest")', "ema(x, 2)")
        self.check_diagnostic(missing_rounding, "W0208", 'rounding="nearest"', "retick(x, 0.05)")
        self.check_diagnostic(non_dividing_tick, "W0208", 'rounding="nearest"', "x + y")
        self.check_diagnostic(cascade, "W0208", "retick(x, 0.01)", "x + y")
        self.check_diagnostic(composed_cascade, "W0208", "retick(x, 0.01)", "x + y")


if __name__ == "__main__":
    unittest.main()
