"""Signals with several outputs (#5): shapes, shared work, live updates,
annotations and errors."""

import os
import sys
import unittest

import numpy as np
import pandas as pd

os.environ["NO_COLOR"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import Bool, Price, Ratio, Volume, WeirError, lag, rolling_mean, rolling_std, scan, signal, where  # noqa: E402
from weir.compiler import Signal  # noqa: E402

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]


def same(a, b) -> bool:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and bool(np.all((np.isnan(a) & np.isnan(b)) | (a.view(np.int64) == b.view(np.int64))))


def codes(fn) -> list:
    try:
        Signal(fn)
    except WeirError as e:
        return e.codes
    return []


def prices(T=200, seed=0):
    rng = np.random.default_rng(seed)
    x = 100 + np.cumsum(rng.normal(0, 1, T))
    x[rng.random(T) < 0.03] = np.nan
    return x


@signal
def bands(close: Price, vol: Volume) -> {"z": Ratio, "entry": Bool, "exit": Bool, "ma": Price}:
    ma = rolling_mean(close, 20)
    z = (close - ma) / rolling_std(close, 20)
    return {"z": z, "entry": (z < -2.0) & (vol > rolling_mean(vol, 20)), "exit": abs(z) < 0.5, "ma": ma}


class Outputs(unittest.TestCase):
    def test_backtest_returns_a_dataframe(self):
        x, v = prices(), np.abs(prices(seed=1))
        out = bands.backtest(close=x, vol=v)
        self.assertIsInstance(out, pd.DataFrame)
        self.assertEqual(list(out.columns), ["z", "entry", "exit", "ma"])
        idx = pd.date_range("2026-01-01", periods=len(x), freq="min")
        framed = bands.backtest(pd.DataFrame({"close": x, "vol": v}, index=idx))
        self.assertTrue(framed.index.equals(idx))
        np.testing.assert_allclose(out["ma"], pd.Series(x).rolling(20).mean(), rtol=1e-12)

    def test_each_output_matches_its_own_single_output_signal(self):
        x, v = prices(seed=2), np.abs(prices(seed=3))

        @signal
        def z_only(close: Price, vol: Volume) -> Ratio:
            return (close - rolling_mean(close, 20)) / rolling_std(close, 20)

        for engine in ENGINES:
            self.assertTrue(same(bands.backtest(close=x, vol=v, engine=engine)["z"],
                                 z_only.backtest(close=x, vol=v, engine=engine)))

    def test_live_updates_return_dicts_equal_to_backtest(self):
        x, v = prices(seed=4), np.abs(prices(seed=5))
        for engine in ENGINES:
            hist = bands.backtest(close=x, vol=v, engine=engine)
            live = bands.live(engine=engine)
            rows = [live.update(close=a, vol=b) for a, b in zip(x, v)]
            with self.subTest(engine=engine):
                self.assertEqual(list(rows[0]), ["z", "entry", "exit", "ma"])
                self.assertTrue(same(pd.DataFrame(rows).to_numpy(), hist.to_numpy()))
                fed = bands.live(engine=engine).warmup(close=x, vol=v)
                self.assertTrue(same(fed.to_numpy(), hist.to_numpy()))

    def test_shared_work_is_computed_once(self):
        ops = [n.op for n in bands.ir.nodes]
        self.assertEqual(ops.count("rmean"), 2)  # one on close, one on volume
        self.assertEqual(ops.count("rstd"), 1)
        self.assertEqual(len(bands.ir.outputs), 4)

    def test_outputs_can_be_inputs_constants_duplicates_and_scan_states(self):
        @signal
        def odd(close: Price):
            stop, trend = scan((0.0, 1.0), lambda s, t: (s + close, -t), unit=(Price, Ratio))
            d = close - lag(close, 1)
            return {"close": close, "one": close * 0.0 + 1.0, "d": d, "d_again": d, "stop": stop, "trend": trend}

        x = np.array([1.0, 2.0, 4.0, 7.0])
        for engine in ENGINES:
            out = odd.backtest(close=x, engine=engine)
            live = odd.live(engine=engine)
            rows = pd.DataFrame([live.update(c) for c in x])
            with self.subTest(engine=engine):
                self.assertTrue(same(out["close"], x))
                self.assertTrue(same(out["one"], [1.0] * 4))
                self.assertTrue(same(out["d"], out["d_again"]))
                self.assertTrue(same(out["stop"], [1.0, 3.0, 7.0, 14.0]))
                self.assertTrue(same(out["trend"], [-1.0, 1.0, -1.0, 1.0]))
                self.assertTrue(same(rows.to_numpy(), out.to_numpy()))

    def test_composition_returns_a_dict_of_series(self):
        @signal
        def uses(close: Price, vol: Volume) -> Bool:
            b = bands(close, vol)
            return b["entry"] & ~b["exit"]

        self.assertEqual(uses.output_type, Bool)

    def test_types_explain_and_repr(self):
        self.assertEqual(bands.output_names, ["z", "entry", "exit", "ma"])
        self.assertEqual(bands.output_type, {"z": Ratio, "entry": Bool, "exit": Bool, "ma": Price})
        text = bands.explain()
        self.assertIn("-> {z: ratio, entry: bool, exit: bool, ma: price}", text)
        self.assertIn("return z=%", text)
        self.assertIn("-> {z: ratio, entry: bool, exit: bool, ma: price}", repr(bands))

    def test_single_output_signals_are_unchanged(self):
        @signal
        def one(close: Price) -> Price:
            return rolling_mean(close, 3)

        x = prices(seed=6)
        self.assertIsNone(one.output_names)
        self.assertIsInstance(one.backtest(close=x), np.ndarray)
        self.assertIsInstance(one.live().update(1.0), float)
        self.assertEqual(one.live().warmup(close=x).shape, x.shape)


class Errors(unittest.TestCase):
    def test_bad_outputs(self):
        def empty(close: Price):
            return {}

        def bad_name(close: Price):
            return {"not a name": close}

        def not_series(close: Price):
            return {"x": close, "y": 3.0}

        self.assertEqual(codes(empty), ["W0401"])
        self.assertEqual(codes(bad_name), ["W0401"])
        self.assertEqual(codes(not_series), ["W0401"])

    def test_annotation_mismatches(self):
        def single_declared(close: Price) -> Price:
            return {"a": close, "b": close}

        def dict_declared(close: Price) -> {"a": Price}:
            return close

        def wrong_names(close: Price) -> {"a": Price, "b": Price}:
            return {"a": close, "c": close}

        def wrong_unit(close: Price) -> {"a": Price, "b": Ratio}:
            return {"a": close, "b": close}

        for fn in (single_declared, dict_declared, wrong_names, wrong_unit):
            with self.subTest(fn.__name__):
                self.assertEqual(codes(fn), ["W0403"])

    def test_errors_inside_outputs_are_reported_once(self):
        def f(close: Price, vol: Volume):
            return {"a": close + vol, "b": close}  # W0201, no follow-on errors

        self.assertEqual(codes(f), ["W0201"])


@unittest.skipUnless("rust" in ENGINES, "Rust engine not built")
class RustIR(unittest.TestCase):
    def compile(self, text):
        from weir import engine_rust

        class FakeIR:
            def to_text(self):
                return text

        return engine_rust.RustProgram(FakeIR())

    def test_outputs_line(self):
        ok = "weir-ir 2\ninputs 1\nnodes 2\ninput 0 1 0.0\nneg 1 0 0\noutputs 2 1 0\n"
        self.assertEqual(self.compile(ok).n_out, 2)
        for bad in ("outputs 0", "outputs 2 1", "outputs 2 1 5"):
            with self.subTest(bad), self.assertRaises(RuntimeError):
                self.compile(ok.replace("outputs 2 1 0", bad))

    def test_slot_must_follow_a_multi_output_node(self):
        text = "weir-ir 2\ninputs 1\nnodes 3\ninput 0 1 0.0\nneg 1 0 0\nslot 1 1 1 1.0\noutput 2\n"
        with self.assertRaises(RuntimeError):
            self.compile(text)


if __name__ == "__main__":
    unittest.main()
