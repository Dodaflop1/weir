"""`bars_since(cond)` and `rolling_count(cond, n)` (#10): against pandas, across
engines and schedules, on their edge cases, and their compile errors."""

import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import Bool, Price, Ratio, WeirError, bars_since, lag, rolling_count, rolling_mean  # noqa: E402
from weir.compiler import Signal  # noqa: E402

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
NAN = np.nan


def same(a, b) -> bool:
    """Bitwise equality, treating every NaN as equal."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return False
    return bool(np.all((np.isnan(a) & np.isnan(b)) | (a.view(np.int64) == b.view(np.int64))))


# --- pandas references ----------------------------------------------------------
def ref_bars_since(c: pd.Series) -> np.ndarray:
    """Ticks since `c` was last true; NaN before the first true and where `c` is NaN."""
    pos = pd.Series(np.arange(len(c), dtype=np.float64), index=c.index)
    last = pos.where(c.notna() & (c != 0)).ffill()
    out = pos - last
    out[c.isna()] = NAN
    return out.to_numpy()


def ref_rolling_count(c: pd.Series, n: int) -> np.ndarray:
    """`rolling(n).sum()` of the 0/1 condition: NaN until full and while a NaN is inside."""
    return c.where(c.isna() | (c == 0), 1.0).rolling(n).sum().to_numpy()


def random_cond(seed: int, T: int = 500) -> np.ndarray:
    """0/1 conditions with runs of different densities, NaN gaps and a NaN warm-up."""
    rng = np.random.default_rng(seed)
    p = rng.choice([0.02, 0.1, 0.5, 0.9])
    c = (rng.random(T) < p).astype(np.float64)
    c[rng.random(T) < rng.choice([0.0, 0.01, 0.05])] = NAN
    c[: rng.integers(0, 10)] = NAN
    return c


def cond_signal(f, name):
    def prog(c: Bool):
        return f(c)

    return Signal(prog, name=name)


WINDOWS = [1, 2, 3, 7, 20, 64]


class AgainstPandas(unittest.TestCase):
    def test_bars_since(self):
        sig = cond_signal(bars_since, "bs")
        for seed in range(40):
            c = random_cond(seed)
            expect = ref_bars_since(pd.Series(c))
            for engine in ENGINES:
                with self.subTest(seed=seed, engine=engine):
                    self.assertTrue(same(sig.backtest(c=c, engine=engine), expect))

    def test_rolling_count(self):
        for n in WINDOWS:
            sig = cond_signal(lambda c, n=n: rolling_count(c, n), f"rc{n}")
            for seed in range(25):
                c = random_cond(seed + 1000)
                expect = ref_rolling_count(pd.Series(c), n)
                for engine in ENGINES:
                    with self.subTest(n=n, seed=seed, engine=engine):
                        self.assertTrue(same(sig.backtest(c=c, engine=engine), expect))

    def test_through_a_comparison_with_warm_up(self):
        """The usual case: a condition built from prices, NaN during its own warm-up."""
        @weir.signal
        def f(close: Price) -> {"bs": Ratio, "rc": Ratio}:
            up = close > rolling_mean(close, 5)
            return {"bs": bars_since(up), "rc": rolling_count(up, 10)}

        rng = np.random.default_rng(3)
        close = 100 + np.cumsum(rng.normal(0, 1, 800))
        close[rng.random(800) < 0.02] = NAN
        s = pd.Series(close)
        up = (s > s.rolling(5).mean()).astype(np.float64)
        up[s.rolling(5).mean().isna() | s.isna()] = NAN
        for engine in ENGINES:
            out = f.backtest(close=close, engine=engine)
            with self.subTest(engine=engine):
                self.assertTrue(same(out["bs"], ref_bars_since(up)))
                self.assertTrue(same(out["rc"], ref_rolling_count(up, 10)))


class Schedules(unittest.TestCase):
    """Rust == Python bit for bit, and backtest == per-tick update == warmup."""

    def test_engines_and_schedules_agree(self):
        @weir.signal
        def f(c: Bool, d: Bool) -> {"a": Ratio, "b": Ratio, "c": Ratio, "d": Ratio}:
            return {"a": bars_since(c), "b": rolling_count(c, 9), "c": bars_since(c & lag(d, 2)),
                    "d": rolling_count(c | d, 1) + bars_since(~d)}

        for seed in range(20):
            c, d = random_cond(seed, 300), random_cond(seed + 77, 300)
            outs = {}
            for engine in ENGINES:
                hist = f.backtest(c=c, d=d, engine=engine).to_numpy()
                live = f.live(engine=engine)
                ticks = np.array([list(live.update(x, y).values()) for x, y in zip(c, d)])
                fed = f.live(engine=engine).warmup(c=c, d=d).to_numpy()
                with self.subTest(seed=seed, engine=engine):
                    self.assertTrue(same(hist, ticks))
                    self.assertTrue(same(hist, fed))
                outs[engine] = hist
            if "rust" in outs:
                with self.subTest(seed=seed):
                    self.assertTrue(same(outs["python"], outs["rust"]))

    def test_split_warmup_then_live(self):
        """Warm up on the first part of the history, then tick live through the rest."""
        sig = cond_signal(lambda c: bars_since(c) + rolling_count(c, 6), "mix")
        c = random_cond(5, 400)
        for engine in ENGINES:
            hist = sig.backtest(c=c, engine=engine)
            live = sig.live(engine=engine)
            first = live.warmup(c=c[:150])
            rest = [live.update(x) for x in c[150:]]
            with self.subTest(engine=engine):
                self.assertTrue(same(hist, np.concatenate([first, rest])))


class EdgeCases(unittest.TestCase):
    def run_both(self, f, c):
        sig = cond_signal(f, "edge")
        outs = [sig.backtest(c=np.array(c, dtype=np.float64), engine=e) for e in ENGINES]
        for o in outs[1:]:
            self.assertTrue(same(outs[0], o))
        return outs[0]

    def test_bars_since(self):
        self.assertTrue(same(self.run_both(bars_since, [0, 0, 1, 0, 0, 1, 1, 0]),
                             [NAN, NAN, 0, 1, 2, 0, 0, 1]))
        # NaN before the first true; a NaN tick is NaN, does not reset, and still counts
        self.assertTrue(same(self.run_both(bars_since, [1, NAN, 0, NAN, 1]), [0, NAN, 2, NAN, 0]))
        self.assertTrue(same(self.run_both(bars_since, [NAN, 0, NAN]), [NAN, NAN, NAN]))
        # any nonzero value is true, as in `where`
        self.assertTrue(same(self.run_both(bars_since, [0, 2.5, 0, -np.inf, 0]), [NAN, 0, 1, 0, 1]))
        self.assertTrue(same(self.run_both(bars_since, []), []))

    def test_rolling_count(self):
        rc3 = lambda c: rolling_count(c, 3)  # noqa: E731
        self.assertTrue(same(self.run_both(rc3, [1, 1, 0, 1, 1, 1, 0, 0, 0]), [NAN, NAN, 2, 2, 2, 3, 2, 1, 0]))
        # NaN until full, then NaN for exactly as long as a NaN is in the window
        self.assertTrue(same(self.run_both(rc3, [1, 1, 1, NAN, 1, 1, 1, 1]), [NAN, NAN, 3, NAN, NAN, NAN, 3, 3]))
        self.assertTrue(same(self.run_both(lambda c: rolling_count(c, 1), [1, 0, NAN, 1]), [1, 0, NAN, 1]))
        self.assertTrue(same(self.run_both(rc3, [1, 1]), [NAN, NAN]))

    def test_literal_conditions(self):
        @weir.signal
        def f(x: Ratio):
            return rolling_count(True, 2) + bars_since(False) + 0.0 * x

        self.assertTrue(same(f.backtest(x=np.ones(3)), [NAN, NAN, NAN]))

    def test_explain_and_ir(self):
        sig = cond_signal(lambda c: bars_since(c) + rolling_count(c, 20), "ir")
        text = sig.ir.to_text()
        self.assertTrue(text.startswith("weir-ir 4\n"))
        self.assertIn("barssince 1 0 0", text)
        self.assertIn("rcount 1 0 1 20.0", text)
        self.assertIn("live state: 26 floats", sig.explain())  # 2 + (20 + 4)


def _compile_text(text):
    """Parse IR text with the Rust engine; raises on a rejected program."""
    import ctypes

    from weir import engine_rust
    lib = engine_rust._load()
    err = ctypes.create_string_buffer(512)
    h = lib.weir_compile(text.encode(), err, len(err))
    if not h:
        raise ValueError(err.value.decode())
    lib.weir_program_free(h)


def codes(fn):
    try:
        Signal(fn)
    except WeirError as e:
        return [d.code for d in e.diagnostics]
    return []


class Errors(unittest.TestCase):
    def test_needs_a_condition(self):
        def num(x: Price):
            return bars_since(x)

        def num_count(x: Price):
            return rolling_count(x, 5)

        def number(x: Price):
            return bars_since(1.0) + 0.0 * x

        def ratio(x: Ratio):
            return rolling_count(x * 2.0, 3)

        for f in (num, num_count, number, ratio):
            with self.subTest(f=f.__name__):
                self.assertEqual(codes(f), ["W0302"])

    def test_window(self):
        def zero(c: Bool):
            return rolling_count(c, 0)

        def fractional(c: Bool):
            return rolling_count(c, 2.5)

        def series(c: Bool, x: Ratio):
            return rolling_count(c, x)

        def duration(c: Bool):
            return rolling_count(c, "5min")

        for f in (zero, fractional, series, duration):
            with self.subTest(f=f.__name__):
                self.assertEqual(codes(f), ["W0301"])

    def test_both_errors_reported(self):
        def both(x: Price):
            return rolling_count(x, -1)

        self.assertEqual(sorted(codes(both)), ["W0301", "W0302"])

    def test_rust_parser(self):
        if "rust" not in ENGINES:
            self.skipTest("Rust engine not built")
        good = "weir-ir {v}\ninputs 1\nnodes 2\ninput 0 1 0.0\nrcount 1 0 1 {n}\noutput 1\n"
        for v in (1, 2, 3, 4):  # every version parses the same way
            _compile_text(good.format(v=v, n="3.0"))
        _compile_text("weir-ir 4\ninputs 1\nnodes 2\ninput 0 1 0.0\nbarssince 1 0 0\noutput 1\n")
        for bad in ("0.0", "-1.0", "1.5", "nan"):
            with self.subTest(bad=bad), self.assertRaises(Exception):
                _compile_text(good.format(v=4, n=bad))
        with self.assertRaises(Exception):
            _compile_text("weir-ir 5\ninputs 1\nnodes 2\ninput 0 1 0.0\nbarssince 1 0 0\noutput 1\n")


if __name__ == "__main__":
    unittest.main()
