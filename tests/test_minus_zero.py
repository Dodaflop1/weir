"""``0.0`` and ``-0.0`` are two constants (LUC-188). They are equal in Python, but ``1 / x`` tells them apart, so a
program that has both must keep each one where it was written, whichever comes first: on both engines, in a backtest,
live, and from its saved file."""

import math
import os
import random
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import Events, Orders, Price, Ratio, Time, scan, strategy, where  # noqa: E402
from weir import compiler  # noqa: E402
from weir.compiler import Signal  # noqa: E402

from test_guarantees import live_mat, mat, same  # noqa: E402

HAS_RUST = weir.engine() == "rust"
ENGINES = ["python", "rust"] if HAS_RUST else ["python"]
INF = math.inf
X = [1.0, -1.0, 2.0, 0.0, -0.0]


def text(sig) -> str:
    return sig.ir.to_text()


def inverse(x) -> float:
    """What ``1 / x`` gives for a zero: the sign it was written with."""
    return math.copysign(INF, x)


class Program(unittest.TestCase):
    def outputs(self, fn, x=X):
        """The program's outputs, the same by every way of running it."""
        sig = Signal(fn, name="minus_zero")
        want = mat(sig, sig.backtest(x=np.array(x), engine="python"))
        for engine in ENGINES:
            with self.subTest(engine=engine):
                self.assertTrue(same(want, mat(sig, sig.backtest(x=np.array(x), engine=engine))), "backtest")
                live = sig.live(engine=engine)
                self.assertTrue(same(want, live_mat(sig, [live.update(v) for v in x])), "live")
                # a live state taken half-way, restored
                live, k = sig.live(engine=engine), len(x) // 2
                rows = [live.update(v) for v in x[:k]]
                live = weir.load_state(sig, live.state_bytes(), engine=engine)
                self.assertTrue(same(want, live_mat(sig, rows + [live.update(v) for v in x[k:]])), "restored")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "program.weir-ir")
            sig.save(path)
            with open(path, encoding="utf-8") as f:
                saved = f.read()
        if HAS_RUST:
            from weir import engine_rust
            stream = engine_rust.RustProgram(sig.ir, saved).stream()
            got = np.array([stream.update_all([v]) for v in x], dtype=np.float64).reshape(len(x), -1).T
            self.assertTrue(same(want, got), "the saved file")
        return want

    def expect(self, fn, *columns, x=X):
        self.assertEqual(self.outputs(fn, x).tolist(), [list(c) for c in columns])


class Constants(Program):
    def test_the_example(self):
        def f(x: Ratio):
            return 1.0 / where(x > 0, -0.0, 1.0)
        self.expect(f, [-INF, 1.0, -INF, 1.0, 1.0])

    def test_whichever_comes_first(self):
        for a, b in ((0.0, -0.0), (-0.0, 0.0), (0, -0.0), (-0.0, 0)):
            def f(x: Ratio):
                return {"a": 1.0 / where(x > 100, x, a), "b": 1.0 / where(x > 100, x, b)}
            with self.subTest(a=a, b=b):
                self.expect(f, [inverse(a)] * 5, [inverse(b)] * 5)

    def test_one_where_with_both(self):
        def f(x: Ratio):
            return {"a": 1.0 / where(x > 1, 0.0, -0.0), "b": 1.0 / where(x > 1, -0.0, 0.0)}
        self.expect(f, [-INF, -INF, INF, -INF, -INF], [INF, INF, -INF, INF, INF])

    def test_unary_minus_and_folding(self):
        def f(x: Ratio):
            zero = where(x > 100, x, 0.0)  # the 0.0 comes first
            one = where(x == x, 1.0, 1.0) * 0.0 + 1.0
            return {"zero": 1.0 / zero,
                    "minus": 1.0 / where(x > 100, x, -where(weir.isnan(weir.sign(-1.0)), 1.0, 0.0)),
                    "product": 1.0 / where(x > 100, x, weir.sign(-3.0) * 0.0),
                    "sum": 1.0 / where(x > 100, x, weir.minimum(-0.0, -0.0) + 0.0),
                    "one": one}
        self.expect(f, [INF] * 5, [-INF] * 5, [-INF] * 5, [INF] * 5, [1.0] * 5)

    def test_a_parameter(self):
        def make(threshold):
            def f(x: Ratio):
                return {"up": 1.0 / where(x > 100, x, threshold), "down": 1.0 / where(x > 100, x, -threshold)}
            return f
        self.expect(make(0.0), [INF] * 5, [-INF] * 5)
        self.expect(make(-0.0), [-INF] * 5, [INF] * 5)

    def test_equal_constants_are_still_shared(self):
        def f(x: Ratio):
            return {"a": where(x > 1, -0.0, x), "b": where(x > 2, -0.0, x), "c": where(x > 0.0, x, 0.0),
                    "d": where(x > 1, -0.0, x)}
        sig = Signal(f, name="shared")
        zeros = [math.copysign(1.0, n.params[0]) for n in sig.ir.nodes if n.op == "const" and n.params[0] == 0.0]
        self.assertEqual(sorted(zeros), [-1.0, 1.0])
        self.assertEqual(sig.ir.outputs[0], sig.ir.outputs[3])


class Scans(Program):
    def test_initial_values(self):
        for a, b in ((0.0, -0.0), (-0.0, 0.0)):
            def f(x: Ratio):
                return {"a": 1.0 / scan(a, lambda s: s * abs(x)), "b": 1.0 / scan(b, lambda s: s * abs(x))}
            with self.subTest(a=a, b=b):
                self.expect(f, [inverse(a)] * 3, [inverse(b)] * 3, x=[1.0, 2.0, 3.0])

    def test_several_states(self):
        def f(x: Ratio):
            p, q = scan((0.0, -0.0), lambda p, q: (p * abs(x), q * abs(x)))
            r, s = scan((-0.0, 0.0), lambda p, q: (p * abs(x), q * abs(x)))
            return {"p": 1.0 / p, "q": 1.0 / q, "r": 1.0 / r, "s": 1.0 / s}
        self.expect(f, [INF] * 2, [-INF] * 2, [-INF] * 2, [INF] * 2, x=[1.0, 2.0])

    def test_steps_that_differ_only_in_the_sign(self):
        def f(x: Ratio):
            return {"a": 1.0 / scan(1.0, lambda s: where(x > s + 100, s, 0.0)),
                    "b": 1.0 / scan(1.0, lambda s: where(x > s + 100, s, -0.0))}
        self.expect(f, [INF] * 5, [-INF] * 5)

    def test_both_in_one_step(self):
        def f(x: Ratio):
            return 1.0 / scan(1.0, lambda s: where(x > 0.0, -0.0 * abs(s), 0.0))
        self.expect(f, [-INF, INF, -INF, INF, INF])

    def test_a_step_inside_a_step(self):
        def f(x: Ratio):
            def outer(zero):
                return scan(1.0, lambda s: scan(2.0, lambda u: where(x > u + s + 100, u, zero)) + zero)
            return {"a": 1.0 / outer(0.0), "b": 1.0 / outer(-0.0)}
        self.expect(f, [INF] * 5, [-INF] * 5)

    def test_a_captured_constant(self):
        def f(x: Ratio):
            plus, minus = weir.sqrt(0.0), -weir.sqrt(0.0)
            return {"a": 1.0 / scan(1.0, lambda s: where(x > s + 100, s, plus)),
                    "b": 1.0 / scan(1.0, lambda s: where(x > s + 100, s, minus))}
        self.expect(f, [INF] * 5, [-INF] * 5)


class Programs(unittest.TestCase):
    def test_a_strategy(self):
        """The size of a trade follows the sign: 1 / -0.0 is short, 1 / 0.0 long."""
        @strategy
        def s(open: Price, high: Price, low: Price, close: Price):
            return Orders(entry=weir.sign(1.0 / where(close > 0, -0.0, 1.0)))
        df = pd.DataFrame({c: [10.0, 11.0, 12.0] for c in ("open", "high", "low", "close")},
                          index=pd.date_range("2026-01-01", periods=3))
        for engine in ENGINES:
            with self.subTest(engine=engine):
                self.assertEqual(s.backtest(df, engine=engine).bars["position"].tolist()[1:], [-1.0, -1.0])
                live = s.live(engine=engine)
                steps = [live.update(*row) for row in df.itertuples(index=False)]
                self.assertEqual([p.values["position"] for p in steps[1:]], [-1.0, -1.0])

    def test_an_event_program(self):
        """A value computed on an event input's own clock has a program of its own."""
        def f(t: Time, x: Ratio, news: Events(bar="1D", v=Ratio)):
            seen = weir.rolling_max(where(news.v > 0.0, -0.0, news.v), 1, on=news)
            return 1.0 / where(x > 100, x, seen)
        sig = Signal(f, name="events")
        t = pd.date_range("2026-01-01", periods=3)
        df = pd.DataFrame({"t": t, "x": [1.0, 1.0, 1.0]})
        news = pd.DataFrame({"known_at": t[:1] + pd.Timedelta("1h"), "v": [5.0]})
        for engine in ENGINES:
            with self.subTest(engine=engine):
                self.assertEqual(np.asarray(sig.backtest(df, news=news, engine=engine))[-1], -INF)

    def test_a_sweep(self):
        """0.0 and -0.0 are two settings, and the reference is the one that was asked for."""
        def make(zero):
            @strategy
            def s(open: Price, high: Price, low: Price, close: Price):
                return Orders(entry=weir.sign(1.0 / where(close > 0, zero, 1.0)))
            return s
        close = 10.0 + np.arange(40.0)
        df = pd.DataFrame({c: close for c in ("open", "high", "low", "close")},
                          index=pd.date_range("2026-01-01", periods=40))
        for a, b in ((0.0, -0.0), (-0.0, 0.0)):
            with self.subTest(first=a):
                sw = weir.sweep(make, df, grid={"zero": [a, b]}, reference={"zero": b}, workers=1)
                self.assertEqual(len(sw.table), 2)
                self.assertEqual(sw.table["fingerprint"].nunique(), 2)
                self.assertEqual(sw.reference, 1)
                gains = sw.table["return_pct"].tolist()
                self.assertEqual([g > 0 for g in gains], [inverse(a) > 0, inverse(b) > 0])
        sw = weir.sweep(make, df, grid={"zero": [0.0]}, reference={"zero": -0.0}, workers=1)
        self.assertEqual((len(sw.table), sw.reference), (2, 1))
        sw = weir.sweep(make, df, grid={"zero": [0.0]}, reference={"zero": 0}, workers=1)
        self.assertEqual((len(sw.table), sw.reference), (1, 0))

    def test_a_reference_inside_a_container(self):
        from weir.sweep import _same_setting
        nan, grid = math.nan, np.array([0.0, 1.0])
        forms = (lambda z: z, lambda z: (z, 1), lambda z: [1, z], lambda z: {"a": z}, lambda z: {"a": [(z, 2)]},
                 lambda z: np.array([z]), lambda z: np.float64(z), lambda z: (np.array(z), "x"))
        for i, form in enumerate(forms):
            with self.subTest(form=i):
                self.assertTrue(_same_setting({"p": form(0.0)}, {"p": form(0.0)}))
                self.assertTrue(_same_setting({"p": form(-0.0)}, {"p": form(-0.0)}))
                self.assertFalse(_same_setting({"p": form(0.0)}, {"p": form(-0.0)}))
                self.assertFalse(_same_setting({"p": form(-0.0)}, {"p": form(0)}))
        for x, y, equal in ((1, 1.0, True), (0, 0.0, True), (0, False, True), ("a", "a", True), (None, None, True),
                            ((1, 2), (1, 2.0), True), ((1, 2), [1, 2], False), ((1,), (1, 2), False), (1, 2, False),
                            ({"a": 1}, {"a": 1}, True), ({"a": 1}, {"b": 1}, False), (nan, nan, True),
                            ((nan,), (nan,), True), (nan, float("nan"), False), (grid, grid, True),
                            (grid, grid.copy(), False), ("0", 0, False)):
            with self.subTest(x=x, y=y):
                self.assertEqual(_same_setting({"p": x}, {"p": y}), equal)


class _Unshared(dict):
    """A lowerer's table of nodes that never finds one: every expression gets nodes of its own."""

    def __contains__(self, key):
        return key[0] == "slot" and super().__contains__(key)  # another output of a `scan` is looked up here


class RandomPrograms(unittest.TestCase):
    N = int(os.environ.get("WEIR_PROPTEST_N", "300"))

    @staticmethod
    def program(seed):
        def f(a: Ratio, b: Ratio, c: Ratio):
            rng = random.Random(seed)

            def const():
                return rng.choice([0.0, -0.0, 0.0, -0.0, 1.0, -1.0])

            def num(d, leaves):
                k = rng.randrange(13) if d else rng.randrange(2)
                x = lambda: num(d - 1, leaves)  # noqa: E731
                if k == 0:
                    return weir.sign(1.0) * const() if rng.random() < 0.5 else where(leaves[0] > const(), const(), const())
                if k == 1:
                    return rng.choice(leaves)
                if k == 2:
                    return x() * x()
                if k == 3:
                    return x() + const()
                if k == 4:
                    return -x()
                if k == 5:
                    return 1.0 / x()
                if k == 6:
                    return where(x() > const(), x(), const())
                if k == 7:
                    return weir.fillna(x(), const())
                if k == 8:
                    return weir.minimum(x(), const())
                if k == 9:
                    return weir.lag(x(), rng.randint(1, 2))
                if k == 10:
                    return x() - x()
                if k == 11:
                    return scan(const(), lambda s: num(d - 1, [*leaves, s]))
                p, q = scan((const(), const()), lambda s, u: (num(d - 1, [*leaves, s]), num(d - 1, [*leaves, u])))
                return p * q
            return {f"o{j}": num(4, [a, b, c]) for j in range(3)}
        return f

    def test_sharing_never_changes_a_result(self):
        init = compiler._Lowerer.__init__

        def unshared(self, *args, **kwargs):
            init(self, *args, **kwargs)
            self.cse = _Unshared()

        both = 0
        for seed in range(self.N):
            sig = Signal(self.program(seed), name=f"minus_zero_{seed}")
            with mock.patch.object(compiler._Lowerer, "__init__", unshared):
                plain = Signal(self.program(seed), name=f"minus_zero_{seed}")
            both += " -0.0\n" in text(sig) and " 0.0\n" in text(sig).split("nodes", 1)[1]
            self.assertLessEqual(len(sig.ir.nodes), len(plain.ir.nodes))
            rng = np.random.default_rng(seed)
            cols = [rng.choice([0.0, -0.0, 1.0, -1.0, 2.5, np.nan], 12) for _ in range(3)]
            data = dict(zip("abc", cols))
            want = mat(plain, plain.backtest(**data, engine="python"))
            for engine in ENGINES:
                with self.subTest(seed=seed, engine=engine):
                    self.assertTrue(same(want, mat(sig, sig.backtest(**data, engine=engine))), f"\n{sig.explain()}")
                    live = sig.live(engine=engine)
                    self.assertTrue(same(want, live_mat(sig, [live.update(*row) for row in zip(*cols)])))
        self.assertGreater(both, self.N // 2)


if __name__ == "__main__":
    unittest.main()
