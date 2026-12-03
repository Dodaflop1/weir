"""Property tests for Weir's core guarantees, on randomly generated programs.

For hundreds of random signals (built through the public API, so the front end
is exercised too) and random data with NaNs:

1. backtest == live, bit for bit (same kernels, two schedules);
2. no lookahead: changing data after time k never changes outputs before k;
3. the Rust engine matches the Python reference engine bit for bit
   (for programs without log/exp/pow, whose libm results may differ by an ulp).
"""

import os
import random
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import Ratio  # noqa: E402
from weir.compiler import Signal, _walk  # noqa: E402

N_PROGRAMS = int(os.environ.get("WEIR_PROPTEST_N", "300"))
HAS_RUST = weir.engine() == "rust"

TRANSCENDENTAL = {"log", "exp", "pow"}


TIME_WINDOWS = ["1us", "1s", "30s", "5min", "20min", "1h", "1d"]


def gen_time(rng, x, t):
    """A time window (#3) over `x`, reading the timestamp input `t`."""
    w = rng.choice(TIME_WINDOWS)
    k = rng.randrange(8)
    if k == 6:
        return weir.ema(x, halflife=w, t=t)
    if k == 7:
        return weir.zscore(x, w, t=t)
    return [weir.rolling_sum, weir.rolling_mean, weir.rolling_var, weir.rolling_std, weir.rolling_min,
            weir.rolling_max][k](x, w, t=t)


def gen_num(rng: random.Random, leaves, d: int, t=None):
    """A random numeric program. With a timestamp input `t`, it also draws time
    windows; without one it consumes the same random numbers as before, so the
    programs of a given seed do not change."""
    if d <= 0 or rng.random() < 0.07:
        if rng.random() < 0.1:
            return rng.choice([0.0, 1.0, -2.5, 0.5]) * rng.choice(leaves) + rng.choice([0.0, 1.0])
        return rng.choice(leaves)
    x = lambda: gen_num(rng, leaves, d - 1, t)  # noqa: E731
    if t is not None and rng.random() < 0.2:
        return gen_time(rng, x(), t)
    k = rng.randrange(32)
    if k >= 29:
        return gen_scan(rng, leaves, d - 1, t)
    if k == 27:
        return weir.bars_since(gen_bool(rng, leaves, d - 1, t))
    if k == 28:
        return weir.rolling_count(gen_bool(rng, leaves, d - 1, t), rng.randint(1, 12))
    if k == 0:
        return x() + x()
    if k == 1:
        return x() - x()
    if k == 2:
        return x() * x()
    if k == 3:
        return x() / x()
    if k == 4:
        return -x()
    if k == 5:
        return abs(x())
    if k == 6:
        return weir.sign(x())
    if k == 7:
        return weir.sqrt(abs(x()))
    if k == 8:
        return rng.choice([weir.log(abs(x()) + 1.0), weir.exp(weir.clip(x(), -5.0, 5.0)), x() ** 3])
    if k == 9:
        return weir.lag(x(), rng.randint(1, 6))
    if k == 10:
        return weir.rolling_sum(x(), rng.randint(1, 12))
    if k == 11:
        return weir.rolling_mean(x(), rng.randint(1, 12))
    if k == 12:
        return weir.rolling_std(x(), rng.randint(2, 12))
    if k == 13:
        return weir.rolling_var(x(), rng.randint(2, 12))
    if k == 14:
        return weir.rolling_min(x(), rng.randint(1, 12))
    if k == 15:
        return weir.rolling_max(x(), rng.randint(1, 12))
    if k == 16:
        return weir.ema(x(), rng.randint(1, 15))
    if k == 17:
        return rng.choice([weir.cumsum, weir.cummax, weir.cummin])(x())
    if k == 18:
        return rng.choice([weir.expanding_mean, weir.expanding_std])(x())
    if k == 19:
        return weir.ffill(x())
    if k == 20:
        return weir.diff(x(), rng.randint(1, 4))
    if k == 21:
        return weir.pct_change(x(), rng.randint(1, 4))
    if k == 22:
        return weir.zscore(x(), rng.randint(2, 10))
    if k == 23:
        return rng.choice([weir.minimum, weir.maximum])(x(), x())
    if k == 24:
        return weir.clip(x(), -1.0, 1.0)
    if k == 25:
        return weir.where(gen_bool(rng, leaves, d - 1, t), x(), x())
    if k == 26:
        return weir.fillna(x(), 0.0)
    return x() ** 2


def gen_bool(rng, leaves, d, t=None):
    x = lambda: gen_num(rng, leaves, d - 1, t)  # noqa: E731
    k = rng.randrange(8)
    if k == 0:
        return x() > x()
    if k == 1:
        return x() <= x()
    if k == 2:
        return x() == x()
    if k == 3 and d > 1:
        return gen_bool(rng, leaves, d - 1, t) & gen_bool(rng, leaves, d - 1, t)
    if k == 4 and d > 1:
        return gen_bool(rng, leaves, d - 1, t) | gen_bool(rng, leaves, d - 1, t)
    if k == 5 and d > 1:
        return ~gen_bool(rng, leaves, d - 1, t)
    if k == 6:
        return weir.isnan(x())
    return x() != x()


INITS = [0.0, 1.0, -2.5, float("nan")]


def gen_scan(rng, leaves, d, t=None):
    """Recursive state. The step is itself a random program over the state and
    the outer leaves, so bodies contain stateful ops, captures and nested scans."""
    k = rng.randrange(3)
    if k == 0:  # one numeric state variable
        return weir.scan(rng.choice(INITS), lambda s: gen_num(rng, leaves + [s], d, t))
    if k == 1:  # two state variables
        p, q = weir.scan((rng.choice(INITS), rng.choice(INITS)),
                         lambda s, u: (gen_num(rng, leaves + [s, u], d, t), gen_num(rng, leaves + [u], d, t)))
        return rng.choice([p, q, p - q])
    # a boolean latch: set on one condition, reset on another
    z = weir.scan(rng.random() < 0.5, lambda z: weir.where(gen_bool(rng, leaves, d, t), True,
                                                           weir.where(gen_bool(rng, leaves, d, t), False, z)))
    return weir.where(z, gen_num(rng, leaves, d, t), gen_num(rng, leaves, d, t))


def random_signal(seed: int) -> Signal:
    """One in three random signals has several outputs that share work."""
    def prog(a: Ratio, b: Ratio, c: Ratio):
        rng = random.Random(seed)
        d = rng.randint(3, 8)
        if seed % 3 != 2:
            return gen_num(rng, [a, b, c], d)
        shared = gen_num(rng, [a, b, c], d - 1)
        return {f"o{j}": gen_num(rng, [a, b, c, shared], d - 1) for j in range(rng.randint(2, 4))}

    return Signal(prog, name=f"random_{seed}")


def mat(sig, out) -> np.ndarray:
    """Any signal result as an (n_outputs, T) array."""
    if isinstance(out, pd.DataFrame):
        return out.to_numpy().T
    return np.asarray(out, dtype=np.float64).reshape(1, -1)


def live_mat(sig, rows) -> np.ndarray:
    """Per-tick `update` results (floats or dicts) as an (n_outputs, T) array."""
    k = len(sig.ir.outputs)
    vals = [list(r.values()) if isinstance(r, dict) else [r] for r in rows]
    return np.array(vals, dtype=np.float64).reshape(len(rows), k).T


def random_data(seed: int):
    rng = np.random.default_rng(seed)
    T = int(rng.choice([0, 1, 3, 17, 60, 150, 240, 400, 600]))
    cols = []
    for _ in range(3):
        c = rng.normal(0, 1, T) * rng.choice([1e-3, 1.0, 1e4])
        c[rng.random(T) < 0.03] = np.nan
        if T and rng.random() < 0.3:
            c[rng.integers(0, T)] = rng.choice([np.inf, -np.inf, 0.0])
        cols.append(c)
    return cols


def same(a, b) -> bool:
    """Bitwise equality, treating every NaN as equal."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    both_nan = np.isnan(a) & np.isnan(b)
    return bool(np.all(both_nan | (a.view(np.int64) == b.view(np.int64))))


class Guarantees(unittest.TestCase):
    def _engines(self):
        return ["python", "rust"] if HAS_RUST else ["python"]

    def test_backtest_equals_live_bitwise(self):
        for seed in range(N_PROGRAMS):
            sig = random_signal(seed)
            a, b, c = random_data(seed)
            for engine in self._engines():
                hist = mat(sig, sig.backtest(a=a, b=b, c=c, engine=engine))
                live = sig.live(engine=engine)
                ticks = live_mat(sig, [live.update(x, y, z) for x, y, z in zip(a, b, c)])
                with self.subTest(seed=seed, engine=engine):
                    self.assertTrue(same(hist, ticks), f"\n{sig.explain()}")
                    fed = mat(sig, sig.live(engine=engine).warmup(a=a, b=b, c=c))
                    self.assertTrue(same(hist, fed))

    def test_no_lookahead(self):
        for seed in range(N_PROGRAMS):
            sig = random_signal(seed)
            a, b, c = random_data(seed + 10_000)
            T = len(a)
            if T < 2:
                continue
            k = T // 2
            rng = np.random.default_rng(seed)
            a2, b2, c2 = (np.concatenate([col[:k], rng.normal(0, 50, T - k)]) for col in (a, b, c))
            for engine in self._engines():
                before = mat(sig, sig.backtest(a=a, b=b, c=c, engine=engine))
                after = mat(sig, sig.backtest(a=a2, b=b2, c=c2, engine=engine))
                with self.subTest(seed=seed, engine=engine):
                    self.assertTrue(same(before[:, :k], after[:, :k]), "future data changed a past output")

    @unittest.skipUnless(HAS_RUST, "Rust engine not built")
    def test_rust_matches_python_reference(self):
        checked = 0
        for seed in range(N_PROGRAMS):
            sig = random_signal(seed)
            if any(n.op in TRANSCENDENTAL for n in sig.ir.walk()):
                continue
            a, b, c = random_data(seed + 20_000)
            py = mat(sig, sig.backtest(a=a, b=b, c=c, engine="python"))
            rs = mat(sig, sig.backtest(a=a, b=b, c=c, engine="rust"))
            with self.subTest(seed=seed):
                self.assertTrue(same(py, rs), f"\n{sig.explain()}")
            checked += 1
        self.assertGreater(checked, N_PROGRAMS // 2)

    def test_generator_covers_multiple_outputs(self):
        multi = [len(random_signal(s).ir.outputs) for s in range(N_PROGRAMS)]
        self.assertGreater(sum(k > 1 for k in multi), N_PROGRAMS // 5)

    def test_generator_covers_conditions(self):
        """`bars_since` and `rolling_count` (#10) appear often enough to be tested,
        including inside scan bodies."""
        seen = {"barssince": 0, "rcount": 0}
        in_body = 0
        for seed in range(N_PROGRAMS):
            ir = random_signal(seed).ir
            for op in seen:
                seen[op] += any(n.op == op for n in ir.walk())
            in_body += any(m.op in seen for n in ir.nodes if n.op == "scan" for m in _walk(n.body.nodes))
        for op, k in seen.items():
            self.assertGreater(k, N_PROGRAMS // 10, op)
        self.assertGreater(in_body, N_PROGRAMS // 50)

    def test_generator_covers_scans(self):
        """The property tests above only mean something for `scan` if many
        random programs contain one, some with several variables or nested."""
        with_scan = multi = nested = 0
        for seed in range(N_PROGRAMS):
            ir = random_signal(seed).ir
            outer = [n for n in ir.nodes if n.op == "scan"]
            with_scan += bool(outer)
            multi += any(n.body.n_state > 1 for n in ir.walk() if n.op == "scan")
            nested += any(m.op == "scan" for n in outer for m in _walk(n.body.nodes))
        self.assertGreater(with_scan, N_PROGRAMS // 5)
        self.assertGreater(multi, N_PROGRAMS // 20)
        self.assertGreater(nested, N_PROGRAMS // 50)


if __name__ == "__main__":
    unittest.main()
