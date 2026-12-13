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
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import Ratio  # noqa: E402
from weir.compiler import Signal, _walk  # noqa: E402

N_PROGRAMS = int(os.environ.get("WEIR_PROPTEST_N", "300"))
HAS_RUST = weir.engine() == "rust"

TRANSCENDENTAL = {"log", "exp", "pow"}

# The Rust engine runs a backtest in blocks of this many ticks (`BLOCK` in
# engine/src/batch.rs); one test runs lengths around it.
ENGINE_BLOCK = 1024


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


def gen_ticked(rng, prices, unit, depth):
    if depth == 0:
        return rng.choice(prices)
    a = gen_ticked(rng, prices, unit, depth - 1)
    kind = rng.randrange(12)
    if kind == 0:
        return a + gen_ticked(rng, prices, unit, depth - 1)
    if kind == 1:
        return a - gen_ticked(rng, prices, unit, depth - 1)
    if kind == 2:
        return a * rng.randint(-5, 5)
    if kind == 3:
        return weir.rolling_sum(a, rng.randint(1, 7))
    if kind == 4:
        return weir.cumsum(a)
    if kind == 5:
        return weir.diff(a, rng.randint(1, 3))
    if kind == 6:
        return weir.where(a < 0, -a, gen_ticked(rng, prices, unit, depth - 1))
    if kind == 7:
        return weir.scan(0, lambda prev: gen_ticked(rng, [prev, a], unit, depth - 1) + prev, unit=unit)
    if kind == 8:
        return weir.ffill(a)
    if kind == 9:
        return weir.fillna(a, rng.randint(-3, 3) * unit.tick)
    if kind == 10:
        return weir.minimum(a, rng.choice(prices))
    return weir.rolling_max(a, rng.randint(1, 7))


def random_ticked_signal(seed: int) -> Signal:
    ticks = ("0.01", "0.25", "0.05", "0.03125", "5", "1/3",
             # numerator and denominator near 2^52: tick * 2 and tick / 2 stay within the 2^53 limit (W0210)
             "4503599627370495/4503599627370449")
    unit = weir.Price(tick=ticks[seed % len(ticks)])

    def prog(a: unit, b: unit, c: unit):
        rng = random.Random(seed)
        x = gen_ticked(rng, [a, b, c], unit, rng.randint(3, 6))
        if seed % 3 == 0:
            return x
        if seed % 3 == 1:
            return {"coarse": weir.retick(x, unit.tick * 2, rounding="nearest"),
                    "finer": weir.retick(x, unit.tick / 2),
                    # a scale source/target whose numerator or denominator exceeds 2^53: 256-bit retick
                    "across": weir.retick(x, Fraction(4503599627370493, 4503599627370491), rounding="nearest"),
                    "mixed": a + weir.ema(x, 3)}
        return {"fixed": x, "float": weir.as_float(x),
                "rounded": weir.retick(weir.rolling_mean(b, 2), unit.tick, rounding="nearest")}

    return Signal(prog, name=f"random_ticked_{seed}")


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


# NaNs of both signs, some with a payload (``signed=True``): every output NaN
# must be the same NaN in every engine and schedule (LUC-137), so this file's
# own tests feed NaNs that can be told apart. The default leaves the data as
# the compatibility digests (``rolling_compat``, ``operators_compat``) recorded it.
NAN_BITS = np.array([0x7FF8000000000000, 0xFFF8000000000000, 0x7FF8000000000001, 0xFFF80000DEADBEEF],
                    dtype=np.uint64).view(np.float64)


def signed_nans(rng, col):
    """Replace each NaN in ``col`` with one of ``NAN_BITS``, at random."""
    where = np.isnan(col)
    col[where] = rng.choice(NAN_BITS, int(where.sum()))


def random_data(seed: int, size=None, signed=False):
    rng = np.random.default_rng(seed)
    T = int(rng.choice([0, 1, 3, 17, 60, 150, 240, 400, 600])) if size is None else size
    cols = []
    for _ in range(3):
        c = rng.normal(0, 1, T) * rng.choice([1e-3, 1.0, 1e4])
        c[rng.random(T) < 0.03] = np.nan
        if signed:
            signed_nans(rng, c)
        if T and rng.random() < 0.3:
            c[rng.integers(0, T)] = rng.choice([np.inf, -np.inf, 0.0])
        cols.append(c)
    return cols


def random_tick_data(seed, tick, size=None, signed=False):
    rng = np.random.default_rng(seed)
    if size is None:
        size = int(rng.choice([0, 1, 3, 17, 60, 150]))
    bound = 2**50 if seed % 4 == 0 else 10_000
    cols = []
    for _ in range(3):
        values = np.array([float(int(n) * tick) for n in rng.integers(-bound, bound, size)], dtype=np.float64)
        values[rng.random(size) < 0.1] = np.nan
        if signed:
            signed_nans(rng, values)
        cols.append(values)
    return cols


def program_cases(offset=0):
    for seed in range(N_PROGRAMS):
        yield seed, random_signal(seed), random_data(seed + offset, signed=True)
    for seed in range(max(1, N_PROGRAMS // 3)):
        sig = random_ticked_signal(seed)
        yield seed, sig, random_tick_data(seed + offset, sig.inputs[0][1].tick, signed=True)


def history(sig, cols, engine):
    a, b, c = cols
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="fixed-point overflow:", category=RuntimeWarning)
        return mat(sig, sig.backtest(a=a, b=b, c=c, engine=engine))


def same(a, b) -> bool:
    """Bitwise equality, NaNs included: a NaN's sign and payload must match too (LUC-137)."""
    a, b = np.ascontiguousarray(a, dtype=np.float64), np.ascontiguousarray(b, dtype=np.float64)
    return a.shape == b.shape and bool(np.all(a.view(np.int64) == b.view(np.int64)))


class Guarantees(unittest.TestCase):
    def _engines(self):
        return ["python", "rust"] if HAS_RUST else ["python"]

    def test_backtest_equals_live_bitwise(self):
        for _, sig, cols in program_cases():
            a, b, c = cols
            for engine in self._engines():
                hist = history(sig, cols, engine)
                live = sig.live(engine=engine)
                ticks = live_mat(sig, [live.update(x, y, z) for x, y, z in zip(a, b, c)])
                with self.subTest(program=sig.name, engine=engine):
                    self.assertTrue(same(hist, ticks), f"\n{sig.explain()}")
                    warmup = sig.live(engine=engine)
                    fed = mat(sig, warmup.warmup(a=a, b=b, c=c))
                    self.assertTrue(same(hist, fed))
                    self.assertEqual(live.overflowed, warmup.overflowed)

    @unittest.skipUnless(HAS_RUST, "Rust engine not built")
    def test_backtest_equals_live_across_blocks(self):
        """Lengths around the Rust engine's block size: kernel state must carry
        from one block to the next exactly as it does from one tick to the next."""
        n = max(1, N_PROGRAMS // 6)
        for T in (ENGINE_BLOCK - 1, ENGINE_BLOCK, ENGINE_BLOCK + 1, 2 * ENGINE_BLOCK + 3):
            cases = [(random_signal(s), random_data(s + 40_000, T, signed=True)) for s in range(n)]
            for s in range(max(1, n // 3)):
                sig = random_ticked_signal(s)
                cases.append((sig, random_tick_data(s + 40_000, sig.inputs[0][1].tick, T, signed=True)))
            for sig, cols in cases:
                a, b, c = cols
                hist = history(sig, cols, "rust")
                live = sig.live(engine="rust")
                fed = mat(sig, live.warmup(a=a, b=b, c=c))
                with self.subTest(program=sig.name, T=T):
                    self.assertTrue(same(hist, fed), f"\n{sig.explain()}")

    def test_no_lookahead(self):
        for seed, sig, cols in program_cases(10_000):
            T = len(cols[0])
            if T < 2:
                continue
            k = T // 2
            tick = sig.inputs[0][1].tick
            if tick is None:
                rng = np.random.default_rng(seed)
                future = [rng.normal(0, 50, T - k) for _ in cols]
            else:
                future = random_tick_data(seed + 30_000, tick, T - k, signed=True)
            changed = [np.concatenate([col[:k], tail]) for col, tail in zip(cols, future)]
            for engine in self._engines():
                before = history(sig, cols, engine)
                after = history(sig, changed, engine)
                with self.subTest(program=sig.name, engine=engine):
                    self.assertTrue(same(before[:, :k], after[:, :k]), "future data changed a past output")

    @unittest.skipUnless(HAS_RUST, "Rust engine not built")
    def test_rust_matches_python_reference(self):
        checked = 0
        for _, sig, cols in program_cases(20_000):
            if any(n.op in TRANSCENDENTAL for n in sig.ir.walk()):
                continue
            py = history(sig, cols, "python")
            rs = history(sig, cols, "rust")
            with self.subTest(program=sig.name):
                self.assertTrue(same(py, rs), f"\n{sig.explain()}")
                if sig.ir.ticked:
                    live_py, live_rs = sig.live(engine="python"), sig.live(engine="rust")
                    for runner in (live_py, live_rs):
                        runner.warmup(a=cols[0], b=cols[1], c=cols[2])
                    self.assertEqual(live_py.overflowed, live_rs.overflowed)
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
