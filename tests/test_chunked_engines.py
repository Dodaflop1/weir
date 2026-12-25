"""Design 0032, D3 and D4 (engine level): a backtest given its rows in chunks has the bits of one whole backtest,
however they are cut, in both engines, on random programs, panels and data. ``PyBatchRun`` and
``PyPanelBatchRun`` are the reference for ``RustBatchRun`` and ``RustPanelBatchRun``."""

import os
import random
import sys
import unittest
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

from test_guarantees import (ENGINE_BLOCK, HAS_RUST, TRANSCENDENTAL, program_cases, random_data,  # noqa: E402
                             random_signal, same)

from weir import engine_py  # noqa: E402

ENGINES = ["python", "rust"] if HAS_RUST else ["python"]


def program(sig, engine):
    from weir.compiler import _engine
    return sig._program(_engine(engine, sig.ir))


def cuts(rng, n, kind):
    """Chunks of 0..n: ``kind`` rows each, or random lengths (empty chunks among them) for 0."""
    out, a = [], 0
    while a < n:
        b = min(n, a + (kind or rng.choice([0, 1, 2, rng.randrange(1, 60), rng.randrange(1, 400)])))
        out.append((a, b))
        a = b
    return out


def chunked(prog, cols, at):
    run = prog.batch_run()
    parts = [run.run([c[a:b] for c in cols]) for a, b in at]
    assert run.rows == len(cols[0])
    return np.concatenate(parts, axis=1) if parts else np.empty((len(prog.ir.outputs), 0)), run.overflows


def whole(prog, cols):
    """The whole backtest's outputs, and the overflow warning's text (None without one)."""
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        out = prog.batch(cols)
    return out, [str(w.message) for w in got if "overflow" in str(w.message)]


class Singles(unittest.TestCase):
    def check(self, sig, cols, kinds, rng):
        cols = [np.asarray(c, dtype=np.float64) for c in cols]
        for engine in ENGINES:
            prog = program(sig, engine)
            expected, said = whole(prog, cols)
            for kind in kinds:
                at = cuts(rng, len(cols[0]), kind)
                got, (count, first) = chunked(prog, cols, at)
                with self.subTest(program=sig.name, engine=engine, chunks=at[:8]):
                    self.assertTrue(same(got, expected))
                    self.assertEqual(bool(said), count > 0)
                    if said:
                        self.assertIn(f"{count} ", said[0])
                        self.assertIn(f"row {first}", said[0])

    def test_random_programs_random_cuts(self):
        for seed, sig, cols in program_cases(offset=1000):
            if seed % 2:
                continue
            arrays, _, _ = sig._read(None, dict(zip("abc", cols)))
            self.check(sig, arrays, [0, 1 + seed % 3], random.Random(seed))

    @unittest.skipUnless(HAS_RUST, "Rust engine not built")
    def test_around_the_engines_block(self):
        for seed in range(12):
            sig, cols = random_signal(seed), random_data(seed, 2 * ENGINE_BLOCK + 40, signed=True)
            prog = program(sig, "rust")
            expected = prog.batch(cols)
            for kind in (ENGINE_BLOCK - 1, ENGINE_BLOCK, ENGINE_BLOCK + 1, 2, 0):
                got, _ = chunked(prog, cols, cuts(random.Random(seed), len(cols[0]), kind))
                self.assertTrue(same(got, expected), (sig.name, kind))

    def test_a_kernel_that_starts_afresh_is_caught(self):
        """Design 0032, §4's planted bug: state not kept between calls."""
        def broken(self, columns):
            self._kept = [{}, {}]
            return run(self, columns)
        run = engine_py.PyBatchRun.run
        caught = 0
        try:
            engine_py.PyBatchRun.run = broken
            for seed in range(20):
                sig, cols = random_signal(seed), random_data(seed, 60)
                prog = program(sig, "python")
                got, _ = chunked(prog, cols, [(0, 30), (30, 60)])
                caught += not same(got, prog.batch(cols))
        finally:
            engine_py.PyBatchRun.run = run
        self.assertGreater(caught, 5)


def panel_cases():
    """(seed, program, its layout, whether it trades absent lanes): random `cs_*` signals, sleeved strategies and
    portfolios, on random panels with listings, delistings and gaps."""
    import test_cross_section
    import test_panel_strategies
    import test_portfolio
    for seed in range(24):
        yield seed, test_cross_section.random_panel_signal(seed), test_cross_section.program_panel(seed)
        case = test_panel_strategies.panel_case(seed)
        if case is not None:
            yield seed, case[0], case[2]
        absent = {"absent": "last_close", "fills": "tradingview"} if seed % 2 else {}
        yield seed, test_portfolio.random_portfolio(seed, **absent), test_portfolio.random_panel(seed)


class Panels(unittest.TestCase):
    def run_chunks(self, prog, cols, t, lane, N, at, absent):
        run = prog.panel_batch_run(1)
        run.add_lanes(N - 1)
        self.assertEqual(run.lanes, N)
        parts = []
        for r0, r1 in at:
            a, b = np.searchsorted(t, [r0, r1])
            fills = None if absent is None else []
            parts.append(run.run([c[a:b] for c in cols], t[a:b] - r0, lane[a:b], r1 - r0, fills))
            if fills:
                absent += [(int(r) + r0, *rest) for r, *rest in fills]
        self.assertEqual(run.cells, len(t))
        return np.concatenate(parts, axis=1), run.overflows

    def test_random_panels_random_cuts(self):
        traded = 0
        for seed, sig, df in panel_cases():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                layout = sig._prepare_panel("long", df, {})
            rng = random.Random(seed)
            t, lane, cells = layout.engine
            T, N = layout.g.shape
            if not N:
                continue
            absent = getattr(sig, "absent", None) == "last_close"
            outs = {}
            for engine in ENGINES:
                prog = program(sig, engine)
                fills = [] if absent else None
                expected = prog.batch_panel_long(layout.arrays, t, lane, N, T, cells, absent_fills=fills)
                for kind in (0, 1, 7):
                    made = [] if absent else None
                    got, _ = self.run_chunks(prog, layout.arrays, t, lane, N, cuts(rng, T, kind), made)
                    with self.subTest(program=sig.name, engine=engine, seed=seed, kind=kind):
                        self.assertTrue(same(got, expected))
                        self.assertEqual(made, fills)
                outs[engine] = expected
                traded += len(fills or ())
            if HAS_RUST and not any(n.op in TRANSCENDENTAL for n in sig.ir.walk()):
                self.assertTrue(same(outs["python"], outs["rust"]), sig.name)
        self.assertGreater(traded, 0, "no portfolio traded an absent lane")


if __name__ == "__main__":
    unittest.main()
