"""Output selection on the long entry point (design 0017, phase 5).

A sweep reduces each setting to a few columns (D16), so on an intraday
panel it asks the engine to store only those: ``batch_panel_long(...,
outputs=[...])`` on both engines (the Rust engine through
``weir_panel_batch_long_outputs``). Every output is still computed.

* **Selected == full, bit for bit:** random selections (subsets in random
  order, repeats, single outputs, every output reversed) on random panel
  signals with ``cs_*`` ops, every ``cs_*`` op, panel strategies with sleeves
  (delistings, gaps), portfolios and reversing two-exit strategies; dense
  panels (every cell present) and sparse ones (15%); on each engine, against
  the same engine's full long run and the dense grid's run. Rust's selected
  columns equal Python's.
* **The sweep:** its table, returns, trade counts and kept curves are
  identical with and without the selection (``sweep._outputs`` returning
  None), on long and wide panels, strategies, two-exit strategies and
  portfolios, both engines, in-process and in worker processes; and it
  selects exactly the columns its reduction reads.
* **Planted bugs**, each caught and reverted: an engine ignoring the
  selection, the sweep selecting the wrong equity column, and the reduction
  reading a selected output by its index instead of its place.
  (The Rust engine's own are in ``engine/src/panel_tests.rs``.)
"""

import multiprocessing as mp
import os
import random
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import sweep_factories as F  # noqa: E402
import test_sparse_panels as sp  # noqa: E402
import weir  # noqa: E402
from test_sweep import returns_mismatch, row_mismatch, run, table_mismatch  # noqa: E402
from weir import engine_py, panel  # noqa: E402
from weir.compiler import _engine  # noqa: E402

S = sys.modules["weir.sweep"]
HAS_RUST = sp.HAS_RUST
ENGINES = sp.ENGINES
HAS_FORK = "fork" in mp.get_all_start_methods()
if HAS_RUST:
    from weir import engine_rust


def selections(k: int, seed: int) -> list:
    """Output selections for a program with k outputs: the first alone, the last alone, every output in
    reverse, a repeat, and random subsets in random order."""
    rng = random.Random(seed)
    out = [[0], [k - 1], list(range(k))[::-1], [k - 1, 0, k - 1]]
    for _ in range(3):
        out.append(rng.sample(range(k), rng.randint(1, k)))
    return out


def engine_calls(prog, df, engine):
    """(program, the long layout's arguments, the dense grid's) for ``prog`` on ``df``."""
    layout = sp.quiet(prog._prepare, df)
    t, lane, cells = layout.engine
    T, N = layout.g.shape
    program = prog._program(_engine(engine, prog.ir))
    return program, (layout.arrays, t, lane, N, T, cells), layout


def cases():
    """Every corpus of the long layout's tests, on sparse (15%) and dense (every cell) panels."""
    out = sp.signal_cases()[::2] + sp.strategy_cases()[::2]
    for presence in (1.0, 0.15):
        df = sp.presence_frame(presence)
        out += [(f"{p.name}@{presence:.0%}", p, df) for p in sp.presence_programs()]
    return out


def selection_mismatches(cases, engines=ENGINES) -> list:
    """Where a selected run differs from the full long run, or from the dense grid, on any case."""
    bad = []
    for name, prog, df in cases:
        for engine in engines:
            program, args, layout = engine_calls(prog, df, engine)
            full = sp.quiet(program.batch_panel_long, *args)
            dense = sp.quiet(sp._via_grid, program, *args)
            k = full.shape[0]
            for sel in selections(k, len(name)):
                try:
                    got = sp.quiet(program.batch_panel_long, *args, outputs=sel)
                except Exception as e:  # noqa: BLE001 - a planted bug may crash
                    bad.append((name, engine, sel, f"raised {type(e).__name__}: {e}"))
                    continue
                if not (sp.bits_equal(got, full[sel]) and sp.bits_equal(got, dense[sel])):
                    bad.append((name, engine, sel, "values"))
            # through the run step a sweep calls: the long rows' order, the same bits
            sel = selections(k, 1)[-1]
            run_full = prog._run(layout, _engine(engine, prog.ir))
            if not sp.bits_equal(sp.quiet(prog._run, layout, _engine(engine, prog.ir), outputs=sel), run_full[sel]):
                bad.append((name, engine, sel, "_run"))
    return bad


class SelectedEqualsFull(unittest.TestCase):
    def test_every_corpus_on_each_engine(self):
        cs = cases()
        kinds = {type(p).__name__ for _, p, _ in cs}
        self.assertTrue({"Signal", "Strategy", "Portfolio"} <= kinds, kinds)
        self.assertTrue(any(getattr(p, "sleeves", None) for _, p, _ in cs))
        self.assertEqual(selection_mismatches(cs), [])

    @unittest.skipUnless(HAS_RUST, "Rust engine not built")
    def test_rust_equals_python(self):
        bad = []
        for name, prog, df in cases():
            if sp.transcendental(prog):
                continue  # libm's log / exp / pow may differ from Python's by an ulp
            (py, args, _), (rs, _, _) = engine_calls(prog, df, "python"), engine_calls(prog, df, "rust")
            for sel in selections(len(prog.ir.outputs), 7):
                if not sp.bits_equal(sp.quiet(py.batch_panel_long, *args, outputs=sel),
                                     sp.quiet(rs.batch_panel_long, *args, outputs=sel)):
                    bad.append((name, sel))
        self.assertEqual(bad, [])

    def test_one_instrument_is_sliced(self):
        prog = F.orders_factory(seed=1)
        df = F.single(T=300, seed=2)
        for engine in ENGINES:
            layout = sp.quiet(prog._prepare, df)
            full = prog._run(layout, _engine(engine, prog.ir))
            self.assertTrue(sp.bits_equal(prog._run(layout, _engine(engine, prog.ir), outputs=[3, 0]), full[[3, 0]]))

    def test_refusals(self):
        _, prog, df = sp.strategy_cases()[0]
        for engine in ENGINES:
            program, args, _ = engine_calls(prog, df, engine)
            k = len(prog.ir.outputs)
            with self.assertRaisesRegex(ValueError, f"output {k} was selected, but the program has {k} outputs"):
                program.batch_panel_long(*args, outputs=[0, k])
            with self.assertRaisesRegex(ValueError, "output -1 was selected"):
                program.batch_panel_long(*args, outputs=[-1])
            with self.assertRaises(TypeError):
                program.batch_panel_long(*args, outputs=[0.5])
            self.assertEqual(program.batch_panel_long(*args, outputs=[]).shape, (0, len(args[1])))

    @unittest.skipUnless(HAS_RUST, "Rust engine not built")
    def test_the_rust_engine_checks_too(self):
        # past the Python check: the C call refuses an index that is not an output
        _, prog, df = sp.strategy_cases()[0]
        program, args, _ = engine_calls(prog, df, "rust")
        k = len(prog.ir.outputs)
        with mock.patch.object(engine_py, "output_selection", lambda outputs, k: np.asarray(outputs, dtype=np.intp)):
            with self.assertRaisesRegex(RuntimeError, f"output {k} was selected"):
                program.batch_panel_long(*args, outputs=[k])


# --- the sweep -----------------------------------------------------------------------------------
def unselected(prog, layout):
    return None


def sweep_mismatch(make, data, engine, workers=1, **kw) -> str | None:
    """Where the sweep with output selection differs from the sweep without it, if anywhere."""
    a = run(make, data, engine=engine, workers=workers, freq="D", **kw)
    with mock.patch.object(S, "_outputs", unselected):
        b = run(make, data, engine=engine, workers=workers, freq="D", **kw)
    for what, m in (("table", table_mismatch(a.table, b.table)), ("returns", returns_mismatch(a.returns, b.returns)),
                    ("trade counts", returns_mismatch(a.trade_counts(), b.trade_counts()))):
        if m:
            return f"{what}: {m}"
    if a.kept != b.kept:
        return "kept rows"
    for i in a.kept:
        if not (a.curve(i).index.equals(b.curve(i).index) and sp.bits_equal(a.curve(i), b.curve(i))):
            return f"curve {i}"
    if not a.table["error"].isna().all():
        return f"errors: {a.table['error'].dropna().tolist()}"
    return None


def sweep_cases(engine):
    df = F.a_panel(8, n=5, T=200)
    n = df.index.get_level_values(1).nunique()
    settings = F.random_grid(8, 6 if engine == "python" else 12, seed=list(range(8)), fast=[2, 4, 7],
                             slow=[12, 20], comm=[0.0, 0.1], sleeves=[n, n + 2])
    two = F.two_exit_panel(1)
    m = two.index.get_level_values(1).nunique()
    grid = {"kind": ["top", "z", "rank"], "k": [1, 2], "fee": [0.0, 0.2], "fills": ["tradingview", "close"]}
    if engine == "python":
        grid = {"kind": ["top", "z"], "k": [2], "fee": [0.1], "fills": ["tradingview"]}
    return [("strategies, long", F.orders_factory, df, {"settings": settings}),
            ("strategies, wide", F.orders_factory, F.wide(df), {"settings": settings}),
            ("two exits", F.reversing_factory, two, {"grid": {"seed": [1, 5, 9], "sleeves": [m]}}),
            ("portfolios", F.portfolio_factory, F.portfolio_panel(4), {"grid": grid})]


class SweepWithAndWithoutSelection(unittest.TestCase):
    def test_tables_identical(self):
        for engine in ENGINES:
            for name, make, data, kw in sweep_cases(engine):
                with self.subTest(engine=engine, case=name):
                    self.assertIsNone(sweep_mismatch(make, data, engine, **kw))

    @unittest.skipUnless(HAS_FORK, "fork is not available")
    def test_in_worker_processes(self):
        name, make, data, kw = sweep_cases(ENGINES[-1])[0]
        self.assertIsNone(sweep_mismatch(make, data, ENGINES[-1], workers=2, **kw))

    def test_rows_still_equal_alone(self):
        # D13 with the selection on: each row is its setting's own backtest, bit for bit
        for engine in ENGINES:
            name, make, data, kw = sweep_cases(engine)[0]
            sw = run(make, data, engine=engine, workers=1, freq="D", **kw)
            self.assertIsNone(row_mismatch(sw, data, engine))

    def test_the_columns_selected(self):
        seen = []
        real = engine_py.PyProgram.batch_panel_long

        def spy(self, columns, t, lane, lanes, rows, cells=None, outputs=None):
            seen.append(outputs)
            return real(self, columns, t, lane, lanes, rows, cells, outputs=outputs)

        cases = {name: (make, data, kw) for name, make, data, kw in sweep_cases("python")}
        with mock.patch.object(engine_py.PyProgram, "batch_panel_long", spy):
            for name in ("strategies, long", "two exits", "portfolios"):
                make, data, kw = cases[name]
                seen.clear()
                sw = run(make, data, engine="python", workers=1, freq="D", **kw)
                names = [sw.program(0).output_names[j] for j in S._outputs(sw.program(0), _panel_layout(sw, data))]
                # a reversing strategy's broker has the second exit's columns too (design 0016)
                exit2 = [c for c in S._EXIT2_COLUMNS if c in sw.program(0).output_names]
                expected = list(S._PORTFOLIO_COLUMNS) if name == "portfolios" else \
                    list(S._PANEL_STRATEGY_COLUMNS) + exit2
                self.assertEqual(len(exit2), 2 if name == "two exits" else len(exit2))
                self.assertEqual(names, expected, name)
                self.assertTrue(seen and all(s is not None for s in seen), name)
        # one instrument and signals store every output
        df = F.single(T=200, seed=1)
        prog = F.orders_factory()
        self.assertIsNone(S._outputs(prog, sp.quiet(prog._prepare, df)))
        sig = F.momentum_signal(3)
        self.assertIsNone(S._outputs(sig, sp.quiet(sig._prepare, F.a_panel(6, n=6, T=150))))
        # a strategy without sleeves on a panel: no selection, and the reduction's own error
        bare = F.orders_factory(sleeves=None)
        self.assertIsNone(S._outputs(bare, sp.quiet(bare._prepare, F.a_panel(8, n=5, T=200))))

    def test_the_selection_is_smaller(self):
        layout, seen = None, set()
        for seed in range(8):  # reversing (two exits: 7 of 20 outputs) and not (5 of 17)
            prog = F.orders_factory(seed=seed, sleeves=5)
            layout = layout or sp.quiet(prog._prepare, F.a_panel(8, n=5, T=200))
            out = prog._run(layout, _engine(None, prog.ir), outputs=S._outputs(prog, layout))
            k = len(prog.ir.outputs)
            self.assertIn((out.shape[0], k), [(5, 17), (7, 20)])
            self.assertEqual(out.shape[1], len(layout.long.index))
            seen.add(k)
        self.assertEqual(seen, {17, 20})


def _panel_layout(sw, data):
    prog = sw.program(0)
    return sp.quiet(prog._prepare, data)


# --- planted bugs ----------------------------------------------------------------------------------
def _ignores_selection(real):
    def batch_panel_long(self, columns, t, lane, lanes, rows, cells=None, outputs=None):
        return real(self, columns, t, lane, lanes, rows, cells)  # every output, whatever was selected
    return batch_panel_long


class PlantedBugs(unittest.TestCase):
    """Each planted bug is caught by the tests above, then reverted."""

    def test_an_engine_ignoring_the_selection(self):
        targets = [(engine_py.PyProgram, "python")] + ([(engine_rust.RustProgram, "rust")] if HAS_RUST else [])
        for cls, engine in targets:
            with mock.patch.object(cls, "batch_panel_long", _ignores_selection(cls.batch_panel_long)):
                self.assertNotEqual(selection_mismatches(cases()[:6], engines=[engine]), [], engine)
                name, make, data, kw = sweep_cases(engine)[0]
                self.assertIsNotNone(sweep_mismatch(make, data, engine, **kw), engine)

    def test_the_sleeve_equity_selected_for_the_account(self):
        cols = ("equity",) + S._PANEL_STRATEGY_COLUMNS[1:]
        with mock.patch.object(S, "_PANEL_STRATEGY_COLUMNS", cols):
            name, make, data, kw = sweep_cases(ENGINES[-1])[0]
            self.assertIsNotNone(sweep_mismatch(make, data, ENGINES[-1], **kw))

    def test_a_selected_output_read_by_its_index(self):
        with mock.patch.object(S, "_positions", lambda prog, outputs: {n: j for j, n in enumerate(prog.output_names)}):
            for name, make, data, kw in sweep_cases(ENGINES[-1])[::3]:
                self.assertIsNotNone(sweep_mismatch(make, data, ENGINES[-1], **kw), name)


if __name__ == "__main__":
    unittest.main()
