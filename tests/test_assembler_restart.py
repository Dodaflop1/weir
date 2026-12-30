"""An ``Assembler`` on a live panel that already has rows: from a warmup, or restored from a snapshot."""

import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import Price, signal  # noqa: E402

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
T = pd.date_range("2024-06-03", periods=4, freq="1D", tz="UTC")


@signal
def last(close: Price) -> Price:
    return close


class AssemblerAfterRows(unittest.TestCase):
    def test_a_tick_the_panel_already_had_is_late(self):
        """It opened its old timestamp again: the next good tick then raised, and was lost."""
        index = pd.MultiIndex.from_product([T[:3], ["A", "B"]])
        for engine in ENGINES:
            warm = last.live(universe=["A", "B"], engine=engine)
            warm.warmup(pd.DataFrame({"close": np.arange(6.0)}, index=index))
            restored = weir.load_state(last, warm.state_bytes(), universe=["A", "B"], engine=engine,
                                       instruments=warm.instruments, t=T[2])
            for name, live in (("warmup", warm), ("restored", restored)):
                with self.subTest(engine=engine, start=name):
                    asm = live.assembler()
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        self.assertEqual(asm.push("A", T[2], close=4.0), [])
                    self.assertIn("W0903", str(caught[0].message))
                    self.assertEqual(asm.push("A", T[3], close=10.0), [])
                    closed, = asm.push("B", T[3], close=11.0)
                    self.assertEqual((closed.reason, closed.values), ("complete", {"A": 10.0, "B": 11.0}))


    def test_a_warmup_while_a_timestamp_is_open(self):
        """The warmup had it: the open rows are late, and the next timestamp's ticks are all kept."""
        index = pd.MultiIndex.from_product([T[:3], ["A", "B"]])
        history = pd.DataFrame({"close": np.arange(6.0)}, index=index)
        for engine in ENGINES:
            for how in ("push", "poll", "flush"):
                with self.subTest(engine=engine, how=how):
                    live = last.live(universe=["A", "B"], engine=engine)
                    asm = live.assembler()
                    asm.push("A", T[2], close=4.0)
                    live.warmup(history)
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        got = asm.push("B", T[2], close=5.0) if how == "push" else getattr(asm, how)()
                    self.assertEqual((got, asm.open), ([], None))
                    self.assertEqual(len(caught), 2 if how == "push" else 1)
                    self.assertTrue(all("the live panel already had" in str(w.message) for w in caught))
                    self.assertEqual(asm.push("A", T[3], close=10.0), [])
                    closed, = asm.push("B", T[3], close=11.0)
                    self.assertEqual((closed.reason, closed.values), ("complete", {"A": 10.0, "B": 11.0}))
                    self.assertEqual(len(closed.late), len(caught))

    def test_reporting_the_old_rows_loses_no_new_tick(self):
        """W0903 made an error, or an `on_late` that raises: the new tick is kept first."""
        index = pd.MultiIndex.from_product([T[:3], ["A", "B"]])
        history = pd.DataFrame({"close": np.arange(6.0)}, index=index)

        def raises(tick):
            raise RuntimeError("late")
        for action, on_late, error in (("error", None, weir.WeirWarning), ("ignore", raises, RuntimeError)):
            with self.subTest(action=action):
                live = last.live(universe=["A", "B"])
                asm = live.assembler(on_late=on_late)
                asm.push("A", T[2], close=4.0)
                live.warmup(history)
                self.assertIsNone(asm.open)
                with warnings.catch_warnings():
                    warnings.simplefilter(action)
                    with self.assertRaises(error):
                        asm.push("A", T[3], close=10.0)
                self.assertEqual(asm.open, (T[3], ["A"]))
                closed, = asm.push("B", T[3], close=11.0)
                self.assertEqual(closed.values, {"A": 10.0, "B": 11.0})
                self.assertEqual([k.instrument for k in closed.late], ["A"])

    def test_the_warning_points_at_the_caller(self):
        index = pd.MultiIndex.from_product([T[:3], ["A", "B"]])
        for how in ("push", "poll", "flush"):
            live = last.live(universe=["A", "B"])
            asm = live.assembler()
            asm.push("A", T[2], close=4.0)
            live.warmup(pd.DataFrame({"close": np.arange(6.0)}, index=index))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                asm.push("B", T[3], close=5.0) if how == "push" else getattr(asm, how)()
            self.assertEqual([os.path.basename(w.filename) for w in caught], ["test_assembler_restart.py"])


if __name__ == "__main__":
    unittest.main()
