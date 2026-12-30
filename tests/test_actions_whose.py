"""Whose splits an actions table holds: a table that can't say so for the data is refused, as an event input's is, and
one with names the data doesn't have warns W0918. Before, a program with ``splits=True`` and no ``adjusted()`` applied
every split of the table to every instrument, without a word."""

import unittest
import warnings

import numpy as np
import pandas as pd

import weir
from weir import Orders, Price, Ratio, Time, Weights, actions, adjusted, portfolio, strategy, units
from weir.margin import funding_per_bar

ENGINES = ("python", "rust") if weir.engine() == "rust" else ("python",)
N, CAPITAL = 8, 10_000.0
T = pd.date_range("2024-01-02", periods=N, freq="D", tz="UTC")


def bars(at=slice(None)):
    b = pd.DataFrame({c: np.full(N, 100.0) for c in ("open", "high", "low", "close")}, index=T)
    return b.assign(go=1.0).iloc[at]


def panel(at=slice(None), names=("A", "B")):
    return pd.concat({n: bars(at) for n in names}).swaplevel().sort_index()


def table(names=None, value=2.0, at=4, kind="split"):
    n = 1 if names is None else len(names)
    out = pd.DataFrame({"effective": [T[at]] * n, "kind": kind, "value": value})
    return out if names is None else out.assign(instrument=names)


@strategy(capital=CAPITAL, splits=True, size=units(25))
def one(open: Price, high: Price, low: Price, close: Price, go: Ratio) -> Orders:
    return Orders(entry=go)


@strategy(capital=CAPITAL, splits=True, size=units(20), sleeves=2)
def sleeves(open: Price, high: Price, low: Price, close: Price, go: Ratio) -> Orders:
    return Orders(entry=go)


@portfolio(capital=CAPITAL, splits=True)
def book(open: Price, high: Price, low: Price, close: Price, go: Ratio) -> Weights:
    return Weights(go * 0.5)


@strategy(capital=CAPITAL, size=units(25))
def one_adjusting(t: Time, open: Price, high: Price, low: Price, close: Price, go: Ratio) -> Orders:
    return Orders(entry=go * (adjusted(close) / adjusted(close)))


@strategy(capital=CAPITAL, size=units(20), sleeves=2)
def sleeves_adjusting(t: Time, open: Price, high: Price, low: Price, close: Price, go: Ratio) -> Orders:
    return Orders(entry=go * (adjusted(close) / adjusted(close)))


SEVERAL = "event input `actions` has events for 2 instruments, but this backtest has one: pass its events only"
NAMELESS = "event input `actions` is per instrument on a panel: its table needs an `instrument` column"


def told(f):
    """``f()``, and the W0918 it warned."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = f()
    return out, [str(x.message) for x in w if str(x.message).startswith("W0918")]


def live(prog):
    return prog.live() if prog in (one, one_adjusting) else prog.live(universe=["A", "B"])


class Refused(unittest.TestCase):
    def test_several_instruments_for_one(self):
        """In the words of a program that adjusts, in both forms of the table."""
        two = table(["X", "Y"])
        for prog in (one, one_adjusting):
            for given in (two, actions.events(two), {c: two[c] for c in two}):
                for e in ENGINES:
                    with self.subTest(prog=prog.name, engine=e), self.assertRaises(ValueError) as c:
                        prog.backtest(bars(), actions=given, engine=e)
                    self.assertIn(SEVERAL, str(c.exception))
                with self.assertRaises(ValueError) as c:
                    live(prog).warmup(bars(), actions=given)
                self.assertIn(SEVERAL, str(c.exception))

    def test_no_names_for_a_panel(self):
        for prog in (sleeves, book, sleeves_adjusting):
            for given in (table(), actions.events(table())):
                for e in ENGINES:
                    with self.subTest(prog=prog.name, engine=e), self.assertRaises(KeyError) as c:
                        prog.backtest(panel(), actions=given, engine=e)
                    self.assertIn(NAMELESS, str(c.exception))
                with self.assertRaises(KeyError) as c:
                    live(prog).warmup(panel(), actions=given)
                self.assertIn(NAMELESS, str(c.exception))

    def test_a_refused_warmup_changes_nothing(self):
        for prog, data, bad, good in ((one, bars, table(["X", "Y"]), table(["X"])),
                                      (sleeves, panel, table(), table(["A"])), (book, panel, table(), table(["A"]))):
            with self.subTest(prog=prog.name):
                lv, fresh = live(prog), live(prog)
                with self.assertRaises((KeyError, ValueError)):
                    lv.warmup(data(), actions=bad)
                got, want = (np.asarray(x.warmup(data(), actions=good).equity) for x in (lv, fresh))
                np.testing.assert_array_equal(got, want)

    def test_a_continued_live_run(self):
        """A second warmup after a restart, also of bars with their own `_split`: later splits would wait."""
        lv = live(one)
        lv.warmup(bars(slice(0, 3)), actions=table(["X"]))
        back = weir.load_state(one, lv.state_bytes()) if hasattr(lv, "state_bytes") else lv
        for data in (bars(slice(3, 6)), bars(slice(3, 6)).assign(_split=1.0)):
            with self.assertRaises(ValueError) as c:
                back.warmup(data, actions=table(["X", "Y"], at=7))
            self.assertIn(SEVERAL, str(c.exception))

    def test_the_functions(self):
        for f in (actions.split_column, lambda b, a: actions.unadjust(b, a, T[-1])):
            with self.assertRaises(ValueError) as c:
                f(bars(), table(["X", "Y"]))
            self.assertIn("`actions` has events for 2 instruments, but the bars have one", str(c.exception))
            with self.assertRaises(KeyError) as c:
                f(panel(), table())
            self.assertIn("`actions` is per instrument on a panel: its table needs an `instrument` column",
                          str(c.exception))

    def test_a_split_pushed_for_no_instrument(self):
        for prog in (sleeves, book, sleeves_adjusting):
            with self.subTest(prog=prog.name), self.assertRaises(TypeError) as c:
                live(prog).event("actions", known_at=T[0], effective=T[4], split=2.0)
            self.assertIn("event input `actions` is per instrument", str(c.exception))


class Kept(unittest.TestCase):
    """What was right runs as before: the split once, on the instrument it names."""

    def test_the_right_tables(self):
        for e in ENGINES:
            for given in (table(), table(["X"]), table(["A"])):
                res, said = told(lambda: one.backtest(bars(), actions=given, engine=e))
                self.assertEqual((float(res.equity.iloc[-1]), said), (CAPITAL + 25 * 100.0, []))
            for prog, gain in ((sleeves, 20 * 100.0), (book, None)):
                res, said = told(lambda: prog.backtest(panel(), actions=table(["A"]), engine=e))
                both = prog.backtest(panel(), actions=table(["A", "B"]), engine=e)
                self.assertEqual(said, [])
                if gain is not None:
                    self.assertEqual(float(np.asarray(res.equity)[-1]), CAPITAL + gain)
                self.assertLess(float(np.asarray(res.equity)[-1]), float(np.asarray(both.equity)[-1]))

    def test_a_table_without_rows(self):
        for given in (table()[:0], table(["A"])[:0]):
            for prog, data in ((one, bars()), (sleeves, panel()), (book, panel())):
                res, said = told(lambda: prog.backtest(data, actions=given))
                self.assertEqual((float(np.asarray(res.equity)[-1]), said), (CAPITAL, []))
                live(prog).warmup(data, actions=given)
            self.assertTrue((actions.split_column(panel(), given) == 1.0).all())

    def test_a_backtest_with_its_own_split_column(self):
        """The column wins and the table isn't read, so nothing in it can be wrong."""
        for prog, data, given in ((one, bars(), table(["X", "Y"])), (sleeves, panel(), table()),
                                  (book, panel(), table(["A.US"]))):
            res, said = told(lambda: prog.backtest(data.assign(_split=1.0), actions=given))
            self.assertEqual((float(np.asarray(res.equity)[-1]), said), (CAPITAL, []))


class Names(unittest.TestCase):
    def test_a_name_the_panel_does_not_have(self):
        """A misspelled one, or one more stock: an event input warns of both."""
        for prog in (sleeves, book, sleeves_adjusting):
            for given, n, who in ((table(["A.US"]), 1, "(A.US)"), (table(["A", "Z", "Y"]), 2, "(Y, Z)")):
                for e in ENGINES:
                    with self.subTest(prog=prog.name, engine=e, who=who):
                        _, said = told(lambda: prog.backtest(panel(), actions=given, engine=e))
                        self.assertEqual(len(said), 1, said)
                        self.assertIn(f"event input `actions` has {n} event(s) for instrument(s) with no rows in the "
                                      f"panel {who}", said[0])
                _, said = told(lambda: live(prog).warmup(panel(), actions=given))
                self.assertEqual(len(said), 1, said)
                self.assertIn(f"has {n} event(s) for instrument(s) with no rows and not in the universe {who}", said[0])
            self.assertEqual(told(lambda: prog.backtest(panel(), actions=table(["A", "B"])))[1], [])

    def test_an_instrument_that_joins_later(self):
        """It is in the universe, or it was pushed first: its split applies."""
        lv = sleeves.live(universe=["A", "B"])
        _, said = told(lambda: lv.warmup(panel(slice(0, 3), ("A",)), actions=table(["B"], at=5)))
        self.assertEqual(said, [])
        got = lv.warmup(panel(slice(3, None)))
        lone = sleeves.live(universe=["A"])
        _, said = told(lambda: lone.event("actions", "B", known_at=T[0], effective=T[5], split=2.0))
        self.assertEqual(len(said), 1)
        self.assertIn("W0918: an action was pushed for 'B', which is not in the universe", said[0])
        lone.warmup(panel(slice(0, 3), ("A",)))
        lone.add("B")
        np.testing.assert_array_equal(np.asarray(lone.warmup(panel(slice(3, None))).equity), np.asarray(got.equity))
        self.assertEqual(float(np.asarray(got.equity)[-1]), CAPITAL + 20 * 100.0)

    def test_the_functions(self):
        for f in (actions.split_column, lambda b, a: actions.unadjust(b, a, T[-1])):
            _, said = told(lambda: f(panel(), table(["A", "A.US"])))
            self.assertEqual(len(said), 1, said)
            self.assertIn("`actions` has 1 event(s) for instrument(s) with no rows in the bars (A.US)", said[0])
            self.assertEqual(told(lambda: f(panel(), table(["A"])))[1], [])

    def test_a_sweep(self):
        """Every setting is refused with the reason, or runs, and the warning says why one had no split."""
        def make(n):
            @strategy(capital=CAPITAL, splits=True, size=units(n), sleeves=2)
            def s(open: Price, high: Price, low: Price, close: Price, go: Ratio) -> Orders:
                return Orders(entry=go)
            return s

        def swept(given):
            return weir.sweep(make, panel(), grid={"n": [1.0, 2.0]}, columns={"actions": given}, workers=1)
        res, said = told(lambda: swept(table(["A.US"])))
        self.assertIn("(A.US)", said[0])
        self.assertEqual(len(res.table), 2)
        with self.assertRaises(KeyError) as c:
            weir.sweep(make, panel(), grid={"n": [1.0, 2.0]}, columns={"actions": table()}, workers=1, errors="raise")
        self.assertIn(NAMELESS, str(c.exception))


class Funding(unittest.TestCase):
    EVENTS = pd.DataFrame({"known_at": [T[2], T[2]], "rate": [0.01, 0.02], "instrument": ["X", "Y"]})

    def test_several_instruments_for_one(self):
        with self.assertRaises(ValueError) as c:
            funding_per_bar(self.EVENTS, bars(), bar="1D")
        self.assertIn("the events are of 2 instruments, but the bars have one", str(c.exception))
        for given, kw in ((self.EVENTS, {"instrument": "X"}), (self.EVENTS[:1], {}),
                          (self.EVENTS[:1].drop(columns="instrument"), {})):
            self.assertAlmostEqual(float(funding_per_bar(given, bars(), bar="1D", **kw).sum()), 1.0)

    def test_an_instrument_no_event_names(self):
        got, said = told(lambda: funding_per_bar(self.EVENTS, bars(), bar="1D", instrument="Z"))
        self.assertEqual(float(got.sum()), 0.0)
        self.assertEqual(len(said), 1, said)
        self.assertIn("W0918: the events table has no event for instrument 'Z', only for X, Y", said[0])
        for given, name in ((self.EVENTS, "X"), (self.EVENTS[:0], "Z"),
                            (self.EVENTS[:1].drop(columns="instrument"), "Z")):
            self.assertEqual(told(lambda: funding_per_bar(given, bars(), bar="1D", instrument=name))[1], [])

    def test_events_of_instruments_the_panel_does_not_have(self):
        for names, others in ((["A.US", "B.US"], "2 event(s) for instrument(s) with no rows in the bars (A.US, B.US)"),
                              (["A", "B.US"], "1 event(s) for instrument(s) with no rows in the bars (B.US)")):
            ev = self.EVENTS.assign(instrument=names)
            got, said = told(lambda: funding_per_bar(ev, panel(), bar="1D"))
            self.assertAlmostEqual(float(got.sum()), 1.0 if "A" in names else 0.0)
            self.assertEqual(len(said), 1, said)
            self.assertIn(f"W0918: the events table has {others}: they are never charged", said[0])
        for ev in (self.EVENTS.assign(instrument=["A", "B"]), self.EVENTS[:1].assign(instrument="A"), self.EVENTS[:0]):
            self.assertEqual(told(lambda: funding_per_bar(ev, panel(), bar="1D"))[1], [])


if __name__ == "__main__":
    unittest.main()
