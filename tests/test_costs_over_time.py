"""Design 0039's validation (§9, phase 2), on synthetic data: no download, nothing bought.

- The bull flag under four cost models (case-studies/costs-over-time/costs.py) on the bull-flag tests'
  synthetic stock-days: the study is read in place, each row's costs land where they should (a fee in row 1, the
  fill price in rows 2 to 4, a third cent in the opening window in row 4), and the two engines agree.
- A random-walk market with a planted time-of-day spread: a backtest with the true timetable reproduces the
  planted spread exactly, fill by fill (``res.costs()``), and a constant at the planted average misstates each
  window by a known amount.
"""

import os
import sys
import unittest
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, os.path.join(HERE, "..", "case-studies", "costs-over-time"))
sys.path.insert(0, HERE)

import test_bull_flag as TB  # noqa: E402  (loads the bull-flag study as `bull_flag_study`)
import costs as CO  # noqa: E402
import weir  # noqa: E402
from weir import Costs, Orders, Price, Ratio, WeirWarning, by_time, units  # noqa: E402

st = TB.st
ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]


class BullFlag(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bars = TB.history(gappers={("AAA", 12): dict(gap=0.3, vol=20000.0, flag_at=10),
                                       ("BBB", 12): dict(gap=0.25, vol=30000.0, flag_at=30),
                                       ("AAA", 13): dict(gap=0.6, vol=30000.0, flag_at=20)})
        cls.long, _ = st.eligible_panel(st.stock_days(cls.bars, 5, st.Sessions(cls.bars)))
        cls.res = {name: CO.backtest(cls.long, c, engine="python") for name, c in CO.ROWS.items()}

    def trades(self, name):
        return st.trade_table(self.res[name], self.long)

    def test_it_reads_the_bull_flag_study_in_place(self):
        here = os.path.realpath(os.path.join(HERE, "..", "case-studies", "bull-flag", "study.py"))
        self.assertEqual(os.path.realpath(CO.FS.__file__), here)
        self.assertIs(CO.FS, st)

    def test_row_1_is_the_studys_own_run(self):
        study = st.backtest(self.long, CO.VARIANT, "1c/share", engine="python")
        self.assertTrue(st.same_bits(study, self.res["1 commission 1c/sh"]))

    def test_each_rows_costs(self):
        base = self.trades("1 commission 1c/sh")
        self.assertGreaterEqual(len(base), 3)
        for name in CO.ROWS:
            tr = self.trades(name)
            self.assertEqual(list(tr["entry_time"]), list(base["entry_time"]), name)  # the same setups
            c = self.res[name].costs()
            raw = tr["entry_price"].to_numpy()
            if name.startswith("2"):  # a cent on the fill price, none in commission
                self.assertTrue((c["commission"] == 0.0).all() and (c["slippage"] > 0.0).all())
            if name.startswith("4"):
                b = self.res[name].bars
                adverse = b["entry_adverse"].dropna()
                w = CO.window_of(adverse.index.get_level_values(0))
                want = np.array([CO.WINDOWS[k][2] if k >= 0 else 0.01 for k in w])
                self.assertTrue(np.array_equal(adverse.to_numpy(), want))  # each entry's cent by its window
            self.assertTrue(np.isfinite(raw).all())

    def test_the_windows_are_counted(self):
        tr = self.trades("4 open-heavy (illustrative)")
        counts = CO.by_window(tr)
        self.assertEqual(sum(v["trades"] for v in counts.values()), len(tr))
        self.assertEqual(list(counts), ["09:30-09:45", "09:45-10:30", "later"])

    def test_python_and_rust_agree(self):
        if len(ENGINES) < 2:
            self.skipTest("the Rust engine isn't built")
        for name, c in CO.ROWS.items():
            with self.subTest(row=name):
                self.assertTrue(st.same_bits(self.res[name], CO.backtest(self.long, c, engine="rust")))


class PlantedSpread(unittest.TestCase):
    """A random walk of 5-minute bars, New York time, whose real half spread depends on the time of day:
    0.05 in the first quarter hour, 0.03 until 10:30, 0.01 after. A strategy trading at random pays exactly the
    planted spread with the true timetable; at the planted average (weighted by its fills) it pays the same in
    total, too little in the opening windows and too much later, by a known amount."""

    PLANTED = (("09:30", "09:45", 0.05), ("09:45", "10:30", 0.03))
    DEFAULT = 0.01

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(39)
        days = pd.bdate_range("2024-03-04", periods=30)
        stamps = [pd.Timestamp(f"{d:%Y-%m-%d} 09:30", tz="America/New_York") + pd.Timedelta(minutes=5 * k)
                  for d in days for k in range(78)]
        n = len(stamps)
        c = 20.0 + np.cumsum(rng.normal(0, 0.02, n))
        cls.df = pd.DataFrame({"open": c, "high": c + 0.02, "low": c - 0.02, "close": c,
                               "sig": np.where(rng.random(n) < 0.15, rng.choice([1.0, -1.0], n), 0.0)},
                              index=pd.DatetimeIndex(stamps).tz_convert("UTC"))
        cls.true = by_time(list(cls.PLANTED), cls.DEFAULT, tz="America/New_York")

    def run_with(self, half_spread):
        @weir.strategy(size=units(100), costs=Costs(half_spread=half_spread))
        def rnd(open: Price, high: Price, low: Price, close: Price, sig: Ratio) -> Orders:
            return Orders(entry=sig, when_in_position="reverse")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", WeirWarning)
            return {e: rnd.backtest(self.df, engine=e) for e in ENGINES}

    def fills(self, res, constant=None):
        """(fill bar, adverse move per unit as charged) of every fill: the bars' adverse columns, or ``constant``
        for a strategy with a constant cost (whose broker has no such column)."""
        b = res.bars.reset_index(drop=True)
        out = []
        for slot in ("entry", "exit", "exit2"):
            if f"{slot}_price" not in b or (constant is None and f"{slot}_adverse" not in b):
                continue
            px = b[f"{slot}_price"].to_numpy()
            adv = b[f"{slot}_adverse"].to_numpy() if constant is None else np.full(len(px), constant)
            out += [(int(t), float(adv[t])) for t in np.flatnonzero(~np.isnan(px))]
        return sorted(out)

    def test_the_true_timetable_reproduces_the_planted_spread(self):
        runs = self.run_with(self.true)
        res = runs["python"]
        planted = self.true.value(self.df.index.as_unit("us").asi8.astype(float))
        want = sum(Fraction(100) * Fraction(planted[t]) for t, _ in self.fills(res))
        got = sum(res.costs(exact=True)["spread"])
        self.assertEqual(got, want)
        for e in ENGINES[1:]:
            self.assertTrue(np.array_equal(runs[e].bars.to_numpy(float), res.bars.to_numpy(float), equal_nan=True))

    def test_a_constant_at_the_average_misstates_each_window(self):
        true_fills = self.fills(self.run_with(self.true)["python"])
        avg = float(np.mean([a for _, a in true_fills]))
        flat = self.run_with(avg)["python"]
        flat_fills = self.fills(flat, avg)
        self.assertAlmostEqual(float(sum(flat.costs(exact=True)["spread"])), 100.0 * avg * len(flat_fills), places=6)
        self.assertEqual([t for t, _ in flat_fills], [t for t, _ in true_fills])  # the same trades
        idx = self.true.index(self.df.index.as_unit("us").asi8.astype(float))
        values = (self.DEFAULT,) + tuple(v for _, _, v in self.PLANTED)
        total = 0.0
        for k in range(3):  # 0 the default, 1 and 2 the windows
            mine = [i for i, (t, _) in enumerate(true_fills) if idx[t] == k]
            self.assertGreater(len(mine), 10)
            self.assertTrue(all(true_fills[i][1] == values[k] for i in mine))  # each fill paid the planted value
            # the constant's error in this window, from the two runs' fills: (average - planted) on every unit
            err = 100.0 * sum(flat_fills[i][1] - true_fills[i][1] for i in mine)
            self.assertAlmostEqual(err, 100.0 * len(mine) * (avg - values[k]), places=6)
            self.assertTrue(err < 0 if k else err > 0)  # too little in the opening windows, too much later
            total += err
        self.assertAlmostEqual(total, 0.0, places=6)  # right on average, wrong where it matters

if __name__ == "__main__":
    unittest.main()
