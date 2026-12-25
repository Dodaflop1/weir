"""``fragility()``'s ``drop_best`` rows on data with blank bars (design 0026, §3.4): a bar with no close has no equity,
and the rows and the curve after it must go on. Checked against a ledger of each trade's marked profit."""

import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

from weir import Orders, Price, Ratio, percent_of_equity, strategy, units  # noqa: E402
from weir.fragility import attribute, best, rebuild, without_best  # noqa: E402
from weir.research import fragility  # noqa: E402

PRICES = ["open", "high", "low", "close"]


def bars(seed, n=40, blank=0.0, columns=PRICES):
    g = np.random.default_rng(seed)
    c = 100.0 + np.cumsum(g.normal(0.0, 2.0, n))
    o = np.r_[100.0, c[:-1]]
    d = pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c,
                      "sig": (g.random(n) < 0.5) * 1.0}, index=pd.date_range("2024-01-02", periods=n))
    off = g.random(n) < blank
    off[0] = False
    d.loc[off, columns] = np.nan
    return d


def make(size, **kw):
    @strategy(size=size, capital=1000.0, **kw)
    def flips(open: Price, high: Price, low: Price, close: Price, sig: Ratio) -> Orders:
        return Orders(entry=sig > 0.5, exit=sig < 0.5)
    return flips


def ledger(res, d, rows):
    """The equity less what each dropped trade had made by each bar: its price move since the entry, then its P&L."""
    out = res.equity.to_numpy(dtype=float).copy()
    close = d["close"].ffill().to_numpy()
    t = res.trades
    for j in rows:
        a, x = int(t["entry_bar"].iloc[j]), int(t["exit_bar"].iloc[j])
        out[x:] -= t["pnl"].iloc[j]
        out[a:x] -= (close[a:x] - t["entry_price"].iloc[j]) * t["side"].iloc[j]
    return out


class BlankBars(unittest.TestCase):
    def test_against_a_ledger(self):
        """Whole bars blank, and only closes blank (a trade can then open or close on a bar with no equity)."""
        blank = 0
        for seed in range(120):
            for columns in (PRICES, ["close"]):
                d = bars(seed, blank=0.15, columns=columns)
                res = make(units(1)).backtest(d)
                for k in (1, 3):
                    e, _ = without_best(res, k, 252, "D")
                    with self.subTest(seed=seed, columns=columns, k=k):
                        np.testing.assert_allclose(e, ledger(res, d, best(res.trades["pnl"], k)), atol=1e-8)
                        np.testing.assert_array_equal(e.isna(), res.equity.isna())
                blank += int(res.equity.isna().any())
        self.assertGreater(blank, 200)

    def test_the_report(self):
        """The same trades with and without a blank bar in the middle: the rows no longer jump past it."""
        d = bars(5, n=30)
        d["sig"] = np.tile([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], 5)
        gap = d.copy()
        gap.iloc[11, :4] = np.nan  # a bar on which nothing is held or filled
        for size in (units(1), percent_of_equity(50)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                whole, blank = (fragility(make(size), x, costs=(), shifts=(), periods=252, freq="D", workers=1)
                                for x in (d, gap))
            for row in ("baseline", "drop_best_1", "drop_best_3"):
                self.assertAlmostEqual(blank.table.loc[row, "return_pct"], whole.table.loc[row, "return_pct"], places=6)
            self.assertLess(blank.table.loc["drop_best_1", "return_pct"], blank.table.loc["baseline", "return_pct"])

    def test_the_bars_with_an_equity_are_as_if_alone(self):
        """Compounding or not: dropping the blank rows from the inputs gives the same bits on the others."""
        g = np.random.default_rng(1)
        for _ in range(200):
            eq = 1000.0 + np.cumsum(g.normal(0.0, 5.0, 30))
            off = g.random(30) < 0.3
            off[0] = g.random() < 0.3
            on = np.flatnonzero(~off)
            a, b = sorted(g.choice(len(on), 2, replace=False))
            pnl = np.array([7.0])
            full = np.where(off, np.nan, eq)
            for comp in (False, True):
                drops = []
                for e, i, j in ((full, on[a], on[b]), (eq[on], a, b)):
                    (start, parts), = attribute(e, 1000.0, [i], [j], pnl)
                    drop = np.zeros(len(e))
                    drop[start:start + len(parts)] = parts
                    drops.append(rebuild(e, 1000.0, drop, comp))
                np.testing.assert_allclose(drops[0][on], drops[1], rtol=1e-12)
                self.assertTrue(np.isnan(drops[0][off]).all())

    def test_one_instrument_of_a_panel(self):
        d = {k: bars(i, n=30) for i, k in enumerate("AB")}
        d["A"].iloc[12, :4] = np.nan
        res = make(units(1), sleeves=2).backtest(pd.concat(d, names=["i", "t"]).swaplevel().sort_index())
        rows = best(res.trades["pnl"], 3)
        e, _ = without_best(res, 3, 252, "D")
        want = res.equity.to_numpy().copy()
        for name in "AB":
            lane = res[name]
            mine = [j for j, r in enumerate(rows) if res.trades["instrument"].iloc[r] == name]
            t = lane.trades
            at = [int(np.flatnonzero(t["entry_time"] == res.trades["entry_time"].iloc[rows[m]])[0]) for m in mine]
            close = d[name]["close"].ffill().to_numpy()
            for j in at:
                a, x = int(t["entry_bar"].iloc[j]), int(t["exit_bar"].iloc[j])
                want[x:] -= t["pnl"].iloc[j]
                want[a:x] -= (close[a:x] - t["entry_price"].iloc[j]) * t["side"].iloc[j]
        self.assertTrue((res.trades["instrument"].iloc[rows] == "A").any())
        np.testing.assert_allclose(e, want, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
