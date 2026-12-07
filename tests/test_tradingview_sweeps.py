"""The TradingView case study's sweeps (case-studies/tradingview-strategies/sweeps.py, design 0017 phase 4), on
synthetic data: no download.

At the published settings each factory gives strategies.py's own program, text for text, and other settings give
other programs; the grids are design 0017 §7.3's; ATR Trend's per-setting stop and target columns are the study's
at the published setting; and a sweep's published row equals the study's backtest (its `stats()`, its equity bit
for bit and its trade P&L), for all five strategies. A small sweep runs the whole report on synthetic data:
walk-forward with switching costs from holdings, and the best-vs-best control with any number of workers.
"""

import importlib.util
import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.join(HERE, "..", "case-studies", "tradingview-strategies")
sys.path.insert(0, STUDY)
_spec = importlib.util.spec_from_file_location("tradingview_sweeps", os.path.join(STUDY, "sweeps.py"))
sw = importlib.util.module_from_spec(_spec)
sys.modules["tradingview_sweeps"] = sw
_spec.loader.exec_module(sw)
st = sw.st

import weir  # noqa: E402


def ohlc(T, seed=0, freq="15min", start="2024-01-01", tick=None, level=1000.0):
    """Random OHLCV, internally consistent, with occasional gaps between one close and the next open."""
    rng = np.random.default_rng(seed)
    ret = rng.normal(0, 0.004, T) + 0.002 * np.sin(np.arange(T) / 300.0) * rng.normal(0, 1, T).clip(-1, 1)
    close = level * np.exp(np.cumsum(ret))
    gap = np.where(rng.random(T) < 0.03, rng.normal(0, 0.006, T), 0.0)
    open_ = np.r_[close[0], close[:-1]] * np.exp(gap)
    wick = np.abs(rng.normal(0, 0.002, (2, T)))
    high = np.maximum(open_, close) * np.exp(wick[0])
    low = np.minimum(open_, close) * np.exp(-wick[1])
    if tick:
        open_, high, low, close = (np.round(x / tick) * tick for x in (open_, high, low, close))
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": rng.lognormal(10, 0.5, T)},
                        index=pd.date_range(start, periods=T, freq=freq, tz="UTC"))


def ny_hours(days, seed=0, tick=0.01, level=50.0):
    """Hourly bars on New York regular hours, 09:30 to 15:30 (Yahoo's), every weekday."""
    idx = []
    for d in pd.bdate_range("2024-01-01", periods=days):
        s = d.strftime("%Y-%m-%d")
        idx += list(pd.date_range(f"{s} 09:30", f"{s} 16:00", freq="1h", inclusive="left", tz="America/New_York"))
    df = ohlc(len(idx), seed=seed, tick=tick, level=level)
    df.index = pd.DatetimeIndex(idx).tz_convert("UTC")
    return df


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


DATA = {"btc": ohlc(8_000, seed=1), "spy": ny_hours(500, seed=2), "nq": ohlc(15_000, seed=3, freq="1h", tick=0.25),
        "tqqq": ny_hours(500, seed=4)}


def small_grid(key):
    """The published setting and one neighbour per parameter: a few settings around it, from the real grid."""
    grid, pub = sw.specs(DATA)[key]["grid"], sw.specs(DATA)[key]["published"]
    out = {}
    for k, vals in grid.items():
        i = vals.index(pub[k])
        out[k] = [vals[i], vals[i + 1] if i + 1 < len(vals) else vals[i - 1]]
    return out


class Factories(unittest.TestCase):
    def test_published_settings_are_the_study_programs(self):
        sw.check_published()
        mine, study = sw.published_programs(), sw.study_programs()
        self.assertEqual(set(mine), set(sw.ORDER))
        for k in sw.ORDER:
            self.assertEqual(mine[k].program_text(), study[k].program_text(), k)

    def test_the_grids_are_the_designs(self):
        sizes = {"ut": 390, "atr": 350, "ewo": 45, "mom": 25, "tasc": 64}
        specs = sw.specs(DATA)
        for k, n in sizes.items():
            grid, pub = specs[k]["grid"], specs[k]["published"]
            self.assertEqual(int(np.prod([len(v) for v in grid.values()])), n, k)
            self.assertEqual(list(grid), list(pub), k)
            for p, v in pub.items():
                self.assertIn(v, grid[p], (k, p))
        self.assertEqual(sw.UT_GRID["key"], [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5,
                                             3.75, 4.0])
        self.assertEqual(sw.UT_GRID["atr_period"], list(range(5, 31)))
        self.assertEqual(sw.ATR_GRID, {"ema_len": [50, 75, 100, 125, 150, 175, 200], "band": [2.0, 2.5, 3.0, 3.5, 4.0],
                                       "atr_len": list(range(5, 15))})

    def test_other_settings_give_other_programs(self):
        makers = {"ewo": sw.ewo, "mom": sw.momentum, "tasc": sw.tasc}
        specs = sw.specs(DATA)
        for k, make in makers.items():
            texts = {make(**s).program_text() for s in sweep_settings(specs[k]["grid"])}
            self.assertEqual(len(texts), int(np.prod([len(v) for v in specs[k]["grid"].values()])), k)
        ut = {sw.ut_bot(key=key, atr_period=p).program_text() for key in (0.5, 1.0, 4.0) for p in (5, 10, 30)}
        self.assertEqual(len(ut), 9)
        atr = {sw.AtrTrend.program(e, b, a)[0].program_text() for e in (50, 100) for b in (2.0, 3.0) for a in (5, 7)}
        self.assertEqual(len(atr), 8)

    def test_atr_columns_are_the_studys(self):
        df = DATA["btc"]
        prog, cols = sw.AtrTrend(df)(**sw.ATR_PUBLISHED)
        tp, sl = st.trend_targets(df)
        self.assertTrue(np.array_equal(cols["tp_pct"], tp, equal_nan=True))
        self.assertTrue(np.array_equal(cols["sl_pct"], sl, equal_nan=True))
        other = sw.AtrTrend(df)(ema_len=50, band=2.0, atr_len=5)[1]
        self.assertFalse(np.array_equal(other["tp_pct"], tp, equal_nan=True))


def sweep_settings(grid):
    import itertools
    return [dict(zip(grid, c)) for c in itertools.product(*grid.values())]


class PublishedRows(unittest.TestCase):
    """A sweep's published row is the study's backtest on the same data, for every strategy."""

    def test_rows(self):
        specs = sw.specs(DATA)
        for k in sw.ORDER:
            spec = specs[k]
            with self.subTest(k):
                res = quiet(weir.sweep, spec["make"], spec["df"], grid=small_grid(k), reference=spec["published"],
                            periods=spec["periods"], freq=spec["freq"], workers=1)
                self.assertEqual(res.reference, 0)
                self.assertIsNone(res.table.at[0, "error"])
                self.assertGreater(res.table.at[0, "trades"], 0)
                check = sw.check_row(res, spec)
                self.assertTrue(check["stats"] and check["equity"] and check["trades"], check)
                # strategies.py's own report reads the same numbers as stats()
                self.assertAlmostEqual(check["report"]["sharpe"], res.table.at[0, "sharpe"], places=10)
                self.assertEqual(check["report"]["n"], res.table.at[0, "trades"])


class Report(unittest.TestCase):
    """The script's whole report on a small synthetic sweep: walk-forward with holdings costs and the control."""

    def test_run_one(self):
        spec = dict(sw.specs(DATA)["mom"])
        spec["grid"] = small_grid("mom")
        lines = []
        res = quiet(sw.run_one, spec, 1, lines.append, control_runs=3)
        text = "\n".join(lines)
        for part in ("published setting (length 5, rr 1.5)", "its row == the study's backtest: stats() True, "
                     "equity bit for bit True, trade P&L True", "trials N = ", "PBO", "walk-forward (anchored",
                     "switching costs from holdings", "best-vs-best random-entry control (3 runs"):
            self.assertIn(part, text)
        self.assertEqual(len(res), 4)

    def test_walk_forward_charges_holdings(self):
        spec = sw.specs(DATA)["mom"]
        res = quiet(weir.sweep, spec["make"], spec["df"], grid=small_grid("mom"), reference=spec["published"],
                    periods=spec["periods"], freq=spec["freq"], workers=1)
        wf = quiet(res.walk_forward, train=sw.TRAIN, test=sw.TEST, min_trades=sw.MIN_TRADES)
        self.assertEqual(wf["switch_cost_model"], "holdings")
        self.assertGreaterEqual(len(wf["windows"]), 2)

    def test_control_is_the_same_with_threads(self):
        spec = sw.specs(DATA)["tasc"]
        res = quiet(weir.sweep, spec["make"], spec["df"], grid=small_grid("tasc"), reference=spec["published"],
                    periods=spec["periods"], freq=spec["freq"], workers=1)
        kw = dict(runs=3, sample=4, seed=sw.CONTROL_SEED, start=sw.CONTROL_START)
        one = quiet(res.random_entry_control, workers=1, **kw)
        two = quiet(res.random_entry_control, workers="threads:2", **kw)
        np.testing.assert_array_equal(one["runs"], two["runs"])
        self.assertEqual(one["sample"], two["sample"])


if __name__ == "__main__":
    unittest.main()
