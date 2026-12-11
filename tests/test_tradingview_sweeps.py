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
        """Design 0017 §7.3's grids, value for value, and the published settings inside them."""
        self.assertEqual(sw.UT_GRID, {"key": [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5,
                                              3.75, 4.0],
                                      "atr_period": list(range(5, 31))})
        self.assertEqual(sw.ATR_GRID, {"ema_len": [50, 75, 100, 125, 150, 175, 200], "band": [2.0, 2.5, 3.0, 3.5, 4.0],
                                       "atr_len": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]})
        self.assertEqual(sw.EWO_GRID, {"rsi_levels": ["35/65", "40/60", "45/55"], "ewo": ["3/21", "5/34", "8/55"],
                                       "volume_factor": [0.6, 0.7, 0.8, 0.9, 1.0]})
        self.assertEqual(sw.MOM_GRID, {"length": [3, 4, 5, 6, 7], "rr": [1.0, 1.5, 2.0, 2.5, 3.0]})
        self.assertEqual(sw.TASC_GRID, {"limit_pct": [0.5, 1.0, 1.5, 2.0], "target_pct": [0.5, 1.0, 1.5, 2.0],
                                        "breakeven_pct": [0.25, 0.5, 0.75, 1.0]})
        self.assertEqual((sw.UT_PUBLISHED, sw.ATR_PUBLISHED, sw.EWO_PUBLISHED, sw.MOM_PUBLISHED, sw.TASC_PUBLISHED),
                         ({"key": 1.0, "atr_period": 10}, {"ema_len": 100, "band": 3.0, "atr_len": 7},
                          {"rsi_levels": "40/60", "ewo": "5/34", "volume_factor": 0.8}, {"length": 5, "rr": 1.5},
                          {"limit_pct": 1.0, "target_pct": 1.0, "breakeven_pct": 0.5}))
        sizes = {"ut": 390, "atr": 350, "ewo": 45, "mom": 25, "tasc": 64}
        specs = sw.specs(DATA)
        for k, n in sizes.items():
            grid, pub = specs[k]["grid"], specs[k]["published"]
            self.assertEqual(int(np.prod([len(v) for v in grid.values()])), n, k)
            self.assertEqual(list(grid), list(pub), k)
            for p, v in pub.items():
                self.assertIn(v, grid[p], (k, p))

    def test_the_statistics_settings(self):
        """Walk-forward anchored, one year of first training, quarterly tests, holdings costs; the control's 100
        runs on a sample of 200 (design 0017 §7.3)."""
        self.assertEqual((sw.TRAIN, sw.TEST, sw.MIN_TRADES, sw.ANCHORED, sw.SWITCH_COST),
                         ("365D", "90D", 10, True, "holdings"))
        self.assertEqual((sw.CONTROL_RUNS, sw.CONTROL_SAMPLE, sw.CONTROL_SEED, sw.CONTROL_START), (100, 200, 0, 50))

    def test_momentum_is_the_study_program_at_every_setting(self):
        """strategies.py's Momentum reads its sequence length from N_SEQ, so the study's program exists at every
        length: the factory must give it, text for text, across the whole grid."""
        saved = st.N_SEQ
        try:
            for s in sweep_settings(sw.MOM_GRID):
                st.N_SEQ = s["length"]
                with self.subTest(**s):
                    self.assertEqual(sw.momentum(**s).program_text(),
                                     st.momentum_strategy(rr=s["rr"])[0].program_text())
        finally:
            st.N_SEQ = saved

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
    """The script's whole report on a small synthetic sweep, with the published setting in the middle of the grid:
    the arguments it passes to walk-forward and the control, and what it prints."""

    def test_run_one(self):
        from unittest import mock
        spec = dict(sw.specs(DATA)["mom"])
        spec["grid"] = {"length": [4, 5, 6], "rr": [1.0, 1.5, 2.0]}     # published: row 4 of 9
        calls = {}
        real_wf, real_ctl = weir.SweepResult.walk_forward, weir.SweepResult.random_entry_control

        def wf(self_, **kw):
            calls["wf"] = kw
            calls["wf_out"] = real_wf(self_, **kw)
            return calls["wf_out"]

        def ctl(self_, **kw):
            calls["ctl"] = kw
            calls["ctl_out"] = real_ctl(self_, **{**kw, "runs": 3})   # the real call's 100 runs, cut to 3 here
            return calls["ctl_out"]

        lines = []
        with mock.patch.object(weir.SweepResult, "walk_forward", wf), \
                mock.patch.object(weir.SweepResult, "random_entry_control", ctl):
            res = quiet(sw.run_one, spec, 1, lines.append)
        text = "\n".join(lines)
        ref = res.reference
        self.assertEqual(ref, 4)
        self.assertEqual(res.settings[ref], {"length": 5, "rr": 1.5})
        self.assertNotEqual(res.table.at[0, "sharpe"], res.table.at[ref, "sharpe"])
        r = res.table.loc[ref]
        self.assertIn(f"published setting (length 5, rr 1.5): Sharpe {r['sharpe']:+.2f}", text)
        self.assertIn("its row == the study's backtest: stats() True, equity bit for bit True, trade P&L True", text)
        # walk-forward: anchored, 365D / 90D, 10 trades, costs from holdings, as called and as computed
        self.assertEqual(calls["wf"], dict(train="365D", test="90D", min_trades=10, anchored=True,
                                           switch_cost="holdings"))
        out = calls["wf_out"]
        self.assertEqual(out["switch_cost_model"], "holdings")
        w = out["windows"]
        self.assertGreaterEqual(len(w), 2)
        self.assertEqual(w["train_start"].nunique(), 1)                     # anchored: every window from the start
        first = res.returns.index[0]
        self.assertGreaterEqual(w["test_start"].iloc[0] - first, pd.Timedelta("365D") - pd.Timedelta("4D"))
        self.assertLessEqual(w["test_start"].iloc[0] - first, pd.Timedelta("365D") + pd.Timedelta("4D"))
        self.assertIn("switching costs: holdings", text)
        # the control: 100 runs, a sample of 200, seed 0, from bar 50
        self.assertEqual({k: calls["ctl"][k] for k in ("runs", "sample", "seed", "start")},
                         dict(runs=100, sample=200, seed=0, start=50))
        c = calls["ctl_out"]
        self.assertIn("best-vs-best random-entry control (3 runs of one shared shift of the sampled settings' real "
                      "entries, a sample of 9 settings", text)
        self.assertIn(f"the sample's best has Sharpe {c['sharpe']:+.2f} on its rebuilt entries", text)
        self.assertIn("its backtest's, exactly" if c["sharpe"] == c["table_sharpe"]
                      else f"its backtest: {c['table_sharpe']:+.2f}", text)
        self.assertIn(f"the real best beats {c['percentile']:.0f}% of them", text)
        self.assertNotIn("caveat", text)

    def test_check_row_fails_when_the_study_differs(self):
        spec = dict(sw.specs(DATA)["mom"])
        res = quiet(weir.sweep, spec["make"], spec["df"], grid={"length": [4, 5], "rr": [1.5]},
                    reference=spec["published"], periods=spec["periods"], freq=spec["freq"], workers=1)
        self.assertEqual(res.reference, 1)
        good = sw.check_row(res, spec)
        self.assertTrue(good["stats"] and good["equity"] and good["trades"])
        run = spec["run"]

        def moved_equity(df):
            eq, pnl, cap = run(df)
            eq = eq.copy()
            eq.iloc[-1] = np.nextafter(eq.iloc[-1], np.inf)
            return eq, pnl, cap

        def moved_trades(df):
            eq, pnl, cap = run(df)
            pnl = pnl.copy()
            pnl[0] += 1.0
            return eq, pnl, cap

        bad = sw.check_row(res, {**spec, "run": moved_equity})
        self.assertFalse(bad["equity"])
        self.assertTrue(bad["trades"])
        bad = sw.check_row(res, {**spec, "run": moved_trades})
        self.assertTrue(bad["equity"])
        self.assertFalse(bad["trades"])
        other = dict(spec, study=lambda df: (sw.momentum(length=4), {}))   # the study's program, a different one
        self.assertFalse(sw.check_row(res, other)["stats"])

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
