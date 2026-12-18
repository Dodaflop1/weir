"""Walk-forward on scores, not returns (LUC-149, design 0030 §15).

    python -m pytest -q tests/test_walk_forward_scores.py

A score (an IC from ``ic_series``) is not a return: compounding it into an
equity curve gives a "return", a drawdown and a ruin that mean nothing, and
an IC of -1 zeroes the curve. ``walk_forward(score=True)``, which a signal
sweep uses, splices the picks' scores and reads them as the sweep's table
does. The data here uses only + - * / on small integers, so every value is
the same bits on every platform.
"""

import importlib
import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import weir  # noqa: E402
from weir.diagnostics import WeirWarning  # noqa: E402
from weir.research import ic_series, walk_forward  # noqa: E402

import sweep_factories as F  # noqa: E402

sw_mod = importlib.import_module("weir.sweep")  # the module: weir.sweep is also the function


def ic_matrix(T=120):
    """Three IC-like columns in [-1, 1]: column 0 the best in every training
    window, with an IC of exactly -1 in its first test window."""
    t = np.arange(T)
    a = (((t * 7) % 11) - 3) / 10.0  # mean 0.2
    b = (((t * 5) % 9) - 4) / 10.0  # mean 0
    c = (((t * 3) % 7) - 4) / 10.0  # mean -0.1
    m = pd.DataFrame({"a": a, "b": b, "c": c})
    m.iloc[45, 0] = -1.0  # a perfectly inverted IC: three instruments are enough
    return m


def spliced(m, wf):
    """The picks' own values over their test windows, NaN kept, by hand."""
    parts = []
    for _, w in wf["windows"].iterrows():
        rows = m.loc[w["test_start"]:w["test_end"]]
        parts.append(rows[w["pick"]] if pd.notna(w["pick"]) else pd.Series(0.0, index=rows.index))
    return pd.concat(parts)


def positional(m, wf):
    """The out-of-sample series by hand on the input's whole timeline: every
    period between the first test window's start and the last one's end, by
    position, the pick's value (NaN kept) or a cash window's 0, and NaN where
    every setting is NaN."""
    out = pd.Series(np.nan, index=m.index)
    for _, w in wf["windows"].iterrows():
        rows = m.loc[w["test_start"]:w["test_end"]]
        if pd.notna(w["pick"]):
            out.loc[rows.index] = rows[w["pick"]]
        else:
            out.loc[rows.index] = np.where(rows.isna().all(axis=1), np.nan, 0.0)
    return out.loc[wf["windows"]["test_start"].iloc[0]:wf["windows"]["test_end"].iloc[-1]]


def weir_warnings(fn, *args, **kw):
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        out = fn(*args, **kw)
    return out, [str(w.message) for w in got if issubclass(w.category, WeirWarning)]


class ScoresAreNotCompounded(unittest.TestCase):
    def test_returns_mode_ruins_on_an_ic_of_minus_one(self):
        # what LUC-149 found: the same matrix read as returns compounds to zero
        m = ic_matrix()
        wf, w = weir_warnings(walk_forward, m, train=40, test=20)
        self.assertEqual(wf["kind"], "returns")
        self.assertEqual(wf["stats"]["return_pct"], -100.0)
        self.assertTrue(any(x.startswith("W0910") for x in w))

    def test_score_mode_reads_the_scores(self):
        m = ic_matrix()
        wf, w = weir_warnings(walk_forward, m, train=40, test=20, score=True)
        self.assertEqual(w, [])  # no ruin: there is no equity
        self.assertEqual(wf["kind"], "score")
        self.assertEqual(tuple(wf["stats"]), sw_mod.SCORE_STATS)
        self.assertEqual(wf["switch_cost_model"], "none")
        self.assertEqual(list(wf["windows"]["pick"]), ["a"] * 4)
        exp = spliced(m, wf)
        np.testing.assert_array_equal(wf["returns"].to_numpy(), exp.to_numpy())
        self.assertEqual(wf["returns"].iloc[5], -1.0)  # period 45, spliced as it is
        self.assertEqual(wf["stats"], sw_mod._score_stats(exp, 252))
        # by hand: column a over periods 40..119, with -1.0 at 45
        a = m["a"].to_numpy()[40:]
        self.assertEqual(wf["stats"]["periods"], 80)
        self.assertEqual(wf["stats"]["score_mean"], float(pd.Series(a).mean()))
        self.assertAlmostEqual(wf["stats"]["score_mean"], (a.sum()) / 80, places=15)

    def test_the_picks_are_the_same(self):
        m = ic_matrix()
        r, _ = weir_warnings(walk_forward, m, train=30, test=15, anchored=False)
        s = walk_forward(m, train=30, test=15, anchored=False, score=True)
        pd.testing.assert_frame_equal(r["windows"], s["windows"])
        pd.testing.assert_series_equal(r["returns"], s["returns"])  # no NaN, no cost: the same values

    def test_nan_scores_stay_out(self):
        m = ic_matrix()
        m.iloc[50, 0] = np.nan  # the pick has no score here; others do
        s = walk_forward(m, train=40, test=20, score=True)
        self.assertTrue(np.isnan(s["returns"].iloc[10]))
        self.assertEqual(s["stats"]["periods"], 79)
        self.assertEqual(s["stats"], sw_mod._score_stats(s["returns"], 252))
        r, _ = weir_warnings(walk_forward, m, train=40, test=20)
        self.assertEqual(r["returns"].iloc[10], 0.0)  # returns mode: NaN reads as 0, as before

    def test_a_cash_window_scores_zero(self):
        m = ic_matrix()
        s = walk_forward(m, train=40, test=20, score=True, select=lambda rows: None if len(rows) < 60 else "a")
        self.assertTrue(pd.isna(s["windows"]["pick"].iloc[0]))
        self.assertEqual(s["cash_windows"], 1)
        np.testing.assert_array_equal(s["returns"].to_numpy()[:20], np.zeros(20))
        self.assertEqual(s["stats"]["periods"], 80)

    def test_horizon_and_overlap(self):
        m = ic_matrix(200)
        for ov in ("hansen_hodrick", "skip", "iid"):
            with self.subTest(overlap=ov):
                s = walk_forward(m, train=40, test=20, score=True, horizon=5, overlap=ov)
                self.assertEqual(s["stats"], sw_mod._score_stats(s["returns"], 252, 5, ov))
                self.assertTrue(np.isfinite(s["stats"]["sharpe_lo"]))

    def test_short_series_warns_w0977(self):
        m = ic_matrix(60)
        s, w = weir_warnings(walk_forward, m, train=50, test=10, score=True, horizon=8)
        self.assertTrue(np.isnan(s["stats"]["sharpe_lo"]))
        self.assertEqual(len([x for x in w if x.startswith("W0977")]), 1)

    def test_periods_nan_in_every_column_keep_their_place(self):
        # review of #179: the matrix drops a period NaN in every setting, which closed the gap in the spliced
        # series, so a horizon's lags and "skip"'s stride paired the wrong periods
        m = ic_matrix(240)
        gaps = [61, 62, 63, 101, 150, 151, 199]  # inside test windows, and one at a boundary's edge
        m.iloc[gaps, :] = np.nan
        for ov in ("hansen_hodrick", "skip"):
            with self.subTest(overlap=ov):
                s = walk_forward(m, train=40, test=20, score=True, horizon=5, overlap=ov)
                exp = positional(m, s)
                self.assertEqual(len(s["returns"]), len(exp))
                np.testing.assert_array_equal(s["returns"].to_numpy(), exp.to_numpy())
                self.assertTrue(s["returns"].index.equals(exp.index))
                self.assertEqual(s["stats"], sw_mod._score_stats(exp, 252, 5, ov))
                # the planted bug: the same series with the gaps closed reads differently
                closed = sw_mod._score_stats(exp.drop(m.index[gaps], errors="ignore").reset_index(drop=True),
                                             252, 5, ov)
                self.assertNotEqual(s["stats"]["sharpe_lo"], closed["sharpe_lo"])
        # the picks and windows don't depend on it
        g = walk_forward(m, train=40, test=20, score=True, horizon=5)
        r, _ = weir_warnings(walk_forward, m, train=40, test=20, horizon=5)
        pd.testing.assert_frame_equal(g["windows"], r["windows"])

    def test_a_cash_window_over_a_gap(self):
        m = ic_matrix()
        m.iloc[[45, 46], :] = np.nan
        s = walk_forward(m, train=40, test=20, score=True, select=lambda rows: None if len(rows) < 60 else "a")
        exp = positional(m, s)
        np.testing.assert_array_equal(s["returns"].to_numpy(), exp.to_numpy())
        self.assertTrue(np.isnan(s["returns"].loc[45]))
        self.assertEqual(s["returns"].loc[44], 0.0)

    def test_scores_pass_through_a_switch_exactly(self):
        # review of #179: (1 - 0) * (1 + s) - 1 at a change of pick rounded a small score
        t = np.arange(160)
        a = np.where(t < 80, 3.0, -3.0) + ((t * 7) % 5 - 2)
        b = np.where(t < 80, -3.0, 3.0) + ((t * 3) % 5 - 2)
        m = pd.DataFrame({"a": a, "b": b}) * 1e-12
        s = walk_forward(m, train=40, test=20, anchored=False, score=True)
        self.assertGreater((s["windows"]["pick"] != s["windows"]["pick"].shift()).iloc[1:].sum(), 0)
        np.testing.assert_array_equal(s["returns"].to_numpy(), positional(m, s).to_numpy())
        self.assertTrue((s["windows"]["switch_cost"] == 0.0).all())

    def test_refused(self):
        m = ic_matrix()
        with self.assertRaisesRegex(ValueError, "no equity"):
            walk_forward(m, train=40, test=20, score=True, switch_cost=0.001)
        with self.assertRaisesRegex(ValueError, "score=True"):
            walk_forward(m, train=40, test=20, overlap="skip")
        with self.assertRaisesRegex(ValueError, "needs horizon"):
            walk_forward(m, train=40, test=20, score=True, overlap="skip")
        with self.assertRaisesRegex(ValueError, "overlap= must be"):
            walk_forward(m, train=40, test=20, score=True, overlap="nope")


class SignalSweep(unittest.TestCase):
    H = 5

    @classmethod
    def setUpClass(cls):
        df = F.a_panel(21, n=10, T=260)
        close = df["close"].unstack(level=1)
        fwd = close.shift(-cls.H) / close - 1.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cls.sw = weir.sweep(F.momentum_signal, df, grid={"n": [1, 2, 3, 5, 8]},
                                score=ic_series(fwd, horizon=cls.H), workers=1)
            cls.skip = weir.sweep(F.momentum_signal, df, grid={"n": [1, 2, 3, 5, 8]},
                                  score=ic_series(fwd, horizon=cls.H, overlap="skip"), workers=1)

    def test_walk_forward_is_score_mode(self):
        wf = self.sw.walk_forward(train=100, test=40)
        ref = walk_forward(self.sw.returns, train=100, test=40, horizon=self.H, score=True)
        self.assertEqual(wf["kind"], "score")
        self.assertEqual(tuple(wf["stats"]), sw_mod.SCORE_STATS)
        self.assertEqual(wf["stats"], ref["stats"])
        pd.testing.assert_series_equal(wf["returns"], ref["returns"])
        pd.testing.assert_frame_equal(wf["windows"], ref["windows"])

    def test_a_gap_in_the_scores(self):
        # review of #179: forward returns blanked on three timestamps make those ICs NaN for every setting
        df = F.a_panel(21, n=10, T=260)
        close = df["close"].unstack(level=1)
        fwd = close.shift(-self.H) / close - 1.0
        fwd.iloc[[150, 151, 170]] = np.nan
        for ov in ("hansen_hodrick", "skip"):
            with self.subTest(overlap=ov), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sw = weir.sweep(F.momentum_signal, df, grid={"n": [1, 2, 3, 5, 8]},
                                score=ic_series(fwd, horizon=self.H, overlap=ov), workers=1)
                wf = sw.walk_forward(train=100, test=40)
                exp = positional(sw.returns, wf)
                self.assertTrue(sw.returns.iloc[[150, 151, 170]].isna().all().all())
                np.testing.assert_array_equal(wf["returns"].to_numpy(), exp.to_numpy())
                self.assertEqual(wf["stats"], sw_mod._score_stats(exp, 252, self.H, ov))

    def test_the_score_overlap_is_used(self):
        wf = self.skip.walk_forward(train=100, test=40)
        ref = walk_forward(self.skip.returns, train=100, test=40, horizon=self.H, score=True, overlap="skip")
        self.assertEqual(wf["stats"], ref["stats"])

    def test_switch_cost_refused(self):
        self.assertEqual(self.sw.walk_forward(train=100, test=40, switch_cost=None)["switch_cost_model"], "none")
        for cost in (0.001, lambda k, o, n, b: 0.0, "holdings"):
            with self.assertRaisesRegex(ValueError, "scores"):
                self.sw.walk_forward(train=100, test=40, switch_cost=cost)

    def test_report(self):
        rep = self.sw.report(train=100, test=40, draws=200, blocks=4)
        wf = self.sw.walk_forward(train=100, test=40)
        self.assertEqual(rep["walk_forward_sharpe"], wf["stats"]["sharpe"])
        self.assertEqual(rep["walk_forward_ci"], (wf["stats"]["sharpe_lo"], wf["stats"]["sharpe_hi"]))
        self.assertEqual(rep["walk_forward_score_mean"], wf["stats"]["score_mean"])
        self.assertEqual(rep["walk_forward_switch_cost"], "none")


if __name__ == "__main__":
    unittest.main()
