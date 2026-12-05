"""The crypto-momentum case study (case-studies/crypto-momentum) on synthetic panels.

No real data is needed. The tests check that the study's machinery can find
an effect that is there, finds none in a random walk, sees survivorship bias
in the expected direction, and that the pandas portfolio step matches a small
example computed by hand.
"""

import os
import sys
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "case-studies", "crypto-momentum"))
import fetch_data  # noqa: E402
import study as st  # noqa: E402


def synth(N=40, D=900, seed=0, mom=0.0, delist_below=None, vol=0.03):
    """A long (date, instrument) panel of N coins over D days, all liquid. With `mom`, each coin has a
    drift ~ N(0, mom) per day that persists for 60-day blocks, so past winners keep winning (a planted
    momentum effect). With `delist_below`, a coin's data stops the day it closes below that price."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=D, freq="D", tz="UTC")
    mu = np.repeat(rng.normal(0, mom, (D // 60 + 1, N)), 60, axis=0)[:D] if mom else np.zeros((D, N))
    p = 100 * np.exp(np.cumsum(mu + rng.normal(0, vol, (D, N)), axis=0))
    frames = []
    for i in range(N):
        end = D
        if delist_below is not None:
            below = np.flatnonzero(p[:, i] < delist_below)
            end = below[0] + 1 if len(below) else D
        frames.append(pd.DataFrame({"date": dates[:end], "instrument": f"C{i:02d}", "close": p[:end, i],
                                    "quote_volume": 5e6}))
    return pd.concat(frames).set_index(["date", "instrument"]).sort_index()


def run(long, fee=st.FEE):
    out, engine, msgs = st.run_signal(long)
    return st.portfolios(st.to_wide(long, out), fee), msgs


class Detection(unittest.TestCase):
    def test_planted_momentum_is_detected(self):
        res, _ = run(synth(mom=0.005, seed=1))
        for n in st.LOOKBACKS:
            s = res[("ls", n)][0]
            self.assertGreater(s["lo"], 0, f"L={n}: the long/short CI should exclude zero, got {s}")
        self.assertGreater(res[("lo", 28)][0]["sharpe"], res[("ew", None)][0]["sharpe"])

    def test_random_walk_gives_roughly_zero(self):
        res, _ = run(synth(seed=2), fee=0.0)
        for n in st.LOOKBACKS:
            s = res[("ls", n)][0]
            self.assertLess(s["lo"], 0, f"L={n}: {s}")
            self.assertGreater(s["hi"], 0, f"L={n}: {s}")
            self.assertLess(abs(s["sharpe"]), 1.5)

    def test_random_control_brackets_a_random_walk(self):
        long = synth(N=30, D=500, seed=3)
        out, _, _ = st.run_signal(long)
        w = st.to_wide(long, out)
        ctl = st.random_control(w, 0.0, runs=20, seed=0)
        self.assertEqual(len(ctl["ls"]), 20)
        self.assertLess(abs(np.median(ctl["ls"])), 1.5)

    def test_costs_lower_returns(self):
        long = synth(mom=0.003, seed=1)
        a, _ = run(long, fee=0.0)
        b, _ = run(long, fee=st.FEE)
        for key in a:
            if key[0] != "btc":
                self.assertLess(b[key][0]["ret"], a[key][0]["ret"])


class Survivorship(unittest.TestCase):
    def test_dropping_delisted_lanes_inflates_results(self):
        # coins that fall below 40 (from 100) delist; a survivors-only panel never holds them
        long = synth(N=60, D=900, seed=4, delist_below=40.0)
        surv = st.survivors_only(long)
        n_all = long.index.get_level_values("instrument").nunique()
        n_surv = surv.index.get_level_values("instrument").nunique()
        self.assertLess(n_surv, n_all)
        full, _ = run(long)
        biased, _ = run(surv)
        self.assertGreater(biased[("ew", None)][0]["ret"], full[("ew", None)][0]["ret"])
        self.assertGreater(biased[("ew", None)][0]["sharpe"], full[("ew", None)][0]["sharpe"])

    def test_w0901_fires_only_on_the_survivor_panel(self):
        long = synth(N=70, D=1150, seed=5, delist_below=30.0)
        self.assertEqual(st.run_signal(long)[2], [])
        surv = st.survivors_only(long)
        self.assertGreaterEqual(surv.index.get_level_values("instrument").nunique(), 50)
        msgs = st.run_signal(surv)[2]
        self.assertTrue(msgs and msgs[0].startswith("W0901"), msgs)

    def test_delisted_coin_exits_at_its_last_close(self):
        # B crashes to 1 and delists mid-week: the long-only book loses B's 99%, not nothing
        dates = pd.date_range("2024-01-01", periods=10, freq="D", tz="UTC")   # 2024-01-01 is a Monday
        long = pd.concat([
            pd.DataFrame({"date": dates, "instrument": "A", "close": 10.0, "quote_volume": 5e6}),
            pd.DataFrame({"date": dates[:4], "instrument": "B", "close": [100.0, 50.0, 1.0, 1.0],
                          "quote_volume": 5e6}),
        ]).set_index(["date", "instrument"]).sort_index()
        out = pd.DataFrame({"liquid": True, "rank7": np.nan, "rank14": np.nan, "rank28": np.nan}, index=long.index)
        w = st.to_wide(long, out)
        b = list(w["insts"]).index("B")
        self.assertTrue(np.allclose(w["price"][4:, b], 1.0))         # last close carried after delisting
        W = np.zeros((2, 2))
        W[0, b] = 1.0
        eq, _ = st.simulate(w["price"], np.array([0, 7]), W, 0.0)
        self.assertAlmostEqual(eq[7], 0.01)
        self.assertEqual(st.delist_events(np.array([0, 7]), W, w["last_row"], len(dates)), 1)


class Segments(unittest.TestCase):
    def test_reuse_and_token_swaps_start_new_instruments(self):
        d = pd.to_datetime(["2021-01-01", "2021-01-02", "2021-01-06", "2021-01-07", "2021-01-20", "2021-01-21"],
                           utc=True)
        swap = pd.DataFrame({"symbol": "X", "date": d, "close": [1.0, 1.1, 1100.0, 1000.0, 900.0, 950.0]})
        crash = pd.DataFrame({"symbol": "Y", "date": d, "close": [1.0, 0.0002, 0.0001, 0.0001, 0.0001, 0.0001]})
        out = fetch_data.split_segments(pd.concat([swap, crash]), gap_days=7)
        # X: a 1000x jump after a 4-day halt (swap), then a 13-day gap (reuse)
        self.assertEqual(list(out[out.symbol == "X"].instrument), ["X", "X", "X#2", "X#2", "X#3", "X#3"])
        # Y: a -99.98% day with no halt is a real crash, kept in one instrument
        self.assertEqual(list(out[out.symbol == "Y"].instrument), ["Y", "Y", "Y", "Y", "Y#2", "Y#2"])


class PortfolioStep(unittest.TestCase):
    def test_hand_computed_example(self):
        # Three coins, rebalanced on rows 0 and 2, fee 1% per side.
        price = np.array([[10.0, 20.0, 50.0],
                          [11.0, 20.0, 40.0],
                          [12.0, 25.0, 40.0],
                          [12.0, 30.0, 20.0]])
        # row 0: long A and B half each; row 2: long C only
        W = np.array([[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])
        eq, to = st.simulate(price, np.array([0, 2]), W, 0.01)
        # row 0: turnover 1.0, fee 0.01 -> equity 0.99; units A = 0.495/10, B = 0.495/20
        e0 = 0.99
        uA, uB = 0.495 / 10, 0.495 / 20
        e1 = uA * 11 + uB * 20
        e2_pre = uA * 12 + uB * 25
        # row 2: current weights A, B -> target C: turnover = wA + wB + 1 = 2
        e2 = e2_pre * (1 - 0.01 * 2)
        e3 = e2 / 40 * 20
        np.testing.assert_allclose(eq, [e0, e1, e2, e3], rtol=0, atol=1e-15)
        np.testing.assert_allclose(to, [1.0, 2.0], atol=1e-15)

    def test_long_short_hand_computed(self):
        price = np.array([[10.0, 10.0], [12.0, 8.0], [12.0, 8.0]])
        W = np.array([[1.0, -1.0]])
        eq, to = st.simulate(price, np.array([0]), W, 0.0)
        # +20% on the long, +20% on the short: equity 1 + 0.2 + 0.2
        np.testing.assert_allclose(eq, [1.0, 1.4, 1.4])
        self.assertEqual(to[0], 2.0)

    def test_quintile_weights(self):
        ranks = np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, np.nan]])
        ls = st.quintile_weights(ranks, "ls")
        np.testing.assert_allclose(ls[0], [-0.5, -0.5, 0, 0, 0, 0, 0, 0, 0.5, 0.5, 0])
        lo = st.quintile_weights(ranks, "lo")
        np.testing.assert_allclose(lo[0], [0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0.5, 0])
        ew = st.quintile_weights(ranks, "ew")
        np.testing.assert_allclose(ew[0], [0.1] * 10 + [0])

    def test_ranks_are_causal_and_skip_the_latest_day(self):
        # Two coins; B jumps on the last day. The rank at that close must not see the jump (skip 1 day),
        # and changing a later close must not change any earlier output (Weir's guarantee).
        dates = pd.date_range("2024-01-01", periods=80, freq="D", tz="UTC")
        a = np.linspace(100, 120, 80)
        b = np.full(80, 100.0)
        b[-1] = 1000.0
        long = pd.concat([
            pd.DataFrame({"date": dates, "instrument": "A", "close": a, "quote_volume": 5e6}),
            pd.DataFrame({"date": dates, "instrument": "B", "close": b, "quote_volume": 5e6}),
        ]).set_index(["date", "instrument"]).sort_index()
        out, _, _ = st.run_signal(long)
        last = out.xs(dates[-1], level=0)
        self.assertEqual(last.loc["A", "rank7"], 1.0)      # A still ranks first: B's jump is today's move
        self.assertEqual(last.loc["B", "rank7"], 0.5)
        self.assertTrue(np.isnan(out.xs(dates[58], level=0)["rank7"]).all())   # < 60 days: not liquid
        self.assertFalse(np.isnan(out.xs(dates[59], level=0)["rank7"]).any())

    def test_rebalance_on_mondays(self):
        dates = pd.date_range("2024-01-01", periods=21, freq="D", tz="UTC")
        liquid = np.ones((21, st.MIN_PAIRS), dtype=bool)
        liquid[:3] = False
        rows = st.rebalance_rows(dates, liquid)
        self.assertEqual(list(dates[rows].dayofweek), [0, 0])
        self.assertEqual(list(rows), [7, 14])


if __name__ == "__main__":
    unittest.main()
