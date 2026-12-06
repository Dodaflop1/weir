"""The crypto-universe case study (case-studies/crypto-universe) on synthetic panels.

No real data is needed. The tests check the study's plumbing: the liquidity
gate, delisting closes, the BTC sleeve against the strategy run alone, the
two engines against each other, the exposure arithmetic, the survivors-only
universe, the per-coin tables, and the reversing originals as panel
strategies (design 0016, §7).
"""

import importlib.util
import os
import sys
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "..", "case-studies", "crypto-universe", "study.py")
# the momentum study also has a study.py, so this one is loaded under its own name
_spec = importlib.util.spec_from_file_location("crypto_universe_study", PATH)
st = importlib.util.module_from_spec(_spec)
sys.modules["crypto_universe_study"] = st
_spec.loader.exec_module(st)


def synth(N=12, D=500, seed=0, delist_every=4, illiquid=(), drift=0.0):
    """A long (date, instrument) OHLCV panel. Instrument 0 is BTCUSDT and trades to the end; every
    `delist_every`-th other coin stops early (delists); some list late. Coins in `illiquid` trade
    $500k a day, below the $1M floor; the rest trade $5M."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", periods=D, freq="D", tz="UTC")
    frames = []
    for j in range(N):
        start = 0 if j < N // 2 else int(rng.integers(1, D // 3))
        end = D if (j == 0 or j % delist_every) else int(rng.integers(start + 150, D - 1))
        m = end - start
        c = 10 * np.exp(np.cumsum(rng.normal(drift, 0.04, m)))
        o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0, 0.005, m))
        h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.02, m)))
        lo = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.02, m)))
        name = st.BTC if j == 0 else f"C{j:02d}USDT"
        frames.append(pd.DataFrame({"date": dates[start:end], "instrument": name, "open": o, "high": h, "low": lo,
                                    "close": c, "volume": 1e5, "quote_volume": 5e5 if j in illiquid else 5e6}))
    return st.add_atr_levels(pd.concat(frames).set_index(["date", "instrument"]).sort_index())


def n_of(long):
    return len(st.instruments(long))


class Universe(unittest.TestCase):
    def test_entries_only_while_liquid(self):
        long = synth(illiquid=(3, 5))
        for key, spec in st.STRATEGIES.items():
            res = spec["build"](n_of(long), spec["costs"][0]).backtest(long)
            coins = st.coin_table(res)
            self.assertEqual(coins.loc[["C03USDT", "C05USDT"], "entries"].sum(), 0, key)
            self.assertTrue(np.isnan(coins.loc["C03USDT", "sharpe"]), key)
            # no entry before a coin's 61st bar (60 days of history, then the next open)
            for name in st.instruments(long):
                fills = res[name].bars["entry_price"].notna().to_numpy()
                self.assertFalse(fills[:st.MIN_HISTORY].any(), (key, name))

    def test_survivors_only_drops_the_delisted(self):
        long = synth()
        surv = st.survivors_only(long)
        last = long.index.get_level_values(0).max()
        ends = pd.Series(surv.index.get_level_values(0), index=surv.index.get_level_values(1)).groupby(level=0).max()
        self.assertTrue((ends == last).all())
        self.assertLess(n_of(surv), n_of(long))

    def test_survivorship_flatters_buy_and_hold(self):
        # coins that delist crash first; dropping them must raise buy-and-hold
        long = synth(N=16, D=600, seed=4)
        ends = pd.Series(long.index.get_level_values(0), index=long.index.get_level_values(1)).groupby(level=0).max()
        dead = ends.index[ends < ends.max()]
        for name in dead:
            rows = long.index.get_level_values(1) == name
            k = int(rows.sum())
            crash = np.exp(np.minimum(0, np.linspace(5, -5, k)))   # flat, then -99% into the delisting
            for c in ("open", "high", "low", "close"):
                long.loc[rows, c] = long.loc[rows, c].to_numpy() * crash
        full = st.summarize(st.buy_and_hold_panel(n_of(long)).backtest(long), long)
        surv_long = st.survivors_only(long)
        surv = st.summarize(st.buy_and_hold_panel(n_of(surv_long)).backtest(surv_long), surv_long)
        self.assertGreater(surv["account"]["cagr"], full["account"]["cagr"])
        self.assertGreater(full["delist"]["n"], 0)
        self.assertLess(full["delist"]["pnl"], 0)


class Delisting(unittest.TestCase):
    def test_open_position_closes_at_the_last_close(self):
        long = synth(N=8, D=400, seed=1)
        res = st.buy_and_hold_panel(n_of(long), 0.0).backtest(long)
        d = st.delistings(res)
        ends = pd.Series(long.index.get_level_values(0), index=long.index.get_level_values(1)).groupby(level=0).max()
        dead = list(ends.index[ends < ends.max()])
        self.assertEqual(d["n"], len(dead))                       # buy-and-hold holds every coin to its end
        closed = res.trades[res.trades["reason"] == "close"]
        for name in dead:
            row = closed[closed["instrument"] == name].iloc[0]
            last_close = long.xs(name, level="instrument")["close"].iloc[-1]
            self.assertEqual(row["exit_price"], last_close)
            self.assertEqual(row["exit_time"], ends[name])
        self.assertFalse(res.open_trades.keys() & set(dead))


class Plumbing(unittest.TestCase):
    def test_btc_sleeve_equals_btc_alone(self):
        long = synth(seed=2)
        n = n_of(long)
        for key, spec in st.STRATEGIES.items():
            comm = spec["costs"][-1]
            res = spec["build"](n, comm).backtest(long)
            self.assertTrue(st.btc_sleeve_matches(spec["build"], comm, long, res), key)

    def test_python_engine_matches_rust(self):
        long = synth(N=8, D=300, seed=3)
        for key, spec in st.STRATEGIES.items():
            strat = spec["build"](n_of(long), spec["costs"][-1])
            a = strat.backtest(long, engine="python")
            b = strat.backtest(long, engine="auto")
            self.assertTrue(st.same_bits(a, b), key)

    def test_exposure_hand_computed(self):
        # two coins, two sleeves of $10,000; only A is liquid. Buy-and-hold puts A's whole sleeve in A.
        dates = pd.date_range("2024-01-01", periods=70, freq="D", tz="UTC")
        a = np.r_[np.full(61, 10.0), np.full(9, 20.0)]
        rows = []
        for name, close, qv in (("A", a, 5e6), ("B", np.full(70, 5.0), 1e5)):
            rows.append(pd.DataFrame({"date": dates, "instrument": name, "open": close, "high": close,
                                      "low": close, "close": close, "volume": 1.0, "quote_volume": qv}))
        long = pd.concat(rows).set_index(["date", "instrument"]).sort_index()
        res = st.buy_and_hold_panel(2, 0.0).backtest(long)
        # liquid from A's 60th bar (row 59): bought at row 60's open (10) with $10,000 -> 1,000 units
        self.assertEqual(res["A"].bars["position"].iloc[60], 1000.0)
        e = st.exposure(res, long)
        gross = np.r_[np.zeros(60), np.full(1, 10_000.0), np.full(9, 20_000.0)]
        equity = np.r_[np.full(61, 20_000.0), np.full(9, 30_000.0)]
        self.assertAlmostEqual(e["exposure"], np.mean(gross / equity) * 100)
        # the only P&L is +$10,000 on row 61, on $10,000 deployed at row 60's close; the sum over all rows
        deployed = gross[:-1].sum()
        self.assertAlmostEqual(e["rodc"], 10_000.0 / deployed * 365 * 100)

    def test_account_is_the_sum_of_the_sleeves(self):
        long = synth(N=6, D=300, seed=5)
        res = st.ut_bot_panel(n_of(long)).backtest(long)
        eq = res.bars["equity"].unstack("instrument").ffill()
        eq = eq.fillna(st.SLEEVE)                 # not yet listed: the sleeve is cash
        np.testing.assert_allclose(res.equity.to_numpy(), eq.sum(axis=1).to_numpy(), rtol=1e-12)

    def test_random_entry_control_on_the_panel(self):
        long = synth(N=6, D=300, seed=6)
        ctl = st.random_entry_control(st.ut_bot_panel(n_of(long)), long, runs=5, seed=0, start=st.MIN_HISTORY,
                                      periods=365, freq="D")
        self.assertEqual(len(ctl["runs"]), 5)
        self.assertGreater(ctl["entries"], 0)

    def test_reversing_originals_run_on_the_panel(self):
        """Design 0016, §7: the published, reversing UT Bot and EWO/RSI run as panel strategies. With a
        $10,000 sleeve and the published zero costs, each sleeve equals the strategy run on its coin alone
        (`originals_per_coin`'s runs) bit for bit, equity included; only the trade list differs, where a
        position open at a delisting becomes a closed `close` trade. One coin delists on a bar where it
        reverses: a bar with two exits."""
        base = synth(N=6, D=300, seed=8)
        end = base.index.get_level_values(0)[-1]
        for build in (st.ut_bot_reversing_panel, st.ewo_reversing_panel):
            alone_strat = build(None, 0.0)
            # cut a coin that trades to the end at a bar where it reverses: it delists there, mid-flip
            name = next(n for n in st.instruments(base)[1:]
                        if base.xs(n, level="instrument").index[-1] == end
                        and (alone_strat.backtest(base.xs(n, level="instrument")).bars["exit_reason"].iloc[:-1]
                             == 4.0).any())
            alone = alone_strat.backtest(base.xs(name, level="instrument")).bars
            cut = alone.index[np.flatnonzero(alone["exit_reason"].iloc[:-1].to_numpy() == 4.0)[-1]]
            long = base[~((base.index.get_level_values("instrument") == name)
                          & (base.index.get_level_values("date") > cut))]
            n = n_of(long)
            s = build(n, 0.0)
            with self.subTest(s.name):
                self.assertEqual((s.capital, s.sleeves), (st.SLEEVE * n, n))
                self.assertTrue(s.ir.two_exits)
                res = s.backtest(long)
                # the account is the sum of the sleeves
                eq = res.bars["equity"].unstack("instrument").ffill().fillna(st.SLEEVE)
                np.testing.assert_allclose(res.equity.to_numpy(), eq.sum(axis=1).to_numpy(), rtol=1e-12)
                # a reversal on the delisting bar: reverse, entry, close
                last = res[name].bars.iloc[-1]
                self.assertEqual((last["exit_reason"], last["exit2_reason"], last["position"]), (4.0, 5.0, 0.0))
                # the cross-check: every sleeve == its coin alone, bit for bit, but for the delisting closes
                m = st.sleeves_match_per_coin(build, long, res)
                self.assertEqual(m["bad"], [])
                self.assertEqual(m["coins"], n)
                self.assertGreaterEqual(m["two_exits"], 1)
                self.assertGreaterEqual(m["closed"], m["two_exits"])
                self.assertEqual(m["closed"], int((res.trades["reason"] == "close").sum()))
                # ... and each coin's return in originals_per_coin is its sleeve's
                per_coin = st.originals_per_coin(build, long)
                for coin in res.instruments:
                    eq_ = res[coin].equity.dropna()
                    self.assertEqual((eq_.iloc[-1] / st.SLEEVE - 1) * 100, per_coin.loc[coin, "ret"], coin)
                # the check fails where it should: with costs, a delisting close pays a commission the per-coin
                # run doesn't, so the delisted coins' last equity differs
                costly = build(n, 0.1).backtest(long)
                bad = st.sleeves_match_per_coin(build, long, costly)["bad"]
                self.assertIn(name, bad)

    def test_reversing_original_runs_one_coin_at_a_time(self):
        long = synth(N=4, D=300, seed=7)
        c = st.originals_per_coin(st.ut_bot_reversing_panel, long)
        self.assertEqual(len(c), 4)
        self.assertTrue((c["entries"] > 0).all())

    def test_random_entry_control_on_a_reversing_panel(self):
        long = synth(N=6, D=300, seed=6)
        ctl = st.random_entry_control(st.ut_bot_reversing_panel(n_of(long)), long, runs=3, seed=0,
                                      start=st.MIN_HISTORY, periods=365, freq="D")
        self.assertEqual(len(ctl["runs"]), 3)
        self.assertGreater(ctl["entries"], 0)
        self.assertFalse(np.isnan(ctl["runs"]).any())

    def test_ruined_sleeves_are_reported_apart(self):
        """LUC-69: a sleeve whose equity reaches zero or below is ruined; its Sharpe stops there, so the per-coin
        Sharpe medians leave it out and the report counts it instead. Its return is its true final equity."""
        long = synth(N=6, D=300, seed=9)
        res = st.ewo_reversing_panel(n_of(long)).backtest(long)
        c = st.coin_table(res)
        eq = res.bars["equity"].unstack("instrument")
        self.assertEqual(sorted(c.index[c["ruined"]]), sorted(eq.columns[(eq <= 0).any()]))
        self.assertGreater(int(c["ruined"].sum()), 0)
        self.assertTrue((c.loc[c["ruined"], "ret"] <= -100).any())
        self.assertFalse(st.healthy(c)["ruined"].any())
        lines = st.fmt_coins(c, n_of(long))
        self.assertIn(f"sleeves ruined (equity reached zero or below at some bar): {int(c['ruined'].sum())}",
                      "\n".join(lines))
        self.assertIn(f"over the {len(st.healthy(c[c['entries'] > 0]))} sleeves never ruined", "\n".join(lines))

    def test_delisting_closes_by_side_and_the_account_without_the_shorts(self):
        long = synth(N=12, D=500, seed=0)
        res = st.ut_bot_reversing_panel(n_of(long)).backtest(long)
        d = st.delistings(res)
        close = res.trades[res.trades["reason"] == "close"]
        self.assertEqual(d["pnl_long"], close.loc[close["side"] > 0, "pnl"].sum())
        self.assertEqual(d["pnl_short"], close.loc[close["side"] < 0, "pnl"].sum())
        self.assertAlmostEqual(d["pnl_long"] + d["pnl_short"], d["pnl"], places=6)
        nd = st.without_delisting_shorts(res, long)
        self.assertAlmostEqual(nd["return_pct"], (res.equity.iloc[-1] - d["pnl_short"]) / res.capital * 100 - 100)
        sides = st.by_side(res)
        self.assertEqual(sides[1][0] + sides[-1][0], len(res.trades))
        win, lose = st.biggest_trades(res)
        self.assertEqual(win[0]["pnl"], res.trades["pnl"].max())
        self.assertEqual(lose[0]["pnl"], res.trades["pnl"].min())

    def test_the_report_runs(self):
        """run_universe (with a small control), the comparison and the checks, on a small panel."""
        long = synth(N=6, D=300, seed=9)
        lines = []
        full = st.run_universe(long, "full", runs=2, say=lines.append)
        st.reversing_vs_long_only(full, say=lines.append)
        st.checks(long, full, say=lines.append)
        text = "\n".join(lines)
        for spec in st.STRATEGIES.values():
            self.assertIn(spec["title"], text)
        self.assertNotIn(": False", text)
        self.assertEqual(text.count("(design 0016, §7)"), 2)
        self.assertIn("bit for bit, equity included: True", text)

if __name__ == "__main__":
    unittest.main()
