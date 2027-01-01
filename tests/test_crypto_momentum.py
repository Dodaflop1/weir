"""The crypto-momentum case study (case-studies/crypto-momentum) on synthetic panels.

No real data is needed. The tests check that the study's machinery can find
an effect that is there, finds none in a random walk, sees survivorship bias
in the expected direction, and that its portfolios, now `@portfolio`
strategies (design 0015, phase 5), reproduce the pandas portfolio step the
study was published with (`crypto_momentum_oracle.simulate`), which itself
matches small examples computed by hand.
"""

import contextlib
import io

import os
import sys
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "case-studies", "crypto-momentum"))
sys.path.insert(0, HERE)
import crypto_momentum_oracle as oracle  # noqa: E402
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
    return with_opens(pd.concat(frames).set_index(["date", "instrument"]).sort_index())


def with_opens(long, gap=0.0, seed=0):
    """Opens at the previous close (Binance's daily bars: a 24/7 market), or moved from it by N(0, gap)."""
    prev = long.groupby(level="instrument")["close"].shift(1).fillna(long["close"])
    move = np.exp(np.random.default_rng(seed).normal(0, gap, len(long))) if gap else 1.0
    return long.assign(open=prev * move)


def run(long, fee=st.FEE):
    _, _, msgs = st.run_signal(long)
    return st.portfolios(long, fee), msgs


def rough_panel(seed, gap=0.0):
    """`synth` with what the real panel has: coins that delist while held, late listings, missing days
    (Mondays included), a 95% crash followed by a delisting, and one coin named BTCUSDT."""
    rng = np.random.default_rng(seed + 50)
    long = synth(N=40, D=600, seed=seed, mom=0.003, delist_below=40.0)
    frames = []
    for j, (name, g) in enumerate(long.groupby(level="instrument", sort=True)):
        g = g.copy()
        if j % 7 == 3:
            g = g.iloc[int(rng.integers(40, 250)):]
        if j % 5 == 1 and len(g) > 100:
            keep = np.ones(len(g), dtype=bool)
            keep[1:-1] = rng.random(len(g) - 2) > 0.03
            g = g[keep]
        if j == 11 and len(g) > 300:
            c = g["close"].to_numpy().copy()
            c[250:] *= 0.05
            g = g.iloc[:253].assign(close=c[:253])
        frames.append(g)
    long = pd.concat(frames).rename(index={"C00": "BTCUSDT"}, level="instrument").sort_index()
    return with_opens(long[["close", "quote_volume"]], gap=gap, seed=seed)


def liquid_flags(long):
    out, _, _ = st.run_signal(long)
    return (out["liquid"].reindex(long.index).fillna(0) > 0).to_numpy(), out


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
        liquid, _ = liquid_flags(long)
        reb = st.rebalances(run(long, 0.0)[0][("ew", None)][2])
        ctl = st.random_control(long, liquid, reb, 0.0, runs=20, seed=0)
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
        w = oracle.to_wide(long, out)
        b = list(w["insts"]).index("B")
        self.assertTrue(np.allclose(w["price"][4:, b], 1.0))         # last close carried after delisting
        W = np.zeros((2, 2))
        W[0, b] = 1.0
        eq, _ = oracle.simulate(w["price"], np.array([0, 7]), W, 0.0)
        self.assertAlmostEqual(eq[7], 0.01)
        self.assertEqual(oracle.delist_events(np.array([0, 7]), W, w["last_row"], len(dates)), 1)
        # the same as a @portfolio: all in B on the first Monday, under the published rules and Weir's
        hold = st._decorator("b_only", "lo", 0.0, st.PUBLISHED.params)

        @hold
        def b_only(t: st.Time, open: st.Price, close: st.Price) -> st.Weights:
            return st.Weights(st.where(close > 50.0, 1.0, 0.0), rebalance=st.weekday(t, "UTC") == 0)

        data = with_opens(long)
        res = st.backtest(b_only, data, st.PUBLISHED)
        self.assertAlmostEqual(res.equity.iloc[7], 0.01)             # held at its last close to the next Monday
        self.assertEqual(st.delisted_holdings(res, st.last_dates(data)), 1)
        res = st.backtest(st._decorator("b_only", "lo", 0.0, {})(b_only.fn), data, st.DEFAULTS)
        self.assertEqual(list(res.fills["reason"]), ["rebalance", "delist"])   # bought Tuesday, closed at its last close
        self.assertAlmostEqual(res.fills["price"].iloc[1], 1.0)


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
        eq, to = oracle.simulate(price, np.array([0, 2]), W, 0.01)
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
        eq, to = oracle.simulate(price, np.array([0]), W, 0.0)
        # +20% on the long, +20% on the short: equity 1 + 0.2 + 0.2
        np.testing.assert_allclose(eq, [1.0, 1.4, 1.4])
        self.assertEqual(to[0], 2.0)

    def test_quintile_weights(self):
        ranks = np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, np.nan]])
        ls = oracle.quintile_weights(ranks, "ls")
        np.testing.assert_allclose(ls[0], [-0.5, -0.5, 0, 0, 0, 0, 0, 0, 0.5, 0.5, 0])
        lo = oracle.quintile_weights(ranks, "lo")
        np.testing.assert_allclose(lo[0], [0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0.5, 0])
        ew = oracle.quintile_weights(ranks, "ew")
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
        rows = oracle.rebalance_rows(dates, liquid)
        self.assertEqual(list(dates[rows].dayofweek), [0, 0])
        self.assertEqual(list(rows), [7, 14])


class PortfolioParity(unittest.TestCase):
    """Design 0015, phase 5: the study's portfolios are `@portfolio` strategies; under the published rules
    (the five switches of §7.1, `study.PUBLISHED`) they reproduce the pandas step the study was published
    with (`crypto_momentum_oracle`), on panels with delistings while held, late listings, gaps and a crash.

    Tolerances (§7.1): every equity row from the first rebalance to relative 1e-10 and every turnover to 1e-12
    absolute. The bits differ because the oracle sums with `np.sum` (pairwise) and `path @ units` (BLAS
    order) while Weir sums in lane order with compensation; observed differences are about 1e-14."""

    @classmethod
    def setUpClass(cls):
        cls.panels = {seed: rough_panel(seed) for seed in (4, 9)}

    def test_portfolios_reproduce_the_published_simulation(self):
        for seed, long in self.panels.items():
            out, _, _ = st.run_signal(long)
            w = oracle.to_wide(long, out)
            reb = oracle.rebalance_rows(w["dates"], w["liquid"])
            delisted = 0
            for fee in (st.FEE, 0.0):
                ref = oracle.portfolios(w, fee)
                new = st.portfolios(long, fee)
                self.assertEqual(set(new), set(ref))
                for key, (eq, to, dl) in ref.items():
                    with self.subTest(seed=seed, fee=fee, key=key):
                        s, dl2, res = new[key]
                        got = res.equity.to_numpy()
                        self.assertTrue(np.all(eq[reb[0]:] > 0), "the oracle clamps a bust book; Weir liquidates")
                        np.testing.assert_allclose(got[reb[0]:], eq[reb[0]:], rtol=1e-10, atol=0)
                        self.assertTrue(np.all(got[:reb[0]] == 1.0))         # all cash before the first Monday
                        if key[0] != "btc":
                            self.assertEqual(list(st.rebalances(res)), list(w["dates"][reb]))
                            np.testing.assert_allclose(res.turnover.to_numpy(), to, rtol=0, atol=1e-12)
                        self.assertEqual(dl2, dl)
                        delisted += dl
            self.assertGreater(delisted, 0, "the panel must delist coins while they are held")

    def test_buckets_are_the_published_quintiles(self):
        """Design 0024, D10: the quintiles from `cs_bucket` give every equity row the bits of `rank > 0.8` and
        `rank <= 0.2`, under the published rules and Weir's defaults."""
        for rules in (st.PUBLISHED, st.DEFAULTS):
            for kind in ("ls", "lo"):
                for n in st.LOOKBACKS:
                    @st._decorator("by_rank", kind, st.FEE, rules.params)
                    def by_rank(t: st.Time, open: st.Price, close: st.Price, quote_volume: st.Notional) -> st.Weights:
                        m = st.momentum(close, quote_volume)
                        r = m[f"rank{n}"]
                        return st.Weights(st.quintile_weights(kind, r > 0.8, r <= 0.2, m["liquid"]),
                                          rebalance=st.schedule(t, m["liquid"]))

                    for seed, long in self.panels.items():
                        long = long[["open", "close", "quote_volume"]]
                        old = st.backtest(by_rank, long, rules).equity
                        new = st.backtest(st.momentum_portfolio(kind, n, st.FEE, **rules.params), long, rules).equity
                        with self.subTest(rules=rules.name, kind=kind, n=n, seed=seed):
                            np.testing.assert_array_equal(new.to_numpy(), old.to_numpy())

    def test_the_quantile_report_is_the_portfolios(self):
        """Design 0024, D10: compounded, the report's top quintile and spread are the zero-cost portfolios' equity."""
        for seed, long in self.panels.items():
            res = st.portfolios(long, 0.0)
            reb = st.rebalances(res[("ew", None)][2])
            for n in st.LOOKBACKS:
                rep, _ = st.bucket_report(long, "momentum", n, reb)
                with self.subTest(seed=seed, n=n):
                    self.assertLess(st.largest_difference(rep, res[("lo", n)][2], res[("ls", n)][2]), 1e-10)
                    self.assertGreater(int(rep.delisted.to_numpy().sum()), 0)

    def test_section_d(self):
        """Every signal of the section runs, and its lines are printed."""
        long = self.panels[4]
        rng = np.random.default_rng(0)     # coins of different sizes: a constant size can't be regressed on
        long = long.assign(quote_volume=long["quote_volume"] * np.exp(rng.normal(0, 0.5, len(long))))
        with contextlib.redirect_stdout(io.StringIO()) as text:
            full = st.study(long, "A", control=False)
            out = st.factor_reports(long, full)
        self.assertEqual(set(out), {(v, n) for v in st.VARIANTS for n in st.LOOKBACKS})
        self.assertIn("compounded from this report: within", text.getvalue())
        plain, resid = (out[(v, 28)][0].returns for v in ("momentum", "residual momentum"))
        self.assertFalse(resid.isna().all().any())
        self.assertFalse(plain.equals(resid))

    def test_random_control_reproduces_the_published_draws(self):
        # the published draws follow the wide frame's column order, which on a filtered panel (survivors only)
        # pandas doesn't always lay out alphabetically: the rank column must follow the same order
        full = self.panels[4]
        surv = st.survivors_only(full)
        shuffled = surv.rename(index={"C02": "Z02", "C35": "A35"}, level="instrument")   # level order != sorted
        for name, long in (("full", full), ("survivors", surv), ("renamed", shuffled)):
            with self.subTest(panel=name):
                liquid, out = liquid_flags(long)
                w = oracle.to_wide(long, out)
                reb = oracle.rebalance_rows(w["dates"], w["liquid"])
                ctl = st.random_control(long, liquid, w["dates"][reb], st.FEE, runs=3, seed=st.SEED)
                rng = np.random.default_rng(st.SEED)
                for k in range(3):
                    R = oracle.random_ranks(w["liquid"][reb], rng)
                    for kind in ("ls", "lo"):
                        eq, _ = oracle.simulate(w["price"], reb, oracle.quintile_weights(R, kind), st.FEE)
                        s = pd.Series(eq, index=w["dates"]).dropna()
                        sharpe = st.stats(s, [], 1.0, periods=365, freq="D")["sharpe"]
                        self.assertAlmostEqual(ctl[kind][k], sharpe, delta=1e-9)

    def test_random_control_is_the_same_in_workers(self):
        long = self.panels[9]
        liquid, _ = liquid_flags(long)
        reb = st.rebalances(st.portfolios(long, st.FEE)[("ew", None)][2])
        serial = st.random_control(long, liquid, reb, st.FEE, runs=4, workers=1)
        forked = st.random_control(long, liquid, reb, st.FEE, runs=4, workers=2)
        for kind in ("ls", "lo"):
            np.testing.assert_array_equal(serial[kind], forked[kind])

    def test_rules(self):
        lo = st.momentum_portfolio("lo", 7, st.FEE, **st.DEFAULTS.params)
        self.assertEqual((lo.fills, lo.cost_basis, lo.absent, lo.cash_buffer), ("tradingview", "solve", "hold", 0.01))
        self.assertTrue(st.DEFAULTS.delist)
        pub = st.momentum_portfolio("ls", 7, st.FEE, **st.PUBLISHED.params)
        self.assertEqual((pub.fills, pub.cost_basis, pub.absent, pub.cash_buffer, pub.long_only, pub.max_gross),
                         ("close", "pre_trade", "last_close", 0.0, False, 2.0))
        self.assertFalse(st.PUBLISHED.delist)
        # each switch is one default on top of the published rules, except that holding absent coins comes with
        # the delisting closes (alone it would never sell a delisted coin)
        for r in st.SWITCHES:
            changed = {k for k in st.PUBLISHED.params if r.params[k] != st.PUBLISHED.params[k]}
            if changed == {"absent"}:
                self.assertTrue(r.delist, r.name)
            else:
                self.assertEqual(len(changed) + (r.delist != st.PUBLISHED.delist), 1, r.name)

    def test_default_rules_section(self):
        long = rough_panel(4, gap=0.01)
        pub = st.portfolios(long, st.FEE)
        with contextlib.redirect_stdout(io.StringIO()) as text:
            runs = st.default_rules(long, pub)
        self.assertIn("C. WEIR'S DEFAULT RULES", text.getvalue())
        self.assertEqual(set(runs), set(pub))
        delist_closes = 0
        for key, r in runs.items():
            with self.subTest(key=key):
                d = r[st.DEFAULTS.name][2]
                self.assertTrue(np.all(np.isfinite(d.equity)))
                self.assertGreater(len(d.fills), 0)
                if key[0] != "ls":                  # a cash account never borrows (design 0015, §5.3)
                    self.assertTrue(np.all(d.bars["cash"] >= -1e-12 * d.bars["equity"]))
                closes = int((d.fills["reason"] == "delist").sum())
                if key[0] == "ew":                  # it holds every liquid coin, so some delist while held
                    self.assertGreater(closes, 0)
                delist_closes += closes
        self.assertGreater(delist_closes, 0)
        # the delisting switch alone books the same price earlier: tiny next to the published result
        lo = runs[("lo", 7)]
        e = lo["delisting closes"][0]["final"] / pub[("lo", 7)][0]["final"] - 1
        self.assertLess(abs(e), 0.01)


if __name__ == "__main__":
    unittest.main()
