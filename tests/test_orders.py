"""The order layer (#14): parity with the case-study simulators, backtest ==
live, causality, Rust == Python, replay of live intents through an
independent matcher, and accounting invariants on random strategies and data."""

import math
import os
import random
import sys
import unittest

import numpy as np
import pandas as pd

os.environ["NO_COLOR"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

from weir import (Costs, Orders, Price, Ratio, WeirError, contracts, ema, from_entry, lag,  # noqa: E402
                  notional, percent_of_equity, risk, rolling_max, rolling_min, strategy, units, where)
import weir  # noqa: E402
from weir.orders import Strategy  # noqa: E402

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]


# The case study's strategies, and the hand-written simulators they replaced
# (the oracles). Imported, not copied: those files are MPL-2.0.
sys.path.insert(0, os.path.join(HERE, "..", "case-studies", "tradingview-strategies"))
import reference_sims as ref  # noqa: E402
import strategies as st  # noqa: E402
from weir.research import random_entry_control  # noqa: E402


def same(a, b) -> bool:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and bool(np.all((np.isnan(a) & np.isnan(b)) | (a.view(np.int64) == b.view(np.int64))))


def ohlc(T=20_000, seed=0, nan_rate=0.0, tick=None):
    """Random OHLCV that is internally consistent (low <= open, close <= high),
    with occasional gaps between one close and the next open."""
    rng = np.random.default_rng(seed)
    ret = rng.normal(0, 0.004, T) + 0.002 * np.sin(np.arange(T) / 300.0) * rng.normal(0, 1, T).clip(-1, 1)
    close = 1000.0 * np.exp(np.cumsum(ret))
    gap = np.where(rng.random(T) < 0.03, rng.normal(0, 0.006, T), 0.0)
    open_ = np.r_[close[0], close[:-1]] * np.exp(gap)
    wick = np.abs(rng.normal(0, 0.002, (2, T)))
    high = np.maximum(open_, close) * np.exp(wick[0])
    low = np.minimum(open_, close) * np.exp(-wick[1])
    vol = rng.lognormal(10, 0.5, T)
    if tick:
        open_, high, low, close = (np.round(x / tick) * tick for x in (open_, high, low, close))
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol},
                      index=pd.date_range("2024-01-01", periods=T, freq="15min", tz="UTC"))
    if nan_rate:
        df.loc[rng.random(T) < nan_rate, ["open", "high", "low", "close"]] = np.nan
    return df


def ewo_strategy(slip):
    return st.ewo_strategy(slip=slip)


momentum, momentum_control = st.momentum_strategy()


class CaseStudyParity(unittest.TestCase):
    """Same trades and the same equity curve as the case study's simulators."""

    def check(self, res, old, pnl_exact):
        eq, trades, capital = old
        self.assertTrue(same(res.equity.to_numpy(), eq.to_numpy()), "equity curves differ")
        self.assertEqual(len(res.trades), len(trades))
        if pnl_exact:
            self.assertTrue(same(res.trades["pnl"], trades))
        else:  # the old simulator nets commissions in a different order; see the test's docstring
            np.testing.assert_allclose(res.trades["pnl"], trades, rtol=0, atol=1e-8)
        self.assertEqual(res.capital, capital)

    def test_ewo(self):
        for slip, seed, engine in [(s, d, e) for s in (0.0, 0.5) for d in (1, 2) for e in ENGINES]:
            df = ohlc(seed=seed)
            res = ewo_strategy(slip).backtest(df, engine=engine)
            with self.subTest(slip=slip, seed=seed, engine=engine):
                self.assertGreater(len(res.trades), 20)
                self.assertEqual(set(res.trades["reason"]), {"reverse"})
                self.check(res, ref.run_ewo(df, slip=slip), pnl_exact=True)

    def test_momentum(self):
        """Trade P&L: the old loop records ``cash - entry_cash - commission``,
        the broker ``pnl - entry_commission``; equal up to rounding."""
        n_trades = 0
        for seed, engine in [(d, e) for d in (3, 4, 5) for e in ENGINES]:
            df = ohlc(T=30_000, seed=seed, tick=0.25)
            res = momentum.backtest(df, engine=engine)
            with self.subTest(seed=seed, engine=engine):
                self.check(res, ref.run_momentum(df), pnl_exact=False)
                self.assertTrue(set(res.trades["reason"]) <= {"stop", "target"})
                n_trades += len(res.trades)
        self.assertGreater(n_trades, 20)

    def test_momentum_random_entry_control(self):
        """The case study's control: random entries with random stop distances."""
        df = ohlc(T=20_000, seed=6, tick=0.25)
        rng = np.random.default_rng(0)
        for engine in ENGINES:
            fake, stops = np.zeros(len(df)), np.full(len(df), np.nan)
            pick = rng.choice(np.arange(300, len(df) - 1), size=60, replace=False)
            fake[pick] = 1.0
            stops[pick] = df["close"].to_numpy()[pick] - rng.uniform(2, 20, size=60)
            res = momentum_control.backtest(df, setup=fake, stop=stops, engine=engine)
            with self.subTest(engine=engine):
                self.assertGreater(len(res.trades), 30)
                self.check(res, ref.run_momentum(df, override=(fake, stops)), pnl_exact=False)

    def test_atr_trend(self):
        """Stops and targets relative to the fill, re-read every bar while both
        are known, sized at 10% of equity, with percentage commission."""
        n_trades = 0
        for seed, kw, engine in [(d, k, e) for d in (0, 1, 2) for k in ({}, {"slip": 0.0, "comm": 0.0})
                                 for e in ENGINES]:
            df = ohlc(T=30_000, seed=seed)
            tp, sl = st.trend_targets(df)
            res = st.atr_trend_strategy(**kw).backtest(df, tp_pct=tp, sl_pct=sl, engine=engine)
            with self.subTest(seed=seed, costs=kw, engine=engine):
                self.check(res, ref.run_atr_trend(df, **kw), pnl_exact=False)
                self.assertEqual(set(res.trades["reason"]), {"stop", "target"})
                n_trades += len(res.trades)
        self.assertGreater(n_trades, 500)

    def test_ut_bot(self):
        """Reversals at 100% (or 40%) of equity, percentage commission and
        slippage; the oracle's signal is the Pine transcription, not the port."""
        n_trades = 0
        for seed, kw, engine in [(d, k, e) for d in (0, 1, 2)
                                 for k in ({}, {"slip": 0.5, "comm": 0.0004}, {"pct": 40.0, "comm": 0.001})
                                 for e in ENGINES]:
            df = ohlc(T=20_000, seed=seed)
            res = st.ut_bot_strategy(**kw).backtest(df, engine=engine)
            with self.subTest(seed=seed, costs=kw, engine=engine):
                self.check(res, ref.run_ut_bot(df, **kw), pnl_exact=True)
                self.assertEqual(set(res.trades["reason"]), {"reverse"})
                side = res.trades["side"].to_numpy()
                self.assertTrue((side[1:] == -side[:-1]).all())  # every trade reverses the last
                self.assertIsNotNone(res.open_trade)              # always in the market after the first signal
                n_trades += len(res.trades)
        self.assertGreater(n_trades, 1000)

    def test_case_study_runners_are_the_built_in_layer(self):
        df = ohlc(T=5_000, seed=9, tick=0.25)
        for new, old in [(st.run_ewo, ref.run_ewo), (st.run_momentum, ref.run_momentum),
                         (st.run_atr_trend, ref.run_atr_trend), (st.run_ut_bot, ref.run_ut_bot)]:
            with self.subTest(new.__name__):
                self.assertTrue(same(new(df)[0].to_numpy(), old(df)[0].to_numpy()))


class RandomEntryControl(unittest.TestCase):
    def test_own_entries_reproduce_the_strategy(self):
        df = ohlc(T=5_000, seed=12)
        for s in (ewo_strategy(0.5), momentum, st.ut_bot_strategy(slip=0.5, comm=0.0004), random_strategy(3)):
            res = s.backtest(df)
            entry = np.zeros(len(df))
            filled = np.flatnonzero(res.bars["entry_price"].notna().to_numpy())
            entry[filled - 1] = np.sign(res.bars["position"].to_numpy()[filled])  # signals, a bar before the fills
            probe = s.with_entries().backtest(df, _entry=entry)
            with self.subTest(s.name):  # (orders the broker refused to size, e.g. risk() with no stop yet, differ)
                self.assertTrue(same(probe.equity.to_numpy(), res.equity.to_numpy()))
                self.assertTrue(probe.trades.equals(res.trades))
                self.assertEqual(len(s.with_entries().backtest(df, _entry=np.zeros(len(df))).trades), 0)

    def test_timing_with_an_edge_beats_random_timing(self):
        """Entries that know the next 10 bars (fed in as data) must beat nearly all
        random entries; entries from a coin flip should not."""
        df = ohlc(T=6_000, seed=13)
        c = df["close"].to_numpy()
        ahead = np.r_[np.sign(c[10:] - c[:-10]), np.zeros(10)]
        every_20 = np.where(np.arange(len(c)) % 20 == 0, ahead, 0.0)
        coin = np.where(np.arange(len(c)) % 20 == 0, np.random.default_rng(1).choice([-1.0, 1.0], len(c)), 0.0)

        @strategy(size=notional(10_000), capital=10_000)
        def s(open: Price, high: Price, low: Price, close: Price, sig: Ratio) -> Orders:
            return Orders(entry=sig, exit=lag(sig, 1) == lag(sig, 1), stop=from_entry(-0.05))

        good = random_entry_control(s, df, sig=every_20, runs=60, seed=2)
        self.assertGreaterEqual(good["percentile"], 95)
        self.assertEqual(good["entries"], int(s.backtest(df, sig=every_20).bars["entry_price"].notna().sum()))
        noise = random_entry_control(s, df, sig=coin, runs=60, seed=2)
        self.assertLess(noise["percentile"], 95)
        self.assertEqual(len(noise["runs"]), 60)
        again = random_entry_control(s, df, sig=coin, runs=60, seed=2)
        self.assertTrue(same(again["runs"], noise["runs"]))


# --- random strategies --------------------------------------------------------------
def random_strategy(seed):
    rng = np.random.default_rng(seed)
    fast, slow = int(rng.integers(2, 10)), int(rng.integers(10, 40))
    policy = ["ignore", "reverse"][rng.integers(2)]
    frozen = bool(rng.integers(2))
    kind = rng.integers(4)  # stop/target: none, absolute, relative, mixed
    size = [units(3), contracts(2, point_value=5.0), notional(5_000), percent_of_equity(20), risk(50.0)][rng.integers(5)]
    if size.mode == 3.0 and kind == 0:
        kind = 1
    costs = Costs(commission_pct=float(rng.choice([0.0, 0.05])), commission_per_unit=float(rng.choice([0.0, 0.1])),
                  commission_per_order=float(rng.choice([0.0, 1.0])), slippage=float(rng.choice([0.0, 0.2])),
                  half_spread=float(rng.choice([0.0, 0.05])))
    use_exit = bool(rng.integers(2))

    def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
        f, s = ema(close, fast), ema(close, slow)
        entry = where((f > s) & (lag(f, 1) <= lag(s, 1)), 1.0, where((f < s) & (lag(f, 1) >= lag(s, 1)), -1.0, 0.0))
        stop = target = None
        if kind == 1:
            stop, target = rolling_min(low, slow), rolling_max(high, slow) * 1.01
        elif kind == 2:
            stop, target = from_entry(-0.01), from_entry(0.015)
        elif kind == 3:
            stop, target = from_entry(-0.008), None
        exit_ = (abs(close - f) / close > 0.01) if use_exit else None
        return Orders(entry=entry, exit=exit_, stop=stop, target=target, when_in_position=policy, frozen=frozen)

    return Strategy(rules, f"random{seed}", size=size, costs=costs, capital=100_000.0)


class Properties(unittest.TestCase):
    SEEDS = range(24)

    def test_backtest_equals_live(self):
        for seed, engine in [(d, e) for d in self.SEEDS for e in ENGINES]:
            s = random_strategy(seed)
            df = ohlc(T=1500, seed=100 + seed, nan_rate=0.01 * (seed % 3))
            res = s.backtest(df, engine=engine)
            live = s.live(engine=engine)
            steps = [live.update(*row) for row in df[["open", "high", "low", "close"]].to_numpy()]
            with self.subTest(seed=seed, engine=engine):
                self.assertTrue(same(pd.DataFrame([x.values for x in steps]).to_numpy(), res.bars.to_numpy()))
                warm = s.live(engine=engine).warmup(df)
                self.assertTrue(same(warm.bars.to_numpy(), res.bars.to_numpy()))
                self.assertTrue(warm.trades.equals(res.trades))

    def test_causality(self):
        rng = np.random.default_rng(7)
        for seed, engine in [(d, e) for d in self.SEEDS for e in ENGINES]:
            s = random_strategy(seed)
            df = ohlc(T=800, seed=200 + seed)
            base = s.backtest(df, engine=engine).bars.to_numpy()
            k = int(rng.integers(50, 750))
            noisy = df.copy()
            noisy.iloc[k + 1:, :4] = ohlc(T=800, seed=999 + seed).iloc[k + 1:, :4].to_numpy()
            other = s.backtest(noisy, engine=engine).bars.to_numpy()
            with self.subTest(seed=seed, k=k, engine=engine):
                self.assertTrue(same(base[:k + 1], other[:k + 1]))

    def test_accounting_and_fill_invariants(self):
        traded = 0
        for seed in self.SEEDS:
            s = random_strategy(seed)
            df = ohlc(T=3000, seed=300 + seed, nan_rate=0.005 * (seed % 2))
            res = s.backtest(df)
            b, t = res.bars, res.trades
            traded += len(t)
            c = s.costs
            adv = c.slippage + c.half_spread
            o, h, l = (df[k].to_numpy() for k in ("open", "high", "low"))
            with self.subTest(seed=seed):
                # cash = capital + closed trade P&L - the open trade's entry commission
                open_comm = 0.0
                if res.open_trade is not None:
                    q, px = res.open_trade["qty"], res.open_trade["entry_price"]
                    open_comm = ((q * s.size.point_value) * px) * (c.commission_pct / 100) + q * c.commission_per_unit \
                        + c.commission_per_order
                self.assertAlmostEqual(b["cash"].iloc[-1], s.capital + t["pnl"].sum() - open_comm, delta=1e-6)
                # entries fill at the open (plus costs); exits inside the bar, or at the open on a gap
                for r in t.itertuples():
                    self.assertLess(r.entry_bar, r.exit_bar)
                    self.assertEqual(r.entry_price, o[r.entry_bar] + r.side * adv)
                    raw = r.exit_price + r.side * adv
                    i = r.exit_bar
                    if r.reason in ("exit", "reverse"):
                        self.assertEqual(raw, o[i])
                    else:
                        self.assertTrue(l[i] - 1e-9 <= raw <= h[i] + 1e-9 or raw == o[i])
                # one position at a time, never opened on a skipped (NaN) bar
                self.assertTrue((t["entry_bar"].to_numpy()[1:] >= t["exit_bar"].to_numpy()[:-1]).all())
                self.assertFalse(np.isnan(o[t["entry_bar"].to_numpy()]).any())
        self.assertGreater(traded, 200)

    def test_brackets_are_not_active_on_the_fill_bar(self):
        df = ohlc(T=4000, seed=11)
        s = random_strategy(5)
        for r in s.backtest(df).trades.itertuples():
            if r.reason in ("stop", "target"):
                self.assertGreater(r.exit_bar, r.entry_bar)


class Hand(unittest.TestCase):
    """Small cases worked out by hand."""

    def bars(self, rows):
        return pd.DataFrame(rows, columns=["open", "high", "low", "close", "sig"])

    def test_gap_through_the_stop_fills_at_the_open_and_both_touched_goes_nearer_extreme_first(self):
        @strategy(size=units(1))
        def s(open: Price, high: Price, low: Price, close: Price, sig: Ratio) -> Orders:
            return Orders(entry=sig, stop=close - 5.0, target=close + 5.0, frozen=True)

        df = self.bars([[100, 101, 99, 100, 1],     # signal: stop 95, target 105
                        [100, 102, 98, 101, 0],     # fill at 100
                        [90, 91, 89, 90, 0]])       # gap below 95: stop fills at 90
        t = s.backtest(df).trades
        self.assertEqual((t.entry_price[0], t.exit_price[0], t.reason[0]), (100.0, 90.0, "stop"))
        df = self.bars([[100, 101, 99, 100, 1],
                        [100, 102, 98, 101, 0],
                        [96, 106, 94, 100, 0]])     # touches both; open nearer the low -> stop first
        t = s.backtest(df).trades
        self.assertEqual((t.exit_price[0], t.reason[0]), (95.0, "stop"))
        df.iloc[2] = [104, 106, 94, 100, 0]         # open nearer the high -> target first
        self.assertEqual(s.backtest(df).trades.reason[0], "target")

    def test_reverse_and_ignore(self):
        def make(policy):
            @strategy(size=units(2), costs=Costs(commission_per_order=1.0))
            def s(open: Price, high: Price, low: Price, close: Price, sig: Ratio) -> Orders:
                return Orders(entry=sig, when_in_position=policy)
            return s

        df = self.bars([[10, 10, 10, 10, 1], [11, 11, 11, 11, -1], [12, 12, 12, 12, 0], [13, 13, 13, 13, 0]])
        rev = make("reverse").backtest(df)
        self.assertEqual(list(rev.bars.position), [0.0, 2.0, -2.0, -2.0])
        self.assertEqual(rev.trades.pnl[0], 2.0 * (12 - 11) - 1.0 - 1.0)  # both commissions
        self.assertEqual(rev.bars.equity.iloc[-1], 10_000 + 2.0 - 2.0 - 1.0 + (-2.0) * (13 - 12))
        ign = make("ignore").backtest(df)
        self.assertEqual(list(ign.bars.position), [0.0, 2.0, 2.0, 2.0])
        self.assertEqual(len(ign.trades), 0)
        self.assertIsNotNone(ign.open_trade)

    def test_live_intents_and_expected_fills(self):
        @strategy(size=units(1))
        def s(open: Price, high: Price, low: Price, close: Price, sig: Ratio) -> Orders:
            return Orders(entry=sig, stop=from_entry(-0.1))

        live = s.live()
        a = live.update(100, 100, 100, 100, 1)
        self.assertEqual(a.intents, [{"type": "market", "side": 1, "reason": "entry"}])
        b = live.update(100, 101, 99, 100, 0)
        self.assertEqual(b.expected_fills, [{"kind": "entry", "price": 100.0, "qty": 1.0}])
        self.assertEqual(b.intents, [{"type": "stop", "side": -1, "price": 90.0, "qty": 1.0, "reason": "stop"}])
        c = live.update(95, 95, 85, 88, 0)
        self.assertEqual(c.expected_fills, [{"kind": "stop", "price": 90.0, "pnl": -10.0}])
        self.assertEqual(c.intents, [])

    def test_trailing_levels_and_a_nan_level_keeps_the_old_ones(self):
        @strategy(size=units(1))
        def s(open: Price, high: Price, low: Price, close: Price, sig: Ratio, lv: Price) -> Orders:
            return Orders(entry=sig, stop=lv, target=lv + 50.0)

        nan = math.nan
        df = pd.DataFrame([[100, 100, 100, 100, 1, 90], [100, 101, 99, 100, 0, 95], [100, 101, 99, 100, 0, nan],
                           [100, 101, 99, 100, 0, 97], [100, 101, 96, 100, 0, 98]],
                          columns=["open", "high", "low", "close", "sig", "lv"])
        b = s.backtest(df).bars
        self.assertEqual(list(b.stop[1:4]), [95.0, 95.0, 97.0])   # set at the fill bar's close, kept on NaN
        self.assertEqual(list(b.target[1:4]), [145.0, 145.0, 147.0])
        self.assertEqual(b.exit_price[4], 97.0)

    def test_nan_bars_are_skipped(self):
        @strategy(size=units(1))
        def s(open: Price, high: Price, low: Price, close: Price, sig: Ratio) -> Orders:
            return Orders(entry=sig)

        nan = math.nan
        df = self.bars([[10, 10, 10, 10, 1], [nan, nan, nan, nan, 0], [12, 12, 12, 12, 0]])
        b = s.backtest(df).bars
        self.assertTrue(math.isnan(b.equity[1]))
        self.assertEqual(b.entry_price[2], 12.0)  # the pending order waits for a real bar

    def test_stats(self):
        res = ewo_strategy(0.0).backtest(ohlc(seed=1))
        old = st.stats(*st.run_ewo(ohlc(seed=1)))
        new = res.stats()
        self.assertAlmostEqual(new["sharpe"], old["sharpe"], places=12)
        self.assertAlmostEqual(new["max_drawdown_pct"], old["dd"], places=12)
        self.assertEqual(new["trades"], old["n"])
        self.assertAlmostEqual(new["profit_factor"], old["pf"], places=12)


class Errors(unittest.TestCase):
    def codes(self, fn, **kw):
        try:
            Strategy(fn, **kw)
        except WeirError as e:
            return e.codes
        return []

    def test_bad_strategies(self):
        def no_ohlc(close: Price) -> Orders:
            return Orders(entry=close * 0.0)

        def not_orders(open: Price, high: Price, low: Price, close: Price):
            return close

        def stop_not_a_price(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close / open - 1.0, stop=close / open)

        def entry_a_price(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close)

        def exit_not_bool(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close / open, exit=close)

        def relative_price(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close / open, stop=from_entry(close))

        def bad_policy(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close / open, when_in_position="add")

        def lookahead(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=lag(close, -1) / close - 1.0)

        for fn in (no_ohlc, not_orders, stop_not_a_price, entry_a_price, exit_not_bool, relative_price, bad_policy):
            with self.subTest(fn.__name__):
                self.assertEqual(self.codes(fn), ["W0405"])
        self.assertEqual(self.codes(lookahead), ["W0101"])

        def no_stop(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close / open)

        self.assertEqual(self.codes(no_stop, size=risk(100)), ["W0405"])

    def test_bool_entry(self):
        @strategy
        def s(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close > open, exit=close < open)

        for engine in ENGINES:
            self.assertGreater(len(s.backtest(ohlc(T=500), engine=engine).trades), 10)


# --- random programs as rules, and the Rust engine ------------------------------------
def program_strategy(seed):
    """Entries, exits and levels from the random program generator of
    test_guarantees (arbitrary expressions, scans, NaNs and infinities)."""
    from test_guarantees import gen_num

    pick = np.random.default_rng(seed)
    size = [units(2), notional(3_000), percent_of_equity(50), risk(20.0), contracts(3, point_value=12.5)][pick.integers(5)]
    policy, frozen = ["ignore", "reverse"][pick.integers(2)], bool(pick.integers(2))
    relative = bool(pick.integers(2))

    def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
        rng = random.Random(seed)
        leaves = [close / open - 1.0, (high - low) / close, close / lag(close, 1) - 1.0]
        r, e = gen_num(rng, leaves, rng.randint(2, 5)), gen_num(rng, leaves, rng.randint(2, 4))
        width = abs(e) * 0.01 + 0.002
        stop = from_entry(-width) if relative else close * (1.0 - width)
        target = close * (1.0 + 0.002 + abs(gen_num(rng, leaves, 2)) * 0.01)  # NaN independently of the stop
        return Orders(entry=where(r > 0.0, 1.0, where(r < 0.0, -1.0, 0.0)), exit=e > r, stop=stop,
                      target=target, when_in_position=policy, frozen=frozen)

    return Strategy(rules, f"program{seed}", size=size, costs=Costs(commission_pct=0.02, slippage=0.1),
                    capital=50_000.0)


@unittest.skipUnless("rust" in ENGINES, "Rust engine not built")
class RustBroker(unittest.TestCase):
    def test_rust_matches_python_and_backtest_equals_live(self):
        strategies = [random_strategy(seed) for seed in range(24)] + [program_strategy(seed) for seed in range(60)]
        traded = 0
        for i, s in enumerate(strategies):
            # coarse ticks make ties (open midway between high and low) and both-touched bars common
            df = ohlc(T=700, seed=400 + i, nan_rate=0.01 * (i % 3), tick=[None, 0.5, 2.0][i % 3])
            py = s.backtest(df, engine="python").bars.to_numpy()
            rs = s.backtest(df, engine="rust").bars.to_numpy()
            live = s.live(engine="rust")
            rows = np.array([list(live.update(*r).values.values()) for r in df.iloc[:, :4].to_numpy()])
            with self.subTest(s.name):
                self.assertTrue(same(py, rs))
                self.assertTrue(same(rows, rs))
                self.assertTrue(same(s.live(engine="rust").warmup(df).bars.to_numpy(), rs))
            traded += int(np.sum(~np.isnan(rs[:, 4])))
        self.assertGreater(traded, 2000)

    def test_causality_of_random_programs(self):
        rng = np.random.default_rng(8)
        for seed in range(40):
            s = program_strategy(seed)
            df = ohlc(T=500, seed=600 + seed)
            k = int(rng.integers(20, 480))
            noisy = df.copy()
            noisy.iloc[k + 1:, :4] = ohlc(T=500, seed=700 + seed).iloc[k + 1:, :4].to_numpy()
            with self.subTest(seed=seed, k=k):
                self.assertTrue(same(s.backtest(df).bars.to_numpy()[:k + 1], s.backtest(noisy).bars.to_numpy()[:k + 1]))

    def ir(self, text):
        from weir import engine_rust

        class FakeIR:
            def to_text(self):
                return text

        return engine_rust.RustProgram(FakeIR())

    def test_malformed_broker_ir_is_rejected(self):
        good = momentum.ir.to_text()
        self.assertEqual(self.ir(good).n_out, 12)
        line = next(x for x in good.splitlines() if x.startswith("broker "))
        toks = line.split()
        n_params_at = 2 + int(toks[1])
        bad_mode = toks.copy()
        bad_mode[n_params_at + 1] = "7"  # policy
        variants = {
            "missing arg": " ".join(["broker", "7", *toks[2:9], *toks[10:]]),
            "missing param": " ".join(toks[:-1]).replace(f" {toks[n_params_at]} ", f" {int(toks[n_params_at]) - 1} ", 1),
            "bad policy": " ".join(bad_mode),
        }
        for what, repl in variants.items():
            with self.subTest(what), self.assertRaises(RuntimeError):
                self.ir(good.replace(line, repl))
        first_slot = next(x for x in good.splitlines() if x.startswith("slot "))
        with self.assertRaises(RuntimeError):
            self.ir(good.replace(first_slot + "\n", "", 1))


# --- replay: live intents through an independent matcher --------------------------------
def naive_replay(df, steps, adv):
    """Execute each bar's live intents on the next bar, written straight from
    TradingView's rules and sharing no code with the broker. The price path
    inside a bar is O -> H -> L -> C when the open is nearer the high, else
    O -> L -> H -> C; a resting order fills at the first point of the path
    that reaches it (the open itself on a gap)."""
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    working, side, cur, trades = [], 0, None, []

    def close(t, px, why):
        nonlocal side, cur
        trades.append((*cur, t, px - side * adv, why))
        side, cur = 0, None

    for t in range(len(o)):
        if np.isnan([o[t], h[t], l[t], c[t]]).any():
            continue  # no trading on a bar without prices; orders stay working
        market = [x for x in working if x["type"] == "market"]
        if market and market[0]["reason"] == "entry":
            if side:
                close(t, o[t], "reverse")
            side = market[0]["side"]
            cur = (t, side, o[t] + side * adv)
        elif market:
            close(t, o[t], "exit")
        elif working and side:
            path = [o[t], h[t], l[t], c[t]] if (h[t] - o[t]) < (o[t] - l[t]) else [o[t], l[t], h[t], c[t]]

            def reached(x, at):  # a sell stop or buy limit is reached from above, the others from below
                sells_low = (x["type"] == "stop") == (x["side"] < 0)
                return at <= x["price"] if sells_low else at >= x["price"]

            hit = next(((path[0], x["reason"]) for x in working if reached(x, path[0])), None)
            for a, b in zip(path, path[1:]):
                if hit:
                    break
                crossing = [(abs(x["price"] - a), x) for x in working
                            if min(a, b) <= x["price"] <= max(a, b) and reached(x, b)]
                if crossing:
                    x = min(crossing, key=lambda d: d[0])[1]
                    hit = (x["price"], x["reason"])
            if hit:
                close(t, *hit)
        working = steps[t].intents
    return trades


class Replay(unittest.TestCase):
    def test_live_intents_replay_the_backtest_trades(self):
        n = 0
        for seed, engine in [(d, e) for d in range(24) for e in ENGINES]:
            s = random_strategy(seed)
            if s.size.mode == 3.0:  # risk sizing can refuse an entry (zero distance); not modelled here
                continue
            df = ohlc(T=2000, seed=800 + seed, nan_rate=0.005 * (seed % 2))
            live = s.live(engine=engine)
            steps = [live.update(*r) for r in df.iloc[:, :4].to_numpy()]
            got = naive_replay(df, steps, s.costs.slippage + s.costs.half_spread)
            t = s.backtest(df, engine=engine).trades
            want = list(zip(t.entry_bar, t.side, t.entry_price, t.exit_bar, t.exit_price, t.reason))
            with self.subTest(seed=seed, engine=engine):
                self.assertEqual(got, want)
            n += len(want)
        self.assertGreater(n, 300)


if __name__ == "__main__":
    unittest.main()
