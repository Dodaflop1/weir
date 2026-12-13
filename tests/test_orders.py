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

from weir import (Bool, Costs, Orders, Price, Ratio, Time, WeirError, contracts, ema, from_entry, lag,  # noqa: E402
                  limit, notional, percent_of_equity, risk, rolling_max, rolling_min, session_close, strategy, units,
                  weekday, where)
import weir  # noqa: E402
from weir.orders import Strategy  # noqa: E402

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]


# The case study's strategies, and the hand-written simulators they replaced
# (the oracles). Imported, not copied: those files are MPL-2.0.
sys.path.insert(0, os.path.join(HERE, "..", "case-studies", "tradingview-strategies"))
import reference_sims as ref  # noqa: E402
import strategies as st  # noqa: E402
from weir.research import random_entry_control  # noqa: E402


def assert_plain_stats(test, stats):
    """Every value of a stats() dict is a plain Python float or int (halves: a tuple of floats)."""
    for key, value in stats.items():
        if key == "halves":
            test.assertIs(type(value), tuple, key)
            test.assertEqual([type(v) for v in value], [float, float], key)
        elif key == "trades":
            test.assertIs(type(value), int, key)
        elif key == "ruined":   # the bar the account was ruined at (LUC-69): None when it never is
            test.assertIsNone(value, key)
        else:
            test.assertIs(type(value), float, key)
    test.assertNotIn("np.", repr(stats))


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
    # phase 5, drawn last so the earlier draws (and strategies) are unchanged: resting limit
    # entries, market-on-close exits and a break-even trigger (all need the "ignore" policy)
    extra = int(rng.integers(8)) if policy == "ignore" else 0
    use_limit, use_moc, use_be = bool(extra & 1), bool(extra & 2), bool(extra & 4)
    depth = float(rng.choice([0.0, 0.002, 0.006]))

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
        extra = {}
        if use_limit:  # below the close for a buy, above it for a sell
            extra["entry_type"] = limit(close * (1.0 - entry * depth))
        if use_moc:    # known before the close: this bar's open and the bar before
            extra["exit_on_close"] = (open > lag(high, 1)) | (lag(close, 1) < lag(s, 1) * 0.995)
        if use_be:
            extra["breakeven"] = from_entry(-0.004) if kind != 1 else rolling_min(low, fast)
        return Orders(entry=entry, exit=exit_, stop=stop, target=target, when_in_position=policy, frozen=frozen,
                      **extra)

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
                # market entries fill at the open (plus costs), limit entries at the open on a gap or
                # inside the bar; exits inside the bar, at the open on a gap, or at the close
                lims = b["entry_limit"].to_numpy()
                for r in t.itertuples():
                    if r.reason == "close":
                        self.assertLessEqual(r.entry_bar, r.exit_bar)
                    else:
                        self.assertLess(r.entry_bar, r.exit_bar)
                    j = r.entry_bar
                    lim = lims[j - 1]  # the limit working on the fill bar, placed on an earlier bar
                    if not math.isnan(lim):
                        self.assertIn(r.entry_price, (o[j] + r.side * adv, lim + r.side * adv))
                        raw_in = o[j] if r.entry_price == o[j] + r.side * adv else lim
                        self.assertTrue(l[j] <= raw_in <= h[j])
                        self.assertTrue(raw_in <= lim if r.side > 0 else raw_in >= lim)  # never worse than the limit
                    else:
                        self.assertEqual(r.entry_price, o[j] + r.side * adv)
                    raw = r.exit_price + r.side * adv
                    i = r.exit_bar
                    if r.reason in ("exit", "reverse"):
                        self.assertEqual(raw, o[i])
                    elif r.reason == "close":
                        self.assertEqual(raw, df["close"].to_numpy()[i])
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

    # --- phase 5: resting limit entries, market-on-close, break-even (TradingView's rules) ---
    def limit_strategy(self, **kw):
        @strategy(size=units(1), costs=Costs(slippage=kw.pop("slip", 0.0)))
        def s(open: Price, high: Price, low: Price, close: Price, sig: Ratio, lv: Price, moc: Bool) -> Orders:
            return Orders(entry=sig, entry_type=limit(lv), exit_on_close=lag(moc, 1), **kw)
        return s

    def lbars(self, rows):
        return pd.DataFrame(rows, columns=["open", "high", "low", "close", "sig", "lv", "moc"])

    def test_limit_buy_fills_at_the_limit_when_touched(self):
        df = self.lbars([[100, 101, 98, 100, 1, 99, 0],      # placed at this close; its own low is not used
                         [100, 100.5, 99.5, 100, 0, 0, 0],   # not reached
                         [99.5, 100, 98.5, 99, 0, 0, 0],     # touched: fills at 99
                         [99, 99, 99, 99, 0, 0, 0]])
        for engine in ENGINES:
            b = self.limit_strategy().backtest(df, engine=engine).bars
            self.assertEqual(list(b.entry_price.fillna(0)), [0, 0, 99.0, 0])
            self.assertEqual(list(b.entry_limit.fillna(0)), [99.0, 99.0, 0, 0])  # rests until it fills
            self.assertEqual(list(b.position), [0, 0, 1, 1])

    def test_limit_buy_gapping_through_fills_at_the_open(self):
        df = self.lbars([[100, 101, 99.5, 100, 1, 99, 0], [97, 98, 96, 97.5, 0, 0, 0]])
        for engine in ENGINES:
            self.assertEqual(self.limit_strategy(slip=0.5).backtest(df, engine=engine).bars.entry_price[1], 97.5)

    def test_limit_never_filled_and_replaced(self):
        nan = math.nan
        df = self.lbars([[100, 101, 99.5, 100, 1, 95, 0], [100, 101, 99, 100, 0, 0, 0],
                         [100, 101, 99, 100, 1, 98, 0],      # a new request replaces the resting order
                         [100, 101, 99, 100, 1, nan, 0],     # a NaN limit places nothing (98 keeps resting)
                         [100, 101, 99, 100, 0, 0, 0]])
        res = self.limit_strategy().backtest(df)
        self.assertEqual(len(res.trades), 0)
        self.assertIsNone(res.open_trade)
        self.assertEqual(list(res.bars.entry_limit), [95.0, 95.0, 98.0, 98.0, 98.0])
        self.assertEqual(list(res.bars.position), [0.0] * 5)

    def test_a_limit_placed_while_in_a_position_fills_only_once_flat(self):
        @strategy(size=units(1))
        def s(open: Price, high: Price, low: Price, close: Price, sig: Ratio, lv: Price, ex: Bool) -> Orders:
            return Orders(entry=sig, entry_type=limit(lv), exit=ex)

        df = pd.DataFrame([[100, 101, 99.5, 100, 1, 99, 0],
                           [99.5, 100, 98.5, 99, 1, 97, 0],     # fills at 99; a new limit at 97 is placed while long
                           [99, 99.5, 96.5, 97, 0, 0, 1],       # 97 is reached, but the position is open; exit asked
                           [97, 97.5, 96, 96.5, 0, 0, 0],       # market exit at the open; no entry on the exit bar
                           [97.5, 98, 96.5, 97, 0, 0, 0]],      # flat: the 97 limit fills
                          columns=["open", "high", "low", "close", "sig", "lv", "ex"])
        for engine in ENGINES:
            res = s.backtest(df, engine=engine)
            self.assertEqual(list(res.bars.position), [0, 1, 1, 0, 1])
            self.assertEqual(list(res.bars.entry_price.fillna(0)), [0, 99, 0, 0, 97])
            self.assertEqual((res.trades.exit_bar[0], res.trades.exit_price[0], res.trades.reason[0]), (3, 97, "exit"))
            live = s.live(engine=engine)
            live.update(*df.iloc[0])
            step = live.update(*df.iloc[1])
            self.assertEqual(step.intents, [{"type": "limit", "side": 1, "price": 97.0, "reason": "entry"}])
            self.assertEqual(live.update(*df.iloc[2]).intents,
                             [{"type": "limit", "side": 1, "price": 97.0, "reason": "entry"},
                              {"type": "market", "side": -1, "reason": "exit"}])

    def test_sell_limit(self):
        df = self.lbars([[100, 101, 99, 100, -1, 102, 0], [100.5, 102.5, 100, 101, 0, 0, 0],
                         [100, 100, 100, 100, -1, 102, 0], [103, 104, 102.5, 103, 0, 0, 0]])
        b = self.limit_strategy().backtest(df).bars
        self.assertEqual((b.entry_price[1], b.position[1]), (102.0, -1.0))
        df.loc[1, ["open", "high"]] = [102.5, 103]  # opens above the sell limit: fills at the open
        self.assertEqual(self.limit_strategy().backtest(df).bars.entry_price[1], 102.5)

    def test_market_on_close_fills_at_the_close_of_its_bar(self):
        df = self.lbars([[100, 101, 99, 100, 1, 101, 0], [100, 101, 99, 100.5, 0, 0, 1],
                         [101, 102, 100, 101, 0, 0, 0],      # moc decided for this bar (lagged) -> exit at 101 - slip
                         [102, 103, 101, 102, 0, 0, 0]])
        for engine in ENGINES:
            res = self.limit_strategy(slip=0.25).backtest(df, engine=engine)
            t = res.trades
            self.assertEqual((t.entry_bar[0], t.exit_bar[0], t.exit_price[0], t.reason[0]), (1, 2, 100.75, "close"))
            self.assertEqual(t.pnl[0], 100.75 - 100.25)
            self.assertEqual(res.bars.equity[2], 10_000 + 0.5)  # flat at the close: equity is cash
            self.assertEqual(res.bars.position[2], 0.0)

    def test_market_on_close_on_the_fill_bar_is_a_round_trip(self):
        df = self.lbars([[100, 101, 99, 100, 1, 99, 1], [100, 101, 98, 100.5, 0, 0, 0],   # fills at 99, out at 100.5
                         [100, 101, 99, 100, 0, 0, 0]])
        for engine in ENGINES:
            s = self.limit_strategy()
            t = s.backtest(df, engine=engine).trades
            self.assertEqual(list(t[["entry_bar", "exit_bar", "side"]].iloc[0]), [1, 1, 1])
            self.assertEqual((t.entry_price[0], t.exit_price[0], t.pnl[0]), (99.0, 100.5, 1.5))
            live = s.live(engine=engine)
            live.update(*df.iloc[0])
            step = live.update(*df.iloc[1])
            self.assertEqual([f["kind"] for f in step.expected_fills], ["entry", "close"])  # in that order
            self.assertEqual(step.on_close, [{"type": "market_on_close", "reason": "close"}])

    def test_live_intents_for_a_resting_limit(self):
        live = self.limit_strategy().live()
        a = live.update(100, 101, 99.5, 100, 1, 99, 0)
        self.assertEqual(a.intents, [{"type": "limit", "side": 1, "price": 99.0, "reason": "entry"}])
        b = live.update(100, 101, 99.5, 100, 0, 0, 0)
        self.assertEqual(b.intents, a.intents)       # still resting
        self.assertEqual(b.expected_fills, [])
        c = live.update(99.5, 100, 98, 99, 0, 0, 0)
        self.assertEqual(c.expected_fills, [{"kind": "entry", "price": 99.0, "qty": 1.0}])
        self.assertEqual(c.intents, [])

    def test_breakeven_moves_the_target_to_the_entry_price(self):
        @strategy(size=units(1))
        def s(open: Price, high: Price, low: Price, close: Price, sig: Ratio) -> Orders:
            return Orders(entry=sig, target=from_entry(0.01), breakeven=from_entry(-0.005))

        df = self.bars([[100, 100, 100, 100, 1], [100, 100.5, 99.6, 100, 0],   # fill 100: target 101
                        [100, 100.4, 99.5, 99.7, 0],                           # low == 99.5: not beyond, no change
                        [99.7, 99.8, 99.4, 99.6, 0],                           # beyond: the target drops to 100
                        [99.8, 100.2, 99.7, 100.1, 0]])                        # exits at 100
        for engine in ENGINES:
            res = s.backtest(df, engine=engine)
            self.assertEqual(list(res.bars.target.fillna(0)), [0, 101.0, 101.0, 100.0, 0])
            self.assertEqual((res.trades.exit_bar[0], res.trades.exit_price[0], res.trades.reason[0]),
                             (4, 100.0, "target"))

    def test_stats(self):
        res = ewo_strategy(0.0).backtest(ohlc(seed=1))
        old = st.stats(*st.run_ewo(ohlc(seed=1)))
        new = res.stats()
        self.assertAlmostEqual(new["sharpe"], old["sharpe"], places=12)
        self.assertAlmostEqual(new["max_drawdown_pct"], old["dd"], places=12)
        self.assertEqual(new["trades"], old["n"])
        self.assertAlmostEqual(new["profit_factor"], old["pf"], places=12)

    def test_stats_are_plain_python_numbers(self):
        # numpy 2 prints numpy scalars as np.float64(...), so stats() returns plain floats and ints.
        df = ohlc(T=2_000, seed=1)
        dated = df.set_index(pd.date_range("2020-01-01", periods=len(df), freq="h"))
        quiet = ewo_strategy(0.0).backtest(df.iloc[:3])            # too short to trade: nan and inf values
        for engine in ENGINES:
            for name, res in [("bars", ewo_strategy(0.0).backtest(df, engine=engine)),
                              ("dated", ewo_strategy(0.0).backtest(dated, engine=engine)), ("no trades", quiet)]:
                with self.subTest(engine=engine, data=name):
                    assert_plain_stats(self, res.stats())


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

    def test_phase5_errors(self):
        def moc_reads_the_close(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close > open, exit_on_close=close > lag(close, 1))

        def moc_reads_another_input(open: Price, high: Price, low: Price, close: Price, x: Ratio) -> Orders:
            return Orders(entry=close > open, exit_on_close=lag(x, 1) > x)

        def moc_ok(t: Time, open: Price, high: Price, low: Price, close: Price, x: Ratio) -> Orders:
            known = session_close(t, "16:00", "America/New_York", bar="1h") & (weekday(t, "America/New_York") == 4)
            return Orders(entry=close > open, exit_on_close=known | (open > lag(close, 1)) | (lag(x, 1) > 0.0))

        def limit_reverse(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close > open, entry_type=limit(close), when_in_position="reverse")

        def moc_reverse(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close > open, exit_on_close=lag(close, 1) > open, when_in_position="reverse")

        def limit_not_a_price(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close > open, entry_type=limit(close / open))

        def bad_entry_type(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close > open, entry_type="stop")

        def breakeven_not_a_level(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close > open, breakeven=close / open)

        self.assertEqual(self.codes(moc_reads_the_close), ["W0106"])
        self.assertEqual(self.codes(moc_reads_another_input), ["W0106"])
        self.assertEqual(self.codes(moc_ok), [])
        self.assertEqual(self.codes(moc_reverse), [])  # two exit slots per bar (design 0016)
        for fn in (limit_reverse, limit_not_a_price, bad_entry_type, breakeven_not_a_level):
            with self.subTest(fn.__name__):
                self.assertEqual(self.codes(fn), ["W0405"])

    def test_bool_entry(self):
        @strategy
        def s(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close > open, exit=close < open)

        for engine in ENGINES:
            self.assertGreater(len(s.backtest(ohlc(T=500), engine=engine).trades), 10)


def ny_hours(T, seed=0, start="2024-01-01", early_close=(), holidays=(), tick=0.01, scale=0.05):
    """OHLC on New York regular hours, hourly bars 09:30-15:30 (Yahoo's), with
    optional holidays and early closes (13:00, so the last bar is 12:30)."""
    idx = []
    for d in pd.bdate_range(start, periods=T // 7 + 2):
        s = d.strftime("%Y-%m-%d")
        if s not in holidays:
            idx += list(pd.date_range(f"{s} 09:30", f"{s} {'13:00' if s in early_close else '16:00'}", freq="1h",
                                      inclusive="left", tz="America/New_York"))
    df = ohlc(T=len(idx), seed=seed) * [scale, scale, scale, scale, 1.0]
    df = df.apply(lambda x: np.round(x / tick) * tick if x.name != "volume" else x)
    df.index = pd.DatetimeIndex(idx).tz_convert("UTC")
    return df.iloc[:T]


class Tasc(unittest.TestCase):
    """TASC One Percent A Week as a @strategy: the old loop's equity and trades."""

    def test_matches_the_old_loop(self):
        n, reasons = 0, set()
        for seed, slip, engine in [(d, sl, e) for d in (0, 1, 2) for sl in (0.0, 0.01) for e in ENGINES]:
            df = ny_hours(T=6000, seed=seed)
            res = st.tasc_strategy(slip=slip).backtest(df, engine=engine)
            eq, trades, capital = ref.run_tasc(df, slip=slip)
            with self.subTest(seed=seed, slip=slip, engine=engine):
                self.assertTrue(same(res.equity.to_numpy(), eq.to_numpy()), "equity curves differ")
                self.assertEqual(len(res.trades), len(trades))
                # the loop records cash - entry cash, the broker the P&L: equal up to rounding
                np.testing.assert_allclose(res.trades["pnl"], trades, rtol=0, atol=1e-9)
                self.assertEqual(res.capital, capital)
            n += len(trades)
            reasons |= set(res.trades.reason)
        self.assertGreater(n, 400)
        self.assertEqual(reasons, {"target", "close"})  # 1% targets, break-even targets, Friday closes

    def test_exercises_every_rule(self):
        n = dict(close=0, breakeven=0, target=0, round_trip=0, rested=0)
        for seed in range(6):
            df = ny_hours(T=6000, seed=seed)
            res = st.tasc_strategy().backtest(df)
            t, b = res.trades, res.bars
            ny = df.index.tz_convert("America/New_York")
            closes = t[t.reason == "close"].exit_bar
            self.assertTrue((ny[closes].dayofweek == 4).all() and (ny[closes].strftime("%H:%M") == "15:30").all())
            n["close"] += len(closes)
            n["breakeven"] += int(((t.reason == "target") & (t.exit_price == t.entry_price)).sum())
            n["target"] += int(((t.reason == "target") & (t.exit_price > t.entry_price)).sum())
            n["round_trip"] += int((t.entry_bar == t.exit_bar).sum())   # filled on Friday's last bar, out at its close
            n["rested"] += int((ny[t.entry_bar].dayofweek > 0).sum())   # the limit rested past Monday
        self.assertTrue(all(v > 0 for v in n.values()), n)
        self.assertGreater(min(n["close"], n["breakeven"], n["target"], n["rested"]), 100)

    def test_runner_is_the_built_in_layer(self):
        df = ny_hours(T=3000, seed=5)
        self.assertTrue(same(st.run_tasc(df)[0].to_numpy(), ref.run_tasc(df)[0].to_numpy()))

    def week(self, rows):
        """Hand-made hourly bars: (New York date, hour:minute, open, high, low, close)."""
        idx = pd.DatetimeIndex([pd.Timestamp(f"{d} {hm}", tz="America/New_York") for d, hm, *_ in rows])
        return pd.DataFrame([r[2:] for r in rows], columns=["open", "high", "low", "close"],
                            index=idx.tz_convert("UTC"))

    def test_early_close_friday_has_no_session_close(self):
        """The two documented differences from the loop, 1: on an early-close
        Friday the loop's "next row is a new day" exits at 12:30, knowing the
        session ends early. The clock-based close does not fire (no bar reaches
        16:00), so the position is held until a target fills."""
        flat = [99.5, 99.8, 99.2, 99.5]
        rows = [("2024-11-25", "09:30", 100, 100.2, 99.8, 100), ("2024-11-25", "10:30", 99.5, 99.6, 98.9, 99.2)]
        rows += [("2024-11-29", hm, *flat) for hm in ("09:30", "10:30", "11:30", "12:30")]   # closes at 13:00
        rows += [("2024-12-02", "09:30", *flat), ("2024-12-02", "10:30", 99.5, 100.5, 99.4, 100.2)]
        df = self.week(rows)
        for engine in ENGINES:
            t = st.tasc_strategy().backtest(df, engine=engine).trades
            self.assertEqual(list(t[["entry_bar", "exit_bar"]].iloc[0]), [1, 7])  # target 99.99, filled Monday
            self.assertEqual((t.entry_price[0], t.exit_price[0], t.reason[0]), (99.0, 99.99, "target"))
        old = ref.run_tasc(df)[0].to_numpy()
        self.assertEqual(old[5], 1_000 + 0.1 * 1_000 / 99.0 * (99.5 - 99.0))  # the loop is out at Friday 12:30
        self.assertTrue((old[5:] == old[5]).all())

    def test_a_limit_placed_while_in_a_position_waits_until_flat(self):
        """Last week's limit fills at Monday's first bar, and Monday's new limit
        is placed while long: it rests, and fills after the target closes the
        trade (TradingView keeps an entry order that pyramiding blocks)."""
        rows = [("2024-11-25", "09:30", 100, 100.2, 99.8, 100), ("2024-11-25", "10:30", 100, 100.4, 99.6, 100),
                ("2024-11-29", "15:30", 100, 100.4, 99.6, 100),
                ("2024-12-02", "09:30", 98.5, 99.0, 98.4, 98.8),     # last week's 99 limit fills at the open;
                ("2024-12-02", "10:30", 98.8, 99.6, 98.7, 99.5),     # target 98.5 * 1.01 reached: out
                ("2024-12-03", "09:30", 99.5, 99.6, 99.0, 99.4),
                ("2024-12-03", "10:30", 99.4, 99.7, 99.3, 99.6),
                ("2024-12-03", "11:30", 99.6, 99.6, 97.0, 97.5)]     # Monday's limit (98.5 * 0.99) fills
        df = self.week(rows)
        for engine in ENGINES:
            res = st.tasc_strategy().backtest(df, engine=engine)
            t = res.trades
            self.assertEqual((t.entry_bar[0], t.entry_price[0], t.exit_bar[0], t.reason[0]), (3, 98.5, 4, "target"))
            self.assertEqual((res.open_trade["entry_bar"], res.open_trade["entry_price"]), (7, 98.5 * 0.99))
            self.assertEqual(list(res.bars.entry_limit.notna()), [True, True, True, True, True, True, True, False])
            self.assertTrue(same(res.equity.to_numpy(), ref.run_tasc(df)[0].to_numpy()))

    def test_causal_in_prices_and_timestamps(self):
        """Replace everything after bar k, timestamps included (an early close,
        a missing bar, a new day): bars up to k are unchanged. The old loop's
        "last bar of the day" is not, which is why it is W0105 in Weir."""
        rng = np.random.default_rng(3)
        base_df = ny_hours(T=1500, seed=7)
        s = st.tasc_strategy(slip=0.01)
        base = s.backtest(base_df).bars.to_numpy()
        ny = base_df.index.tz_convert("America/New_York")
        held_friday = np.flatnonzero((ny.dayofweek == 4) & (ny.hour < 15) & (base[:, 0] != 0.0))[:15]
        self.assertGreater(len(held_friday), 5)
        changed_loop = 0
        for k in [*held_friday, *rng.integers(50, 1400, 15)]:
            k = int(k)
            other = ny_hours(T=1500, seed=int(rng.integers(1000)), start="2030-01-01")
            noisy = pd.concat([base_df.iloc[:k + 1], other[other.index > base_df.index[k] + pd.Timedelta("30min")]])
            noisy = noisy.iloc[:1500]
            with self.subTest(k=k):
                self.assertTrue(same(s.backtest(noisy).bars.to_numpy()[:k + 1], base[:k + 1]))
            loop_now, loop_before = ref.run_tasc(noisy, slip=0.01)[0], ref.run_tasc(base_df, slip=0.01)[0]
            changed_loop += not same(loop_now.to_numpy()[:k + 1], loop_before.to_numpy()[:k + 1])
        self.assertGreaterEqual(changed_loop, len(held_friday))  # the loop exits a held Friday position early


# --- random programs as rules, and the Rust engine ------------------------------------
def program_strategy(seed):
    """Entries, exits and levels from the random program generator of
    test_guarantees (arbitrary expressions, scans, NaNs and infinities)."""
    from test_guarantees import gen_num

    pick = np.random.default_rng(seed)
    size = [units(2), notional(3_000), percent_of_equity(50), risk(20.0), contracts(3, point_value=12.5)][pick.integers(5)]
    policy, frozen = ["ignore", "reverse"][pick.integers(2)], bool(pick.integers(2))
    relative = bool(pick.integers(2))
    extra = int(pick.integers(8)) if policy == "ignore" else 0  # limit entries, market-on-close, break-even

    def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
        rng = random.Random(seed)
        leaves = [close / open - 1.0, (high - low) / close, close / lag(close, 1) - 1.0]
        r, e = gen_num(rng, leaves, rng.randint(2, 5)), gen_num(rng, leaves, rng.randint(2, 4))
        width = abs(e) * 0.01 + 0.002
        stop = from_entry(-width) if relative else close * (1.0 - width)
        target = close * (1.0 + 0.002 + abs(gen_num(rng, leaves, 2)) * 0.01)  # NaN independently of the stop
        entry = where(r > 0.0, 1.0, where(r < 0.0, -1.0, 0.0))
        more = {}
        if extra & 1:
            more["entry_type"] = limit(close * (1.0 - entry * width * 0.5))
        if extra & 2:  # from earlier bars only, so it is known before the close
            more["exit_on_close"] = gen_num(rng, [lag(x, 1) for x in leaves], 2) > 0.0
        if extra & 4:
            more["breakeven"] = from_entry(-width * 0.5) if relative else close * (1.0 - width * 0.5)
        return Orders(entry=entry, exit=e > r, stop=stop, target=target, when_in_position=policy, frozen=frozen,
                      **more)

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
        self.assertEqual(self.ir(good).n_out, 15)
        line = next(x for x in good.splitlines() if x.startswith("broker "))
        toks = line.split()
        n_params_at = 2 + int(toks[1])
        bad_mode = toks.copy()
        bad_mode[n_params_at + 1] = "7"  # policy
        limit_reverse = toks.copy()
        limit_reverse[n_params_at + 1], limit_reverse[n_params_at + 13] = "1", "1"  # reverse with limit entries
        moc_reverse = toks.copy()
        moc_reverse[n_params_at + 1], moc_reverse[n_params_at + 15] = "1", "1"  # reverse with market-on-close
        bad_be = toks.copy()
        bad_be[n_params_at + 14] = "3"  # break-even mode
        variants = {
            "missing arg": " ".join(["broker", "10", *toks[2:12], *toks[13:]]),
            "limit with reverse": " ".join(limit_reverse),
            "market-on-close with reverse": " ".join(moc_reverse),
            "bad break-even mode": " ".join(bad_be),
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
def tv_polyline(o, h, l, c):
    """TradingView's path inside a bar, written from its rules with no code of the broker's: O -> H -> L -> C
    when the open is strictly nearer the high, else O -> L -> H -> C (pass tick counts to compare in ticks)."""
    return [o, h, l, c] if (h - o) < (o - l) else [o, l, h, c]


def naive_replay(df, steps, adv):
    """Execute each bar's live intents on the next bar, written straight from
    TradingView's rules and sharing no code with the broker. The price path
    inside a bar is O -> H -> L -> C when the open is nearer the high, else
    O -> L -> H -> C; a resting order fills at the first point of the path
    that reaches it (the open itself on a gap). A bar's market-on-close order
    (``step.on_close``) flattens the position at its close."""
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    working, side, cur, trades = [], 0, None, []

    def close(t, px, why):
        nonlocal side, cur
        trades.append((*cur, t, px - side * adv, why))
        side, cur = 0, None

    def reached(x, at):  # a sell stop or buy limit is reached from above, the others from below
        sells_low = (x["type"] == "stop") == (x["side"] < 0)
        return at <= x["price"] if sells_low else at >= x["price"]

    def first_hit(path, orders):
        hit = next(((path[0], x) for x in orders if reached(x, path[0])), None)
        for a, b in zip(path, path[1:]):
            if hit:
                break
            crossing = [(abs(x["price"] - a), x) for x in orders if min(a, b) <= x["price"] <= max(a, b) and reached(x, b)]
            if crossing:
                x = min(crossing, key=lambda d: d[0])[1]
                hit = (x["price"], x)
        return hit

    for t in range(len(o)):
        if np.isnan([o[t], h[t], l[t], c[t]]).any():
            continue  # no trading on a bar without prices; orders stay working
        path = tv_polyline(o[t], h[t], l[t], c[t])
        market = [x for x in working if x["type"] == "market"]
        if market and market[0]["reason"] == "entry":
            if side:
                close(t, o[t], "reverse")
            side = market[0]["side"]
            cur = (t, side, o[t] + side * adv)
        elif market:
            close(t, o[t], "exit")
        elif working and not side:  # a resting limit entry fills only while flat
            hit = first_hit(path, [x for x in working if x["reason"] == "entry"])
            if hit:
                side = hit[1]["side"]
                cur = (t, side, hit[0] + side * adv)
        elif working and side:
            hit = first_hit(path, [x for x in working if x["reason"] != "entry"])
            if hit:
                close(t, hit[0], hit[1]["reason"])
        if steps[t].on_close and side:
            close(t, c[t], "close")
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
