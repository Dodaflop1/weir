"""The fragility report (design 0026): ``weir.research.fragility``.

Checked here: the re-export (D1); ``Strategy._stressed`` (D3, D5): the rules
node for node, costs scaled by hand, whole ticks, the rules' own
``Orders(costs=)`` and cost series, and the scale carried through
``with_entries()``; dropped trades (D8, §3.4): the attribution identity, hand
cases (a reversal bar with a gap, ties, a trade open at the end), the
multiplicative and additive rebuilds, ruin, and panels with sleeves; shifts
(D7): the offset-0 rebuild against bars resampled by pandas, a hand-made
aggregation, W0924, ``prepare=``, ``aggregate=`` and the refusals; verdicts
(§3.5), with shift rows judged against ``shift_0``; the control (D13): the
baseline row equal to ``random_entry_control``, one draw of columns for every
row, and W0908; W0923 once, one W0910; each row equal to its program run
alone, the same with 1 and 2 workers and on both engines; and the synthetic
known answers (D17). The broker's side of the delay and the worst fill (phase
2) is in ``test_stressed_broker``.

Inputs are exact across platforms: seeded ``Generator.random`` draws turned
into prices with +, - and * only (no libm ``exp`` or ``log``).
"""

import math
import os
import subprocess
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

os.environ["NO_COLOR"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

import weir  # noqa: E402
from weir import (Bool, Capacity, Costs, Orders, Price, Ratio, Time, Volume, Weights, contracts, ema, lag,  # noqa: E402
                  notional, percent_of_equity, portfolio, rolling_mean, signal, strategy, units, where)
from weir import fragility as fr  # noqa: E402  (the module)
from weir.research import fragility, random_entry_control  # noqa: E402

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
STATS = ("sharpe", "sharpe_lo", "sharpe_hi", "trades", "return_pct", "max_drawdown_pct", "ruined")


def same(a, b) -> bool:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(((a == b) | (np.isnan(a) & np.isnan(b))).all())


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def caught(fn, *a, **k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn(*a, **k)
    return out, [str(x.message) for x in w]


def minutes(T, seed, drift=0.0, regime=None, start="2024-01-01", noise=0.001):
    """One-minute OHLCV: returns ``noise * (u - 0.5) + drift`` (the drift's sign flipping every ``regime``
    minutes), compounded with products only."""
    rng = np.random.default_rng(seed)
    u = rng.random(T)
    d = np.full(T, drift)
    if regime:
        d = d * np.where((np.arange(T) // regime) % 2 == 0, 1.0, -1.0)
    r = noise * (u - 0.5) + d
    c = 100.0 * np.cumprod(1.0 + r)
    o = np.r_[100.0, c[:-1]]
    idx = pd.date_range(start, periods=T, freq="1min")
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0002, "low": np.minimum(o, c) * 0.9998,
                       "close": c, "volume": rng.integers(1, 100, T).astype(float)}, index=idx)
    return df


def resample(m, rule="15min", offset=None):
    return m.resample(rule, label="left", closed="left", offset=offset).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()


def ema_cross(costs=None, size=None, name="cross"):
    @strategy(name=name, size=size or percent_of_equity(100), costs=costs or Costs(commission_pct=0.02,
                                                                                  slippage=0.005))
    def s(open: Price, high: Price, low: Price, close: Price) -> Orders:
        return Orders(entry=where(ema(close, 12) > ema(close, 48), 1.0, -1.0), when_in_position="reverse")
    return s


@strategy(name="cross", size=percent_of_equity(100), costs=Costs(commission_pct=0.02, slippage=0.005))
def cross(open: Price, high: Price, low: Price, close: Price) -> Orders:
    """ema_cross() at a module's top level: a worker started with spawn imports it."""
    return Orders(entry=where(ema(close, 12) > ema(close, 48), 1.0, -1.0), when_in_position="reverse")


def from_column(size=None, costs=None):
    """Entries and exits read from the data (hand cases)."""
    @strategy(size=size or units(1), costs=costs or Costs())
    def col(open: Price, high: Price, low: Price, close: Price, sig: Ratio, ex: Bool) -> Orders:
        return Orders(entry=sig, exit=ex, when_in_position="reverse")
    return col


def frame(o, c, sig, ex=None, start="2024-01-01"):
    o, c = np.asarray(o, dtype=float), np.asarray(c, dtype=float)
    n = len(o)
    return pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c,
                         "sig": np.asarray(sig, dtype=float),
                         "ex": np.zeros(n, dtype=bool) if ex is None else np.asarray(ex, dtype=bool)},
                        index=pd.date_range(start, periods=n, freq="D"))


# ----------------------------------------------------------------------------- the re-export (D1)
class ReExport(unittest.TestCase):
    def test_three_import_forms_from_a_fresh_interpreter(self):
        code = ("import sys; sys.path.insert(0, {p!r})\n"
                "from weir.research import fragility as a\n"
                "import weir.research as r\n"
                "import weir.research\n"
                "import weir.fragility, inspect\n"
                "assert a is r.fragility is weir.research.fragility is weir.fragility.fragility\n"
                "assert inspect.getmodule(a) is weir.fragility\n"
                "ns = {{}}\n"
                "exec('from weir.research import *', ns)\n"
                "assert ns['fragility'] is a\n").format(p=os.path.join(HERE, "..", "python"))
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)

    def test_research_py_does_not_define_it(self):
        """research.py stays byte for byte the same (the bull-flag shadow run hashes it; its own tests check the
        hash): the name lives in weir.fragility."""
        import weir.research
        self.assertEqual(weir.research.fragility.__module__, "weir.fragility")
        with open(weir.research.__file__, encoding="utf-8") as f:
            self.assertNotIn("fragility", f.read())


# ----------------------------------------------------------------------------- _stressed (D3, D5)
class Stressed(unittest.TestCase):
    def setUp(self):
        self.df = resample(minutes(4_000, 3, 0.00003, regime=900))

    def test_rules_node_for_node(self):
        for costs in (Costs(commission_pct=0.02, slippage=0.005), Costs(half_spread=0.01, commission_per_order=1.0),
                      Costs(slippage_pct=0.01)):
            s = ema_cross(costs)
            for k in (2, 3, 0.5):
                a, b = s.ir.to_text().splitlines(), s._stressed(costs_x=k).ir.to_text().splitlines()
                with self.subTest(costs=costs, k=k):
                    self.assertEqual(len(a), len(b))
                    diff = [(p, q) for p, q in zip(a, b) if p != q]
                    self.assertEqual(len(diff), 1)
                    self.assertTrue(diff[0][0].startswith("broker ") and diff[0][1].startswith("broker "))

    def test_times_one_is_the_strategy(self):
        s = ema_cross()
        self.assertEqual(s._stressed(costs_x=1).ir.to_text(), s.ir.to_text())
        for engine in ENGINES:
            a, b = s.backtest(self.df, engine=engine), s._stressed(costs_x=1).backtest(self.df, engine=engine)
            self.assertTrue(same(a.equity, b.equity))

    def test_scaled_by_hand(self):
        """Every field of Costs multiplied (the planted bug "slippage not scaled" fails here)."""
        c = Costs(commission_pct=0.015625, commission_per_unit=0.0009765625, commission_per_order=0.5,
                  slippage=0.00390625, half_spread=0.001953125, slippage_pct=0.0078125, half_spread_pct=0.00390625)
        hand = Costs(commission_pct=0.046875, commission_per_unit=0.0029296875, commission_per_order=1.5,
                     slippage=0.01171875, half_spread=0.005859375, slippage_pct=0.0234375,
                     half_spread_pct=0.01171875)
        s = ema_cross(c, size=units(10))
        self.assertEqual(s._stressed(costs_x=3).costs, hand)
        for engine in ENGINES:
            a = s._stressed(costs_x=3).backtest(self.df, engine=engine)
            b = ema_cross(hand, size=units(10)).backtest(self.df, engine=engine)
            with self.subTest(engine=engine):
                self.assertTrue(same(a.equity, b.equity))
                self.assertTrue(same(a.trades["pnl"], b.trades["pnl"]))

    def test_amounts_on_a_tick_grid(self):
        """Non-dyadic amounts scale exactly (0.07 * 3 is 0.21, not 0.21000000000000002, which is off a 0.01
        grid): the decorator's costs, the rules' own and roll costs go through the same product."""
        c = Costs(slippage=0.07, half_spread=0.05, commission_per_order=0.1, commission_per_unit=0.07,
                  commission_pct=0.07)
        self.assertEqual(c._scaled(3), Costs(slippage=0.21, half_spread=0.15, commission_per_order=0.3,
                                             commission_per_unit=0.21, commission_pct=0.21))
        self.assertEqual(c._scaled(2), Costs(slippage=0.14, half_spread=0.1, commission_per_order=0.2,
                                             commission_per_unit=0.14, commission_pct=0.14))
        df = self.df.copy()
        for col in ("open", "high", "low", "close"):
            df[col] = (df[col] * 100).round() / 100
        cost = Costs(slippage=0.07, half_spread=0.05, commission_per_order=0.1)

        @strategy(size=units(10), costs=cost)
        def ticked(open: Price(tick=0.01), high: Price(tick=0.01), low: Price(tick=0.01),
                   close: Price(tick=0.01)) -> Orders:
            return Orders(entry=where(ema(close, 12) > ema(close, 48), 1.0, -1.0), when_in_position="reverse")

        @strategy(size=units(10))
        def rules(open: Price(tick=0.01), high: Price(tick=0.01), low: Price(tick=0.01),
                  close: Price(tick=0.01)) -> Orders:
            return Orders(entry=where(ema(close, 12) > ema(close, 48), 1.0, -1.0), when_in_position="reverse",
                          costs=Costs(slippage=0.07, half_spread=0.05, commission_per_order=0.1))
        for s in (ticked, rules):
            rep, msgs = caught(fragility, s, df, periods=365, freq="D", drop_best=(), workers=1)
            with self.subTest(s.name):
                self.assertEqual(list(rep.table.loc[["costs_x2", "costs_x3"], "status"]), ["ran", "ran"])
                self.assertFalse([m for m in msgs if "W0405" in m])
                hand = Costs(slippage=0.21, half_spread=0.15, commission_per_order=0.3)
                if s is ticked:
                    self.assertEqual(rep.program("costs_x3").costs, hand)
                    self.assertTrue(same(rep.result("costs_x3").equity, quiet(
                        strategy(size=units(10), costs=hand)(ticked.fn).backtest, df).equity))

    def test_whole_ticks(self):
        c = Costs(slippage_ticks=1, half_spread_ticks=2, max_age=3)
        self.assertEqual(c._scaled(2), Costs(slippage_ticks=2, half_spread_ticks=4, max_age=3))
        self.assertIsInstance(c._scaled(3).slippage_ticks, int)
        with self.assertRaisesRegex(ValueError, "whole number of ticks"):
            c._scaled(1.5)
        with self.assertRaisesRegex(ValueError, "not below 100"):
            Costs(slippage_pct=40.0)._scaled(3)
        with self.assertRaisesRegex(ValueError, "finite number above 0"):
            ema_cross()._stressed(costs_x=0)

    def test_the_rules_own_costs(self):
        """Orders(costs=) (design 0039): constants rebuilt (the per-order fee too), a series through the broker's
        scale; the rule nodes are the baseline's either way."""
        def make(slip, fee, series):
            @strategy(size=units(10))
            def s(open: Price, high: Price, low: Price, close: Price) -> Orders:
                sl = rolling_mean(high - low, 5) * slip if series else slip
                return Orders(entry=where(ema(close, 12) > ema(close, 48), 1.0, -1.0), when_in_position="reverse",
                              costs=Costs(slippage=sl, commission_per_order=fee))
            return s
        for series, fee in ((False, 0.25), (True, 0.0)):
            base = make(0.125, fee, series)
            a, b = base._stressed(costs_x=2), make(0.25, 2 * fee, series)
            with self.subTest(series=series):
                diff = [p for p, q in zip(a.ir.to_text().splitlines(), base.ir.to_text().splitlines()) if p != q]
                self.assertEqual(len(diff), 1)
                self.assertTrue(diff[0].startswith("broker "))
                for engine in ENGINES:
                    ra, rb = quiet(a.backtest, self.df, engine=engine), quiet(b.backtest, self.df, engine=engine)
                    self.assertTrue(same(ra.equity, rb.equity))
                    self.assertFalse(same(ra.equity, quiet(base.backtest, self.df, engine=engine).equity))

    def test_roll_costs(self):
        """A futures strategy's roll_costs are scaled with its other costs (design 0026, section 12)."""
        import weir.futures as wf

        @strategy(futures=wf.Futures(wf.NQ, bar="1h"), size=contracts(1), costs=Costs(commission_per_unit=2.5),
                  roll_costs=Costs(commission_per_unit=1.25, slippage_ticks=1), roll_fill="spread")
        def fut(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close > open)
        s = fut._stressed(costs_x=2)
        self.assertEqual(s.costs, Costs(commission_per_unit=5.0))
        self.assertEqual(s.roll_costs, Costs(commission_per_unit=2.5, slippage_ticks=2))
        self.assertEqual(s.roll_fill, "spread")
        self.assertEqual(s.with_entries().roll_costs, s.roll_costs)

    def test_carried_through_with_entries(self):
        s = ema_cross()._stressed(costs_x=2)
        p = s.with_entries()
        self.assertEqual(p._cost_scale, 2.0)
        self.assertEqual(p.costs, s.costs)
        res = s.backtest(self.df)
        entry = np.zeros(len(self.df))
        filled = np.flatnonzero(res.bars["entry_price"].notna().to_numpy())
        entry[filled - 1] = np.sign(res.bars["position"].to_numpy()[filled])
        self.assertTrue(same(p.backtest(self.df, _entry=entry).equity, res.equity))


# ----------------------------------------------------------------------------- dropped trades (D8, §3.4)
class DropBest(unittest.TestCase):
    def hand(self):
        # long at the open of bar 1 (10), reversed at bar 3's gapped open (12.5: the long earns 0.5 there), the
        # short exits at bar 5's open (9.5). Long P&L 2.5, short 3.0.
        o = [10, 10, 11, 12.5, 11, 9.5]
        c = [10, 11, 12, 11, 10, 9.5]
        return frame(o, c, sig=[1, 0, -1, 0, 0, 0], ex=[0, 0, 0, 0, 1, 0])

    def test_hand_reversal_with_a_gap(self):
        df = self.hand()
        res = from_column().backtest(df)
        self.assertEqual(list(res.trades["pnl"]), [2.5, 3.0])
        parts = fr.attribute(res.equity.to_numpy(), res.capital, res.trades["entry_bar"], res.trades["exit_bar"],
                             res.trades["pnl"])
        self.assertEqual((parts[0][0], list(parts[0][1])), (1, [1.0, 1.0, 0.5]))
        self.assertEqual((parts[1][0], list(parts[1][1])), (3, [1.5, 1.0, 0.5]))
        e, st = fr.without_best(res, 1)
        cap = res.capital
        self.assertEqual(list(e), [cap, cap + 1, cap + 2, cap + 2.5, cap + 2.5, cap + 2.5])  # the short dropped
        self.assertEqual(st["trades"], 1)
        e, _ = fr.without_best(res, 2)
        self.assertEqual(list(e), [cap] * 6)

    def test_ties_drop_the_earlier_trade(self):
        self.assertEqual(list(fr.best([1.0, 3.0, 3.0, 2.0], 1)), [1])
        self.assertEqual(list(fr.best([1.0, 3.0, 3.0, 2.0], 2)), [1, 2])
        self.assertEqual(list(fr.best([5.0, -1.0], 1)), [0])  # the best, never the worst
        self.assertEqual(list(fr.best([1.0, 2.0], 5)), [0, 1])

    def test_open_trade_never_dropped(self):
        df = frame([10, 10, 11, 12, 13], [10, 11, 12, 13, 20], sig=[1, 0, -1, 0, 0])
        res = from_column().backtest(df)
        self.assertEqual(len(res.trades), 1)
        self.assertIsNotNone(res.open_trade)
        e, st = fr.without_best(res, 3)
        cap = res.capital
        # the long (10 -> 12) is dropped; the short opened at 12 is still open and keeps its marks
        self.assertEqual(list(e), [cap, cap, cap, cap - 1, cap - 8])
        self.assertEqual(st["trades"], 0)

    def test_attribution_identity(self):
        """Random entries, reversals and exits, the last trade closed: each trade's parts sum to its P&L, and every
        part plus the bars no trade holds sums to the final equity (the planted bug "a reversal bar given wholly
        to one trade" fails here and in the hand case)."""
        for seed in range(6):
            rng = np.random.default_rng(seed)
            T = 600
            o = 100.0 * np.cumprod(1.0 + 0.02 * (rng.random(T) - 0.5))
            c = o * (1.0 + 0.02 * (rng.random(T) - 0.5))
            sig = np.where(rng.random(T) < 0.08, np.where(rng.random(T) < 0.5, 1.0, -1.0), 0.0)
            ex = rng.random(T) < 0.03
            sig[-6:], ex[-6:] = 0.0, [True, False, False, False, False, False]
            df = frame(o, c, sig, ex)
            for size in (units(3), percent_of_equity(50)):
                res = from_column(size=size, costs=Costs(commission_per_order=0.5, slippage=0.01)).backtest(df)
                self.assertIsNone(res.open_trade)
                reasons = set(res.trades["reason"])
                parts = fr.attribute(res.equity.to_numpy(), res.capital, res.trades["entry_bar"],
                                     res.trades["exit_bar"], res.trades["pnl"])
                pnl = res.trades["pnl"].to_numpy()
                with self.subTest(seed=seed, size=size.mode):
                    self.assertGreater(len(pnl), 10)
                    self.assertTrue({"reverse", "exit"} <= reasons, reasons)
                    for (a, v), p in zip(parts, pnl):
                        self.assertLessEqual(abs(v.sum() - p), 1e-9 * max(1.0, abs(p)))
                    eq = res.equity.to_numpy()
                    covered = np.zeros(len(eq), dtype=bool)
                    total = 0.0
                    for a, v in parts:
                        covered[a:a + len(v)] = True
                        total += v.sum()
                    delta = eq - np.r_[res.capital, eq[:-1]]
                    total += delta[~covered].sum()
                    self.assertLessEqual(abs(total - (eq[-1] - res.capital)), 1e-9 * res.capital)

    def test_k0_is_the_baseline(self):
        df = resample(minutes(3_000, 1, 0.00002, regime=700))
        res = ema_cross().backtest(df)
        e, st = fr.without_best(res, 0, 365, "D")
        self.assertTrue(same(e, res.equity))
        ref = res.stats(365, "D")
        self.assertEqual({k: v for k, v in st.items() if k != "halves"},
                         {k: v for k, v in ref.items() if k != "halves"})

    def test_compounding_is_multiplicative(self):
        """(The planted bug "subtracting the money under compounding" gives 100, 111, 123.1.)"""
        out = fr.rebuild([110.0, 121.0, 133.1], 100.0, np.array([10.0, 0.0, 0.0]), compounding=True)
        np.testing.assert_allclose(out, [100.0, 110.0, 121.0], rtol=1e-12)
        out = fr.rebuild([110.0, 121.0, 133.0], 100.0, np.array([10.0, 0.0, 0.0]), compounding=False)
        self.assertEqual(list(out), [100.0, 111.0, 123.0])  # fixed sizing: the money, exactly

    def test_compounding_strategy_by_hand(self):
        df = resample(minutes(3_000, 2, 0.00003, regime=600))
        res = ema_cross().backtest(df)
        k = int(np.argmax(res.trades["pnl"].to_numpy()))
        parts = fr.attribute(res.equity.to_numpy(), res.capital, res.trades["entry_bar"], res.trades["exit_bar"],
                             res.trades["pnl"])
        a, v = parts[k]
        eq = res.equity.to_numpy()
        prev = np.r_[res.capital, eq[:-1]]
        hand, cur = [], res.capital
        for t in range(len(eq)):
            dt = (eq[t] - prev[t]) - (v[t - a] if a <= t < a + len(v) else 0.0)
            cur = cur * (1.0 + dt / prev[t])
            hand.append(cur)
        e, _ = fr.without_best(res, 1)
        self.assertTrue(same(e, hand))

    def test_ruin(self):
        """The rebuild stops at the baseline's ruin (the planted bug "rebuilt past the ruin" gives 20), and at its
        own."""
        self.assertEqual(list(fr.rebuild([50.0, -10.0, 20.0], 100.0, np.zeros(3), False)), [50.0, -10.0, -10.0])
        # the baseline is ruined at bar 1, the rebuilt curve isn't: it still stops there
        self.assertEqual(list(fr.rebuild([50.0, -10.0, 20.0], 100.0, np.array([0.0, -100.0, 0.0]), False)),
                         [50.0, 90.0, 90.0])
        np.testing.assert_allclose(fr.rebuild([50.0, -10.0, 20.0], 100.0, np.zeros(3), True), [50.0, -10.0, -10.0],
                                   rtol=1e-12)
        self.assertEqual(list(fr.rebuild([100.0, 120.0, 130.0], 100.0, np.array([0.0, 130.0, 0.0]), False)),
                         [100.0, -10.0, -10.0])

    def test_panel_with_sleeves(self):
        """Each lane rebuilt and the account summed again: equal to the account minus that lane's change."""
        dfs = {n: resample(minutes(3_000, seed, 0.00003, regime=700)) for n, seed in (("A", 1), ("B", 2))}
        long = pd.concat(dfs, names=["inst", "t"]).swaplevel().sort_index()
        @strategy(sleeves=2, size=units(10), costs=Costs(commission_per_order=0.5))
        def s(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=where(ema(close, 12) > ema(close, 48), 1.0, -1.0), when_in_position="reverse")
        res = s.backtest(long)
        e, st = fr.without_best(res, 2)
        top = res.trades.sort_values("pnl", ascending=False, kind="stable").head(2)
        account = res.equity.to_numpy().copy()
        for name in top["instrument"].unique():
            lane = res[name]
            mine = top[top["instrument"] == name]
            lt = lane.trades
            rows = [int(np.flatnonzero((lt["entry_bar"] == r.entry_bar).to_numpy())[0]) for r in mine.itertuples()]
            drop = fr._lane_drop(lane.equity.to_numpy(), lane.capital, lt, rows)
            new = lane.equity.to_numpy() - np.cumsum(drop)  # fixed sizing: the money
            old = pd.Series(lane.equity.to_numpy(), index=lane.equity.index).reindex(res.equity.index, method="ffill")
            nw = pd.Series(new, index=lane.equity.index).reindex(res.equity.index, method="ffill")
            account -= (old.fillna(lane.capital) - nw.fillna(lane.capital)).to_numpy()
        np.testing.assert_allclose(e.to_numpy(), account, rtol=0, atol=1e-9)
        self.assertEqual(st["trades"], len(res.trades) - 2)

    def test_best_share(self):
        out = fr.best_share([5.0, -1.0, 3.0, 3.0])
        self.assertEqual(out, {"best_1": 0.5, "best_3": 1.1})
        self.assertTrue(math.isnan(fr.best_share([-1.0, 0.5])["best_1"]))


# ----------------------------------------------------------------------------- shifts (D7)
class Shifts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = minutes(3 * 1440, 5, 0.00003, regime=600)
        cls.bars = resample(cls.m)  # built by pandas, independently of the rebuild

    def test_hand_aggregation(self):
        """Six base rows, bars of 3 steps moved by 1 (the planted bug "a shift applied to the bar labels only"
        fails here)."""
        idx = pd.date_range("2024-01-01 00:00", periods=7, freq="1min")
        base = pd.DataFrame({"open": [1., 2, 3, 4, 5, 6, 7], "high": [10., 20, 30, 40, 50, 60, 70],
                             "low": [-1., -2, -3, -4, -5, -6, -7], "close": [.1, .2, .3, .4, .5, .6, .7],
                             "volume": [1., 2, 3, 4, 5, 6, 7]}, index=idx)
        out = fr.rebuild_bars(base, 3 * 60_000_000, 60_000_000, idx[0],
                              {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        self.assertEqual(list(out.index), [idx[1], idx[4]])  # the bucket before 00:01 has one row: dropped
        self.assertEqual(list(out["open"]), [2., 5.])
        self.assertEqual(list(out["high"]), [40., 70.])
        self.assertEqual(list(out["low"]), [-4., -7.])
        self.assertEqual(list(out["close"]), [.4, .7])
        self.assertEqual(list(out["volume"]), [9., 18.])

    # (bar, first bar, base step): grids that don't start on a whole multiple of the bar since 1970 (UTC), then two
    # that do, except in India's time zone
    GRIDS = (("1h", "2024-01-02 09:30", "5min"), ("1h", "2024-01-02 09:15", "5min"),
             ("4h", "2024-01-02 01:30", "30min"),
             ("1D", "2024-01-02 22:00", "1h"), ("7D", "2024-01-01", "1D"), ("1h", "2024-01-02 09:00", "5min"),
             ("15min", "2024-01-02 09:30", "5min"))

    def test_bars_start_where_the_datas_do(self):
        """Every bar is labelled ``origin + offset + n * bar`` and holds the rows from there, in every unit pandas
        stores times in and with time zones (the origin was read in nanoseconds as microseconds: hourly bars from
        9:30 were rebuilt from 10:00)."""
        for unit in ("s", "ms", "us", "ns"):
            for tz in (None, "UTC", "America/New_York", "Asia/Kolkata"):
                for origin_unit in ("s", "ns"):
                    for bar, start, step in self.GRIDS:
                        bar_, step_ = pd.Timedelta(bar), pd.Timedelta(step)
                        k = bar_ // step_
                        idx = pd.date_range(pd.Timestamp(start, tz=tz), periods=5 * k, freq=step_).as_unit(unit)
                        base = pd.DataFrame({"open": np.arange(5.0 * k)}, index=idx)
                        us = pd.Timedelta("1us")
                        for off in (0, k // 3):
                            out = fr.rebuild_bars(base, bar_ // us, off * (step_ // us), idx[0].as_unit(origin_unit),
                                                  {"open": "first"})
                            n = 5 if off == 0 else 4
                            with self.subTest(unit=unit, tz=tz, bar=bar, start=start, off=off):
                                self.assertEqual(list(out.index), [idx[0] + off * step_ + j * bar_ for j in range(n)])
                                self.assertEqual(out["open"].tolist(), [float(off + j * k) for j in range(n)])
                                self.assertEqual((out.index.unit, out.index.tz), (idx.unit, idx.tz))

    def test_hourly_bars_from_half_past_nine(self):
        """A US stock's hourly bars, 9:30 to 15:30: ``shift_0`` is the baseline, and a shift moves from 9:30."""
        m = minutes(30 * 1440, 9, 0.00003, regime=600, start="2024-01-02")
        at = m.index.hour * 60 + m.index.minute
        m = m[(at >= 570) & (at < 930)]
        s = ema_cross()
        for tz in (None, "America/New_York"):
            base = m.tz_localize(tz)
            bars = resample(base, "1h", offset="30min")
            self.assertEqual(str(bars.index[0].time()), "09:30:00")
            rep, msgs = caught(fragility, s, bars, base=base, periods=252, freq="B", drop_best=(), workers=1)
            self.assertFalse([x for x in msgs if x.startswith("W0924")])
            for c in STATS:
                self.assertEqual(rep.table.at["shift_0", c], rep.table.at["baseline", c])
            got = rep._shift_data["shift_1/3"][0]
            self.assertEqual({str(t.time()) for t in got.index},
                             {f"{h}:50:00" for h in ("09", "10", "11", "12", "13")})

    def test_offset_zero_is_the_pandas_bars(self):
        s = ema_cross()
        for engine in ENGINES:
            rep, msgs = caught(fragility, s, self.bars, base=self.m, periods=365, freq="D", drop_best=(),
                               engine=engine, workers=1)
            t = rep.table
            with self.subTest(engine=engine):
                self.assertFalse([m for m in msgs if m.startswith("W0924")])
                for c in STATS:
                    self.assertEqual(t.at["shift_0", c], t.at["baseline", c])
                self.assertTrue(same(rep.result("shift_0").equity, rep.result("baseline").equity))
                # a shift of 1/3 of 15 minutes is 5: the bars pandas builds with that offset
                moved = resample(self.m, offset="5min")
                moved = moved[moved.index >= self.bars.index[0] + pd.Timedelta("5min")]
                moved = moved.iloc[:-1]  # the last bucket isn't whole
                r = s.backtest(moved, engine=engine).stats(365, "D")
                for c in STATS:
                    self.assertEqual(t.at["shift_1/3", c], r[c])

    def test_shift_rows_are_judged_against_shift_0(self):
        """base= over a shorter window: W0924, and the shift rows' change is from shift_0, not baseline (the
        planted bug "shift rows judged against baseline" fails here)."""
        rep, msgs = caught(fragility, ema_cross(), self.bars, base=self.m.iloc[:2 * 1440], periods=35_040,
                           freq=None, drop_best=(), workers=1)
        t = rep.table
        self.assertEqual(len([m for m in msgs if m.startswith("W0924")]), 1)
        self.assertNotEqual(t.at["shift_0", "sharpe"], t.at["baseline", "sharpe"])
        for n in ("shift_1/3", "shift_2/3"):
            self.assertEqual(t.at[n, "d_sharpe"], t.at[n, "sharpe"] - t.at["shift_0", "sharpe"])
            self.assertEqual(t.at[n, "verdict"], fr.verdict(t.at["shift_0", "sharpe"], t.at["shift_0", "sharpe_lo"],
                                                            t.at[n, "sharpe"], t.at[n, "sharpe_lo"]))
        self.assertIsNone(t.at["shift_0", "verdict"])

    def test_every_row_has_its_own_name(self):
        """Shifts under 1/128 of a bar were all named shift_0, and costs=(2, 2) gave two rows costs_x2: printing the
        report raised "The truth value of a Series is ambiguous", and a small shift took shift_0's place."""
        s = ema_cross()
        with self.subTest("shifts"):
            hour = resample(self.m, "1h")
            rep = quiet(fragility, s, hour, base=self.m, periods=365, freq="D", shifts=(1 / 60, 0.005, 0.0051, 0.33, 0.1 + 0.2),
                        costs=(), drop_best=(), workers=1)
            names = ["shift_0", "shift_1/60", "shift_1/200", "shift_51/10000", "shift_33/100",
                     "shift_0.30000000000000004"]
            self.assertEqual([n for n in rep.table.index if n.startswith("shift")], names)
            self.assertTrue(rep.table.index.is_unique)
            self.assertTrue(same(rep.result("shift_0").equity, rep.result("baseline").equity))
            self.assertEqual(rep.result("shift_1/60").bars.index[0], hour.index[0] + pd.Timedelta("1min"))
            for n in names:
                self.assertIn(f"\n{n} ", str(rep))
        with self.subTest("repeated"):
            once = quiet(fragility, s, self.bars, base=self.m, periods=365, freq="D", costs=(3, 2), shifts=(0.25,),
                         drop_best=(3, 1), control=2, workers=1)
            twice = quiet(fragility, s, self.bars, base=self.m, periods=365, freq="D", costs=(3, 2, 2.0, 3),
                          shifts=(0.25, 1 / 4), drop_best=(3, 1, 3), control=2, workers=1)
            pd.testing.assert_frame_equal(once.table, twice.table)
            self.assertEqual(str(once), str(twice))
            self.assertEqual(once.breaks, twice.breaks)

    def test_names_of_shifts(self):
        for f, name in ((1 / 3, "1/3"), (2 / 3, "2/3"), (0.5, "1/2"), (0.7, "7/10"), (1 / 64, "1/64"), (0.01, "1/100"),
                        (0.3333, "3333/10000"), (1e-3, "1/1000"), (0.1 + 0.2, "0.30000000000000004"),
                        (1e-9, "1e-09"), (np.float64(1 / 7), "1/7")):
            self.assertEqual(fr.shift_name(f), f"shift_{name}")

    def test_not_run_and_refused(self):
        s = ema_cross()
        rep, msgs = caught(fragility, s, self.bars, periods=365, freq="D", workers=1)
        self.assertEqual(rep.not_run["shift_1/3"], "no base= (finer bars to rebuild from)")
        self.assertEqual(len([m for m in msgs if m.startswith("W0923")]), 1)
        with self.assertRaisesRegex(ValueError, "finer than data's bars and divide them"):
            quiet(fragility, s, self.bars, base=resample(self.m, "2min"), workers=1)
        with self.assertRaisesRegex(ValueError, "finer than data's bars and divide them"):
            quiet(fragility, s, self.bars, base=resample(self.m, "15min"), workers=1)

    def test_daily_bars(self):
        """Daily bars from hourly base: shifted on a 24/7 market (8 and 16 hours), not when base has gaps."""
        h = resample(minutes(40 * 1440, 6, 0.00002, regime=5 * 1440), "1h")
        d = resample(minutes(40 * 1440, 6, 0.00002, regime=5 * 1440), "1D")
        s = ema_cross(name="d")
        rep = quiet(fragility, s, d, base=h, periods=365, freq="D", drop_best=(), workers=1)
        self.assertEqual(list(rep.table.loc[["shift_0", "shift_1/3", "shift_2/3"], "status"]), ["ran"] * 3)
        self.assertEqual(rep.table.at["shift_0", "sharpe"], rep.table.at["baseline", "sharpe"])
        sessions = h[(h.index.hour >= 9) & (h.index.hour < 17)]
        rep = quiet(fragility, s, d, base=sessions, periods=365, freq="D", drop_best=(), workers=1)
        self.assertIn("missing steps", rep.not_run["shift_1/3"])

    def test_other_inputs_need_a_rule(self):
        m = self.m.assign(vol2=self.m["volume"] * 2.0)
        bars = self.bars.assign(vol2=self.bars["volume"] * 2.0)
        @strategy(costs=Costs(commission_pct=0.02))
        def v(open: Price, high: Price, low: Price, close: Price, vol2: Volume) -> Orders:
            return Orders(entry=where(vol2 > rolling_mean(vol2, 10), 1.0, 0.0), exit=close < ema(close, 10))
        rep = quiet(fragility, v, bars, base=m, periods=365, freq="D", drop_best=(), workers=1)
        self.assertIn("`vol2` has no aggregation rule", rep.not_run["shift_0"])
        rep = quiet(fragility, v, bars, base=m, aggregate={"vol2": "sum"}, periods=365, freq="D", drop_best=(),
                    workers=1)
        self.assertEqual(rep.table.at["shift_0", "sharpe"], rep.table.at["baseline", "sharpe"])
        with self.assertRaisesRegex(ValueError, "aggregate= rules"):
            fragility(v, bars, base=m, aggregate={"vol2": "mean"})

    def test_prepare(self):
        """A derived input that no first/last rule reproduces on a shifted grid (the previous bar's close):
        ``prepare`` recomputes it on every rebuild, shift_0 included."""
        @strategy(costs=Costs(commission_pct=0.01))
        def p(open: Price, high: Price, low: Price, close: Price, prev_close: Price) -> Orders:
            return Orders(entry=where(close > prev_close, 1.0, -1.0), when_in_position="reverse")
        bars = self.bars.assign(prev_close=self.bars["close"].shift(1))
        m = self.m.assign(prev_close=self.m["close"].shift(1))
        calls = []

        def prepare(b):
            calls.append(b.index[0])
            return {"prev_close": b["close"].shift(1)}
        rep = quiet(fragility, p, bars, base=m, prepare=prepare, periods=365, freq="D", drop_best=(), workers=1)
        self.assertEqual(len(calls), 3)
        self.assertEqual(rep.table.at["shift_0", "sharpe"], rep.table.at["baseline", "sharpe"])
        # "last" of the minutes' own previous close is the close one minute before the bar's end: another input
        rep2 = quiet(fragility, p, bars, base=m, aggregate={"prev_close": "last"}, periods=365, freq="D",
                     drop_best=(), workers=1)
        self.assertNotEqual(rep2.table.at["shift_0", "sharpe"], rep2.table.at["baseline", "sharpe"])

    def test_long_panel(self):
        ms = {n: minutes(2 * 1440, seed, 0.00003, regime=600) for n, seed in (("A", 7), ("B", 8))}
        base = pd.concat(ms, names=["inst", "t"]).swaplevel().sort_index()
        data = pd.concat({n: resample(v) for n, v in ms.items()}, names=["inst", "t"]).swaplevel().sort_index()
        @strategy(sleeves=2, size=units(10))
        def s(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=where(ema(close, 12) > ema(close, 48), 1.0, -1.0), when_in_position="reverse")
        rep, msgs = caught(fragility, s, data, base=base, periods=35_040, freq=None, workers=1)
        self.assertFalse([m for m in msgs if m.startswith("W0924")])
        self.assertFalse(math.isnan(rep.table.at["baseline", "sharpe"]))
        self.assertEqual(rep.table.at["shift_0", "sharpe"], rep.table.at["baseline", "sharpe"])
        self.assertEqual(rep.table.at["shift_1/3", "status"], "ran")
        self.assertEqual(rep.table.at["drop_best_1", "status"], "ran")


# ----------------------------------------------------------------------------- verdicts and the report
class Verdicts(unittest.TestCase):
    def test_hand_cases(self):
        v = fr.verdict
        self.assertEqual(v(2.0, 0.5, 1.0, 0.2), "holds")
        self.assertEqual(v(2.0, 0.5, 1.0, -0.2), "weakens")
        self.assertEqual(v(2.0, 0.5, -0.1, -2.0), "breaks")
        self.assertEqual(v(2.0, 0.5, 0.0, -2.0), "breaks")  # at zero crosses
        self.assertEqual(v(2.0, -0.5, 1.0, -0.2), "holds")  # the baseline's interval already includes zero
        self.assertEqual(v(-1.0, -2.0, 1.0, 0.2), "n/a")
        self.assertEqual(v(0.0, -2.0, 1.0, 0.2), "n/a")
        self.assertEqual(v(math.nan, -2.0, 1.0, 0.2), "n/a")
        self.assertEqual(v(2.0, 0.5, math.nan, math.nan, ruined=True), "breaks")
        self.assertEqual(v(2.0, 0.5, math.nan, math.nan), "n/a")

    def test_rows_and_warnings(self):
        df = resample(minutes(4_000, 9, 0.00003, regime=800))
        rep, msgs = caught(fragility, ema_cross(), df, periods=365, freq="D", workers=1)
        t = rep.table
        self.assertEqual(list(t.index), ["baseline", "delay_1", "costs_x2", "costs_x3", "worst_fill",
                                         "volume_cap_10pct", "combined", "shift_0", "shift_1/3", "shift_2/3",
                                         "drop_best_1", "drop_best_3"])
        w = [m for m in msgs if m.startswith("W0923")]
        self.assertEqual(len(w), 1)
        for n in ("volume_cap_10pct", "shift_0", "shift_1/3", "shift_2/3"):
            self.assertIn(n, w[0])
            self.assertEqual(t.at[n, "status"], "not run")
            self.assertIsNone(t.at[n, "verdict"])
        for n in ("delay_1", "costs_x2", "costs_x3", "worst_fill", "combined", "drop_best_1"):
            self.assertEqual(t.at[n, "status"], "ran")
            self.assertEqual(t.at[n, "d_sharpe"], t.at[n, "sharpe"] - t.at["baseline", "sharpe"])
            self.assertEqual(t.at[n, "kept"], t.at[n, "sharpe"] / t.at["baseline", "sharpe"])
        self.assertIn("Breaks under:", str(rep))
        self.assertEqual(rep.worst.name, t["sharpe"].astype(float).idxmin())
        self.assertEqual(rep.breaks, [n for n in t.index if t.at[n, "verdict"] == "breaks"])
        with self.assertRaisesRegex(ValueError, "not run"):
            rep.program("volume_cap_10pct")
        with self.assertRaisesRegex(ValueError, "not a run"):
            rep.result("drop_best_1")
        self.assertTrue(same(rep.curve("drop_best_1"), fr.without_best(rep.result("baseline"), 1)[0]))

    def test_no_costs_no_effect(self):
        df = resample(minutes(3_000, 9, 0.00003, regime=800))
        rep, msgs = caught(fragility, ema_cross(Costs()), df, periods=365, freq="D", workers=1)
        self.assertEqual(rep.table.at["costs_x2", "status"], "no effect")
        self.assertIn("the strategy has no costs", rep.not_run.get("costs_x2", "") + rep.table.at["costs_x2", "note"])
        self.assertIn("costs_x2 (no effect", [m for m in msgs if m.startswith("W0923")][0])
        self.assertIsNone(rep.table.at["costs_x2", "verdict"])
        # without costs, `combined` is the delay alone: a stress that ran, not one with no effect
        t = rep.table
        self.assertEqual((t.at["combined", "status"], t.at["combined", "sharpe"]), ("ran", t.at["delay_1", "sharpe"]))
        self.assertIn("the same program as delay_1", t.at["combined", "note"])

    def test_the_stressed_programs(self):
        """§3.1: each row's program is the strategy under its stress, whatever the other arguments."""
        df = resample(minutes(3_000, 9, 0.00003, regime=800))
        s = ema_cross()
        rep, msgs = caught(fragility, s, df, periods=365, freq="D", workers=1, delay=3, costs=(), drop_best=(),
                           shifts=(), max_participation=None)
        self.assertEqual(list(rep.table.index), ["baseline", "delay_3", "worst_fill", "combined"])
        self.assertFalse([m for m in msgs if m.startswith("W0923")])
        for n, how in (("delay_3", {"delay": 3}), ("worst_fill", {"worst_fill": True}),
                       ("combined", {"delay": 1, "costs_x": 2})):
            self.assertEqual(rep.program(n).ir.to_text(), s._stressed(**how).ir.to_text(), n)
        with self.assertRaisesRegex(ValueError, "worst price"):
            rep.program("worst_fill").live()
        off = quiet(fragility, s, df, periods=365, freq="D", workers=1, delay=0, worst_fill=False, combined=False)
        self.assertFalse({"delay_1", "worst_fill", "combined"} & set(off.table.index))
        long = quiet(fragility, s, df, periods=365, freq="D", workers=1, delay=65, costs=(), drop_best=())
        self.assertIn("from 0 to 64", long.not_run["delay_65"])

    def test_with_account_rules(self):
        from weir.account_rules import AccountRules, DailyLoss
        df = resample(minutes(3_000, 9, 0.00003, regime=800))

        @strategy(size=units(10), account_rules=AccountRules(daily_loss=DailyLoss(1e9), calendar="24/7"), bar="15min")
        def ruled(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
            return Orders(entry=where(ema(close, 12) > ema(close, 48), 1.0, -1.0), when_in_position="reverse")
        rep = quiet(fragility, ruled, df, periods=365, freq="D", workers=1, drop_best=())
        for n in ("delay_1", "worst_fill", "combined"):
            self.assertEqual(rep.table.at[n, "status"], "ran", n)
        # design 0037 refuses capacity with account rules, so the cap can't run
        self.assertIn("not supported", rep.not_run["volume_cap_10pct"])
        self.assertNotIn("\n", rep.not_run["volume_cap_10pct"])
        self.assertIsNone(rep.program("combined").capacity)

    def capped(self, capacity=None, size=units(200)):
        @strategy(name="capped", size=size, costs=Costs(commission_pct=0.02, slippage=0.005), capacity=capacity)
        def s(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
            return Orders(entry=where(ema(close, 12) > ema(close, 48), 1.0, -1.0), when_in_position="reverse")
        return s

    def test_the_volume_cap(self):
        """§3.1 and D9: the row is the strategy with ``Capacity(0.10, impact=0.0)``, and ``combined`` has the cap too."""
        df = resample(minutes(3_000, 9, 0.00003, regime=800))
        s = self.capped()
        for engine in ENGINES:
            rep, msgs = caught(fragility, s, df, periods=365, freq="D", workers=1, engine=engine, shifts=(), drop_best=(),
                               control=3)
            t = rep.table
            self.assertFalse([m for m in msgs if m.startswith("W0923")])
            hand = quiet(self.capped(Capacity(0.10, impact=0.0)).backtest, df, engine=engine)
            self.assertTrue(same(rep.result("volume_cap_10pct").equity, hand.equity))
            self.assertEqual(t.at["volume_cap_10pct", "sharpe"], quiet(hand.stats, 365, "D")["sharpe"])
            self.assertIsNone(t.at["volume_cap_10pct", "note"])
            b = rep.result("volume_cap_10pct").bars  # the cap binds: 200 units against about 750 a bar
            self.assertGreater(int((b["entry_qty"].abs() < b["entry_req"].abs()).sum()), 3)
            both = s._stressed(delay=1, costs_x=2, capacity=Capacity(0.10, impact=0.0))
            self.assertEqual(rep.program("combined").ir.to_text(), both.ir.to_text())
            self.assertIn(" 65 0.1 ", both.ir.to_text())  # bits 0 and 6
            self.assertEqual(len(rep.control["volume_cap_10pct"]), 3)
        five = quiet(fragility, s, df, periods=365, freq="D", workers=1, max_participation=0.05, impact=0.02,
                     drop_best=(), costs=())
        self.assertEqual(five.program("volume_cap_5pct").capacity, Capacity(0.05, impact=0.02))
        seven = quiet(fragility, s, df, periods=365, freq="D", workers=1, max_participation=0.07, drop_best=(), costs=())
        self.assertIn("volume_cap_7pct", seven.table.index)  # 0.07 * 100 is 7.000000000000001
        off = quiet(fragility, s, df, periods=365, freq="D", workers=1, max_participation=None, drop_best=(), costs=())
        self.assertFalse([n for n in off.table.index if n.startswith("volume_cap")])
        self.assertIsNone(off.program("combined").capacity)
        self.assertIsNone(off.table.at["combined", "note"])
        for bad in ({"max_participation": 1.5}, {"max_participation": 0.0}, {"impact": -1.0}):
            with self.assertRaises(ValueError):
                fragility(s, df, **bad)

    def test_the_strategys_own_cap_is_halved(self):
        df = resample(minutes(3_000, 9, 0.00003, regime=800))
        for own, want, says in ((Capacity(0.2, impact=0.03), Capacity(0.1, impact=0.03), "half the strategy's own cap"),
                                (Capacity(None, impact=0.03), Capacity(0.1, impact=0.03), "the strategy's own impact")):
            s = self.capped(own)
            rep = quiet(fragility, s, df, periods=365, freq="D", workers=1, drop_best=(), costs=(), impact=0.5)
            self.assertEqual(rep.program("volume_cap_10pct").capacity, want)
            self.assertEqual(rep.program("combined").capacity, want)
            self.assertIn(says, rep.table.at["volume_cap_10pct", "note"])
            self.assertEqual(rep.table.at["volume_cap_10pct", "status"], "ran")
            # the strategy has a cap already: only its broker line differs (D3)
            a, b = (p.ir.to_text().splitlines() for p in (s, rep.program("volume_cap_10pct")))
            self.assertEqual(sum(x != y for x, y in zip(a, b)), 1)

    def test_the_rules_under_a_new_cap(self):
        """D3 with a cap the strategy didn't have: its rule nodes are all there, in order; the program adds what the
        broker reads for the cap (the open reference), and the volume among its outputs."""
        s = self.capped()
        ops = [[(n.op, repr(n.params)) for n in p.ir.nodes if n.op not in ("broker", "slot", "input")]
               for p in (s, s._stressed(capacity=Capacity(0.1)))]
        rest = iter(ops[1])
        self.assertTrue(all(x in rest for x in ops[0]))

    def test_no_volume_input(self):
        df = resample(minutes(3_000, 9, 0.00003, regime=800))
        rep, msgs = caught(fragility, ema_cross(), df, periods=365, freq="D", workers=1, drop_best=())
        self.assertIn("no `volume` input", rep.not_run["volume_cap_10pct"])
        self.assertIn("without the volume cap: no `volume` input", rep.table.at["combined", "note"])
        self.assertEqual(rep.table.at["combined", "status"], "ran")
        self.assertIn("volume_cap_10pct (no `volume` input", [m for m in msgs if m.startswith("W0923")][0])

    def test_costs_that_cannot_scale(self):
        df = resample(minutes(3_000, 9, 0.00003, regime=800))
        rep = quiet(fragility, ema_cross(Costs(slippage_pct=40.0)), df, costs=(3,), periods=365, freq="D",
                    workers=1)
        self.assertIn("not below 100", rep.not_run["costs_x3"])

    def test_ruined_is_none_where_no_ruin(self):
        """Only costs_x3 is ruined: every other row's `ruined` is None (an object column, not NaT or NaN), and only
        its line of the text report says "ruined"."""
        df = resample(minutes(3_000, 9, 0.00003, regime=800))
        rep = quiet(fragility, ema_cross(Costs(commission_per_order=400.0), size=units(10)), df, periods=365,
                    freq="D", workers=1)
        t = rep.table
        self.assertEqual(t["ruined"].dtype, object)
        self.assertIsInstance(t.at["costs_x3", "ruined"], pd.Timestamp)
        self.assertEqual([n for n in t.index if t.at[n, "ruined"] is not None], ["costs_x3"])
        lines = [line.split()[0] for line in str(rep).splitlines() if line.endswith("ruined")]
        self.assertEqual(lines, ["costs_x3"])

    def test_warnings_once(self):
        """A warning every backtest gives (W0950, capacity at the fill bar) is re-emitted once per distinct
        message, not once per row and control run."""
        df = resample(minutes(3_000, 9, 0.00003, regime=800))

        @strategy(size=units(10), costs=Costs(commission_per_order=1.0), capacity=Capacity(0.5, open_from="fill_bar"))
        def cap(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
            return Orders(entry=where(ema(close, 12) > ema(close, 48), 1.0, -1.0), when_in_position="reverse")
        _, msgs = caught(fragility, cap, df, periods=365, freq="D", workers=1, control=5)
        w = [m for m in msgs if m.startswith("W0950")]
        self.assertTrue(w)
        self.assertEqual(len(w), len(set(w)))

    def test_one_w0910(self):
        """A short without a stop on a rising market, sized past the account: every row ruined, one W0910."""
        df = resample(minutes(3_000, 2, 0.0002))
        @strategy(size=notional(50_000))
        def short(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=where(close > 0.0, -1.0, 0.0))
        rep, msgs = caught(fragility, short, df, periods=365, freq="D", workers=1, drop_best=(), costs=(2,),
                           delay=0, worst_fill=False, combined=False)
        w = [m for m in msgs if m.startswith("W0910")]
        self.assertEqual(len(w), 1)
        self.assertIn("baseline, costs_x2", w[0])
        for n in ("baseline", "costs_x2"):
            self.assertIsInstance(rep.table.at[n, "ruined"], pd.Timestamp)
        self.assertEqual(rep.table["ruined"].dtype, object)
        self.assertIsNone(rep.table.at["volume_cap_10pct", "ruined"])

    def test_explanations(self):
        self.assertIn("fragility report", weir.explain_error("W0923"))
        self.assertIn("offset-0 rebuild", weir.explain_error("W0924"))

    def test_refusals(self):
        @portfolio
        def pf(open: Price, close: Price) -> Weights:
            return Weights(where(close > 0.0, 1.0, 0.0))

        @signal
        def sig(close: Price) -> Bool:
            return close > ema(close, 5)
        import weir.futures as wf

        @strategy(futures=wf.Futures(wf.NQ, bar="1h"), size=contracts(1))
        def fut(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close > open)
        from weir import Events

        @strategy
        def ev(t: Time, open: Price, high: Price, low: Price, close: Price, funding: Events(rate=Ratio, bar="1h")):
            return Orders(entry=where(funding.rate >= 0.0001, 1.0, 0.0))
        for prog, why in ((pf, "@portfolio"), (sig, "a signal has no trades"), (fut, "futures"),
                          (ev, "event inputs"), (ema_cross().with_entries(), "with_entries")):
            with self.subTest(why), self.assertRaisesRegex(TypeError, why):
                fragility(prog, None)


# ----------------------------------------------------------------------------- the machinery and the control
class Machinery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = minutes(3 * 1440, 11, 0.00003, regime=700)
        cls.bars = resample(cls.m)

    def test_each_row_is_its_program_run_alone(self):
        for engine in ENGINES:
            rep = quiet(fragility, ema_cross(), self.bars, base=self.m, periods=365, freq="D", engine=engine,
                        workers=1)
            for n in ("baseline", "delay_1", "costs_x2", "costs_x3", "worst_fill", "combined", "shift_0", "shift_1/3",
                      "shift_2/3"):
                r = quiet(rep.result(n).stats, 365, "D")
                with self.subTest(engine=engine, row=n):
                    for c in STATS:
                        self.assertEqual(rep.table.at[n, c], r[c])
            self.assertEqual(rep.program("costs_x2").costs, ema_cross().costs._scaled(2))

    def test_workers_and_engines(self):
        """The same table with 1 and 2 workers (forked on Linux, spawned on Windows and macOS) and on both
        engines."""
        kw = dict(base=self.m, periods=365, freq="D", control=6, seed=3)
        one = quiet(fragility, cross, self.bars, workers=1, **kw).table
        two = quiet(fragility, cross, self.bars, workers=2, **kw).table
        pd.testing.assert_frame_equal(one, two)
        if "rust" in ENGINES:
            py = quiet(fragility, cross, self.bars, workers=1, engine="python", **kw).table
            rs = quiet(fragility, cross, self.bars, workers=1, engine="rust", **kw).table
            pd.testing.assert_frame_equal(py, rs)

    def test_spawned_workers(self):
        """Under start_method="spawn" (forced here, the default on Windows and macOS) a top-level strategy runs:
        each worker imports it and rebuilds the stressed programs and the control's probes, with the same table as
        one worker. A strategy built inside a function can't be imported there, and the error says what to do."""
        kw = dict(periods=365, freq="D", control=4, seed=5, drop_best=(1,))
        one = quiet(fragility, cross, self.bars, workers=1, **kw).table
        spawned = quiet(fragility, cross, self.bars, workers=2, start_method="spawn", **kw).table
        pd.testing.assert_frame_equal(one, spawned)
        with self.assertRaisesRegex(TypeError, "top level of a module"):
            quiet(fragility, ema_cross(), self.bars, workers=2, start_method="spawn", **kw)
        self.assertEqual(quiet(fragility, ema_cross(), self.bars, workers="threads:2", **kw).table.at[
            "costs_x2", "sharpe"], one.at["costs_x2", "sharpe"])

    def test_programs_pickle_as_a_recipe(self):
        import pickle
        p = fr._Programs(cross, {"baseline": ({}, False), "costs_x3": ({"costs_x": 3.0}, True),
                                 "combined": ({"delay": 1, "costs_x": 2}, False),
                                 "cap": ({"capacity": Capacity(0.1)}, False)},
                         columns=[np.zeros(len(self.bars))])
        q = pickle.loads(pickle.dumps(p))
        self.assertIs(q("baseline"), cross)
        self.assertEqual(q("costs_x3").ir.to_text(), cross._stressed(costs_x=3).with_entries().ir.to_text())
        self.assertEqual(q("combined").ir.to_text(), cross._stressed(delay=1, costs_x=2).ir.to_text())
        self.assertEqual(q.recipes["cap"], ({"capacity": Capacity(0.1)}, False))
        self.assertEqual(list(q("costs_x3", 0)[1]), [cross.ENTRY_INPUT])
        with self.assertRaisesRegex(TypeError, "top level of a module"):
            pickle.dumps(fr._Programs(ema_cross(), {"baseline": ({}, False)}))

    def test_a_module_edited_mid_run(self):
        """The worker checks the input names as well as the program's text: swapping two inputs' names (the rules
        reading the other one) leaves the text the same, and must still be refused."""
        import importlib
        import pickle
        import tempfile
        src = ("from weir import Orders, Price, Ratio, strategy, where\n"
               "@strategy\n"
               "def s(open: Price, high: Price, low: Price, close: Price, {a}: Ratio, {b}: Ratio) -> Orders:\n"
               "    return Orders(entry=where({a} > 0.0, 1.0, 0.0))\n")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "fragility_edited_mod.py")
            with open(path, "w") as f:
                f.write(src.format(a="x", b="y"))
            sys.path.insert(0, d)
            try:
                mod = importlib.import_module("fragility_edited_mod")
                blob = pickle.dumps(fr._Programs(mod.s, {"baseline": ({}, False)}))
                with open(path, "w") as f:
                    f.write(src.format(a="y", b="x"))
                st = os.stat(path)  # the same size within the same second: move the time so no stale .pyc is read
                os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000_000))
                del sys.modules["fragility_edited_mod"]
                importlib.invalidate_caches()
                edited = importlib.import_module("fragility_edited_mod")
                self.assertEqual(edited.s.ir.to_text(), mod.s.ir.to_text())  # the text alone can't tell
                with self.assertRaisesRegex(RuntimeError, "was the module edited"):
                    pickle.loads(blob)
            finally:
                sys.path.remove(d)
                sys.modules.pop("fragility_edited_mod", None)

    def test_main_without_a_file(self):
        """A strategy defined in `__main__` with no file (`python -c`, a notebook) is refused under spawn with the
        clear error, not a worker that dies."""
        code = ("import sys, warnings; sys.path.insert(0, {p!r}); warnings.simplefilter('ignore')\n"
                "import numpy as np, pandas as pd\n"
                "from weir import Orders, Price, ema, strategy, where\n"
                "from weir.research import fragility\n"
                "@strategy\n"
                "def s(open: Price, high: Price, low: Price, close: Price) -> Orders:\n"
                "    return Orders(entry=where(ema(close, 5) > ema(close, 20), 1.0, 0.0))\n"
                "c = 100.0 + np.arange(300) % 17\n"
                "df = pd.DataFrame({{'open': c, 'high': c + 1, 'low': c - 1, 'close': c}},\n"
                "                  index=pd.date_range('2024-01-01', periods=300, freq='D'))\n"
                "try:\n"
                "    fragility(s, df, workers=2, start_method='spawn', drop_best=())\n"
                "except TypeError as e:\n"
                "    print('REFUSED', e)\n").format(p=os.path.join(HERE, "..", "python"))
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
        self.assertIn("REFUSED", out.stdout, out.stderr[-2000:])
        self.assertIn("`__main__` without a file", out.stdout)
        self.assertIn("workers=1", out.stdout)

    def test_a_shadowed_name(self):
        import pickle
        global cross
        saved = cross
        try:
            cross = ema_cross()  # the module's name `cross` now holds another strategy
            with self.assertRaisesRegex(TypeError, "now refers to a different object"):
                pickle.dumps(fr._Programs(saved, {"baseline": ({}, False)}))
        finally:
            cross = saved

    def test_baseline_control_is_random_entry_control(self):
        s = ema_cross()
        rep = quiet(fragility, s, self.bars, periods=365, freq="D", control=25, seed=7, start=10, workers=1)
        ref = quiet(random_entry_control, s, self.bars, runs=25, seed=7, start=10, periods=365, freq="D")
        self.assertEqual(rep.table.at["baseline", "control_pct"], ref["percentile"])
        self.assertEqual(rep.table.at["baseline", "control_median"], ref["median"])
        self.assertTrue(same(rep.control["baseline"], ref["runs"]))

    def test_one_draw_for_every_row(self):
        """One generator, drawn once: each stressed row's random runs use the baseline's columns (the planted
        bug "a new generator per row" fails here), and its probes keep the stress (with_entries)."""
        s = ema_cross()
        real = np.random.default_rng
        with mock.patch.object(fr.np.random, "default_rng", side_effect=real) as rng:
            rep = quiet(fragility, s, self.bars, periods=365, freq="D", control=5, seed=4, workers=1)
        self.assertEqual(rng.call_count, 1)
        res = s.backtest(self.bars)
        plan, _ = weir.research._entry_plan(res, 0)
        g = real(4)
        cols = [weir.research._entry_column(plan, g, res, self.bars, {}) for _ in range(5)]
        probe = s._stressed(costs_x=3).with_entries()
        hand = [quiet(probe.backtest(self.bars, _entry=c).stats, 365, "D")["sharpe"] for c in cols]
        self.assertTrue(same(rep.control["costs_x3"], hand))
        for n, how in (("delay_1", {"delay": 1}), ("worst_fill", {"worst_fill": True}),
                       ("combined", {"delay": 1, "costs_x": 2})):
            probe = s._stressed(**how).with_entries()
            hand = [quiet(probe.backtest(self.bars, _entry=c).stats, 365, "D")["sharpe"] for c in cols]
            self.assertTrue(same(rep.control[n], hand), n)
        probe = s.with_entries()
        hand = [fr.without_best(quiet(probe.backtest, self.bars, _entry=c), 1, 365, "D")[1]["sharpe"]
                for c in cols]
        self.assertTrue(same(rep.control["drop_best_1"], hand))

    def test_w0908_for_a_setting_from_a_sweep(self):
        def make(fast):
            @strategy(name=f"c{fast}", size=percent_of_equity(100), costs=Costs(commission_pct=0.02))
            def s(open: Price, high: Price, low: Price, close: Price) -> Orders:
                return Orders(entry=where(ema(close, fast) > ema(close, 48), 1.0, -1.0), when_in_position="reverse")
            return s
        sw = quiet(weir.sweep, make, self.bars, grid={"fast": [6, 12]}, workers=1)
        prog = sw.program(1)
        rep, msgs = caught(fragility, prog, self.bars, control=3, workers=1, periods=365, freq="D")
        self.assertEqual(len([m for m in msgs if m.startswith("W0908")]), 1)
        self.assertIn("selected among 2", rep.header())
        _, msgs = caught(fragility, prog, self.bars, workers=1, periods=365, freq="D")
        self.assertFalse([m for m in msgs if m.startswith("W0908")])


# ----------------------------------------------------------------------------- known answers (D17)
def planted(days=40, seed=21):
    """One-minute bars on a noisy walk with a planted boundary edge: in 1 in 20 fifteen-minute buckets the last
    minute drops 0.4% and the next bucket's first minute rebounds 0.11% (the prototype of design 0026, §7.1)."""
    T = days * 1440
    rng = np.random.default_rng(seed)
    r = 0.0006 * (rng.random(T) - 0.5)
    hit = rng.random(T // 15) < 0.05
    last = np.flatnonzero(hit) * 15 + 14
    last = last[last + 1 < T]
    r[last] = -0.004
    r[last + 1] = 0.0011
    c = 100.0 * np.cumprod(1.0 + r)
    o = np.r_[100.0, c[:-1]]
    idx = pd.date_range("2024-01-01", periods=T, freq="1min")
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0001, "low": np.minimum(o, c) * 0.9999,
                         "close": c, "volume": np.ones(T)}, index=idx)


@strategy(size=percent_of_equity(100), costs=Costs(commission_pct=0.02, slippage=0.005))
def bounce(open: Price, high: Price, low: Price, close: Price) -> Orders:
    drop = close < open * 0.997
    return Orders(entry=where(drop, 1.0, 0.0), exit=lag(drop, 1))


@strategy(size=percent_of_equity(100), costs=Costs(commission_pct=0.02, slippage=0.005))
def next_open(open: Price, high: Price, low: Price, close: Price) -> Orders:
    """The prototype's fragile strategy (design 0026, §7.1): in at the open after a drop, out at the one after."""
    return Orders(entry=where(close < open * 0.997, 1.0, 0.0), exit=True)


class KnownAnswers(unittest.TestCase):
    def test_robust(self):
        m = minutes(40 * 1440, 22, 0.00004, regime=6_000, noise=0.0006)
        rep = quiet(fragility, ema_cross(), resample(m), base=m, periods=365, freq="D", workers=1)
        t = rep.table
        self.assertGreater(t.at["baseline", "sharpe_lo"], 0)
        for n in ("delay_1", "costs_x2", "shift_1/3", "shift_2/3", "drop_best_1"):
            self.assertIn(t.at[n, "verdict"], ("holds", "weakens"), n)
            self.assertGreater(t.at[n, "sharpe"], 0, n)

    def test_fragile(self):
        m = planted()
        rep = quiet(fragility, bounce, resample(m), base=m, periods=365, freq="D", control=40, workers=1)
        t = rep.table
        self.assertGreater(t.at["baseline", "sharpe_lo"], 0)
        self.assertGreater(t.at["baseline", "trades"], 100)
        for n in ("delay_1", "costs_x2", "costs_x3", "worst_fill", "combined", "shift_1/3", "shift_2/3"):
            self.assertEqual(t.at[n, "verdict"], "breaks", n)
        for n in ("drop_best_1", "drop_best_3"):
            self.assertEqual(t.at[n, "verdict"], "holds", n)
        # costs eat a real edge: under costs x2 the timing still beats the random entries (D13)
        self.assertGreaterEqual(t.at["baseline", "control_pct"], 95)
        self.assertGreaterEqual(t.at["costs_x2", "control_pct"], 95)

    def test_the_edge_was_in_the_fill(self):
        """§3.6: held for the one bar after each drop, the rebound is the whole edge. Costs x2 eat it, and the timing
        still beats every random run; one bar of delay removes it, and the percentile falls to the middle (over five
        samples: one alone is noisy)."""
        late = []
        for seed in range(1, 6):
            t = quiet(fragility, next_open, resample(planted(seed=seed)), periods=365, freq="D", control=40, workers=1,
                      shifts=(), drop_best=(), costs=(2,), worst_fill=False).table
            for n in ("baseline", "costs_x2"):
                self.assertEqual(t.at[n, "control_pct"], 100.0, (seed, n))
            for n in ("delay_1", "costs_x2", "combined"):
                self.assertEqual(t.at[n, "verdict"], "breaks", (seed, n))
            late.append(t.at["delay_1", "control_pct"])
        self.assertTrue(25 <= np.mean(late) <= 75, late)


if __name__ == "__main__":
    unittest.main()
