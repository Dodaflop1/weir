"""LUC-175: costs, margin and liquidation at a negative price, on both engines, in a backtest and live.

A cost is worked out on the size of the traded or held value, so it always charges: a percent commission (entries,
exits, rolls, portfolios), capacity's impact, a short's borrow, the liquidation fee. ``funding_pct`` keeps its
direction (longs pay a positive rate), portfolio borrow is charged on shorts only, the maintenance requirement is on
the value's size, and a long is liquidated below 0 as soon as the equity falls to it. Before, each of these was worked
out on the signed price: costs paid the account, and no long was liquidated at or below 0.

- Hand cases with exact numbers for each cost.
- The margin and capacity corpora moved down through 0: Rust == Python, live == backtest, no cost ever pays, and with
  constant rates no position is left below its requirement at a close.
- ``liq_price`` still shows no level at or below 0 for a long.
"""

import math
import os
import sys
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import sweep_factories as SF  # noqa: E402
import test_capacity as tc  # noqa: E402
import test_margin as tm  # noqa: E402
import weir  # noqa: E402
from test_futures import grid, nq, table, us  # noqa: E402
from test_futures_roll import flat, hand_case_rows, hand_chain, two  # noqa: E402
from test_guarantees import same  # noqa: E402
from weir import (Costs, Margin, Orders, Price, Ratio, Strategy, Weights, contracts, portfolio, strategy,  # noqa: E402
                  units, where)

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
bar, quiet, M = tm.bar, tm.quiet, tm.M
YEAR_DAYS = 365.25


class Base(unittest.TestCase):
    def bars(self, s, df):
        """The backtest's bars, the same on every engine and live."""
        ref = None
        for engine in ENGINES:
            b = quiet(s.backtest, df, engine=engine).bars
            ref = b if ref is None else ref
            for c in s.bar_columns:
                self.assertTrue(same(b[c].to_numpy(), ref[c].to_numpy()), (engine, c))
            lv = s.live(engine=engine)
            steps = [quiet(lv.update, **r) for r in tm.live_rows(s, df)]
            got = np.array([[st.values[c] for c in s.bar_columns] for st in steps])
            self.assertTrue(same(got, ref[list(s.bar_columns)].to_numpy()), (engine, "live"))
        return ref

    def hand(self, rows, **kw):
        s, df, _ = tm.hand(rows, **kw)
        return self.bars(s, df)


class Costs_(Base):
    def test_percent_commission(self):
        """10 units bought at -2 and sold at -4, at 1%: 0.2 and 0.4 paid, and 20 lost."""
        for tick in (None, 0.25):
            b = self.hand([bar(-2, sig=1), bar(-2), bar(-2, ex=1), bar(-4)], size=units(10), tick=tick,
                          costs=Costs(commission_pct=1.0))
            np.testing.assert_allclose(b["cash"], [10_000.0, 9_999.8, 9_999.8, 9_979.4], rtol=1e-15)

    def test_impact(self):
        """100 units of a bar's 10,000 at -4, k = 0.1: 4 * 0.1 * sqrt(0.01) = 0.04 against the trader each way."""
        for tick, move in ((None, 0.04), (0.25, 0.25)):
            s = tc.hand_strategy(units(100), cap=1.0, k=0.1, tick=tick)
            df = tc.hand_frame([tc.bar(-4.0, v=10_000, sig=1.0), tc.bar(-4.0, v=10_000), tc.bar(-4.0, v=10_000, ex=1.0),
                                tc.bar(-4.0, v=10_000), tc.bar(-4.0, v=10_000)])
            b = self.bars(s, df)
            np.testing.assert_allclose([b["entry_price"].iloc[1], b["exit_price"].iloc[3]], [-4 + move, -4 - move],
                                       rtol=1e-14)
            self.assertGreater(b["impact"].iloc[1], 0.0)
            self.assertLess(b["cash"].iloc[-1], 1_000_000.0)

    def test_a_shorts_borrow(self):
        b = self.hand([bar(10, sig=-1), bar(10), bar(-10), bar(-20)], size=units(10), borrow_pct=36.525)
        # 36.525% a year is 0.1% a day of 100, 100 and 200
        np.testing.assert_allclose(b["borrow"], [0.0, 0.1, 0.2, 0.4], rtol=1e-12)

    def test_funding_keeps_its_direction(self):
        for side in (1, -1):
            for pct in (1.0, -1.0):
                b = self.hand([bar(10, sig=side), bar(10), bar(-10), bar(-20)], size=units(10), funding_pct=pct,
                              funding_every="1D", bar="1D")
                np.testing.assert_allclose(b["funding"], [0.0, side * pct, 2.0 * side * pct, 4.0 * side * pct],
                                           rtol=1e-12)

    def test_funding_given_as_an_amount_is_used_as_given(self):
        b = self.hand([bar(10, sig=1), bar(10, fund_=0.5), bar(-10, fund_=0.5)], size=units(10), bar="1D")
        self.assertEqual(b["funding"].tolist(), [0.0, 5.0, 10.0])

    def test_carry_is_on_the_money_borrowed(self):
        b = self.hand([bar(100, sig=1), bar(100), bar(-10)], size=units(200), cash_pct=36.525)
        np.testing.assert_allclose(b["carry"], [0.0, 10.0, 20.01], rtol=1e-12)

    def test_rolls(self):
        """A roll whose fill opens are negative: its commissions cost, the roll's own or the strategy's."""
        for kw in ({"costs": Costs(commission_pct=1.0)}, {"roll_costs": Costs(commission_pct=1.0)}):
            @strategy(futures=nq(), size=contracts(1), capital=1_000_000, **kw)
            def hold(open: Price(tick=0.25), high: Price(tick=0.25), low: Price(tick=0.25),
                     close: Price(tick=0.25)) -> Orders:
                return Orders(entry=1.0)
            rows = hand_case_rows()
            rows[4] = two(flat(-100), flat(-200))
            for engine in ENGINES:
                with self.subTest(engine=engine, **{k: 1 for k in kw}):
                    b = quiet(hold.backtest, hand_chain(rows), engine=engine).bars
                    self.assertEqual(b["roll_cost"].max(), 20 * 1.0 + 20 * 2.0)
                    self.assertEqual(b["roll_cost"].fillna(0.0).min(), 0.0)


class MarginBelowZero(Base):
    def test_a_long_is_liquidated_at_its_requirement(self):
        """100 at 100 on 11,000: 1,000 left at 0, less 100 a point below it; the requirement is 10 a point. They
        meet at -1,000 / 110."""
        b = self.hand([bar(100, sig=1), bar(100), bar(5), bar(4, lo=-20, c=-15), bar(10)], capital=11_000.0,
                      margin=M(fee=1.0))
        level = -1_000.0 / 110.0
        self.assertAlmostEqual(b["exit_price"].iloc[3], level, places=12)
        left = 11_000.0 + 100 * (level - 100.0)
        np.testing.assert_allclose(b["cash"].iloc[3], left + 1.0 * level, rtol=1e-12)  # a 1% fee, a cost
        self.assertAlmostEqual(left, 0.1 * 100 * -level, places=9)
        self.assertTrue(b["liq_price"].isna().all())

    def test_a_gap_below_it_fills_at_the_open(self):
        b = self.hand([bar(100, sig=1), bar(100), bar(-60), bar(-60)], margin=M(fee=1.0))
        self.assertEqual((b["exit_price"].iloc[2], b["cash"].iloc[2]), (-60.0, 10_000.0 - 16_000.0 - 60.0))
        self.assertEqual(b["position"].tolist(), [0.0, 100.0, 0.0, 0.0])

    def test_a_fully_paid_long_closes_at_zero(self):
        for tick in (None, 0.25):
            b = self.hand([bar(100, sig=1), bar(100), bar(50, lo=0.25), bar(5, lo=-3, c=2), bar(10)], tick=tick,
                          margin=M())
            self.assertEqual((b["exit_price"].iloc[3], b["cash"].iloc[3]), (0.0, 0.0))
            self.assertEqual(b["position"].iloc[2], 100.0)
            self.assertTrue(b["liq_price"].isna().all())

    def test_on_a_tick_grid_the_level_rounds_up(self):
        b = self.hand([bar(100, sig=1), bar(100), bar(5), bar(4, lo=-20, c=-15)], capital=11_000.0, margin=M(),
                      tick=0.25)
        self.assertEqual(b["exit_price"].iloc[3], -9.0)  # -9.09 up to the grid

    def test_maintenance_is_on_the_values_size(self):
        b = self.hand([bar(10, sig=-1), bar(10), bar(-10), bar(-20)], size=units(10), margin=M())
        self.assertEqual(b["maintenance"].tolist(), [0.0, 10.0, 10.0, 20.0])
        self.assertEqual(b["position"].iloc[-1], -10.0)

    def test_without_margin_nothing_is_liquidated(self):
        b = self.hand([bar(100, sig=1), bar(100), bar(-60), bar(-60)])
        self.assertEqual(b["position"].iloc[-1], 100.0)

    def test_margin_per_contract_keeps_its_dollars(self):
        @strategy(futures=nq(), size=contracts(1), capital=1_000_000,
                  margin=Margin.per_contract(initial=20_000, maintenance=19_000))
        def short(open: Price(tick=0.25), high: Price(tick=0.25), low: Price(tick=0.25),
                  close: Price(tick=0.25)) -> Orders:
            return Orders(entry=-1.0)
        rows = [two(flat(p), flat(p)) for p in (20_000, 20_000, 5_000, -5_000, -4_000)]
        for engine in ENGINES:
            b = quiet(short.backtest, hand_chain(rows), engine=engine).bars
            held = b[b["position"] != 0.0]
            self.assertGreaterEqual(int((held["close"] < 0).sum()) if "close" in held else 2, 2)
            np.testing.assert_allclose(held["maintenance"], 19_000.0, rtol=1e-12)
            self.assertEqual(b["margin_clamped"].sum(), 0.0)


class Reports(Base):
    def test_costs_shows_what_was_paid(self):
        """10 units bought and sold at -2 at 1%: 0.4, as a float and exactly."""
        s, df, _ = tm.hand([bar(-2, sig=1), bar(-2, ex=1), bar(-2), bar(-2)], size=units(10),
                           costs=Costs(commission_pct=1.0))
        for engine in ENGINES:
            res = quiet(s.backtest, df, engine=engine)
            self.assertAlmostEqual(res.equity.iloc[-1], 10_000.0 - 0.4, places=10)
            for exact in (False, True):
                got = res.costs(exact=True) if exact else res.costs()
                self.assertAlmostEqual(float(got["commission"].sum()), 0.4, places=12)
                self.assertAlmostEqual(float(got["total"].sum()), 0.4, places=12)

    def test_reports_after_a_liquidation_at_or_below_zero(self):
        # initial 0.9, maintenance 0.5: 10 units at 1 on 1,000 are lost at -99 / 1.5; and a fully paid long at 0
        rows = [bar(1, sig=1), bar(1), bar(1), bar(-60, lo=-80, c=-70), bar(5)]
        paid = [bar(100, sig=1), bar(100), bar(50), bar(5, lo=-3, c=2), bar(5)]
        gap = [bar(100, sig=1), bar(100), bar(50), bar(-60), bar(5)]
        fill_bar = [bar(100, sig=1), bar(100, lo=-3, c=2), bar(5)]
        for rows, kw, level in ((rows, {"size": units(10), "capital": 1_000.0}, -66.0), (paid, {}, 0.0),
                                (gap, {}, -60.0), (fill_bar, {}, 0.0)):
            for cap in (None, weir.Capacity(None, impact=0.0)):
                kw["margin"] = M(0.9, 0.5, 1.0)
                s, df, _ = tm.hand(rows, capacity=cap, **kw)
                for engine in ENGINES:
                    with self.subTest(level=level, engine=engine, capacity=cap is not None):
                        res = quiet(s.backtest, df, engine=engine)
                        self.assertAlmostEqual(float(res.trades["exit_price"].iloc[0]), level, places=9)
                        self.assertEqual(res.trades["reason"].iloc[0], "liquidation")
                        self.assertEqual(float(res.costs()["total"].sum()), 0.0)
                        self.assertAlmostEqual(float(res.excursions(df)["mae"].iloc[0]), level, places=9)

    def test_a_switch_between_settings_always_costs(self):
        """A long to a short of 1 unit near -100, 1% commission: 2 units of about 100, 2.0 of the account."""
        def make(side=1.0):
            def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
                return Orders(entry=where(close < 0.0, side, 0.0))
            return Strategy(rules, "hold", size=units(1), costs=Costs(commission_pct=1.0), capital=10_000.0)
        df = SF.hand_data().copy()  # it is cached, and other tests read it
        df[["open", "high", "low", "close"]] -= 220.0  # from -120 up
        for engine in ENGINES:
            sw = quiet(weir.sweep, make, df, settings=[{"side": 1.0}, {"side": -1.0}], workers=1, periods=365,
                       freq="D", engine=engine)
            picks = iter([0, 1] * 20)
            wf = quiet(sw.walk_forward, train=5, test=5, select=lambda frame: next(picks))
            w = wf["windows"]
            for k in range(1, 6):
                b = df.index.get_loc(w["test_start"].iloc[k]) - 1
                old, new = ((0, 1), (1, 0))[(k - 1) % 2]
                e = [sw.result(i).equity.iloc[b] for i in (old, new)]
                q, px = 1.0 + e[0] / e[1], -float(df["close"].iloc[b])
                self.assertAlmostEqual(w["switch_cost"].iloc[k], q * px * 0.01 / e[0], places=12)
                self.assertAlmostEqual(w["switch_traded"].iloc[k], q * px / e[0], places=12)

    def test_a_portfolios_switch_always_costs(self):
        def make(w=0.1):
            @portfolio(name="hold", capital=10_000.0, long_only=False, cash_buffer=0.0, costs=Costs(commission_pct=1.0))
            def p(open: Price, close: Price, go: Ratio) -> Weights:
                return Weights(close * 0.0 / close + w, rebalance=go > 0.0)
            return p
        df = SF.hand_data(step=-4.0)[["open", "close"]]  # 100 down through 0
        df["go"] = [1.0] + [0.0] * (len(df) - 1)
        df = pd.concat({"A": df}, names=["instrument", "time"]).swaplevel()
        for engine in ENGINES:
            sw = quiet(weir.sweep, make, df, settings=[{"w": 0.1}, {"w": -0.1}], workers=1, periods=365, freq="D",
                       engine=engine)
            picks = iter([0, 1] * 20)
            w = quiet(sw.walk_forward, train=5, test=5, select=lambda frame: next(picks))["windows"]
            late = w.iloc[6:10]
            self.assertTrue((late["switch_cost"] > 0.0).all(), late["switch_cost"].tolist())
            self.assertTrue((late["switch_traded"] > 0.0).all())


class RollsWithNoFactor(unittest.TestCase):
    """NQZ26 at 100, then -50 from 16 December; NQH27 at ``new``, below 0, so the roll waits for the backstop on 17
    December and has no factor."""
    def chain(self, new, late=None):
        drop, end = us("2026-12-16 09:00"), us("2026-12-18 03:00")
        rows = []
        for t in grid("2026-12-15 09:00", "2026-12-18 08:00", 3_600_000_000):
            z = 100.0 if t < drop else -50.0
            h = late if late is not None and t >= end else new
            for name, p in (("NQZ26", z), ("NQH27", h)):
                rows.append([pd.Timestamp(int(t), unit="us", tz="UTC"), name, p, p, p, p, 1000.0])
        return weir.futures.Chain(pd.DataFrame(rows, columns=["t", "contract", "open", "high", "low", "close",
                                                              "volume"]), table())

    def hold(self, side, capital):
        @strategy(futures=nq(), size=contracts(1), capital=capital,
                  margin=Margin.per_contract(initial=1_000, maintenance=800))
        def hold(open: Price(tick=0.25), high: Price(tick=0.25), low: Price(tick=0.25),
                 close: Price(tick=0.25)) -> Orders:
            return Orders(entry=where(close > 0.0, side, 0.0))
        return hold

    def run_all(self, s, ch):
        out = [quiet(s.backtest, ch, engine=e) for e in ENGINES]
        for res in out:
            for c in res.bars.columns:
                self.assertTrue(same(res.bars[c].to_numpy(), out[0].bars[c].to_numpy()), c)
        self.assertTrue(np.isnan(out[0].futures.rolls["factor"].iloc[0]))
        return out[0].bars

    def test_the_dollars_hold_on_the_rolls_own_bar(self):
        """2,600 left at -50: at the old contract's rate the requirement at -200 would be 3,200."""
        b = self.run_all(self.hold(1.0, 5_600.0), self.chain(-200.0))
        held = b[b["position"] != 0.0]
        self.assertEqual(held["maintenance"].round(6).unique().tolist(), [800.0])
        self.assertEqual((b["position"].iloc[-1], b["equity"].iloc[-1]), (1.0, 2_600.0))

    def test_liq_price_of_a_short_below_zero_is_where_it_is_liquidated(self):
        """4,000 at -50, rolled to -400: 20 a point, the equity meets 10% of the value at -4,000 / 18."""
        b = self.run_all(self.hold(-1.0, 1_000.0), self.chain(-400.0, late=-200.0))
        at = int(np.flatnonzero(b["exit_reason"] == tm.LIQ)[0])
        self.assertEqual(b["liq_price"].iloc[at - 1], -222.25)  # -222.2 recurring, down to the grid
        self.assertEqual(b["exit_price"].iloc[at], -200.0)      # it opened past it


class AccountRulesBelowZero(Base):
    def test_a_loss_limit_before_a_level_at_or_below_zero(self):
        """A fully paid long of 100 at 100 is liquidated at 0, but a daily loss of 5,000 stops it at 50 on the way,
        on its entry's bar and on a later one, with and without exits on the fill bar."""
        from weir.account_rules import AccountRules, DailyLoss
        for later in (False, True):
            for on_fill in (False, True):
                def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio) -> Orders:
                    return Orders(entry=sig, exits_on_fill_bar=on_fill)
                s = Strategy(rules, "limit", size=units(100), capital=10_000.0, margin=M(1.0, 0.5, 1.0), bar="1h",
                             account_rules=AccountRules(calendar="24/7", daily_loss=DailyLoss(5_000)))
                fall = {"open": 100.0, "high": 100.0, "low": -3.0, "close": 2.0}
                flat_ = {k: 100.0 for k in fall}
                rows = [flat_, *([flat_] if later else []), fall, flat_]
                df = pd.DataFrame(rows, index=pd.date_range("2024-01-02 10:00", periods=len(rows), freq="1h", tz="UTC"))
                df["sig"] = [1.0] + [0.0] * (len(rows) - 1)
                with self.subTest(later=later, on_fill=on_fill):
                    b = self.bars(s, df)
                    at = len(rows) - 2
                    self.assertEqual(b["exit_price"].iloc[at], 50.0)
                    self.assertNotEqual(b["exit_reason"].iloc[at], tm.LIQ)

    def test_random_strategies_with_every_feature(self):
        """test_account_rules' strategies, rules that bind and rules that don't, on their data moved down through 0."""
        import test_account_rules as ta
        below = 0
        for seed in range(24):
            for tight in (True, False):
                s, df = ta.wide(seed, tight)
                df = lowered(df)
                with self.subTest(seed=seed, tight=tight):
                    out = [quiet(s.backtest, df, engine=e).bars for e in ENGINES]
                    cols = list(s.output_names)
                    self.assertTrue(same(out[0][cols].to_numpy(dtype=float), out[-1][cols].to_numpy(dtype=float)))
                    below += int((out[0]["entry_price"] < 0.0).sum())
        self.assertGreater(below, 20)


class LiqPriceAboveZero(Base):
    def test_a_short_left_below_zero_by_charges(self):
        """Every price is 10; a charge of 25 a unit leaves the short at -150, so 100 - 250 + 100 over 10 * 1.5 is the
        column's level, as before LUC-175. The next bar liquidates it at its open."""
        s, df, _ = tm.hand([bar(10, sig=-1), bar(10), bar(10, fund_=-25.0), bar(10), bar(10)], size=units(10),
                           capital=100.0, margin=M(1.0, 0.5, 0.0), bar="1D")
        b = self.bars(s, df)
        self.assertEqual(b["liq_price"].iloc[2], -50.0 / 15.0)
        self.assertEqual((b["exit_price"].iloc[3], b["cash"].iloc[3]), (10.0, -150.0))

    def test_and_by_borrow_over_a_gap_in_the_data(self):
        s, df, _ = tm.hand([bar(10, sig=-1), bar(10), bar(10), bar(10)], size=units(10), capital=100.0,
                           margin=M(1.0, 0.5, 0.0), borrow_pct=150.0)
        df.index = pd.to_datetime(["2024-01-01", "2024-01-02", "2027-01-02", "2027-01-03"])
        b = self.bars(s, df)
        level = b["liq_price"].iloc[2]
        self.assertLess(level, 0.0)
        self.assertEqual(level, (b["cash"].iloc[2] + 100.0) / 15.0)

    def test_the_reports_use_the_real_level(self):
        """The same charge, then an open at -6: past the real level of -10, not the column's -3.33."""
        for cap in (None, weir.Capacity(None, impact=0.0)):
            s, df, _ = tm.hand([bar(10, sig=-1), bar(10), bar(10, fund_=-25.0), bar(-6), bar(-6)], size=units(10),
                               capital=100.0, margin=M(1.0, 0.5, 0.0), bar="1D", capacity=cap)
            for engine in ENGINES:
                res = quiet(s.backtest, df, engine=engine)
                self.assertEqual(res.trades["exit_price"].tolist(), [-6.0])
                self.assertEqual(len(res.excursions(df)), 1)
                self.assertEqual(float(res.costs()["total"].sum()), 0.0)


class PortfolioCosts(unittest.TestCase):
    def run_all(self, lanes, **kw):
        @portfolio(name="p", capital=10_000.0, long_only=False, cash_buffer=0.0, max_gross=2.0, **kw)
        def p(open: Price, close: Price, w: Ratio, go: Ratio) -> Weights:
            return Weights(w, rebalance=go > 0.0)
        days = pd.date_range("2024-01-01", periods=4)
        df = pd.concat({k: pd.DataFrame({"open": c, "close": c, "w": w, "go": [1.0, 0.0, 0.0, 0.0]}, index=days,
                                        dtype=float) for k, (c, w) in lanes.items()},
                       names=["instrument", "time"]).swaplevel().sort_index()
        out = [quiet(p.backtest, df, engine=e).bars for e in ENGINES]
        for b in out:
            for c in b.columns:
                self.assertTrue(same(b[c].to_numpy(), out[0][c].to_numpy()), c)
        return out[0]

    def test_borrow_is_on_shorts_only(self):
        flat_ = [10, 10, 10, 10]
        b = self.run_all({"A": ([10, 10, -5, -5], [0.1] * 4), "B": (flat_, [0.0] * 4)}, borrow_pct=36.525)
        self.assertEqual(b["borrow"].max(), 0.0)  # a long at a negative price borrows nothing
        b = self.run_all({"A": ([10, 10, -5, -5], [-0.1] * 4), "B": (flat_, [0.0] * 4)}, borrow_pct=36.525)
        np.testing.assert_allclose(b.xs("A", level=1)["borrow"], [0.0, 1.0, 1.5, 2.0], rtol=1e-12)

    def test_percent_commission(self):
        b = self.run_all({"A": ([10, -5, -5, -5], [0.1] * 4), "B": ([10] * 4, [0.1] * 4)},
                         costs=Costs(commission_pct=1.0))
        fill = b.xs("A", level=1).iloc[1]
        self.assertAlmostEqual(fill["fill_cost"], fill["fill_qty"] * 5.0 * 0.01, places=12)
        self.assertGreater(fill["fill_cost"], 0.0)


def lowered(df, unit=0.25):
    """The bars moved down by a straight line, a whole number of ``unit`` a bar, so they cross 0 midway."""
    out = df.copy()
    n = len(df)
    mid = float(np.nanmedian(df["close"].to_numpy()[n // 2:n // 2 + 20]))
    step = math.ceil(mid / (n // 2) / unit) * unit
    fall = step * np.arange(n)
    for c in ("open", "high", "low", "close"):
        out[c] = df[c].to_numpy() - fall
    return out


class Corpora(Base):
    def test_margin_and_financing(self):
        below = liquidated = 0
        paid = []  # the same strategies nearly or fully paid, so that their longs are still held at 0
        for sp, *_ in tm.single_corpus()[:24]:
            sp = {**sp, "size": ("percent", [60.0, 95.0, 100.0][sp["seed"] % 3]), "stop": None, "use_exit": False,
                  "use_moc": False, "policy": "ignore", "im": False, "mm": False,
                  "margin": {**(sp["margin"] or {}), "initial": 1.0, "maintenance": [0.1, 0.5][sp["seed"] % 2],
                             "fee": 1.0, "initial_short": None, "maintenance_short": None,
                             "deficit": ["owe", "forgive"][sp["seed"] % 2]}}
            paid.append((sp, tm.build(sp), tm.single_data(sp), None))
        for sp, s, df, _ in [*tm.single_corpus(), *paid]:
            with self.subTest(seed=sp["seed"]):
                df = lowered(df)
                b = self.bars(s, df)
                held, neg = b["position"] != 0.0, df["close"] < 0.0
                below += int((held & neg).sum())
                if "borrow" in b:
                    self.assertTrue((np.diff(b["borrow"]) >= 0.0).all())
                if sp["margin"] is None:
                    continue
                self.assertTrue((b["maintenance"].dropna() >= 0.0).all())
                liquidated += int(((b["exit_reason"] == tm.LIQ) & (b["exit_price"] <= 0.0)).sum())
                if not (sp["mm"] or sp["im"] or "borrow" in b):
                    short = b["equity"] - b["maintenance"]
                    room = 1e-9 * (b["equity"].abs() + b["maintenance"] + 1.0) + (0.0 if sp["tick"] is None else
                                                                                  b["position"].abs() * sp["pv"] * 0.5)
                    self.assertTrue((short[held] >= -room[held]).all())
                res = quiet(s.backtest, df, engine="python")
                self.assertTrue((res.costs()["commission"] >= 0.0).all())
                self.assertEqual(len(res.excursions(df)), len(res.trades))
        self.assertGreater(below, 100)
        self.assertGreater(liquidated, 5)

    def test_capacity(self):
        below = 0
        for seed, s, df, _ in tc.single_corpus():
            with self.subTest(seed=seed):
                df = lowered(df)
                b = self.bars(s, df)
                below += int((b["entry_price"] < 0.0).sum())
                self.assertTrue((b["impact"].dropna() >= 0.0).all())
                res = quiet(s.backtest, df, engine="python")
                got = res.costs()
                self.assertTrue(((got["commission"] >= 0.0) & (got["impact"] >= 0.0)).all())
                self.assertEqual(len(res.excursions(df)), len(res.trades))
        self.assertGreater(below, 50)


if __name__ == "__main__":
    unittest.main()
