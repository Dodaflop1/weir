"""Prices at or below 0 (LUC-173, LUC-175) together with histories loaded in parts and instruments without a row
(LUC-171, LUC-172, and a live portfolio's orders after a warmup): the checks of ``test_warmup_parts``,
``test_absent_fills`` and ``test_portfolio_live`` on data whose prices reach 0 and go below it, on both engines.
"""

import os
import sys
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import test_absent_fills as af  # noqa: E402
import test_capacity as tc  # noqa: E402
import test_margin as tm  # noqa: E402
import test_portfolio_live as tl  # noqa: E402
import test_warmup_parts as wp  # noqa: E402
import weir  # noqa: E402
from test_guarantees import same  # noqa: E402
from test_negative_price_costs import lowered  # noqa: E402
from test_portfolio import quiet, random_portfolio  # noqa: E402
from test_portfolio_lots import lot_portfolio  # noqa: E402
from test_zero_prices import GRID, odd_panel  # noqa: E402
from weir import Capacity, Costs, units  # noqa: E402

ENGINES = wp.ENGINES
bar, M = tm.bar, tm.M


class Strategies(unittest.TestCase):
    same_rows = wp.Excursions.same_rows

    def cases(self):
        """``test_warmup_parts``' strategies, and the margin and capacity corpora, on bars that fall through 0; those
        with a closed trade there."""
        made = [(name, s, lowered(df, 1.0)) for name, s, df in wp.Excursions.cases(self)]
        made += [(("margin", sp["seed"]), s, lowered(df, 1.0)) for sp, s, df, _ in tm.single_corpus()[::3]]
        made += [(("capacity", seed), s, lowered(df, 1.0)) for seed, s, df, _ in tc.single_corpus()[::4]]
        for name, s, df in made:
            if len(quiet(s.backtest, df).trades):
                yield name, s, df

    def test_excursions_and_costs_of_a_part(self):
        wp.Excursions.test_random_strategies(self)

    def strategies(self):
        for label, s, df in wp.CarriedIn.strategies(self):
            yield label, s, lowered(df, 1.0)

    def test_carried_in_at_every_cut(self):
        wp.CarriedIn.test_strategies_at_every_cut(self)

    def test_a_liquidation_at_or_below_zero_on_a_parts_bars(self):
        """A long bought at 100 and lost at 0, or at an open of -60: cut everywhere, by itself and after another long
        that ended on the bar it was bought. ``liq_price`` is blank there, so the part's first bar reads the level
        from the state it started from."""
        paths = {0.0: bar(5, lo=-3, c=2), -60.0: bar(-60)}
        for level, last in paths.items():
            for cap in (None, Capacity(None, impact=0.0)):
                s, df, _ = tm.hand([bar(100, sig=1), bar(100), bar(50), last, bar(5), bar(5)], size=units(100),
                                   margin=M(0.9, 0.5, 1.0), capacity=cap, costs=Costs(commission_pct=0.0))
                full = quiet(s.backtest, df)
                want, paid = full.excursions(df), full.costs()["total"].sum()
                for engine in ENGINES:
                    for k in range(1, len(df)):
                        with self.subTest(level=level, capacity=cap is not None, engine=engine, cut=k):
                            two = wp.second_part(s, df, k, engine)
                            if k <= 1:
                                self.same_rows(two.excursions(df.iloc[k:]), want, k)
                                self.assertEqual(two.costs()["total"].sum(), paid)
                                self.assertEqual(len(two.carried_in), 0)
                                continue
                            self.assertEqual((len(two.trades), len(two.costs())), (0, 0))
                            held = two.carried_in
                            self.assertEqual(held["units"].tolist(), [100.0] if k <= 3 else [])
                            if k <= 3:
                                self.assertEqual((held["exit_price"].iloc[0], held["reason"].iloc[0]),
                                                 (level, "liquidation"))


class Portfolios(unittest.TestCase):
    check, in_table_order, flips = (af.RandomPortfolios.__dict__[k] for k in ("check", "in_table_order", "flips"))
    check_portfolio = wp.CarriedIn.check_portfolio
    steps_match = tl.AfterAWarmup.steps_match

    def cases(self, seeds, **kw):
        for seed in seeds:
            yield seed, random_portfolio(seed, **kw), odd_panel(seed)
            yield seed, lot_portfolio(seed, **kw), odd_panel(seed, GRID)

    def test_fills_without_a_row(self):
        """``absent="last_close"``: every fill the kernel makes is in the tables, at a last close at or below 0 too,
        and with no interest or ticks they add up to its cash and units bit for bit."""
        gone = below = 0
        for seed, pf, df in self.cases(range(40), absent="last_close"):
            df = df[np.random.default_rng(seed).random(len(df)) < 0.75]
            exact = pf.name.startswith("random") and pf.borrow_pct == 0.0
            res = self.check(pf, df, exact, pf.name)
            have = af.rows_of(res)
            missing = np.array([(f.time, f.instrument) not in have for f in res.fills.itertuples()], dtype=bool)
            gone += int(missing.sum())
            below += int((res.fills["price"].to_numpy(dtype=float)[missing] <= 0.0).sum())
        self.assertGreater(gone, 100)
        self.assertGreater(below, 10)

    def test_carried_in_at_every_cut(self):
        n = low = 0
        for seed, pf, df in self.cases(range(6), absent="hold", fills="tradingview"):
            times = df.index.get_level_values(0)
            df = wp.delisted(df[times <= times.unique()[34]])
            full = quiet(pf.backtest, df)
            low += int((full.fills["price"] <= 0.0).sum())
            for engine in ENGINES:
                for cut, one, two in wp.every_cut(pf, df, engine):
                    n += self.check_portfolio(full, cut, one, two, (pf.name, engine, cut))
                    whole = full.bars[full.bars.index.get_level_values(0) >= cut]
                    self.assertTrue(same(two.bars.sort_index().to_numpy(dtype=float),
                                         whole.sort_index().to_numpy(dtype=float)), (pf.name, engine, cut))
        self.assertGreater(n, 200)
        self.assertGreater(low, 20)

    def test_live_orders_after_a_warmup(self):
        """Every order, fill and missed instrument of the steps after a warmup, parts of one, or a restart are those
        of a live object fed row by row, on portfolios that go bust and rebalance at prices at or below 0."""
        orders = 0

        def count(_live, step, _rows):
            nonlocal orders
            orders += "Intent" in step
        for seed, pf, df in self.cases(range(5), absent="hold", fills="tradingview"):
            times = df.index.get_level_values(0)
            for engine in ENGINES:
                self.steps_match(pf, df[times <= times.unique()[22]], engine, count)
        for seed, pf, df in tl.margin_cases(range(6)):
            low = df.copy()
            days = df.index.get_level_values(0)
            fall = 12.0 * days.unique().get_indexer(days)
            low[["open", "close"]] = df[["open", "close"]].to_numpy() - fall[:, None]
            for engine in ENGINES:
                self.steps_match(pf, low, engine, count)
        self.assertGreater(orders, 100)


if __name__ == "__main__":
    unittest.main()
