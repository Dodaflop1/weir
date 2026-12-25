"""`res.costs()` on a futures strategy (design 0039, section 4, with design 0038's rolls): what a trade paid to roll is
the part `roll`, and it counts in `total`."""

import os
import sys
import unittest
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

from test_futures_roll import P, flat, hand_case_rows, hand_chain, nq, two  # noqa: E402
from test_trades_at_rolls import ENGINES, feed_live, gapped_chain, quiet  # noqa: E402
from weir import (Costs, Orders, Time, adjusted, contracts, ema, from_entry, strategy, units,  # noqa: E402
                  where)

PARTS = ["commission", "slippage", "spread", "impact", "rounding", "roll"]
PAID = Costs(commission_per_unit=2.5, slippage_ticks=1)


def hold(costs, leave=21000, **kw):
    """One contract from the close at 19,990 to the first close at ``leave`` or above."""
    @strategy(futures=nq(), size=contracts(1), capital=100_000, costs=costs, **kw)
    def s(open: P, high: P, low: P, close: P):
        return Orders(entry=where(close == 19990, 1.0, 0.0), exit=close >= leave)
    return s


def chain():
    rows = hand_case_rows()
    rows[3] = two(flat(20800, 20990), flat(21010, 21200))
    rows[4] = two(flat(20990), flat(21200, 20995))
    rows[5] = rows[6] = two(flat(20990), flat(21210))
    return hand_chain(rows)


def drawn(seed):
    """Trades that last long enough to roll, long or both ways, with costs per contract, order and percent, and on
    some the rolls' own costs or a spread for the pair."""
    rng = np.random.default_rng(seed)
    k, wide = int(rng.integers(3, 15)), float(rng.choice([0.01, 0.05]))
    costs = Costs(commission_per_unit=2.5, commission_per_order=1.0, slippage_ticks=1,
                  **({"half_spread_pct": 0.01} if seed % 2 else {}))
    kw = [{}, {"roll_costs": Costs(commission_per_unit=1.0, slippage_ticks=2)},
          {"roll_costs": Costs(commission_pct=0.01), "roll_fill": "spread"}][seed % 3]

    @strategy(futures=nq(), size=contracts(int(rng.integers(1, 4))), capital=1_000_000, costs=costs, **kw)
    def s(t: Time, open: P, high: P, low: P, close: P):
        up = adjusted(close) > ema(adjusted(close), k)
        return Orders(entry=where(up, 1.0, -1.0 if seed % 4 else 0.0), stop=from_entry(-wide),
                      target=from_entry(2 * wide))
    return s


def crossing(k, n, both, costs, rolls):
    @strategy(futures=nq(), size=contracts(n), capital=10_000_000, costs=costs, **rolls)
    def s(t: Time, open: P, high: P, low: P, close: P):
        up = adjusted(close) > ema(adjusted(close), k)
        return Orders(entry=where(up, 1.0, -1.0 if both else 0.0), exit=~up if not both else False)
    return s


class RollCosts(unittest.TestCase):
    def test_a_hand_case(self):
        """One contract, one roll: four fills, each $2.50 of commission and one tick ($5) of slippage."""
        for engine in ENGINES:
            free, paid = (hold(c).backtest(chain(), engine=engine) for c in (Costs(), PAID))
            row, = paid.costs().to_dict("records")
            self.assertEqual([row[p] for p in PARTS], [5.0, 10.0, 0.0, 0.0, 0.0, 15.0])
            self.assertEqual(row["total"], 30.0)
            self.assertEqual(paid.trades["rolls"].tolist(), [1])
            self.assertEqual(free.equity.iloc[-1] - paid.equity.iloc[-1], 30.0)  # what the account paid

    def test_one_cost_for_both_legs(self):
        pair = Costs(commission_per_unit=1.0, slippage_ticks=2)
        res = hold(PAID, roll_costs=pair, roll_fill="spread").backtest(chain())
        row, = res.costs().to_dict("records")
        self.assertEqual((row["roll"], row["total"]), (11.0, 26.0))

    def test_an_open_trade_counts_its_rolls(self):
        res = hold(PAID, leave=1e9).backtest(chain())
        row, = res.costs().to_dict("records")
        self.assertTrue(row["open"])
        self.assertEqual((row["roll"], row["total"]), (15.0, 22.5))
        self.assertEqual(res.open_trade["roll_costs"], 15.0)

    def test_random_strategies(self):
        """The part is the trade table's `roll_costs`; the parts sum to the total, exactly in Fractions; a live log
        gives the same table."""
        rolled = 0
        for seed in range(0, 60, 5):
            data, s = gapped_chain(seed), drawn(seed)
            tables = []
            for engine in ENGINES:
                res = quiet(s.backtest, data, engine=engine)
                costs, exact = res.costs(), res.costs(exact=True)
                tables.append(costs)
                self.assertEqual(list(costs.columns), ["entry_bar", "exit_bar", "open", *PARTS, "total"])
                done = costs[~costs["open"]]
                known = done["total"].notna().to_numpy()
                np.testing.assert_allclose(done["roll"].to_numpy()[known], res.trades["roll_costs"].to_numpy()[known],
                                           rtol=1e-12, atol=1e-9)
                np.testing.assert_allclose(costs["total"], costs[PARTS].sum(axis=1, min_count=6), rtol=1e-12, atol=1e-9)
                for row in exact.to_dict("records"):
                    if isinstance(row["total"], Fraction):
                        self.assertEqual(sum(row[p] for p in PARTS), row["total"])
                rolled += int((costs["roll"] > 0).sum())
            live, _ = quiet(feed_live, s, data)
            tables.append(quiet(s.backtest, live.log).costs())
            for other in tables[1:]:
                self.assertTrue(other.equals(tables[0]))
        self.assertGreater(rolled, 20)

    def test_the_total_is_what_the_account_paid(self):
        """Orders at the open for a fixed number of contracts fill the same with costs as without. So the costs of all
        trades, the open one's too, are the difference between the two accounts."""
        rolled = 0
        for seed in range(24):
            rng = np.random.default_rng(100 + seed)
            k, n = int(rng.integers(3, 15)), int(rng.integers(1, 4))
            legs = Costs(commission_per_unit=2.5, commission_per_order=1.0, slippage_ticks=1,
                         **({"half_spread_pct": 0.01, "commission_pct": 0.002} if seed % 2 else {}))
            kw = [{}, {"roll_costs": Costs(commission_per_unit=1.0, slippage_ticks=2)},
                  {"roll_costs": Costs(commission_pct=0.01), "roll_fill": "spread"}][seed % 3]
            nothing = {**kw, **({"roll_costs": Costs()} if kw else {})}
            data = gapped_chain(seed)
            for engine in ENGINES:
                paid, free = (quiet(crossing(k, n, seed % 4 != 0, c, o).backtest, data, engine=engine)
                              for c, o in ((legs, kw), (Costs(), nothing)))
                np.testing.assert_array_equal(paid.bars["position"], free.bars["position"])
                costs = paid.costs()
                self.assertFalse(costs["total"].isna().any())
                self.assertAlmostEqual(costs["total"].sum(), free.equity.iloc[-1] - paid.equity.iloc[-1], places=6)
                rolled += int((costs["roll"] > 0).sum())
        self.assertGreater(rolled, 40)

    def test_other_strategies_have_no_such_part(self):
        @strategy(size=units(1), costs=Costs(slippage_ticks=1))
        def s(open: P, high: P, low: P, close: P):
            return Orders(entry=close > open, exit=close < open)
        c = np.array([1.0, 2.0, 3.0, 2.0, 1.0, 2.0])
        o = np.array([1.0, 1.0, 2.0, 3.0, 2.0, 1.0])
        res = s.backtest(open=o, high=np.maximum(o, c), low=np.minimum(o, c), close=c)
        self.assertNotIn("roll", res.costs().columns)


if __name__ == "__main__":
    unittest.main()
