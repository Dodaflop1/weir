"""Near and below a price of 0: ``Margin.per_contract`` keeps its dollars (LUC-177), and ``from_entry`` is a fraction of
the fill price's size (LUC-175's rule for costs, applied to levels).

- Where the maintenance dollars are at least what the contract is worth, no rate below 1 gives them. The engines fell back
  to 50% of the value; now the requirement, the initial margin and the liquidation level use the dollars.
- ``from_entry(-0.1)`` on a long bought at -10 gave a stop of -9, above the entry, so the next bar closed it. It is
  -11: 10% of 10 against the trade. Stops, targets, trails and breakevens, long and short.

Hand cases on both engines, in a backtest, live and restored; random strategies against rules written here apart from
the kernels; and results at ordinary prices, bit for bit what they were."""

import math
import os
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
import weir.futures as wf  # noqa: E402
from test_futures import nq  # noqa: E402
from test_futures_roll import chain_table, flat, hand_chain, two  # noqa: E402
from test_guarantees import same  # noqa: E402
from test_margin import LIQ, live_rows, quiet  # noqa: E402
from weir import (Breakeven, Costs, Margin, Orders, Price, Ratio, Strategy, contracts, engine_py,  # noqa: E402
                  from_entry, risk, strategy, trail, units, where)

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
P = Price(tick=0.25)
SEEDS = range(30)


def bars_same(a, b):
    return all(same(a[c].to_numpy(dtype=float), b[c].to_numpy(dtype=float)) for c in a.columns)


class PerContract(unittest.TestCase):
    """One NQ-like contract, 20 dollars a point, 1,000 initial and 800 maintenance: at 40 it is worth the 800."""

    def run_all(self, prices, side, capital, rows=None, initial=1_000, **kw):
        @strategy(futures=nq(), size=contracts(1), capital=capital,
                  margin=Margin.per_contract(initial=initial, maintenance=800), **kw)
        def hold(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=side)
        chain = hand_chain(rows or [two(flat(p), flat(p)) for p in prices])
        out = [quiet(hold.backtest, chain, engine=e).bars for e in ENGINES]
        self.assertTrue(bars_same(out[0], out[-1]))
        return out[0]

    def test_the_requirement_is_the_dollars(self):
        b = self.run_all([100, 100, 41, 39.25, 39, 10, 1], 1.0, 100_000)
        np.testing.assert_allclose(b["maintenance"].iloc[1:], 800.0, rtol=1e-12)
        self.assertEqual(b["margin_clamped"].sum(), 0.0)

    def test_at_exactly_the_dollars_worth(self):
        """At 40 the rate is 1, which 0022 refuses, so the dollars apply there too."""
        b = self.run_all([40] * 6, 1.0, 5_000)
        self.assertEqual(b["maintenance"].iloc[1:].tolist(), [800.0] * 5)
        self.assertEqual(b["margin_clamped"].sum(), 0.0)

    def test_a_long_is_liquidated_at_the_dollars(self):
        """2,500 less 20 a point from 100: 800 are left at 15."""
        rows = [two(flat(p), flat(p)) for p in (100, 100, 39)] + [two((39, 39, 5, 12), flat(12))] \
            + [two(flat(12), flat(12))] * 3
        b = self.run_all(None, 1.0, 2_500, rows)
        self.assertEqual(b["liq_price"].iloc[2], 15.0)
        self.assertEqual((b["exit_price"].iloc[3], b["exit_reason"].iloc[3], b["cash"].iloc[3]), (15.0, LIQ, 800.0))

    def test_a_short_from_near_zero(self):
        """2,000 on a short from 39: 800 are left at 99."""
        b = self.run_all([39] * 7, -1.0, 2_000)
        self.assertEqual(b["liq_price"].iloc[1:].unique().tolist(), [99.0])

    def test_an_entry_needs_the_initial_dollars(self):
        """At a close of 10 and an open of 5 the initial margin is 1,000, not 500."""
        rows = [two(flat(10), flat(10))] + [two(flat(5), flat(5))] * 6
        self.assertEqual(self.run_all(None, 1.0, 990, rows)["position"].abs().max(), 0.0)
        b = self.run_all(None, 1.0, 1_000, rows)
        self.assertEqual(b["position"].iloc[-1], 1.0)
        self.assertEqual(b["margin_capped"].sum(), 0.0)

    def test_exactly_the_initial_dollars_are_enough(self):
        """At every price up to 40, though the dollars are read back from a rate; a dollar less is refused."""
        for k in range(1, 161):
            for side in (1.0, -1.0):
                b = self.run_all([k * 0.25] * 6, side, 1_000)
                self.assertEqual((b["position"].iloc[-1], b["margin_capped"].sum()), (side, 0.0), k * 0.25)
        self.assertEqual(self.run_all([9.75] * 6, 1.0, 999)["position"].abs().max(), 0.0)

    def test_the_initial_margin_at_a_gap(self):
        """After a close of 10 it is the dollars, not times the open over the close: at an open of 5, 600 is refused;
        at an open of 20, 1,000 buys."""
        self.assertEqual(self.run_all([10] + [5] * 5, 1.0, 600)["position"].abs().max(), 0.0)
        self.assertEqual(self.run_all([10] + [20] * 5, 1.0, 1_000)["position"].iloc[1:].tolist(), [1.0] * 5)

    def test_the_last_close_switches_the_rule(self):
        """After a close of 41 the rates still apply: at an open of 30 the initial margin is 732, so 740 enters. That
        bar's close requires the 800, and the next bar liquidates it."""
        b = self.run_all([41] + [30] * 5, 1.0, 740)
        self.assertEqual(b["position"].iloc[1:3].tolist(), [1.0, 0.0])
        self.assertEqual((b["exit_price"].iloc[2], b["exit_reason"].iloc[2]), (30.0, LIQ))
        self.assertEqual(self.run_all([41] + [30] * 5, 1.0, 730)["position"].abs().max(), 0.0)

    def test_less_than_a_tick_above_the_maintenance(self):
        """§3.2 rounds the level against the trader, so 3 dollars over the 800 (a tick is 5) are liquidated at the
        fill, near 0 as at 200; a whole tick over isn't."""
        for price in (10, 200):
            b = self.run_all([price] * 6, 1.0, 803, initial=803)
            self.assertEqual(b["exit_reason"].iloc[1:].tolist(), [LIQ] * 5)
            self.assertEqual(self.run_all([price] * 6, 1.0, 805, initial=805)["position"].iloc[-1], 1.0)

    def test_a_first_close_of_zero(self):
        """No dollars are in force yet: W0916's fallback, until a close that isn't 0."""
        b = self.run_all([0, 0] + [10] * 4, 1.0, 5_000)
        self.assertEqual(b["margin_clamped"].tolist(), [1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(b["maintenance"].iloc[3:], 800.0, rtol=1e-12)

    def test_through_zero(self):
        """At a close of 0 the dollars can't be read from the rate: those in force stay. A long's level below 0 acts
        though `liq_price` doesn't show it, and the dollars hold there too: 3,200 less 20 a point from 100 are 800 at
        -20."""
        b = self.run_all([100, 100, 30, 0, -19, -20, -20], 1.0, 3_200)
        np.testing.assert_allclose(b["maintenance"].iloc[1:5], 800.0, rtol=1e-12)
        self.assertEqual((b["exit_price"].iloc[5], b["exit_reason"].iloc[5]), (-20.0, LIQ))
        self.assertTrue(b["liq_price"].isna().all())

    def test_a_roll_near_zero(self):
        """Z26 closes at 30 and H27 at 60: the dollars hold on the roll's own bar, from a close where they are more
        than the contract is worth. The long at 30 with 1,500 has 800 left 35 points down: H27 at 25."""
        rows = [two(flat(30), flat(60))] * 4 + [two(flat(30), (60, 60, 20, 60))] + [two(flat(30), flat(60))] * 2
        b = self.run_all(None, 1.0, 1_500, rows)
        self.assertEqual(b["roll_new_price"].iloc[4], 60.0)
        self.assertEqual((b["exit_price"].iloc[4], b["exit_reason"].iloc[4]), (25.0, LIQ))

    def strategy(self, side, capital):
        @strategy(futures=nq(), size=contracts(3), capital=capital,
                  margin=Margin.per_contract(initial=1_000, maintenance=800))
        def hold(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=side)
        return hold

    def test_the_position_is_never_below_its_dollars(self):
        """Random walks around 0, both sides: after each close's level acts on the next bar, equity at a close is below
        the dollars only where the bar gapped there, and then the next open closes the position."""
        low = 0
        for seed in SEEDS:
            rng = np.random.default_rng(177_000 + seed)
            c = (120 + np.cumsum(rng.integers(-40, 41, 7))) * 0.25
            rows = []
            for k in range(7):
                o = c[k] + float(rng.integers(-8, 9)) * 0.25
                hi, lo = max(o, c[k]) + rng.integers(0, 9) * 0.25, min(o, c[k]) - rng.integers(0, 9) * 0.25
                rows.append(two((o, hi, lo, c[k]), (o, hi, lo, c[k])))
            side = [1.0, -1.0][seed % 2]
            with self.subTest(seed=seed):
                b = self.run_all(None, side, float(rng.integers(1_000, 1_800)), rows)
                held = b["position"] != 0.0
                low += int((held & (np.abs(c) < 40.0)).sum())
                if held.any():
                    np.testing.assert_allclose(b["maintenance"][held], 800.0, rtol=1e-12)
                    self.assertTrue((b["equity"][held] >= 800.0 - 1e-6).all())
        self.assertGreater(low, 40)

    def test_live_and_restores(self):
        """Live on a chain that falls through 40 and 0, restored on the other engine at every row."""
        prices = [60, 50, 39, 20, 0, -10, 15]
        chain = hand_chain([two(flat(p), flat(p + 1)) for p in prices])
        table = chain_table(chain)
        for side, capital in ((1.0, 12_000), (-1.0, 9_000), (1.0, 5_500)):
            s = self.strategy(side, capital)
            ref = quiet(s.backtest, chain, engine="python").bars[list(s.bar_columns)].to_numpy()
            for engine in ENGINES:
                with self.subTest(side=side, capital=capital, engine=engine):
                    lv, got = s.live(engine=engine, contracts=table), []
                    for i in range(len(chain)):
                        if i:
                            lv = weir.load_state(s, lv.state_bytes(), contracts=table,
                                                 engine=ENGINES[(ENGINES.index(engine) + i) % len(ENGINES)])
                        rows = range(chain.starts[i], chain.starts[i + 1])
                        bars = {chain.contracts[int(chain.k[j])]: {c: float(chain.values[c][j]) for c in wf.RAW}
                                for j in rows}
                        values = quiet(lv.update, float(chain.times[i]), bars=bars).values
                        got.append([values[c] for c in s.bar_columns])
                    self.assertTrue(same(np.array(got), ref))

    def entry_after_a_low_close(self, capital=900.0):
        @strategy(futures=nq(), size=contracts(1), capital=capital,
                  margin=Margin.per_contract(initial=850, maintenance=800))
        def dip(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=where(close <= 5.0, 1.0, 0.0))
        return dip

    def test_excursions_after_a_close_of_zero(self):
        """The entry at 10 follows a close of 0, and the same bar liquidates it at 5: 900 less 20 a point leave 800.
        `res.excursions()` rebuilds that level, from the dollars of the last close that isn't 0."""
        rows = [two(flat(p), flat(p)) for p in (30, 30, 0)] + [two((10, 10, 2, 4), flat(4))] + [two(flat(20), flat(20))] * 3
        chain, s = hand_chain(rows), self.entry_after_a_low_close()
        for engine in ENGINES:
            res = quiet(s.backtest, chain, engine=engine)
            self.assertEqual((res.bars["exit_price"].iloc[3], res.bars["exit_reason"].iloc[3]), (5.0, LIQ))
            first = quiet(res.excursions, res.futures.frame).iloc[0]
            self.assertEqual(first["mae"], 5.0)

    def test_excursions_near_zero(self):
        """Random chains with closes of exactly 0: each rebuilt level gives the fill the broker made, or
        `res.excursions()` raises."""
        after_zero = 0
        for seed in range(80):
            rng = np.random.default_rng(277_000 + seed)
            c = rng.choice([0.0, 0.0, 0.0, -2.0, 3.0, 30.0, 45.0], 7)
            rows = []
            for k in range(7):
                o = float(rng.choice([4.0, 10.0, 25.0]))
                hi, lo = max(o, c[k]) + rng.integers(0, 40) * 0.25, min(o, c[k]) - rng.integers(0, 60) * 0.25
                rows.append(two((o, hi, lo, c[k]), (o, hi, lo, c[k])))
            res = quiet(self.entry_after_a_low_close(float(rng.integers(860, 1_100))).backtest, hand_chain(rows))
            with self.subTest(seed=seed):
                quiet(res.excursions, res.futures.frame)
            b = res.bars
            same_bar = (b["exit_reason"].to_numpy() == LIQ) & ~np.isnan(b["entry_price"].to_numpy())
            after_zero += int((same_bar[1:] & (c[:-1] == 0.0)).sum())
        self.assertGreater(after_zero, 10)

    def test_ordinary_prices_keep_their_bits(self):
        """Where the dollars are less than the contract is worth, the new paths are never taken."""
        with mock.patch.object(engine_py.Broker, "_points_level", side_effect=AssertionError):
            b = quiet(self.strategy(1.0, 100_000).backtest,
                      hand_chain([two(flat(p), flat(p)) for p in (100, 100, 60, 41, 90, 90, 90)]), engine="python").bars
        self.assertEqual(b["position"].iloc[-1], 3.0)


class FromEntry(unittest.TestCase):
    def run_all(self, fields, side, prices, spread=0.0, tick=None, size=units(10), costs=None):
        T = Price if tick is None else Price(tick=tick)

        def rules(open: T, high: T, low: T, close: T, sig: Ratio) -> Orders:
            return Orders(entry=sig, **fields())
        n = len(prices)
        o = np.array(prices, dtype=float)
        df = pd.DataFrame({"open": o, "high": o + spread, "low": o - spread, "close": o, "sig": [side] + [0.0] * (n - 1)},
                          index=pd.date_range("2024-01-01", periods=n))
        s = Strategy(rules, "s", size=size, capital=1e5, costs=costs or Costs())
        ref = None
        for engine in ENGINES:
            b = quiet(s.backtest, df, engine=engine).bars
            ref = b if ref is None else ref
            self.assertTrue(bars_same(b, ref), engine)
            lv = s.live(engine=engine)
            got = []
            for i, r in enumerate(live_rows(s, df)):
                if i:
                    lv = weir.load_state(s, lv.state_bytes(), engine=ENGINES[i % len(ENGINES)])
                values = quiet(lv.update, **r).values
                got.append([values[c] for c in s.bar_columns])
            self.assertTrue(same(np.array(got), ref[list(s.bar_columns)].to_numpy()), engine)
        return ref

    def test_stops_and_targets(self):
        """10% of 10 against the trade for a stop and in its favour for a target, on both sides, off and on a grid."""
        for tick in (None, 0.25):
            for side, r, field, level in ((1.0, -0.125, "stop", -11.25), (-1.0, -0.125, "stop", -8.75),
                                          (1.0, 0.125, "target", -8.75), (-1.0, 0.125, "target", -11.25)):
                with self.subTest(tick=tick, side=side, field=field):
                    b = self.run_all(lambda: {field: from_entry(r)}, side, [-10.0] * 4, tick=tick)
                    self.assertEqual(b[field].iloc[1:].unique().tolist(), [level])
                    self.assertEqual(b["position"].iloc[-1], 10.0 * side)
                    b = self.run_all(lambda: {field: from_entry(r)}, side, [-10.0, -10.0, level, level], tick=tick)
                    self.assertEqual((b["exit_price"].iloc[2], b["exit_reason"].iloc[2]),
                                     (level, 1.0 if field == "stop" else 2.0))

    def test_a_trail(self):
        """12.5% of 8 behind the best price: -8, then -6."""
        b = self.run_all(lambda: {"stop": trail(from_entry(0.125))}, 1.0, [-8.0, -8.0, -6.0, -6.5])
        self.assertEqual(b["stop"].iloc[1:].tolist(), [-9.0, -7.0, -7.0])
        b = self.run_all(lambda: {"stop": trail(from_entry(0.125))}, -1.0, [-8.0, -8.0, -10.0, -9.5])
        self.assertEqual(b["stop"].iloc[1:].tolist(), [-7.0, -9.0, -9.0])

    def test_breakevens(self):
        """The trigger 12.5% of 8 in the trade's favour (-7) and the offset 6.25% (-7.5): the stop moves there once
        the price has been past the trigger, not before."""
        def fields():
            return {"stop": from_entry(-0.5), "breakeven": Breakeven(from_entry(0.125), moves="stop",
                                                                      offset=from_entry(0.0625))}
        b = self.run_all(fields, 1.0, [-8.0, -8.0, -7.25, -6.75, -6.75])
        self.assertEqual(b["stop"].iloc[1:].tolist(), [-12.0, -12.0, -7.5, -7.5])

        b = self.run_all(lambda: {"stop": trail(1.0, activate=from_entry(0.125))}, 1.0, [-8.0, -8.0, -7.25, -6.75])
        self.assertEqual(b["stop"].iloc[1:].tolist()[-1], -7.75)
        self.assertTrue(b["stop"].iloc[1:3].isna().all())

    def test_risk_sizing(self):
        """1,000 over a distance of 1.25: 800 units, the same below 0 as above."""
        for price in (10.0, -10.0):
            b = self.run_all(lambda: {"stop": from_entry(-0.125)}, 1.0, [price] * 3, size=risk(1_000.0))
            self.assertEqual(b["position"].iloc[-1], 800.0)

    def test_from_a_price_of_zero(self):
        """A fraction of 0 is 0: the level is the entry."""
        b = self.run_all(lambda: {"target": from_entry(0.125)}, 1.0, [1.0, 0.0, -1.0])
        self.assertEqual(b["target"].iloc[1], 0.0)

    def test_mirror(self):
        """A strategy at a price of -p is its mirror image at p: a long's levels below 0 are the negatives of a
        short's above it, bit for bit, on random fractions and prices."""
        rng = np.random.default_rng(175)
        for _ in range(40):
            p, r = float(rng.integers(1, 4000)) / 7.0, float(rng.integers(1, 90)) / 97.0
            for side in (1.0, -1.0):
                a = self.run_all(lambda: {"stop": from_entry(-r), "target": from_entry(r)}, side, [-p] * 3)
                b = self.run_all(lambda: {"stop": from_entry(-r), "target": from_entry(r)}, -side, [p] * 3)
                for c in ("stop", "target"):
                    self.assertEqual(a[c].iloc[1], -b[c].iloc[1])


if __name__ == "__main__":
    unittest.main()
