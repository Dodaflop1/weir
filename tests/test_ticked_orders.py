"""Fixed-point order placement, fills, accounting and case-study parity."""

from __future__ import annotations

import inspect
import math
import unittest
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pandas as pd

from test_guarantees import same
from test_orders import ENGINES, naive_replay, ohlc, ref, st
from weir import (Bool, Costs, Orders, Price, Ratio, WeirError, contracts, diff, ema, from_entry,
                  limit, risk, strategy, where)
from weir.ticks import level_to_ticks

QUARTER = Price(tick="0.25")
CENT = Price(tick="0.01")
OHLC = ["open", "high", "low", "close"]


def bars(prices, entry, **cols):
    return pd.DataFrame({**dict(zip(OHLC, np.array(prices).T)), "entry": entry, **cols})


def count(price, tick):
    n = round(Fraction(float(price)) / tick)
    if float(n * tick) != price:
        raise AssertionError(f"{price!r} is off the {tick} grid")
    return n


class TickedOrders(unittest.TestCase):
    def test_half_tick_limits_and_stops(self):
        @strategy
        def orders(open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER, entry: Ratio,
                   at: Price, stop: Price) -> Orders:
            return Orders(entry=entry, entry_type=limit(at), stop=stop, frozen=True)

        # A buy limit and a sell stop round down, a sell limit and a buy stop up (D7).
        for sign, at, stop, open_, low, high, expected_entry, expected_exit in [
            (1, 100.125, 99.125, 100.5, 100, 101, 100, 99),
            (1, -100.375, -101.375, -100, -100.5, -99.75, -100.5, -101.5),
            (-1, 100.125, 101.125, 100, 99.75, 100.25, 100.25, 101.25),
            (-1, -100.375, -99.375, -100.5, -100.75, -100.25, -100.25, -99.25),
        ]:
            hit = (expected_entry, expected_exit if sign < 0 else expected_entry,
                   expected_exit if sign > 0 else expected_entry, expected_exit)
            df = bars([(open_, high, low, open_), (open_, high, low, open_), hit],
                      [sign, 0, 0], at=at, stop=stop)
            for engine in ENGINES:
                with self.subTest(sign=sign, at=at, engine=engine):
                    result = orders.backtest(df, engine=engine)
                    self.assertEqual(result.bars["entry_limit"].iloc[0], expected_entry)
                    self.assertEqual(result.trades["entry_price"].tolist(), [expected_entry])
                    self.assertEqual(result.trades["exit_price"].tolist(), [expected_exit])
                    self.assertEqual(result.trades["reason"].tolist(), ["stop"])

    def test_relative_levels_round_on_both_sides(self):
        @strategy
        def bracket(open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER, entry: Ratio) -> Orders:
            return Orders(entry=entry, stop=from_entry(-9/512), target=from_entry(9/512), frozen=True)

        # 64 * (1 -/+ 9/512) = 62.875 and 65.125, half a tick off the grid: a long's
        # sell stop rounds down and its sell limit up, a short's buy stop up and buy limit down.
        for sign, stop, target in [(1, 62.75, 65.25), (-1, 65.25, 62.75)]:
            hit = (64, max(64, target), min(64, target), 64)
            df = bars([(64, 64, 64, 64), (64, 64, 64, 64), hit], [sign, 0, 0])
            for engine in ENGINES:
                with self.subTest(sign=sign, engine=engine):
                    result = bracket.backtest(df, engine=engine)
                    self.assertEqual(result.bars["stop"].iloc[1], stop)
                    self.assertEqual(result.bars["target"].iloc[1], target)
                    self.assertEqual(result.trades["exit_price"].tolist(), [target])
                    self.assertEqual(result.trades["reason"].tolist(), ["target"])

    def test_frozen_and_trailing_levels_are_placed_on_different_bars(self):
        def compile_orders(frozen):
            @strategy
            def orders(open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER,
                       entry: Ratio, stop: QUARTER, target: Price) -> Orders:
                return Orders(entry=entry, stop=stop, target=target, frozen=frozen)

            return orders

        df = bars([(100, 100, 100, 100)] * 4, [1, 0, 0, 0],
                  stop=[98, 97, 96, 95], target=[101.125, 102.125, 103.125, np.nan])
        for engine in ENGINES:
            for frozen, stop, target in [(True, [98]*3, [101.25]*3),
                                         (False, [97, 96, 96], [102.25, 103.25, 103.25])]:
                with self.subTest(engine=engine, frozen=frozen):
                    sig = compile_orders(frozen)
                    values = sig.backtest(df, engine=engine).bars
                    self.assertEqual(values["stop"].iloc[1:].tolist(), stop)
                    self.assertEqual(values["target"].iloc[1:].tolist(), target)
                    live = sig.live(engine=engine)
                    updates = [live.update(**row) for row in df.to_dict("records")]
                    self.assertEqual([x.intents[-1]["price"] for x in updates[1:]], target)

    def test_tick_costs_and_money_units(self):
        def compile_orders(costs):
            @strategy(costs=costs, size=contracts(2, point_value=20))
            def orders(open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER,
                       entry: Ratio, leave: Bool) -> Orders:
                return Orders(entry=entry, exit=leave)

            return orders

        df = bars([(100, 100, 100, 100), (100, 101, 100, 101), (101, 101, 101, 101)],
                  [1, 0, 0], leave=[0, 1, 0])
        costs = Costs(slippage_ticks=2, half_spread_ticks=1, commission_per_unit=0.5, commission_pct=0.1)
        priced = replace(costs, slippage_ticks=0, half_spread_ticks=0, slippage=0.5, half_spread=0.25)
        for engine in ENGINES:
            ticked = compile_orders(costs).backtest(df, engine=engine)
            self.assertTrue(same(ticked.bars, compile_orders(priced).backtest(df, engine=engine).bars))
            self.assertEqual(ticked.trades["entry_price"].tolist(), [100.75])
            self.assertEqual(ticked.trades["exit_price"].tolist(), [100.25])
            entry_comm = (2 * 20) * 100.75 * 0.001 + 1
            exit_comm = (2 * 20) * 100.25 * 0.001 + 1
            self.assertEqual(ticked.equity.iloc[1], (10_000 - entry_comm) + 10)
            self.assertEqual(ticked.trades["pnl"].iloc[0], (-20 - exit_comm) - entry_comm)

    def test_risk_uses_placed_stop(self):
        @strategy(size=risk(10))
        def orders(open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER, entry: Ratio) -> Orders:
            return Orders(entry=entry, stop=99.125, frozen=True)

        df = bars([(100, 100, 100, 100)]*2, [1, 0])
        for engine in ENGINES:
            res = orders.backtest(df, engine=engine)
            self.assertEqual(res.bars["entry_qty"].iloc[1], 10/1.0)  # the sell stop rounds down to 99
            self.assertEqual(res.bars["stop"].iloc[1], 99.0)

    def test_cent_move_uses_tick_difference_for_equity_and_pnl(self):
        @strategy(size=contracts(3, point_value=7.25))
        def orders(open: CENT, high: CENT, low: CENT, close: CENT, entry: Ratio, leave: Bool) -> Orders:
            return Orders(entry=entry, exit=leave)

        df = bars([(100.01, 100.01, 100.01, 100.01), (100.01, 100.02, 100.01, 100.02),
                   (100.02, 100.02, 100.02, 100.02)], [1, 0, 0], leave=[0, 1, 0])
        for engine in ENGINES:
            res = orders.backtest(df, engine=engine)
            self.assertEqual(res.trades["pnl"].iloc[0], (3 * 7.25) / 100)
            self.assertEqual(res.equity.iloc[1], 10_000 + (3 * 7.25) / 100)

    def test_ticked_limit_and_relative_break_even(self):
        @strategy
        def orders(open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER, entry: Ratio) -> Orders:
            return Orders(entry=entry, entry_type=limit(close - 1), target=66,
                          breakeven=from_entry(-9/512), frozen=True)

        # the trigger, 64 * (1 - 9/512) = 62.875, is reached by a fall: it rounds down to 62.75
        df = bars([(65, 65, 65, 65), (64.25, 64.25, 62.5, 63.75), (63.75, 64, 63.75, 64)], [1, 0, 0])
        for engine in ENGINES:
            res = orders.backtest(df, engine=engine)
            self.assertEqual(res.bars["entry_limit"].iloc[0], 64)
            self.assertEqual(res.bars["target"].iloc[1], 64)
            self.assertEqual(res.trades["entry_price"].tolist(), [64])
            self.assertEqual(res.trades["exit_price"].tolist(), [64])

    def test_overflowing_fill_leaves_position_unchanged(self):
        P = Price(tick=1)

        @strategy(costs=Costs(slippage_ticks=1))
        def orders(open: P, high: P, low: P, close: P, entry: Ratio) -> Orders:
            return Orders(entry=entry)

        high = 2**53
        df = bars([(1, 1, 1, 1), (high, high, high, high), (2, 2, 2, 2)], [1, 1, 0])
        for engine in ENGINES:
            with self.subTest(engine=engine):
                with self.assertWarnsRegex(RuntimeWarning, r"1 result\(s\).*row 1"):
                    batch = orders.backtest(df, engine=engine)
                live = orders.live(engine=engine)
                self.assertTrue(same(live.warmup(df).bars, batch.bars))
                self.assertEqual(live.overflowed, 1)
                self.assertTrue(math.isnan(batch.bars["entry_price"].iloc[1]))
                self.assertEqual(batch.bars["entry_price"].iloc[2], 3)


class TickedStrategyParity(unittest.TestCase):
    def test_random_prices_fills_and_replay(self):
        n = 0
        tick = CENT.tick
        for seed in range(10):
            rng = np.random.default_rng(seed)
            adverse = int(rng.integers(0, 4))
            distance = float(rng.uniform(0.002, 0.012))
            use_limit = seed % 2 == 0

            @strategy(costs=Costs(slippage_ticks=adverse))
            def orders(open: CENT, high: CENT, low: CENT, close: CENT) -> Orders:
                entry = where(diff(close) > 1, 1.0, where(diff(close) < -1, -1.0, 0.0))
                return Orders(entry=entry, stop=from_entry(-distance), target=from_entry(distance * 1.5),
                              entry_type=limit(ema(close, 3)) if use_limit else "market", frozen=seed % 3 == 0)

            df = ohlc(T=430, seed=777 + seed, nan_rate=0.008, tick=float(tick))
            tick_bars = (df[OHLC] / float(tick)).round()
            py = orders.backtest(df, engine="python").bars
            for engine in ENGINES:
                with self.subTest(seed=seed, engine=engine):
                    result = orders.backtest(df, engine=engine)
                    self.assertTrue(same(py, result.bars))
                    self.assertTrue(same(result.bars, orders.live(engine=engine).warmup(df).bars))
                    live = orders.live(engine=engine)
                    steps = [live.update(*row) for row in df[OHLC].to_numpy()]
                    self.assertTrue(same(result.bars, pd.DataFrame(x.values for x in steps)))
                    for name in ("avg_price", "entry_price", "exit_price", "stop", "target", "entry_limit"):
                        for price in result.bars[name].dropna():
                            count(price, tick)
                    replay_steps = []
                    for step in steps:
                        intents = [dict(x, price=count(x["price"], tick)) if "price" in x else x for x in step.intents]
                        replay_steps.append(replace(step, intents=intents))
                    replay = naive_replay(tick_bars, replay_steps, adverse)
                    trades = result.trades
                    expected = [(i, s, count(a, tick), j, count(b, tick), why)
                                for i, s, a, j, b, why in zip(trades.entry_bar, trades.side, trades.entry_price,
                                                              trades.exit_bar, trades.exit_price, trades.reason)]
                    self.assertEqual(replay, expected)
                    n += len(expected)
        self.assertGreater(n, 120)

    def test_momentum_and_control_against_rounded_oracle(self):
        sample = ohlc(T=4000, seed=98, tick=0.25)
        untyped, _ = st.momentum_strategy()
        momentum, control = st.momentum_strategy(fixed_point=True)
        self.assertTrue(untyped.ir.to_text().startswith("weir-ir 4\n"))
        self.assertTrue(momentum.ir.to_text().startswith("weir-ir 5\n"))
        fake = np.zeros(len(sample))
        fake[10::16] = 1
        stop = sample["close"].to_numpy() - 1.25
        for sig, overrides in [(momentum, {}), (control, {"setup": fake, "stop": stop})]:
            oracle = ref.run_momentum(sample, round_levels=True, override=(fake, stop) if overrides else None)
            self.assertGreater(len(oracle[1]), 4)
            for engine in ENGINES:
                with self.subTest(engine=engine, strategy=sig.name):
                    got = sig.backtest(sample, engine=engine, **overrides)
                    self.assertTrue(same(got.equity, oracle[0]))
                    np.testing.assert_array_equal(got.trades["pnl"], oracle[1])
        # with_entries recompiles a factory whose postponed price annotation is local.
        self.assertEqual(momentum.with_entries().inputs[0][1], QUARTER)


# TradingView's broker, checked on SPY 1h and NDX at tick 0.01 (LUC-28): each level
# rounds the way price must move to reach it, so it fills only where the unrounded
# order would have. (kind, asked, filled); the first three are ties or near-ties.
TRADINGVIEW = [
    ("buy stop", 718.755, 718.76),
    ("buy stop", 718.845, 718.85),
    ("buy stop", 26247.763, 26247.77),
    ("buy limit", 718.645, 718.64),
    ("sell limit", 718.843, 718.85),
    ("sell stop", 718.647, 718.64),
]
UP = {"buy stop": True, "sell limit": True, "buy limit": False, "sell stop": False}


class DirectionalLevelRounding(unittest.TestCase):
    """D7: a buy stop or sell limit rounds up, a buy limit or sell stop down."""

    def test_level_to_ticks(self):
        for kind, asked, filled in TRADINGVIEW:
            with self.subTest(kind=kind, asked=asked):
                self.assertEqual(level_to_ticks(asked, 1, 100, UP[kind]), count(filled, CENT.tick))
        for up in (True, False):
            # on the grid, or a few ulps off it after float arithmetic: no tick is lost or gained
            for value, ticks in [(718.65, 71865), (100.22999999999999, 10023), (106.47000000000001, 10647),
                                 (-0.0, 0), (-100.25, -10025)]:
                self.assertEqual(level_to_ticks(value, 1, 100, up), ticks)
        self.assertEqual(level_to_ticks(-718.645, 1, 100, True), -71864)
        self.assertEqual(level_to_ticks(-718.645, 1, 100, False), -71865)
        self.assertTrue(math.isnan(level_to_ticks(math.nan, 1, 100, True)))
        # against exact arithmetic, away from the snap window
        rng = np.random.default_rng(28)
        for value, digits in zip(rng.uniform(-1e5, 1e5, 2000), rng.integers(0, 6, 2000)):
            value = round(float(value), int(digits))
            exact = Fraction(float(value)) * 100
            if abs(exact - round(exact)) < Fraction(1, 2**20):
                continue
            for up in (True, False):
                want = math.ceil(exact) if up else math.floor(exact)
                self.assertEqual(level_to_ticks(float(value), 1, 100, up), want)

    def _check(self, sig, df, expect, columns):
        for engine in ENGINES:
            with self.subTest(sig=sig.name, engine=engine):
                result = sig.backtest(df, engine=engine)
                for name, row, value in expect:
                    self.assertEqual(result.bars[name].iloc[row], value, (name, row))
                self.assertTrue(same(result.bars[columns], sig.live(engine=engine).warmup(df).bars[columns]))

    def test_brackets_and_limit_entries_on_both_sides(self):
        @strategy
        def brackets(open: CENT, high: CENT, low: CENT, close: CENT, entry: Ratio,
                     stop: Price, target: Price) -> Orders:
            return Orders(entry=entry, stop=stop, target=target, frozen=True)

        @strategy
        def limits(open: CENT, high: CENT, low: CENT, close: CENT, entry: Ratio, at: Price) -> Orders:
            return Orders(entry=entry, entry_type=limit(at))

        tv = {(kind, asked): filled for kind, asked, filled in TRADINGVIEW}
        flat = [(718.70,) * 4] * 2
        # a long's stop is a sell stop and its target a sell limit; a short's a buy stop and a buy limit
        for side, stop, target, mid in [
            (1, ("sell stop", 718.647), ("sell limit", 718.843), 718.70),
            (1, ("sell stop", 718.645), ("sell limit", 718.755), 718.70),   # ties
            (1, ("sell stop", 718.60), ("sell limit", 718.80), 718.70),      # on the grid
            (-1, ("buy stop", 718.755), ("buy limit", 718.645), 718.70),
            (-1, ("buy stop", 718.845), ("buy limit", 718.653), 718.70),
            (-1, ("buy stop", 26247.763), ("buy limit", 26200.005), 26230.0),
        ]:
            want = []
            for kind, asked in (stop, target):
                exact = Fraction(asked) * 100
                filled = tv.get((kind, asked), float((math.ceil(exact) if UP[kind] else math.floor(exact)) / 100))
                want.append(filled)
            df = bars([(mid,) * 4] * 2, [side, 0], stop=stop[1], target=target[1])
            self._check(brackets, df, [("stop", 1, want[0]), ("target", 1, want[1])], ["stop", "target"])
        # a long enters with a buy limit, a short with a sell limit
        for side, asked, filled in [(1, 718.645, 718.64), (-1, 718.843, 718.85), (1, 718.651, 718.65),
                                    (-1, 718.645, 718.65), (1, 718.65, 718.65), (-1, 718.65, 718.65)]:
            self._check(limits, bars(flat, [side, 0], at=asked), [("entry_limit", 0, filled)], ["entry_limit"])

    def test_trailing_levels_round_each_bar(self):
        @strategy
        def trail(open: CENT, high: CENT, low: CENT, close: CENT, entry: Ratio, stop: Price,
                  target: Price) -> Orders:
            return Orders(entry=entry, stop=stop, target=target)

        flat = [(718.70,) * 4] * 4
        for side, stops, targets, want_stops, want_targets in [
            (1, [718.647, 718.655, 718.661, 718.669], [718.843, 718.845, 718.851, 718.80],
             [718.65, 718.66, 718.66], [718.85, 718.86, 718.80]),
            (-1, [718.755, 718.751, 718.749, 718.742], [718.645, 718.643, 718.639, 718.60],
             [718.76, 718.75, 718.75], [718.64, 718.63, 718.60]),
        ]:
            df = bars(flat, [side, 0, 0, 0], stop=stops, target=targets)
            # the position opens at bar 1; a trailing level is placed at each close from then on,
            # from that bar's value
            expect = [("stop", i, s) for i, s in enumerate(want_stops, 1)]
            expect += [("target", i, t) for i, t in enumerate(want_targets, 1)]
            self._check(trail, df, expect, ["stop", "target"])

    def test_break_even_trigger_is_reached_by_a_fall_for_a_long(self):
        @strategy
        def be(open: CENT, high: CENT, low: CENT, close: CENT, entry: Ratio, trigger: Price) -> Orders:
            return Orders(entry=entry, target=from_entry(0.01), breakeven=trigger, frozen=True)

        # long: 718.655 rounds down to 718.65, and a low of 718.65 does not trade below it;
        # short: 718.741 rounds up to 718.75, and a high of 718.75 does not trade above it.
        for side, trigger, touch, beyond in [(1, 718.655, 718.65, 718.64), (-1, 718.741, 718.75, 718.76)]:
            near = (718.70, max(718.70, touch), min(718.70, touch), 718.70)
            far = (718.70, max(718.70, beyond), min(718.70, beyond), 718.70)
            df = bars([(718.70,) * 4, near, far], [side, 0, 0], trigger=trigger)
            target = 725.89 if side > 0 else 711.51  # 718.70 * (1 +/- 0.01) = 725.887 up, 711.513 down
            self._check(be, df, [("target", 1, target), ("target", 2, 718.70)], ["target"])

    def test_float_noise_from_entry_snaps_to_the_grid(self):
        @strategy
        def noisy(open: CENT, high: CENT, low: CENT, close: CENT, entry: Ratio, r_stop: Ratio,
                  r_target: Ratio) -> Orders:
            return Orders(entry=entry, stop=from_entry(r_stop), target=from_entry(r_target), frozen=True)

        # 102.80 * (1 - 0.025) is 100.22999999999999 and 101.40 * (1 + 0.05) is 106.47000000000001:
        # flooring or ceiling the noise would lose or add a whole tick.
        for side, avg, r_stop, r_target, stop, target in [
            (1, 102.80, -0.025, 0.25, 100.23, 128.5),
            (1, 101.40, -0.25, 0.05, 76.05, 106.47),
            (-1, 101.40, -0.05, 0.25, 106.47, 76.05),
            (-1, 102.80, -0.25, 0.025, 128.5, 100.23),
        ]:
            df = bars([(avg,) * 4] * 2, [side, 0], r_stop=r_stop, r_target=r_target)
            self._check(noisy, df, [("stop", 1, stop), ("target", 1, target)], ["stop", "target"])

    def test_ticked_levels_are_used_as_they_are(self):
        @strategy
        def ticked(open: CENT, high: CENT, low: CENT, close: CENT, entry: Ratio, stop: CENT,
                   target: CENT, at: CENT) -> Orders:
            return Orders(entry=entry, stop=stop, target=target, entry_type=limit(at), frozen=True)

        for side in (1, -1):
            df = bars([(718.70,) * 4] * 2, [side, 0], stop=718.65, target=718.75, at=718.70)
            self._check(ticked, df, [("entry_limit", 0, 718.70), ("stop", 1, 718.65),
                                     ("target", 1, 718.75)], ["stop", "target"])


class TickedStrategyDiagnostics(unittest.TestCase):
    def test_mixed_ohlc_and_level_ticks(self):
        def prices(open: QUARTER, high: CENT, low: QUARTER, close: QUARTER):
            return Orders(0)

        def levels(open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER, wrong: CENT):
            return Orders(1, stop=wrong, target=1.25)

        for fn, span, hint in [(prices, "CENT", "same price annotation"), (levels, "CENT", "retick")]:
            with self.subTest(case=fn.__name__), self.assertRaises(WeirError) as raised:
                strategy(fn)
            self.assertEqual(raised.exception.codes, ["W0405"])
            diagnostic = raised.exception.diagnostics[0]
            source, first = inspect.getsourcelines(fn)
            loc = diagnostic.loc
            self.assertEqual(source[loc.lineno - first][loc.col:loc.end_col], span)
            self.assertIn(hint, diagnostic.help[0])

    def test_invalid_costs(self):
        for costs in (Costs(slippage=0.125), Costs(slippage_ticks=0.5), Costs(half_spread=0.01),
                      Costs(half_spread_ticks=np.inf), Costs(slippage=0.25, slippage_ticks=1)):
            with self.subTest(costs=costs), self.assertRaises(WeirError) as raised:
                @strategy(costs=costs)
                def orders(open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER):
                    return Orders(0)
            self.assertEqual(raised.exception.codes, ["W0405"])
            self.assertIn("whole-tick", raised.exception.diagnostics[0].message)
            self.assertIn("_ticks=<integer>", raised.exception.diagnostics[0].help[0])

        with self.assertRaisesRegex(WeirError, "tick-based costs need ticked strategy prices"):
            @strategy(costs=Costs(slippage_ticks=1))
            def untyped(open: Price, high: Price, low: Price, close: Price):
                return Orders(0)


if __name__ == "__main__":
    unittest.main()
