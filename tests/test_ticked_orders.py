"""Fixed-point order placement, fills, accounting and case-study parity."""

from __future__ import annotations

import inspect
import math
import unittest
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pandas as pd

from test_orders import ENGINES, naive_replay, ohlc, ref, same, st
from weir import (Bool, Costs, Orders, Price, Ratio, WeirError, contracts, diff, ema, from_entry,
                  limit, risk, strategy, where)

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

        for sign, at, stop, open_, low, high, expected_entry, expected_exit in [
            (1, 100.125, 99.125, 100.5, 100.25, 101, 100.25, 99.25),
            (1, -100.375, -101.375, -100, -100.25, -99.75, -100.25, -101.25),
            (-1, 100.125, 101.125, 100, 99.75, 100.25, 100.25, 101.25),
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

        for sign, stop, target in [(1, 63.0, 65.25), (-1, 65.25, 63.0)]:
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
            self.assertEqual(res.bars["entry_qty"].iloc[1], 10/0.75)
            self.assertEqual(res.bars["stop"].iloc[1], 99.25)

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

        df = bars([(65, 65, 65, 65), (64.25, 64.25, 62.75, 63.75), (63.75, 64, 63.75, 64)], [1, 0, 0])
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
