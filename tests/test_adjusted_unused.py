"""``adjusted()`` called and its result not used: the actions table is still an input, which only IR 18 or later can declare."""

import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import (Events, Orders, Price, Ratio, Time, Weights, adjusted, fillna, hour, lag, portfolio, signal,  # noqa: E402
                  strategy, units, where)

T = pd.date_range("2024-06-03", periods=6, freq="1D", tz="UTC")
PX = np.array([100.0, 101.0, 102.0, 51.0, 52.0, 53.0])
BARS = pd.DataFrame({"open": PX, "high": PX + 1.0, "low": PX - 1.0, "close": PX}, index=T)
ACTIONS = pd.DataFrame({"known_at": [T[1]], "effective": [T[3]], "split": [2.0], "cash": [0.0], "roll": [1.0]})
RATES = pd.DataFrame({"known_at": [T[2]], "x": [0.5]})


@signal
def plain(t: Time, close: Price) -> Price:
    adjusted(close)
    return close


@signal
def with_events(t: Time, close: Price, e: Events(x=Ratio, bar="1D")) -> Ratio:
    adjusted(close)
    return fillna(e.x, 0.0)


@strategy(size=units(10))
def trades(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
    adjusted(close)
    return Orders(where(close > 0.0 * close, 1.0, 0.0))


@signal
def with_the_hour(t: Time, close: Price) -> Ratio:
    adjusted(close)
    return hour(t, "America/New_York") + close / close


@strategy(size=units(10), splits=True)
def rescales(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
    adjusted(close)
    return Orders(where(close > 0.0 * close, 1.0, 0.0))


@strategy(size=units(10), splits=True, sleeves=2)
def rescales_panel(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
    adjusted(close)
    return Orders(where(close > 0.0 * close, 1.0, 0.0))


@signal
def returns(t: Time, close: Price) -> Ratio:
    a = adjusted(close)
    return a / lag(a, 1)


@portfolio(splits=True)
def weights_split(t: Time, open: Price, close: Price) -> Weights:
    adjusted(close)
    return Weights(where(close > 0.0 * close, 0.5, 0.0))


@portfolio
def weights(t: Time, open: Price, close: Price) -> Weights:
    adjusted(close)
    return Weights(where(close > 0.0 * close, 0.5, 0.0))


def bits(result):
    return np.asarray(getattr(result, "bars", result), dtype=np.float64).tobytes()


@unittest.skipUnless(weir.engine() == "rust", "Rust engine not built")
class UnusedAdjusted(unittest.TestCase):
    def test_rust_gives_what_python_gives(self):
        long = pd.concat([BARS.assign(instrument=n) for n in "AB"]).set_index("instrument", append=True).sort_index()
        for program, data, more in ((plain, BARS, {}), (with_events, BARS, {"e": RATES}), (trades, BARS, {}),
                                    (with_the_hour, BARS, {}), (rescales, BARS, {}),
                                    (weights, long[["open", "close"]], {"actions": ACTIONS.assign(instrument="A")})):
            more = {"actions": ACTIONS, **more}
            with self.subTest(program=program.name):
                want = bits(program.backtest(data, engine="python", **more))
                self.assertEqual(bits(program.backtest(data, engine="rust", **more)), want)
                self.assertEqual(bits(program.backtest(data, **more)), want)

    def test_live(self):
        for program in (plain, trades, with_the_hour, rescales):
            want = bits(program.backtest(BARS, actions=ACTIONS))
            for engine in ("python", "rust"):
                with self.subTest(program=program.name, engine=engine):
                    self.assertEqual(bits(program.live(engine=engine).warmup(BARS, actions=ACTIONS)), want)

    def test_with_splits_it_rescales_as_without_the_call(self):
        @strategy(size=units(10), splits=True)
        def without(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(where(close > 0.0 * close, 1.0, 0.0))
        long = pd.concat([BARS.assign(instrument=n) for n in "AB"]).set_index("instrument", append=True).sort_index()
        acts = ACTIONS.assign(instrument="A")
        for engine in ("python", "rust"):
            res = rescales.backtest(BARS, actions=ACTIONS, engine=engine)
            self.assertEqual(res.bars["position"].tolist()[-1], 20.0)
            self.assertEqual(bits(res), bits(without.backtest(BARS, actions=ACTIONS, engine=engine)))
            live = rescales.live(engine=engine)
            live.event("actions", known_at=T[1], effective=T[3], split=2.0)
            got = [live.update(t=t, **BARS.loc[t].to_dict()).values["equity"] for t in T]
            self.assertEqual(got, res.bars["equity"].tolist())
            panel = rescales_panel.backtest(long, actions=acts, engine=engine)
            self.assertEqual(panel["A"].bars["position"].tolist()[-1], 20.0)
            warm = rescales_panel.live(universe=[], engine=engine).warmup(long.assign(_delist=0.0), actions=acts)
            self.assertEqual(bits(warm), bits(panel))

    def test_a_push_is_taken_as_without_the_call(self):
        """The result isn't used, so the pushes are only the broker's: in any order of `known_at`, with times as text, and
        for an instrument not added yet."""
        later = {"known_at": T[2], "effective": T[5], "split": 3.0}
        for engine in ("python", "rust"):
            for name, pushes in (("known earlier", [later, {"known_at": T[1], "effective": T[3], "split": 2.0}]),
                                 ("text", [{"known_at": "2024-06-04T00:00Z", "effective": "2024-06-06T00:00Z",
                                            "split": 2.0}, later])):
                with self.subTest(engine=engine, push=name):
                    live = rescales.live(engine=engine)
                    for push in pushes:
                        live.event("actions", **push)
                    for t in T:
                        live.update(t=t, **BARS.loc[t].to_dict())
                    self.assertEqual(live.log["_split"].tolist(), [1.0, 1.0, 1.0, 2.0, 1.0, 3.0])
            with self.subTest(engine=engine, push="not added"):
                live = weights_split.live(universe=["A"], engine=engine)
                live.event("actions", "B", known_at=T[1], effective=T[3], split=2.0)
                live.add("B")
                for t in T:
                    live.update(t, {n: BARS.loc[t, ["open", "close"]].to_dict() for n in "AB"})
                self.assertEqual(live.log["_split"].unstack()["B"].tolist(), [1.0, 1.0, 1.0, 2.0, 1.0, 1.0])

    def test_state_moves_between_the_engines(self):
        for program in (plain, trades, rescales):
            want = bits(program.backtest(BARS, actions=ACTIONS))
            first = program.live(engine="python")
            head = bits(first.warmup(BARS.iloc[:2], actions=ACTIONS))
            live = weir.load_state(program, first.state_bytes(), engine="rust")
            self.assertEqual(head + bits(live.warmup(BARS.iloc[2:], actions=ACTIONS.iloc[:0])), want)

    def test_a_saved_file_loads_in_the_engine(self):
        from weir import engine_rust
        with tempfile.TemporaryDirectory() as d:
            for program in (plain, with_events, trades, weights, with_the_hour, rescales):
                with self.subTest(program=program.name):
                    path = os.path.join(d, "p.weir")
                    program.save(path)
                    with open(path) as f:
                        engine_rust.RustProgram(program.ir, f.read())


class PendingActions(unittest.TestCase):
    def test_a_warmup_refuses_what_a_backtest_does_on_both_engines(self):
        """More than 8 actions announced and not yet effective: the Python engine's warmup took them."""
        many = pd.DataFrame({"known_at": [T[0]] * 9, "effective": [T[5]] * 9, "split": [2.0] * 9, "cash": 0.0,
                             "roll": 1.0})
        for engine in ["python"] + (["rust"] if weir.engine() == "rust" else []):
            with self.subTest(engine=engine):
                with self.assertRaisesRegex(ValueError, "more than 8 actions"):
                    returns.backtest(BARS, actions=many, engine=engine)
                live = returns.live(engine=engine)
                before = live.state_bytes()
                with self.assertRaisesRegex(ValueError, "more than 8 actions"):
                    live.warmup(BARS, actions=many)
                self.assertEqual(live.state_bytes(), before)
                live.reserve_actions(9)
                live.warmup(BARS, actions=many)


if __name__ == "__main__":
    unittest.main()
