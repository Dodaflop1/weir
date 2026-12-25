"""``adjusted()`` called and its result not used: the actions table is still an input, which only IR 18 declares."""

import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import (Events, Orders, Price, Ratio, Time, Weights, adjusted, fillna, portfolio, signal, strategy,  # noqa: E402
                  units, where)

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
                                    (weights, long[["open", "close"]], {"actions": ACTIONS.assign(instrument="A")})):
            more = {"actions": ACTIONS, **more}
            with self.subTest(program=program.name):
                want = bits(program.backtest(data, engine="python", **more))
                self.assertEqual(bits(program.backtest(data, engine="rust", **more)), want)
                self.assertEqual(bits(program.backtest(data, **more)), want)

    def test_live(self):
        for program in (plain, trades):
            want = bits(program.backtest(BARS, actions=ACTIONS))
            for engine in ("python", "rust"):
                with self.subTest(program=program.name, engine=engine):
                    self.assertEqual(bits(program.live(engine=engine).warmup(BARS, actions=ACTIONS)), want)

    def test_a_saved_file_loads_in_the_engine(self):
        from weir import engine_rust
        with tempfile.TemporaryDirectory() as d:
            for program in (plain, with_events, trades, weights):
                with self.subTest(program=program.name):
                    path = os.path.join(d, "p.weir")
                    program.save(path)
                    with open(path) as f:
                        engine_rust.RustProgram(program.ir, f.read())


if __name__ == "__main__":
    unittest.main()
