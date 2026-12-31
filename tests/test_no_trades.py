"""``trades`` with no trades: the columns, and their types, of a table with some."""

import os
import re
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

import weir
from weir import Capacity, Orders, Price, Ratio, Volume, contracts, strategy, units

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from test_futures_roll import P, hand_case_rows, hand_chain, nq  # noqa: E402
ENGINES = ("python", "rust") if weir.engine() == "rust" else ("python",)
N = 30
CLOSE = 100.0 + np.random.default_rng(3).normal(size=N).cumsum()
TIMES = {
    "UTC": pd.date_range("2024-01-02", periods=N, freq="h", tz="UTC"),
    "New York": pd.date_range("2024-01-02", periods=N, freq="h", tz="America/New_York"),
    "no time zone": pd.date_range("2024-01-02", periods=N, freq="h"),
}


def data(index, trade):
    go = np.resize([1.0, 0.0, -1.0, 0.0], N) if trade else np.zeros(N)
    return pd.DataFrame({"open": CLOSE, "high": CLOSE + 1, "low": CLOSE - 1, "close": CLOSE, "volume": 1e6, "go": go},
                        index=index)


def panel(index, trade):
    d = data(index, trade)
    return pd.concat({"A": d, "B": d}).swaplevel().sort_index()


def make(**kw):
    @strategy(size=units(1), capital=1000.0, **kw)
    def s(open: Price, high: Price, low: Price, close: Price, volume: Volume, go: Ratio) -> Orders:
        return Orders(entry=go > 0, exit=go < 0)
    return s


class NoTrades(unittest.TestCase):
    def check(self, empty, full):
        self.assertEqual(len(empty), 0)
        self.assertGreater(len(full), 0)
        self.assertEqual(list(empty.columns), list(full.columns))
        self.assertIn("entry_time", empty.columns)
        self.assertEqual(empty.dtypes.to_dict(), full.dtypes.to_dict())
        for parts in ([empty, full], [full, empty]):
            pd.testing.assert_frame_equal(pd.concat(parts), full)

    def test_the_columns_and_types_of_a_full_table(self):
        for name, index in TIMES.items():
            for kw in ({}, {"capacity": Capacity(max_participation=0.1)}):
                for engine in ENGINES:
                    with self.subTest(name, engine=engine, **kw):
                        d, f = data(index, False), data(index, True)
                        empty, full = (make(**kw).backtest(x, engine=engine) for x in (d, f))
                        self.check(empty.trades, full.trades)
                        self.assertEqual(empty.trades["entry_time"].dtype, index.dtype)
                        self.check(empty.excursions(d), full.excursions(f))
                    with self.subTest(name, engine=engine, sleeves=2, **kw):
                        d, f = panel(index, False), panel(index, True)
                        empty, full = (make(sleeves=2, **kw).backtest(x, engine=engine) for x in (d, f))
                        self.check(empty.trades, full.trades)
                        self.assertEqual(empty.trades["exit_time"].dtype, index.dtype)
                        self.check(empty.excursions(d), full.excursions(f))
                        self.check(empty["A"].trades, full["A"].trades)

    def test_after_a_warmup(self):
        for engine in ENGINES:
            with self.subTest(engine):
                live = make().live(engine=engine)
                self.check(live.warmup(data(TIMES["UTC"], False)).trades,
                           make().backtest(data(TIMES["UTC"], True)).trades)

    def test_names_that_are_not_text(self):
        for names in ((1, 2), (("A", "x"), ("B", "x"))):
            with self.subTest(names):
                empty, full = (make(sleeves=2).backtest(
                    pd.concat([data(TIMES["UTC"], trade).assign(instrument=[n] * N) for n in names])
                    .set_index("instrument", append=True).sort_index()) for trade in (False, True))
                self.check(empty.trades, full.trades)

    def test_a_futures_strategy(self):
        def run(trade):
            @strategy(futures=nq(), size=contracts(1), capital=100_000)
            def rolls(open: P, high: P, low: P, close: P) -> Orders:
                return Orders(entry=1.0 if trade else 0.0, exit=close >= 20_800.0)
            return rolls.backtest(hand_chain(hand_case_rows())).trades
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.check(run(False), run(True))

    def test_without_times(self):  # no time columns, with trades or without
        for trade in (False, True):
            self.assertNotIn("entry_time", make().backtest(data(None, trade)).trades.columns)

    def test_the_columns_getting_started_selects(self):
        page = os.path.join(HERE, "..", "docs", "getting-started.md")
        if not os.path.exists(page):
            self.skipTest("the docs aren't here")
        with open(page, encoding="utf-8") as f:
            chosen = [eval(x) for x in re.findall(r"^columns = (\[.*\])$", f.read(), flags=re.M)]
        self.assertEqual(len(chosen), 2)
        for columns in chosen:
            res = make().backtest(data(TIMES["UTC"], False))
            self.assertEqual(list(res.trades[columns].head().columns), columns)


if __name__ == "__main__":
    unittest.main()
