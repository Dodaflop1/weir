"""Audit 0.8, S3: a backtest's result frame is built from the engine's (k, T) array as one block, without the
two copies the old ``pd.DataFrame(dict(zip(names, rows)))`` made. The frame must be exactly what the old
construction gave: values bit for bit (NaN included), column order, index and dtypes, and the same trades and
``stats()``, on every engine, for strategies (with and without broker columns filled in empty), signals with
several outputs, and live warmups. It must also own no memory another result can see."""

import os
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

import weir  # noqa: E402
from weir import (Bool, Capacity, Costs, Margin, Orders, Price, Ratio, Volume, from_entry, lag, limit,  # noqa: E402
                  rolling_mean, rolling_std, signal, units)
from weir import compiler, frames  # noqa: E402
from weir.orders import Strategy  # noqa: E402

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]


def old_strategy_shape(self, out, index, native=False):
    """``Strategy._shape`` before S3."""
    if isinstance(index, frames.Native):
        index = None
    return pd.DataFrame(dict(zip(self.bar_columns, self._pad(out))), index=index)


def old_signal_shape(self, out, index, native=True):
    """``Signal._shape`` before S3."""
    if isinstance(index, frames.Native):
        if native:
            return frames.shape(index.kind, out, self.name, self.output_names)
        index = None
    if self.output_names is None:
        if index is not None:
            return self._mark(pd.Series(out[0], index=index, name=self.name))
        return out[0]
    return self._mark(pd.DataFrame(dict(zip(self.output_names, out)), index=index))


def old(fn):
    """``fn()`` with both ``_shape``s as they were before S3."""
    with mock.patch.object(Strategy, "_shape", old_strategy_shape), \
            mock.patch.object(compiler.Signal, "_shape", old_signal_shape):
        return fn()


def bars(T=3_000, seed=0):
    """OHLCV from an additive random walk: no libm, so the same on every platform."""
    rng = np.random.default_rng(seed)
    step = -0.5 + 1.0 * rng.random(T)
    close = 100.0 + np.cumsum(step)
    open_ = np.r_[close[0], close[:-1]] + (-0.1 + 0.2 * rng.random(T))
    high = np.maximum(open_, close) + 0.3 * rng.random(T)
    low = np.minimum(open_, close) - 0.3 * rng.random(T)
    vol = 1_000.0 + 9_000.0 * rng.random(T)
    sig = np.where(rng.random(T) < 0.05, np.where(rng.random(T) < 0.5, 1.0, -1.0), np.nan)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol, "sig": sig,
                         "ex": rng.random(T) < 0.03, "moc": rng.random(T) < 0.02, "lim": low - 0.1},
                        index=pd.date_range("2024-01-01", periods=T, freq="1h", tz="UTC"))


def simple():
    """A strategy whose broker leaves columns to be filled in empty (``_pad`` builds a new array)."""
    def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio) -> Orders:
        return Orders(entry=sig, stop=from_entry(-0.02), target=from_entry(0.03))
    return Strategy(rules, "simple", size=units(10), costs=Costs(commission_pct=0.05, slippage=0.01),
                    capital=100_000.0)


def full():
    """A strategy whose broker writes every column (``_pad`` passes the engine's array through)."""
    def rules(open: Price, high: Price, low: Price, close: Price, volume: Volume, sig: Ratio, ex: Bool,
              moc: Bool, lim: Price) -> Orders:
        return Orders(entry=sig, exit=ex, stop=from_entry(-0.02), exit_on_close=lag(moc, 1),
                      entry_type=limit(lim), expire=5)
    return Strategy(rules, "full", size=units(10), costs=Costs(commission_pct=0.05), capital=100_000.0,
                    margin=Margin(initial=0.5, maintenance=0.3, liquidation_fee_pct=0.0), capacity=Capacity(0.1),
                    borrow_pct=5.0)


@signal
def bands(close: Price, volume: Volume) -> {"z": Ratio, "entry": Bool, "exit": Bool, "ma": Price}:
    """Four outputs from one program (bench/bench.py's ``bands``)."""
    ma = rolling_mean(close, 20)
    z = (close - ma) / rolling_std(close, 20)
    return {"z": z, "entry": (z < -2.0) & (volume > rolling_mean(volume, 20)), "exit": abs(z) < 0.5, "ma": ma}


class TestFrameBlock(unittest.TestCase):
    def same_frame(self, got, want):
        self.assertEqual(list(got.columns), list(want.columns))
        self.assertTrue(got.index.equals(want.index))
        self.assertEqual(type(got.index), type(want.index))
        self.assertEqual(list(got.dtypes), list(want.dtypes))
        pd.testing.assert_frame_equal(got, want, check_exact=True)
        for c in got.columns:  # bit for bit, NaN payloads included
            a, b = got[c].to_numpy(), want[c].to_numpy()
            if a.dtype.kind == "f":
                np.testing.assert_array_equal(a.view(np.uint64), b.view(np.uint64), err_msg=c)
        self.assertEqual(got.attrs, want.attrs)

    def same_result(self, got, want):
        self.same_frame(got.bars, want.bars)
        self.same_frame(got.trades, want.trades)
        a, b = got.stats(), want.stats()
        self.assertEqual(list(a), list(b))
        for k in a:
            self.assertTrue(a[k] == b[k] or (a[k] != a[k] and b[k] != b[k]), k)

    def test_fixtures_cover_both_pad_paths(self):
        self.assertTrue(simple()._broker_layout()[3])
        self.assertFalse(full()._broker_layout()[3])

    def test_strategies(self):
        df = bars()
        for make in (simple, full):
            for engine in ENGINES:
                with self.subTest(strategy=make.__name__, engine=engine):
                    s = make()
                    cols = [n for n, _ in s.inputs if not n.startswith("_")]
                    got = s.backtest(df[cols], engine=engine)
                    want = old(lambda: s.backtest(df[cols], engine=engine))
                    self.assertGreater(len(want.trades), 5)
                    self.assertEqual(len(set(got.bars.columns)), len(got.bars.columns))
                    self.same_result(got, want)

    def test_strategy_dict_input(self):
        """No index: a RangeIndex either way."""
        s = simple()
        data = {n: bars()[n].to_numpy() for n, _ in s.inputs if not n.startswith("_")}
        for engine in ENGINES:
            with self.subTest(engine=engine):
                self.same_frame(s.backtest(data, engine=engine).bars,
                                old(lambda: s.backtest(data, engine=engine)).bars)

    def test_signal_several_outputs(self):
        df = bars()[["close", "volume"]]
        for engine in ENGINES:
            for data in (df, {c: df[c].to_numpy() for c in df}):
                with self.subTest(engine=engine, kind=type(data).__name__):
                    self.assertEqual(len(set(bands.output_names)), len(bands.output_names))
                    self.same_frame(bands.backtest(data, engine=engine),
                                    old(lambda: bands.backtest(data, engine=engine)))

    def test_empty(self):
        df = bars()[["close", "volume"]].iloc[:0]
        for engine in ENGINES:
            with self.subTest(engine=engine):
                self.same_frame(bands.backtest(df, engine=engine), old(lambda: bands.backtest(df, engine=engine)))

    def test_warmup(self):
        df = bars(T=400)
        s = simple()
        cols = [n for n, _ in s.inputs if not n.startswith("_")]
        self.same_result(s.live().warmup(df[cols]), old(lambda: s.live().warmup(df[cols])))
        sig = df[["close", "volume"]]
        self.same_frame(bands.live().warmup(sig), old(lambda: bands.live().warmup(sig)))

    def test_results_share_no_memory(self):
        """The frame is a view of the engine's own array: two results, or a result and its input, never alias."""
        df = bars()
        s = simple()
        cols = [n for n, _ in s.inputs if not n.startswith("_")]
        for engine in ENGINES:
            with self.subTest(engine=engine):
                a = s.backtest(df[cols], engine=engine).bars
                b = s.backtest(df[cols], engine=engine).bars
                self.assertFalse(np.shares_memory(a.to_numpy(copy=False), b.to_numpy(copy=False)))
                f = bands.backtest(df[["close", "volume"]], engine=engine)
                g = bands.backtest(df[["close", "volume"]], engine=engine)
                self.assertFalse(np.shares_memory(f.to_numpy(copy=False), g.to_numpy(copy=False)))
                self.assertFalse(np.shares_memory(f.to_numpy(copy=False), df["close"].to_numpy()))
                before = g.copy()
                f.iloc[:, 0] = 0.0
                self.same_frame(g, before)


if __name__ == "__main__":
    unittest.main()
