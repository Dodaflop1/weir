"""A column name that the data has twice, and a column that isn't one: refused where the program reads it, naming it,
by the same error on both engines and at every way in. (The Rust engine read the first half of the two columns'
interleaved values, silently.) A repeated column that the program doesn't read stays harmless."""

import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import (Category, Orders, Price, Time, Volume, WeirWarning, Weights, cs_rank, ema, lag,  # noqa: E402
                  portfolio, rolling_mean, signal, strategy, sweep, units)

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
N = 60


@signal
def average(close: Price) -> Price:
    return rolling_mean(close, 3)


@signal
def ranked(close: Price):
    return cs_rank(close)


@signal
def timed(t: Time, close: Price) -> Price:
    return ema(close, halflife="5min")


@signal
def grouped(sector: Category, close: Price):
    return {"tech": sector == 1, "last": lag(close)}


@strategy(size=units(1))
def crossing(open: Price, high: Price, low: Price, close: Price, volume: Volume):
    up = close > rolling_mean(close, 5)
    return Orders(entry=up & (volume > 0), exit=~up)


@strategy(size=units(1), sleeves=2)
def sleeves(open: Price, high: Price, low: Price, close: Price, volume: Volume):
    up = close > rolling_mean(close, 5)
    return Orders(entry=up & (volume > 0), exit=~up)


@portfolio
def halves(open: Price, close: Price, volume: Volume):
    return Weights(weir.where(volume > 0, 0.5, 0.0), rebalance=close > 0)


def bars(seed=0, start="2024-01-02") -> pd.DataFrame:
    g = np.random.default_rng(seed)
    c = 100 + np.cumsum(g.normal(size=N))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + 1, "low": np.minimum(o, c) - 1, "close": c,
                         "volume": g.integers(1, 99, N).astype(float)}, index=pd.date_range(start, periods=N))


def panel() -> pd.DataFrame:
    return pd.concat({"A": bars(0), "B": bars(1)}, names=["instrument"]).swaplevel().sort_index()


def doubled(df, name) -> pd.DataFrame:
    """The frame with a second copy of one column, as `pd.concat([df, other], axis=1)` makes."""
    return pd.concat([df, df[[name]]], axis=1)


def quiet(f, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        return f(*args, **kwargs)


class Repeated(unittest.TestCase):
    def refused(self, name, f, *args, **kwargs):
        with self.assertRaisesRegex(ValueError, f"^the data has 2 columns named `{name}`"):
            quiet(f, *args, **kwargs)

    def test_signals(self):
        for engine in ENGINES:
            self.refused("close", average.backtest, doubled(bars(), "close"), engine=engine)
            self.refused("close", average.live(engine=engine).warmup, doubled(bars(), "close"))
            self.refused("close", ranked.backtest, doubled(panel(), "close"), engine=engine)

    def test_a_second_column_with_other_values(self):
        df = pd.concat([bars(0), bars(1)], axis=1)
        for engine in ENGINES:
            self.refused("close", average.backtest, df, engine=engine)

    def test_times_and_categories(self):
        df = bars().rename_axis("t").reset_index().assign(sector=1)
        for engine in ENGINES:
            self.refused("t", timed.backtest, doubled(df, "t"), engine=engine)
            self.refused("sector", grouped.backtest, doubled(df, "sector"), engine=engine)

    def test_strategies_sleeves_and_portfolios(self):
        for engine in ENGINES:
            for name in ("open", "high", "low", "close", "volume"):
                self.refused(name, crossing.backtest, doubled(bars(), name), engine=engine)
                self.refused(name, sleeves.backtest, doubled(panel(), name), engine=engine)
            self.refused("volume", crossing.live(engine=engine).warmup, doubled(bars(), "volume"))
            for name in ("open", "close", "volume"):
                self.refused(name, halves.backtest, doubled(panel(), name), engine=engine)
            self.refused("volume", halves.live(universe=["A", "B"], engine=engine).warmup, doubled(panel(), "volume"))
            self.refused("volume", sleeves.live(universe=["A", "B"], engine=engine).warmup,
                         doubled(panel(), "volume"))

    def test_a_sweep_and_the_data_check(self):
        def make(n):
            @strategy(size=units(1))
            def s(open: Price, high: Price, low: Price, close: Price):
                up = close > rolling_mean(close, n)
                return Orders(entry=up, exit=~up)
            return s

        for name in ("open", "close"):
            self.refused(name, sweep, make, doubled(bars(), name), grid={"n": [2, 3]}, workers=1, errors="raise")
            self.refused(name, weir.check_data, doubled(bars(), name))

    def test_a_refused_warmup_leaves_a_live_panel_as_it_was(self):
        for engine in ENGINES:
            live = sleeves.live(universe=["A", "B"], engine=engine)
            self.refused("close", live.warmup, doubled(panel(), "close"))
            pd.testing.assert_frame_equal(quiet(live.warmup, panel()).bars,
                                          quiet(sleeves.backtest, panel(), engine=engine).bars)

    def test_a_repeated_column_that_is_not_read_is_harmless(self):
        for engine in ENGINES:
            want = average.backtest(bars(), engine=engine)
            for name in ("volume", "open"):
                pd.testing.assert_series_equal(average.backtest(doubled(bars(), name), engine=engine), want)
            extra = doubled(panel().assign(note=1.0), "note")
            pd.testing.assert_frame_equal(quiet(sleeves.backtest, extra, engine=engine).bars,
                                          quiet(sleeves.backtest, panel(), engine=engine).bars)
            live = sleeves.live(universe=["A", "B"], engine=engine)
            pd.testing.assert_frame_equal(quiet(live.warmup, extra).bars, quiet(live.signal.backtest, panel()).bars)

    def test_a_keyword_column_replaces_both(self):
        df = bars()
        for engine in ENGINES:
            got = average.backtest(doubled(df, "close"), close=df["close"].to_numpy(), engine=engine)
            np.testing.assert_array_equal(got, average.backtest(df, engine=engine))

    def test_arrow(self):
        try:
            import pyarrow as pa
        except ImportError:
            self.skipTest("pyarrow isn't installed")
        df = bars()
        columns = [pa.array(df[c]) for c in ("close", "volume", "close")]
        table = pa.Table.from_arrays(columns, names=["close", "volume", "close"])
        other = pa.Table.from_arrays(columns, names=["volume", "close", "volume"])  # `volume` isn't read
        want = average.backtest(close=df["volume"].to_numpy())
        for engine in ENGINES:
            self.refused("close", average.backtest, table, engine=engine)
            self.refused("close", average.backtest, table.to_batches()[0], engine=engine)
            np.testing.assert_array_equal(average.backtest(other, engine=engine), want)


class NotOneColumn(unittest.TestCase):
    def test_a_table_with_one_column_is_that_column(self):
        """n rows by 1: right on the Rust engine before, and an error on the Python engine."""
        df = bars()
        tall = {c: df[c].to_numpy().reshape(-1, 1) for c in df}
        t = np.asarray(df.index).reshape(-1, 1)
        for engine in ENGINES:
            want = average.backtest(df, engine=engine).to_numpy()
            fortran = np.asfortranarray(np.c_[df["close"], df["open"]])[:, :1]  # its memory isn't in one piece
            for close in (tall["close"], fortran, tall["close"][::-1][::-1]):
                np.testing.assert_array_equal(average.backtest(close=close, engine=engine), want)
                np.testing.assert_array_equal(average.live(engine=engine).warmup(close=close), want)
            np.testing.assert_array_equal(timed.backtest(t=t, close=tall["close"], engine=engine),
                                          timed.backtest(t=df.index, close=df["close"], engine=engine))
            got = grouped.backtest(sector=np.ones((N, 1)), close=tall["close"], engine=engine)
            self.assertTrue((got["tech"] == 1).all())
            np.testing.assert_array_equal(quiet(crossing.backtest, tall, engine=engine).bars.to_numpy(),
                                          quiet(crossing.backtest, df.reset_index(drop=True), engine=engine)
                                          .bars.to_numpy())

    def test_arrays_with_several_columns(self):
        close = bars()["close"].to_numpy()
        for engine in ENGINES:
            for bad in (np.c_[close, close], close.reshape(1, -1), close.reshape(-1, 1, 1)):
                message = rf"^input `close` must be a single column, found an array of shape \({bad.shape[0]}, "
                with self.assertRaisesRegex(ValueError, message):
                    average.backtest(close=bad, engine=engine)
                with self.assertRaisesRegex(ValueError, message):
                    average.backtest({"close": bad}, engine=engine)
                with self.assertRaisesRegex(ValueError, message):
                    average.live(engine=engine).warmup(close=bad)
            t = np.arange(2 * N).reshape(N, 2)
            with self.assertRaisesRegex(ValueError, "^input `t` must be a single column"):
                timed.backtest(t=t, close=close, engine=engine)


if __name__ == "__main__":
    unittest.main()
