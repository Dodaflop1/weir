"""Result tables where the clocks skip or repeat a midnight (LUC-187): the data's first day, or the day a period is
labelled with. pandas' ``resample`` raises there; every table takes its periods from ``weir.relative.resampled``."""

import os
import re
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

import weir  # noqa: E402
from weir import Orders, Price, Weights, cs_demean, ema, portfolio, strategy, units  # noqa: E402
from weir.relative import _next_label, resampled  # noqa: E402

# (zone, the first bar in UTC): midnight comes twice in Havana, and not at all in the others
STARTS = (("America/Havana", "2018-11-04 04:00"), ("America/Sao_Paulo", "2018-11-04 03:00"),
          ("Asia/Beirut", "2024-03-30 22:00"), ("Africa/Cairo", "2024-04-25 22:00"))


def bars(tz, start, n=48, seed=0):
    c = 100.0 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0.0, 0.01, n)))
    o = np.r_[100.0, c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c},
                        index=pd.date_range(start, periods=n, freq="h", tz="UTC").tz_convert(tz))


@strategy(size=units(1), capital=1000.0)
def always(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(1.0)


@strategy(size=units(1), capital=1000.0, sleeves=2)
def both(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(1.0)


@portfolio
def book(open: Price, high: Price, low: Price, close: Price) -> Weights:
    return Weights(cs_demean(close / ema(close, 3)))


def make(n):
    @strategy(size=units(1), capital=1000.0)
    def crossing(open: Price, high: Price, low: Price, close: Price) -> Orders:
        return Orders(entry=close > ema(close, n), exit=close < ema(close, n))
    return crossing


class Tables(unittest.TestCase):
    def setUp(self):
        catch = warnings.catch_warnings()
        catch.__enter__()
        self.addCleanup(catch.__exit__, None, None, None)
        warnings.simplefilter("ignore")

    def test_every_table(self):
        for tz, start in STARTS:
            b = bars(tz, start, 24 * 20)
            r = always.backtest(b)
            for freq in ("B", "D", "W", "MS", "ME" if int(pd.__version__.split(".")[0]) >= 3 else "M", "h", "6h"):
                with self.subTest(tz=tz, freq=freq):
                    st = r.stats(freq=freq)
                    self.assertAlmostEqual(st["return_pct"], (r.equity.iloc[-1] / 1000.0 - 1.0) * 100.0)
                    self.assertIn("beta", r.stats(freq=freq, benchmark=b.close))
                    self.assertGreater(len(r.by_month(freq=freq)), 0)
                    self.assertEqual(len(r.by_year(freq=freq)), 1)

    def test_the_numbers(self):
        """Daily figures against days grouped by hand; and a sweep's rows against each setting run alone."""
        for tz, start in STARTS:
            b = bars(tz, start, 24 * 15)
            with self.subTest(tz=tz):
                e = always.backtest(b).equity
                daily = e.groupby(e.index.date).last()
                returns = daily.pct_change().dropna()
                st = always.backtest(b).stats(freq="D", periods=365)
                self.assertAlmostEqual(st["sharpe"], returns.mean() / returns.std() * np.sqrt(365), places=9)
                sw = weir.sweep(make, b, grid={"n": [3, 5, 9]}, workers=1, freq="D", periods=365)
                self.assertTrue(sw.table["error"].isna().all())
                for n, row in zip((3, 5, 9), sw.table.to_dict("records")):
                    alone = make(n).backtest(b).stats(freq="D", periods=365)
                    self.assertEqual({k: row[k] for k in ("sharpe", "return_pct", "max_drawdown_pct", "trades")},
                                     {k: alone[k] for k in ("sharpe", "return_pct", "max_drawdown_pct", "trades")})
                self.assertEqual(list(sw.returns.index.date), sorted(set(b.index.date)))

    def test_panels_and_portfolios(self):
        for tz, start in STARTS:
            long = pd.concat({k: bars(tz, start, seed=i) for i, k in enumerate("AB")}, names=["i", "t"])
            long = long.swaplevel().sort_index()
            for prog in (both, book):
                with self.subTest(tz=tz, prog=prog.name):
                    self.assertTrue(np.isfinite(prog.backtest(long).stats(freq="D")["return_pct"]))

    def test_a_week_that_ends_on_such_a_day(self):
        for tz, start in (("Asia/Beirut", "2024-03-10 22:00"), ("America/Havana", "2018-10-15 04:00")):
            r = always.backtest(bars(tz, start, 24 * 28))
            self.assertGreater(len(r.by_month(freq="W")), 0)
            self.assertTrue(np.isfinite(r.stats(freq="W")["sharpe"]))


    def test_benchmarks_around_such_a_day(self):
        """Data that ends just before it, starts on it, or spans it."""
        for tz, day in (("America/Havana", "2024-11-03 04:00"), ("America/Sao_Paulo", "2018-11-04 03:00"),
                        ("Asia/Beirut", "2024-03-30 22:00"), ("Africa/Cairo", "2024-04-25 22:00")):
            for before, after in ((240, 0), (240, 1), (0, 240), (120, 120), (24 * 40, 24 * 40)):
                b = bars(tz, pd.Timestamp(day) - pd.Timedelta(hours=before), before + after)
                r = always.backtest(b)
                for freq in ("D", "B", "W", "MS", "6h"):
                    for bench in (b.close, b.close[::24]):
                        with self.subTest(tz=tz, before=before, after=after, freq=freq, prints=len(bench)):
                            self.assertIn("beta", r.stats(freq=freq, benchmark=bench))
                            self.assertGreater(len(r.by_month(freq=freq, benchmark=bench)), 0)
                            self.assertGreater(len(r.by_year(freq=freq, benchmark=bench)), 0)


class Resampled(unittest.TestCase):
    def test_bins_and_labels(self):
        for tz, start in STARTS:
            index = pd.date_range(start, periods=200, freq="30min", tz="UTC").tz_convert(tz)
            s = pd.Series(np.arange(200.0), index=index)
            with self.subTest(tz=tz):
                with self.assertRaises(Exception):
                    s.resample("D").last()
                days = resampled(s, "D", "last")
                np.testing.assert_array_equal(days.to_numpy(), s.groupby(index.date).last().to_numpy())
                self.assertEqual(days.index[0], index[0])  # the day's first instant
                later = s[index.date > index.date[0]]      # from the next day on, pandas' own
                pd.testing.assert_series_equal(days[1:], later.resample("D").last(), check_freq=False)
                six = resampled(s, "6h", "last")           # hours count from the first instant, the change included
                np.testing.assert_array_equal(six.to_numpy(), s.groupby(np.arange(200) // 12).last().to_numpy())
                self.assertEqual(six.index[1] - six.index[0], pd.Timedelta("6h"))

    def test_pandas_own_result_elsewhere(self):
        for tz in (None, "UTC", "America/New_York", "Europe/London"):
            s = pd.Series(np.arange(500.0), index=pd.date_range("2018-10-20 05:00", periods=500, freq="h", tz=tz))
            for freq in ("B", "D", "W", "4h"):
                for how in ("last", "min", "max", "count"):
                    pd.testing.assert_series_equal(resampled(s, freq, how), getattr(s.resample(freq), how)())
                label = s.resample(freq).last().index[3]
                self.assertEqual(_next_label(label, freq), pd.date_range(label, periods=2, freq=freq)[-1])
        with self.assertRaises(ValueError):  # any other error is pandas' own
            resampled(s, "no such", "last")

    def test_nothing_resamples_on_its_own(self):
        """Only ``resampled`` calls ``resample``, and ``research.py``, which a live shadow run hashes."""
        folder = os.path.dirname(os.path.abspath(weir.__file__))  # the installed one, in a wheel's run
        found = {}
        for name in sorted(os.listdir(folder)):
            if name.endswith(".py"):
                with open(os.path.join(folder, name), encoding="utf-8") as f:
                    n = sum(bool(re.search(r"[\w)\]]\.resample\(", ln.split("#")[0])) and "``" not in ln for ln in f)
                if n:
                    found[name] = n
        self.assertEqual(found, {"relative.py": 3, "research.py": 1})


if __name__ == "__main__":
    unittest.main()
