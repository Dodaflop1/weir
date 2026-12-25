"""``stats()``'s max drawdown counts from the equity a result began with (LUC-199): the capital, or a later live warmup's
own opening equity. ``weir.research.stats`` starts it at the end of the first period, which hides a first day's loss;
every other number of ``stats()`` stays its."""

import math
import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

import weir  # noqa: E402
from weir import Orders, Price, Ratio, Weights, load_state, portfolio, research, strategy, units  # noqa: E402

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def hours(days, seed=0, vol=0.01):
    """7 hourly bars a business day."""
    rng = np.random.default_rng(seed)
    index = pd.DatetimeIndex([d + pd.Timedelta(hours=9 + h) for d in pd.bdate_range("2024-01-01", periods=days)
                              for h in range(7)])
    c = 100 * np.exp(np.cumsum(rng.normal(0, vol, len(index))))
    o = np.r_[100.0, c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c,
                         "e": np.where(rng.random(len(index)) < 0.3, rng.choice([-1.0, 1.0], len(index)), 0.0)}, index)


def rules(open: Price, high: Price, low: Price, close: Price, e: Ratio) -> Orders:
    return Orders(entry=e, when_in_position="reverse")


def one(size=300, **kw):
    return strategy(rules, size=units(size), capital=100_000.0, **kw)


def panel_of(days, n=3):
    return pd.concat({k: hours(days, j) for j, k in enumerate("ABC"[:n])}, names=["instrument", "t"]).swaplevel().sort_index()


def book():
    def pf(open: Price, close: Price, e: Ratio) -> Weights:
        return Weights(e / 3.0)
    return portfolio(pf, capital=100_000.0, long_only=False)


def worst(opening, equity, freq):
    """From the definition: the lowest value over the highest before it, the opening equity first."""
    e = [opening] + [v for v in equity.resample(freq).last().dropna()]
    top, out = -math.inf, 0.0
    for v in e:
        top = max(top, v)
        out = min(out, v / top - 1)
    return out * 100


class FirstPeriod(unittest.TestCase):
    def check(self, res, opening, freq="B"):
        """The drawdown from ``opening``, and every other key as ``research.stats`` gives it."""
        got = quiet(res.stats, freq=freq)
        old = quiet(research.stats, res.equity, res.trades["pnl"].to_numpy(dtype=float), res.capital, freq=freq)
        self.assertEqual(list(got), list(old))
        for k in old:
            if k != "max_drawdown_pct":
                np.testing.assert_equal(got[k], old[k], k)
        if got["ruined"] is None:
            self.assertAlmostEqual(got["max_drawdown_pct"], worst(opening, res.equity, freq), places=9)
            self.assertLessEqual(got["max_drawdown_pct"], old["max_drawdown_pct"])
        else:
            self.assertEqual(got["max_drawdown_pct"], -100.0)
        return got["max_drawdown_pct"] != old["max_drawdown_pct"]

    def test_a_first_day_that_halves_the_account(self):
        px = np.r_[100.0, 100, 90, 80, 70, 60, 50, np.full(7, 50.0)]
        df = hours(2).assign(open=px, high=px, low=px, close=px, e=np.r_[1.0, np.zeros(13)])
        for engine in ENGINES:
            res = one(1000).backtest(df, engine=engine)
            self.assertTrue(self.check(res, 100_000.0))
            self.assertEqual(res.stats()["max_drawdown_pct"], -50.0)
            self.assertEqual(res.by_year()["max_drawdown_pct"].iat[0], -50.0)

    def test_every_kind_of_result(self):
        moved = 0
        for seed in range(12):
            days = 3 + 3 * seed
            single, sleeves = one().backtest(hours(days, seed)), one(100, sleeves=3).backtest(panel_of(days))
            for res in (single, sleeves, sleeves["B"], book().backtest(panel_of(days))):
                for freq in ("D", "W"):
                    moved += self.check(res, res.capital, freq)
                self.assertAlmostEqual(quiet(res.stats)["max_drawdown_pct"],
                                       quiet(res.by_year)["max_drawdown_pct"].iat[0], places=9)
        self.assertGreater(moved, 20)

    def test_without_dates(self):
        df = hours(3).reset_index(drop=True)
        res = one().backtest(df)
        top = np.maximum.accumulate(np.r_[100_000.0, res.equity])
        self.assertAlmostEqual(res.stats()["max_drawdown_pct"], ((np.r_[100_000.0, res.equity] / top - 1).min() * 100))

    def test_sweeps_and_fragility(self):
        from weir.fragility import without_best
        df = hours(8, 6)  # like panel_of(9), its worst drawdown starts in the first day: `research.stats` differs
        for make, data in ((lambda size: one(size), df), (lambda size: one(size, sleeves=3), panel_of(9)),
                           (lambda size: portfolio(book().fn, name=f"p{size}", capital=100_000.0 + size,
                                                   long_only=False), panel_of(9))):
            sw = quiet(weir.sweep, make, data, grid={"size": [50, 100, 300]}, workers=1, freq="D", periods=252)
            for i, size in enumerate((50, 100, 300)):
                res = make(size).backtest(data)
                want = quiet(res.stats, freq="D", periods=252)
                plain = quiet(research.stats, res.equity, res.trades["pnl"].to_numpy(dtype=float), res.capital, freq="D")
                self.assertLess(want["max_drawdown_pct"], plain["max_drawdown_pct"])
                self.assertEqual(sw.table["max_drawdown_pct"].iat[i], want["max_drawdown_pct"])
                self.assertEqual(sw.table["sharpe"].iat[i], want["sharpe"])
        for res in (one().backtest(df), one(sleeves=3).backtest(panel_of(9))):
            self.assertEqual(quiet(without_best, res, 0)[1], quiet(res.stats))
            for k in (0, 1):
                e, st = quiet(without_best, res, k)
                self.assertAlmostEqual(st["max_drawdown_pct"], worst(res.capital, e, "B"), places=9)
                self.assertLess(st["max_drawdown_pct"], quiet(research.stats, e, [], res.capital)["max_drawdown_pct"])


class Parts(unittest.TestCase):
    """A warmup that continues another counts from the equity it began with."""

    def check(self, part, opening, freq="D"):
        self.assertAlmostEqual(quiet(part.stats, freq=freq)["max_drawdown_pct"], worst(opening, part.equity, freq),
                               places=9)

    def test_one_instrument(self):
        df = hours(12, 5)
        whole = one().backtest(df)
        for engine in ENGINES:
            live = one().live(engine=engine)
            for a, b in ((0, 30), (30, 51), (51, 84)):
                part = live.warmup(df.iloc[a:b])
                self.check(part, whole.equity.iloc[a - 1] if a else 100_000.0)
            live = one().live(engine=engine)
            for r in df.iloc[:40].to_dict("records"):
                live.update(**r)
            live.update(**{**df.iloc[40].to_dict(), "close": math.nan})  # a bar without prices keeps the last equity
            self.check(live.warmup(df.iloc[41:]), one().backtest(df.iloc[:40]).equity.iloc[-1])

    def test_panels_and_portfolios(self):
        long = panel_of(12)
        t = long.index.get_level_values(0)
        cut = t.unique()[40]
        for engine in ENGINES:
            for s in (one(100, sleeves=4), book()):
                whole = s.backtest(long)
                live = s.live(universe=list("ABC"), engine=engine)
                live.warmup(long[t < cut])
                part = live.warmup(long[t >= cut])
                self.check(part, whole.equity[whole.equity.index < cut].iloc[-1])
                if s.__class__.__name__ == "Strategy":
                    self.check(part["B"], whole["B"].equity[whole["B"].equity.index < cut].iloc[-1])

    def test_an_instrument_listed_in_the_part(self):
        long = panel_of(12)
        t, name = long.index.get_level_values(0), long.index.get_level_values(1)
        cut = t.unique()[40]
        live = one(100, sleeves=4).live(universe=list("ABC"))
        live.warmup(long[(t < cut) & (name != "C")])
        self.check(live.warmup(long[t >= cut])["C"], 25_000.0)

    def test_after_load_state(self):
        """The state has a flat account's equity, a portfolio's and every sleeve's, but not the last close of one
        instrument's position: then the drawdown starts at the end of the first period, as ``research.stats`` has it."""
        import tempfile
        df = hours(12, 5)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s")
            for flat in (True, False):
                cut = df.assign(e=np.where(np.arange(len(df)) == 1, 0.0 if flat else 1.0, 0.0))
                live = one().live()
                live.warmup(cut.iloc[:30])
                live.save_state(path)
                part = load_state(one(), path).warmup(df.iloc[30:])
                if flat:
                    self.check(part, 100_000.0)
                else:
                    self.assertEqual(quiet(part.stats, freq="D")["max_drawdown_pct"],
                                     quiet(research.stats, part.equity, [], 1e5, freq="D")["max_drawdown_pct"])


if __name__ == "__main__":
    unittest.main()
