"""What the README says about four traps, and two messages.

- **Rebalancing every month or week**: the README's own code, against a plain pandas account, with holidays, days that
  close early, and stocks with missing rows; live too. And the ways it warns about: they still fail as it says.
- **``exits_on_fill_bar=True`` live**: the step that lists an entry doesn't list its stop or target.
- **A level given only on the signal's bar** is never placed without ``frozen=True``.
- **Text in a panel's index**, and bars without a time column: the messages say what to do.
"""

import contextlib
import importlib.util
import io
import math
import os
import re
import sys
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
README = os.path.join(ROOT, "README.md")
sys.path.insert(0, os.path.join(HERE, "..", "python"))

import weir  # noqa: E402
from weir import (Orders, Price, Ratio, Time, Weights, cs_count, cs_mean, from_entry, lag, limit, month,  # noqa: E402
                  portfolio, signal, strategy, timeframe, where)
from weir.__main__ import main  # noqa: E402
from weir.engine_rust import available as rust_available  # noqa: E402

ENGINES = ["python"] + (["rust"] if rust_available() else [])
nan = math.nan


# --- rebalancing every month or week -------------------------------------------------------------------------------
def readme_code():
    with open(README, encoding="utf-8") as f:
        section = f.read().split("#### Rebalancing every month or week\n")[1].split("\n#### ")[0]
    return re.search(r"```python\n(.*?)```", section, re.S)[1]


def sessions(first="2023-10-02", last="2024-07-12"):
    """The New York Stock Exchange's trading days, written out by hand."""
    holidays = ["2023-11-23", "2023-12-25", "2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29", "2024-05-27",
                "2024-06-19", "2024-07-04"]
    return pd.bdate_range(first, last, freq="C", holidays=holidays)


STOCKS = ["AAA", "BBB", "CCC", "DDD"]
# rows that are missing around the ends of months and weeks: the last day, the day after, both, and two stocks at once
GAPS = [("2023-11-30", "DDD"), ("2024-01-31", "BBB"), ("2024-02-01", "CCC"), ("2024-02-29", "AAA"),
        ("2024-03-01", "AAA"), ("2024-03-28", "AAA"), ("2024-03-28", "CCC"), ("2024-05-31", "BBB"),
        ("2024-06-03", "BBB"), ("2024-06-04", "BBB"), ("2024-01-12", "AAA"), ("2024-01-16", "AAA")]


def prices(days, gaps=(), seed=1):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.003, (len(days), len(STOCKS))), axis=0))
    open_ = np.vstack([close[:1], close[:-1]]) * np.exp(rng.normal(0, 0.001, close.shape))
    f = pd.DataFrame({"open": open_.ravel(), "close": close.ravel()},
                     index=pd.MultiIndex.from_product([days, STOCKS], names=["date", "stock"]))
    return f.drop([(pd.Timestamp(d), s) for d, s in gaps])


def by_hand(daily, period):
    """The account in plain pandas: (units per day, equity per day, the days it decides on). Without costs, 1% of the
    equity stays in cash, and a stock with no row keeps its shares, whose value leaves less for the others."""
    open_, close = daily["open"].unstack(), daily["close"].unstack()
    days = close.index
    known = sessions(last="2024-08-30")  # the calendar goes on after the data's end, in the middle of a month
    decide = set(pd.Series(known, known).groupby(known.to_period(period)).max()) & set(days)
    cash, units, last = 100_000.0, pd.Series(0.0, STOCKS), pd.Series(0.0, STOCKS)
    held, equity, orders = {}, {}, None
    for day in days:
        if orders is not None:
            fill = orders.reindex(STOCKS).where(open_.loc[day].notna()).fillna(0.0)
            cash -= (fill * open_.loc[day].fillna(0.0)).sum()
            units, orders = units + fill, None
        there = close.columns[close.loc[day].notna()]
        last.update(close.loc[day, there])
        worth = cash + (units * last).sum()
        held[day], equity[day] = units, worth
        if day in decide:
            kept = (units * last).drop(there).sum()
            weight = min(1.0, 1.0 - kept / worth) / len(there)
            orders = weight * worth * 0.99 / last[there] - units[there]
    return pd.DataFrame(held).T, pd.Series(equity), sorted(decide)


def fills(res):
    """The days on which it bought or sold (a bar at its opening time or at midnight UTC has the same date in UTC)."""
    return set(pd.to_datetime(res.fills["time"], utc=True).dt.normalize().dt.tz_localize(None))


@contextlib.contextmanager
def only(*codes):
    """No warning but these: the codes seen."""
    seen = set()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        yield seen
    seen.update(str(x.message)[:5] for x in w)
    if not seen <= set(codes):
        raise AssertionError([str(x.message) for x in w])


@unittest.skipUnless(os.path.isfile(README), "the README is not here")
@unittest.skipIf(importlib.util.find_spec("exchange_calendars") is None, "exchange_calendars is not installed")
class Rebalancing(unittest.TestCase):
    def recipe(self, daily, spec="month"):
        code = readme_code()
        self.assertEqual(code.count('timeframe("month"'), 1)
        names = {"daily": daily}
        with only("W0909", "W0904", "W0906") as seen:
            exec(code.replace('timeframe("month"', f'timeframe("{spec}"'), names)
        return names["monthly"], names["stamped"], names["monthly_res"], seen

    def check(self, daily, spec):
        prog, stamped, res, _ = self.recipe(daily, spec)
        units, equity, decide = by_hand(daily, {"month": "M", "1W": "W"}[spec])
        days = list(equity.index)
        after = {days[days.index(d) + 1] for d in decide if d != days[-1]}
        self.assertEqual(fills(res), after)
        np.testing.assert_allclose(res.equity.to_numpy(), equity.to_numpy(), rtol=1e-12)
        got = res.fills.groupby("instrument")["qty"].sum().reindex(STOCKS)
        np.testing.assert_allclose(got, units.iloc[-1], rtol=1e-9)
        return prog, stamped, res, decide

    def test_against_pandas(self):
        for spec in ("month", "1W"):
            for gaps in ((), GAPS):
                for seed in range(3):
                    with self.subTest(spec, gaps=len(gaps), seed=seed):
                        self.check(prices(sessions(), gaps, seed), spec)

    def test_live(self):
        for spec in ("month", "1W"):
            daily = prices(sessions(), GAPS)
            prog, stamped, res, decide = self.check(daily, spec)
            for engine in ENGINES:
                with self.subTest(spec, engine=engine), only("W0909", "W0904", "W0906"):
                    live, told, filled = prog.live(universe=STOCKS, engine=engine), [], []
                    for day, rows in daily.groupby(level=0):
                        now = weir.calendars.restamp_daily(rows, "XNYS")  # as the README says: the day's rows alone
                        step = live.update(now.index[0][0], {s: dict(open=r.open, close=r.close)
                                                             for (_, s), r in now.iterrows()})
                        if step.intents:
                            told.append(day)
                        filled += [(day, s, f.qty, f.price) for s, f in step.expected_fills.items()]
                    self.assertEqual(told, decide)
                    want = res.fills
                    self.assertEqual(sorted((q, p) for _, _, q, p in filled), sorted(zip(want["qty"], want["price"])))

    def test_a_day_that_closes_early_warns_and_a_first_part_of_a_month_is_skipped(self):
        *_, res, seen = self.recipe(prices(sessions("2023-10-10")))
        self.assertEqual(min(fills(res)), pd.Timestamp("2023-12-01"))
        self.assertIn("W0909", seen)

    def test_a_month_without_a_row_on_its_last_day_is_skipped(self):
        *_, res, _ = self.recipe(prices(sessions(), [("2024-01-31", s) for s in STOCKS]))
        self.assertFalse({d for d in fills(res) if (d.year, d.month) == (2024, 2)})

    def test_the_other_ways_fail_as_the_readme_says(self):
        def book(rule):
            @portfolio(capital=100_000.0)
            def p(t: Time, open: Price, close: Price) -> Weights:
                return Weights(1.0 / cs_count(close), rebalance=rule(t))
            return p
        closed = book(lambda t: timeframe("month", calendar="XNYS", bar="1D").closed)
        changed = book(lambda t: month(t, "UTC") != lag(month(t, "UTC"), 1))
        daily = prices(sessions(), GAPS)
        with only("W0909", "W0904", "W0906"):
            self.assertEqual(len(closed.backtest(daily).fills), 0)     # dates alone: it never trades
            twice = fills(closed.backtest(weir.calendars.restamp_daily(daily, "XNYS")))
            self.assertLessEqual({pd.Timestamp("2024-02-01"), pd.Timestamp("2024-02-02")}, twice)
            twice = fills(changed.backtest(daily))
            self.assertLessEqual({pd.Timestamp("2024-02-02"), pd.Timestamp("2024-02-05")}, twice)


# --- stops and targets ---------------------------------------------------------------------------------------------
def bars(low_on_fill=90.0):
    df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "sig": 0.0},
                      index=pd.date_range("2024-01-01", periods=8, freq="1h", tz="UTC"))
    df.loc[df.index[2], "sig"] = 1.0
    df.loc[df.index[3], "low"] = low_on_fill
    return df


def steps(prog, df, engine):
    live = prog.live(engine=engine)
    return [live.update(**{k: float(v) for k, v in row.items()}) for _, row in df.iterrows()]


class Stops(unittest.TestCase):
    def test_a_live_entry_comes_without_the_stop_that_acts_on_its_bar(self):
        """The README tells you to send them with the entry. If a later version lists them, change the README too."""
        for kind in ("market", "limit"):
            @strategy(capital=10_000.0)
            def buy(open: Price, high: Price, low: Price, close: Price, sig: Ratio) -> Orders:
                more = {} if kind == "market" else {"entry_type": limit(close)}
                return Orders(entry=where(sig == 1, 1.0, 0.0), stop=from_entry(-0.05), target=from_entry(0.05),
                              exits_on_fill_bar=True, **more)
            for engine in ENGINES:
                with self.subTest(kind, engine=engine):
                    trade = buy.backtest(bars(), engine=engine).trades.iloc[0]
                    self.assertEqual((trade["entry_bar"], trade["exit_bar"], trade["reason"], trade["exit_price"]),
                                     (3, 3, "stop", 95.0))                      # out on the bar that bought
                    out = steps(buy, bars(), engine)
                    self.assertEqual([i["reason"] for i in out[2].intents], ["entry"])  # with no word of the stop
                    self.assertEqual([f["kind"] for f in out[3].expected_fills], ["entry", "stop"])
                    kept = steps(buy, bars(low_on_fill=99.0), engine)           # not stopped out: listed a bar later
                    self.assertEqual([i["reason"] for i in kept[2].intents], ["entry"])
                    self.assertEqual(sorted((i["reason"], i["price"]) for i in kept[3].intents),
                                     [("stop", 95.0), ("target", 105.0)])

    def test_a_level_given_only_on_the_signals_bar(self):
        def prog(stop, target=None, **options):
            def fn(open: Price, high: Price, low: Price, close: Price, sig: Ratio) -> Orders:
                on = sig == 1
                more = {} if target is None else {"target": where(on, close * 1.05, nan)}
                return Orders(entry=where(on, 1.0, 0.0), stop=stop(on, close), **more, **options)
            return strategy(capital=10_000.0)(fn)

        def once(on, close):
            return where(on, close * 0.98, nan)

        def always(on, close):
            return close * 0.98
        for engine in ENGINES:
            for made, want in ((prog(once), None), (prog(once, frozen=True), 98.0),
                               (prog(once, exits_on_fill_bar=True), 98.0),
                               (prog(always, target=True), None),               # a blank target keeps the stop out too
                               (prog(always, target=True, frozen=True), 98.0)):
                with self.subTest(engine, want=want):
                    with only("W0949") as seen:  # design 0036, §18: a trade that never had the stop
                        res = made.backtest(bars(low_on_fill=99.0), engine=engine)
                    self.assertEqual(seen, {"W0949"} if want is None else set())
                    self.assertEqual(res.bars["position"].tolist()[3:], [1.0] * 5)
                    levels = res.bars["stop"].tolist()[3:]
                    self.assertTrue(all(math.isnan(x) if want is None else x == want for x in levels), levels)


# --- the messages --------------------------------------------------------------------------------------------------
class Messages(unittest.TestCase):
    def test_text_in_a_panels_index(self):
        @signal
        def change(close: Price) -> Ratio:
            return cs_mean(close / lag(close, 1))
        dates = ["2024-01-02", "2024-01-03"]
        data = pd.DataFrame({"close": [1.0, 2.0, 3.0, 5.0]}, index=pd.MultiIndex.from_product([dates, ["A", "B"]]))
        with self.assertRaises(ValueError) as e:
            change.backtest(data)
        self.assertEqual(str(e.exception), (
            "the timestamp level of the index holds text, such as '2024-01-02', not times. Turn it into times first: "
            "`data.index = data.index.set_levels(pd.to_datetime(data.index.levels[0]), level=0)`"))
        close = data["close"].unstack()
        with self.assertRaises(ValueError) as e:
            change.backtest(close=close)
        self.assertEqual(str(e.exception), (
            "the index of `close` holds text, such as '2024-01-02', not times. Turn it into times first: "
            "`close.index = pd.to_datetime(close.index)`"))
        self.fixed(str(e.exception), {"close": close})
        want = change.backtest(close=close)
        with self.assertRaises(ValueError) as e:
            change.backtest(data)
        self.fixed(str(e.exception), {"data": data})
        np.testing.assert_array_equal(np.asarray(change.backtest(data)).ravel(), np.asarray(want).ravel())

    def fixed(self, message, names):
        exec(re.search(r"first: `(.*)`$", message)[1], {"pd": pd, **names})

    def test_text_of_numbers_is_still_read(self):
        @signal
        def change(close: Price) -> Ratio:
            return cs_mean(close / lag(close, 1))
        index = pd.MultiIndex.from_product([["1704067200000000", "1704067260000000"], ["A", "B"]])
        out = change.backtest(pd.DataFrame({"close": [1.0, 2.0, 2.0, 4.0]}, index=index))
        self.assertEqual(np.asarray(out).tolist()[2:], [2.0, 2.0])

    def test_bars_without_a_time_column(self):
        from weir.run import CsvBars
        with tempfile.TemporaryDirectory() as d:
            def path(name, text=None):
                p = os.path.join(d, name)
                if text is not None:
                    with open(p, "w", encoding="utf-8") as f:
                        f.write(text)
                return p
            path("buy.py", "from weir import *\n\n\n@strategy(capital=1e4)\n"
                           "def buy(open: Price, high: Price, low: Price, close: Price) -> Orders:\n"
                           "    return Orders(entry=1.0)\n")
            file = path("bars.csv", "when,open,high,low,close\n2024-01-01T00:00:00Z,1,1,1,1\n"
                                    "2024-01-01T01:00:00Z,1,1,1,1\n")
            said, printed = io.StringIO(), io.StringIO()
            with contextlib.redirect_stderr(said), contextlib.redirect_stdout(printed):
                self.assertEqual(main(["run", path("buy.py"), "--bars", file, "--run", path("a"), "--bar", "1h"]), 3)
            want = ("the bars have no time column: name one of t, time, timestamp, datetime, date, or say which one it "
                    "is, with `time=\"NAME\"` in Python, or for `weir run` with a line `time = \"NAME\"` under `[bars]` "
                    "in the file you give with `--config`; the columns are ['when', 'open', 'high', 'low', 'close']")
            self.assertIn(want, said.getvalue())
            config = path("run.toml", "strategy = \"buy.py\"\nrun = \"b\"\nbar = \"1h\"\n[bars]\npath = \"bars.csv\"\n"
                                      + re.search(r"a line `(.*?)`", want)[1].replace("NAME", "when") + "\n")
            with contextlib.redirect_stderr(said), contextlib.redirect_stdout(printed):
                self.assertEqual(main(["run", "--config", config]), 0)
            self.assertEqual(len(CsvBars(file, time="when").t), 2)


if __name__ == "__main__":
    unittest.main()
