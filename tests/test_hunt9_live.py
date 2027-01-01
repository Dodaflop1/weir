"""Live orders of a strategy with account rules, in three rare places; and three corrections to how times are read.

- **``step.on_close`` lists every flat-by close.** When a futures position was stopped out at a roll's
  open, the bar's only exit column was taken: the close of the position opened after it was in no column, and the order
  was missing. Checked against the broker itself, on random data too.
- **The README's sums for a day whose last bar is missing** give the limits the engine uses on the next bar.
- **An open through the account rules' stop on a roll's bar**: the backtest rolls, then closes in the new contract.
- **``forward_returns`` by date and time of day**: every way to write the time, or an error that says how to name it.
- **W0983** for text dates only where ``stats()``' count of business days is far off, and for a panel's whole-number
  dates only if there is a split to miss.
"""

import datetime as dt
import math
import os
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from test_futures import CME, nq  # noqa: E402
from test_futures_roll import FILL, P, feed_live, flat, hand_chain, two  # noqa: E402
from test_trades_after_account_close import bar, frame, kinds, program  # noqa: E402
from test_trades_at_rolls import gapped_chain  # noqa: E402
from weir import (Costs, Orders, Price, Ratio, Time, Weights, adjusted, contracts, ema, engine_py,  # noqa: E402
                  from_entry, lag, limit, portfolio, strategy, where)
from weir.account_rules import AccountRules, DailyLoss, MaxDrawdown  # noqa: E402
from weir.orders import Strategy  # noqa: E402
from weir.research import forward_returns  # noqa: E402

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
FLAT = {"type": "market_on_close", "reason": "flat_time"}


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def fed(s, df, engine):
    live, steps = s.live(engine=engine), []
    for t, r in zip(df.index, df.to_dict("records")):
        steps.append(quiet(live.update, **r, _t=t))
    return steps


def fed_chain(s, chain, engine):
    make = type(s).live
    with mock.patch.object(type(s), "live", lambda self, **k: make(self, engine=engine, **k)):
        return quiet(feed_live, s, chain)[1]


# --- the flat-by close ---------------------------------------------------------------------------------------------
def roll_day(low=21000):
    """Long NQZ26 at 20,500; it opens at 19,500 on the roll's bar, through the stop, and an entry fills in NQH27."""
    return hand_chain([two(flat(20500), flat(20700)), two(flat(20500), flat(20700)), two(flat(20500), flat(20700)),
                       two(flat(20500), flat(20700)), two(flat(19500), (21000, 21000, low, low)),
                       two(flat(19500), flat(21000)), two(flat(19500), flat(21000))])


def buyer(flat_by, fill_bar=False, **rules):
    @strategy(futures=nq(), size=contracts(1), capital=100_000, bar="1h",
              account_rules=AccountRules(calendar=CME, flat_by=flat_by, **rules))
    def buy(open: P, high: P, low: P, close: P) -> Orders:
        return Orders(entry=1.0, entry_type=limit(close + 1_000.0), stop=from_entry(-0.02), exits_on_fill_bar=fill_bar)
    return buy


class FlatBy(unittest.TestCase):
    def test_on_a_rolls_bar(self):
        """The roll's bar runs from 08:30 to 09:30 Chicago time. With 10:00 the next bar would end too late."""
        for engine in ENGINES:
            for flat_by, closes in (("10:00", [FLAT]), ("12:00", [])):
                with self.subTest(engine, flat_by=flat_by):
                    step = fed_chain(buyer(flat_by), roll_day(), engine)[FILL]
                    self.assertEqual(kinds(step), ["stop", "entry"] + ["unknown"] * len(closes))
                    self.assertEqual(step.values["position"], 0.0 if closes else 1.0)
                    self.assertEqual(step.on_close, closes)

    def test_a_position_that_ended_inside_the_bar_needs_no_order(self):
        """Its own stop closed it before the close: nothing is left for the rule."""
        for engine in ENGINES:
            step = fed_chain(buyer("10:00", fill_bar=True), roll_day(low=20000), engine)[FILL]
            self.assertEqual((kinds(step), step.on_close), (["stop", "entry", "unknown"], []))

    def test_an_account_stop_at_the_bars_last_price_is_not_taken_for_it(self):
        """The new position hits the drawdown limit at 20,950, which is also the bar's close: an order that worked
        inside the bar, with or without a flat-by time. With 10:00 the flat-by rule would be due at this close."""
        for engine in ENGINES:
            for flat_by in (None, "12:00", "10:00"):
                step = fed_chain(buyer(flat_by, max_drawdown=MaxDrawdown(21_000)), roll_day(low=20950), engine)[FILL]
                self.assertEqual((kinds(step), step.values["rule_fill"]), (["stop", "entry", "unknown"], 20950.0))
                self.assertEqual(step.on_close, [])

    def test_the_same_on_an_ordinary_bar(self):
        """No roll: the position opened at 21,000 hits the limit at 20,900, the bar's close, on the last bar in time."""
        rows = [two(flat(21000), flat(21200)), two((21000, 21000, 20900, 20900), flat(21200))] + [
            two(flat(20900), flat(21200))] * 5
        for engine in ENGINES:
            for flat_by in ("07:00", "12:00", None):  # the bar runs from 05:30 to 06:30
                step = fed_chain(buyer(flat_by, max_drawdown=MaxDrawdown(2_000)), hand_chain(rows), engine)[1]
                self.assertEqual((kinds(step), step.values["rule_fill"]), (["entry", "account"], 20900.0))
                self.assertEqual(step.on_close, [])

    def test_every_close_the_broker_makes_is_listed(self):
        """Random futures chains and random bars: ``on_close`` lists a flat-by close exactly where the broker makes one,
        and both engines list the same."""
        made, made_by = [], engine_py.Broker._flat_close

        def watched(broker, c, t, out):
            held = broker.qty
            made_by(broker, c, t, out)
            made.append(held != 0.0 and broker.qty == 0.0)

        def check(steps, seed):
            hidden = 0
            with_prices = [s for s in steps if s is not None and not math.isnan(s.values["equity"])]
            self.assertEqual(len(with_prices), len(made))
            for i, (s, close) in enumerate(zip(with_prices, made)):
                # bars with a `Time` input have ids too (design 0031), chains don't
                on_close = [{k: v for k, v in o.items() if k != "id"} for o in s.on_close]
                self.assertEqual(FLAT in on_close, close, (seed, i, kinds(s)))
                hidden += close and "unknown" in kinds(s)
            return hidden
        found, closes = [0, 0], 0  # hidden closes, on bars and on chains
        for seed in range(150):
            s, data = random_futures(seed) if seed % 3 == 0 else random_bars(seed)
            run = fed_chain if seed % 3 == 0 else fed
            made.clear()
            with mock.patch.object(engine_py.Broker, "_flat_close", watched):
                steps = run(s, data, "python")
            found[seed % 3 == 0] += check(steps, seed)
            closes += sum(made)
            for engine in ENGINES[1:]:
                self.assertEqual([x and x.on_close for x in run(s, data, engine)], [x and x.on_close for x in steps])
        self.assertGreater(closes, 500)
        self.assertGreater(found[1], 0)
        self.assertEqual(found[0], 0)  # without a roll the rules let no entry follow another exit on such a bar


def random_futures(seed):
    rng = np.random.default_rng(seed)
    rules = AccountRules(calendar=CME, flat_by=str(rng.choice(["10:00", "12:00", "14:00"])),
                         daily_loss=DailyLoss(1_500) if seed % 2 else None)
    d = float(rng.choice([0.0005, 0.001, 0.005]))
    target = from_entry(2 * d) if seed % 4 == 0 else None

    @strategy(futures=nq(), bar="1h", size=contracts(1), capital=1_000_000, account_rules=rules)
    def s(t: Time, open: P, high: P, low: P, close: P) -> Orders:
        side = where(adjusted(close) > ema(adjusted(close), 4), 1.0, -1.0)
        return Orders(entry=side, entry_type=limit(where(side > 0, close + 30.0, close - 30.0)),
                      exits_on_fill_bar=seed % 5 == 0, stop=from_entry(-d), target=target)
    return s, gapped_chain(seed)


def random_bars(seed):
    """Hourly bars, some missing and some blank. The borrow breaks the daily limit at some days' last close."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("2024-01-02", periods=480, freq="1h", tz="UTC")
    t = t[rng.random(len(t)) > 0.04]
    n = len(t)
    c = 1000 + rng.normal(0, 2, n).cumsum()
    o = np.r_[c[0], c[:-1]] + rng.normal(0, 1, n)
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c) + rng.random(n), "low": np.minimum(o, c) - rng.random(n),
                       "close": c, "sig": rng.choice([1.0, -1.0], n), "moc": rng.random(n) < 0.05}, index=t)
    df.iloc[rng.random(n) < 0.02, :4] = np.nan
    resting = seed % 3 == 1

    def fn(open: Price, high: Price, low: Price, close: Price, sig: Ratio, moc: Ratio) -> Orders:
        more = {"entry_type": limit(where(sig > 0, close + 1.0, close - 1.0))} if resting else {
            "when_in_position": "reverse"}
        if seed % 7 == 0:
            more["exit_on_close"] = lag(moc, 1) == 1.0
        return Orders(entry=sig, stop=from_entry(-0.01), exits_on_fill_bar=seed % 4 == 0, **more)
    rules = AccountRules(calendar="24/7", flat_by=["01:30", "05:00", "20:00"][seed % 3 if seed % 5 else 0],
                         daily_loss=DailyLoss(30.0))
    return Strategy(fn, "p", size=contracts(10), capital=50_000.0, bar="1h", borrow_pct=float(rng.choice([500, 3000])),
                    account_rules=rules), df


# --- the README's sums ---------------------------------------------------------------------------------------------
class MissingLastBar(unittest.TestCase):
    """README, "The day's last bar is missing": the two limits, from the last close's equity."""

    def test_the_sums_are_the_engines(self):
        start, loss, dd = 50_000.0, 1_500.0, 2_000.0
        higher = same = capped = 0
        for trail in ("eod", "intraday", "none"):
            for lock_at in ("start", None, 50_500.0):
                rules = AccountRules(calendar="24/7", daily_loss=DailyLoss(loss),
                                     max_drawdown=MaxDrawdown(dd, trail=trail, lock_at=lock_at))
                s = program(rules=rules, borrow=None, costs=Costs(commission_per_unit=1.0))
                for gain in (-20.0, 5.0, 80.0, 180.0):
                    df = frame([bar(18000, sig=1), bar(18000), *[bar(18000 + gain)] * 2], "2024-01-02 19:00")
                    df.index = [*df.index[:3], pd.Timestamp("2024-01-03 00:00", tz="UTC")]  # no 22:00 and 23:00
                    for engine in ENGINES:
                        with self.subTest(trail, lock_at=lock_at, gain=gain, engine=engine):
                            *_, last, new = fed(s, df, engine)
                            equity, old = last.values["equity"], last.evaluation["dd_threshold"]
                            threshold = old
                            if trail == "eod":
                                cap = {"start": start, None: math.inf}.get(lock_at, lock_at)
                                threshold = max(old, min(equity - dd, cap))
                            self.assertEqual(new.evaluation["day"], last.evaluation["day"] + 1)
                            self.assertAlmostEqual(new.evaluation["dd_threshold"], threshold)
                            self.assertAlmostEqual(new.evaluation["daily_floor"], equity - loss)
                            limit_ = max(threshold, equity - loss)
                            stop = 18000.0 - (last.values["cash"] - limit_) / (10.0 * 2.0)  # the commission is paid
                            self.assertAlmostEqual(new.evaluation["level"], stop)
                            higher += threshold > old
                            same += threshold == old
                            capped += trail == "eod" and lock_at is not None and threshold == cap
        self.assertGreater(min(higher, same, capped), 0)

    def test_the_account_fails_there(self):
        """1,500 up at the last close: the threshold goes from 48,000 to 49,500, and the backtest stops there."""
        s = program(rules=AccountRules(calendar="24/7", max_drawdown=MaxDrawdown(2_000)), borrow=None)
        df = frame([bar(18000, sig=1), bar(18000), bar(18075), bar(18075, 18075, 17950, 18000)], "2024-01-02 19:00")
        df.index = [*df.index[:3], pd.Timestamp("2024-01-03 00:00", tz="UTC")]
        for engine in ENGINES:
            *_, last, new = fed(s, df, engine)
            self.assertEqual((last.evaluation["dd_threshold"], last.evaluation["level"]), (48_000.0, 17_900.0))
            self.assertEqual([(f["kind"], f["price"]) for f in new.expected_fills], [("account", 17_975.0)])
            self.assertEqual(new.evaluation["state"], "failed")


# --- the account rules' stop on a roll's bar -----------------------------------------------------------------------
class AccountStopAtARoll(unittest.TestCase):
    def test_the_backtest_rolls_then_closes(self):
        """The README says so. The strategy's own stop closes in the old contract, with nothing rolled."""
        chain = hand_chain([two(flat(20500), flat(20700))] * 4 + [two(flat(19500), flat(19700))] * 3)

        def hold(**kw):
            rules = AccountRules(calendar=CME, max_drawdown=MaxDrawdown(10_000))

            @strategy(futures=nq(), size=contracts(1), capital=100_000, bar="1h", account_rules=rules,
                      roll_costs=Costs(commission_per_order=50.0))
            def h(open: P, high: P, low: P, close: P) -> Orders:
                return Orders(entry=1.0, **kw)
            return h
        for engine in ENGINES:
            *_, before, step, _, _ = fed_chain(hold(), chain, engine)
            stops = [(x["contract"], x["price"], x["valid"]) for x in before.intents if x["reason"] == "account"]
            self.assertEqual(stops, [("NQZ26", 20000.0, "until_roll")])  # Z26 opens at 19,500, through it
            self.assertEqual([(f["kind"], f["contract"], f["price"]) for f in step.expected_fills],
                             [("roll", "NQZ26", 19500.0), ("roll", "NQH27", 19700.0), ("account", "NQH27", 19700.0)])
            self.assertEqual(step.values["roll_cost"], 100.0)
            step = fed_chain(hold(stop=from_entry(-0.02)), chain, engine)[FILL]
            self.assertEqual([(f["kind"], f["contract"], f["price"]) for f in step.expected_fills],
                             [("stop", "NQZ26", 19500.0)])


# --- how times are read --------------------------------------------------------------------------------------------
class TimesOfDay(unittest.TestCase):
    DAYS = pd.date_range("2024-01-01", periods=2)
    ONE, MANY = [3.0, 1.25, 7 / 9, math.nan], [8.0, 3.0, math.nan, math.nan]  # one instrument's, a panel's of two

    def returns(self, level, names=(None, None), days=DAYS):
        index = pd.MultiIndex.from_product([days, level], names=names)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return forward_returns(pd.Series([1.0, 4.0, 9.0, 16.0], index))

    def test_text(self):
        for level in (["9:30", "10:30"], ["09:30", "10:30"], ["09:30:00", "10:30:00.5"], ["09:30 AM", "01:30 PM"],
                      ["9:30am", "1:30pm"], ["9 AM", "10 AM"], ["9:30 a.m.", "1:30 p.m."],
                      ["09:30-05:00", "10:30-05:00"], ["0:00", "24:00"]):
            for days in (self.DAYS, self.DAYS.strftime("%Y-%m-%d"), [20240101, 20240102], list(self.DAYS.date)):
                with self.subTest(level):
                    np.testing.assert_allclose(self.returns(level, days=days), self.ONE)

    def test_the_name_settles_it(self):
        for level in ([930, 1030], ["0930", "1030"], [93000, 103000], [9, 10], [9.5, 10.5], [570, 571], ["open", "close"],
                      list(self.DAYS + pd.Timedelta("9h"))):
            for name in ("time", "Time", "bar_time", "hour", "minute", "time_of_day"):
                with self.subTest(level, name=name):
                    np.testing.assert_allclose(self.returns(level, ("date", name)), self.ONE)
        for level in ([930, 1030], ["0930", "1030"], [93000, 103000]):
            for name in ("instrument", "permno", "ticker", "expiry"):
                with self.subTest(level, name=name):
                    np.testing.assert_allclose(self.returns(level, ("date", name)), self.MANY)

    def test_numbers_that_could_be_either_are_refused(self):
        for level in ([930, 1030], ["0930", "1030"], [930.0, 1600.0], [93000, 160000], [0, 930]):
            for names in ((None, None), ("date", None), ("date", "level_1")):
                with self.subTest(level), self.assertRaisesRegex(ValueError, "can be times of day or instruments"):
                    self.returns(level, names)
        with self.assertRaises(ValueError) as e:
            self.returns([930, 1030])
        self.assertEqual(str(e.exception), (
            "`forward_returns` can't tell what the second level of the index holds: numbers such as 930 and 1030 can "
            "be times of day or instruments. Name the levels: `prices.index.names = [\"date\", \"time\"]` for one "
            "instrument's prices, or `[\"date\", \"instrument\"]` for a panel's"))

    def test_everything_else_stays_a_panel(self):
        for level in (["A", "B"], ["9:30", "SPY"], [0, 1], [9, 10], [960, 1030], [930, 2560], [10107, 14593],
                      [-930, 930], [930.5, 1030.0], ["25:30", "10:30"], ["9", "10"]):
            with self.subTest(level):
                np.testing.assert_allclose(self.returns(level), self.MANY)

    def test_clear_times_whatever_the_first_level_holds(self):
        for days in ([1, 2], ["Mon", "Tue"], ["day", "night"], self.DAYS):
            for level in ([dt.time(9, 30), dt.time(10, 30)], ["09:30", "10:30"], ["9:30 AM", "1:30 PM"],
                          list(pd.to_timedelta(["9h", "10h"]))):
                with self.subTest(level, days=days):
                    np.testing.assert_allclose(self.returns(level, days=days), self.ONE)
            np.testing.assert_allclose(self.returns([930, 1030], ("day", "time"), days), self.ONE)

    def test_an_instruments_name_comes_before_a_time_in_it(self):
        for name in ("expiry_time", "expiration_time", "time_series_id"):
            for level in ([930, 1030], ["A", "B"], list(pd.to_datetime(["2024-03-15", "2024-06-21"]))):
                with self.subTest(level, name=name):
                    np.testing.assert_allclose(self.returns(level, ("date", name)), self.MANY)

    def test_the_wrong_way_round_is_still_refused(self):
        for level, names in ((self.DAYS, ("permno", "date")), (["09:30", "10:30"], ("symbol", "time"))):
            with self.assertRaisesRegex(ValueError, "is indexed by instrument, then time"):
                self.returns(level, names, ["A", "B"])


class WarnsWhereItMatters(unittest.TestCase):
    def codes(self, call, *args, **kwargs):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            call(*args, **kwargs)
        return [str(x.message)[:5] for x in w if issubclass(x.category, weir.WeirWarning)]

    def test_text_dates(self):
        """Quiet for a stock's daily bars; a warning where a bar is far from one business day."""
        @strategy(capital=10_000.0)
        def hold(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0)
        days = pd.bdate_range("2023-01-02", periods=300)
        some = np.random.default_rng(0).random(300)
        half_hours = pd.DatetimeIndex([d + pd.Timedelta(minutes=570 + 30 * k) for d in days[:5] for k in range(13)])
        for name, times, how, want in (
                ("daily", days, "%Y-%m-%d", []), ("at midnight", days, "%Y-%m-%d %H:%M:%S", []),
                ("at the close", days + pd.Timedelta("16h"), "%Y-%m-%d %H:%M", []),
                ("holidays", days[some > 0.05], "%Y-%m-%d", []), ("gaps", days[some > 0.3], "%Y-%m-%d", []),
                ("a week", days[:5], "%Y-%m-%d", []), ("two bars", days[:2], "%Y-%m-%d", []),
                ("with weekends", pd.date_range("2023-01-01", periods=300), "%Y-%m-%d", ["W0983"]),
                ("weekly", days[4::5], "%Y-%m-%d", ["W0983"]), ("monthly", days[::21], "%Y-%m-%d", ["W0983"]),
                ("half hours", half_hours, "%Y-%m-%d %H:%M", ["W0983"]),
                ("twice a day", (days + pd.Timedelta("9h")).union(days + pd.Timedelta("13h")), "%Y-%m-%d %H:%M",
                 ["W0983"])):
            with self.subTest(name):
                close = 100.0 + np.sin(np.arange(len(times)))
                df = pd.DataFrame({c: close for c in ("open", "high", "low", "close")}, index=times.strftime(how))
                self.assertEqual(self.codes(hold.backtest, df), want)
                self.assertEqual(self.codes(hold.live().warmup, df), want)

    def test_a_panels_whole_number_dates(self):
        """A warning only if the table has a split of an instrument in the data."""
        @strategy(capital=10_000.0, sleeves=2, splits=True)
        def hold(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0)

        @portfolio(capital=10_000.0, splits=True)
        def half(open: Price, close: Price) -> Weights:
            return Weights(where(close > 0, 0.5, 0.0))
        days = pd.date_range("2024-01-01", periods=8).strftime("%Y%m%d").astype("int64")
        data = pd.DataFrame(100.0, columns=["open", "high", "low", "close"],
                            index=pd.MultiIndex.from_product([days, ["A", "B"]], names=["date", "stock"]))

        def table(*rows):
            return pd.DataFrame(rows, columns=["instrument", "effective", "kind", "value"])
        at = pd.Timestamp("2024-01-04", tz="UTC")
        for actions, want in ((table(), []), (table(("C", at, "split", 2.0)), ["W0918"]),
                              (table(("A", at, "dividend", 0.5)), []), (table(("A", at, "split", 1.0)), []),
                              (table(("B", at, "split", 2.0)), ["W0983"])):
            for prog in (hold, half):
                for engine in ENGINES:
                    with self.subTest(prog.name, engine=engine, actions=actions.values.tolist()):
                        self.assertEqual(self.codes(prog.backtest, data, actions=actions, engine=engine), want)
                        live = prog.live(universe=["A", "B"], engine=engine)
                        self.assertEqual(self.codes(live.warmup, data, actions=actions), want)


if __name__ == "__main__":
    unittest.main()
