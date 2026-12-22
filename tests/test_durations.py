"""One parser for every argument that takes a duration (design 0042, D14; audit C13).

Each argument is a function from what the user writes to the microseconds it reached, read from the compiled
program, the broker's settings or the object made. The same accepted and refused forms go through every one."""

import datetime as dt
import os
import random
import re
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

import weir  # noqa: E402
from weir import (Events, Orders, Price, Ratio, Time, WeirError, by_time, durations, ema, hours, lag,  # noqa: E402
                  minutes, rolling_corr, rolling_mean, rolling_median, seconds, session_close, signal, strategy,
                  timeframe, units, where)
from weir.account_rules import AccountRules, before_close, compile_rules  # noqa: E402
from weir.engine_py import ACCOUNT_PARAMS  # noqa: E402
from weir.calendars import CalendarError  # noqa: E402
from weir.futures import MNQ, NQ, Futures  # noqa: E402
from weir.live import Assembler  # noqa: E402
from weir.margin import funding_per_bar  # noqa: E402
from weir.research import walk_forward  # noqa: E402

MIN, H, DAY = 60_000_000, 3_600_000_000, 86_400_000_000

# what is written -> its length in µs; every argument that can hold the length takes all of them
ACCEPTED = [("90min", 90 * MIN), ("1.5h", 90 * MIN), ("1h30min", 90 * MIN), ("1H30MIN", 90 * MIN),
            ("30min1h", 90 * MIN), ("5400s", 90 * MIN), ("5400000ms", 90 * MIN), ("5400000000us", 90 * MIN),
            (".0625d", 90 * MIN), (dt.timedelta(minutes=90), 90 * MIN), (pd.Timedelta("90min"), 90 * MIN),
            (minutes(90), 90 * MIN), (hours(1) + minutes(30), 90 * MIN), ("1D", DAY), ("1d", DAY), ("24h", DAY)]
WEEK = [("1W", 7 * DAY), ("1w", 7 * DAY), ("7D", 7 * DAY), (dt.timedelta(days=7), 7 * DAY)]
# what is refused -> what its message says to write
REFUSED = [("5m", '"5min"'), ("5M", '"5min"'), ("1h5m", '"5min"'), ("2 days", '"2D"'), ("1hour", '"1h"'),
           ("08:00:00", '"8h"'), ("01:30:00", '"1h30min"'), ("5 min", '"5min"'), (" 5min", '"5min"'),
           ("5min\n", '"5min"'), ("1h 30min", '"1h30min"'), ("30sec", '"30s"'), ("500µs", '"500us"'), ("+5min", '"5min"'),
           ("D", '"1D"'), ("90", '"90min"'), ("5T", '"5min"'), ("100ns", '"5min"'), ("-5min", '"5min"'),
           ("P1D", '"5min"'), ("", '"5min"'), ("1e3s", '"5min"'), ("nonsense", '"5min"'),
           (np.timedelta64(90, "m"), "pd.Timedelta"), (np.timedelta64(5_400_000_000_000, "ns"), "pd.Timedelta"),
           (pd.offsets.Minute(90), "pd.Timedelta")]
NUMBERS = [300_000_000, 300_000_000.0, np.int64(300_000_000), 0]  # of what?
OUT_OF_RANGE = ["0.5us", "1.0000001s", pd.Timedelta(1500, "ns"), "0.3333333333333333h"]
ZERO = ["0s", dt.timedelta(0)]


def nodes(fn, op):
    return [n.params for n in signal(fn).ir.nodes if n.op == op]


def rolling(w):
    def f(t: Time, x: Ratio):
        return rolling_mean(x, w)
    return nodes(f, "trmean")[0][0]


def pandas_rolling(w):
    def f(t: Time, x: Ratio):
        return x.rolling(w).mean()
    return nodes(f, "trmean")[0][0]


def rolling_order(w):
    def f(t: Time, x: Ratio):
        return rolling_median(x, w)
    return next(p for n in signal(f).ir.nodes for p in n.params if p >= MIN)


def rolling_pair(w):
    def f(t: Time, x: Ratio, y: Ratio):
        return rolling_corr(x, y, w)
    return next(p for n in signal(f).ir.nodes for p in n.params if p >= MIN)


def halflife(w):
    def f(t: Time, x: Ratio):
        return ema(x, halflife=w)
    return nodes(f, "tema")[0][0]


def pandas_halflife(w):
    def f(t: Time, x: Ratio):
        return x.ewm(halflife=w, times=t).mean()
    return nodes(f, "tema")[0][0]


def tf(spec=None, bar="1min"):
    def f(t: Time, x: Ratio):
        return timeframe(spec, bar=bar).last(x)
    return next(n.params for n in signal(f).ir.nodes if n.op != "input")


def close_at(w):
    def f(t: Time):
        return where(session_close(t, "16:00", bar=w), 1.0, 0.0)
    return next(p[0] for p in nodes(f, "const") if p[0] >= 1_000 and p[0] != 16 * H)


def calendar_close(w):
    def f(t: Time):
        return where(session_close(t, bar=w, calendar="FX"), 1.0, 0.0)
    return next(p[0] for p in nodes(f, "const") if p[0] >= 1_000)


def events(**kw):
    def f(t: Time, x: Ratio, ev: Events(v=Ratio, **{"bar": "1h", **kw})):
        return x + ev.count()
    return signal(f).ir.events[0].decl


def event_count(w):
    def f(t: Time, x: Ratio, ev: Events(v=Ratio, bar="1h")):
        return x + ev.count(w)
    return next(p for n in signal(f).ir.nodes for p in n.params if p >= MIN)


def funded(**kw):
    @strategy(size=units(1), funding_pct=0.01, **{"bar": "1h", "funding_every": "8h", **kw})
    def s(open: Price, high: Price, low: Price, close: Price, x: Ratio) -> Orders:
        return Orders(entry=x > 1, exit=x < 1)
    return s._financing_params


def funding_bar(w):
    """The bar length seen from outside: how long after a bar's start a settlement still belongs to it."""
    start = pd.Timestamp("2024-01-01")
    bars = pd.DataFrame({"close": [1.0, 1.0]}, index=[start, start + pd.Timedelta(days=30)])
    lo, hi = 0, 30 * DAY
    while hi - lo > 1:
        mid = (lo + hi) // 2
        ev = pd.DataFrame({"known_at": [start + pd.Timedelta(mid, "us")], "rate": [0.1]})
        lo, hi = (mid, hi) if funding_per_bar(ev, bars, bar=w).iloc[0] != 0.0 else (lo, mid)
    return lo


def flat_by(w):
    params, found = compile_rules(AccountRules(calendar="24/7", flat_by=before_close(w)), 1e5, "1min", None)
    if found:
        raise WeirError(found)
    return params[ACCOUNT_PARAMS.index("flat_value")]


def rules_bar(w):
    params, _ = compile_rules(AccountRules(calendar="24/7", max_contracts=1), 1e5, w, None)
    return params[ACCOUNT_PARAMS.index("bar")]


def deadline(w):
    @signal
    def f(x: Ratio):
        return weir.cs_rank(x)
    return round(f.live(universe=[]).assembler(deadline=w).deadline * 1e6)


def wf(train, test):
    """The first training window's length, from an index on the hour (half hours and whole days fall on it)."""
    idx = pd.date_range("2024-01-01", periods=48 * 30, freq="30min")
    r = pd.DataFrame(np.random.default_rng(0).normal(0, 0.01, (len(idx), 2)), index=idx)
    w = walk_forward(r, train=train, test=test)["windows"]
    return w, idx


def wf_train(w):
    out, idx = wf(w, "7D")
    return (out["test_start"].iloc[0] - idx[0]) // pd.Timedelta(1, "us")


def wf_test(w):
    out, _ = wf("7D", w)
    return (out["test_start"].iloc[1] - out["test_start"].iloc[0]) // pd.Timedelta(1, "us")


class Arguments(unittest.TestCase):
    """One test per argument. The PR's table maps each to its line here."""

    def check(self, read, accepted=ACCEPTED + WEEK, zero=False, numbers=NUMBERS, error=(ValueError, WeirError)):
        for w, want in accepted:
            with self.subTest(accepts=w):
                self.assertEqual(read(w), want)
        for w, hint in REFUSED:
            with self.subTest(refuses=w):
                with self.assertRaises(error) as e:
                    read(w)
                self.assertIn(hint, str(e.exception))
        for w in numbers:
            with self.subTest(refuses=w), self.assertRaises(error):
                read(w)
        for w in OUT_OF_RANGE + ([] if zero else ZERO):
            with self.subTest(refuses=w), self.assertRaises(error):
                read(w)
        for w in ZERO if zero else []:
            with self.subTest(accepts=w):
                self.assertEqual(read(w), 0)

    def test_rolling_window(self):
        self.check(rolling, numbers=[])            # a number is a count of ticks
        self.check(pandas_rolling, numbers=[])

    def test_rolling_window_of_the_order_statistics(self):
        self.check(rolling_order, numbers=[])

    def test_rolling_window_of_two_series(self):
        self.check(rolling_pair, numbers=[])

    def test_ema_halflife(self):
        self.check(halflife)
        self.check(pandas_halflife)

    def test_timeframe_spec(self):
        self.check(lambda w: tf(w)[2], ACCEPTED + WEEK[:2])  # a week is "1W", not a length (CalendarPeriods)

    def test_timeframe_bar(self):
        self.check(lambda w: tf("month", w)[4])

    def test_session_close_bar(self):
        self.check(close_at)
        self.check(calendar_close)

    def test_events_bar(self):
        self.check(lambda w: events(bar=w).bar)

    def test_events_delay(self):
        self.check(lambda w: events(delay=w).delay, zero=True)
        self.assertEqual(events().delay, 0.0)

    def test_event_count_window(self):
        self.check(event_count)

    def test_by_time_bar(self):
        self.check(lambda w: by_time([("09:30", "09:45", 0.03)], 0.01, tz="UTC", bar=w).bar_us)

    def test_strategy_bar(self):
        self.check(lambda w: funded(bar=w)[4])

    def test_strategy_funding_every(self):
        self.check(lambda w: funded(funding_every=w)[3])

    def test_strategy_bar_with_account_rules(self):
        self.check(rules_bar)

    def test_futures_bar(self):
        self.check(lambda w: Futures(NQ, bar=w).bar_us, ACCEPTED)
        for w in ("1W", "7h"):                     # a chain's bar divides the day
            with self.assertRaisesRegex(ValueError, "divides a day"):
                Futures(NQ, bar=w)

    def test_a_futures_strategys_bar(self):
        def make(bar):
            @strategy(size=weir.contracts(1), futures=Futures(MNQ, bar="90min"), bar=bar)
            def s(open: Price, high: Price, low: Price, close: Price) -> Orders:
                return Orders(entry=close > open)
            return s
        for w, us in ACCEPTED:
            with self.subTest(w=w):
                if us == 90 * MIN:
                    make(w)
                else:
                    with self.assertRaisesRegex(ValueError, "give one bar length"):
                        make(w)
        with self.assertRaisesRegex(ValueError, '"5min"'):
            make("5m")

    def test_funding_per_bar_bar(self):
        self.check(funding_bar)

    def test_before_close(self):
        self.check(flat_by, ACCEPTED[:-3], error=WeirError)

    def test_assembler_deadline(self):
        self.check(deadline, zero=True)
        with self.assertRaisesRegex(ValueError, 'write `"0.5s"`'):  # a number was seconds here
            deadline(0.5)
        self.assertIsNone(Assembler(weir.signal(_rank).live(universe=[])).deadline)

    def test_walk_forward_train(self):
        self.check(wf_train, numbers=[])           # a number is a count of periods

    def test_walk_forward_test(self):
        self.check(wf_test, numbers=[])

    def test_calendar_table_spec(self):
        cal = weir.Calendar("UTC")
        for w, us in ACCEPTED:
            if isinstance(w, str):
                self.assertEqual(cal.table(w).period, us)
        for w, hint in REFUSED:
            if isinstance(w, str):
                with self.subTest(w=w), self.assertRaises(CalendarError) as e:
                    cal.table(w)
                self.assertIn(hint, " ".join(e.exception.hints))


def _rank(x: Ratio):
    return weir.cs_rank(x)


class CalendarPeriods(unittest.TestCase):
    """``timeframe()``'s "1D", "1W" and "month" stay calendar periods."""

    def test_periods_follow_the_calendar(self):
        ny = dict(bar="1h", tz="America/New_York")
        idx = pd.date_range("2024-02-26", "2024-04-15", freq="h", tz="UTC")   # over the 10 March DST change
        for spec, freq in (("1D", "D"), ("1d", "D"), ("1W", "W-SUN"), ("month", "M")):
            def f(t: Time, x: Ratio):
                return timeframe(spec, **ny).start
            with self.subTest(spec=spec), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                got = np.asarray(signal(f).backtest(t=idx, x=np.ones(len(idx))), dtype=float)
                days = pd.date_range("2023-12-01", idx[-1].tz_localize(None), freq="D")   # the one before too
                local = days.to_period(freq).start_time
                want = local.tz_localize("America/New_York").tz_convert("UTC")
                want = np.asarray((want - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(1, "us"), dtype=float)
                seen = ~np.isnan(got)
                self.assertGreater(seen.sum(), 100)
                self.assertLessEqual(set(got[seen]), set(want))

    def test_a_bar_is_a_length(self):
        self.assertEqual(tf("month", "1D")[4], DAY)
        self.assertEqual(tf("month", "1W")[4], 7 * DAY)
        for w in ("month", "1M", "M"):
            with self.subTest(w=w), self.assertRaises(WeirError):
                tf("month", w)

    def test_months_and_several_days_are_refused(self):
        for spec, message in (("1M", "month"), ("M", "month"), ("3D", "multi-day"), ("2W", "multi-week"),
                              ("7D", "multi-day"),
                              (dt.timedelta(days=7), "divide a day"), ("48h", "divide a day"), (" 1D ", '"1D"'), ("1 W", '"1W"')):
            with self.subTest(spec=spec), self.assertRaisesRegex(WeirError, message):
                tf(spec)


class Parser(unittest.TestCase):
    def test_exact(self):
        """The text is read exactly: never rounded to a whole microsecond, never a µs off."""
        self.assertEqual(durations.parse("0.000001s"), 1)
        self.assertEqual(durations.parse("8.56246h"), 30_824_856_000)
        self.assertEqual(durations.parse(f"{2 ** 53 - 1}us"), 2 ** 53 - 1)
        self.assertEqual(durations.parse(pd.Timedelta(3, "D") + pd.Timedelta(1, "us")), 3 * DAY + 1)
        for bad in (f"{2 ** 53}us", "105000D", "9" * 5000 + "D", dt.timedelta.max, dt.timedelta.min,
                    "0." + "3" * 50 + "s", True, None, b"5min", float("nan"), float("inf"), 1e300, object()):
            with self.subTest(bad=str(bad)[:30]), self.assertRaises(durations.DurationError):
                durations.parse(bad)

    def test_a_long_fraction_is_refused_not_moved(self):
        """0.8 read "83049.4D" (227 years) through a float, a µs short. The same text must not mean another length,
        so it is refused, with the whole number of microseconds to write."""
        self.assertNotEqual(float("83049.4") * DAY, 7_175_468_160_000_000)
        with self.assertRaisesRegex(durations.DurationError, '"7175468160000000us"'):
            durations.parse("83049.4D")
        self.assertEqual(durations.parse("7175468160000000us"), 7_175_468_160_000_000)

    def test_same_length_as_pandas(self):
        """`bar=`, `funding_every=` and the rest used ``pd.Timedelta``: a string both take means one length."""
        rng, both = random.Random(0), 0
        for _ in range(4000):
            text = "".join(f"{rng.choice([rng.randrange(1, 400), round(rng.uniform(0, 50), rng.randrange(1, 5))])}"
                           f"{rng.choice(['us', 'ms', 's', 'min', 'h', 'D', 'W', 'H', 'MIN', 'd'])}"
                           for _ in range(rng.choice([1, 1, 2, 3])))
            try:
                got = durations.parse(text)
            except durations.DurationError:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    want = pd.Timedelta(text).value
                except ValueError:
                    continue
            both += 1
            self.assertLess(abs(want - got * 1000), 1000, text)  # pandas can be some ns off, where 0.8's `bar=` refused it
        self.assertGreater(both, 1000)

    def test_a_hint_is_a_duration_of_the_same_length(self):
        """What a message says to write is accepted, and pandas agrees on the length where it took the old form."""
        for w, _ in REFUSED:
            if not isinstance(w, str):
                continue
            with self.assertRaises(durations.DurationError) as e:
                durations.parse(w)
            for text in re.findall(r'`"([^"`]+)"`', e.exception.hint):
                if text in ("m", "M"):
                    continue
                with self.subTest(w=w, text=text):
                    self.assertGreater(durations.parse(text), 0)
        for number, unit, hint in ((300_000_000, "us", '"300000000us"'), (2, "s", '"2s"'), (0.25, "s", '"0.25s"'),
                                   (0, "s", '"0s"'), (0, "us", '"5min"'), (0.5, "us", '"5min"'), (-2, "s", '"5min"'),
                                   (1e300, "s", '"5min"'), (float("nan"), "s", '"5min"')):
            with self.subTest(number=number), self.assertRaises(durations.DurationError) as e:
                durations.parse(number, number=unit)
            self.assertIn(hint, e.exception.hint)
        for old, new in (("2 days", "2D"), ("1hour", "1h"), ("08:00:00", "8h"), ("01:30:15", "1h30min15s"),
                         ("5m", "5min"), ("1h 30min", "1h30min"), ("30sec", "30s"), ("1 day 2 hours", "1D2h")):
            with self.assertRaises(durations.DurationError) as e:
                durations.parse(old)
            self.assertIn(f'`"{new}"`', e.exception.hint)
            self.assertEqual(durations.parse(new) * 1000, pd.Timedelta(old).value)

    def test_constants(self):
        self.assertEqual(durations.parse(minutes(10) / 2.0), 5 * MIN)
        self.assertEqual(durations.parse(seconds(2) - seconds(2), zero=True), 0)
        for bad in (seconds(1) / 3.0, minutes(0), minutes(5) / minutes(1), minutes(-5)):
            with self.assertRaises(durations.DurationError):
                durations.parse(bad)

        def series(t: Time, x: Price):
            return rolling_mean(x, t - lag(t, 1))
        with self.assertRaisesRegex(WeirError, "constant, not a series"):
            signal(series)

    def test_count_only_windows_still_refuse_durations(self):
        def f(t: Time, x: Ratio):
            return weir.rolling_count(x > 1, "5min")
        with self.assertRaisesRegex(WeirError, "counts ticks"):
            signal(f)

    def test_numpy_timedelta_is_never_a_count(self):
        """``np.timedelta64`` is an integer to numpy: 50 ns was a 50-tick window, and an hour in ns 1000 hours."""
        w = np.timedelta64(50, "ns")
        self.assertIsInstance(w, np.integer)
        for read in (rolling, pandas_rolling, wf_train, deadline):
            with self.assertRaisesRegex((ValueError, WeirError), "pd.Timedelta"):
                read(w)

    def test_by_times_repr_reads_back(self):
        t = by_time([("09:30", "09:45", 0.03)], 0.01, tz="UTC", bar="5min")
        self.assertIn('bar="300000000us"', repr(t))
        self.assertEqual(by_time([("09:30", "09:45", 0.03)], 0.01, tz="UTC", bar="300000000us"), t)


if __name__ == "__main__":
    unittest.main()
