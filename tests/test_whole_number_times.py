"""Whole-number times are microseconds since 1970 in every function that takes times, as in a backtest.

Some helpers gave them to pandas, which takes whole numbers for nanoseconds: every time fell in January 1970. Each is
compared here with the same call on timestamps."""

import unittest
import warnings

import numpy as np
import pandas as pd

import weir
from weir import (Costs, Events, Orders, Price, Time, WeirWarning, actions, calendars, clock,
                  fillna, margin, strategy, units)
from weir import futures as wf
from weir.account_rules import AccountRules, MaxDrawdown
from weir.research import walk_forward

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
CME = weir.Calendar.session("America/Chicago", "17:00", "16:00")
HOURS = pd.date_range("2024-01-02", periods=48, freq="h", tz="UTC")
DAYS = pd.date_range("2024-01-02", periods=10, freq="D", tz="UTC")


def us(times):
    return times.as_unit("us").asi8


def told(fn, *a, **k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn(*a, **k)
    return out, [str(x.message)[:5] for x in w if issubclass(x.category, WeirWarning)]


def bars(times):
    c = 100.0 + np.arange(len(times)) % 7
    return pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c}, index=times)


def panel(times):
    b = bars(times)
    return pd.concat({"A": b, "B": b * 2}).swaplevel().sort_index()


FORMS = {  # what a column or an index of whole numbers can be
    "int64": lambda t: pd.Index(us(t)),
    "float64": lambda t: pd.Index(us(t).astype(float)),
    "Int64": lambda t: pd.Index(pd.array(us(t), dtype="Int64")),
    "object": lambda t: pd.Index(us(t).tolist(), dtype=object),
}


class Reading(unittest.TestCase):
    def test_every_form(self):
        for form, make in FORMS.items():
            with self.subTest(form):
                np.testing.assert_array_equal(clock.times_us(make(HOURS)), us(HOURS))
        for same in (HOURS, HOURS.tz_localize(None), HOURS.tz_convert("America/New_York"), pd.Series(HOURS),
                     HOURS.as_unit("ns"), HOURS.astype(str), list(HOURS),
                     pd.Index(HOURS.to_pydatetime(), dtype=object)):
            np.testing.assert_array_equal(clock.times_us(same), us(HOURS))
        mixed = [HOURS[0], int(us(HOURS)[1]), HOURS[2]]
        np.testing.assert_array_equal(clock.times_us(mixed), us(HOURS)[:3])

    def test_nanoseconds_are_refused_with_what_to_do(self):
        with self.assertRaisesRegex(ValueError, 'nanoseconds since 1970: convert them with .*unit="ns"'):
            clock.times_us(HOURS.as_unit("ns").asi8)


class Funding(unittest.TestCase):
    def test_every_mix_of_events_and_bars(self):
        at = HOURS[[8, 16, 24, 32]]
        for by in (bars, panel):
            for form, make in FORMS.items():
                def events(times):
                    ev = pd.DataFrame({"known_at": times, "rate": [0.01, -0.02, 0.03, 0.01]})
                    return ev if by is bars else pd.concat([ev.assign(instrument=n) for n in "AB"])
                want = margin.funding_per_bar(events(at), by(HOURS), bar="1h").to_numpy()
                self.assertEqual(np.count_nonzero(want), 4 if by is bars else 8)
                for ev, b in ((make(at), HOURS), (at, make(HOURS)), (make(at), make(HOURS))):
                    with self.subTest(form, by=by.__name__):
                        got, codes = told(margin.funding_per_bar, events(ev), by(b), bar="1h")
                        np.testing.assert_array_equal(got.to_numpy(), want)
                        self.assertEqual(codes, [])

    def test_the_account(self):
        """The hunter's case: 9,500 instead of 9,440."""
        @strategy(size=units(1), capital=10_000.0, bar="1h", costs=Costs())
        def hold(open: Price, high: Price, low: Price, close: Price, funding: Price) -> Orders:
            return Orders(entry=1.0, funding=funding)
        b = bars(HOURS)
        ev = pd.DataFrame({"known_at": HOURS[[8, 16]], "rate": [0.1, 0.2]})
        paid = [hold.backtest(b, funding=margin.funding_per_bar(e, b, bar="1h")).equity.iloc[-1]
                for e in (ev, ev.assign(known_at=us(HOURS[[8, 16]])))]
        self.assertEqual(paid[0], paid[1])
        self.assertLess(paid[0], 9_980.0)

    def test_seconds_and_milliseconds_are_said(self):
        ev = pd.DataFrame({"known_at": HOURS[[8]], "rate": [0.01]})
        for scale in (1_000, 1_000_000):
            self.assertEqual(told(margin.funding_per_bar, ev.assign(known_at=us(HOURS[[8]]) // scale), bars(HOURS),
                                  bar="1h")[1], ["W0983"])
            for by, e in ((bars, ev), (panel, ev.assign(instrument="A"))):
                self.assertEqual(told(margin.funding_per_bar, e, by(us(HOURS) // scale), bar="1h")[1], ["W0983"])

    def test_a_missing_time_is_refused(self):
        """It was charged on the first bar."""
        ev = pd.DataFrame({"known_at": [HOURS[8], pd.NaT], "rate": [0.01, 0.01]})
        with self.assertRaisesRegex(ValueError, "`known_at` has missing values"):
            margin.funding_per_bar(ev, bars(HOURS), bar="1h")


class Splits(unittest.TestCase):
    TABLE = pd.DataFrame({"instrument": ["A"], "effective": [DAYS[4]], "kind": ["split"], "value": [2.0]})

    def test_split_column_and_unadjust(self):
        whole = self.TABLE.assign(effective=us(DAYS[[4]]))
        for by in (bars, panel):
            split = actions.split_column(by(DAYS), self.TABLE).to_numpy()
            raw = actions.unadjust(by(DAYS), self.TABLE, DAYS[-1])["close"].to_numpy()
            self.assertEqual(np.count_nonzero(split != 1.0), 1)
            self.assertEqual(raw[0], 200.0)
            for form, make in FORMS.items():
                for table in (self.TABLE, whole):
                    with self.subTest(form, by=by.__name__):
                        got, codes = told(actions.split_column, by(make(DAYS)), table)
                        np.testing.assert_array_equal(got.to_numpy(), split)
                        got, more = told(actions.unadjust, by(make(DAYS)), table, int(us(DAYS)[-1]))
                        np.testing.assert_array_equal(got["close"].to_numpy(), raw)
                        self.assertEqual(codes + more, [])

    def test_seconds_are_said(self):
        for by in (bars, panel):
            self.assertEqual(told(actions.split_column, by(us(DAYS) // 1_000_000), self.TABLE)[1], ["W0983"])
            seconds = self.TABLE.assign(effective=us(DAYS[[4]]) // 1_000_000)
            self.assertEqual(told(actions.unadjust, by(DAYS), seconds, DAYS[-1])[1], ["W0983"])


class BarSpacing(unittest.TestCase):
    def test_a_panel_of_whole_numbers(self):
        """W0951 said that the bars were 3600000 µs apart, a thousandth of the truth."""
        def make(bar):
            @strategy(size=units(1), sleeves=2, capital=10_000.0, bar=bar)
            def hold(t: Time, open: Price, high: Price, low: Price, close: Price,
                     paid: Events(rate=Price, bar=bar)) -> Orders:
                return Orders(entry=1.0, funding=fillna(paid.new_sum(paid.rate), 0.0))
            return hold
        ev = pd.DataFrame({"known_at": HOURS[[8]], "rate": [0.01], "instrument": ["A"]})
        for times in (HOURS, us(HOURS), us(HOURS).astype(float)):
            for engine in ENGINES:
                self.assertNotIn("W0951", told(make("1h").backtest, panel(times), paid=ev, engine=engine)[1])
                self.assertIn("W0951", told(make("30min").backtest, panel(times), paid=ev, engine=engine)[1])


class RowNumbers(unittest.TestCase):
    """A frame without times in its index: every split and settlement was left out without a word."""

    def test_they_are_refused(self):
        plain = bars(DAYS).reset_index(drop=True)
        at = pd.DataFrame({"known_at": DAYS[[4]], "rate": [0.01]})
        for call in (lambda b: actions.split_column(b, Splits.TABLE),
                     lambda b: actions.unadjust(b, Splits.TABLE, DAYS[-1]),
                     lambda b: margin.funding_per_bar(at, b, bar="1D")):
            with self.assertRaisesRegex(ValueError, r"on the bars' times: pass a frame indexed by time \(a Datetime"):
                call(plain)
            call(plain[:0])
            spaced = pd.RangeIndex(int(us(DAYS)[0]), int(us(DAYS)[-1]) + 1, 86_400_000_000)  # times, as a range
            np.testing.assert_array_equal(np.asarray(call(plain.set_axis(spaced))), np.asarray(call(bars(DAYS))))

    def test_a_backtest_says_the_same(self):
        @strategy(size=units(1), splits=True)
        def hold(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0)
        with self.assertRaisesRegex(ValueError, r"on the bars' times: pass a frame indexed by time \(a Datetime"):
            hold.backtest(bars(DAYS).reset_index(drop=True), actions=Splits.TABLE)


class Others(unittest.TestCase):
    def test_restamp_daily(self):
        for by in (bars, panel):
            want = calendars.restamp_daily(by(DAYS), "24/7")
            for make in FORMS.values():
                pd.testing.assert_frame_equal(calendars.restamp_daily(by(make(DAYS)), "24/7"), want)

    def test_check_continuous(self):
        days = pd.date_range("2024-01-02", periods=200, freq="B", tz="UTC")
        g = np.random.default_rng(0)
        c = pd.Series(18_000 * np.exp(np.cumsum(g.normal(0, 0.002, len(days)))), index=days)
        c.iloc[53:] *= 1.05  # 15 March 2024, the expiry
        want = told(wf.check_continuous, c, wf.NQ, calendar=CME)[0]
        self.assertGreater(len(want), 0)
        got = told(wf.check_continuous, c.set_axis(us(days)), wf.NQ, calendar=CME)[0]
        np.testing.assert_array_equal(got["return"].to_numpy(), want["return"].to_numpy())
        self.assertEqual(list(got["contract"]), list(want["contract"]))

    def test_account_rules_start(self):
        def params(start):
            @strategy(size=units(1), bar="1h",
                      account_rules=AccountRules(calendar="24/7", max_drawdown=MaxDrawdown(100.0), start=start))
            def hold(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
                return Orders(entry=1.0)
            return hold.ir.to_text()
        self.assertEqual(params(int(us(HOURS)[8])), params(HOURS[8]))

    def test_walk_forward_first_test(self):
        g = np.random.default_rng(1)
        for tz in ("UTC", "America/New_York", None):
            days = pd.date_range("2023-01-02", periods=400, freq="D", tz=tz)
            r = pd.DataFrame(g.normal(0, 0.01, (400, 3)), index=days, columns=list("abc"))
            first = days[200]
            want = walk_forward(r, train="100D", test="50D", first_test=first)
            instant = first if tz else first.tz_localize("UTC")
            got = walk_forward(r, train="100D", test="50D", first_test=int(clock.scalar_us(instant)))
            self.assertEqual(repr(got), repr(want))
            self.assertNotEqual(repr(got), repr(walk_forward(r, train="100D", test="50D")))


if __name__ == "__main__":
    unittest.main()
