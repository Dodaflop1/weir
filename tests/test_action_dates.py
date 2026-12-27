"""What a date means in an actions or an event table never depends on the other rows: each value is read by its own
type, a date as the end of its day (``announced``) or its start (``effective``), a time as that time."""

import datetime as dt
import os
import random
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
import weir.futures as wf  # noqa: E402
from weir import Events, Orders, Price, Ratio, Time, WeirWarning, adjusted, pct_change, signal, strategy  # noqa: E402

NY = "America/New_York"
ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])


def us(text, tz=NY) -> float:
    return float(pd.Timestamp(text, tz=tz).as_unit("us").value // 1000)


def column(values):
    out = np.empty(len(values), dtype=object)
    out[:] = values
    return out


def actions(announced, effective, tz=NY, **more):
    n = len(announced)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        return weir.actions.events({"kind": ["split"] * n, "value": [2.0] * n, "announced": announced,
                                    "effective": effective, **more}, tz=tz)


DATE, TIME = dt.date(2024, 1, 3), dt.datetime(2024, 2, 1, 9, 30)


class ActionsTables(unittest.TestCase):
    def test_each_value_by_its_own_type(self):
        end, start = us("2024-01-04"), us("2024-01-03")
        dates = {"date": DATE, "text": "2024-01-03", "day": np.datetime64("2024-01-03", "D")}
        others = {"datetime": TIME, "aware": pd.Timestamp("2024-02-01 09:30", tz=NY), "us": int(us("2024-02-01 09:30")),
                  "date": dt.date(2024, 1, 31), "text date": "2024-01-31"}
        for a, date in dates.items():
            for b, other in others.items():
                for values in ([date, other], [other, date]):
                    with self.subTest(a=a, b=b, first=values[0]):
                        i = 0 if values[0] is date else 1
                        table = actions(column(values), column(values))
                        self.assertEqual((table["known_at"][i], table["effective"][i]), (end, start))
                        if "date" not in b:
                            self.assertEqual((table["known_at"][1 - i], table["effective"][1 - i]),
                                             (us("2024-02-01 09:30"),) * 2)

    def test_an_array_of_days(self):
        days = np.array(["2024-01-03", "2024-02-01"], dtype="datetime64[D]")
        table = actions(days, days)
        self.assertEqual(table["known_at"].tolist(), [us("2024-01-04"), us("2024-02-02")])
        self.assertEqual(table["effective"].tolist(), [us("2024-01-03"), us("2024-02-01")])

    def test_a_date_needs_a_zone_on_any_row(self):
        for values in ([DATE], [DATE, TIME], [TIME, DATE], [np.datetime64("2024-01-03", "D"), TIME]):
            with self.assertRaisesRegex(ValueError, "holds dates: say which time zone"):
                actions(column(values), column([TIME] * len(values)), tz=None)

    def test_text_that_mixes_dates_and_times(self):
        with self.assertRaisesRegex(ValueError, "`announced` is text that mixes dates .* and times"):
            actions(["2024-01-03", "2024-02-01 09:30"], [DATE, DATE])

    def test_dates_in_any_text_form(self):
        """Text dates are read together, in one format, as pandas finds it from the first."""
        for texts, days in ((["01/03/2024", "01/14/2024"], ["2024-01-03", "2024-01-14"]),
                            (["2024/01/03"], ["2024-01-03"]), (["03-01-2024"], ["2024-03-01"]),
                            (["2024.01.03"], ["2024-01-03"]), (["Jan 3 2024"], ["2024-01-03"]),
                            (["1/3/2024"], ["2024-01-03"]), (["20240103"], ["2024-01-03"]), (["2024-1-3"], ["2024-01-03"]),
                            (["1/3/2024", "01/14/2024"], ["2024-01-03", "2024-01-14"]),
                            (["13/02/2024", "01/03/2024"], ["2024-02-13", "2024-03-01"])):
            with self.subTest(texts=texts), warnings.catch_warnings():
                warnings.simplefilter("ignore")  # pandas says it reads 13/02/2024 with the day first
                table = actions(texts, texts)
                self.assertEqual(table["effective"].tolist(), [us(d) for d in days])
                self.assertEqual(table["known_at"].tolist(),
                                 [us(str(np.datetime64(d) + 1)) for d in days])

    def test_a_time_of_day_in_any_text_form(self):
        for text in ("20240103 0930", "202401030930", "20240103093000", "3 Jan 2024 0930", "2024/01/03 0930",
                     "20240103T0930", "2024-01-03 0930", "2024-01-03 9:30", "2024-01-03 9:30am"):
            with self.subTest(text=text):
                table = actions([text], [DATE])
                self.assertEqual(table["known_at"].tolist(), [us("2024-01-03 09:30")])
        for text in ("20240103 0000", "202401030000", "3 Jan 2024 0000", "2024/01/03 0000", "2024-01-03 00:00"):
            with self.subTest(text=text):  # a midnight given as a time isn't the end of the day
                self.assertEqual(actions([text], [DATE])["known_at"].tolist(), [us("2024-01-03")])
        with self.assertRaisesRegex(ValueError, "is text that mixes dates"):
            actions(["20240103", "20240104 0930"], [DATE, DATE])

    def test_text_dates_of_different_lengths(self):
        table = actions([DATE, DATE], ["1/3/2024", "01/14/2024"])
        self.assertEqual(table["effective"].tolist(), [us("2024-01-03"), us("2024-01-14")])

    def test_unadjust_as_of_text(self):
        bars = pd.DataFrame({"close": [1.0, 2.0]}, index=pd.date_range("2024-01-01", periods=2, tz="UTC"))
        table = actions([dt.date(2023, 1, 1)], [dt.date(2024, 1, 2)])
        for as_of in ("2024-01-03", "01/03/2024", "Jan 3 2024"):
            with self.subTest(as_of=as_of):
                self.assertEqual(weir.actions.unadjust(bars, table, as_of=as_of, tz=NY)["close"].tolist(), [2.0, 4.0])

    def test_one_timestamp_for_every_row(self):
        table = weir.actions.events({"kind": ["split"] * 2, "value": [2.0, 3.0], "announced": pd.Timestamp("2024-01-03 10:00"),
                                     "effective": pd.Timestamp("2024-01-05")}, tz=NY)
        self.assertEqual(table["known_at"].tolist(), [us("2024-01-03 10:00")] * 2)
        self.assertEqual(table["effective"].tolist(), [us("2024-01-05")] * 2)

    def test_an_empty_table(self):
        for empty in ([], np.array([], dtype="datetime64[D]"), pd.Series([], dtype=object)):
            table = weir.actions.events({"kind": [], "value": [], "announced": empty, "effective": empty}, tz=NY)
            self.assertEqual(len(table["known_at"]), 0)

    def test_missing_text_is_named_as_missing(self):
        for missing in ("NaT", "nan"):
            with self.assertRaisesRegex(ValueError, "`announced` has missing values .* at row 1"):
                actions(["2024-01-03", missing], [DATE, DATE])

    def test_a_later_row_changes_no_earlier_result(self):
        """The reported case: a split announced on its ex-date, and years of rows after it."""
        @signal
        def ret(t: Time, close: Price) -> Ratio:
            return pct_change(adjusted(close), 1)
        bars = pd.DataFrame({"close": [100.0, 100, 100, 50, 50, 50, 50, 50]},
                            index=pd.date_range("2024-01-09 14:30", periods=8, freq="6h", tz="UTC"))
        ex = dt.date(2024, 1, 10)
        for engine in ENGINES:
            want = ret.backtest(bars, actions=actions([ex], [ex]), engine=engine)
            got = ret.backtest(bars, actions=actions(column([ex, TIME]), column([ex, TIME])), engine=engine)
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
            self.assertEqual(np.nanmin(want), -0.5)

    def test_appending_rows_never_moves_earlier_ones(self):
        r = random.Random(0)
        moved = refused = 0

        def value(kind, day):
            stamp = dt.datetime(2024, 1, 1, r.randrange(24), 30) + dt.timedelta(days=day)
            return {"date": stamp.date(), "day": np.datetime64(stamp.date(), "D"), "time": stamp,
                    "aware": pd.Timestamp(stamp, tz=r.choice([NY, "UTC"])), "us": int(us(stamp, "UTC")),
                    "text date": str(stamp.date()), "text time": str(stamp), "none": None}[kind]
        kinds = ["date", "day", "time", "aware", "us", "text date", "text time", "none"]
        for case in range(300):
            some = r.sample(kinds, r.randint(1, 3))
            rows = [(value(r.choice(some), 2 * i), value(r.choice([k for k in some if k != "none"] or ["date"]), 2 * i))
                    for i in range(6)]
            made = []
            for k in range(1, 7):
                try:
                    t = actions(column([a for a, _ in rows[:k]]), column([e for _, e in rows[:k]]))
                    made.append((k, t["known_at"].tolist(), t["effective"].tolist()))
                except ValueError as e:
                    self.assertIn("text that mixes", str(e))
                    refused += 1
            for k, known, effective in made[:-1]:
                last = made[-1]
                self.assertEqual((known, effective), (last[1][:k], last[2][:k]), rows)
                moved += 1
        self.assertGreater(moved, 800)
        self.assertGreater(refused, 20)


class EventTables(unittest.TestCase):
    BARS = pd.DataFrame({"close": np.arange(12.0) + 100},
                        index=pd.date_range("2024-01-02", periods=12, freq="6h", tz="UTC"))

    def test_dates_end_refuses_text_with_a_time(self):
        @signal
        def f(t: Time, close: Price, e: Events(v=Ratio, bar="6h", dates="end", tz="UTC")) -> Ratio:
            return e.v
        for late in ("2024-01-04 09:30", "2024-01-04T09:30:00", dt.datetime(2024, 1, 4, 9, 30)):
            with self.assertRaisesRegex(ValueError, "row 1 has a time of day"):
                f.backtest(self.BARS, e=pd.DataFrame({"known_at": column(["2024-01-03", late]), "v": [1.0, 2.0]}))
        for values in (["2024-01-03", "2024-01-04"], [DATE, "2024-01-04"], ["2024-01-03", dt.date(2024, 1, 4)]):
            table = weir.events.prepare(f.event_inputs[0][1], {"known_at": column(values), "v": [1.0, 2.0]}, single=True)
            self.assertEqual(table.known_at.tolist(), [us("2024-01-04", "UTC"), us("2024-01-05", "UTC")])

    def test_a_date_on_any_row_is_refused_without_dates(self):
        @signal
        def f(t: Time, close: Price, e: Events(v=Ratio, bar="6h")) -> Ratio:
            return e.v
        for values in ([DATE, TIME], [TIME, DATE]):
            with self.assertRaisesRegex(ValueError, "holds dates, not times"):
                f.backtest(self.BARS, e=pd.DataFrame({"known_at": column(values), "v": [1.0, 2.0]}))

    def test_periods_keep_their_times(self):
        @signal
        def f(t: Time, close: Price, e: Events(v=Ratio, bar="6h", period=True, vintage="pit")) -> Ratio:
            return e.v
        times = [dt.datetime(2024, 1, 3, 1), dt.datetime(2024, 1, 4, 1)]
        late = dt.datetime(2024, 1, 2, 5)
        for periods, want in (([dt.date(2024, 1, 1), late], ["2024-01-01", "2024-01-02 05:00"]),
                              ([late, dt.date(2024, 1, 3)], ["2024-01-02 05:00", "2024-01-03"]),
                              ([dt.date(2024, 1, 1), "2024-01-02"], ["2024-01-01", "2024-01-02"])):
            table = weir.events.prepare(f.event_inputs[0][1], {"known_at": times, "v": [1.0, 2.0],
                                                               "period": column(periods)}, single=True)
            self.assertEqual(table.columns[-1], [us(w, "UTC") for w in want])


class ContractTables(unittest.TestCase):
    def test_microseconds_beside_datetimes(self):
        last = [int(us("2024-03-15 13:30", "UTC")), dt.datetime(2024, 6, 21, 13, 30)]
        _, got, _, _ = wf._table(pd.DataFrame({"contract": ["NQH24", "NQM24"], "last_trade": column(last)}))
        self.assertEqual(got.tolist(), [us("2024-03-15 13:30", "UTC"), us("2024-06-21 13:30", "UTC")])


class Live(unittest.TestCase):
    def test_a_date_is_refused_and_changes_nothing(self):
        @signal
        def adjusts(t: Time, close: Price) -> Ratio:
            return pct_change(adjusted(close), 1)

        @strategy(splits=True)
        def splits(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(1.0)
        for program in (adjusts, splits):
            for engine in ENGINES:
                live = program.live(engine=engine)
                before = live.state_bytes()
                for field in ("effective", "known_at"):
                    for date in (DATE, np.datetime64("2024-01-03", "D"), "2024-01-03"):
                        if (program, field, date) == (adjusts, "known_at", "2024-01-03"):
                            continue  # never read as a time: not a number
                        with self.subTest(program=program.name, engine=engine, field=field, date=date):
                            with self.assertRaisesRegex(ValueError, "is a date"):
                                live.event("actions", **{"known_at": TIME, "effective": TIME, "split": 2.0,
                                                         field: date})
                            self.assertEqual(live.state_bytes(), before)
                live.event("actions", known_at=TIME, effective=TIME, split=2.0)
            if program is splits:  # text with a time of day, written without a colon, is a time
                program.live().event("actions", known_at=TIME, effective="20240103 0930", split=2.0)


if __name__ == "__main__":
    unittest.main()
