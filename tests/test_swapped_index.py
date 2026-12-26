"""A panel indexed (instrument, time) instead of (time, instrument): refused when it is certain, W0984 when it isn't,
and nothing for a panel that is right (``weir.index_order``).

With whole-number ids, such as CRSP's PERMNO, it ran and meant nothing: the ids were read as times and the dates as
instruments. Each refusal's own advice is run here, and must give the panel that was meant."""

import re
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

import weir
from weir import (Costs, Orders, Price, Ratio, Time, WeirWarning, Weights, actions, calendars, cs_rank, ema,
                  lag, margin, portfolio, signal, strategy, sweep, units)
from weir import index_order
from weir.index_order import levels
from weir.overfitting import ic_series
from weir.research import fragility
from weir.run.errors import DataError
from weir.run.sources import CsvBars

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
IDS = [10107, 14593, 90319]
NAMES = ["AAPL", "IBM", "MSFT"]
DAYS = pd.date_range("2024-01-02", periods=30, freq="B")
SPRING = pd.date_range("2024-02-20", periods=30, freq="B")  # New York's clocks change on 10 March
CRSP = ("permno", "date")
WRONG = "indexed by instrument, then time"


def right(times=DAYS, instruments=IDS, names=("date", "permno"), seed=0):
    """A panel as Weir takes it: (time, instrument)."""
    g = np.random.default_rng(seed)
    index = pd.MultiIndex.from_product([times, instruments], names=names)
    c = 100.0 + g.normal(size=(len(times), len(instruments))).cumsum(axis=0).ravel()
    o = c + g.normal(size=len(c)) * 0.2
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.1, "low": np.minimum(o, c) - 0.1, "close": c,
                         "volume": 1e6}, index=index)


def swapped(panel, names="keep"):
    out = panel.swaplevel().sort_index()
    return out if names == "keep" else out.rename_axis(list(names))


@signal
def change(close: Price) -> Ratio:
    return close / lag(close, 1) - 1


@signal
def rank(close: Price) -> Ratio:
    return cs_rank(close)


@signal
def timed(t: Time, close: Price) -> Price:
    return weir.rolling_mean(close, "5D")


def crossing(sleeves=60, slippage=0.0):
    @strategy(size=units(1), sleeves=sleeves, capital=6000.0, costs=Costs(slippage=slippage))
    def cross(open: Price, high: Price, low: Price, close: Price) -> Orders:
        up = close > ema(close, 5)
        return Orders(entry=up, exit=~up)
    return cross


@portfolio
def book(open: Price, high: Price, low: Price, close: Price) -> Weights:
    return Weights(weir.where(close > ema(close, 5), 0.2, 0.0))


def seen(fn, *a, **k):
    """(the result, the W0984 messages)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn(*a, **k)
    return out, [str(x.message) for x in w if str(x.message).startswith("W0984")]


# what the second level can hold: the days, in every form they come in
FORMS = {
    "timestamps": DAYS,
    "nanoseconds": DAYS.as_unit("ns"),
    "UTC": DAYS.tz_localize("UTC"),
    "New York": DAYS.tz_localize("America/New_York"),
    "dates": pd.Index([d.date() for d in DAYS], dtype=object),
    "datetimes": pd.Index([d.to_pydatetime() for d in DAYS], dtype=object),
    "text": pd.Index([str(d.date()) for d in DAYS]),
    "text with a time": pd.Index([f"{d.date()} 16:00" for d in DAYS]),
    "slashes": pd.Index([d.strftime("%m/%d/%Y") for d in DAYS]),
    "days": DAYS.to_period("D"),
    "months": pd.period_range("2020-01", periods=30, freq="M"),
    "20240102": pd.Index([int(d.strftime("%Y%m%d")) for d in DAYS]),
    "microseconds": pd.Index(DAYS.as_unit("us").asi8),
    "a category": pd.CategoricalIndex(DAYS),
    "text with offsets": pd.Index([f"{d.date()} 09:30:00{'-05:00' if d.month < 3 else '-04:00'}" for d in SPRING]),
    "datetimes with offsets": pd.Index([pd.Timestamp(d).tz_localize("America/New_York").to_pydatetime()
                                        for d in SPRING], dtype=object),
}
# read as dates because the names say so, or only in text
NAMED = {
    "02JAN2024": pd.Index([d.strftime("%d%b%Y").upper() for d in DAYS]),
    "02-Jan-2024": pd.Index([d.strftime("%d-%b-%Y") for d in DAYS]),
    "01/02/24": pd.Index([d.strftime("%m/%d/%y") for d in DAYS]),
    "2024-01": pd.Index([str(p) for p in pd.period_range("2020-01", periods=30, freq="M")]),
}
NUMBERS = {
    "years": pd.Index(range(1990, 2020)),
    "years as floats": pd.Index(np.arange(1990.0, 2020.0)),
    "202401": pd.Index([p.year * 100 + p.month for p in pd.period_range("2020-01", periods=30, freq="M")]),
}


class Refused(unittest.TestCase):
    def advised(self, message, data):
        """``data`` after the code the message gives."""
        code = [c for c in re.findall(r"`([^`]+)`", message) if c.startswith("data")]
        self.assertTrue(code, message)
        scope = {"data": data.copy(), "pd": pd}
        for line in code:
            exec(line, scope)
        return scope["data"]

    def test_every_form_of_date(self):
        for form, days in {**FORMS, **NAMED, **NUMBERS}.items():
            for ids in (IDS, [str(i) for i in IDS], NAMES, IDS[:1], NAMES[:1]):
                for names in (CRSP, ("symbol", "timestamp"), ("PERMNO", "caldt"), ("gvkey", "fyear"),
                              ("conId", "datadate"), ("permno", "month"), ("figi", "year")):
                    with self.subTest(form, ids=ids, names=names):
                        meant = right(instruments=ids)
                        bad = pd.MultiIndex.from_product([ids, days], names=names)
                        bad = swapped(meant).set_axis(bad)
                        with self.assertRaisesRegex(ValueError, WRONG) as e:
                            change.backtest(bad)
                        good = self.advised(str(e.exception), bad)
                        out, told = seen(change.backtest, good)
                        self.assertEqual(told, [])
                        np.testing.assert_array_equal(out, change.backtest(meant))

    def test_text_whose_order_or_format_must_be_said(self):
        def message(days, ids=IDS):
            with self.assertRaisesRegex(ValueError, WRONG) as e:
                change.backtest(swapped(right()).set_axis(pd.MultiIndex.from_product([ids, days], names=CRSP)))
            return str(e.exception)
        want = change.backtest(right())
        first = DAYS[:9]  # 2 to 12 January: nothing says which number is the month
        for ids in (IDS, NAMES):
            for form in ("%d/%m/%Y", "%d.%m.%Y", "%d-%m-%Y", "%d/%m/%y"):
                with self.subTest(form, ids=ids):
                    text = message([d.strftime(form) for d in DAYS], ids)
                    self.assertIn("dayfirst=True)", text)
                    self.assertIn("or `dayfirst=False` if the month comes first", text)
                    bad = swapped(right(instruments=ids)).set_axis(
                        pd.MultiIndex.from_product([ids, [d.strftime(form) for d in DAYS]], names=CRSP))
                    np.testing.assert_array_equal(change.backtest(self.advised(text, bad)), want)
        with self.assertRaises(ValueError) as e:
            change.backtest(swapped(right(first)).set_axis(
                pd.MultiIndex.from_product([IDS, [d.strftime("%m/%d/%Y") for d in first]], names=CRSP)))
        self.assertIn("or `dayfirst=False` if the month comes first", str(e.exception))
        self.assertNotIn("dayfirst", message(FORMS["slashes"]))  # some day is above 12: the month comes first
        self.assertNotIn("format=", message(FORMS["text"]))
        mixed = [f"{d.date()}{' 00:00:00' if i % 2 else ''}" for i, d in enumerate(DAYS)]
        self.assertIn('add the `format=` they are written in, such as `format="ISO8601"`', message(mixed))

    def test_names_of_instruments_need_no_other_sign(self):
        """They always failed, with "could not convert string to float: 'AAPL'"."""
        for names in ((None, None), ("timestamp", "instrument"), ("t", "expiry"), CRSP):
            for days in (*FORMS.values(), *NAMED.values()):
                bad = swapped(right(instruments=NAMES)).set_axis(
                    pd.MultiIndex.from_product([NAMES, days], names=names))
                with self.subTest(names), self.assertRaisesRegex(ValueError, WRONG):
                    change.backtest(bad)

    def test_the_message(self):
        with self.assertRaises(ValueError) as e:
            change.backtest(swapped(right()))
        self.assertEqual(str(e.exception), (
            "the panel is indexed by instrument, then time: the first level holds 10107 to 90319, and the second "
            "2024-01-02 to 2024-02-12. Weir reads the time first. Swap them: `data = data.swaplevel().sort_index()`"))

    def test_everywhere_a_panel_comes_in(self):
        for panel in (right(), right(instruments=NAMES)):
            bad = swapped(panel, CRSP)
            for engine in ENGINES:
                for prog in (change, rank, timed, crossing(), book):
                    with self.subTest(prog.name, engine=engine):
                        with self.assertRaisesRegex(ValueError, WRONG):
                            prog.backtest(bad, engine=engine)
                        live = prog.live(universe=list(panel.index.levels[1]), engine=engine)
                        with self.assertRaisesRegex(ValueError, WRONG):
                            live.warmup(bad)
                        self.assertEqual(len(live.log), 0)
                        live.warmup(panel)  # untouched: it goes on with the panel that is right
            settings = [{"slippage": 0.0}, {"slippage": 0.1}]
            with self.assertRaisesRegex(ValueError, WRONG):
                sweep(crossing, bad, settings=settings, workers=1, errors="raise")
            for text in sweep(crossing, bad, settings=settings, workers=1).table["error"]:  # as any other error
                self.assertIn(WRONG, text)
            with self.assertRaisesRegex(ValueError, WRONG):
                fragility(crossing(), panel, base=bad, workers=1)
            with self.assertRaisesRegex(ValueError, "input `extra` is " + WRONG):
                two.backtest(panel[["close"]], extra=bad["close"])

    def test_functions_that_read_a_panel(self):
        bad = swapped(right())
        table = pd.DataFrame({"instrument": [IDS[0]], "announced": [DAYS[2]], "effective": [DAYS[5]],
                              "kind": ["split"], "value": [2.0]})
        funding = pd.DataFrame({"known_at": [DAYS[3]], "rate": [0.001], "instrument": [IDS[0]]})
        for name, call in {
            "split_column": lambda d: actions.split_column(d, table, tz="UTC"),
            "unadjust": lambda d: actions.unadjust(d, table, DAYS[-1], tz="UTC"),
            "from_factor": lambda d: actions.from_factor(d["close"] * 0 + 1.0),
            "funding_per_bar": lambda d: margin.funding_per_bar(funding, d, bar="1D"),
            "restamp_daily": lambda d: calendars.restamp_daily(d, "24/7"),
            "ic_series": lambda d: ic_series(d["close"]),
        }.items():
            with self.subTest(name):
                call(right())
                argument = {"from_factor": "factor", "restamp_daily": "data", "ic_series": "fwd"}.get(name, "bars")
                with self.assertRaisesRegex(ValueError, f"`{argument}` is {WRONG}.*`{argument} = {argument}.swap"):
                    call(bad)

    def test_a_paper_runs_bars(self):
        with self.assertRaisesRegex(DataError, WRONG):
            CsvBars(swapped(right(DAYS.tz_localize("UTC"), NAMES)))
        text = pd.MultiIndex.from_product([IDS, FORMS["text"]], names=CRSP)  # ids as times, and dates as names
        with self.assertRaisesRegex(DataError, WRONG):
            CsvBars(swapped(right()).set_axis(text))
        CsvBars(right(DAYS.tz_localize("UTC"), NAMES))

    def test_wide_tables(self):
        wide = {c: right()[c].unstack() for c in ("open", "high", "low", "close")}
        bad = {c: f.T for c, f in wide.items()}
        for prog in (crossing(), book):
            with self.assertRaisesRegex(ValueError, "wide input `open` is " + WRONG + r".*`open = open\.T`"):
                prog.backtest(**bad)
        self.assertEqual(seen(change.backtest, close=wide["close"])[1], [])
        unnamed = bad["close"].rename_axis(None).rename_axis(None, axis=1)
        self.assertEqual(len(seen(change.backtest, close=unnamed)[1]), 1)

    def test_levels_that_hold_unused_values(self):
        """A selection keeps the levels of the whole panel."""
        panel = right(instruments=IDS + NAMES, times=DAYS)
        with self.assertRaisesRegex(ValueError, "holds 10107 to 90319, and"):
            change.backtest(swapped(panel).loc[IDS])


@signal
def two(close: Price, extra: Price) -> Price:
    return close + extra


class NotCertain(unittest.TestCase):
    """Whole numbers beside dates, and no name that says which is which: ids and days, or a count of bars and futures
    by expiry."""

    def test_it_warns_once_and_changes_nothing(self):
        for form, days in FORMS.items():
            for names in ((None, None), ("a", "b"), (None, "date"), ("permno", None)):
                bad = swapped(right()).set_axis(pd.MultiIndex.from_product([IDS, days], names=names))
                for engine in ENGINES:
                    with self.subTest(form, names=names, engine=engine):
                        out, told = seen(change.backtest, bad, engine=engine)
                        self.assertEqual(len(told), 1)
                        self.assertIn('`data.index.names = ["t", "expiry"]`', told[0])
                        self.assertEqual(len(out), len(bad))
                        self.assertEqual(seen(change.backtest, bad.rename_axis(["t", "expiry"]))[1], [])
        plain = change.backtest(right(range(30), ["x", "y", "z"]))
        dated, told = seen(change.backtest, right(range(30), DAYS[:3], (None, None)))
        self.assertEqual(len(told), 1)
        np.testing.assert_array_equal(dated, plain)

    def test_the_other_programs(self):
        bad = swapped(right(), (None, None))
        for prog in (rank, crossing(), book):
            with self.subTest(prog.name):
                self.assertEqual(len(seen(prog.backtest, bad)[1]), 1)
        live = change.live(universe=[])
        self.assertEqual(len(seen(live.warmup, bad)[1]), 1)

    def test_it_can_be_made_an_error(self):
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="W0984")
            with self.assertRaisesRegex(WeirWarning, "W0984"):
                change.backtest(swapped(right(), (None, None)))

    def test_names_against_the_values(self):
        """A time that is one, under the name of an instrument: said, not refused."""
        for times, instruments in ((DAYS, DAYS[:3]), (FORMS["microseconds"], DAYS[:3]), (range(30), IDS),
                                   (range(30), DAYS[:3]), (range(1, 31), DAYS[:3]), (range(5, 35), NAMES),
                                   (FORMS["20240102"], DAYS[:3])):
            out, told = seen(change.backtest, right(times, instruments, CRSP))
            self.assertEqual(len(told), 1)
            np.testing.assert_array_equal(out, change.backtest(right()))


class Right(unittest.TestCase):
    """The panels nearest to a wrong one: the same answer as before, and no word."""

    PANELS = {
        "days and ids": (DAYS, IDS),
        "days and names": (DAYS, NAMES),
        "microseconds and ids": (FORMS["microseconds"], IDS),
        "microseconds and names": (FORMS["microseconds"], NAMES),
        "a count and ids": (range(30), IDS),
        "a count and names": (range(30), NAMES),
        "a count and eight-digit ids": (range(30), [20241301, 20245099, 91234567]),
        "seconds and ids": (DAYS.as_unit("s").asi8, IDS),
        "20240102 and ids": (FORMS["20240102"], IDS),
        "days and expiries": (DAYS, DAYS[:3] + pd.Timedelta("90D")),
        "microseconds and expiries": (FORMS["microseconds"], DAYS[:3]),
        "microseconds and expiries as dates": (FORMS["microseconds"], FORMS["dates"][:3]),
        "microseconds and expiries as numbers": (FORMS["microseconds"], FORMS["20240102"][:3]),
        "20240102 and expiries": (FORMS["20240102"], DAYS[:3]),
    }

    def test_no_word_and_the_same_answer(self):
        want = change.backtest(right()).to_numpy()
        for name, (times, instruments) in self.PANELS.items():
            for names in ((None, None), ("t", "expiry"), ("date", "permno"), ("timestamp", "instrument")):
                for engine in ENGINES:
                    with self.subTest(name, names=names, engine=engine):
                        out, told = seen(change.backtest, right(times, instruments, names), engine=engine)
                        self.assertEqual(told, [])
                        np.testing.assert_array_equal(out, want)

    def test_a_name_that_says_so_is_enough(self):
        """Whatever the dates are: hourly expiries, contract months, or a word that Weir doesn't know."""
        hourly = pd.date_range("2024-01-02", periods=8, freq="h", tz="UTC")
        some = [FORMS[f][:3] for f in ("timestamps", "UTC", "dates", "text", "20240102", "days")]
        for names in (("t", "expiry"), ("bar", "contract"), ("tick", "expiration_date"), ("step", "maturity"),
                      ("bar_id", "expiry"), ("settle_date", "month"), ("bar_id", "listing"), ("session_id", "listing"),
                      ("session_id", None), ("date", None), ("t", "date"), (None, "expiry"), (None, "contract_month"),
                      ("timestamp", "instrument"), ("barNo", "x"), ("trade_date", "month")):
            for dates in (*some, hourly, NAMED["02JAN2024"][:3]):
                for times in (range(30), range(100, 130), IDS):
                    out, told = seen(change.backtest, right(times, dates, names))
                    self.assertEqual(told, [], names)

    def test_a_time_since_the_start(self):
        want = change.backtest(right())
        for names in ((None, None), ("a", "b")):
            out, told = seen(change.backtest, right(pd.to_timedelta(range(30), unit="min"), DAYS[:3], names))
            self.assertEqual(told, [])
            np.testing.assert_array_equal(out, want)

    def test_tickers_that_pandas_reads_as_dates(self):
        for names in (["T5", "3M", "MAR24"], ["9988", "0700", "2330"], ["5PM", "A1", "X5"]):
            self.assertEqual(seen(change.backtest, right(range(30), names, (None, None)))[1], [])

    def test_the_values_are_not_read(self):
        """The names or the first level's type settle a panel that is right: a long one costs nothing more."""
        cases = [right(range(30), IDS), right(range(30), NAMES, (None, None)),
                 right(range(30), DAYS[:3], ("t", "expiry")), right(FORMS["microseconds"], IDS),
                 right(DAYS, DAYS[:3], (None, None))]
        real, sizes = index_order._numbers, []

        def numbers(values):
            sizes.append(len(values))
            return real(values)
        with mock.patch.object(index_order, "_numbers", numbers), \
                mock.patch.object(index_order.np, "unique", side_effect=AssertionError("read every row")):
            for panel in cases:
                self.assertIsNone(levels(panel.index))
        self.assertLessEqual(max(sizes), 1)

    def test_names_the_wrong_way_round(self):
        """The names lie, the values are right."""
        for instruments in (IDS, NAMES):
            out, told = seen(change.backtest, right(names=CRSP, instruments=instruments))
            self.assertEqual(told, [])
            np.testing.assert_array_equal(out, change.backtest(right()))

    def test_no_rows(self):
        for panel in (right()[:0], swapped(right())[:0]):
            self.assertIsNone(levels(panel.index))

    def test_a_live_log(self):
        live = change.live(universe=IDS)
        self.assertEqual(seen(live.warmup, right())[1], [])
        self.assertEqual(seen(change.backtest, live.log)[1], [])


class CheckData(unittest.TestCase):
    def test_the_rest_is_checked_the_right_way_round(self):
        good = right()
        good.iloc[7, good.columns.get_loc("high")] = 1.0
        for form, days in {**FORMS, **NAMED, **NUMBERS}.items():
            bad = swapped(good).set_axis(pd.MultiIndex.from_product([IDS, days], names=CRSP))
            with self.subTest(form):
                want, got = weir.check_data(good), weir.check_data(bad)
                self.assertEqual(got.codes, sorted(want.codes + ["W0984"]))
                self.assertEqual({k: got.facts[k] for k in ("rows", "instruments", "delisted")},
                                 {k: want.facts[k] for k in ("rows", "instruments", "delisted")})
                pd.testing.assert_frame_equal(got.rows("W0931").reset_index(drop=True),
                                              want.rows("W0931").reset_index(drop=True))
                self.assertIn("A backtest refuses it", next(f for f in got.findings if f.code == "W0984").message)
        self.assertEqual(weir.check_data(bad, ignore=["W0984"]).codes, weir.check_data(good).codes)
        with self.assertRaisesRegex(ValueError, "W0984"):
            weir.check_data(bad, strict=True)

    def test_dates_that_pandas_cannot_read(self):
        """It reports what it can, as before: with ids it reads the panel as it is."""
        days = ["01/02/2024"] + [f"day {i}" for i in range(28)] + ["01/03/2024"]
        bad = swapped(right()).set_axis(pd.MultiIndex.from_product([IDS, days], names=CRSP))
        self.assertIn("W0984", weir.check_data(bad).codes)
        with self.assertRaisesRegex(ValueError, WRONG):
            weir.check_data(swapped(right()).set_axis(pd.MultiIndex.from_product([NAMES, days], names=CRSP)))

    def test_a_pair_that_is_there_twice(self):
        good = right()
        good = pd.concat([good, good.iloc[[4]]]).sort_index(kind="stable")
        bad = good.swaplevel().sort_index(kind="stable")
        want, got = weir.check_data(good), weir.check_data(bad)
        self.assertEqual(got.codes, sorted(want.codes + ["W0984"]))
        self.assertEqual(got.rows("W0930").index[0], good.index[4][::-1])

    def test_not_certain_and_right(self):
        self.assertIn("W0984", weir.check_data(swapped(right(), (None, None))).codes)
        self.assertNotIn("W0984", weir.check_data(right()).codes)

    def test_wide(self):
        wide = {c: right()[c].unstack() for c in ("open", "high", "low", "close")}
        want, got = weir.check_data(wide), weir.check_data({c: f.T for c, f in wide.items()})
        self.assertEqual(got.codes, sorted(want.codes + ["W0984"]))
        self.assertEqual(got.facts["instruments"], 3)


if __name__ == "__main__":
    unittest.main()
