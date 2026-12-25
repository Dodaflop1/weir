"""How a table is laid out (design 0028, §11): rows back in time (W0937 and its error), one instrument's data for a
program about several (W0938), several instruments in one table (W0939) and the unit of whole-number times (W0983).
Every check is tried on data it must report and on the valid data nearest to it, and no output changes."""

import os
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

import weir  # noqa: E402
from weir import (Category, Events, Orders, Price, Ratio, Time, WeirWarning, Weights, adjusted,  # noqa: E402
                  cs_demean, cs_rank, ema, lag, portfolio, rolling_mean, signal, strategy, units, where, year)

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
CODES = ("W0937", "W0938", "W0939", "W0983")


def recorded(fn, *args, **kw):
    """(the result, the codes of this file's warnings, their messages)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn(*args, **kw)
    text = [str(x.message) for x in w if issubclass(x.category, WeirWarning) and str(x.message)[:5] in CODES]
    return out, [t[:5] for t in text], text


def bars(n=60, seed=0, start="2024-01-02", freq="D", tz=None):
    g = np.random.default_rng(seed)
    c = 100.0 * np.exp(np.cumsum(g.normal(0.0, 0.01, n)))
    o = np.r_[100.0, c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c},
                        index=pd.date_range(start, periods=n, freq=freq, tz=tz))


def table(names=("A", "B")):
    """Several instruments as `reset_index()` leaves them: ordinary columns."""
    long = pd.concat({k: bars(seed=i) for i, k in enumerate(names)}, names=["instrument", "timestamp"])
    return long.swaplevel().sort_index()


@signal
def average(close: Price) -> Price:
    return rolling_mean(close, 3)


@signal
def rank(close: Price) -> Ratio:
    return cs_rank(close)


@signal
def timed(t: Time, close: Price) -> Price:
    return rolling_mean(close, "5D")


@strategy(size=units(1))
def cross(open: Price, high: Price, low: Price, close: Price) -> Orders:
    up = close > ema(close, 5)
    return Orders(entry=up, exit=~up)


@strategy(size=units(1), sleeves=2)
def sleeved(open: Price, high: Price, low: Price, close: Price) -> Orders:
    up = close > ema(close, 5)
    return Orders(entry=up, exit=~up)


@portfolio
def book(open: Price, high: Price, low: Price, close: Price) -> Weights:
    return Weights(cs_demean(close / rolling_mean(close, 5)))


class BackInTime(unittest.TestCase):
    def test_newest_first_is_refused(self):
        b = bars()
        for prog in (average, cross):
            for engine in ENGINES:
                with self.assertRaisesRegex(ValueError, "the data is newest first, from 2024-03-01 00:00:00 down to "
                                                        "2024-01-02 00:00:00.*sort_index"):
                    prog.backtest(b[::-1], engine=engine)
                live = prog.live(engine=engine)
                before = live.state_bytes()
                with self.assertRaisesRegex(ValueError, "newest first"):
                    live.warmup(b[::-1])
                self.assertEqual(live.state_bytes(), before)
        with self.assertRaisesRegex(ValueError, "newest first"):
            average.backtest(b.iloc[[2, 1, 0]])
        with self.assertRaisesRegex(ValueError, "newest first"):  # a missing time doesn't hide it
            average.backtest(b.iloc[::-1].set_index(b.index[::-1].insert(0, pd.NaT)[:-1]))

    def test_repeated_times_do_not_hide_newest_first(self):
        b = bars(400)[::-1]
        for data in (pd.concat([b.iloc[:10], b.iloc[[9]], b.iloc[10:]]), b.iloc[[0, 0, 1, 1, 2]], b.iloc[[0, 1, 2, 2]]):
            with self.assertRaisesRegex(ValueError, "newest first"):
                average.backtest(data)
            self.assertIn("newest first", str(weir.check_data(data)["W0937"]))
        self.assertEqual(recorded(average.backtest, b.iloc[[0, 0, 1, 1]])[1], ["W0937"])  # two different times
        self.assertEqual(recorded(average.backtest, b.iloc[[0, 0, 0]])[1], [])

    def test_the_advice_is_a_stable_sort(self):
        """Following it keeps rows with equal times in order."""
        b = bars(300)
        data = b.assign(row=np.arange(300.0)).set_axis(b.index[np.arange(300) // 3])[150:]
        data = pd.concat([data, b.assign(row=-1.0)[:3]])
        text = recorded(average.backtest, data)[2][0]
        self.assertIn('`data.sort_index(kind="stable")`', text)
        rows = data.sort_index(kind="stable").row.to_numpy()[3:]
        self.assertTrue(np.all(np.diff(rows) > 0))
        with self.assertRaisesRegex(ValueError, r'data\.sort_index\(kind="stable"\)'):
            average.backtest(b[::-1])
        column = b.iloc[[1, 0, 2]].rename_axis("when").reset_index()
        found = weir.check_data(column, columns={"time": "when"})["W0937"]
        self.assertIn('`data.sort_values("when", kind="stable")`', found.advice)
        for name in ("when", 'the "when"', "the 'when'", "a\\b", "a\nb", "`", 5):  # the advice is code: it runs
            data = column.rename(columns={"when": name})
            advice = weir.check_data(data, columns={"time": name})["W0937"].advice
            call = advice[advice.index("data.sort_values("):advice.index(', kind="stable")') + len(', kind="stable")')]
            self.assertTrue(eval(call, {"data": data})[name].is_monotonic_increasing, call)

    def test_a_sweep_reports_the_error(self):
        def make(n):
            @strategy(size=units(1))
            def s(open: Price, high: Price, low: Price, close: Price) -> Orders:
                return Orders(entry=close > ema(close, n), exit=close < ema(close, n))
            return s
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                errors = list(weir.sweep(make, bars()[::-1], grid={"n": [3, 5]}, workers=1).table["error"])
            except Exception as e:  # noqa: BLE001 - every setting failed
                errors = [str(e)]
        self.assertTrue(errors and all("newest first" in e for e in errors), errors)

    def test_some_rows_back_warn_once_with_the_first(self):
        b = bars().iloc[[0, 1, 3, 2, 4, 5, 7, 6, 8]]
        for prog in (average, cross):
            for engine in ENGINES:
                _, codes, text = recorded(prog.backtest, b, engine=engine)
                self.assertEqual(codes, ["W0937"])
                self.assertIn("2 rows are earlier than the row before them, first at 2024-01-04 00:00:00 (after "
                              "2024-01-05 00:00:00)", text[0])
                _, codes, _ = recorded(prog.live(engine=engine).warmup, b)
                self.assertEqual(codes, ["W0937"])
        self.assertEqual(recorded(average.backtest, bars().iloc[[1, 0]])[1], ["W0937"])  # two rows: not an error

    def test_local_times_across_a_clock_change(self):
        """Hourly bars stamped in local time without a zone step back once: they still run."""
        local = bars(48, start="2024-11-02 05:00", freq="h", tz="UTC").tz_convert("America/New_York")
        self.assertEqual(recorded(average.backtest, local)[1], [])  # with their zone they are in order
        naive = local.tz_localize(None)
        out, codes, _ = recorded(average.backtest, naive)
        self.assertEqual(codes, [])  # 01:00 comes twice: equal, not back
        half = bars(96, start="2024-11-02 05:00", freq="30min", tz="UTC").tz_convert("America/New_York")
        out, codes, text = recorded(average.backtest, half.tz_localize(None))
        self.assertEqual(codes, ["W0937"])  # 01:30, then 01:00 again
        self.assertIn("1 row is earlier", text[0])
        np.testing.assert_array_equal(out.to_numpy(), average.backtest(half).to_numpy())

    def test_valid_order_is_silent(self):
        b = bars()
        for data in (b, b.iloc[:1], b.iloc[:0], b.iloc[[0, 1, 1, 2]], b.reset_index(drop=True),
                     b.reset_index(drop=True)[::-1], {"close": b.close.to_numpy()[::-1]}):
            self.assertEqual(recorded(average.backtest, data)[1], [])

    def test_a_time_input_keeps_its_own_error(self):
        d = bars()[::-1]
        with self.assertRaisesRegex(ValueError, "timestamp input `t` goes backwards at row 1"):
            timed.backtest(d)

    def test_check_data(self):
        b = bars()
        self.assertTrue(weir.check_data(b).ok)
        rep = weir.check_data(b[::-1])
        self.assertEqual((rep.codes, rep["W0937"].count), (["W0937"], 59))
        self.assertIn("newest first, from 2024-03-01 00:00:00 down to 2024-01-02 00:00:00", str(rep))
        swapped = b.iloc[[0, 1, 3, 2, 4]]
        rep = weir.check_data(swapped)
        pd.testing.assert_frame_equal(rep.rows("W0937"), swapped.iloc[[3]])
        self.assertTrue(weir.check_data(swapped, ignore="W0937").ok)
        with self.assertRaisesRegex(ValueError, "W0937"):
            weir.check_data(swapped, strict=True)
        column = swapped.rename_axis("when").reset_index()
        self.assertEqual(weir.check_data(column, columns={"time": "when"}).codes, ["W0937"])
        column.loc[1, "when"] = pd.NaT  # a missing time is not a step back, and rows keep their numbers
        rep = weir.check_data(column, columns={"time": "when"})
        self.assertEqual(rep["W0937"].rows.tolist(), [3])


class Instruments(unittest.TestCase):
    def test_one_instrument_for_a_program_about_several(self):
        for engine in ENGINES:
            _, codes, text = recorded(rank.backtest, bars(), engine=engine)
            self.assertEqual(codes, ["W0938"])
            self.assertIn("`rank` compares instruments (`cs_rank`)", text[0])
            _, codes, text = recorded(sleeved.backtest, bars(), engine=engine)
            self.assertEqual(codes, ["W0938"])
            self.assertIn("only 1 of the 2 sleeves is used", text[0])
            self.assertEqual(recorded(book.backtest, bars(), engine=engine)[1], ["W0938"])

    def test_programs_and_panels_that_are_silent(self):
        long = table()
        for prog in (rank, sleeved, book):
            self.assertEqual(recorded(prog.backtest, long)[1], [])
        self.assertEqual(recorded(rank.backtest, table(("A",)))[1], [])  # a panel of one, on purpose
        self.assertEqual(recorded(cross.backtest, bars())[1], [])

        @strategy(size=units(1), sleeves=1)
        def one(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close > 0.0 * close)
        self.assertEqual(recorded(one.backtest, bars())[1], [])

    def test_an_instrument_column(self):
        flat = table().reset_index()
        for data in (flat, flat.astype({"instrument": "category"}), flat.assign(instrument=[1, 2] * 60)):
            for engine in ENGINES:
                _, codes, text = recorded(average.backtest, data, engine=engine)
                self.assertEqual(codes, ["W0939"])
                self.assertIn("holds 2 instruments", text[0])
        self.assertEqual(recorded(average.live().warmup, flat)[1], ["W0939"])
        self.assertEqual(sorted(recorded(rank.backtest, flat)[1]), ["W0938", "W0939"])
        many = table(tuple("ABCDE")).reset_index()
        self.assertIn("holds 5 instruments (A, B, C, ...)", recorded(average.backtest, many)[2][0])

    def test_the_advice_runs(self):
        """With the times as the index, and as a column; and no advice to sort a table of several instruments."""
        dated = table().reset_index("instrument")
        call = '`data.set_index("instrument", append=True)`'
        want = average.backtest(table())
        for prog, data in ((average, dated), (rank, dated)):
            for text in recorded(prog.backtest, data)[2]:
                self.assertIn(call, text)
        np.testing.assert_array_equal(average.backtest(dated.set_index("instrument", append=True)), want)
        flat = dated.reset_index()
        self.assertIn('`data.set_index(["timestamp", "instrument"])`', recorded(average.backtest, flat)[2][0])
        np.testing.assert_array_equal(average.backtest(flat.set_index(["timestamp", "instrument"])), want)
        stacked = dated.sort_values("instrument", kind="stable")
        _, codes, text = recorded(average.backtest, stacked)
        self.assertEqual(codes, ["W0937", "W0939"])
        for t in [text[0], weir.check_data(stacked)["W0937"].advice]:
            self.assertIn(call, t)
            self.assertNotIn("sort", t)
        with self.assertRaisesRegex(ValueError, "newest first.*several instruments.*append=True") as e:
            average.backtest(dated[::-1])
        self.assertIn('data.set_index("instrument", append=True).sort_index(kind="stable")', str(e.exception))
        average.backtest(dated[::-1].set_index("instrument", append=True).sort_index(kind="stable"))

    def test_odd_instrument_values_never_stop_a_run(self):
        class NoName:
            def __str__(self):
                raise RuntimeError("no name")

        class NoHash:
            __hash__ = None
        close = np.arange(6.0) + 1.0
        want = average.backtest(close=close)
        odd = ["AAPL", np.array("AAPL"), 7, {"a": 1}, [{"a": i} for i in range(6)], [[i] for i in range(6)],
               [NoName() for _ in range(6)], [NoHash() for _ in range(6)], np.ones((6, 2)), [pd.NaT] * 6]
        for v in odd:
            for data in ({"close": close, "instrument": v}, None):
                with self.subTest(v=type(v).__name__):
                    out, codes, _ = recorded(average.backtest, data) if data else recorded(
                        average.backtest, close=close, instrument=v)
                    self.assertEqual(codes, [])
                    np.testing.assert_array_equal(out, want)
        try:
            import polars as pl
            import pyarrow as pa
        except ImportError:
            return
        for v in odd[4:6]:
            for data in (pl.DataFrame({"close": close, "instrument": v}), pa.table({"close": close, "instrument": v})):
                out, codes, _ = recorded(average.backtest, data)
                self.assertEqual(codes, [])
                np.testing.assert_array_equal(np.asarray(out), want)

    def test_a_check_that_fails_is_no_finding(self):
        """Every check, not only the instruments': the run goes on, with the same bits."""
        from weir import checks
        want = timed.backtest(bars()).to_numpy()
        us = (bars().index - pd.Timestamp("1970-01-01")) // pd.Timedelta("1us")
        for name in ("_instruments", "units", "w0937", "alone"):
            with mock.patch.object(checks, name, side_effect=RuntimeError("planted")) as planted:
                out, codes, _ = recorded(timed.backtest, t=us, close=bars().close.to_numpy())
                np.testing.assert_array_equal(out, want)
                recorded(average.backtest, bars().iloc[[1, 0, 2]])
                recorded(rank.backtest, bars())
                self.assertTrue(planted.called)
                self.assertEqual(codes, [])

    def test_the_names_in_a_numpy_text_column(self):
        """Counted by comparing when they are few: the same count and first names as from Python objects."""
        g = np.random.default_rng(0)
        for k in (1, 2, 3, 8, 9, 40):
            names = np.array([f"S{i}" for i in range(k)])[g.integers(0, k, 5000)]
            for late in (names, np.concatenate([np.repeat(names[:1], 2000), names])):
                close = np.ones(len(late))
                got = recorded(average.backtest, close=close, instrument=late)[2]
                self.assertEqual(got, recorded(average.backtest, close=close, instrument=late.astype(object))[2])
                self.assertEqual(len(got), int(k > 1))

    def test_instrument_columns_that_are_silent(self):
        self.assertEqual(recorded(average.backtest, bars().assign(instrument="A"))[1], [])
        some = bars().assign(instrument=["A", None] * 30)  # a missing name is not another instrument
        self.assertEqual(recorded(average.backtest, some)[1], [])

        @signal
        def reads(close: Price, instrument: Category) -> Ratio:
            return where(instrument == 1, close, 0.0 * close) / close
        flat = table().reset_index().assign(instrument=[1, 2] * 60)
        self.assertEqual(recorded(reads.backtest, flat)[1], [])

    def test_other_frames(self):
        flat = table().reset_index()
        try:
            import polars as pl
        except ImportError:
            self.skipTest("needs polars")
        data = pl.DataFrame({"instrument": flat.instrument.to_list(), "close": flat.close.to_numpy()})
        self.assertEqual(recorded(average.backtest, data)[1], ["W0939"])


class Units(unittest.TestCase):
    N = 20
    DAY = 86400

    def times(self, scale):
        return (1704153600 + np.arange(self.N) * self.DAY) * scale

    def test_seconds_milliseconds_and_dates(self):
        close = bars(self.N).close.to_numpy()
        dates = np.array([int(d.strftime("%Y%m%d")) for d in pd.date_range("2024-01-02", periods=self.N)])
        for t, what in ((self.times(1), "look like seconds since 1970"),
                        (self.times(1000), "look like milliseconds since 1970"),
                        (dates, "look like dates such as 20240101")):
            for given in (t, t.astype(float), list(map(int, t))):
                for engine in ENGINES:
                    _, codes, text = recorded(timed.backtest, t=given, close=close, engine=engine)
                    self.assertEqual(codes, ["W0983"])
                    self.assertIn(what, text[0])
            self.assertEqual(recorded(timed.live().warmup, t=t, close=close)[1], ["W0983"])

    def test_right_units_are_silent_and_agree(self):
        b = bars(self.N)
        want = timed.backtest(b).to_numpy()
        us = self.times(10 ** 6)
        for t in (us, us.astype(float), b.index, b.index.to_series().reset_index(drop=True),
                  b.index.tz_localize("UTC")):
            out, codes, _ = recorded(timed.backtest, t=t, close=b.close.to_numpy())
            self.assertEqual(codes, [])
            np.testing.assert_array_equal(np.asarray(out), want)
        old = bars(self.N, start="1970-01-01")  # real dates near 1970
        self.assertEqual(recorded(timed.backtest, old)[1], [])
        self.assertEqual(recorded(timed.backtest, t=[], close=[])[1], [])

    def test_panels(self):
        def long(scale, name="key"):
            index = pd.MultiIndex.from_product([self.times(scale), ["A", "B"]])
            return pd.DataFrame({"close": np.arange(2.0 * self.N) + 1.0}, index=index)
        for scale, want in ((1, ["W0983"]), (1000, ["W0983"]), (10 ** 6, [])):
            _, codes, text = recorded(timed.backtest, long(scale))
            self.assertEqual(codes, want)
            live = timed.live(universe=["A", "B"])
            self.assertEqual(recorded(live.warmup, long(scale))[1], want)
        self.assertEqual(recorded(average.backtest, long(1))[1], [])  # it reads no time: any order key will do
        dated = long(10 ** 6)
        dated["t"] = np.repeat(self.times(1), 2)
        self.assertEqual(recorded(timed.backtest, dated)[1], ["W0983"])

    def test_event_and_actions_tables(self):
        @signal
        def latest(t: Time, ev: Events(v=Ratio, bar="1D")) -> Ratio:
            return ev.v
        data = pd.DataFrame({"x": 0.0}, index=pd.date_range("2024-01-02", periods=6))
        when = pd.to_datetime(["2024-01-04 09:00", "2024-01-06 09:00"])
        for scale, first, want in ((1, 2.0, ["W0983"]), (1000, 2.0, ["W0983"]), (10 ** 6, np.nan, []),
                                   (None, np.nan, [])):
            known = when if scale is None else ((when - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")) * scale
            ev = pd.DataFrame({"known_at": known, "v": [1.0, 2.0]})
            for engine in ENGINES:
                out, codes, text = recorded(latest.backtest, data, ev=ev, engine=engine)
                np.testing.assert_equal(out.iloc[0], first)  # in 1970, the last event is known from the start
                self.assertEqual(codes, want)
            if want:
                self.assertIn("times of `known_at` of `ev` look like", text[0])
            self.assertEqual(recorded(latest.live().warmup, data, ev=ev)[1], want)

        @signal
        def split_adjusted(t: Time, close: Price) -> Ratio:
            a = adjusted(close)
            return a / lag(a, 1)
        for effective, want in ((pd.Timestamp("2024-01-05"), []), (1704412800, ["W0983"])):
            actions = pd.DataFrame({"effective": [effective], "kind": ["split"], "value": [2.0]})
            self.assertEqual(recorded(split_adjusted.backtest, bars(9), actions=actions)[1], want)

    def test_dates_with_a_time_and_text(self):
        when = pd.date_range("2024-01-02 09:30", periods=self.N, freq="D")
        want = timed.backtest(bars(self.N).set_axis(when)).to_numpy()
        close = bars(self.N).close.to_numpy()
        for how in ("%Y%m%d", "%Y%m%d%H%M", "%Y%m%d%H%M%S"):
            t = np.array([int(x) for x in when.strftime(how)])
            _, codes, text = recorded(timed.backtest, t=t, close=close)
            self.assertEqual(codes, ["W0983"])
            self.assertIn("look like dates such as 2024", text[0])
            self.assertIn(f'`pd.to_datetime(pd.Series(...).astype(str), format="{how}")`', text[0])
            fixed = pd.to_datetime(pd.Series(t).astype(str), format=how)
            np.testing.assert_array_equal(np.asarray(timed.backtest(t=fixed, close=close)), want)
            for given in (t.astype(float), list(map(float, t)), pd.Series(t, dtype=float)):  # as text, 20240102.0
                said = recorded(timed.backtest, t=given, close=close)[2][0]
                self.assertIn(f'`pd.to_datetime(pd.Series(...).astype("int64").astype(str), format="{how}")`', said)
                fixed = pd.to_datetime(pd.Series(given).astype("int64").astype(str), format=how)
                np.testing.assert_array_equal(np.asarray(timed.backtest(t=fixed, close=close)), want)
        text = [str(x) for x in self.times(1)]
        for t in (text, np.array(text), pd.Series(text), pd.Series(text, dtype=object)):
            _, codes, said = recorded(timed.backtest, t=t, close=close)
            self.assertEqual(codes, ["W0983"])
            self.assertIn('`pd.to_datetime(pd.to_numeric(...), unit="s")`', said[0])
            self.assertEqual(pd.Series(pd.to_datetime(pd.to_numeric(t), unit="s"))[0], pd.Timestamp("2024-01-02"))
        self.assertEqual(recorded(timed.backtest, t=[str(x) for x in self.times(10 ** 6)], close=close)[1], [])
        real = np.arange(self.N) * 86_400_000_000 + 19_900_800_000_000  # daily from 19 August 1970
        self.assertEqual(recorded(timed.backtest, t=real, close=close)[1], [])

    def test_a_pushed_event(self):
        """`live.event(known_at=...)`, once per live object, for a signal, a panel and a strategy that splits."""
        @signal
        def latest(t: Time, ev: Events(v=Ratio, bar="1D")) -> Ratio:
            return ev.v

        @strategy(size=units(1), splits=True)
        def splitting(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close > 0.0 * close)
        t0 = 1704153600
        for scale, want in ((1, ["W0983"]), (1000, ["W0983"]), (10 ** 6, [])):
            def push(live, *who, known=scale):
                for i in range(3):
                    live.event("ev", *who, known_at=(t0 + i) * known, v=1.0)
            self.assertEqual(recorded(push, latest.live())[1], want)
            self.assertEqual(recorded(push, latest.live(universe=["A"]), "A")[1], want)

            def split(live, known=scale):
                for i in range(2):
                    live.event("actions", known_at=(t0 + i) * known, effective=pd.Timestamp("2024-02-01") +
                               pd.Timedelta(days=i), split=2.0)
            self.assertEqual(recorded(split, splitting.live())[1], want)
        with warnings.catch_warnings():  # a push refused by a warning made an error is refused again
            warnings.simplefilter("error")
            for live, who, name, fields in (
                    (latest.live(), (), "ev", {"v": 1.0}), (latest.live(universe=["A"]), ("A",), "ev", {"v": 1.0}),
                    (splitting.live(), (), "actions", {"effective": pd.Timestamp("2024-02-01"), "split": 2.0})):
                before = live.state_bytes()
                for _ in range(3):
                    with self.assertRaisesRegex(WeirWarning, "W0983"):
                        live.event(name, *who, known_at=t0, **fields)
                self.assertEqual(live.state_bytes(), before)
        self.assertEqual(recorded(latest.live().event, "ev", known_at=pd.Timestamp("2024-01-02"), v=1.0)[1], [])

    def test_times_counted_from_zero_are_silent(self):
        from weir import checks

        @signal
        def years(t: Time) -> Ratio:
            return year(t)
        for t in (np.arange(5), [1, 2, 3], np.arange(5) * 1_000_000, np.arange(3000) * 1_000_000,
                  np.arange(1, 3000) * 60_000_000 - 60_000_000 + 1):
            out, codes, _ = recorded(years.backtest, t=t)
            self.assertEqual((set(np.asarray(out)), codes), ({1970.0}, []))
        for step in (1, 1000, 1_000_000, 60_000_000, 3_600_000_000, 86_400_000_000):  # every length
            for n in range(1, 3001):
                ends = np.array([0.0, (n - 1) * step])
                self.assertIsNone(checks.units("t", ends, ends), (step, n))
        for step in (1_000_000, 60_000_000, 3_600_000_000, 86_400_000_000):  # each bar's end: the first is one step
            for n in range(2, 3001, 7):
                t = np.arange(1.0, n + 1) * step
                self.assertIsNone(checks.units("t", t, t), (step, n))
        t = np.arange(1, 101) * 60_000_000
        self.assertEqual(recorded(years.backtest, t=t)[1], [])
        self.assertEqual(recorded(years.backtest, t=np.repeat(t, 2))[1], [])  # every time twice
        long = pd.DataFrame({"t": np.repeat(t, 2)}, index=pd.MultiIndex.from_product([t, ["A", "B"]]))
        self.assertEqual(recorded(years.backtest, long)[1], [])
        self.assertEqual(recorded(years.backtest, long.drop(columns="t").assign(x=1.0))[1], [])
        live = years.live()
        self.assertEqual(recorded(lambda: [live.warmup(t=np.arange(k, k + 100) * 1_000_000)
                                           for k in range(0, 3000, 100)])[1], [])  # fed in parts, too

    def test_what_the_rules_keep_and_give_up(self):
        def codes(first, last, scale=1):
            t = np.linspace(first, last, 5).round() * scale
            return recorded(timed.backtest, t=t, close=np.ones(5))[1]
        for scale in (1, 1000):
            self.assertEqual(codes(-252_460_800, 1704153600, scale), ["W0983"])  # daily bars since 1962
            days = pd.bdate_range("1970-01-02", "2024-01-02")  # a common first day: its number is one step from 0
            t = np.asarray((days - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")) * scale
            self.assertEqual(recorded(timed.backtest, t=t, close=np.ones(len(t)))[1], ["W0983"])
            self.assertEqual(codes(631_152_000, 631_152_005, scale), ["W0983"])  # 1990
            self.assertEqual(codes(631_151_900, 631_151_999, scale), [])  # all before 1990
            self.assertEqual(codes(0, 1704153600, scale), [])  # a 0 placeholder first
        self.assertEqual(codes(19870105, 19870109), ["W0983"])  # dates say what they are, in any year

        @signal
        def latest(t: Time, ev: Events(v=Ratio, bar="1D")) -> Ratio:
            return ev.v
        data = pd.DataFrame({"x": 0.0}, index=pd.date_range("2024-01-02", periods=6))
        for known, want in (([0, 1704153600], ["W0983"]), ([700_000_000, 1704153600], ["W0983"]), ([0, 5], [])):
            # known too early is lookahead: only the 1990 rule
            ev = pd.DataFrame({"known_at": known, "v": [1.0, 2.0]})
            self.assertEqual(recorded(latest.backtest, data, ev=ev)[1], want)

    def test_the_error_names_the_unit(self):
        close = np.ones(self.N)
        with self.assertRaisesRegex(ValueError, r"whole microseconds.*nanoseconds since 1970.*unit=\"ns\""):
            timed.backtest(t=self.times(10 ** 9), close=close)
        with self.assertRaisesRegex(ValueError, r"row 0 is .*seconds since 1970.*unit=\"s\""):
            timed.backtest(t=self.times(1) + 0.5, close=close)
        with self.assertRaises(ValueError) as e:
            timed.backtest(t=np.full(self.N, np.nan), close=close)
        self.assertNotIn("look like", str(e.exception))
        with self.assertRaises(ValueError) as e:  # no date in seconds: only not a whole number
            timed.backtest(t=np.arange(self.N) + 0.5, close=close)
        self.assertNotIn("look like", str(e.exception))


class Once(unittest.TestCase):
    def test_a_live_object_says_it_once(self):
        """However many times it is fed; but rows back in time are each data's own."""
        b, flat = bars(), table().reset_index()

        def feed(live, data, n=2):
            for i in range(0, 20, n):
                live.warmup(data.iloc[i:i + n])
        self.assertEqual(recorded(feed, rank.live(), b, 1)[1], ["W0938"])
        self.assertEqual(recorded(feed, average.live(), flat)[1], ["W0939"])
        seconds = b.reset_index(drop=True).assign(t=1704153600 + np.arange(len(b)) * 86400)
        self.assertEqual(recorded(feed, timed.live(), seconds)[1], ["W0983"])
        long = pd.concat({"A": seconds.set_index("t")}, names=["instrument", "t"]).swaplevel()
        self.assertEqual(recorded(feed, timed.live(universe=["A"]), long)[1], ["W0983"])
        self.assertEqual(recorded(feed, average.live(), b.iloc[::-1])[1], ["W0937"] * 10)

        with warnings.catch_warnings():  # a warmup refused by a warning made an error has not said it yet
            warnings.simplefilter("error")
            for live, data, code in ((rank.live(), b, "W0938"), (average.live(), flat, "W0939"),
                                     (timed.live(), seconds, "W0983"), (timed.live(universe=["A"]), long, "W0983")):
                for _ in range(3):
                    with self.assertRaisesRegex(WeirWarning, code):
                        live.warmup(data)

    def test_a_sweep_warns_once_per_code(self):
        def make(n):
            @strategy(size=units(1), sleeves=2)
            def s(open: Price, high: Price, low: Price, close: Price) -> Orders:
                return Orders(entry=close > ema(close, n), exit=close < ema(close, n))
            return s
        flat = table().reset_index().assign(timestamp=0)
        _, codes, _ = recorded(weir.sweep, make, flat, grid={"n": [3, 5, 8]}, workers=1)
        self.assertEqual(sorted(codes), ["W0938", "W0939"])

    def test_outputs_do_not_change(self):
        """The same rows with and without what a check reports give the same bits."""
        flat = table().reset_index()
        for engine in ENGINES:
            a = recorded(cross.backtest, flat, engine=engine)[0].equity.to_numpy()
            b = recorded(cross.backtest, flat.drop(columns="instrument"), engine=engine)[0].equity.to_numpy()
            np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
