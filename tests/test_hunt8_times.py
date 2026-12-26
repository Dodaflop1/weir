"""Bars whose times Weir didn't see as times.

- **An index of times that isn't a ``DatetimeIndex``** (Arrow timestamps, ``date`` and ``datetime`` objects, periods)
  gives what the same bars give with one, on every road in: ``stats()`` counted its rows as days, and data that is
  newest first, whose indicators read the future, wasn't refused.
- **Dates written as text**: newest first is refused, and a strategy or portfolio warns (W0983).
- **A panel whose dates are whole numbers** missed its splits without a word: W0983.
- ``ic_series``: equal values, and tables without labels. ``forward_returns``: one instrument by date and time of day.
- Polars and Arrow bars, for functions that read a pandas index: an error that says what to do.
"""

import datetime as dt
import importlib.util
import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

import weir  # noqa: E402
from weir import (Costs, Orders, Price, Ratio, Time, Weights, by_time, cs_rank, ema, from_entry, hour,  # noqa: E402
                  lag, percent_of_equity, portfolio, signal, strategy, where)
from weir.engine_rust import available as rust_available  # noqa: E402
from weir.research import forward_returns, fragility, ic_series, walk_forward  # noqa: E402

ENGINES = ["python"] + (["rust"] if rust_available() else [])
ARROW = importlib.util.find_spec("pyarrow") is not None
POLARS = importlib.util.find_spec("polars") is not None


def told(call, *args, **kwargs):
    """(the result, the codes it warned)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = call(*args, **kwargs)
    return out, sorted({str(x.message)[:5] for x in w})


# --- the same times in other types -----------------------------------------------------------------------------------
HOURS = pd.date_range("2024-01-01", periods=600, freq="60min", name="when")
DAYS = pd.date_range("2024-01-01", periods=60, freq="D", name="when")


def arrow(unit, tz=None):
    import pyarrow as pa
    kind = pd.ArrowDtype(pa.timestamp(unit, tz) if unit else pa.date32())
    return lambda t: pd.Index(pd.array((t if tz is None else t.tz_localize(tz)).to_pydatetime()
                                       if unit else t.date, dtype=kind), name=t.name)


FORMS = {
    "datetime": lambda t: pd.Index(t.to_pydatetime(), dtype=object, name=t.name),
    "datetime, zone": lambda t: pd.Index(t.tz_localize("America/New_York").to_pydatetime(), dtype=object,
                                               name=t.name),
    "period": lambda t: t.to_period(t.freq),
    "period objects": lambda t: pd.Index(list(t.to_period(t.freq)), dtype=object, name=t.name),
}
ZONES = {"datetime, zone": "America/New_York"}
if ARROW:
    FORMS.update({"arrow": arrow("us"), "arrow, ns": arrow("ns"), "arrow, zone": arrow("us", "America/New_York")})
    ZONES["arrow, zone"] = "America/New_York"
DAILY = {**FORMS, "date": lambda t: pd.Index(t.date, dtype=object, name=t.name), **({"arrow date": arrow(None)} if ARROW
                                                                                    else {})}


def ohlc(t, seed=0, scale=100.0):
    rng = np.random.default_rng(seed)
    close = scale * np.exp(np.cumsum(rng.normal(3e-4, 0.01, len(t))))
    open_ = np.r_[close[:1], close[:-1]]
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * 1.002,
                         "low": np.minimum(open_, close) * 0.998, "close": close}, index=t)


def panel(t):
    f = pd.concat({n: ohlc(t, s, 100.0 / s) for n, s in (("A", 1), ("B", 2), ("C", 3))}, names=["instrument"])
    return f.swaplevel().sort_index(kind="stable")


def wide(long):
    return {c: long[c].unstack() for c in long}


@strategy(capital=10_000.0, size=percent_of_equity(50), costs=Costs(commission_pct=0.01))
def cross(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=where(ema(close, 3) > ema(close, 8), 1.0, -1.0), when_in_position="reverse",
                  stop=from_entry(-0.03))


@strategy(capital=10_000.0, size=percent_of_equity(50), sleeves=3)
def sleeves(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=where(ema(close, 3) > ema(close, 8), 1.0, 0.0), exit=ema(close, 3) < ema(close, 8))


@portfolio(capital=10_000.0)
def book(open: Price, close: Price) -> Weights:
    return Weights(where(cs_rank(close / lag(close, 3)) > 1.5, 0.4, 0.1))


@signal
def smooth(close: Price) -> Ratio:
    return ema(close, 5) / close


@signal
def clock(t: Time, close: Price) -> Ratio:
    return where(hour(t, "UTC") >= 12, close / lag(close, 1), 0.5)


def fast(n):
    @strategy(capital=10_000.0, size=percent_of_equity(50))
    def two(open: Price, high: Price, low: Price, close: Price) -> Orders:
        return Orders(entry=where(ema(close, n) > ema(close, 9), 1.0, 0.0), exit=ema(close, n) < ema(close, 9))
    return two


class OtherTimes(unittest.TestCase):
    def pairs(self, times, forms):
        for name, form in forms.items():
            zone = ZONES.get(name)
            yield name, form(times), times if zone is None else times.tz_localize(zone)

    def same(self, got, want):
        self.assertEqual(got.stats(), want.stats())
        for table in ("bars", "equity", "trades"):
            a, b = getattr(got, table), getattr(want, table)
            check = pd.testing.assert_series_equal if table == "equity" else pd.testing.assert_frame_equal
            # as objects: before pandas 3 a time's unit can differ
            check(a.astype(object), b.astype(object), check_freq=False, check_index_type=False)

    def test_one_instrument(self):
        for times, forms in ((HOURS, FORMS), (DAYS, DAILY)):
            for name, index, right in self.pairs(times, forms):
                good, bad = ohlc(right), ohlc(right).set_axis(index)
                for engine in ENGINES:
                    with self.subTest(name, engine=engine, bars=len(times)):
                        self.same(cross.backtest(bad, engine=engine), cross.backtest(good, engine=engine))
                        self.same(cross.live(engine=engine).warmup(bad), cross.live(engine=engine).warmup(good))
                        self.same(book.backtest(bad, engine=engine), book.backtest(good, engine=engine))
                        for prog in (smooth, clock):
                            want = prog.backtest(good, engine=engine).to_numpy()
                            out = prog.backtest(bad, engine=engine)
                            np.testing.assert_array_equal(out.to_numpy(), want)
                            self.assertTrue(type(out.index) is type(index) and out.index.equals(index))
                            np.testing.assert_array_equal(bad.assign(out=out)["out"].to_numpy(), want)  # it lines up

    def test_panels(self):
        for times, forms in ((HOURS[:200], FORMS), (DAYS, DAILY)):
            for name, index, right in self.pairs(times, forms):
                good, bad = panel(right), panel(index)
                for engine in ENGINES:
                    for prog in (sleeves, book):
                        with self.subTest(name, prog=prog.name, engine=engine):
                            want = prog.backtest(good, engine=engine)
                            self.same(prog.backtest(bad, engine=engine), want)
                            self.same(prog.backtest(**wide(bad), engine=engine),
                                      prog.backtest(**wide(good), engine=engine))
                            live = prog.live(universe=["A", "B", "C"], engine=engine)
                            self.same(live.warmup(bad), prog.live(universe=["A", "B", "C"], engine=engine).warmup(good))
                    with self.subTest(name, engine=engine):
                        for out, given in ((clock.backtest(bad, engine=engine), bad.index),
                                           (clock.live(universe=["A"], engine=engine).warmup(bad), bad.index),
                                           (clock.backtest(close=bad["close"].unstack(), engine=engine), bad.index)):
                            np.testing.assert_array_equal(out.to_numpy(), clock.backtest(good).to_numpy())
                            self.assertEqual(list(out.index), list(given))

    def test_an_extra_column_lines_up(self):
        @signal
        def two(close: Price, extra: Ratio) -> Ratio:
            return close / lag(close, 1) + extra
        for name, index, right in self.pairs(DAYS, DAILY):
            with self.subTest(name):
                good, bad = panel(right)[["close"]], panel(index)[["close"]]
                extra = pd.Series(np.arange(float(len(bad))), index=bad.index)
                want = two.backtest(good, extra=extra.to_numpy()).to_numpy()
                for given in (extra, extra[::-1], extra.set_axis(good.index)[::-1]):
                    np.testing.assert_array_equal(two.backtest(bad, extra=given).to_numpy(), want)

    def test_newest_first_is_refused(self):
        for times, forms in ((HOURS, FORMS), (DAYS, DAILY)):
            for name, index, right in self.pairs(times, forms):
                bad = ohlc(right).set_axis(index)[::-1]
                for call in (cross.backtest, cross.live().warmup, smooth.backtest, smooth.live().warmup, book.backtest):
                    with self.subTest(name), self.assertRaisesRegex(ValueError, "the data is newest first, from 2024"):
                        call(bad)
                self.assertEqual(weir.check_data(bad).codes, ["W0937"])
                back = ohlc(right).set_axis(index).iloc[[0, 1, 2, 4, 3, 5, 6]]
                self.assertEqual(told(smooth.backtest, back)[1], ["W0937"])

    def test_offsets_that_change_with_the_clocks(self):
        local = pd.date_range("2024-03-20 12:00", periods=480, freq="60min", tz="Europe/Rome")
        text = [t.isoformat() for t in local]
        index = pd.Index([dt.datetime.fromisoformat(t) for t in text], dtype=object)  # +01:00, then +02:00
        self.assertEqual(cross.backtest(ohlc(local).set_axis(index)).stats(),
                         cross.backtest(ohlc(local.tz_convert("UTC"))).stats())

    def test_an_index_that_holds_no_times_is_left_alone(self):
        from weir.clock import time_index
        for index in (pd.RangeIndex(3), pd.Index([1, 2, 3]), pd.Index(["a", "b"]), pd.Index([], dtype=object),
                      pd.Index([dt.date(2024, 1, 1), 5], dtype=object), pd.Index([None, None], dtype=object), DAYS,
                      pd.Index([dt.date(1, 1, 1), "x"], dtype=object), None):
            self.assertIs(time_index(index), index)
        gap = time_index(pd.Index([dt.date(2024, 1, 1), None], dtype=object))
        self.assertTrue(isinstance(gap, pd.DatetimeIndex) and gap.isna().tolist() == [False, True])
        self.assertEqual(time_index(pd.period_range("2024-02", periods=1, freq="M"))[0], pd.Timestamp("2024-02-01"))

    def test_sweeps_walk_forward_and_fragility(self):
        fine = ohlc(pd.date_range(HOURS[0], periods=1200, freq="30min"), 3)
        for name, index, right in self.pairs(HOURS, FORMS):
            with self.subTest(name):
                coarse = pd.DataFrame({"open": fine["open"][::2].to_numpy(), "close": fine["close"][1::2].to_numpy(),
                                       "high": fine["high"].to_numpy().reshape(-1, 2).max(axis=1),
                                       "low": fine["low"].to_numpy().reshape(-1, 2).min(axis=1)}, index=right)
                small = fine if right.tz is None else fine.tz_localize(right.tz)
                pair = (coarse.set_axis(index), coarse)
                a, b = (weir.sweep(fast, d, settings=[{"n": 3}, {"n": 5}], workers=1) for d in pair)
                pd.testing.assert_frame_equal(a.returns, b.returns, check_freq=False, check_index_type=False)
                self.assertEqual(a.table["sharpe"].tolist(), b.table["sharpe"].tolist())
                a, b = (walk_forward(d[["close", "open"]].pct_change().fillna(0.0), train="10D", test="5D")
                        for d in pair)
                np.testing.assert_array_equal(a["returns"], b["returns"])
                self.assertEqual(a["stats"], b["stats"])
                a, b = (fragility(fast(3), d, base=small, workers=1, shifts=(0.5,), costs=(), drop_best=(),
                                  worst_fill=False, delay=0).table["sharpe"] for d in pair)
                self.assertEqual(a.astype(str).tolist(), b.astype(str).tolist())
                self.assertTrue(np.isfinite(a["shift_1/2"]))

    def test_functions_that_take_bars(self):
        from weir import actions, margin
        from weir.calendars import restamp_daily
        table = pd.DataFrame({"effective": [DAYS[20]], "kind": ["split"], "value": [2.0]})
        paid = pd.DataFrame({"known_at": [DAYS[9]], "rate": [0.01]})
        for name, index, right in self.pairs(DAYS, DAILY):
            for call in (lambda b: actions.split_column(b, table, tz="UTC"),
                         lambda b: actions.unadjust(b, table, DAYS[-1], tz="UTC")["close"],
                         lambda b: margin.funding_per_bar(paid, b, bar="1D")):
                with self.subTest(name):
                    good, bad = ohlc(right), ohlc(right).set_axis(index)
                    out = call(bad)
                    np.testing.assert_array_equal(out.to_numpy(), call(good).to_numpy())
                    self.assertTrue(out.index.equals(index))
            with self.subTest(name):
                self.assertTrue(restamp_daily(ohlc(right).set_axis(index), "24/7").index.equals(
                    restamp_daily(ohlc(right), "24/7").index))

    def test_a_split_and_a_live_log(self):
        table = pd.DataFrame({"effective": [DAYS[20]], "kind": ["split"], "value": [2.0]})

        @strategy(capital=10_000.0, size=percent_of_equity(50), splits=True)
        def hold(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0)
        for name, index, right in self.pairs(DAYS, DAILY):
            with self.subTest(name):
                good, bad = ohlc(right), ohlc(right).set_axis(index)
                acts = table if right.tz is None else table.assign(effective=[right[20]])
                want = hold.backtest(good, actions=acts)
                self.assertEqual(int((want.bars["position"].diff() > 1).sum()), 2)  # the entry, and the split
                self.same(hold.backtest(bad, actions=acts), want)
                live = hold.live()
                self.same(live.warmup(bad, actions=acts), want)
                self.assertEqual(hold.backtest(live.log).stats(), want.stats())

    def test_paper_runs_and_chains(self):
        from weir.futures import NQ, Chain
        from weir.run import CsvBars
        chains = importlib.util.find_spec("exchange_calendars") is not None
        for name, index, right in self.pairs(HOURS, FORMS):
            with self.subTest(name):
                np.testing.assert_array_equal(CsvBars(ohlc(right).set_axis(index)).t, CsvBars(ohlc(right)).t)
                if not chains:
                    continue
                bars = ohlc(right, scale=15_000.0).assign(contract="NQH24", volume=1.0)
                table = NQ.listing("2024-01", "2024-04")
                np.testing.assert_array_equal(Chain(bars.set_axis(index), table).t, Chain(bars, table).t)

    def test_a_benchmark(self):
        for name, index, right in self.pairs(DAYS, DAILY):
            with self.subTest(name):
                bench = ohlc(right, 7)["close"]
                want = cross.backtest(ohlc(right)).stats(benchmark=bench)
                for data in (ohlc(right), ohlc(right).set_axis(index)):
                    for b in (bench, bench.set_axis(index)):
                        self.assertEqual(cross.backtest(data).stats(benchmark=b), want)


# --- dates written as text --------------------------------------------------------------------------------------------
class TextDates(unittest.TestCase):
    ISO = {"%Y-%m-%d": DAYS, "%Y-%m-%d %H:%M": HOURS, "%Y-%m-%dT%H:%M:%S": HOURS, "%Y-%m-%d %H:%M:%SZ": HOURS,
           "%Y-%m-%d %H:%M:%S+01:00": HOURS}

    def test_newest_first_is_refused(self):
        for how, times in self.ISO.items():
            bad = ohlc(times).set_axis(times.strftime(how))
            for call in (cross.backtest, cross.live().warmup, smooth.backtest, smooth.live().warmup):
                with self.subTest(how), self.assertRaisesRegex(ValueError, "the data is newest first, from 2024"):
                    call(bad[::-1])
            self.assertIn("W0937", told(cross.backtest, bad.iloc[[0, 1, 3, 2, 4, 5]])[1])

    def test_an_account_warns_and_a_signal_does_not(self):
        for how, times in self.ISO.items():
            bad = ohlc(times).set_axis(times.strftime(how))
            with self.subTest(how):
                self.assertEqual(told(cross.backtest, bad)[1], ["W0983"])
                self.assertEqual(told(cross.live().warmup, bad)[1], ["W0983"])
                self.assertEqual(told(book.backtest, bad)[1], ["W0938", "W0983"])
                self.assertEqual(told(smooth.backtest, bad)[1], [])
        with self.assertWarns(weir.WeirWarning) as w:
            cross.backtest(ohlc(DAYS).set_axis(DAYS.strftime("%Y-%m-%d")))
        self.assertEqual(str(w.warning), (
            "W0983: the index of the data holds dates written as text, such as '2024-01-01', and `cross` reads no "
            "times from text, so `stats()` counts every bar as one business day. Turn them into times first, with "
            "`data.index = pd.to_datetime(data.index)`"))

    def test_text_that_could_be_two_dates_or_none_is_left_alone(self):
        for labels in (DAYS.strftime("%d/%m/%Y"), DAYS.strftime("%Y%m%d"), DAYS.strftime("bar %Y-%m-%d"),
                       [*DAYS[:-1].strftime("%Y-%m-%d"), "end"], [*DAYS[:-1].strftime("%Y-%m-%d"), "2024-02-29 09:30"],
                       ["2024-13-01"] * len(DAYS)):
            bad = ohlc(DAYS).set_axis(pd.Index(labels))
            self.assertEqual(told(cross.backtest, bad)[1], [])
            self.assertEqual(told(cross.backtest, bad[::-1])[1], [])


# --- a panel's splits, placed by its index ---------------------------------------------------------------------------
class Splits(unittest.TestCase):
    ACTIONS = pd.DataFrame({"instrument": ["A"], "effective": [pd.Timestamp("2024-01-04", tz="UTC")],
                            "kind": ["split"], "value": [2.0]})

    def data(self, index):
        close = np.where(np.arange(8) < 3, 200.0, 100.0)
        f = pd.DataFrame({"open": close, "high": close, "low": close, "close": close}, index=index)
        return pd.concat({"A": f}, names=["instrument"]).swaplevel()

    def test_whole_number_dates_warn(self):
        @portfolio(capital=10_000.0, splits=True)
        def half(open: Price, close: Price) -> Weights:
            return Weights(where(close > 0, 0.5, 0.0))

        @strategy(capital=10_000.0, sleeves=1, splits=True, size=percent_of_equity(50))
        def hold(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0)
        days = DAYS[:8]
        seconds = (days - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")
        missed = {half: 7_525.0, hold: 7_500.0}  # half the units are gone
        for index, seen, codes in ((days, True, []), (days.strftime("%Y%m%d").astype("int64"), False, ["W0983"]),
                                   (seconds, False, ["W0983"]), (seconds * 10 ** 6, True, [])):
            data = self.data(index)
            for prog in (half, hold):
                for engine in ENGINES:
                    with self.subTest(prog.name, engine=engine, index=index[0]):
                        warm = prog.live(universe=["A"], engine=engine).warmup
                        for call in (lambda: prog.backtest(data, actions=self.ACTIONS, engine=engine),
                                     lambda: prog.backtest(**wide(data), actions=self.ACTIONS, engine=engine),
                                     lambda: warm(data, actions=self.ACTIONS)):
                            res, got = told(call)
                            self.assertAlmostEqual(res.equity.iloc[-1], 10_000.0 if seen else missed[prog])
                            self.assertEqual(got, codes)
                        given = data.assign(_split=1.0)  # no split is placed by the times
                        self.assertEqual(told(prog.backtest, given, engine=engine)[1], [])

    def test_everything_else_that_reads_the_index_already_warned(self):
        data = self.data(DAYS[:8].strftime("%Y%m%d").astype("int64"))
        slip = Costs(slippage=by_time([("09:30", "10:00", 0.03)], default=0.01, tz="UTC"))
        for more in ({"funding_pct": 0.01, "funding_every": "1D", "bar": "1D"}, {"borrow_pct": 1.0}, {"cash_pct": 1.0},
                     {"costs": slip}):
            @strategy(capital=10_000.0, sleeves=1, **more)
            def hold(open: Price, high: Price, low: Price, close: Price) -> Orders:
                return Orders(entry=1.0)
            with self.subTest(more):
                self.assertIn("W0983", told(hold.backtest, data)[1])


# --- ic_series and forward_returns ------------------------------------------------------------------------------------
class Scores(unittest.TestCase):
    INDEX = pd.MultiIndex.from_product([DAYS[:9], ["A", "B", "C", "D"]], names=["t", "stock"])

    def setUp(self):
        rng = np.random.default_rng(0)
        self.price = pd.Series(100.0 + rng.normal(0, 1, len(self.INDEX)).cumsum(), self.INDEX)
        self.sig = pd.Series(rng.normal(0, 1, len(self.INDEX)), self.INDEX)
        self.fwd = pd.Series(forward_returns(self.price), self.INDEX)

    def test_equal_values_have_no_correlation(self):
        from weir.research import information_coefficient
        several = pd.MultiIndex.from_product([DAYS[:3], [f"S{i}" for i in range(7)]])
        other = pd.Series(np.random.default_rng(1).normal(0, 1, len(several)), several)
        for value in (0.1, 1 / 3, 0.7, 1.1, 1e-9, 1e9 + 0.1):
            same = pd.Series(value, several)
            for method in ("pearson", "spearman"):
                with self.subTest(value, method=method):
                    self.assertTrue(ic_series(other, method)(same).isna().all())
                    self.assertTrue(ic_series(same, method)(other).isna().all())
                    self.assertTrue(np.isnan(information_coefficient(same, other, method)))

    def test_an_array_of_the_same_rows(self):
        for method in ("spearman", "pearson"):
            want = ic_series(self.fwd, method)(self.sig)
            self.assertEqual(int(want.notna().sum()), 8)
            wide_sig, wide_fwd = self.sig.unstack(), self.fwd.unstack()
            for fwd, sig in ((self.fwd.to_numpy(), self.sig), (self.fwd, self.sig.to_numpy()),
                             (wide_fwd.to_numpy(), wide_sig), (wide_fwd, wide_sig.to_numpy())):
                pd.testing.assert_series_equal(ic_series(fwd, method)(sig), want)
            np.testing.assert_array_equal(ic_series(wide_fwd.to_numpy(), method)(wide_sig.to_numpy()), want)

    def test_tables_that_nothing_matches_are_refused(self):
        wide_sig, wide_fwd = self.sig.unstack(), self.fwd.unstack()
        fwd, sig = self.fwd.to_numpy(), self.sig.to_numpy()
        for fwd, sig, why in ((fwd[1:], self.sig, r"`fwd` has the shape \(35,\) and the signal \(36,\)"),
                              (self.fwd, sig[1:], r"the signal has the shape \(35,\) and `fwd` \(36,\)"),
                              (wide_fwd.to_numpy(), self.sig, "nothing says which row is which"),
                              (fwd, wide_sig, "nothing says which row is which"),
                              (fwd, sig, "which row belongs to which instrument")):
            with self.assertRaisesRegex(ValueError, why):
                ic_series(fwd)(sig)

    def test_times_of_another_type_match(self):
        want = ic_series(self.fwd)(self.sig)
        for name, form in DAILY.items():
            if name in ZONES:
                continue
            with self.subTest(name):
                other = self.fwd.set_axis(pd.MultiIndex.from_product([form(DAYS[:9]), ["A", "B", "C", "D"]]))
                np.testing.assert_array_equal(ic_series(other)(self.sig), want)
                np.testing.assert_array_equal(ic_series(self.fwd)(self.sig.set_axis(other.index)), want)

    def test_one_instrument_by_date_and_time_of_day(self):
        clock_ = pd.date_range("2024-01-01 09:30", periods=3, freq="60min")
        prices = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
        for level in ([t.time() for t in clock_], list(clock_ - clock_.normalize()), list(clock_.strftime("%H:%M")),
                      list(clock_.strftime("%H:%M:%S"))):
            index = pd.MultiIndex.from_product([DAYS[:2], level])
            np.testing.assert_array_equal(forward_returns(pd.Series(prices, index)), [1.0] * 5 + [np.nan])
        for level in (["A", "B", "C"], [930, 1030, 1130], ["0930", "1030", "1130"], ["09:30", "10:30", "SPY"]):
            index = pd.MultiIndex.from_product([DAYS[:2], level])  # these can be instruments
            np.testing.assert_array_equal(forward_returns(pd.Series(prices, index)), [7.0] * 3 + [np.nan] * 3)


# --- Polars and Arrow tables, where a pandas index is read ------------------------------------------------------------
class NotPandas(unittest.TestCase):
    def test_the_error_says_what_to_do(self):
        from weir import actions, margin
        from weir.calendars import restamp_daily
        bars = ohlc(DAYS).reset_index(names="t")
        table = pd.DataFrame({"effective": [DAYS[20]], "kind": ["split"], "value": [2.0]})
        paid = pd.DataFrame({"known_at": [DAYS[9]], "rate": [0.01]})
        others = [(bars.to_dict("list"), "a dict", False)]
        if POLARS:
            import polars
            others.append((polars.DataFrame(bars.to_dict("list")), "a Polars DataFrame", True))
        if ARROW:
            import pyarrow
            others.append((pyarrow.table(bars.to_dict("list")), "an Arrow Table", True))
        for data, kind, converts in others:
            for call, name, arg in ((lambda b: actions.split_column(b, table, tz="UTC"), "split_column", "bars"),
                                    (lambda b: actions.unadjust(b, table, DAYS[-1], tz="UTC"), "unadjust", "bars"),
                                    (lambda b: margin.funding_per_bar(paid, b, bar="1D"), "funding_per_bar", "bars"),
                                    (lambda b: restamp_daily(b, "24/7"), "restamp_daily", "data")):
                with self.subTest(name, kind=kind), self.assertRaises(TypeError) as e:
                    call(data)
                self.assertIn(f"`{name}` takes `{arg}` as a pandas DataFrame indexed by ", str(e.exception))
                self.assertIn(f", not {kind}", str(e.exception))
                fix = f"`{arg} = {arg}.to_pandas().set_index(\"t\")`"
                self.assertEqual(fix in str(e.exception), converts)
                if converts and "Polars" not in kind:  # Polars needs pyarrow for it
                    call(data.to_pandas().set_index("t"))
            with self.assertRaisesRegex(TypeError, f"takes `events` as a pandas DataFrame, not {kind}"):
                margin.funding_per_bar(data, bars.set_index("t"), bar="1D")
            with self.assertRaisesRegex(TypeError, "`from_factor` takes `factor` as a pandas Series indexed by time"):
                actions.from_factor(data)


if __name__ == "__main__":
    unittest.main()
