"""Design 0032, on what 0.9.0 reads of a whole table: the types of its index, how it is laid out (W0937 to W0939,
W0983, W0984), what its ``Category`` columns hold, whose actions a table names, and the order of an account rule's close
and the entry after it. A backtest in chunks gives the same results, warnings and errors, however the rows are cut."""

import os
import random
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import test_chunked as base  # first: it finds the package
from test_chunked import compare, cut, exact, told

import weir
from weir import Category, Price, Ratio, Time
from weir import account_rules as rules
from weir.engine_py import ACCOUNT_EXIT

try:
    import pyarrow as pa
except ImportError:
    pa = None

ENGINES = base.ENGINES


@weir.signal
def drift(close: Price) -> Ratio:
    return close / weir.rolling_mean(close, 3) - 1.0


@weir.strategy(size=weir.units(1), sleeves=3)
def swing(open: Price, high: Price, low: Price, close: Price) -> weir.Orders:
    return weir.Orders(entry=weir.where(close > weir.rolling_mean(close, 3), 1.0, -1.0))


@weir.portfolio(capital=1e5)
def hold(open: Price, close: Price) -> weir.Weights:
    return weir.Weights(weir.where(close > 7.0, 0.2, 0.3), rebalance=close > 6.0)


def bars(index, seed=0):
    close = np.random.default_rng(seed).uniform(5, 10, len(index))
    return pd.DataFrame({"open": close, "high": close + 1, "low": close - 1, "close": close}, index=index)


def rows(df):
    return [df.iloc[i:i + 1] for i in range(len(df))]


def every_index(n=40):
    """The times of ``n`` daily bars in each type that ``clock.time_index`` reads."""
    t = pd.date_range("2024-01-01", periods=n, freq="D", name="when")
    out = [t, t.tz_localize("Europe/Malta"), pd.Index(t.date, name="when"), t.to_period("D"),
           pd.Index(t.to_pydatetime(), dtype=object, name="when")]
    if pa is not None and hasattr(pd, "ArrowDtype"):
        out += [t.astype(pd.ArrowDtype(pa.timestamp("us"))),
                t.tz_localize("UTC").astype(pd.ArrowDtype(pa.timestamp("us", tz="UTC")))]
    return out


class Refusals(unittest.TestCase):
    def same_error(self, prog, df, parts=None, **cols):
        """The whole backtest and the one in chunks refuse ``df`` with the same words."""
        with self.assertRaises(Exception) as whole:
            told(prog.backtest, df, **cols)
        for some in parts or [rows(df), cut(df, random.Random(1)), [df]]:
            with self.assertRaises(type(whole.exception)) as chunks:
                told(prog.backtest, weir.chunks(some), **cols)
            self.assertEqual(str(chunks.exception), str(whole.exception))
        return str(whole.exception)


class Indexes(unittest.TestCase):
    def test_one_instrument(self):
        for index in every_index() + [pd.Index(every_index()[0].strftime("%Y-%m-%d"))]:
            for prog in (drift, swing, hold):
                with self.subTest(index=index.dtype, prog=prog.name):
                    compare(self, prog, bars(index), random.Random(1), freqs=("B",))

    def test_panels_and_the_types_of_their_instruments(self):
        names = [pd.Index(list("abc"), dtype=object), pd.Index([10, 20, 30]), pd.CategoricalIndex(list("abc")),
                 pd.Index([("a", 1), ("b", 2), ("c", 3)], tupleize_cols=False)]
        for index in every_index():
            for name in names:
                df = bars(pd.MultiIndex.from_product([index, name], names=["t", "i"]))
                for prog in (drift, swing, hold):
                    with self.subTest(index=index.dtype, names=str(name[0]), prog=prog.name):
                        compare(self, prog, df, random.Random(1), freqs=("B",))

    def test_offsets_that_change_with_the_clocks(self):
        """Datetime objects with a fixed offset each: with more than one, the whole index is in UTC."""
        t = pd.date_range("2024-03-29", periods=90, freq="1h", tz="Europe/Malta")
        index = pd.Index([pd.Timestamp(str(x)) for x in t], dtype=object)
        for at in (index, pd.MultiIndex.from_product([index, ["a", "b"]], names=["t", "i"])):
            for prog in (drift, swing, hold):
                compare(self, prog, bars(at), random.Random(1), freqs=("B", "D"), most=9)

    @unittest.skipUnless(pa is not None, "needs pyarrow")
    def test_the_output_file_has_the_tables_index(self):
        """``pd.read_parquet(res.out)`` is the signal's output, or the result's ``bars``, saved and read."""
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a.parquet"), os.path.join(d, "b.parquet")
            for index in every_index():
                panel = pd.MultiIndex.from_product([index, [10, 20]], names=["t", "i"])
                for prog, at in ((drift, index), (swing, index), (hold, index), (drift, panel), (hold, panel)):
                    with self.subTest(index=index.dtype, prog=prog.name, panel=at is panel):
                        df = bars(at)
                        whole = told(prog.backtest, df)[0]
                        told(prog.backtest, weir.chunks(cut(df, random.Random(1))), out=a)
                        (whole.to_frame() if prog is drift else whole.bars).to_parquet(b)
                        exact(self, pd.read_parquet(a), pd.read_parquet(b), "out=")

    def test_statistics_where_the_clocks_skip_or_repeat_midnight(self):
        for tz, start in (("America/Sao_Paulo", "2018-11-04 03:00"), ("America/Havana", "2018-11-04 04:00")):
            index = pd.date_range(start, periods=300, freq="1h", tz="UTC").tz_convert(tz)
            compare(self, swing, bars(index), random.Random(3), freqs=("B", "D", "W"))


class Layouts(Refusals):
    def said(self, prog, df, code, **cols):
        for most in (1, 5, 100):
            compare(self, prog, df, random.Random(most), freqs=("B",), most=most, cols=cols)
        said = told(prog.backtest, df, **cols)[1]
        self.assertEqual(code is None or any(code in w for w in said), True, said)
        return said

    def test_a_table_of_several_instruments_as_one(self):
        df = bars(pd.date_range("2024-01-01", periods=30, freq="D"))
        df["instrument"] = np.repeat(["b", "a", "c", "d", "a"], 6)
        for prog in (drift, swing, hold):
            self.said(prog, df, "W0939")
        self.said(drift, df.reset_index(drop=True), "W0939")
        self.assertEqual(self.said(drift, df.assign(instrument="a"), None), [])

    def test_one_instrument_for_a_program_about_several(self):
        self.said(swing, bars(pd.date_range("2024-01-01", periods=30, freq="D")), "W0938")

    def test_whole_number_times_in_another_unit(self):
        @weir.signal
        def recent(close: Price, t: Time) -> Ratio:
            return weir.rolling_sum(weir.pct_change(close), "3h", t=t)
        at = pd.date_range("2024-01-01", periods=30, freq="1h")
        seconds = (at.as_unit("us").asi8 // 1_000_000)
        for t in (seconds, seconds.astype(float), seconds * 1000):
            self.said(recent, bars(None if t is None else pd.RangeIndex(30)).assign(t=t), "W0983")
        self.assertEqual(self.said(recent, bars(pd.RangeIndex(30)).assign(t=at), None), [])
        panel = bars(pd.MultiIndex.from_product([seconds, ["a", "b"]], names=["t", "i"]))
        self.said(recent, panel, "W0983")
        self.said(recent, panel.assign(t=np.repeat(seconds, 2)).set_axis(
            pd.MultiIndex.from_product([at, ["a", "b"]], names=["t", "i"])), "W0983")

    def test_dates_as_text(self):
        weekly = pd.Index(pd.date_range("2024-01-01", periods=30, freq="7D").strftime("%Y-%m-%d"))
        self.said(swing, bars(weekly), "W0983")
        clock = pd.Index(pd.date_range("2024-01-01", periods=60, freq="7h").strftime("%Y-%m-%d %H:%M"))
        self.said(swing, bars(clock), "W0983")
        self.assertFalse([w for w in self.said(swing, bars(weekly.where(weekly != weekly[20], "soon")), None)
                          if "W0983" in w])  # not all of them are dates
        with self.assertRaisesRegex(ValueError, "goes backwards at row 12 .*sort"):
            swing.backtest(weir.chunks([bars(weekly[:12]), bars(weekly[5:9])]))

    def test_a_panel_that_may_be_the_wrong_way_round(self):
        days = pd.date_range("2024-01-01", periods=5, freq="D")
        df = bars(pd.MultiIndex.from_product([[10001, 10002, 10007, 10013], days]))
        self.said(drift, df, "W0984")
        self.said(hold, df, "W0984")

    def test_a_panel_that_is_the_wrong_way_round(self):
        days = pd.date_range("2024-01-01", periods=5, freq="D")
        df = bars(pd.MultiIndex.from_product([["a", "b", "c"], days], names=["symbol", "date"]))
        self.assertIn("is indexed by instrument, then time", self.same_error(drift, df, [[df]]))
        with self.assertRaisesRegex(ValueError, "is indexed by instrument, then time"):
            drift.backtest(weir.chunks(rows(df)))

    def test_a_panel_whose_times_are_text(self):
        for text in ("2024-01-0{}", "day {}"):
            df = bars(pd.MultiIndex.from_product([[text.format(i) for i in range(1, 6)], ["a", "b"]]))
            self.assertIn("Turn it into times first", self.same_error(drift, df, [[df], [df[:2], df[2:]]]))

    def test_a_repeated_column(self):
        index = pd.date_range("2024-01-01", periods=30, freq="D")
        for at in (index, pd.MultiIndex.from_product([index, ["a", "b"]])):
            df = bars(at)
            twice = pd.concat([df, df[["close"]] * 2], axis=1)
            self.assertIn("2 columns named `close`", self.same_error(swing, twice))
            unread = pd.concat([df, df[["close"]].set_axis(["note"], axis=1), df[["low"]].set_axis(["note"], axis=1)],
                               axis=1)
            compare(self, swing, unread, random.Random(1), freqs=("B",))
            for volume in (df[["low", "low"]].set_axis(["volume"] * 2, axis=1), pd.Series("some", at, name="volume"),
                           pd.Series(["some"] * 20 + [0] * (len(df) - 20), at, dtype=object, name="volume")):
                compare(self, swing, pd.concat([df, volume], axis=1), random.Random(1), freqs=("B",), most=4)


class Categories(Refusals):
    def setUp(self):
        @weir.signal
        def moved(x: Ratio, was: Category, now: Category) -> Ratio:
            return weir.cumsum(weir.where(was == now, x, -x))

        @weir.signal
        def grouped(x: Ratio, was: Category, now: Category) -> Ratio:
            return weir.cs_demean(x, by=was) + weir.cs_demean(x, by=now)
        self.moved, self.grouped = moved, grouped
        self.r = np.random.default_rng(7)
        self.panel = pd.MultiIndex.from_product([pd.date_range("2024-01-01", periods=30, freq="D"), list("abcd")])

    def frame(self, was, now):
        return pd.DataFrame({"x": self.r.normal(0, 1, 120), "was": was, "now": now}, index=self.panel)

    def each(self, prog, df):
        compare(self, prog, df, random.Random(1), most=5)
        for part in (df.xs("a", level=1), df.xs("a", level=1).reset_index(drop=True)):
            compare(self, prog, part, random.Random(1), most=5)
            for size in (1, 7):
                parts = [part.iloc[i:i + size].infer_objects() for i in range(0, len(part), size)]
                res = told(prog.backtest, weir.chunks(parts), keep=True)[0]
                exact(self, res.outputs, told(prog.backtest, part)[0], size)

    def draw(self, *labels):
        out = np.empty(120, dtype=object)
        out[:] = [labels[i] for i in self.r.integers(0, len(labels), 120)]
        return out

    def test_columns_compared_with_each_other_share_their_numbers(self):
        late = self.draw("oil", "tech", None)
        late[:60] = self.draw("tech", None)[:60]
        days = self.draw(*pd.date_range("2024-03-01", periods=3).date)
        for was, now in ((late, self.draw("bank", "oil", "tech")), (late, np.full(120, None)),
                         (days, pd.to_datetime(self.draw(*pd.date_range("2024-03-02", periods=3)))),
                         (self.r.integers(0, 3, 120), self.r.integers(0, 3, 120).astype(float))):
            for prog in (self.moved, self.grouped):
                self.each(prog, self.frame(was, now))

    def test_the_first_chunks_have_no_label(self):
        """Their column is one of numbers there, and holds labels later."""
        late = self.draw("oil", "tech")
        late[:70] = np.nan
        mixed = self.draw("oil", "tech")
        mixed[:70] = self.r.integers(0, 3, 70)
        self.each(self.grouped, self.frame(late, mixed))
        self.each(self.moved, self.frame(late, self.draw("oil", "bank")))

    def test_an_iterator_whose_labels_come_later(self):
        a = pd.DataFrame({"x": 1.0, "was": 0.0, "now": 1.0}, index=range(5))
        with self.assertRaisesRegex(ValueError, "an iterator can be read only once"):
            self.moved.backtest(weir.chunks(iter([a, a.assign(was="oil")])))

    def test_labels_whose_number_would_reach_the_result(self):
        @weir.signal
        def first(x: Ratio, was: Category, now: Category) -> Ratio:
            return weir.where(was == 1, x, 0.0)
        late = self.draw(1, 2)
        late[100:] = "oil"
        text = self.draw("oil", "tech")
        for df in (self.frame(late, 1), self.frame(text, 1)):
            self.assertIn("would change earlier results", self.same_error(first, df))
            self.same_error(first, df.xs("b", level=1))
        self.assertIn("they can never mean the same", self.same_error(self.moved, self.frame(text, 1)))
        self.assertIn("mixes numbers with labels", self.same_error(self.moved, self.frame(late, text)))
        self.each(first, self.frame(self.r.integers(0, 3, 120), text))

    @unittest.skipUnless(pa is not None, "needs pyarrow")
    def test_a_file(self):
        text, codes = self.draw("oil", "tech", None), self.r.integers(0, 3, 120)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "a.parquet")
            for prog, df in ((self.moved, self.frame(text, self.draw("bank", "oil"))),
                             (self.grouped, self.frame(text, codes)), (self.moved, self.frame(codes, codes[::-1])),
                             (self.moved, self.frame(codes, np.where(codes > 1, np.nan, codes))),
                             (self.moved, self.frame(text, np.full(120, np.nan)))):
                for part in (df, df.xs("a", level=1)):
                    part.to_parquet(path)
                    res = prog.backtest(weir.read_parquet(path, chunk_rows=7), keep=True)
                    exact(self, res.outputs, prog.backtest(part), "file")
            self.frame(text, codes).to_parquet(path)
            with self.assertRaisesRegex(ValueError, "they can never mean the same"):
                self.moved.backtest(weir.read_parquet(path))


class Actions(Refusals):
    def setUp(self):
        @weir.strategy(size=weir.units(1), sleeves=3, splits=True)
        def split(open: Price, high: Price, low: Price, close: Price) -> weir.Orders:
            return weir.Orders(entry=weir.where(close > weir.rolling_mean(close, 3), 1.0, -1.0))
        self.prog = split
        self.days = pd.date_range("2024-01-01", periods=30, freq="D")

    def table(self, *names):
        days = pd.to_datetime(["2024-01-05", "2024-01-12", "2024-01-12", "2024-01-20"])
        out = pd.DataFrame({"effective": days, "announced": days, "kind": "split", "value": [2.0, 3.0, 0.5, 4.0]})
        return out.assign(instrument=[names[i % len(names)] for i in range(4)]) if names else out

    def test_whose_they_are(self):
        panel = pd.MultiIndex.from_product([self.days, ["a", "b"]])
        one = self.same_error(self.prog, bars(self.days), actions=self.table("a", "b"))
        self.assertIn("has events for 2 instruments", one)
        self.assertIn("needs an `instrument` column", self.same_error(self.prog, bars(panel), actions=self.table()))

    def test_of_instruments_the_panel_does_not_have(self):
        panel = bars(pd.MultiIndex.from_product([self.days, ["a", "b"]]))
        for names, code in ((("a", "z"), "W0918"), (("a", "b"), None)):
            compare(self, self.prog, panel, random.Random(2), freqs=("B",), most=3, cols={"actions": self.table(*names)})
            said = told(self.prog.backtest, panel, actions=self.table(*names))[1]
            self.assertEqual(code is not None, any(w.startswith("W0918") for w in said))

    def test_tuples_as_names(self):
        names = [("a", 1), ("b", 2)]
        panel = bars(pd.MultiIndex.from_product([self.days, pd.Index(names, tupleize_cols=False)]))
        compare(self, self.prog, panel, random.Random(2), freqs=("B",), most=3, cols={"actions": self.table(*names)})

    def test_an_index_of_whole_numbers(self):
        """The table's splits are placed by the index's times (W0983)."""
        at = pd.date_range("2024-01-01", periods=30, freq="D").as_unit("us").asi8 // 1_000_000
        panel = bars(pd.MultiIndex.from_product([at, ["a", "b"]]))
        compare(self, self.prog, panel, random.Random(2), most=3, cols={"actions": self.table("a", "b")})
        self.assertTrue(any(w.startswith("W0983") for w in
                            told(self.prog.backtest, panel, actions=self.table("a", "b"))[1]))


class AccountRules(unittest.TestCase):
    """Both are read from the bars around an exit, which a result in chunks keeps none of unless it asks."""

    def every_cut(self, prog, df):
        for engine in ENGINES:
            for most in range(1, len(df) + 1):
                whole = compare(self, prog, df, random.Random(most), engine, freqs=("B",), most=most)
        return whole

    def test_a_close_and_the_entry_after_it(self):
        import test_trades_after_account_close as cases
        day = cases.bar(18048.25, 18070, 17900, 17950)
        end = (cases.bar(18060, ex=True), cases.bar(18060))
        for prog, df, reasons in (
                (cases.program(), cases.breach(1, after=(cases.bar(18048.25), *end)), ["account", "exit"]),
                (cases.program(stop=0.003, fill_bar=True), cases.breach(1, after=(day, *end)), ["account", "account"]),
                # one exit slot: the P&L of the second is what the cash shows since the last bar without a position
                (cases.program("limit", "ignore", stop=0.003, fill_bar=True, costs=weir.Costs(commission_per_unit=1.0)),
                 cases.breach(1, 18000.0, after=(day, *end)), ["account", "unknown"])):
            quiet = cases.frame([cases.bar(18000)] * 5, "2024-01-02 17:00")
            self.assertEqual(self.every_cut(prog, pd.concat([quiet, df])).trades["reason"].tolist(), reasons)

    def test_random_runs(self):
        """Many closes by a rule, on days whose last rows are missing and beside entries, and passes that come late."""
        import test_flat_by_missing_rows as missing
        import test_trades_after_account_close as closes
        gaps = swapped = 0
        for seed in range(24):
            prog, df = missing.random_case(seed)[1:] if seed % 2 else closes.drawn(seed)
            with self.subTest(seed=seed):
                b = compare(self, prog, df, random.Random(seed), ENGINES[seed // 2 % len(ENGINES)], freqs=("B",)).bars
            gaps += int((b["flat_gap"] != 0).sum())
            swapped += int((b["entry_price"].notna() & (b["exit_reason"] == ACCOUNT_EXIT)).sum())
        self.assertGreater(gaps, 20)
        self.assertGreater(swapped, 5)


class Overflows(unittest.TestCase):
    def test_a_fill_of_an_instrument_that_is_not_in_the_chunk(self):
        """Its overflow is named by the instrument's last row, which came in an earlier chunk."""
        from test_absent_fills import panel, portfolio
        prog = portfolio(price=Price(tick=0.25), costs=weir.Costs(slippage_ticks=2.0 ** 53), max_gross=1.0)
        df = panel(A=[(10, 0, 1), (10, 0, 0), (12, 0, 1), (12, 0, 0)], B=[(10, .5, 1), (10, 0, 0), None, None])
        df = df.assign(_delist=0.0)
        for engine in ENGINES:
            for most in (1, 2, 8):
                compare(self, prog, df, random.Random(1), engine, freqs=("B",), most=most)


class Units(unittest.TestCase):
    """Chunks whose times are in different units: as one frame made of them."""

    def setUp(self):
        self.index = pd.date_range("2024-01-01", periods=100, freq="1h", name="t")

    def split(self, df, *units):
        out, n = [], len(df) // len(units)
        for k, unit in enumerate(units):
            part = df.iloc[k * n:(k + 1) * n if k + 1 < len(units) else None]
            t = part.index.levels[0].as_unit(unit) if part.index.nlevels == 2 else part.index.as_unit(unit)
            out.append(part.set_axis(part.index.set_levels(t, level=0) if part.index.nlevels == 2 else t))
        return out

    def test_going_back_is_refused_and_going_on_is_not(self):
        for one, two in (("us", "ns"), ("ns", "us"), ("s", "ms"), ("ms", "s")):
            a, b = self.split(bars(self.index), one, two)
            for prog in (drift, swing, hold):
                told(prog.backtest, weir.chunks([a, b]))
                with self.assertRaisesRegex(ValueError, "goes backwards at row 50 .*sort"):
                    told(prog.backtest, weir.chunks([b, a]))

    def test_results(self):
        panel = pd.MultiIndex.from_product([self.index, ["a", "b"]], names=["t", "i"])
        twice = self.index.insert(50, self.index[49])  # a time that ends one chunk and starts the next
        for at in (self.index, twice, panel):
            for units in (("us", "ns", "s"), ("s", "us", "ms"), ("ns", "us", "us")):
                parts = self.split(bars(at), *units)
                if at is twice:
                    parts = self.split(bars(at).iloc[:50], units[0]) + self.split(bars(at).iloc[50:], *units[1:])
                for prog in (drift, swing, hold):
                    whole, said = told(prog.backtest, pd.concat(parts))
                    res, chunk_said = told(prog.backtest, weir.chunks(parts), keep=True)
                    self.assertEqual(chunk_said, said)
                    if prog is drift:
                        exact(self, res.outputs, whole, "outputs")
                    else:
                        exact(self, res.outputs, whole.bars, "bars")
                        exact(self, res.trades, whole.trades, "trades")
                        self.assertEqual(repr(told(res.stats)), repr(told(whole.stats)))

    @unittest.skipUnless(pa is not None, "needs pyarrow")
    def test_the_output_file(self):
        """A later chunk can change the unit of the whole index, with finer times or not."""
        fine = self.index.as_unit("ns") + pd.to_timedelta(np.where(np.arange(100) < 50, 0, 7), unit="ns")
        panel = pd.MultiIndex.from_product([self.index, ["a", "b"]], names=["t", "i"])
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a.parquet"), os.path.join(d, "b.parquet")
            for at, units in ((self.index, ("us", "ns")), (self.index, ("ms", "us", "ns")), (fine, ("us", "ns")),
                              (self.index, ("ns", "us")), (panel, ("us", "ns")),
                              (self.index.tz_localize("Europe/Malta"), ("us", "ns"))):
                parts = self.split(bars(at), *units)
                for prog in (drift, swing, hold):
                    whole = told(prog.backtest, pd.concat(parts))[0]
                    told(prog.backtest, weir.chunks(parts), out=a)
                    (whole.to_frame() if prog is drift else whole.bars).to_parquet(b)
                    exact(self, pd.read_parquet(a), pd.read_parquet(b), "out=")
            self.assertEqual(sorted(os.listdir(d)), ["a.parquet", "b.parquet"])

    @unittest.skipUnless(pa is not None, "needs pyarrow")
    def test_a_chunk_without_rows_has_a_unit_too(self):
        panel = pd.MultiIndex.from_product([self.index, ["a", "b"]], names=["t", "i"])
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a.parquet"), os.path.join(d, "b.parquet")
            for at in (self.index, self.index.tz_localize("Europe/Malta"), panel):
                ns, us = self.split(bars(at), "ns")[0], self.split(bars(at), "us")[0]
                for parts in ([ns[:0], us[:40], us[40:]], [us[:40], ns[:0], us[40:]], [us, ns[:0]], [us[:0], ns]):
                    for prog in (drift, swing, hold):
                        whole = told(prog.backtest, pd.concat(parts))[0]
                        res = told(prog.backtest, weir.chunks(parts), keep=True, out=a)[0]
                        want = whole if prog is drift else whole.bars
                        exact(self, res.outputs, want, "keep=")
                        (want.to_frame() if prog is drift else want).to_parquet(b)
                        exact(self, pd.read_parquet(a), pd.read_parquet(b), "out=")

    @unittest.skipUnless(pa is not None, "needs pyarrow")
    def test_a_disk_that_is_full_when_the_unit_changes(self):
        """The error is the disk's, and no file is left behind."""
        import pyarrow.parquet as pq
        real, parts = pq.ParquetWriter, self.split(bars(self.index), "us", "ns")
        for fails in (2, "write"):
            opened = []

            def writer(path, schema):
                opened.append(path)
                if len(opened) == fails:
                    raise OSError(28, "No space left on device")
                w = real(path, schema)
                if len(opened) == 2:
                    w.write_table = mock.Mock(side_effect=OSError(28, "No space left on device"))
                return w
            with tempfile.TemporaryDirectory() as d, mock.patch.object(pq, "ParquetWriter", writer):
                with self.assertRaisesRegex(OSError, "No space left"):
                    drift.backtest(weir.chunks(parts), out=os.path.join(d, "a.parquet"))
                self.assertEqual((len(opened), os.listdir(d)), (2, []))

    def test_times_with_and_without_a_zone(self):
        df = bars(self.index)
        for prog in (drift, swing):
            with self.assertRaisesRegex(ValueError, "some chunks have times with a time zone and others without"):
                prog.backtest(weir.chunks([df[:50], df[50:].tz_localize("UTC")]))

    def test_a_row_without_a_time(self):
        for at in (0, 7, 99):
            df = bars(self.index.where(np.arange(100) != at))
            for prog in (drift, swing):
                with self.assertRaisesRegex(ValueError, f"row {at} has no timestamp"):
                    told(prog.backtest, weir.chunks([df[:5], df[5:]]))


class Periods(unittest.TestCase):
    def test_every_frequency(self):
        """`stats()` and `period_equity()` where the clocks change: the whole backtest's, or refused."""
        freqs = ["24h", "48h", "72h", "1440min", "36h", "h", "D", "2D", "3D", "B", "2B", "C", "W", "W-WED", "2W", "MS",
                 "SMS", "QS", "QS-FEB", "YS", "BMS", "BQS", "BYS", "WOM-3FRI", "CBMS", pd.offsets.BusinessDay(offset=pd.Timedelta("3h")),
                 pd.offsets.MonthEnd(), pd.offsets.QuarterEnd(), pd.offsets.YearEnd(), pd.offsets.BusinessMonthEnd(),
                 pd.offsets.SemiMonthEnd(), pd.offsets.CustomBusinessMonthEnd(), pd.offsets.DateOffset(hours=24),
                 pd.Timedelta("1D"), pd.Timedelta("24h")]
        read = refused = 0
        for tz, start in ((None, "2024-01-30"), ("UTC", "2024-02-28 05:00"), ("America/New_York", "2024-02-27 09:00"),
                          ("Europe/London", "2024-10-20"), ("America/Havana", "2024-10-31 07:00")):
            df = bars(pd.date_range(start, periods=1500, freq="83min", tz=tz))
            whole = told(swing.backtest, df)[0]
            res = told(swing.backtest, weir.chunks(cut(df, random.Random(1), 200)))[0]
            for freq in freqs:
                with self.subTest(tz=tz, freq=str(freq)):
                    try:
                        want = told(whole.stats, freq=freq)
                    except Exception:  # noqa: BLE001 - pandas doesn't take it
                        continue
                    try:
                        got = told(res.stats, freq=freq)
                    except ValueError as e:
                        self.assertIn("reads the equity of every bar", str(e))
                        refused += 1
                        continue
                    read += 1
                    self.assertEqual(repr(got), repr(want))
                    exact(self, res.period_equity(freq), base.resampled(whole.equity, freq, "last"), "period equity")
        for tz, start in (("Asia/Tokyo", "2024-02-27"), ("America/New_York", "2024-06-01 09:00")):  # none change here
            df = bars(pd.date_range(start, periods=900, freq="83min", tz=tz))
            res = told(swing.backtest, weir.chunks(cut(df, random.Random(1), 200)))[0]
            self.assertEqual(repr(told(res.stats, freq="24h")), repr(told(told(swing.backtest, df)[0].stats, freq="24h")))
        self.assertGreater(read, 100)
        self.assertGreater(refused, 20)


class Sources(unittest.TestCase):
    def setUp(self):
        self.df = bars(pd.date_range("2024-01-01", periods=100, freq="1D", name="t"))
        self.parts = [self.df[:30], self.df[30:60], self.df[60:]]

    def object(self, iterate):
        return weir.chunks(type("Source", (), {"__iter__": lambda _: iterate()})())

    def test_an_object_that_keeps_its_iterator(self):
        for prog in (drift, swing):
            kept = iter(self.parts)
            source = self.object(lambda: kept)
            self.assertFalse(source._again)
        source = weir.chunks(iter(self.parts))
        exact(self, drift.backtest(source, keep=True).outputs, drift.backtest(self.df), "outputs")
        with self.assertRaisesRegex(ValueError, "an iterator can be read only once"):
            kept = iter(self.parts)
            swing.backtest(self.object(lambda: kept))

    def test_iterators_that_share_one_generator(self):
        """They are different objects, but the second goes on where the first stopped. A run that reads once takes
        every chunk; one that reads twice is refused."""
        undated = self.df.reset_index(drop=True)
        alike = pd.DataFrame({"close": [np.nan, 1.0, 2.0] * 4})
        for df, size in ((undated, 30), (undated, 100), (self.df, 40), (alike, 3)):
            for wrap in (lambda kept: (x for x in kept), lambda kept: (yield from kept)):
                kept = iter([df[i:i + size] for i in range(0, len(df), size)])
                exact(self, drift.backtest(self.object(lambda: wrap(kept)), keep=True).outputs, drift.backtest(df), "all")
        for df in (self.df, bars(pd.MultiIndex.from_product([self.df.index, ["a", "b"]]))):
            for size in (30, 40, 1000):
                for prog in (swing, hold) if df is self.df else (drift, swing, hold):
                    kept = iter([df[i:i + size] for i in range(0, len(df), size)])
                    with self.assertRaisesRegex(ValueError, "gave other rows"):
                        told(prog.backtest, self.object(lambda: (x for x in kept)))

    def test_rows_that_change_between_two_readings(self):
        panel = bars(pd.MultiIndex.from_product([self.df.index, ["a", "b"]]))
        for df, other in ((self.df, self.df.shift(1, freq="1h")), (panel, panel.rename({"b": "c"}, level=1)),
                          (panel, panel.iloc[:-1])):
            count = [0]

            def read():
                count[0] += 1
                return iter([df] if count[0] <= 3 else [other])
            source = self.object(read)
            count[0] = 2
            with self.assertRaisesRegex(ValueError, "gave other rows"):
                told(swing.backtest, source)

    @unittest.skipUnless(pa is not None, "needs pyarrow")
    def test_partitioned_folders(self):
        """Their columns are those of ``pd.read_parquet``."""
        @weir.signal
        def by_day(close: Price, day: Ratio) -> Ratio:
            return close / close + day
        with tempfile.TemporaryDirectory() as d:
            for k, part in enumerate(self.parts):
                for name, value in (("day", k + 1), ("instrument", "ABC"[k])):
                    os.makedirs(f"{d}/{name}/{name}={value}")
                    part.to_parquet(f"{d}/{name}/{name}={value}/x.parquet")
            exact(self, by_day.backtest(weir.read_parquet(f"{d}/day", chunk_rows=7), keep=True).outputs,
                  by_day.backtest(pd.read_parquet(f"{d}/day")), "day")
            exact(self, by_day.backtest(weir.read_parquet(f"{d}/day", filters=[("day", ">", 1)]), keep=True).outputs,
                  by_day.backtest(pd.read_parquet(f"{d}/day", filters=[("day", ">", 1)])), "filtered")
            whole = told(swing.backtest, pd.read_parquet(f"{d}/instrument"))[1]
            self.assertTrue(any(w.startswith("W0939") for w in whole))
            self.assertEqual(told(swing.backtest, weir.read_parquet(f"{d}/instrument"))[1], whole)

    @unittest.skipUnless(pa is not None, "needs pyarrow")
    def test_what_is_kept_beside_the_data_is_not_data(self):
        """Hidden files and folders, as for pyarrow, and what Weir keeps in a folder such as ``a.parquet.weir``."""
        with tempfile.TemporaryDirectory() as d:
            for k, part in enumerate(self.parts):
                os.makedirs(f"{d}/day={k}")
                part.to_parquet(f"{d}/day={k}/x.parquet")
                os.makedirs(f"{d}/day={k}/x.parquet.weir/runs")
                for name in ("x.parquet.weir/ledger.jsonl", "x.parquet.weir/runs/1.json", "x.parquet.weir/n.parquet"):
                    with open(f"{d}/day={k}/{name}", "w") as f:
                        f.write("{}")
            for folder in (".weir", "_tmp"):
                os.makedirs(f"{d}/{folder}")
                with open(f"{d}/{folder}/ledger.json", "w") as f:
                    f.write("{}")
            with open(f"{d}/_SUCCESS", "w"), open(f"{d}/.crc", "w"):
                pass
            for path in (d, d + "/"):
                source = weir.read_parquet(path)
                self.assertEqual(source.num_rows, len(self.df))
                self.assertIn("day", source.schema.names)
                exact(self, drift.backtest(source, keep=True).outputs, drift.backtest(self.df), "folder")
            hidden = os.path.join(d, ".cache")  # the folder that is asked for may be hidden itself
            os.makedirs(hidden)
            self.df.to_parquet(os.path.join(hidden, "x.parquet"))
            self.assertEqual(weir.read_parquet(hidden).num_rows, len(self.df))
            os.makedirs(os.path.join(d, "none", "a.weir"))
            with self.assertRaisesRegex(FileNotFoundError, "no Parquet file in"):
                weir.read_parquet(os.path.join(d, "none"))

    @unittest.skipUnless(pa is not None, "needs pyarrow")
    def test_dates_in_a_column_are_named_with_their_zone(self):
        """In the texts about bad bars, whether the file has an index or not."""
        @weir.strategy(size=weir.units(1))
        def timed(t: Time, open: Price, high: Price, low: Price, close: Price, volume: weir.Volume) -> weir.Orders:
            return weir.Orders(entry=weir.where(close > weir.rolling_mean(close, 3), 1.0, -1.0))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "a.parquet")
            for zone in ("America/New_York", "UTC", None):
                at = pd.date_range("2024-03-08", periods=100, freq="1h", tz=zone)
                at = at[:41].append(at[40:-1])  # a repeated time
                df = bars(pd.RangeIndex(100)).assign(t=at, volume=0.0)
                df.loc[[12, 60], "high"], df.loc[[30, 70], "close"] = 1.0, -1.0
                for table in (df, df.set_axis(pd.date_range("2024", periods=100, freq="D"))):
                    table.to_parquet(path)
                    whole = told(timed.backtest, pd.read_parquet(path))[1]
                    codes = {"W0931", "W0933", "W0934"} | ({"W0930"} if table is df else set())  # else the index's
                    self.assertLessEqual(codes, {w[:5] for w in whole})
                    self.assertEqual(any("-05:00" in w for w in whole), zone == "America/New_York" and table is df)
                    for source in (weir.read_parquet(path, chunk_rows=7),
                                   weir.chunks(weir.read_parquet(path, chunk_rows=7))):
                        self.assertEqual(told(timed.backtest, source)[1], whole)

    def test_what_a_result_in_chunks_does_not_have(self):
        panel = bars(pd.MultiIndex.from_product([self.df.index, ["a", "b"]]))
        for prog, df in ((swing, self.df), (swing, panel), (hold, self.df), (hold, panel)):
            whole = told(prog.backtest, df)[0]
            for keep in (False, True):
                res = told(prog.backtest, weir.chunks([df[:40], df[40:]]), keep=keep)[0]
                names = {n for n in dir(whole) if not n.startswith("_")} - set(dir(res))
                self.assertLessEqual({"bars", "equity", "by_year"}, names)
                for name in names - {"strategy", "portfolio", "sleeve"}:
                    with self.assertRaisesRegex(AttributeError, f"read in chunks has no `{name}`: ") as e:
                        getattr(res, name)
                    held = name in ("bars", "equity", "cash", "weights")
                    self.assertEqual("on the whole data" in str(e.exception), not held)
                    self.assertEqual("keep=True" in str(e.exception), held and not keep)
                if not keep:
                    self.assertTrue(str(self.error(res, "bars")).endswith(
                        "it is `outputs`, which `backtest(source, keep=True)` keeps in memory, or the file that `out=` writes"))
                if keep:
                    column = "account_equity" if prog is swing and df is panel else "equity"
                    self.assertIn(f"the column `{column}` of `outputs`", str(self.error(res, "equity")))
                    self.assertIn(column, res.outputs)
                self.assertFalse(hasattr(res, "nonsense"))
                self.assertEqual(str(self.error(res, "nonsense")), "'ChunkedResult' object has no attribute 'nonsense'")
        self.assertIn("no attribute 'bars'", str(self.error(drift.backtest(weir.chunks([self.df])), "bars")))
        import copy
        self.assertEqual(copy.copy(res).rows, res.rows)

    def error(self, res, name):
        with self.assertRaises(AttributeError) as e:
            getattr(res, name)
        return e.exception

    @unittest.skipUnless(pa is not None, "needs pyarrow")
    def test_where_the_outputs_go(self):
        with tempfile.TemporaryDirectory() as d:
            path, other = os.path.join(d, "a.parquet"), os.path.join(d, "b.parquet")
            self.df.to_parquet(path)
            os.symlink(path, os.path.join(d, "link.parquet")) if hasattr(os, "symlink") and os.name != "nt" else None
            before = open(path, "rb").read()
            for out in [path] + [os.path.join(d, x) for x in os.listdir(d) if x == "link.parquet"]:
                for source in (path, d + os.sep, [path]):
                    for read in (weir.read_parquet(source), weir.chunks(weir.read_parquet(source))):
                        with self.assertRaisesRegex(ValueError, "would replace the data"):
                            drift.backtest(read, out=out)
            self.assertEqual(open(path, "rb").read(), before)
            with self.assertRaisesRegex(IsADirectoryError, "names a folder"):
                drift.backtest(weir.read_parquet(path), out=d)
            with self.assertRaisesRegex(FileNotFoundError, "a folder that doesn't exist"):
                drift.backtest(weir.read_parquet(path), out=os.path.join(d, "no", "b.parquet"))
            for _ in range(2):  # one that is there is replaced
                exact(self, pd.read_parquet(drift.backtest(weir.read_parquet(path), out=other).out)["drift"],
                      drift.backtest(self.df), "out")
            with self.assertRaisesRegex(ValueError, "no row of the data matches filters="):
                swing.backtest(weir.read_parquet(path, filters=[("close", ">", 1e9)]))

    @unittest.skipUnless(pa is not None, "needs pyarrow")
    def test_a_folder_is_what_it_was_when_the_source_was_made(self):
        with tempfile.TemporaryDirectory() as d:
            data = os.path.join(d, "data")
            os.makedirs(os.path.join(data, "sub"))
            self.df[:50].to_parquet(os.path.join(data, "a.parquet"))
            self.df[50:].to_parquet(os.path.join(data, "b.parquet"))
            source = weir.read_parquet(data)
            for out in (os.path.join(data, "run.parquet"), os.path.join(data, "sub", "run.parquet"),
                        os.path.join(d, "data", "..", "data", "run.parquet")):
                with self.assertRaisesRegex(ValueError, "is in the folder the backtest reads"):
                    drift.backtest(source, out=out)
            drift.backtest(source, out=os.path.join(d, "data.parquet"))  # beside it
            self.df[:50].to_parquet(os.path.join(data, "c.parquet"))
            exact(self, drift.backtest(source, keep=True).outputs, drift.backtest(self.df), "the same files")

    def test_a_whole_table_takes_neither_out_nor_keep(self):
        @weir.signal
        def own(close: Price, keep: Ratio) -> Ratio:
            return keep
        for prog in (drift, swing, hold):
            for cols in ({"out": "x.parquet"}, {"keep": True}):
                with self.assertRaisesRegex(TypeError, "for data read in chunks"):
                    prog.backtest(self.df, **cols)
        self.assertEqual(own.backtest(self.df, keep=np.ones(100)).sum(), 100.0)  # an input of that name

    def test_what_needs_the_whole_table_says_so(self):
        with self.assertRaisesRegex(TypeError, "a sweep needs the whole table"):
            weir.sweep(lambda n: swing, weir.chunks(self.parts), grid={"n": [1]})
        with self.assertRaisesRegex(TypeError, "needs the whole table"):
            weir.check_data(weir.chunks(self.parts))


class Kept(unittest.TestCase):
    """Nothing that can come on every bar is kept but what the result shows of it."""

    def rows(self, prog, df):
        seen = []
        real = weir.chunked._Kept.done
        with mock.patch.object(weir.chunked._Kept, "done", lambda k: seen.append(len(real(k).row)) or k):
            compare(self, prog, df, random.Random(1), most=50, freqs=("B",))
        return seen[0]

    def test_rows(self):
        n = 2000
        df = bars(pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC"))

        @weir.portfolio(max_gross=0.1)
        def every(open: Price, close: Price) -> weir.Weights:  # over the cap and clipped on every bar, nothing traded
            return weir.Weights(weir.where(close > 0.0, -5.0, 0.0))

        @weir.strategy(size=weir.units(100), capacity=weir.Capacity(0.1))
        def dry(open: Price, high: Price, low: Price, close: Price, volume: weir.Volume) -> weir.Orders:
            return weir.Orders(entry=1.0, exit=weir.cumsum(close / close) > 20.0)

        @weir.strategy(bar="1min", account_rules=rules.AccountRules(calendar="24/7", max_trades_per_day=1))
        def refused(open: Price, high: Price, low: Price, close: Price) -> weir.Orders:
            n = weir.cumsum(close / close)
            return weir.Orders(entry=weir.where(n % 2.0 == 1.0, 1.0, 0.0), exit=n % 2.0 == 0.0)
        volume = np.where(np.arange(n) < 10, 1e5, 0.0)
        for prog, data in ((every, df), (dry, df.assign(volume=volume)), (refused, df)):
            with self.subTest(prog.name):
                self.assertLess(self.rows(prog, data), 250)  # two or three of each of about 80 chunks


if __name__ == "__main__":
    unittest.main()
