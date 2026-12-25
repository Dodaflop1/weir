"""A column name that the data has twice, and a column that isn't one: refused where the program reads it, naming it,
by the same error on both engines and at every way in. (The Rust engine read the first half of the two columns'
interleaved values, silently.) A repeated column that the program doesn't read stays harmless."""

import datetime as dt
import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import (Category, Events, Orders, Price, Ratio, Time, Volume, WeirWarning, Weights,  # noqa: E402
                  adjusted, cs_rank, ema, lag, portfolio, rolling_mean, signal, strategy, sweep, units)

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
N = 60


@signal
def average(close: Price) -> Price:
    return rolling_mean(close, 3)


@signal
def ranked(close: Price):
    return cs_rank(close)


@signal
def timed(t: Time, close: Price) -> Price:
    return ema(close, halflife="5min")


@signal
def grouped(sector: Category, close: Price):
    return {"tech": sector == 1, "last": lag(close)}


@strategy(size=units(1))
def crossing(open: Price, high: Price, low: Price, close: Price, volume: Volume):
    up = close > rolling_mean(close, 5)
    return Orders(entry=up & (volume > 0), exit=~up)


@strategy(size=units(1), sleeves=2)
def sleeves(open: Price, high: Price, low: Price, close: Price, volume: Volume):
    up = close > rolling_mean(close, 5)
    return Orders(entry=up & (volume > 0), exit=~up)


@portfolio
def halves(open: Price, close: Price, volume: Volume):
    return Weights(weir.where(volume > 0, 0.5, 0.0), rebalance=close > 0)


def bars(seed=0, start="2024-01-02") -> pd.DataFrame:
    g = np.random.default_rng(seed)
    c = 100 + np.cumsum(g.normal(size=N))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + 1, "low": np.minimum(o, c) - 1, "close": c,
                         "volume": g.integers(1, 99, N).astype(float)}, index=pd.date_range(start, periods=N))


def panel() -> pd.DataFrame:
    return pd.concat({"A": bars(0), "B": bars(1)}, names=["instrument"]).swaplevel().sort_index()


def doubled(df, name) -> pd.DataFrame:
    """The frame with a second copy of one column, as `pd.concat([df, other], axis=1)` makes."""
    return pd.concat([df, df[[name]]], axis=1)


def quiet(f, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        return f(*args, **kwargs)


class Repeated(unittest.TestCase):
    def refused(self, name, f, *args, **kwargs):
        with self.assertRaisesRegex(ValueError, f"^the data has 2 columns named `{name}`"):
            quiet(f, *args, **kwargs)

    def test_signals(self):
        for engine in ENGINES:
            self.refused("close", average.backtest, doubled(bars(), "close"), engine=engine)
            self.refused("close", average.live(engine=engine).warmup, doubled(bars(), "close"))
            self.refused("close", ranked.backtest, doubled(panel(), "close"), engine=engine)

    def test_a_second_column_with_other_values(self):
        df = pd.concat([bars(0), bars(1)], axis=1)
        for engine in ENGINES:
            self.refused("close", average.backtest, df, engine=engine)

    def test_times_and_categories(self):
        df = bars().rename_axis("t").reset_index().assign(sector=1)
        for engine in ENGINES:
            self.refused("t", timed.backtest, doubled(df, "t"), engine=engine)
            self.refused("sector", grouped.backtest, doubled(df, "sector"), engine=engine)

    def test_strategies_sleeves_and_portfolios(self):
        for engine in ENGINES:
            for name in ("open", "high", "low", "close", "volume"):
                self.refused(name, crossing.backtest, doubled(bars(), name), engine=engine)
                self.refused(name, sleeves.backtest, doubled(panel(), name), engine=engine)
            self.refused("volume", crossing.live(engine=engine).warmup, doubled(bars(), "volume"))
            for name in ("open", "close", "volume"):
                self.refused(name, halves.backtest, doubled(panel(), name), engine=engine)
            self.refused("volume", halves.live(universe=["A", "B"], engine=engine).warmup, doubled(panel(), "volume"))
            self.refused("volume", sleeves.live(universe=["A", "B"], engine=engine).warmup,
                         doubled(panel(), "volume"))

    def test_a_sweep_and_the_data_check(self):
        def make(n):
            @strategy(size=units(1))
            def s(open: Price, high: Price, low: Price, close: Price):
                up = close > rolling_mean(close, n)
                return Orders(entry=up, exit=~up)
            return s

        for name in ("open", "close"):
            self.refused(name, sweep, make, doubled(bars(), name), grid={"n": [2, 3]}, workers=1, errors="raise")
            self.refused(name, weir.check_data, doubled(bars(), name))

    def test_a_refused_warmup_leaves_a_live_panel_as_it_was(self):
        for engine in ENGINES:
            live = sleeves.live(universe=["A", "B"], engine=engine)
            self.refused("close", live.warmup, doubled(panel(), "close"))
            pd.testing.assert_frame_equal(quiet(live.warmup, panel()).bars,
                                          quiet(sleeves.backtest, panel(), engine=engine).bars)

    def test_a_repeated_column_that_is_not_read_is_harmless(self):
        for engine in ENGINES:
            want = average.backtest(bars(), engine=engine)
            for name in ("volume", "open"):
                pd.testing.assert_series_equal(average.backtest(doubled(bars(), name), engine=engine), want)
            extra = doubled(panel().assign(note=1.0), "note")
            pd.testing.assert_frame_equal(quiet(sleeves.backtest, extra, engine=engine).bars,
                                          quiet(sleeves.backtest, panel(), engine=engine).bars)
            live = sleeves.live(universe=["A", "B"], engine=engine)
            pd.testing.assert_frame_equal(quiet(live.warmup, extra).bars, quiet(live.signal.backtest, panel()).bars)

    def test_a_keyword_column_replaces_both(self):
        df = bars()
        for engine in ENGINES:
            got = average.backtest(doubled(df, "close"), close=df["close"].to_numpy(), engine=engine)
            np.testing.assert_array_equal(got, average.backtest(df, engine=engine))

    def test_arrow(self):
        try:
            import pyarrow as pa
        except ImportError:
            self.skipTest("pyarrow isn't installed")
        df = bars()
        columns = [pa.array(df[c]) for c in ("close", "volume", "close")]
        table = pa.Table.from_arrays(columns, names=["close", "volume", "close"])
        other = pa.Table.from_arrays(columns, names=["volume", "close", "volume"])  # `volume` isn't read
        want = average.backtest(close=df["volume"].to_numpy())
        for engine in ENGINES:
            self.refused("close", average.backtest, table, engine=engine)
            self.refused("close", average.backtest, table.to_batches()[0], engine=engine)
            np.testing.assert_array_equal(average.backtest(other, engine=engine), want)


class NotOneColumn(unittest.TestCase):
    def test_a_table_with_one_column_is_that_column(self):
        """n rows by 1: right on the Rust engine before, and an error on the Python engine."""
        df = bars()
        tall = {c: df[c].to_numpy().reshape(-1, 1) for c in df}
        t = np.asarray(df.index).reshape(-1, 1)
        for engine in ENGINES:
            want = average.backtest(df, engine=engine).to_numpy()
            fortran = np.asfortranarray(np.c_[df["close"], df["open"]])[:, :1]  # its memory isn't in one piece
            for close in (tall["close"], fortran, tall["close"][::-1][::-1]):
                np.testing.assert_array_equal(average.backtest(close=close, engine=engine), want)
                np.testing.assert_array_equal(average.live(engine=engine).warmup(close=close), want)
            np.testing.assert_array_equal(timed.backtest(t=t, close=tall["close"], engine=engine),
                                          timed.backtest(t=df.index, close=df["close"], engine=engine))
            got = grouped.backtest(sector=np.ones((N, 1)), close=tall["close"], engine=engine)
            self.assertTrue((got["tech"] == 1).all())
            np.testing.assert_array_equal(quiet(crossing.backtest, tall, engine=engine).bars.to_numpy(),
                                          quiet(crossing.backtest, df.reset_index(drop=True), engine=engine)
                                          .bars.to_numpy())

    def test_arrays_with_several_columns(self):
        close = bars()["close"].to_numpy()
        for engine in ENGINES:
            for bad in (np.c_[close, close], close.reshape(1, -1), close.reshape(-1, 1, 1)):
                message = rf"^input `close` must be a single column, found an array of shape \({bad.shape[0]}, "
                with self.assertRaisesRegex(ValueError, message):
                    average.backtest(close=bad, engine=engine)
                with self.assertRaisesRegex(ValueError, message):
                    average.backtest({"close": bad}, engine=engine)
                with self.assertRaisesRegex(ValueError, message):
                    average.live(engine=engine).warmup(close=bad)
            t = np.arange(2 * N).reshape(N, 2)
            with self.assertRaisesRegex(ValueError, "^input `t` must be a single column"):
                timed.backtest(t=t, close=close, engine=engine)

    def test_lists_and_whole_tables(self):
        """What only becomes an array when it is read: a list of rows, an Arrow table, a Polars frame."""
        df = bars()
        c, o = df["close"].to_numpy(), df["open"].to_numpy()
        t = np.asarray(df.index)
        ones, twos = [([[v] for v in c], "list")], [([[a, b] for a, b in zip(c, o)], "list")]
        try:
            import pyarrow as pa
            ones += [(pa.table({"close": c}), "arrow"), (pa.table({"close": c}).to_batches()[0], "arrow")]
            twos += [(pa.table({"close": c, "open": o}), "arrow"),
                     (pa.table({"close": c, "open": o}).to_batches()[0], "arrow")]
        except ImportError:
            pass
        try:
            import polars as pl
            ones.append((pl.DataFrame({"close": c}), "polars"))
            twos.append((pl.DataFrame({"close": c, "open": o}), "polars"))
        except ImportError:
            pass
        ones.append((df[["close"]], "pandas"))
        long = panel()
        for engine in ENGINES:
            want = average.backtest(close=c, engine=engine)
            trades = quiet(crossing.backtest, {k: df[k].to_numpy() for k in df}, engine=engine).bars.to_numpy()
            for one, kind in ones:
                with self.subTest(engine=engine, kind=kind):
                    if kind != "pandas":  # a keyword DataFrame is a wide panel's input
                        np.testing.assert_array_equal(np.asarray(average.backtest(close=one, engine=engine)), want)
                    np.testing.assert_array_equal(np.asarray(average.live(engine=engine).warmup(
                        {"close": one} if kind != "pandas" else {"close": one["close"]})), want)
                    if kind != "pandas":
                        got = quiet(crossing.backtest, {**{k: df[k].to_numpy() for k in df}, "close": one},
                                    engine=engine)
                        np.testing.assert_array_equal(got.bars.to_numpy(), trades)
            for two, kind in twos:
                message = "a single column, found" if kind == "list" else (
                    r"^`close` was given a table of 2 columns \(close, open\): give it one column")
                with self.subTest(engine=engine, kind=kind):
                    for f in (lambda: average.backtest(close=two, engine=engine),
                              lambda: average.backtest({"close": two}, engine=engine),
                              lambda: average.live(engine=engine).warmup(close=two),
                              lambda: quiet(crossing.backtest, {**{k: df[k] for k in df}, "close": two},
                                            engine=engine)):
                        with self.assertRaisesRegex(ValueError, message):
                            f()
            pairs = [[a, b] for a, b in zip(long["close"], long["open"])]
            with self.assertRaisesRegex(ValueError, "`close` must be a single column"):
                average.backtest(long[["open"]], close=pairs, engine=engine)
            with self.assertRaisesRegex(ValueError, r"^`close` was given a table of 2 columns \(close, open\)"):
                average.backtest(long[["volume"]], close=long[["close", "open"]], engine=engine)
            with self.assertRaisesRegex(ValueError, "`t` must be a single column"):
                timed.backtest(t=[[a, a] for a in t], close=c, engine=engine)
            with self.assertRaisesRegex(ValueError, "`sector` must be a single column"):
                grouped.backtest(sector=[["a", "b"]] * N, close=c, engine=engine)
            try:
                import polars as pl
            except ImportError:
                continue
            for name, f in (("t", lambda two: timed.backtest(t=two, close=c, engine=engine)),
                            ("sector", lambda two: grouped.backtest(sector=two, close=c, engine=engine))):
                value = t if name == "t" else np.ones(N, dtype=int)
                with self.assertRaisesRegex(ValueError, f"^`{name}` was given a table of 2 columns"):
                    f(pl.DataFrame({name: value, "other": value}))
                np.testing.assert_array_equal(np.asarray(f(pl.DataFrame({name: value}))), np.asarray(f(value)))


@signal
def latest(t: Time, ev: Events(v=Ratio, kind=Category, bar="1D")) -> Ratio:
    return weir.where(ev.kind == 0, ev.v, ev.v * 2.0)


@signal
def dated(t: Time, ev: Events(v=Ratio, bar="1D", dates="end", tz="UTC")) -> Ratio:
    return ev.v


@signal
def by_lane(t: Time, ev: Events(v=Ratio, bar="1D")) -> Ratio:
    return ev.v


@signal
def smooth(t: Time, close: Price) -> Ratio:
    a = adjusted(close)
    return a / lag(a, 1)


class EventAndActionTables(unittest.TestCase):
    def refused(self, name, table, f):
        with self.assertRaisesRegex(ValueError, f"^{table} has 2 columns named `{name}`"):
            quiet(f)

    def test_events(self):
        when = pd.to_datetime(["2024-01-05 10:00", "2024-01-20 10:00"])
        ev = pd.DataFrame({"known_at": when, "v": [1.0, 2.0], "kind": [0, 1], "note": ["x", "y"]})
        day = ev.assign(known_at=when.normalize())
        lanes = ev.assign(instrument=["A", "B"])
        for engine in ENGINES:
            want = latest.backtest(bars(), ev=ev, engine=engine)
            for name in ("known_at", "v", "kind"):
                self.refused(name, "the table of `ev`", lambda: latest.backtest(bars(), ev=doubled(ev, name),
                                                                               engine=engine))
                self.refused(name, "the table of `ev`",
                             lambda: latest.live(engine=engine).warmup(bars(), ev=doubled(ev, name)))
            pd.testing.assert_series_equal(latest.backtest(bars(), ev=doubled(ev, "note"), engine=engine), want)
            tall = {"known_at": when, "v": np.array([[1.0], [2.0]]), "kind": np.array([[0], [1]])}
            pd.testing.assert_series_equal(latest.backtest(bars(), ev=tall, engine=engine), want)
            with self.assertRaisesRegex(ValueError, "`v` must be a single column"):
                latest.backtest(bars(), ev={**tall, "v": [[1.0, 2.0], [3.0, 4.0]]}, engine=engine)
            self.refused("known_at", "the table of `ev`",
                         lambda: dated.backtest(bars(), ev=doubled(day, "known_at"), engine=engine))
            self.refused("instrument", "the table of `ev`",
                         lambda: by_lane.backtest(panel(), ev=doubled(lanes, "instrument"), engine=engine))

    def test_actions(self):
        raw = pd.DataFrame({"effective": pd.to_datetime(["2024-01-10", "2024-01-30"]), "kind": ["split", "split"],
                            "value": [2.0, 3.0], "note": ["x", "y"]})
        form = weir.actions.events(raw.drop(columns="note"))
        for engine in ENGINES:
            want = smooth.backtest(bars(), actions=raw, engine=engine)
            for name in ("effective", "kind", "value"):
                self.refused(name, "the actions table",
                             lambda: smooth.backtest(bars(), actions=doubled(raw, name), engine=engine))
            for name in ("known_at", "effective", "split"):
                self.refused(name, "the (actions table|table of `actions`)",
                             lambda: smooth.backtest(bars(), actions=doubled(form, name), engine=engine))
            lanes = raw.assign(instrument=["A", "B"])
            self.refused("instrument", "the actions table",
                         lambda: smooth.backtest(panel(), actions=doubled(lanes, "instrument"), engine=engine))
            pd.testing.assert_series_equal(smooth.backtest(bars(), actions=doubled(raw, "note"), engine=engine), want)

    def test_every_column_an_actions_table_is_read_by(self):
        """Each is refused when it is there twice, by its name, whatever library the table is from; and the dates are
        still read by their own type: one timestamp for the whole column, or a date among times."""
        try:
            import pyarrow as pa
        except ImportError:
            pa = None
        day, at = dt.date(2024, 1, 10), dt.datetime(2024, 1, 8, 9, 30)
        table = pd.DataFrame({"effective": [day, day], "kind": ["split", "dividend"], "value": [2.0, 0.5],
                              "announced": [day, at], "instrument": ["A", "B"], "method": ["ratio", "ratio"]})
        made = [doubled]
        if pa is not None:
            text = table.assign(effective="2024-01-10", announced="2024-01-08")
            made.append(lambda _, name: pa.table([pa.array(text[c].tolist()) for c in (*text, name)],
                                                 names=[*text, name]))
        for form in made:
            for name in table:
                self.refused(name, "the actions table", lambda: weir.actions.events(form(table, name), tz="UTC"))
        got = weir.actions.events(doubled(table.assign(note="x"), "note"), tz="UTC")
        ends = [pd.Timestamp("2024-01-11"), pd.Timestamp(at)]  # a date is the end of its day, a time itself
        self.assertEqual(got["known_at"].tolist(), [int(t.timestamp()) * 10 ** 6 for t in ends])
        once = {"effective": pd.Timestamp("2024-01-10", tz="UTC"), "kind": ["split", "dividend"], "value": [2.0, 0.5]}
        got = weir.actions.events(once, tz="UTC")
        self.assertEqual(got["effective"].tolist(), [pd.Timestamp("2024-01-10").timestamp() * 1e6] * 2)

    def test_arrow_tables(self):
        try:
            import pyarrow as pa
        except ImportError:
            self.skipTest("pyarrow isn't installed")

        def twice(cols, name):
            names = list(cols) + [name]
            return pa.Table.from_arrays([pa.array(cols[n]) for n in names], names=names)
        when = pd.to_datetime(["2024-01-05 10:00", "2024-01-20 10:00"])
        ev = {"known_at": when, "v": [1.0, 2.0], "kind": [0, 1], "note": ["x", "y"]}
        for name in ("known_at", "v", "kind"):
            self.refused(name, "the table of `ev`", lambda: latest.backtest(bars(), ev=twice(ev, name)))
        pd.testing.assert_series_equal(latest.backtest(bars(), ev=twice(ev, "note")),
                                       latest.backtest(bars(), ev=pd.DataFrame(ev)))
        raw = {"effective": when, "kind": ["split", "split"], "value": [2.0, 3.0]}
        self.refused("value", "the actions table", lambda: smooth.backtest(bars(), actions=twice(raw, "value")))


@strategy(size=units(10), sleeves=2, splits=True)
def split_sleeves(open: Price, high: Price, low: Price, close: Price):
    return Orders(entry=close > 0 * close)


@portfolio(splits=True)
def split_halves(open: Price, close: Price):
    return Weights(weir.where(close > 0, 0.5, 0.0), rebalance=close > 0)


class SplitsPerInstrument(unittest.TestCase):
    """An actions table already in the event form, for a panel whose broker splits and that adjusts nothing."""

    def setUp(self):
        raw = pd.DataFrame({"effective": pd.to_datetime(["2024-01-20 14:30", "2024-02-10 14:30"], utc=True),
                            "kind": "split", "value": [2.0, 3.0], "instrument": ["A", "B"]})
        self.form = weir.actions.events(raw)
        self.form["known_at"] = pd.to_datetime(self.form["known_at"], unit="us", utc=True).dt.tz_convert("Asia/Tokyo")

    def runs(self, table, engine):
        for prog in (split_sleeves, split_halves):
            yield quiet(prog.backtest, panel(), actions=table, engine=engine).equity
            yield quiet(prog.live(universe=["A", "B"], engine=engine).warmup, panel(), actions=table).equity

    def same(self, table):
        for engine in ENGINES:
            for got, want in zip(self.runs(table, engine), self.runs(self.form, engine), strict=True):
                pd.testing.assert_series_equal(got, want)
        pd.testing.assert_series_equal(weir.actions.split_column(panel(), table),
                                       weir.actions.split_column(panel(), self.form))

    def test_each_instrument_gets_its_own(self):
        q = weir.actions.split_column(panel(), self.form)
        self.assertEqual([q.xs(n, level=1).prod() for n in "AB"], [2.0, 3.0])

    def test_arrow(self):
        try:
            import pyarrow as pa
        except ImportError:
            self.skipTest("pyarrow isn't installed")
        table = pa.Table.from_pandas(self.form, preserve_index=False)
        self.same(table)
        self.same(table.to_batches()[0])
        back = weir.actions.events(table)
        self.assertEqual(back["known_at"].tolist(), self.form["known_at"].tolist())  # with their zone
        self.assertEqual(str(back["known_at"].dt.tz), "Asia/Tokyo")
        note = table.append_column("note", pa.array(["x", "y"])).append_column("note", pa.array(["x", "y"]))
        self.same(note)  # nothing reads it
        with self.assertRaisesRegex(ValueError, "^the actions table has 2 columns named `instrument`"):
            split_sleeves.backtest(panel(), actions=table.append_column("instrument", table["instrument"]))

    def test_polars_and_a_dict(self):
        self.same({c: self.form[c].tolist() for c in self.form})
        try:
            import polars as pl
        except ImportError:
            self.skipTest("polars isn't installed")
        self.same(pl.DataFrame({c: self.form[c].tolist() for c in self.form}))

    def test_a_repeated_column_is_named(self):
        for engine in ENGINES:
            for name in ("instrument", "split", "effective", "known_at"):
                for prog in (split_sleeves, split_halves):
                    for f in (lambda **kw: prog.backtest(panel(), engine=engine, **kw),
                              lambda **kw: prog.live(universe=["A", "B"], engine=engine).warmup(panel(), **kw)):
                        with self.assertRaisesRegex(ValueError, f"^the actions table has 2 columns named `{name}`"):
                            quiet(f, actions=doubled(self.form, name))
        with self.assertRaisesRegex(ValueError, "^the events table has 2 columns named `instrument`"):
            events = pd.DataFrame({"known_at": self.form["known_at"], "rate": 0.1, "mark": 1.0,
                                   "instrument": ["A", "B"]})
            weir.margin.funding_per_bar(doubled(events, "instrument"), panel(), bar="1D")


class Structs(unittest.TestCase):
    def test_a_polars_struct_is_several_columns(self):
        try:
            import polars as pl
        except ImportError:
            self.skipTest("polars isn't installed")
        df = bars()
        two = pl.DataFrame({"a": df["close"].to_numpy(), "b": df["open"].to_numpy()}).to_struct("s")
        for engine in ENGINES:
            for f in (lambda: average.backtest(close=two, engine=engine),
                      lambda: average.backtest(pl.DataFrame({"close": two}), engine=engine),
                      lambda: average.live(engine=engine).warmup(close=two)):
                with self.assertRaisesRegex(ValueError, "^input `close` must be a single column, found an array"):
                    f()


class Checks(unittest.TestCase):
    def test_check_data_names_a_repeated_volume_or_time(self):
        with self.assertRaisesRegex(ValueError, "^the data has 2 columns named `volume`"):
            weir.check_data(doubled(bars(), "volume"))
        timed_bars = bars().rename_axis("when").reset_index()
        with self.assertRaisesRegex(ValueError, "^the data has 2 columns named `when`"):
            weir.check_data(doubled(timed_bars, "when"), columns={"time": "when"})

    def test_a_backtest_that_does_not_read_the_volume_says_the_check_was_skipped(self):
        @strategy(size=units(1))
        def plain(open: Price, high: Price, low: Price, close: Price):
            up = close > rolling_mean(close, 5)
            return Orders(entry=up, exit=~up)
        for engine in ENGINES:
            want = quiet(plain.backtest, bars(), engine=engine).bars
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                got = plain.backtest(doubled(bars(), "volume"), engine=engine).bars
            pd.testing.assert_frame_equal(got, want)
            found = [str(x.message) for x in w if "W0934" in str(x.message)]
            self.assertEqual(len(found), 1)
            self.assertIn("not checked: the data has 2 columns named `volume`", found[0])
            extra = doubled(bars().assign(_delist=0.0), "_delist")
            pd.testing.assert_frame_equal(quiet(plain.backtest, extra, engine=engine).bars, want)


class FuturesChains(unittest.TestCase):
    def test_bars_contracts_and_open_interest(self):
        import weir.futures as wf
        chain_bars = pd.DataFrame({"t": pd.date_range("2024-01-02", periods=3, tz="UTC"), "contract": "NQH24",
                                   "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0, "note": 1})
        table = pd.DataFrame({"contract": ["NQH24"], "last_trade": pd.to_datetime(["2024-03-15"], utc=True)})
        oi = pd.DataFrame({"contract": ["NQH24"], "known_at": pd.to_datetime(["2024-01-02"], utc=True),
                           "open_interest": [5.0]})
        self.assertEqual(len(wf.Chain(doubled(chain_bars, "note"), table, open_interest=oi)), 3)
        for name in ("t", "contract", "close", "volume"):
            with self.assertRaisesRegex(ValueError, f"^the table of the chain's bars has 2 columns named `{name}`"):
                wf.Chain(doubled(chain_bars, name), table)
        for name in ("contract", "last_trade"):
            with self.assertRaisesRegex(ValueError, f"^the contract table has 2 columns named `{name}`"):
                wf.Chain(chain_bars, doubled(table, name))
        for name in ("contract", "known_at", "open_interest"):
            with self.assertRaisesRegex(ValueError, f"^the open-interest table has 2 columns named `{name}`"):
                wf.Chain(chain_bars, table, open_interest=doubled(oi, name))


if __name__ == "__main__":
    unittest.main()
