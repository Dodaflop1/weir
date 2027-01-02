"""Design 0032: ``backtest`` of a source read in chunks gives what the backtest of the whole frame gives, exactly:
the per-row outputs (``out=``, ``keep=True``), the trades, the statistics, the fills and the warnings, however the
rows are cut."""

import os
import random
import re
import sys
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import weir  # noqa: E402
from weir import Category, Price, Ratio, Time, chunked  # noqa: E402
from weir.relative import resampled  # noqa: E402

try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]


def told(fn, *args, **kwargs):
    """``(result, the warnings given, sorted)``; what the environment's packages say isn't Weir's."""
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    return out, sorted(str(w.message) for w in got
                       if re.match(r"W\d{4}|fixed-point", str(w.message)))


def cut(df, rng, most=None):
    """``df`` as a list of frames at random rows, an empty one among them now and then."""
    most = most or rng.choice([3, 40, 200])
    out, a = [], 0
    while a < len(df):
        b = min(len(df), a + rng.randrange(0 if out and rng.random() < 0.1 else 1, most + 1))
        out.append(df.iloc[a:b])
        a = b
    return out or [df]


def exact(test, got, want, what):
    """The same frame: values bit for bit, types, columns and index."""
    if isinstance(want, pd.Series):
        pd.testing.assert_series_equal(got, want, check_exact=True, check_freq=False, obj=what)
    else:
        pd.testing.assert_frame_equal(got, want, check_exact=True, check_freq=False, obj=what)


def plain(stats):
    return repr(stats)


def by_time(df):
    """A long panel in time order (a source in chunks isn't sorted), the instruments within a timestamp as they were."""
    return df.iloc[np.argsort(df.index.get_level_values(0), kind="stable")]


def compare(test, prog, df, rng, engine=None, *, freqs=("B", "D", "W", "MS"), most=None, keep=True, cols=None):
    """Every claim of ``ChunkedResult`` against the whole backtest of ``df``. Returns the whole one."""
    cols = cols or {}
    whole, said = told(prog.backtest, df, engine=engine, **cols)
    res, chunk_said = told(prog.backtest, weir.chunks(cut(df, rng, most)), engine=engine, keep=keep, **cols)
    test.assertEqual(chunk_said, said)
    test.assertEqual(res.rows, len(df))
    if isinstance(prog, (weir.Strategy, weir.Portfolio)):
        if keep:
            exact(test, res.outputs, whole.bars, "bars")
        exact(test, res.trades, whole.trades, "trades")
        test.assertEqual(res.capital, whole.capital)
        if hasattr(whole, "open_trade"):
            test.assertEqual(repr(res.open_trade), repr(whole.open_trade))
        else:
            test.assertEqual(repr(res.open_trades), repr(whole.open_trades))
        if isinstance(prog, weir.Portfolio):
            exact(test, res.fills, whole.fills, "fills")
            exact(test, res.turnover, whole.turnover, "turnover")
            test.assertEqual(res.counts, whole.counts)
        dated = isinstance(whole.equity.index, pd.DatetimeIndex)
        for freq in (freqs if dated else ()) + ((None, "4h") if keep else ()):
            a, b = told(res.stats, freq=freq), told(whole.stats, freq=freq)
            test.assertEqual((plain(a[0]), a[1]), (plain(b[0]), b[1]), freq)
        if dated and len(df):
            bins = resampled(whole.equity, "B", "last")
            exact(test, res.period_equity(), bins, "period equity")
    elif keep:
        exact(test, res.outputs, whole, "outputs")
    return whole


class Strategies(unittest.TestCase):
    def test_random_strategies(self):
        from test_orders import ohlc, program_strategy, random_strategy
        rng, trades = random.Random(1), 0
        for seed in range(40):
            s = (random_strategy if seed % 2 else program_strategy)(seed)
            df = ohlc(500, seed, nan_rate=0.01 * (seed % 3))
            df.index = pd.date_range("2024-01-01", periods=len(df), freq=["1h", "37min", "1D"][seed % 3],
                                     tz=[None, "America/New_York"][seed % 2])
            with self.subTest(seed=seed):
                trades += len(compare(self, s, df, rng, ENGINES[seed % len(ENGINES)]).trades)
        self.assertGreater(trades, 200)

    def test_without_dates(self):
        from test_orders import ohlc, random_strategy
        s, df = random_strategy(3), ohlc(400, 3).reset_index(drop=True)
        compare(self, s, df, random.Random(0))
        res = s.backtest(weir.chunks([df]))
        with self.assertRaisesRegex(ValueError, "the bars have no dates"):
            res.stats()

    def corpus(self, cases, engines=ENGINES, **kw):
        rng, codes = random.Random(2), set()
        for k, (seed, s, df) in enumerate(cases):
            with self.subTest(seed=seed):
                _, said = told(s.backtest, df, engine=engines[k % len(engines)])
                codes |= {w[:5] for w in said}
                compare(self, s, df, rng, engines[k % len(engines)], freqs=("B",), **kw)
        return codes

    def test_two_exits(self):
        from test_two_exits import reversing_strategy
        from test_capacity import single_data
        self.corpus([(k, reversing_strategy(k, clock=False), single_data(k).assign(dn=0.0)) for k in range(12)])

    def test_capacity(self):
        from test_capacity import cap_strategy, single_data
        codes = self.corpus([(k, cap_strategy(k), single_data(k)) for k in range(20)])
        self.assertLessEqual({"W0912", "W0934"}, codes)

    def test_margin_and_financing(self):
        from test_margin import single_corpus
        codes = self.corpus([(sp["seed"], s, df) for sp, s, df, _ in single_corpus()[:24]])
        self.assertLessEqual({"W0914", "W0916"}, codes)

    def test_cost_series(self):
        from test_cost_series import single_corpus
        codes = self.corpus([(sp["seed"], s, df) for sp, s, df, _ in single_corpus()[:24]])
        self.assertLessEqual({"W0970", "W0971"}, codes)

    def test_trade_management(self):
        from test_trade_management import single_corpus
        self.corpus([(sp["seed"], s, df) for sp, s, df, _ in single_corpus()[:12]])

    def test_account_rules(self):
        from test_account_rules import corpus
        codes = self.corpus([(sp["seed"], s, df) for sp, s, df, _ in corpus()[:30]])
        self.assertLessEqual({"W0958", "W0959", "W0963"}, codes)

    def test_splits(self):
        from test_broker_splits import planted, random_case
        rng = random.Random(4)
        for seed in range(16):
            s, df, r = random_case(seed)
            whole = planted(df, int(r.integers(1, len(df))), 4.0)
            whole.index = pd.date_range("2024-01-01", periods=len(df), freq="7h")
            with self.subTest(seed=seed):
                compare(self, s, whole, rng, freqs=("B",))

    def test_splits_from_an_actions_table(self):
        """`actions=` is read whole, and an action between two chunks goes to the next row."""
        from test_broker_splits import random_case
        rng = random.Random(5)
        for seed in range(8):
            s, df, r = random_case(seed)
            df.index = pd.date_range("2024-01-01", periods=len(df), freq="1D")
            df = df[r.random(len(df)) > 0.3]
            days = pd.date_range("2023-12-30", periods=100, freq="1D")
            table = pd.DataFrame({"effective": days[np.sort(r.choice(100, 4, replace=False))],
                                  "kind": "split", "value": r.choice([2.0, 0.5, 3.0], 4)})
            table["announced"] = table["effective"]
            with self.subTest(seed=seed):
                compare(self, s, df, rng, freqs=("B",), most=4, cols={"actions": table})

    def test_a_ruined_account(self):
        @weir.strategy(size=weir.units(100), capital=1_000.0)
        def short(open: Price, high: Price, low: Price, close: Price) -> weir.Orders:
            return weir.Orders(entry=-1.0)
        for ruin in (3, 60, 118):
            px = np.r_[np.full(ruin, 20.0), np.full(120 - ruin, 45.0)]
            df = pd.DataFrame({c: px for c in ("open", "high", "low", "close")},
                              index=pd.date_range("2024-01-01", periods=120, freq="6h"))
            whole = compare(self, short, df, random.Random(ruin), most=9)
            with self.assertWarnsRegex(weir.WeirWarning, "W0910"):
                self.assertIsNotNone(whole.stats()["ruined"])

    def test_bad_bars_are_counted_once(self):
        from test_orders import random_strategy
        from test_orders import ohlc
        s, df = random_strategy(1), ohlc(300, 1)
        df.index = pd.date_range("2024-01-01", periods=300, freq="1h")
        df.iloc[[40, 41, 200], 1] = 1.0            # high below low, a close outside
        df.iloc[[90, 250], 3] = -1.0
        df = pd.concat([df.iloc[:100], df.iloc[99:]])  # a repeated timestamp
        df["volume"] = np.where(np.arange(len(df)) % 5 == 0, 0.0, 10.0)
        _, said = told(s.backtest, df)
        self.assertLessEqual({"W0930", "W0931", "W0933", "W0934"}, {w[:5] for w in said})
        for most in (1, 7, 100):
            compare(self, s, df, random.Random(most), most=most)


class Panels(unittest.TestCase):
    def test_random_strategies(self):
        import test_panel_strategies
        rng, trades = random.Random(6), 0
        for seed in range(30):
            case = test_panel_strategies.panel_case(seed)
            if case is None or not len(case[2]):
                continue
            with self.subTest(seed=seed):
                trades += len(compare(self, case[0], by_time(case[2]), rng, ENGINES[seed % len(ENGINES)]).trades)
        self.assertGreater(trades, 50)

    def test_random_portfolios(self):
        import test_portfolio
        rng, fills, absent = random.Random(7), 0, 0
        for seed in range(40):
            pf = test_portfolio.random_portfolio(seed)
            df = by_time(test_portfolio.random_panel(seed))
            if not len(df):
                continue
            with self.subTest(seed=seed):
                whole = compare(self, pf, df, rng, ENGINES[seed % len(ENGINES)])
                fills += len(whole.fills)
                absent += pf.absent == "last_close"
        self.assertGreater(fills, 200)
        self.assertGreater(absent, 2)

    def test_random_signals(self):
        import test_cross_section
        rng = random.Random(8)
        for seed in range(20):
            df = by_time(test_cross_section.program_panel(seed))
            if len(df):
                with self.subTest(seed=seed):
                    compare(self, test_cross_section.random_panel_signal(seed), df, rng)

    def corpus(self, cases):
        rng, codes = random.Random(9), set()
        for k, (seed, s, df) in enumerate(cases):
            with self.subTest(seed=seed):
                df = by_time(df)
                codes |= {w[:5] for w in told(s.backtest, df)[1]}
                compare(self, s, df, rng, ENGINES[k % len(ENGINES)], freqs=("B",))
        return codes

    def test_cost_series_margin_and_capacity(self):
        from test_capacity import cap_strategy, panel_data
        from test_cost_series import panel_corpus as costs
        from test_margin import panel_corpus as margin
        codes = self.corpus([(sp["seed"], s, df) for sp, s, df, _ in costs()[:8] + margin()[:8]])
        self.assertIn("W0970", codes)
        cases = [(k, panel_data(k)) for k in range(6)]
        self.corpus([(k, cap_strategy(k, sleeves=df.index.get_level_values(1).nunique()), df) for k, df in cases])

    def test_splits_with_lots(self):
        from test_broker_splits import pf_panel, pf_split, random_pf
        rng = random.Random(10)
        for seed in range(16):
            ticked = seed % 2 == 1
            df, r = pf_panel(800 + seed, ticked)
            df = pf_split(df, r, n=3, qs=(2.0, 3.0, 0.25, 1.0 / 3.0, 10.0))
            if ticked:
                df = weir.round_to_tick(df, {"open": 0.01, "close": 0.01})
            df.loc[r.random(len(df)) < 0.05, "open"] = np.nan  # no open: cash in lieu at the last mark
            pf = random_pf(seed, lots=seed % 3 != 2, tick=0.01 if ticked else None)
            with self.subTest(seed=seed):
                compare(self, pf, by_time(df), rng, freqs=("B",), most=9)

    def test_one_instruments_portfolio(self):
        import test_portfolio
        from test_orders import ohlc
        for seed in range(6):
            r = np.random.default_rng(seed)
            df = ohlc(300, seed)
            df.index = pd.date_range("2024-01-01", periods=300, freq="5h")
            df = df.assign(x=r.normal(0, 1, 300), flag=(r.random(300) < 0.3).astype(float), t=df.index)
            pf = test_portfolio.random_portfolio(seed)
            compare(self, pf, df, random.Random(seed))
            compare(self, pf, df.reset_index(drop=True), random.Random(seed))

    def listed_out_of_name_order(self):
        """Six instruments that all list at the first timestamp, its rows in reverse name order, and a pick among
        ties, which goes to the lower lane."""
        r = np.random.default_rng(0)
        times = pd.date_range("2024-01-01", periods=60, freq="1h")
        keys = [(t, n) for t in times for n in "FEDCBA"]
        df = pd.DataFrame({"x": r.integers(0, 3, len(keys)).astype(float)},
                          index=pd.MultiIndex.from_tuples(keys, names=["t", "instrument"]))

        @weir.signal
        def total(x: Ratio) -> Ratio:
            return weir.where(weir.cs_top(x, 2), 1.0, 0.0)
        return total, df

    def test_lanes_are_numbered_as_in_the_whole_panel(self):
        sig, df = self.listed_out_of_name_order()
        compare(self, sig, df, random.Random(0))

    def test_lanes_numbered_in_arrival_order_are_caught(self):
        """Design 0032, §4's planted bug."""
        sig, df = self.listed_out_of_name_order()
        real = chunked._pre_pass

        def arrival(source, prog):
            pre = real(source, prog)
            order = list(dict.fromkeys(df.index.get_level_values(1)))
            pre.last = pre.last[[pre.labels.index(n) for n in order]]
            pre.labels = order
            return pre
        with mock.patch.object(chunked, "_pre_pass", arrival):
            with self.assertRaises(AssertionError):
                compare(self, sig, df, random.Random(0))

    def test_a_bin_closed_at_a_chunks_end_is_caught(self):
        """Design 0032, §4's planted bug: a period closed at a chunk boundary instead of at the period's end."""
        from test_orders import ohlc, random_strategy
        s, df = random_strategy(1), ohlc(400, 1)
        df.index = pd.date_range("2024-01-01", periods=400, freq="1h")
        real = chunked._Equity.take

        def broken(self, index, equity):
            seen = self.__dict__.setdefault("closed", set())
            new = np.array([d not in seen for d in index.normalize()])
            seen.update(index.normalize())
            real(self, index[new], equity[new])
        with mock.patch.object(chunked._Equity, "take", broken):
            with self.assertRaises(AssertionError):
                compare(self, s, df, random.Random(0), most=30, keep=False)

    def test_delistings_and_the_panel_warnings(self):
        r = np.random.default_rng(3)
        times = pd.date_range("2018-01-01", periods=1000, freq="2D")

        @weir.strategy(sleeves=60, capital=60_000.0)
        def hold(open: Price, high: Price, low: Price, close: Price) -> weir.Orders:
            return weir.Orders(entry=1.0)

        @weir.signal
        def rank(close: Price) -> Ratio:
            return weir.cs_rank(close)
        for ends in (1000, 700):
            px = {f"N{j:02d}": pd.Series(r.normal(50, 1, 1000 if j else ends), index=times[:1000 if j else ends])
                  for j in range(60)}
            close = pd.concat(px, names=["instrument", "t"]).swaplevel().sort_index()
            df = pd.DataFrame({c: close for c in ("open", "high", "low", "close")})
            whole = compare(self, hold, df, random.Random(ends), most=9000, keep=False)
            self.assertEqual(len(whole.trades), int(ends < 1000))
        _, said = told(hold.backtest, df[df.index.get_level_values(1) != "N00"])
        self.assertEqual([w[:5] for w in said], ["W0901"])
        alone = df.groupby(level=1, group_keys=False).apply(lambda x: x.iloc[[int(x.name[1:])]])
        compare(self, rank, by_time(alone), random.Random(1))

    def test_categories_are_numbered_over_the_whole_history(self):
        @weir.signal
        def sector(x: Ratio, s: Category) -> Ratio:
            return weir.cs_demean(x, by=s)

        @weir.signal
        def coded(x: Ratio, s: Category) -> Ratio:  # takes codes alone: a label's number may not reach a result
            return weir.cs_demean(x, by=s) + weir.where(s == 1, 1.0, 0.0)
        r = np.random.default_rng(4)
        keys = [(t, n) for t in pd.date_range("2024-01-01", periods=40, freq="1h") for n in "abcd"]
        index = pd.MultiIndex.from_tuples(keys, names=["t", "instrument"])
        late = np.where(np.arange(160) < 80, r.choice(["tech", "oil"], 160), r.choice(["bank", "tech"], 160))
        for labels in (late, np.where(r.random(160) < 0.1, None, late), r.integers(0, 3, 160)):
            df = pd.DataFrame({"x": r.normal(0, 1, 160), "s": labels}, index=index)
            for prog in (sector, coded) if labels.dtype.kind == "i" else (sector,):
                compare(self, prog, df, random.Random(2))
                one = df.xs("a", level=1)
                compare(self, prog, one, random.Random(2))

    def test_a_timestamp_across_chunks(self):
        """The chunks of a source may split a timestamp: they are cut again, never the timestamp."""
        sig, df = self.listed_out_of_name_order()
        for size in (1, 4, 7, 25):
            parts = [df.iloc[a:a + size] for a in range(0, len(df), size)]
            res = sig.backtest(weir.chunks(parts), keep=True)
            exact(self, res.outputs, sig.backtest(df), size)


class Checks(unittest.TestCase):
    def setUp(self):
        @weir.signal
        def move(close: Price, t: Time) -> Ratio:
            return weir.rolling_sum(weir.pct_change(close), "3h", t=t)
        self.sig = move
        self.df = pd.DataFrame({"close": np.arange(1.0, 101.0)}, index=pd.date_range("2024-01-01", periods=100, freq="1h"))

    def test_order_from_one_chunk_to_the_next(self):
        a, b = self.df.iloc[:60], self.df.iloc[50:]
        with self.assertRaisesRegex(ValueError, "goes backwards at row 60 .*sort"):
            self.sig.backtest(weir.chunks([a, b]))
        with self.assertRaisesRegex(ValueError, "goes backwards at row 70 .*sort"):
            self.sig.backtest(weir.chunks([a, pd.concat([self.df.iloc[60:70], self.df.iloc[:5]])]))
        panel = pd.concat({"x": self.df}, names=["i", "t"]).swaplevel()
        with self.assertRaisesRegex(ValueError, "goes backwards at row 60 .*sort"):
            self.sig.backtest(weir.chunks([panel.iloc[:60], panel.iloc[50:]]))

    def test_a_repeated_pair_names_its_row(self):
        panel = pd.concat({"x": self.df}, names=["i", "t"]).swaplevel()
        twice = pd.concat([panel.iloc[:41], panel.iloc[40:]])
        with self.assertRaisesRegex(ValueError, r"duplicate .* 'x'\) at row 41"):
            self.sig.backtest(weir.chunks([twice.iloc[:41], twice.iloc[41:]]))

    def test_spacing_names_the_same_row(self):
        @weir.signal
        def daily(close: Price, t: Time) -> Price:
            day = weir.timeframe("1D", bar="1h")
            return day.last(close)
        times = self.df.index.to_series()
        times.iloc[70:] -= pd.Timedelta("30min")
        df = self.df.set_axis(pd.DatetimeIndex(times), axis=0)
        errors = []
        for data in (df, weir.chunks([df.iloc[:33], df.iloc[33:70], df.iloc[70:]])):
            with self.assertRaises(ValueError) as e:
                daily.backtest(data)
            errors.append(str(e.exception))
        self.assertEqual(*errors)
        self.assertIn("row 70", errors[0])
        ok = self.df
        compare(self, daily, ok, random.Random(0))
        off = ok.set_axis(ok.index + pd.Timedelta("20min"))
        self.assertIn("W0909", told(daily.backtest, off)[1][0])
        compare(self, daily, off, random.Random(0))

    def test_other_errors_say_where_the_chunk_starts(self):
        @weir.signal
        def grid(close: Price(tick="0.25")) -> Ratio:
            return weir.as_float(close) / 1.0 / weir.as_float(close)
        df = self.df.copy()
        df.iloc[77, 0] = 1.1
        with self.assertRaises(ValueError) as e:
            grid.backtest(weir.chunks([df.iloc[:70], df.iloc[70:]]))
        self.assertIn("rows are counted from row 70", "".join(e.exception.__notes__))

    def test_an_iterator_is_read_once(self):
        compare_ = self.sig.backtest(self.df)
        res = self.sig.backtest(weir.chunks(iter([self.df.iloc[:9], self.df.iloc[9:]])), keep=True)
        exact(self, res.outputs, compare_, "one pass")
        panel = pd.concat({"x": self.df}, names=["i", "t"]).swaplevel()
        with self.assertRaisesRegex(ValueError, "read only once"):
            self.sig.backtest(weir.chunks(iter([panel])))

    def test_what_is_refused(self):
        for bad in (self.df, {"close": [1.0]}, "path", 3):
            with self.assertRaisesRegex(TypeError, "iterable of frames"):
                weir.chunks(bad)
        source = weir.chunks([self.df])
        with self.assertRaisesRegex(TypeError, "holds every input as a column"):
            self.sig.backtest(source, close=self.df["close"])
        with self.assertRaisesRegex(TypeError, "keep="):
            self.sig.backtest(source, keep="yes")
        with self.assertRaisesRegex(TypeError, "out="):
            self.sig.backtest(source, out=3)
        with self.assertRaisesRegex(ValueError, "no chunks"):
            self.sig.backtest(weir.chunks([]))
        with self.assertRaisesRegex(TypeError, "a chunk must be"):
            self.sig.backtest(weir.chunks([[1.0, 2.0]]))

        @weir.signal
        def news(close: Price, e: weir.Events(score=Ratio, bar="1h"), t: Time) -> Ratio:
            return e.score
        with self.assertRaisesRegex(ValueError, "reads event tables"):
            news.backtest(source)

    def test_a_signal_without_out_keeps_nothing(self):
        res = self.sig.backtest(weir.chunks([self.df]))
        self.assertIsNone(res.outputs)
        self.assertEqual((res.rows, res.overflows), (100, 0))
        self.assertIn("dropped", repr(res))
        with self.assertRaisesRegex(AttributeError, "is a signal"):
            res.stats()

    def test_overflows_are_counted_over_the_chunks(self):
        from test_guarantees import random_tick_data, random_ticked_signal
        seen = 0
        for seed in range(0, 24, 4):
            sig = random_ticked_signal(seed)
            df = pd.DataFrame(dict(zip("abc", random_tick_data(seed, sig.inputs[0][1].tick, 150))))
            _, said = told(sig.backtest, df)
            seen += bool(said)
            compare(self, sig, df, random.Random(seed))
        self.assertGreater(seen, 1)


@unittest.skipIf(pq is None, "pyarrow not installed")
class Parquet(unittest.TestCase):
    def setUp(self):
        from test_orders import ohlc, random_strategy
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.s = random_strategy(1)
        self.df = ohlc(1_000, 1)
        self.df.index = pd.date_range("2024-01-01", periods=1_000, freq="1h", tz="UTC", name="t")
        self.path = os.path.join(self.dir.name, "bars.parquet")
        self.df.assign(note="x").to_parquet(self.path, row_group_size=130)

    def test_a_file(self):
        whole = self.s.backtest(pd.read_parquet(self.path))
        source = weir.read_parquet(self.path, chunk_rows=77)
        self.assertEqual(source.num_rows, 1_000)
        self.assertEqual([b.num_rows for b in source], [77] * 12 + [76])
        self.assertIn("note", source.schema.names)
        for engine in ENGINES:
            out = os.path.join(self.dir.name, "run.parquet")
            res = self.s.backtest(source, out=out, engine=engine)
            exact(self, res.trades, whole.trades, "trades")
            exact(self, pd.read_parquet(res.out), whole.bars, "bars")
            self.assertEqual(os.listdir(self.dir.name).count("run.parquet.partial"), 0)
            for freq in ("B", None, "3h"):
                self.assertEqual(plain(res.stats(freq=freq)), plain(whole.stats(freq=freq)), freq)
        with self.assertRaisesRegex(ValueError, "reads the equity of every bar"):
            self.s.backtest(source).stats(freq=None)

    def test_a_directory_a_list_and_filters(self):
        parts = os.path.join(self.dir.name, "parts")
        os.mkdir(parts)
        names = [os.path.join(parts, f"{k}.parquet") for k in "abc"]
        for name, a, b in zip(names, (0, 300, 650), (300, 650, 1_000)):
            self.df.iloc[a:b].to_parquet(name, row_group_size=90)
        whole = self.s.backtest(self.df)
        for path in (parts, names):
            res = self.s.backtest(weir.read_parquet(path, chunk_rows=128))
            exact(self, res.trades, whole.trades, "trades")
            self.assertEqual(plain(res.stats()), plain(whole.stats()))
        with self.assertRaisesRegex(ValueError, "goes backwards at row 350"):
            self.s.backtest(weir.read_parquet([names[1], names[0]]))
        since = pd.Timestamp("2024-01-20", tz="UTC")
        for path in (self.path, parts):
            res = self.s.backtest(weir.read_parquet(path, filters=[("t", ">=", since)], chunk_rows=50))
            part = self.s.backtest(self.df[self.df.index >= since])
            exact(self, res.trades, part.trades, "filtered trades")
            self.assertEqual(plain(res.stats()), plain(part.stats()))

    def test_a_panel(self):
        import test_portfolio
        path = os.path.join(self.dir.name, "panel.parquet")
        for seed in (1, 4, 9):
            df = by_time(test_portfolio.random_panel(seed))
            df.index.names = [["t", None], ["date", "instrument"], [None, None]][seed % 3]
            df.to_parquet(path, row_group_size=50)
            read = pd.read_parquet(path)
            pf = test_portfolio.random_portfolio(seed)
            out = os.path.join(self.dir.name, "out.parquet")
            whole, said = told(pf.backtest, read)
            res, chunk_said = told(pf.backtest, weir.read_parquet(path, chunk_rows=33), out=out)
            self.assertEqual(said, chunk_said)
            exact(self, res.fills, whole.fills, "fills")
            exact(self, pd.read_parquet(out), whole.bars, "bars")
            for freq in ("B", None):
                self.assertEqual(plain(res.stats(freq=freq)), plain(whole.stats(freq=freq)))

    def test_a_failed_run_leaves_no_file(self):
        out = os.path.join(self.dir.name, "run.parquet")
        source = weir.chunks([self.df.iloc[:500], self.df.iloc[:10]])
        with self.assertRaisesRegex(ValueError, "goes backwards"):
            self.s.backtest(source, out=out)
        self.assertEqual(sorted(os.listdir(self.dir.name)), ["bars.parquet"])

    def test_no_rows(self):
        path = os.path.join(self.dir.name, "none.parquet")
        self.df.iloc[:0].to_parquet(path)
        res = self.s.backtest(weir.read_parquet(path))
        whole = self.s.backtest(self.df.iloc[:0])
        self.assertEqual((res.rows, len(res.trades)), (0, 0))
        self.assertEqual(plain(res.stats()), plain(whole.stats()))

    def test_the_arguments(self):
        for bad in (0, -1, 1.5, True):
            with self.assertRaisesRegex(ValueError, "chunk_rows"):
                weir.read_parquet(self.path, chunk_rows=bad)
        for bad in ("2", "lots", 5, "0GB"):
            with self.assertRaisesRegex(ValueError, "memory="):
                weir.read_parquet(self.path, memory=bad)
        with self.assertRaises(FileNotFoundError):
            weir.read_parquet(self.path + "x")
        with self.assertRaisesRegex(KeyError, "available: .*note"):
            self.missing()
        with self.assertRaisesRegex(ValueError, "leaves out the index"):
            self.s.backtest(weir.read_parquet(self.path, columns=["open", "high", "low", "close"]))

    def missing(self):
        @weir.signal
        def typo(clsoe: Price) -> Price:
            return clsoe
        typo.backtest(weir.read_parquet(self.path))

    def test_memory_picks_the_chunk(self):
        columns = chunked._columns_per_row(self.s)
        self.assertEqual(chunked.about(self.s, 1000, False), 40e6 + 1000 * (8 * columns + 70))
        self.assertEqual(chunked.about(self.s, 1000, True, 5) - chunked.about(self.s, 0, True),
                         1000 * (8 * columns + 140) + 5 * 60e3)
        self.assertEqual(chunked.about(self.s, 0, False, 0, 10, 3) - chunked.about(self.s, 0, False), 13 * 900)
        source = weir.read_parquet(self.path, memory="61MB")
        rows = source._rows_for(self.s, 0)
        self.assertEqual(rows, int((61e6 / 1.5 - 40e6) / (8 * columns + 70)))
        self.assertEqual(next(source._frames(self.s)).num_rows, min(rows, len(self.df)))
        with self.assertRaisesRegex(ValueError, "memory= is too little .* at least \"6.MB\""):
            self.s.backtest(weir.read_parquet(self.path, memory="50MB"))
        exact(self, self.s.backtest(source).trades, self.s.backtest(self.df).trades, "trades")

    def test_arrow_and_polars_frames(self):
        whole = self.s.backtest(self.df)
        table = pq.read_table(self.path)
        res = self.s.backtest(weir.chunks([table.slice(0, 400), table.slice(400)]))
        exact(self, res.trades, whole.trades, "trades")
        try:
            import polars as pl
        except ImportError:
            return
        frame = pl.from_pandas(self.df.reset_index(drop=True))
        res = self.s.backtest(weir.chunks([frame[:400], frame[400:]]), keep=True)
        exact(self, res.outputs, self.s.backtest(frame).bars, "bars")


if __name__ == "__main__":
    unittest.main()
