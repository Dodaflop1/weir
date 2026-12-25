"""``Category`` columns of text labels: a later row must never change an earlier result, and equal labels must compare
as equal, whichever input they are in (``weir.categories``)."""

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
from weir import (Bool, Category, Events, Orders, Price, Ratio, Time, Weights, WeirWarning, bars_since,  # noqa: E402
                  cs_demean, cs_rank, cs_sum, portfolio, rolling_sum, scan, signal, strategy, units, where)

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
N, NAN = 6, float("nan")
T = pd.date_range("2024-01-01", periods=N, freq="1h", tz="UTC")


def frame(**cols):
    return pd.DataFrame({k: pd.Series(list(v), index=T[:len(v)], dtype=object if k != "x" else float)
                         for k, v in cols.items()})


def long(df, names=("A", "B")):
    out = pd.concat([df.assign(instrument=n) for n in names]).set_index("instrument", append=True).sort_index()
    out.index.names = ["timestamp", "instrument"]
    return out


def bits(res):
    return np.asarray(getattr(res, "bars", res), dtype=np.float64)


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        return fn(*a, **k)


@signal
def compared(x: Ratio, c: Category) -> Bool:
    return c == 1


@signal
def returned(x: Ratio, c: Category) -> Category:
    return c


@signal
def through_where(x: Ratio, c: Category) -> Ratio:
    return where(c != 1, x, -x)


@signal
def through_state(x: Ratio, c: Category) -> Ratio:
    return rolling_sum(where(c == 1, 1.0, 0.0), 3) + bars_since(c == 2)


@signal
def through_scan(x: Ratio, c: Category) -> Ratio:
    return scan(0.0, lambda s: where(c == 1, s + x, 0.0))


@signal
def through_a_filter(x: Ratio, c: Category) -> Ratio:
    return cs_rank(x, among=c == 1)


@signal
def grouped(x: Ratio, c: Category) -> Ratio:
    return cs_demean(x, by=c)


@signal
def pair(x: Ratio, a: Category, b: Category) -> Bool:
    return a == b


@strategy(size=units(1))
def trades(open: Price, high: Price, low: Price, close: Price, c: Category) -> Orders:
    return Orders(where(c == 1, 1.0, 0.0), exit=c != 1)


@portfolio
def weights(open: Price, close: Price, c: Category) -> Weights:
    return Weights(where(c == 1, 0.5, 0.0))


EXPOSED = [compared, returned, through_where, through_state, through_scan]
TEXT = ["b", "b", "c", "b", "c", "a"]


class NumbersOfLabels(unittest.TestCase):
    def test_refused_wherever_the_number_reaches_a_result(self):
        columns = {"text": TEXT, "one late label": [5, 7, 5, 7, 5, "unknown"], "numeric text": list("121212"),
                   "categorical": pd.Categorical(TEXT), "string dtype": pd.array(TEXT, dtype="string"),
                   "dates": [dt.date(2024, 1, i + 1) for i in range(N)], "True and text": [True, "a"] * 3,
                   "blanks and one label": [None] * 5 + ["a"]}
        for program in EXPOSED:
            for what, values in columns.items():
                df = pd.DataFrame({"x": np.arange(6.0)}, index=T)
                df["c"] = values
                for engine in ENGINES:
                    with self.subTest(program=program.name, column=what, engine=engine):
                        for data in (df, long(df)):
                            with self.assertRaisesRegex(ValueError, r"input `c` (holds .*\.map\(|mixes .*\.replace\()"):
                                quiet(program.backtest, data, engine=engine)
                        with self.assertRaisesRegex(ValueError, "input `c`"):
                            program.live(engine=engine).warmup(df)

    def test_a_strategy_a_portfolio_a_filter_and_a_wide_panel(self):
        px = pd.DataFrame({k: np.arange(6.0) + 100 for k in ("open", "high", "low", "close")}, index=T).assign(c=TEXT)
        wide = pd.DataFrame({"A": TEXT, "B": TEXT}, index=T)
        x = pd.DataFrame(1.0, index=T, columns=["A", "B"])
        for engine in ENGINES:
            for run in (lambda: trades.backtest(px, engine=engine),
                        lambda: weights.backtest(long(px[["open", "close", "c"]]), engine=engine),
                        lambda: through_a_filter.backtest(long(frame(x=range(6), c=TEXT)), engine=engine),
                        lambda: compared.backtest(x=x, c=wide, engine=engine),
                        lambda: compared.backtest(x=x, c=pd.Series({"A": "tech", "B": "oil"}), engine=engine)):
                with self.subTest(engine=engine), self.assertRaisesRegex(ValueError, "Category input `c`"):
                    quiet(run)

    def test_numbers_and_blanks_are_codes(self):
        for values in ([5, 1, None, 7, 1, 5], [5.0, 1.0, np.nan, 7.0, 1.0, 5.0], pd.Categorical([5, 1, 7, 7, 1, 5]),
                       pd.array([5, 1, None, 7, 1, 5], dtype="Int64")):
            df = pd.DataFrame({"x": np.arange(6.0)}, index=T)
            df["c"] = values
            for engine in ENGINES:
                want = [NAN if pd.isna(v) else float(v == 1) for v in values]  # a blank compares as a blank
                np.testing.assert_array_equal(bits(compared.backtest(df, engine=engine)), want)
        booleans = frame(x=range(6), c=[True, False] * 3)
        self.assertEqual(bits(compared.backtest(booleans)).tolist(), [1.0, 0.0] * 3)
        self.assertTrue(np.isnan(bits(compared.backtest(frame(x=range(6), c=[None] * 6)))).all())

    def test_grouping_takes_any_column(self):
        days = pd.MultiIndex.from_product([T[:1], list("ABCD")], names=["timestamp", "instrument"])
        for labels in (["b", "a", "b", "a"], [5, "a", 5, "a"], [2, 1, 2, 1], ["1", 1, "1", 1]):
            df = pd.DataFrame({"x": [1.0, 2.0, 5.0, 8.0], "c": pd.Series(labels, dtype=object, index=days)}, index=days)
            for engine in ENGINES:
                self.assertEqual(bits(grouped.backtest(df, engine=engine)).tolist(), [-2.0, -3.0, 2.0, 3.0])

    def test_event_fields(self):
        E = Events(kind=Category, bar="1h")

        @signal
        def on_bars(t: Time, x: Ratio, e: E) -> Bool:
            return e.kind == 1

        @signal
        def on_events(t: Time, x: Ratio, e: E) -> Ratio:
            return rolling_sum(where(e.kind == 1, 1.0, 0.0), 2)

        @signal
        def in_a_sum(t: Time, x: Ratio, e: E) -> Ratio:
            return e.new_sum(where(e.kind == 1, 1.0, 0.0))

        @signal
        def out(t: Time, x: Ratio, e: E) -> Category:
            return e.kind
        bars = frame(x=range(6))
        for program in (on_bars, on_events, in_a_sum, out):
            for kinds in (["b", "a"], [1, "a"]):
                table = pd.DataFrame({"known_at": T[1:3], "kind": pd.Series(kinds, dtype=object)})
                for engine in ENGINES:
                    with self.subTest(program=program.name, kinds=kinds, engine=engine):
                        with self.assertRaisesRegex(ValueError, "Category input `kind` of `e` (holds|mixes)"):
                            program.backtest(bars, e=table, engine=engine)
                        with self.assertRaisesRegex(ValueError, "Category input `kind` of `e`"):
                            program.live(engine=engine).warmup(bars, e=table)
                        panel = long(bars)
                        both = pd.concat([table.assign(instrument=n) for n in "AB"], ignore_index=True)
                        with self.assertRaisesRegex(ValueError, "Category input `kind` of `e`"):
                            program.live(engine=engine, universe=[]).warmup(panel, e=both)

    def test_a_live_panel_refuses_the_labels_of_events(self):
        """Each warmup numbered its own table's labels, so a group could mix two of them."""
        @signal
        def by_kind(t: Time, x: Ratio, e: Events(kind=Category, bar="1h")) -> Ratio:
            return cs_sum(x, by=e.kind)
        bars = long(pd.DataFrame({"x": [1.0, 2.0]}, index=T[:2]))
        table = pd.DataFrame({"known_at": [T[0] + pd.Timedelta(minutes=30)] * 2, "instrument": ["A", "B"], "kind": ["tech", "oil"]})
        for engine in ENGINES:
            with self.subTest(engine=engine):
                self.assertEqual(bits(by_kind.backtest(bars, e=table, engine=engine)).tolist(), [1.0, 1.0, 2.0, 2.0])
                live = by_kind.live(universe=["A", "B"], engine=engine)
                before = live.state_bytes()
                with self.assertRaisesRegex(TypeError, "`kind` of `e` holds labels such as 'tech': live, a Category"):
                    live.warmup(bars, e=table)
                self.assertEqual(live.state_bytes(), before)
                got = live.warmup(bars, e=table.assign(kind=[1, 2]))
                self.assertEqual(bits(got).tolist(), [1.0, 1.0, 2.0, 2.0])

    def test_the_advice_keeps_the_numbers_of_a_mixed_column(self):
        df = frame(x=range(4), c=[5, 7, 5, "unknown"])
        for data in (df, {"x": np.arange(4.0), "c": [5, 7, 5, "unknown"]}):  # a list too, which numpy makes text
            with self.assertRaises(ValueError) as cm:
                compared.backtest(data)
            self.assertIn("mixes numbers with labels such as 'unknown'", str(cm.exception))
            self.assertIn("`data['c'] = data['c'].replace({'unknown': <an unused number>})`", str(cm.exception))
        fixed = df.assign(c=df["c"].replace({"unknown": 1}).astype(float))
        self.assertEqual(bits(compared.backtest(fixed)).tolist(), [0.0, 0.0, 0.0, 1.0])

    def test_a_sweep_reads_the_columns_of_each_setting_as_its_program_does(self):
        def make(by):
            @portfolio
            def pf(open: Price, close: Price, c: Category) -> Weights:
                return Weights(where(c == 1, 0.5, 0.0) if not by else where(cs_sum(close * 0.0 + close, by=c) > 0.0
                                                                            * close, 0.5, 0.0))
            return pf
        px = pd.DataFrame({"open": np.arange(6.0) + 100, "close": np.arange(6.0) + 100}, index=T).assign(c=TEXT)
        sw = quiet(weir.sweep, make, long(px), grid={"by": [True, False]}, workers=1, errors="record")
        table = sw.table.set_index("by")
        self.assertIsNone(table["error"][True])  # `by=` takes labels
        self.assertFalse(np.isnan(table["return_pct"][True]))
        self.assertIn("Category input `c` holds labels", table["error"][False])


class LabelsOfTwoInputs(unittest.TestCase):
    HOME, LISTING = ["US", "US", "DE", None, "FR", "FR"], ["US", "DE", "DE", None, "US", "FR"]
    WANT = [1.0, 0.0, 1.0, NAN, 0.0, 1.0]

    def test_equal_labels_are_equal(self):
        df = frame(x=range(6), a=self.HOME, b=self.LISTING)
        wide = {k: pd.DataFrame({"A": df[k], "B": df[k]}) for k in ("x", "a", "b")}
        for engine in ENGINES:
            same = np.testing.assert_array_equal
            same(bits(pair.backtest(df, engine=engine)), self.WANT)
            same(bits(pair.backtest(long(df), engine=engine)), np.repeat(self.WANT, 2))
            same(bits(pair.backtest(**wide, engine=engine)), np.repeat(self.WANT, 2))
            same(bits(pair.backtest(df.astype({"a": "category", "b": "string"}), engine=engine)), self.WANT)
            with self.assertRaisesRegex(ValueError, "live, a Category takes whole-number codes"):
                pair.live(engine=engine).warmup(df)

    def test_the_same_dates_in_any_type(self):
        """A column in nanoseconds gave plain numbers: equal to no other date, and to a time span of as many."""
        days = ["2024-01-02", "2024-01-03", "2024-01-04"]
        other = ["2024-01-02", "2024-01-05", "2024-01-04"]
        forms = {u: lambda d, u=u: np.array(d, dtype=f"datetime64[{u}]") for u in ("ns", "us", "ms", "s")}
        forms["date"] = lambda d: pd.Series([dt.date.fromisoformat(v) for v in d], dtype=object).to_numpy()
        forms["Timestamp"] = lambda d: pd.Series([pd.Timestamp(v) for v in d], dtype=object).to_numpy()
        for one in forms:
            for two in forms:
                with self.subTest(one=one, two=two):
                    df = pd.DataFrame({"x": [0.0] * 3, "a": forms[one](days), "b": forms[two](other)}, index=T[:3])
                    self.assertEqual(bits(pair.backtest(df)).tolist(), [1.0, 0.0, 1.0])
        spans = np.array(days, dtype="datetime64[ns]").astype("timedelta64[ns]")
        df = pd.DataFrame({"x": [0.0] * 3, "a": forms["ns"](days), "b": spans}, index=T[:3])
        self.assertEqual(bits(pair.backtest(df)).tolist(), [0.0] * 3)
        for column, says in ((forms["ns"](days), "Timestamp('2024-01-02 00:00:00')"), (spans, "Timedelta(")):
            with self.assertRaises(ValueError) as cm:
                compared.backtest(pd.DataFrame({"x": [0.0] * 3, "c": column}, index=T[:3]))
            self.assertIn(f"holds labels such as {says}", str(cm.exception))

    def test_a_chain_of_comparisons_shares_its_numbers(self):
        @signal
        def three(x: Ratio, a: Category, b: Category, c: Category) -> {"ab": Bool, "bc": Bool}:
            return {"ab": a == b, "bc": b != c}
        df = frame(x=range(3), a=["z", "y", "x"], b=["z", "x", "x"], c=["w", "x", "z"])
        for engine in ENGINES:
            self.assertEqual(bits(three.backtest(df, engine=engine)).tolist(), [[1.0, 1.0], [0.0, 0.0], [1.0, 1.0]])

    def test_text_is_never_a_number(self):
        for a, b in ((["1"] * 3, [1] * 3), ([1] * 3, ["1"] * 3)):
            for engine in ENGINES:
                with self.assertRaisesRegex(ValueError, "holds numbers: they can never mean the same"):
                    pair.backtest(frame(x=range(3), a=a, b=b), engine=engine)
        with self.assertRaisesRegex(ValueError, "`a` mixes numbers with labels"):
            pair.backtest(frame(x=range(3), a=["1", 1, 1], b=["1"] * 3))
        self.assertEqual(bits(pair.backtest(frame(x=range(3), a=[1, 2, 3], b=[1.0, 3.0, 3.0]))).tolist(),
                         [1.0, 0.0, 1.0])
        self.assertTrue(np.isnan(bits(pair.backtest(frame(x=range(3), a=["a"] * 3, b=[None] * 3)))).all())

    def test_an_event_field_with_a_column(self):
        @signal
        def match(t: Time, x: Ratio, c: Category, e: Events(kind=Category, bar="1h")) -> Bool:
            return e.kind == c
        bars = frame(x=range(6), c=["tech", "tech", "oil", "oil", "tech", "gas"])
        table = pd.DataFrame({"known_at": T[[2, 0, 5]] + pd.Timedelta(minutes=30), "kind": ["oil", "tech", "gas"]})
        want = [1.0, 1.0, 1.0, 1.0, 0.0, 1.0]
        for engine in ENGINES:
            self.assertEqual(bits(match.backtest(bars, e=table, engine=engine)).tolist(), want)
            both = pd.concat([table.assign(instrument=n) for n in "AB"], ignore_index=True)
            self.assertEqual(bits(match.backtest(long(bars), e=both, engine=engine)).tolist(),
                             list(np.repeat(want, 2)))
            for k in range(1, 4):  # an event that arrives later changes nothing before it
                early = table[table.known_at <= T[k]]
                self.assertEqual(bits(match.backtest(bars[:k], e=early, engine=engine)).tolist(), want[:k])
            with self.assertRaisesRegex(ValueError, "they can never mean the same"):
                match.backtest(bars, e=table.assign(kind=[1, 2, 3]), engine=engine)

    def test_two_fields_of_one_event_table(self):
        @signal
        def moved(t: Time, x: Ratio, e: Events(old=Category, new=Category, bar="1h")) -> Ratio:
            return e.new_sum(where(e.old == e.new, 1.0, 0.0))
        table = pd.DataFrame({"known_at": T[:3], "old": ["a", "b", "c"], "new": ["c", "b", "a"]})
        for engine in ENGINES:
            got = bits(moved.backtest(frame(x=range(3)), e=table, engine=engine))
            self.assertEqual(np.nansum(got), 1.0)


class LaterRows(unittest.TestCase):
    def test_a_later_label_merges_no_groups(self):
        """1 and "1" are two groups; a date in a later row made them one, by numbering every label by its text."""
        index = pd.MultiIndex.from_product([T[:3], ["A", "B"]])
        df = pd.DataFrame({"x": [1.0, 3.0, 1.0, 3.0, 1.0, 3.0],
                           "c": pd.Series([1, "1", 1, "1", dt.date(2024, 1, 3), 1], dtype=object).to_numpy()},
                          index=index)
        for engine in ENGINES:
            with self.subTest(engine=engine):
                self.assertEqual(bits(grouped.backtest(df.iloc[:4], engine=engine)).tolist(), [0.0] * 4)
                self.assertEqual(bits(grouped.backtest(df, engine=engine)).tolist(), [0.0] * 6)

    """Random programs over ``Category`` inputs: change only later rows and events, and no earlier output moves.
    A run may be refused, never different."""

    def test_the_future_changes_nothing(self):
        compared_, refused = 0, 0
        for seed in range(60):
            r = random.Random(seed)
            picks = [r.randrange(7) for _ in range(3)]

            def prog(t: Time, x: Ratio, a: Category, b: Category, e: Events(kind=Category, bar="1h")):
                def term(k):
                    return [lambda: where(a == 1, x, -x), lambda: where(a == b, x, 0.0 * x),
                            lambda: cs_demean(x, by=a), lambda: cs_sum(x, by=e.kind),
                            lambda: where(e.kind == b, x, 0.0 * x), lambda: rolling_sum(where(b != 2, x, 0.0 * x), 3),
                            lambda: cs_rank(x, by=b)][k]()
                return {f"o{i}": term(k) for i, k in enumerate(picks)}
            program = weir.Signal(prog, name=f"p{seed}")
            pools = [["m", "n", "k"], [1, 2, 3], ["m", 1, "k"]]
            late = ["a", "z", 0, 9, None]
            index = pd.MultiIndex.from_product([T, ["A", "B", "C"]], names=["timestamp", "instrument"])
            pa, pb, pe = (r.choice(pools[:2] if r.random() < 0.8 else pools) for _ in range(3))
            col = lambda pool, n: pd.Series([r.choice(pool) for _ in range(n)], dtype=object)  # noqa: E731
            df = pd.DataFrame({"x": np.random.default_rng(seed).normal(size=18), "a": col(pa, 18).to_numpy(),
                               "b": col(pb, 18).to_numpy()}, index=index)
            ev = pd.DataFrame({"known_at": np.repeat(T, 3) + pd.Timedelta(minutes=30), "instrument": list("ABC") * 6,
                               "kind": col(pe, 18)})
            cut = r.randrange(2, 5)
            df2, ev2 = df.copy(), ev.copy()
            for c in ("a", "b"):
                df2[c] = [r.choice(late) if t >= T[cut] else v for v, t in zip(df[c], index.get_level_values(0))]
            ev2["kind"] = pd.Series([r.choice(late) if t >= T[cut] else v for v, t in zip(ev.kind, ev.known_at)],
                                    dtype=object)
            for engine in ENGINES:
                got = []
                for d, v in ((df, ev), (df2, ev2), (df[:3 * cut], ev[ev.known_at < T[cut]])):
                    try:
                        got.append(bits(quiet(program.backtest, d, e=v, engine=engine))[:3 * cut].tobytes())
                    except ValueError as err:
                        self.assertIn("Category", str(err))
                        refused += 1
                compared_ += max(0, len(got) - 1)
                self.assertLessEqual(len(set(got)), 1, f"seed {seed}, {engine}, {picks}")
        self.assertGreater(compared_, 40)
        self.assertGreater(refused, 40)


if __name__ == "__main__":
    unittest.main()
