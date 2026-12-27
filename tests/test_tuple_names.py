"""An instrument may be named with a tuple, such as ("X", 1): every result is what plain names give.

numpy compares an array of tuples with one tuple element by element, so `names == name` found the wrong rows, or
none: a split was skipped without a word."""

import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import (Capacity, Events, Orders, Price, Ratio, Time, Volume, Weights, adjusted, cs_rank, fillna,  # noqa: E402
                  from_entry, lag, notional, portfolio, signal, strategy, units, where)

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
N = 14
T = pd.date_range("2024-06-03", periods=N, freq="1D", tz="UTC")
PLAIN = ["A", "B", "C"]
TUPLES = {"A": ("X", 1), "B": ("X", 2), "C": ("Y", 1)}


def bars():
    rng = np.random.default_rng(4)
    out = []
    for j, name in enumerate(PLAIN):
        c = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.02, N)))
        c[6 + j:] /= 2.0
        o = np.r_[c[0], c[:-1]] * 1.001
        out.append(pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.01, "low": np.minimum(o, c) * 0.99, "close": c,
                                 "volume": 1000.0 + j, "instrument": name}, index=T))
    return pd.concat(out).set_index("instrument", append=True).sort_index()


BARS = bars()


def table(k):
    """``k`` split rows: with 2, as many as a name has parts, numpy raised no error."""
    return pd.DataFrame({"instrument": PLAIN[:k], "kind": ["split"] * k, "value": [2.0] * k,
                         "effective": [T[6 + j] for j in range(k)], "announced": [T[4 + j] for j in range(k)]})


def names_of(values, names=TUPLES):
    out = np.empty(len(values), dtype=object)
    for i, v in enumerate(values):
        out[i] = names[v]
    return out


def tupled(df, names=TUPLES):
    """The same frame, its instruments named with tuples."""
    out = df.copy()
    if isinstance(df.index, pd.MultiIndex):
        out.index = pd.MultiIndex.from_arrays([df.index.get_level_values(0), pd.Index(
            names_of(df.index.get_level_values(1), names), tupleize_cols=False)], names=df.index.names)
    if "instrument" in df:
        out["instrument"] = names_of(df["instrument"], names)
    return out


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


@strategy(size=units(10), splits=True, sleeves=3)
def splits(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(where(close > lag(close, 1), 1.0, -1.0), stop=from_entry(-0.03), when_in_position="reverse")


@strategy(size=notional(5000), sleeves=3)
def adjusts(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
    a = adjusted(close, dividends=True)
    return Orders(where(a > lag(a, 1), 1.0, 0.0), exit=a < lag(a, 1))


@strategy(size=units(10), sleeves=3, capacity=Capacity(max_participation=0.005))
def capped(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
    return Orders(where(close > lag(close, 1), 1.0, -1.0), when_in_position="reverse")


@portfolio(splits=True)
def weights(open: Price, close: Price) -> Weights:
    return Weights(where(cs_rank(close / open) > 1.0, 0.4, 0.1))


@signal
def with_events(t: Time, close: Price, e: Events(x=Ratio, bar="1D")) -> Ratio:
    return cs_rank(fillna(e.x, 0.0) + close / lag(close, 1))


ONE_PART = {"A": ("A",), "B": ("B",), "C": ("C",)}
LENGTHS = {"A": ("A",), "B": ("B", 1), "C": ("C", 1, 2.5)}


class TupleNames(unittest.TestCase):
    def same(self, got, want, names=TUPLES):
        if isinstance(want, pd.DataFrame):
            self.assertEqual(list(got.columns), list(want.columns))
            for c in want.columns:
                a, b = got[c], want[c]
                if c == "instrument":
                    self.assertEqual(list(a), list(names_of(b, names)))
                elif b.dtype.kind in "fiub":
                    np.testing.assert_array_equal(a.to_numpy(), b.to_numpy(), c)
                else:
                    self.assertEqual(list(map(str, a)), list(map(str, b)), c)
        else:
            np.testing.assert_array_equal(np.asarray(got, dtype=float), np.asarray(want, dtype=float))

    def test_strategies_and_portfolios(self):
        for program in (splits, adjusts, weights):
            data = BARS[[n for n, ty in program.inputs if n in BARS]]
            for k in (0, 1, 2, 3):
                acts = quiet(weir.actions.events, table(k))
                for engine in ENGINES:
                    with self.subTest(program=program.name, splits=k, engine=engine):
                        want = quiet(program.backtest, data, actions=acts, engine=engine)
                        got = quiet(program.backtest, tupled(data), actions=tupled(acts), engine=engine)
                        self.same(got.bars, want.bars)
                        self.same(got.trades, want.trades)
                        flag = {"_delist": 0.0}
                        warm = lambda d, a: quiet(program.live(universe=[], engine=engine).warmup,  # noqa: E731
                                                  d.assign(**flag), actions=a)
                        want, got = warm(data, acts), warm(tupled(data), tupled(acts))
                        self.same(got.bars, want.bars)
                        self.same(got.trades, want.trades)

    def test_the_reports(self):
        for program in (splits, capped):
            data = BARS[[n for n, ty in program.inputs if n in BARS]]
            kw = [{}, {}]
            if program is splits:
                acts = quiet(weir.actions.events, table(2))
                kw = [{"actions": acts}, {"actions": tupled(acts)}]
            want, got = quiet(program.backtest, data, **kw[0]), quiet(program.backtest, tupled(data), **kw[1])
            with self.subTest(program=program.name):
                self.same(quiet(got.costs), quiet(want.costs))
                self.same(quiet(got.excursions, tupled(data), **kw[1]), quiet(want.excursions, data, **kw[0]))
                self.assertEqual(str(quiet(got.stats)), str(quiet(want.stats)))
                for plain, name in TUPLES.items():
                    self.same(got[name].bars, want[plain].bars)
                    self.same(got[name].trades, want[plain].trades)

    def test_the_actions_functions(self):
        acts = quiet(weir.actions.events, table(2))
        self.same(quiet(weir.actions.split_column, tupled(BARS), tupled(acts)),
                  quiet(weir.actions.split_column, BARS, acts))
        ohlc = BARS[["open", "high", "low", "close"]]
        self.same(quiet(weir.actions.unadjust, tupled(ohlc), tupled(acts), as_of=T[-1]),
                  quiet(weir.actions.unadjust, ohlc, acts, as_of=T[-1]))
        factor = pd.Series(np.where(BARS.index.get_level_values(0) < T[6], 0.5, 1.0), index=BARS.index)
        self.same(quiet(weir.actions.from_factor, tupled(factor.to_frame("f"))["f"]),
                  quiet(weir.actions.from_factor, factor))

    def test_events_and_funding(self):
        e = pd.DataFrame({"known_at": T[[2, 3, 5]] + pd.Timedelta(hours=1), "x": [1.0, -2.0, 3.0], "instrument": PLAIN})
        for engine in ENGINES:
            self.same(quiet(with_events.backtest, tupled(BARS[["close"]]), e=tupled(e), engine=engine),
                      quiet(with_events.backtest, BARS[["close"]], e=e, engine=engine))
        paid = pd.DataFrame({"known_at": T[[2, 3, 5]], "rate": [0.01, 0.02, 0.03], "mark": [100.0, 101.0, 102.0],
                             "instrument": PLAIN})
        run = lambda d, f: quiet(weir.margin.funding_per_bar, f, d, bar="1D")  # noqa: E731
        self.same(run(tupled(BARS), tupled(paid)), run(BARS, paid))

    def test_names_of_one_part_and_of_different_lengths(self):
        """With one part, numpy never raised an error: every split was skipped, whatever the table's size."""
        paid = pd.DataFrame({"known_at": T[[2, 3, 5]], "rate": [0.01, 0.02, 0.03], "mark": [100.0, 101.0, 102.0],
                             "instrument": PLAIN})
        for names in (ONE_PART, LENGTHS):
            to = lambda df, names=names: tupled(df, names)  # noqa: E731
            for k in (1, 2, 3):
                acts = quiet(weir.actions.events, table(k))
                with self.subTest(names=names, splits=k):
                    for program in (splits, weights):
                        data = BARS[[n for n, ty in program.inputs if n in BARS]]
                        want = quiet(program.backtest, data, actions=acts)
                        got = quiet(program.backtest, to(data), actions=to(acts))
                        self.same(got.bars, want.bars)
                        self.same(got.trades, want.trades, names)
                    self.same(quiet(weir.actions.split_column, to(BARS), to(acts)),
                              quiet(weir.actions.split_column, BARS, acts))
            run = lambda d, f, **k: quiet(weir.margin.funding_per_bar, f, d, bar="1D", **k)  # noqa: E731
            self.same(run(to(BARS), to(paid)), run(BARS, paid))
            for plain, name in names.items():
                one = BARS.xs(plain, level=1)
                self.same(run(one, to(paid), instrument=name), run(one, paid, instrument=plain))

    def test_as_many_closed_trades_as_a_name_has_parts(self):
        """Each instrument with exactly two trades: `trades` listed the names' parts as instruments."""
        @strategy(size=units(10), splits=True, sleeves=3)
        def twice(open: Price, high: Price, low: Price, close: Price, day: Ratio) -> Orders:
            return Orders(where((day == 1.0) | (day == 9.0), 1.0, 0.0), exit=(day == 8.0) | (day == 11.0))
        data = BARS[["open", "high", "low", "close"]].assign(day=np.repeat(np.arange(float(N)), 3))
        acts = quiet(weir.actions.events, table(2))
        for engine in ENGINES:
            want = quiet(twice.backtest, data, actions=acts, engine=engine)
            got = quiet(twice.backtest, tupled(data), actions=tupled(acts), engine=engine)
            self.assertEqual(want.trades["instrument"].value_counts().tolist(), [2, 2, 2])
            self.same(got.trades, want.trades)
            self.same(got.bars, want.bars)

    def test_a_saved_live_panel_goes_on(self):
        for names in (TUPLES, ONE_PART, LENGTHS):
            for program in (splits, weights):
                cols = [n for n, ty in program.inputs if n in BARS]
                rows = lambda i, to: {to[n]: BARS.loc[(T[i], n), cols].to_dict() for n in PLAIN}  # noqa: B023, E731
                for engine in ENGINES:
                    with self.subTest(names=names, program=program.name, engine=engine):
                        lives = []
                        for to in (dict(zip(PLAIN, PLAIN)), names):
                            live = program.live(universe=list(to.values()), engine=engine)
                            live.event("actions", to["A"], known_at=T[4], effective=T[6], split=2.0)
                            for i in range(5):
                                live.update(T[i], rows(i, to))
                            live = weir.load_state(program, live.state_bytes(), universe=list(to.values()), t=T[4],
                                                   engine=engine, instruments=live.instruments)
                            lives.append([live.update(T[i], rows(i, to)).equity for i in range(5, N)])
                        self.assertEqual(lives[0], lives[1])

    def test_a_name_that_holds_nan_is_refused_when_saving(self):
        live = splits.live(universe=[("X", float("nan"))])
        with self.assertRaisesRegex(ValueError, "holds NaN"):
            live.state_bytes()

    def test_which_row_saw_each_event(self):
        rows = pd.DataFrame({"known_at": T[[2, 3, 5, 6, 7, 8]] + pd.Timedelta(hours=1), "x": np.arange(6.0),
                             "instrument": ["A", "A", "B", "C", "C", "C"]})  # A has as many as a name has parts
        @strategy(size=units(1), sleeves=3)
        def reads(t: Time, open: Price, high: Price, low: Price, close: Price, e: Events(x=Ratio, bar="1D")) -> Orders:
            return Orders(where(fillna(e.x, 0.0) > 0.0, 1.0, 0.0))
        data = BARS[["open", "high", "low", "close"]]
        want = quiet(reads.backtest, data, e=rows).events["e"]
        for names in (TUPLES, ONE_PART, LENGTHS):
            with self.subTest(names=names):
                got = quiet(reads.backtest, tupled(data, names), e=tupled(rows, names)).events["e"]
                self.same(got, want, names)

    def test_fragility_on_rebuilt_bars(self):
        @strategy(size=units(1), sleeves=3)
        def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(where(close > lag(close, 1), 1.0, -1.0), when_in_position="reverse")
        hours = pd.date_range("2024-06-03", periods=24 * 20, freq="1h", tz="UTC")
        rng = np.random.default_rng(1)
        base = pd.concat([pd.DataFrame({c: 100.0 + np.cumsum(rng.normal(0, 0.3, len(hours))) for c in ["close"]},
                                       index=hours).assign(instrument=n) for n in PLAIN])
        for c in ("open", "high", "low"):
            base[c] = base["close"] + {"open": 0.0, "high": 0.5, "low": -0.5}[c]
        base = base.set_index("instrument", append=True).sort_index()
        rules = {"open": "first", "high": "max", "low": "min", "close": "last"}
        data = base.groupby([pd.Grouper(level=0, freq="4h"), pd.Grouper(level=1)]).agg(rules)[list(rules)]
        run = lambda d, b: quiet(weir.fragility.fragility, trend, d, base=b, periods=2190, freq="D", drop_best=(1,),  # noqa: E731
                                 workers=1)
        want = run(data, base)
        self.assertNotIn("shift_1/3", want.not_run)
        for names in (TUPLES, ONE_PART, LENGTHS):
            with self.subTest(names=names):
                got = run(tupled(data, names), tupled(base, names))
                self.assertEqual(got.table.to_string(), want.table.to_string())

    def test_the_live_log_keeps_the_names(self):
        for names in (TUPLES, ONE_PART, LENGTHS):
            live = with_events.live(universe=list(names.values()), clock=lambda: 0.0)
            for i in range(2):
                quiet(live.update, T[i], {names[n]: {"close": 1.0 + i} for n in PLAIN})
            self.assertEqual(list(live.log.index.get_level_values(1)), list(names.values()) * 2)

    def test_a_tuple_beside_other_labels(self):
        labels = np.empty(3, dtype=object)
        labels[:] = [T[0], ("X", 1), "X"]
        self.assertEqual(weir.panel.named(labels, ("X", 1)).tolist(), [False, True, False])


if __name__ == "__main__":
    unittest.main()
