"""Panel input: many instruments in one backtest (design 0004, phase 1: D1, D2).

The central property is single-instrument equivalence (D2): a signal without
``cs_*`` ops, run on a panel, gives each instrument bit for bit what it gives
on that instrument's own frame, however the instruments list, delist, miss
bars or interleave. It is checked on random programs from the guarantee
tests' generator and on random panels.
"""

import os
import random
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import weir  # noqa: E402
from test_guarantees import N_PROGRAMS, gen_num, random_signal, random_ticked_signal, same  # noqa: E402
from weir import Price, Ratio, Time, panel  # noqa: E402
from weir.compiler import Signal  # noqa: E402

N_PANELS = N_PROGRAMS
FREQS = ["1min", "1h", "1D", "7s"]


def random_time_signal(seed: int) -> Signal:
    """A random program that also reads the timestamp: time windows and a calendar field."""
    def prog(a: Ratio, b: Ratio, c: Ratio, t: Time):
        rng = random.Random(seed)
        x = gen_num(rng, [a, b, c], rng.randint(3, 6), t)
        return {"x": x, "h": weir.where(weir.hour(t, "America/New_York") >= 12, x, -x)}

    return Signal(prog, name=f"random_time_{seed}")


def random_panel(seed: int, tick=None) -> pd.DataFrame:
    """A long frame with listings, delistings, missing bars and NaNs. The rows
    are timestamp-major with instruments shuffled within a timestamp, or
    instrument-major (each instrument's history in one block)."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 13))
    T = int(rng.choice([0, 1, 4, 30, 80, 150]))
    times = pd.date_range("2024-03-08 09:30", periods=T, freq=str(rng.choice(FREQS)))
    names = [f"I{j:02d}" for j in rng.permutation(40)[:n]]
    keys = []
    for name in names:
        start, end = sorted(rng.integers(0, T + 1, 2)) if T else (0, 0)
        if rng.random() < 0.3:
            start = 0  # listed from the start
        if rng.random() < 0.3:
            end = T  # never delisted
        miss = rng.random(T) < rng.choice([0.0, 0.1, 0.4])
        keys += [(i, name) for i in range(start, end) if not miss[i]]
    if rng.random() < 0.5:
        rng.shuffle(keys)
        keys.sort(key=lambda k: k[0])  # timestamp-major, instruments in random order (stable sort)
    else:
        keys.sort(key=lambda k: (names.index(k[1]), k[0]))  # instrument-major
    R = len(keys)
    cols = {}
    for col in "abc":
        if tick is None:
            v = rng.normal(0, 1, R) * rng.choice([1e-3, 1.0, 1e4])
        else:
            v = rng.integers(-10_000, 10_000, R) * tick
        v[rng.random(R) < 0.05] = np.nan
        cols[col] = v
    index = pd.MultiIndex.from_arrays([pd.DatetimeIndex([times[i] for i, _ in keys], dtype="datetime64[ns]"),
                                       [k for _, k in keys]], names=["time", "symbol"])
    return pd.DataFrame(cols, index=index)


def as_mat(out) -> np.ndarray:
    if isinstance(out, pd.DataFrame):
        return out.to_numpy().T
    return np.asarray(out, dtype=np.float64).reshape(1, -1)


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="fixed-point overflow:", category=RuntimeWarning)
        return fn(*args, **kwargs)


ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])


def per_instrument(sig, df, engine="python") -> np.ndarray:
    """The single-instrument signal run on each instrument's own frame, put back in the panel's row order."""
    k = len(sig.ir.outputs)
    out = np.full((k, len(df)), np.nan)
    insts = df.index.get_level_values(1)
    times = df.index.get_level_values(0)
    for name in pd.unique(insts):
        rows = np.flatnonzero(insts == name)
        cols = {c: df[c].to_numpy()[rows] for c in "abc"}
        if any(n == "t" for n, _ in sig.inputs):
            cols["t"] = times[rows].to_numpy()
        out[:, rows] = as_mat(quiet(sig.backtest, engine=engine, **cols))
    return out


def cases():
    for seed in range(N_PANELS):
        yield random_signal(seed), random_panel(seed)
    for seed in range(max(1, N_PANELS // 4)):
        yield random_time_signal(seed), random_panel(seed + 50_000)
    for seed in range(max(1, N_PANELS // 4)):
        sig = random_ticked_signal(seed)
        yield sig, random_panel(seed + 60_000, float(sig.inputs[0][1].tick))


class SingleInstrumentEquivalence(unittest.TestCase):
    def test_panel_equals_each_instrument_alone(self):
        """D2, bit for bit, on random programs and random panels, on each engine."""
        for sig, df in cases():
            for engine in ENGINES:
                got = quiet(sig.backtest, df, engine=engine)
                with self.subTest(program=sig.name, engine=engine, instruments=df.index.get_level_values(1).nunique(),
                                  rows=len(df)):
                    self.assertTrue(got.index.equals(df.index))
                    self.assertTrue(same(as_mat(got), per_instrument(sig, df, engine)), f"\n{sig.explain()}")

    def test_cases_cover_listings_and_gaps(self):
        """The property above only means something if panels list, delist and miss bars."""
        late = early = gaps = 0
        for seed in range(N_PANELS):
            df = random_panel(seed)
            if df.empty:
                continue
            times = df.index.get_level_values(0)
            grid = np.unique(times)
            for _, x in df.groupby(level=1):
                own = x.index.get_level_values(0)
                late += own.min() > times.min()
                early += own.max() < times.max()
                gaps += len(own) < np.count_nonzero((grid >= own.min()) & (grid <= own.max()))
        for what, k in {"listings": late, "delistings": early, "gaps": gaps}.items():
            self.assertGreater(k, N_PANELS // 4, what)

    def test_multiple_outputs_give_a_frame(self):
        sig = random_time_signal(0)
        df = random_panel(7)
        got = sig.backtest(df)
        self.assertIsInstance(got, pd.DataFrame)
        self.assertEqual(list(got.columns), ["x", "h"])
        self.assertTrue(got.index.equals(df.index))

    def test_timestamps_may_be_a_column(self):
        @weir.signal
        def f(a: Ratio, t: Time) -> Ratio:
            return weir.rolling_mean(a, "1h", t=t)

        df = random_panel(3)
        with_col = df.assign(t=df.index.get_level_values(0))
        self.assertTrue(same(f.backtest(with_col).to_numpy(), f.backtest(df).to_numpy()))


class LongAndWide(unittest.TestCase):
    def wide(self, df):
        return {c: df[c].unstack(level=1) for c in "abc"}

    def test_same_result(self):
        for seed in range(N_PANELS):
            sig = random_signal(seed)
            df = random_panel(seed + 70_000)
            df = df[df.notna().any(axis=1)]  # a wide frame can't hold a row that is NaN in every input
            long_out = sig.backtest(df)
            wide_out = sig.backtest(**self.wide(df))
            with self.subTest(program=sig.name):
                self.assertEqual(len(wide_out), len(df))
                expected = long_out.reindex(wide_out.index)
                self.assertTrue(same(as_mat(wide_out), as_mat(expected)))

    def test_wide_data_dict_and_order(self):
        sig = random_signal(4)
        df = random_panel(11)
        df = df[df.notna().any(axis=1)]
        w = self.wide(df)
        by_kw = sig.backtest(**w)
        by_dict = sig.backtest(w)
        self.assertTrue(by_kw.index.equals(by_dict.index))
        self.assertTrue(same(as_mat(by_kw), as_mat(by_dict)))
        # timestamp-major, instruments in column order
        times = by_kw.index.get_level_values(0)
        self.assertTrue(times.is_monotonic_increasing)

    def test_per_instrument_constant(self):
        @weir.signal
        def f(close: Price, size: Ratio) -> Price:
            return weir.lag(close, 1) * size

        close = pd.DataFrame({"X": [1.0, 2.0, 3.0], "Y": [10.0, np.nan, 30.0]},
                             index=pd.date_range("2024-01-01", periods=3))
        out = f.backtest(close=close, size=pd.Series({"Y": 2.0, "X": 0.5}))
        self.assertEqual(list(out.index.get_level_values(1)), ["X", "Y", "X", "X", "Y"])
        np.testing.assert_array_equal(out.to_numpy(), [np.nan, np.nan, 0.5, 1.0, 20.0])
        with self.assertRaisesRegex(KeyError, "no value for instrument 'X'"):
            f.backtest(close=close, size=pd.Series({"Y": 2.0}))

    def test_datetimes_in_any_unit_and_zone(self):
        """A `Time` input beside the prices (an expiry): the answer doesn't depend on how pandas stores the column.
        It was read as a plain number, in the column's own unit: nanoseconds (what pandas before 3 makes) were
        refused, and seconds or milliseconds gave a wrong date without an error (LUC-165)."""
        @weir.signal
        def left(t: Time, close: Price, expiry: Time) -> Ratio:
            return (expiry - t) / weir.days(1)

        days = pd.date_range("2024-03-01", periods=3)
        for tz in (None, "UTC", "America/New_York"):
            for unit in ("s", "ms", "us", "ns"):
                idx = days.tz_localize(tz).as_unit(unit)
                close = pd.DataFrame(1.0, index=idx, columns=["X", "Y"])
                expiry = pd.DataFrame({"X": idx + pd.Timedelta(days=2), "Y": idx + pd.Timedelta(days=5)}, index=idx)
                expiry = expiry.astype(idx.dtype)
                fixed = pd.Series([idx[2], idx[1]], index=["X", "Y"]).astype(idx.dtype)
                for engine in ("python", "rust") if weir.engine() == "rust" else ("python",):
                    with self.subTest(tz=tz, unit=unit, engine=engine):
                        got = left.backtest(close=close, expiry=expiry, engine=engine)
                        self.assertEqual(got.tolist(), [2.0, 5.0] * 3)
                        got = left.backtest(close=close, expiry=fixed, engine=engine)
                        self.assertEqual(got.tolist(), [2.0, 1.0, 1.0, 0.0, 0.0, -1.0])
                missing = expiry.copy()
                missing.iloc[1, 0] = pd.NaT
                with self.subTest(tz=tz, unit=unit), self.assertRaisesRegex(ValueError, "`expiry` has missing values"):
                    left.backtest(close=close, expiry=missing)
                with self.subTest(tz=tz, unit=unit, absent="X on day 2"):  # no price either: X has no row that day
                    got = left.backtest(close=close.where(missing.notna()), expiry=missing)
                    self.assertEqual(got.tolist(), [2.0, 5.0, 5.0, 2.0, 5.0])

    def test_nullable_columns_with_missing_values(self):
        """pandas' nullable columns (``pd.NA``) give what NaN gives: one instrument, long and wide, and as a
        constant. pandas before 3 won't turn them into floats by itself (LUC-165)."""
        @weir.signal
        def f(close: Price, size: Ratio) -> Price:
            return weir.rolling_mean(close, 2) * size

        idx = pd.date_range("2024-01-01", periods=4)
        plain = pd.DataFrame({"close": [1.0, np.nan, 3.0, 4.0], "size": [1.0, 2.0, np.nan, 3.0]}, index=idx)
        nullable = plain.astype({"close": "Float64", "size": "Int64"})
        self.assertTrue(same(f.backtest(nullable), f.backtest(plain)))
        long_ = [pd.concat({"X": d, "Y": d}, names=["sym", "t"]).swaplevel().sort_index(level=0, kind="stable")
                 for d in (nullable, plain)]
        self.assertTrue(same(f.backtest(long_[0]), f.backtest(long_[1])))
        wide = [{c: d[c].unstack() for c in d} for d in long_]
        self.assertTrue(same(f.backtest(wide[0]), f.backtest(wide[1])))
        sizes = [pd.Series({"X": v, "Y": 2}, dtype=dt) for v, dt in ((pd.NA, "Int64"), (np.nan, "float64"))]
        self.assertTrue(same(f.backtest(close=wide[0]["close"], size=sizes[0]),
                             f.backtest(close=wide[1]["close"], size=sizes[1])))


class Lanes(unittest.TestCase):
    def test_lane_order(self):
        """By first timestamp, then by name: the order live trading will use."""
        t = pd.to_datetime(["2024-01-02", "2024-01-01", "2024-01-01", "2024-01-03", "2024-01-02"])
        df = pd.DataFrame({"a": np.arange(5.0)}, index=pd.MultiIndex.from_arrays([t, ["Z", "M", "B", "A", "B"]]))
        g = panel.grid(panel.from_long(df, {}))
        self.assertEqual(g.lanes, ["B", "M", "Z", "A"])
        self.assertEqual(g.presence.shape, (3, 4))
        self.assertEqual(int(g.presence.sum()), 5)

    def test_absent_lane_keeps_its_state(self):
        """A gap is not a NaN: `lag` reads the instrument's previous bar, and a
        NaN bar (present) is seen by the kernel while a missing one is not."""
        @weir.signal
        def f(a: Ratio) -> Ratio:
            return weir.lag(a, 1)

        t = pd.date_range("2024-01-01", periods=4)
        idx = pd.MultiIndex.from_tuples([(t[0], "X"), (t[0], "Y"), (t[1], "Y"), (t[2], "Y"), (t[3], "X"),
                                         (t[3], "Y")])
        df = pd.DataFrame({"a": [1.0, 10.0, np.nan, 30.0, 4.0, 40.0]}, index=idx)
        np.testing.assert_array_equal(f.backtest(df).to_numpy(), [np.nan, np.nan, 10.0, np.nan, 1.0, 30.0])

    def test_empty_panel(self):
        sig = random_signal(1)
        df = random_panel(0).iloc[:0]
        out = sig.backtest(df)
        self.assertEqual(len(out), 0)


class Validation(unittest.TestCase):
    @staticmethod
    def frame(times, insts, values=None):
        t = pd.to_datetime(times)
        v = np.arange(len(t), dtype=float) if values is None else values
        return pd.DataFrame({"a": v, "b": v, "c": v}, index=pd.MultiIndex.from_arrays([t, insts]))

    def test_duplicate_pair_names_the_first(self):
        df = self.frame(["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02", "2024-01-01"],
                        ["X", "Y", "X", "X", "Y"])
        with self.assertRaisesRegex(ValueError, r"duplicate \(timestamp, instrument\) pair "
                                                r"\(2024-01-02.*'X'\) at row 3"):
            random_signal(0).backtest(df)

    def test_timestamps_go_backwards_within_an_instrument(self):
        df = self.frame(["2024-01-02", "2024-01-01", "2024-01-01", "2024-01-03"], ["X", "Y", "X", "Y"])
        with self.assertRaisesRegex(ValueError, "instrument 'X' go backwards at row 2"):
            random_signal(0).backtest(df)

    def test_timestamps_may_go_backwards_across_instruments(self):
        df = self.frame(["2024-01-01", "2024-01-02", "2024-01-01", "2024-01-02"], ["X", "X", "Y", "Y"])
        self.assertEqual(len(random_signal(0).backtest(df)), 4)

    def test_missing_timestamp(self):
        df = self.frame(["2024-01-01", None], ["X", "Y"])
        with self.assertRaisesRegex(ValueError, "NaT"):
            random_signal(0).backtest(df)

    def test_missing_column(self):
        df = self.frame(["2024-01-01"], ["X"]).drop(columns="c")
        with self.assertRaisesRegex(KeyError, "needs input `c`"):
            random_signal(0).backtest(df)

    def test_three_level_index(self):
        df = self.frame(["2024-01-01"], ["X"])
        df.index = pd.MultiIndex.from_arrays([df.index.get_level_values(0), ["X"], [1]])
        with self.assertRaisesRegex(ValueError, "3 levels"):
            random_signal(0).backtest(df)

    def test_wide_duplicate_and_unsorted(self):
        sig = random_signal(0)
        w = pd.DataFrame({"X": [1.0, 2.0]}, index=pd.to_datetime(["2024-01-01", "2024-01-01"]))
        with self.assertRaisesRegex(ValueError, "duplicate timestamp"):
            sig.backtest(a=w, b=w, c=w)
        w.index = pd.to_datetime(["2024-01-02", "2024-01-01"])
        with self.assertRaisesRegex(ValueError, "goes backwards"):
            sig.backtest(a=w, b=w, c=w)

    def test_every_engine_runs_panels(self):
        df = self.frame(["2024-01-01", "2024-01-02"], ["X", "Y"])
        outs = [random_signal(0).backtest(df, engine=e) for e in ["auto"] + ENGINES]
        for out in outs[1:]:
            self.assertTrue(out.index.equals(outs[0].index))

    def test_live_rejects_a_panel(self):
        df = self.frame(["2024-01-01"], ["X"])
        with self.assertRaisesRegex(TypeError, "panel input"):
            random_signal(0).live(engine="python").warmup(df)


if __name__ == "__main__":
    unittest.main()
