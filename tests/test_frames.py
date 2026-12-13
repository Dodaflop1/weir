"""Polars and Arrow input (#7). A Polars DataFrame or an Arrow Table / RecordBatch
goes in without a copy when a column is already a contiguous float64 with no
nulls, and is converted otherwise (nulls become NaN). Results must be identical
to pandas input on both engines, timestamps honour their unit and time zone and
are validated as for pandas, and Weir keeps working without either library."""

import os
import subprocess
import sys
import textwrap
import unittest

import numpy as np
import pandas as pd

os.environ["NO_COLOR"] = "1"
HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import (Orders, Price, Ratio, Time, ema, hour, hours, lag, local_date, rolling_mean,  # noqa: E402
                  session_close, session_open, signal, strategy, units, weekday, where)
from test_guarantees import same  # noqa: E402
from test_time import irregular_times  # noqa: E402

try:
    import polars as pl
except ImportError:
    pl = None
try:
    import pyarrow as pa
except ImportError:
    pa = None

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
NY = "America/New_York"
needs_polars = unittest.skipIf(pl is None, "polars is not installed")
needs_arrow = unittest.skipIf(pa is None, "pyarrow is not installed")


@signal
def smooth(x: Price) -> Price:
    return ema(x, 5) + rolling_mean(x, 3)


@signal
def bands(x: Price, v: Ratio) -> {"mid": Price, "up": Price, "dn": Price}:
    mid = rolling_mean(x, 4)
    return {"mid": mid, "up": mid * (1 + v), "dn": mid * (1 - v)}


@signal
def clocked(t: Time, x: Price) -> {"hour": Ratio, "day": Ratio, "dow": Ratio, "y": Price}:
    return {"hour": hour(t, NY), "day": local_date(t, "Asia/Kolkata"), "dow": weekday(t, "Australia/Sydney"),
            "y": where(session_open(t, "09:30", NY), x, lag(x, 1))}


@strategy(size=units(1))
def sessions(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=where(session_open(t, "09:30", NY) & (close > lag(close, 1)), 1.0, 0.0),
                  exit=session_close(t, "16:00", NY, bar=hours(1)))


def values(out) -> np.ndarray:
    """Any result (numpy, pandas, Polars, Arrow) as a (k, T) float array."""
    if pl is not None and isinstance(out, (pl.Series, pl.DataFrame)):
        out = out.to_numpy()  # not to_pandas, which needs pyarrow
    if pa is not None and isinstance(out, (pa.Array, pa.ChunkedArray, pa.Table)):
        out = out.to_pandas()
    arr = np.asarray(out, dtype=np.float64)
    return arr.reshape(1, -1) if arr.ndim == 1 else arr.T


def prices(T=300, seed=0, gaps=True):
    rng = np.random.default_rng(seed)
    x = 100 + np.cumsum(rng.normal(0, 1, T))
    v = rng.uniform(0.5, 2.0, T)
    if gaps:
        x[rng.random(T) < 0.1] = np.nan
    return x, v


def address(col) -> int:
    """Where a Polars / Arrow float64 column's values start in memory."""
    if pl is not None and isinstance(col, pl.Series):
        col = col.to_arrow()
    if isinstance(col, pa.ChunkedArray):
        col = col.chunk(0)
    return col.buffers()[1].address + col.offset * 8


class ZeroCopy(unittest.TestCase):
    @needs_polars
    @needs_arrow  # Polars exposes its buffer addresses through Arrow
    def test_polars_float64_is_not_copied(self):
        x, v = prices(gaps=False)
        df = pl.DataFrame({"x": x, "v": v})
        arrays, _ = bands._columns(df, {})
        for name, a in zip(("x", "v"), arrays):
            with self.subTest(name):
                self.assertEqual(a.ctypes.data, address(df[name]))
                self.assertFalse(a.flags.owndata)
        arrays, _ = bands._columns({"x": df["x"]}, {"v": df["v"]})  # columns in a dict or as keywords too
        self.assertEqual([a.ctypes.data for a in arrays], [address(df["x"]), address(df["v"])])

    @needs_arrow
    def test_arrow_float64_is_not_copied(self):
        x, v = prices(gaps=False)
        table = pa.table({"x": x, "v": v})
        for what, data in {"table": table, "record batch": table.to_batches()[0],
                           "sliced table": table.slice(7, 200)}.items():
            arrays, _ = bands._columns(data, {})
            with self.subTest(what):
                self.assertEqual(arrays[0].ctypes.data, address(data.column("x")))
                self.assertEqual(arrays[1].ctypes.data, address(data.column("v")))
                self.assertEqual(len(arrays[0]), data.num_rows)

    @needs_arrow
    def test_nan_is_a_value_not_a_null(self):
        x, v = prices(gaps=True)  # NaN in a float column is data: still zero-copy
        table = pa.table({"x": x, "v": v})
        arrays, _ = bands._columns(table, {})
        self.assertEqual(arrays[0].ctypes.data, address(table.column("x")))

    @needs_arrow
    def test_other_columns_are_converted(self):
        cases = {
            "nulls": (pa.array([1.0, None, 3.0]), [1.0, np.nan, 3.0]),
            "int64": (pa.array([1, 2, 3]), [1.0, 2.0, 3.0]),
            "int with nulls": (pa.array([1, None, 3], type=pa.int32()), [1.0, np.nan, 3.0]),
            "float32": (pa.array([1.5, 2.5, None], type=pa.float32()), [1.5, 2.5, np.nan]),
            "bool": (pa.array([True, False, None]), [1.0, 0.0, np.nan]),
            "chunks": (pa.chunked_array([[1.0, 2.0], [3.0]]), [1.0, 2.0, 3.0]),
            "no chunks": (pa.chunked_array([], type=pa.float64()), []),
        }
        for what, (col, want) in cases.items():
            with self.subTest(what):
                (a,), _ = smooth._columns({"x": col}, {})
                self.assertEqual(a.dtype, np.float64)
                self.assertTrue(a.flags.c_contiguous)
                self.assertTrue(same(a, want))
        with self.assertRaisesRegex(TypeError, "not numeric"):
            smooth._columns({"x": pa.array(["a", "b"])}, {})

    @needs_polars
    def test_other_polars_columns_are_converted(self):
        cases = {
            "nulls": (pl.Series([1.0, None, 3.0]), [1.0, np.nan, 3.0]),
            "int64": (pl.Series([1, 2, 3]), [1.0, 2.0, 3.0]),
            "int with nulls": (pl.Series([1, None, 3], dtype=pl.Int32), [1.0, np.nan, 3.0]),
            "float32": (pl.Series([1.5, None], dtype=pl.Float32), [1.5, np.nan]),
            "bool": (pl.Series([True, False, None]), [1.0, 0.0, np.nan]),
            "chunks": (pl.concat([pl.Series([1.0, 2.0]), pl.Series([3.0])], rechunk=False), [1.0, 2.0, 3.0]),
        }
        for what, (col, want) in cases.items():
            with self.subTest(what):
                (a,), _ = smooth._columns({"x": col}, {})
                self.assertEqual(a.dtype, np.float64)
                self.assertTrue(a.flags.c_contiguous)
                self.assertTrue(same(a, want))
        with self.assertRaisesRegex(TypeError, "not numeric"):
            smooth._columns({"x": pl.Series(["a", "b"])}, {})
        with self.assertRaisesRegex(TypeError, "collect"):
            smooth.backtest(pl.DataFrame({"x": [1.0]}).lazy())


class SameResults(unittest.TestCase):
    """pandas (NaN), Polars and Arrow (nulls, or NaN) give bit-identical results."""

    def frames(self, x, v):
        nulls = [None if np.isnan(a) else float(a) for a in x]
        out = {}
        if pl is not None:
            out["polars nulls"] = pl.DataFrame({"x": pl.Series(nulls, dtype=pl.Float64), "v": v})
            out["polars NaN"] = pl.DataFrame({"x": x, "v": v})
        if pa is not None:
            out["arrow nulls"] = pa.table({"x": pa.array(nulls, type=pa.float64()), "v": v})
            out["arrow NaN"] = pa.table({"x": x, "v": v})
            out["record batch"] = pa.record_batch({"x": pa.array(nulls, type=pa.float64()), "v": pa.array(v)})
        return out

    @unittest.skipIf(pl is None and pa is None, "neither polars nor pyarrow is installed")
    def test_signals_on_both_engines(self):
        x, v = prices(seed=1)
        ref1 = smooth.backtest(pd.DataFrame({"x": x}), engine="python")
        ref3 = bands.backtest(pd.DataFrame({"x": x, "v": v}), engine="python")
        for what, data in self.frames(x, v).items():
            for engine in ENGINES:
                with self.subTest(what, engine=engine):
                    one = smooth.backtest(data, engine=engine)
                    three = bands.backtest(data, engine=engine)
                    self.assertTrue(same(values(one), values(ref1)))
                    self.assertTrue(same(values(three), values(ref3)))
                    warm = bands.live(engine=engine).warmup(data)
                    self.assertTrue(same(values(warm), values(ref3)))
                    self.assertTrue(same(smooth.live(engine=engine).warmup(data), ref1.to_numpy()))

    @needs_polars
    def test_polars_in_polars_out(self):
        x, v = prices(seed=2)
        df = pl.DataFrame({"x": x, "v": v})
        one = smooth.backtest(df)
        self.assertIsInstance(one, pl.Series)
        self.assertEqual(one.name, "smooth")
        three = bands.backtest(df)
        self.assertIsInstance(three, pl.DataFrame)
        self.assertEqual(three.columns, ["mid", "up", "dn"])
        self.assertIsInstance(bands.live().warmup(df), pl.DataFrame)

    @needs_arrow
    def test_arrow_in_arrow_out(self):
        x, v = prices(seed=3)
        for data in (pa.table({"x": x, "v": v}), pa.record_batch({"x": x, "v": v})):
            self.assertIsInstance(smooth.backtest(data), pa.Array)
            three = bands.backtest(data)
            self.assertIsInstance(three, pa.Table)
            self.assertEqual(three.column_names, ["mid", "up", "dn"])

    @needs_arrow
    def test_missing_column_names_the_alternatives(self):
        with self.assertRaisesRegex(KeyError, "did you mean 'xx'"):
            bands.backtest(pa.table({"xx": [1.0], "v": [1.0]}))


class Timestamps(unittest.TestCase):
    ZONES = ["UTC", NY, "Europe/London", "Asia/Kolkata", "Australia/Lord_Howe", "Pacific/Chatham"]

    def setUp(self):
        T = 400
        # whole seconds, so that every unit (down to Arrow's "s") holds them exactly
        self.us = np.floor(irregular_times(T, seed=5, start="2024-03-01") / 1e6) * 1e6
        self.x, _ = prices(T, seed=5)
        self.idx = pd.to_datetime(self.us.astype(np.int64), unit="us", utc=True)
        self.ref = clocked.backtest(pd.DataFrame({"x": self.x}, index=self.idx), engine="python")

    def check(self, data, what):
        for engine in ENGINES:
            with self.subTest(what, engine=engine):
                self.assertTrue(same(values(clocked.backtest(data, engine=engine)), values(self.ref)))
                self.assertTrue(same(values(clocked.live(engine=engine).warmup(data)), values(self.ref)))

    @needs_polars
    def test_polars_units_and_zones(self):
        for unit in ("ns", "us", "ms"):
            for tz in self.ZONES + [None]:
                t = pl.Series("t", self.us.astype(np.int64), dtype=pl.Int64).cast(pl.Datetime("us"))
                t = t.dt.cast_time_unit(unit)
                if tz is not None:
                    t = t.dt.replace_time_zone("UTC").dt.convert_time_zone(tz)
                self.check(pl.DataFrame([t, pl.Series("x", self.x)]), f"polars {unit} {tz}")

    @needs_arrow
    def test_arrow_units_and_zones(self):
        for unit, scale in (("s", 1_000_000), ("ms", 1000), ("us", 1), ("ns", 1)):
            for tz in self.ZONES + [None]:
                raw = self.us.astype(np.int64) // scale if unit != "ns" else self.us.astype(np.int64) * 1000
                t = pa.array(raw, type=pa.timestamp(unit, tz=tz))
                self.check(pa.table({"t": t, "x": self.x}), f"arrow {unit} {tz}")
        self.check(pa.table({"t": pa.array(self.us.astype(np.int64)), "x": self.x}), "integer us")

    @needs_arrow
    def test_sub_microsecond_floors_like_pandas(self):
        ns = np.array([-1501, -1, 0, 999, 1000, 1_700_000_000_000_000_999], dtype=np.int64)
        want = clocked.backtest(t=ns.astype("datetime64[ns]"), x=np.ones(len(ns)))
        got = clocked.backtest(pa.table({"t": pa.array(ns, type=pa.timestamp("ns", tz="Asia/Tokyo")),
                                         "x": np.ones(len(ns))}))
        self.assertTrue(same(values(got), values(want)))
        if pl is not None:
            got = clocked.backtest(pl.DataFrame({"t": pl.Series(ns).cast(pl.Datetime("ns", "Europe/Berlin")),
                                                 "x": np.ones(len(ns))}))
            self.assertTrue(same(values(got), values(want)))

    def bad_inputs(self):
        """(what, timestamp column builder, error regex) as for pandas."""
        back = self.us.astype(np.int64).copy()
        back[20] = back[19] - 1_000_000
        nulls = [None if i == 3 else int(u) for i, u in enumerate(self.us)]
        return back, nulls

    @needs_polars
    def test_polars_timestamps_are_validated(self):
        back, nulls = self.bad_inputs()
        with self.assertRaisesRegex(ValueError, "row 20"):
            clocked.backtest(pl.DataFrame({"t": pl.Series(back).cast(pl.Datetime("us", NY)), "x": self.x}))
        with self.assertRaisesRegex(ValueError, "NaT"):
            clocked.backtest(pl.DataFrame({"t": pl.Series(nulls).cast(pl.Datetime("us", NY)), "x": self.x}))
        with self.assertRaisesRegex(ValueError, "whole microseconds"):
            clocked.backtest(pl.DataFrame({"t": pl.Series(nulls, dtype=pl.Int64), "x": self.x}))
        with self.assertRaisesRegex(KeyError, "timestamp input `t`"):
            clocked.backtest(pl.DataFrame({"x": self.x}))

    @needs_arrow
    def test_arrow_timestamps_are_validated(self):
        back, nulls = self.bad_inputs()
        with self.assertRaisesRegex(ValueError, "row 20"):
            clocked.backtest(pa.table({"t": pa.array(back, type=pa.timestamp("us", tz=NY)), "x": self.x}))
        with self.assertRaisesRegex(ValueError, "NaT"):
            clocked.backtest(pa.table({"t": pa.array(nulls, type=pa.timestamp("us", tz=NY)), "x": self.x}))
        with self.assertRaisesRegex(ValueError, "whole microseconds"):
            clocked.backtest(pa.table({"t": pa.array(nulls, type=pa.int64()), "x": self.x}))
        live = clocked.live()
        live.warmup(pa.table({"t": pa.array(self.us[:50].astype(np.int64), type=pa.timestamp("us")),
                              "x": self.x[:50]}))
        with self.assertRaisesRegex(ValueError, "backwards"):
            live.warmup(pa.table({"t": pa.array(self.us[10:20].astype(np.int64), type=pa.timestamp("us")),
                                  "x": self.x[10:20]}))


class Strategies(unittest.TestCase):
    """A strategy with sessions: the same bars and trades from every input kind,
    on both engines, in backtest and in warmup. Results are always pandas."""

    def setUp(self):
        idx = pd.date_range("2024-03-01 14:30", periods=24 * 60, freq="h", tz="UTC")
        c = 100 + np.cumsum(np.random.default_rng(6).normal(0, 0.3, len(idx)))
        self.ohlc = {"open": c, "high": c + 0.2, "low": c - 0.2, "close": c}
        self.idx = idx
        self.ref = sessions.backtest(pd.DataFrame(self.ohlc, index=idx), engine="python")

    def inputs(self):
        out = {}
        if pl is not None:
            for tz in ("UTC", NY, "Asia/Tokyo"):
                us = self.idx.as_unit("us").asi8  # built from integers: polars needs pyarrow to read pandas
                t = pl.Series("t", us).cast(pl.Datetime("us", "UTC")).dt.convert_time_zone(tz)
                out[f"polars {tz}"] = pl.DataFrame([t] + [pl.Series(k, v) for k, v in self.ohlc.items()])
        if pa is not None:
            for unit in ("s", "ns"):
                t = pa.array(self.idx.tz_convert("Europe/London"), type=pa.timestamp(unit, tz="Europe/London"))
                out[f"arrow {unit}"] = pa.table({"t": t, **self.ohlc})
        return out

    @unittest.skipIf(pl is None and pa is None, "neither polars nor pyarrow is installed")
    def test_same_bars_and_trades(self):
        self.assertGreater(len(self.ref.trades), 10)
        cols = [c for c in self.ref.trades.columns if not c.endswith("_time")]
        for what, data in self.inputs().items():
            for engine in ENGINES:
                for how, res in (("backtest", sessions.backtest(data, engine=engine)),
                                 ("warmup", sessions.live(engine=engine).warmup(data))):
                    with self.subTest(what, engine=engine, how=how):
                        self.assertIsInstance(res.bars, pd.DataFrame)
                        self.assertEqual(list(res.bars.columns), list(self.ref.bars.columns))
                        self.assertTrue(same(res.bars.to_numpy(), self.ref.bars.to_numpy()))
                        pd.testing.assert_frame_equal(res.trades[cols].reset_index(drop=True),
                                                      self.ref.trades[cols].reset_index(drop=True))
                        self.assertEqual(res.stats()["trades"], self.ref.stats()["trades"])


class Optional(unittest.TestCase):
    def test_weir_works_without_polars_or_pyarrow(self):
        code = textwrap.dedent(f"""
            import sys
            sys.modules["polars"] = None      # make both libraries unimportable
            sys.modules["pyarrow"] = None
            sys.path.insert(0, {os.path.join(HERE, "..", "python")!r})
            import numpy as np, pandas as pd, weir
            from weir import Price, ema, signal

            @signal
            def s(x: Price) -> Price:
                return ema(x, 2)

            out = s.backtest(pd.DataFrame({{"x": [1.0, 2.0, 3.0]}}))
            assert isinstance(out, pd.Series), type(out)
            assert np.allclose(s.backtest(x=np.array([1.0, 2.0, 3.0])), out.to_numpy())
            assert "polars" not in [m for m in sys.modules if sys.modules[m] is not None]
            print("ok")
        """)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.strip(), "ok")

    def test_importing_weir_does_not_import_them(self):
        code = (f"import sys; sys.path.insert(0, {os.path.join(HERE, '..', 'python')!r}); import weir; "
                "print('polars' in sys.modules, 'pyarrow' in sys.modules)")
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.split(), ["False", "False"])


if __name__ == "__main__":
    unittest.main()
