"""Tracked datasets and the trial ledger (design 0027, §7.1): fingerprints, the same bits, what is a trial, the pooled
maxima against the joint draws, the statistics against a plain reference, the files' integrity, and the calibration.

Everything runs on synthetic data in temporary directories, with sockets disabled: nothing leaves the machine."""

import contextlib
import datetime as dt
import hashlib
import io
import json
import math
import multiprocessing
import os
import pickle
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import warnings
from statistics import NormalDist
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import weir  # noqa: E402
from weir import (Orders, Price, Ratio, WeirWarning, Weights, cs_rank, ema, lag, ledger, notional, overfitting,  # noqa: E402
                  portfolio, signal, strategy, sums, where)

DRAWS = ledger.DRAWS
ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
_PATCH = None


def setUpModule():
    global _PATCH

    def refused(*a, **k):
        raise AssertionError("the ledger opened a socket")
    _PATCH = mock.patch.object(socket, "socket", refused)
    _PATCH.start()


def tearDownModule():
    _PATCH.stop()


# --- data and programs ---------------------------------------------------------------------------------------------
def bars(n=400, seed=0, start="2020-01-01", freq="D"):
    close = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.01, n)))
    open_ = np.r_[100.0, close[:-1]]
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * 1.003,
                         "low": np.minimum(open_, close) * 0.997, "close": close, "volume": np.full(n, 1000.0)},
                        index=pd.date_range(start, periods=n, freq=freq, name="time"))


def panel(n=300, names=("A", "B", "C")):
    return pd.concat({k: bars(n, seed=j) for j, k in enumerate(names)}, names=["instrument"]).swaplevel().sort_index()


def make(fast=5, slow=20, sleeves=None):
    if fast < 0:
        raise ValueError("no such window")

    @strategy(size=notional(5_000), capital=10_000, sleeves=sleeves)
    def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
        up = ema(close, fast) > ema(close, slow)
        return Orders(entry=where(up, 1.0, -1.0), when_in_position="reverse")
    return rules


def flat():
    @strategy(size=notional(5_000), capital=10_000)
    def never(open: Price, high: Price, low: Price, close: Price) -> Orders:
        return Orders(entry=close < 0.0)
    return never


def score_of(n=5):
    @signal
    def momentum(close: Price) -> Ratio:
        return close / lag(close, n) - 1.0
    return momentum


def book():
    @portfolio(capital=10_000)
    def pf(open: Price, close: Price) -> Weights:
        return Weights(cs_rank(close / lag(close, 5)) / 4.0, rebalance=True)
    return pf


def named(n, unit) -> str:
    """``n`` of ``unit`` as this pandas spells it: before 2.2, the ends of months, quarters and years are M, Q and Y."""
    try:
        pd.tseries.frequencies.to_offset(unit)
    except ValueError:
        unit = re.sub("^([MQY])E", r"\1", unit)
    return f"{n}{unit}"


@contextlib.contextmanager
def seen(code=None):
    """The messages of Weir's warnings, or of one code's."""
    out = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield out
    out += [str(w.message) for w in caught if issubclass(w.category, WeirWarning)
            and (code is None or str(w.message).startswith(code))]


class Case(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.path = os.path.join(self.dir, "bars.pkl")
        self.side = self.path + ".weir"
        self.addCleanup(ledger._OPEN.clear)  # nothing of this test is recognised in the next

    def write(self, df):
        df.to_pickle(self.path)

    def open(self, df=None, **kw):
        if df is not None:
            self.write(df)
        kw.setdefault("loader", pd.read_pickle)
        return weir.dataset(self.path, **kw)

    def track(self, df=None, **kw):
        kw = {"freq": "D", "periods": 365, "who": "ab", **kw}
        return self.open(bars() if df is None else df, track=True, **kw)

    def lines(self):
        with open(os.path.join(self.side, "ledger.jsonl"), "rb") as f:
            return f.read().splitlines(keepends=True)

    def last(self, data=None):
        """``ledger-last.json``, or put it there."""
        path = os.path.join(self.side, "ledger-last.json")
        if data is not None:
            with open(path, "wb") as f:
                f.write(data)
        with open(path, "rb") as f:
            return f.read()

    def put_lines(self, lines):
        with open(os.path.join(self.side, "ledger.jsonl"), "wb") as f:
            f.write(b"".join(lines))


# --- a plain reference -----------------------------------------------------------------------------------------------
_N, _GAMMA = NormalDist(), 0.5772156649015329


def draws_of(seed, start):
    return np.random.Generator(np.random.Philox(key=np.array([seed, int(start) % 2 ** 64], dtype=np.uint64))).standard_normal(
        DRAWS, dtype=np.float32)


def joint_maxima(trials, seed, block=1, grid=None, first=None):
    """The maxima over every trial at once, §4.6 written plainly: one matrix of the grid's periods."""
    grid = sorted({t for us, _ in trials for t in us}) if grid is None else list(grid)
    at = {t: i for i, t in enumerate(grid)}
    p0 = 0 if first is None else at[first]
    Z = np.zeros((len(grid), len(trials)))
    for n, (us, r) in enumerate(trials):
        z = (r - r.mean()) / (r.std(ddof=1) * math.sqrt(len(r) * (len(r) - 1)))
        for t, x in zip(us, z):
            i = at[t]
            Z[p0 + (i - p0) // block * block, n] += x
    G = np.stack([draws_of(seed, t) for t in grid])
    return (G.T.astype(np.float64) @ Z).max(axis=1)


def reference(trials, chosen, M):
    """§4.6's figures from the matrix of distinct trials."""
    sr = np.array([r.mean() / r.std(ddof=1) for _, r in trials])
    n, V = len(sr), np.var(sr, ddof=1)

    def e(k):
        return (1 - _GAMMA) * _N.inv_cdf(1 - 1 / k) + _GAMMA * _N.inv_cdf(1 - 1 / (k * math.e))

    r = trials[chosen][1]
    s, T, d = r.mean() / r.std(ddof=1), len(r), r - r.mean()
    skew, kurt = (d ** 3).mean() / (d ** 2).mean() ** 1.5, (d ** 4).mean() / (d ** 2).mean() ** 2

    def psr(against):
        return _N.cdf((s - against) * math.sqrt(T - 1) / math.sqrt(1 - skew * s + (kurt - 1) / 4 * s * s))

    lo, hi, target = 2.0, float(n), M.mean()
    if target <= math.sqrt(V) * e(2):
        lo = hi = 1.0
    elif target >= math.sqrt(V) * e(n):
        lo = hi
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if math.sqrt(V) * e(max(mid, 1.0001)) < target else (lo, mid)
    return {"n_ledger": n, "V_ledger": V, "dsr_ledger": psr(math.sqrt(V) * e(n)), "dsr_eff_ledger": psr(M.mean()),
            "n_eff_ledger": (lo + hi) / 2, "p_max_ledger": (1 + (M >= s).sum()) / (len(M) + 1)}


def by_hand(ds, kind, trials, block=1, **line):
    """Record hand-made returns as one run, as the entry points would."""
    rec = ledger._Recorder(ds, None, {})
    rows = np.array([ledger._row(None, None, t) for t in trials], dtype=ledger._ROW)
    rec._write(kind, "returns", [t for t, r in zip(trials, rows) if r["counted"]], block,
               rows=(rows, [None] * len(rows), [{"n": i} for i in range(len(rows))]), **line)
    return rec


def pooled(case, pool="returns"):
    return np.fromfile(os.path.join(case.side, "maxima", f"{pool}.f32"), dtype="<f4")


def seed_of(ds):
    return int(ds._manifest["seed"], 16)


# =====================================================================================================================
class Fingerprints(Case):
    def fp(self, frame):
        return ledger._Rows.of(frame, "x").fingerprint()

    def test_by_hand(self):
        df = pd.DataFrame({"b": [1.0, float("nan")], "a": [2, 3]},
                          index=pd.DatetimeIndex(["1970-01-01 00:00:01", "1970-01-01 00:00:02"]))
        def part(b):
            return struct.pack("<Q", len(b)) + b
        def text(x):
            return b"s" + struct.pack("<Q", len(x.encode())) + x.encode()
        nan = struct.pack("<Q", 0x7FF8000000000000)
        want = (part(struct.pack("<2q", 1_000_000, 2_000_000)) + part(b"a") + part(struct.pack("<2d", 2, 3))
                + part(b"b") + part(struct.pack("<d", 1) + nan))
        self.assertEqual(self.fp(df), hashlib.sha256(want).hexdigest())
        idx = pd.MultiIndex.from_arrays([df.index, ["Z", "é"]])
        words = pd.DataFrame({"w": ["é", None]}, index=df.index, dtype=object)
        self.assertEqual(self.fp(words), hashlib.sha256(part(struct.pack("<2q", 1_000_000, 2_000_000)) + part(b"w")
                                                        + part(text("é") + b"-")).hexdigest())
        want = (part(struct.pack("<2q", 1_000_000, 2_000_000)) + part(struct.pack("<2i", 0, 1))
                + part(text("Z") + text("é")) + part(b"a") + part(struct.pack("<2d", 2, 3)) + part(b"b")
                + part(struct.pack("<d", 1) + nan))
        self.assertEqual(self.fp(df.set_axis(idx)), hashlib.sha256(want).hexdigest())

    def test_what_keeps_it(self):
        df = bars(50)
        df.iloc[3, 3] = float("nan")
        df["note"] = ["x"] * 25 + ["é"] * 25
        want = self.fp(df)
        other = df.copy()
        payload = np.frombuffer(struct.pack("<Q", 0xFFF8000000000123), dtype="<f8")[0]
        values = other["close"].to_numpy(copy=True)
        values[3] = payload
        self.assertEqual(self.fp(other.assign(close=values)), want)
        self.assertEqual(self.fp(df[df.columns[::-1]]), want)
        self.assertEqual(self.fp(pickle.loads(pickle.dumps(df))), want)
        self.assertEqual(self.fp(df.set_axis(df.index.tz_localize("UTC").tz_convert("Asia/Tokyo"))), want)
        self.assertEqual(self.fp(df.set_axis(df.index.as_unit("ns"))), want)
        long = panel(20)
        self.assertEqual(self.fp(long), self.fp(long.set_axis(long.index.set_levels(
            pd.CategoricalIndex(long.index.levels[1]), level=1))))

    def test_other_libraries(self):
        df = bars(50)
        want = self.fp(df)
        with contextlib.suppress(ImportError):
            import pyarrow as pa
            table = pa.Table.from_pandas(df.reset_index(), preserve_index=False)
            self.assertEqual(self.fp(table), want)
            self.assertEqual(self.fp(table.cast(pa.schema([f if f.name != "time" else pa.field("time", pa.timestamp("ms"))
                                                           for f in table.schema]))), want)
        with contextlib.suppress(ImportError):
            import polars as pl
            self.assertEqual(self.fp(pl.DataFrame({c: df.reset_index()[c].to_numpy() for c in df.reset_index()})), want)

    def test_what_changes_it(self):
        df = panel(20)
        base = self.fp(df)
        bit = df.copy()
        bit.iloc[7, 3] = np.nextafter(bit.iloc[7, 3], 1e9)
        times = df.index.get_level_values(0).to_series().reset_index(drop=True)
        times[5] += pd.Timedelta("1us")
        moved = df.set_axis(pd.MultiIndex.from_arrays([times, df.index.get_level_values(1)]))
        for name, other in {"one bit": bit, "a renamed column": df.rename(columns={"close": "Close"}),
                            "a microsecond": moved, "float32": df.astype("float32"),
                            "a relabelled instrument": df.rename(index={"C": "D"}, level=1),
                            "a row gone": df.iloc[:-1]}.items():
            with self.subTest(name):
                self.assertNotEqual(self.fp(other), base)

    def test_different_text_is_different(self):
        index = pd.date_range("2024-01-01", periods=2)
        columns = (["x", None], ["x", "None"], ["x", "nan"], ["x", ""], ["x\0y", "z"], ["x", "y\0z"], ["x\0", "yz"],
                   ["-", "x"], [None, "x"], ["1", "x"], [1, "x"])
        prints = [self.fp(pd.DataFrame({"w": pd.Series(c, index=index, dtype=object)})) for c in columns]
        self.assertEqual(len(set(prints)), len(columns))
        blank = [self.fp(pd.DataFrame({"w": pd.Series(["x", v], index=index, dtype=object)}))
                 for v in (None, float("nan"), pd.NA, pd.NaT)]
        self.assertEqual(set(blank), {prints[0]})  # a missing value is one, whatever stands for it
        with contextlib.suppress(ImportError):
            import pyarrow as pa
            for c, want in zip(columns[:-1], prints):
                self.assertEqual(self.fp(pa.table({"time": index, "w": pa.array(c, pa.string())})), want)
        with contextlib.suppress(ImportError):
            import polars as pl
            for c, want in zip(columns[:-1], prints):
                self.assertEqual(self.fp(pl.DataFrame({"time": index.to_numpy(), "w": pl.Series(c, dtype=pl.String)})),
                                 want)
        names = [("x\0y", "z"), ("x", "y\0z"), ("1", "2"), (1, 2), (1, "1"), ("1", "1 ")]
        self.assertEqual(len({self.fp(pd.DataFrame({"close": [1.0, 2.0]}, index=pd.MultiIndex.from_arrays(
            [index, pd.Index(n, dtype=object)]))) for n in names}), len(names))

    def test_a_slice_holds_nothing_else(self):
        """A panel's slice keeps no label of the rows it left out."""
        rows = ledger._Rows.of(panel(20), "x")
        cut = rows.cut((rows.us < rows.us[30]) & (rows.instruments != "B"))
        self.assertEqual(list(cut.frame.index.levels[1]), ["A", "C"])
        self.assertEqual(cut.frame.index.levels[0].max(), cut.frame.index.get_level_values(0).max())
        self.assertEqual(cut.fingerprint(), ledger._Rows.of(cut.frame, "x").fingerprint())


def other_times(index) -> dict:
    """The same days as other types of index: what ``clock.time_index`` reads."""
    out = {"datetimes": pd.Index([t.to_pydatetime() for t in index], dtype=object, name=index.name),
           "dates": pd.Index([t.date() for t in index], dtype=object, name=index.name),
           "periods": index.to_period("D"), "nanoseconds": index.as_unit("ns")}
    with contextlib.suppress(ImportError):
        import pyarrow as pa
        out["arrow"] = pd.Index(pd.array(index, dtype=pd.ArrowDtype(pa.timestamp("us"))), name=index.name)
        out["arrow dates"] = pd.Index(pd.array([t.date() for t in index], dtype=pd.ArrowDtype(pa.date32())),
                                      name=index.name)
    return out


# =====================================================================================================================
class SameBits(Case):
    def equal(self, a, b):
        if isinstance(a, (pd.Series, pd.DataFrame)):
            (pd.testing.assert_series_equal if isinstance(a, pd.Series) else pd.testing.assert_frame_equal)(
                a, b, check_exact=True)
            return
        pd.testing.assert_frame_equal(a.bars, b.bars, check_exact=True)
        pd.testing.assert_series_equal(a.equity, b.equity, check_exact=True)
        pd.testing.assert_frame_equal(a.trades, b.trades, check_exact=True)

    def test_backtests(self):
        one, many = bars(), panel()
        for name, df, prog in (("signal", one, score_of()), ("panel signal", many, score_of()), ("strategy", one, make()),
                               ("sleeves", many, make(sleeves=3)), ("portfolio", many, book()),
                               ("one-instrument portfolio", one, book())):
            ds = self.track(df)
            before = len(self.lines())
            for engine in ENGINES:
                with self.subTest(name, engine=engine):
                    self.equal(prog.backtest(ds, engine=engine), prog.backtest(ds.frame(), engine=engine))
                    self.equal(prog.backtest(ds, engine=engine), prog.backtest(df, engine=engine))
            self.assertEqual(len(self.lines()) - before, 4 * len(ENGINES))  # the plain frames are recognised
            shutil.rmtree(self.side)

    def test_other_frames(self):
        """A Polars or Arrow dataset runs as that frame does, and its trial is the pandas one's."""
        df = bars()
        want = ledger._Recorder(self.track(df), make(), {}).grid.returns(make().backtest(df).equity)
        shutil.rmtree(self.side)
        kinds = {}
        with contextlib.suppress(ImportError):
            import pyarrow as pa
            kinds["arrow"] = pa.Table.from_pandas(df.reset_index(), preserve_index=False)
        with contextlib.suppress(ImportError):
            import polars as pl
            kinds["polars"] = pl.DataFrame({c: df.reset_index()[c].to_numpy() for c in df.reset_index()})
        for name, frame in kinds.items():
            with self.subTest(name):
                ds = weir.dataset(self.path, track=True, freq="D", periods=365, who="ab", loader=lambda p, f=frame: f)
                self.equal(make().backtest(ds), make().backtest(frame))
                self.assertIs(type(ds.frame()), type(frame))
                got = ds.ledger.trials().iloc[0]
                self.assertEqual(got["returns"], hashlib.sha256(want[1].tobytes()).hexdigest()[:16])
                self.assertEqual(got["periods"], len(want[1]))
                weir.sweep(make, ds, grid={"fast": [5]}, workers=1, freq=None)
                self.assertEqual(ds.ledger.trials()["returns"].nunique(), 1)
                shutil.rmtree(self.side)

    def test_sweeps(self):
        ds = self.track(bars(2000, freq="6h"))
        for how in ({"periods": 365, "freq": "D"}, {}):
            for workers in (1, 2, "threads:2"):
                with self.subTest(workers=workers, **how):
                    kw = {"grid": {"fast": [3, 5, 9], "slow": [20, 40]}, "workers": workers, **how}
                    a, b = weir.sweep(make, ds, **kw), weir.sweep(make, ds.frame(), **kw)
                    pd.testing.assert_frame_equal(a.table, b.table, check_exact=True)
                    pd.testing.assert_frame_equal(a.returns, b.returns, check_exact=True)
        # whatever the sweep's own periods, the ledger's are the dataset's: six distinct trials
        self.assertEqual(ds.ledger.stats()["n_ledger"], 6)
        for s in ({"fast": 3, "slow": 20}, {"fast": 9, "slow": 40}):  # a backtest of a setting is the same trial
            make(**s).backtest(ds)
        self.assertEqual(ds.ledger.stats()["n_ledger"], 6)
        self.assertEqual(ds.ledger.stats()["n_all"], 6)

    def test_the_grids_returns_are_stats_own(self):
        """The period returns on the grid are ``weir.sweep``'s, bit for bit, ruined accounts included."""
        from weir.sweep import _period_map, _ruin_returns, period_returns
        rng = np.random.default_rng(3)
        for freq in ("D", "B", "W", "7h", "MS", None):
            for ruined in (False, True):
                with self.subTest(freq=freq, ruined=ruined):
                    idx = pd.date_range("2020-01-01 05:00", periods=900, freq="5h")
                    e = pd.Series(1000 + np.cumsum(rng.normal(0, 5, 900)), index=idx)
                    e.iloc[:3] = np.nan
                    if ruined:
                        e.iloc[600:] -= 5000
                    want = period_returns(e, freq)
                    if ruined:
                        want = _ruin_returns(want, e, _period_map(idx, freq))
                    origin = ledger._start_of_day(int(idx.as_unit("us").asi8[0]), None)
                    us, r = ledger._Grid(freq, origin).returns(e)
                    want = want[np.isfinite(want)]
                    np.testing.assert_array_equal(r, want.to_numpy())
                    np.testing.assert_array_equal(us, want.index.as_unit("us").asi8)

    def test_public_statistics_are_unchanged(self):
        """The ledger's helpers leave 0017's draws alone: figures recorded before it existed."""
        R = np.random.default_rng(5).normal(0.0003, 0.01, (400, 12))
        X, _, _, mom = overfitting._prepare(R)
        got = overfitting._null_maxima(X, draws=1000, block=1, seed=3, moments=mom)
        rng, want = np.random.default_rng(3), []
        Z = (X - X.mean(0)) / (X.std(0, ddof=1) * math.sqrt(400 * 399))
        for _ in range(2):
            want.append((rng.standard_normal((500, 400), dtype=np.float32) @ Z.astype(np.float32)).max(axis=1))
        np.testing.assert_allclose(got, np.concatenate(want), atol=1e-6)


# =====================================================================================================================
class Counting(Case):
    def test_repeats_count_once(self):
        ds = self.track()
        make().backtest(ds)
        make().backtest(ds)
        got = ds.ledger.stats()
        self.assertEqual((got["n_ledger"], got["n_all"], got["looks"]), (1, 1, 2))

    def test_programs_that_trade_alike_are_one_trial(self):
        ds = self.track()

        def twin(x):
            @strategy(size=notional(5_000), capital=10_000)
            def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
                return Orders(entry=where(ema(close, 5) > ema(close, 20), x, -x),
                              when_in_position="reverse")
            return rules
        weir.sweep(twin, ds, grid={"x": [1.0, 2.0]}, workers=1)
        got = ds.ledger.stats()
        self.assertEqual((got["n_ledger"], got["n_all"]), (1, 2))

    def test_the_64_bit_fingerprint_never_merges(self):
        """Trials are told apart by the sha256 of their returns: a collision of 0017's fingerprint changes nothing."""
        ds = self.track()
        with mock.patch.object(overfitting, "_fingerprints", lambda R: np.zeros(R.shape[1], dtype=np.uint64)), \
                mock.patch("weir.sweep._ir_fingerprint", lambda text: 7):
            for f in (3, 5, 9):
                make(f).backtest(ds)
            self.assertEqual(ds.ledger.stats()["n_ledger"], 3)
            self.assertEqual(ds.ledger.stats()["n_all"], 3)

    def test_a_sweep_is_one_line(self):
        ds = self.track()
        before = len(self.lines())
        sw = weir.sweep(make, ds, grid={"fast": [3, 4, 5, 6, -1], "slow": [20, 25, 30, 40]}, workers=1, freq="D")
        self.assertEqual(len(self.lines()) - before, 1)
        sw.result(3), sw.curve(int(sw.best().name)), sw.program(2)
        sw.walk_forward(train=100, test=50)
        sw.random_entry_control(runs=3, sample=4, workers=1)
        self.assertEqual(len(self.lines()) - before, 1)
        tr = ds.ledger.trials()
        self.assertEqual(len(tr), 20)
        failed = tr["error"].notna()
        self.assertEqual(int(failed.sum()), 4)
        self.assertIn("no such window", tr["error"][failed].iloc[0])
        self.assertFalse(tr["counted"][failed].any())
        got = ds.ledger.stats()
        self.assertEqual((got["n_ledger"], got["n_all"], got["looks"]), (16, 20, 1))
        with np.load(os.path.join(self.side, "runs", "000002.npz"), allow_pickle=False) as z:
            self.assertEqual(z["parameters"].tolist(), ["fast", "slow"])
            self.assertEqual(z["settings"][5].tolist(), ["4", "25"])

    def test_what_is_not_counted(self):
        ds = self.track(panel())
        score_of().backtest(ds)  # a signal without a score: a run, with no Sharpe ratio
        got = ds.ledger.stats()
        self.assertEqual((got["n_ledger"], got["n_all"], got["looks"]), (0, 1, 1))
        self.assertTrue(math.isnan(got["p_max_ledger"]))
        shutil.rmtree(self.side)
        ds = self.track()
        flat().backtest(ds)
        got = ds.ledger.stats()
        self.assertEqual((got["n_ledger"], got["n_all"]), (0, 1))
        before = self.lines()
        with self.assertRaises(KeyError):
            make().backtest(self.track(bars().drop(columns="low")))
        self.assertEqual([json.loads(x)["kind"] for x in self.lines()[len(before):]], ["revise"])
        ds = self.open(bars())
        before = self.lines()
        with self.assertRaises(ValueError):
            weir.sweep(make, ds, grid={"fast": [3, -1]}, workers=1, errors="raise")
        self.assertEqual(self.lines(), before)

    def test_the_random_entry_control_adds_no_trials(self):
        ds = self.track()
        make().backtest(ds)
        n = len(self.lines())
        weir.research.random_entry_control(make(), ds, runs=300)
        self.assertEqual(len(self.lines()) - n, 1)  # its real backtest: a repeat
        got = ds.ledger.stats()
        self.assertEqual((got["n_ledger"], got["n_all"], got["looks"]), (1, 1, 2))

    def test_fragilitys_stresses_are_not_trials(self):
        ds = self.track(panel(), freq="B")
        rep = weir.research.fragility(make(sleeves=3), ds, costs=(2,), control=2, workers=1)
        rep.result("baseline")
        got = ds.ledger.stats()
        self.assertEqual((got["n_ledger"], got["n_all"], got["looks"]), (1, 1, 1))
        self.assertEqual(rep.table.at["baseline", "sharpe"],
                         weir.research.fragility(make(sleeves=3), ds.frame(), costs=(2,), workers=1)
                         .table.at["baseline", "sharpe"])

    def test_a_factorys_own_backtests_are_not_trials(self):
        ds = self.track()

        def factory(fast):
            make(fast + 1).backtest(ds)
            return make(fast)
        for workers in (1, "threads:2", *([2] if sys.platform.startswith("linux") else [])):  # spawn can't send a closure
            n = len(self.lines())
            weir.sweep(factory, ds, grid={"fast": [3, 5]}, workers=workers)
            self.assertEqual(len(self.lines()) - n, 1)
        self.assertEqual(ds.ledger.stats()["n_ledger"], 2)
        n = len(self.lines())  # a sweep of other data is no cover: what its factory runs on this data is recorded
        weir.sweep(factory, bars(seed=9), grid={"fast": [3, 5]}, workers=1)
        self.assertEqual(len(self.lines()) - n, 2)

    def test_scores_have_pools_of_their_own(self):
        df = panel(200, names=tuple("ABCDEF"))
        ds = self.track(df)
        wide = df["close"].unstack()
        for h in (1, 5):
            weir.sweep(score_of, ds, grid={"n": [3, 5, 8]}, workers=1,
                       score=weir.research.ic_series(wide.shift(-h) / wide - 1, horizon=h))
        book().backtest(ds)
        self.assertEqual(sorted(os.listdir(os.path.join(self.side, "maxima"))),
                         ["ic_h1.f32", "ic_h5.f32", "returns.f32"])
        self.assertEqual(ds.ledger.stats()["n_ledger"], 1)
        self.assertEqual(ds.ledger.stats(measure="ic_h5")["n_ledger"], 3)
        self.assertEqual(ds.ledger.stats(measure="ic_h5")["n_all"], ds.ledger.stats()["n_all"])
        with self.assertRaisesRegex(ValueError, "'ic_h1', 'ic_h5', 'returns'"):
            ds.ledger.stats(measure="nope")

    def test_tags_and_programs(self):
        ds = self.track()
        trend = self.open(tag="trend")
        make(3).backtest(ds)
        for f in (5, 9):
            make(f).backtest(trend)
        got = ds.ledger.stats(tag="trend")
        self.assertEqual((got["tag"], got["n_ledger"], got["n_all"], got["looks"]), ("trend", 2, 2, 2))
        self.assertTrue(math.isnan(got["p_max_ledger"]) and math.isnan(got["n_eff_ledger"]))
        self.assertFalse(math.isnan(got["dsr_ledger"]))
        self.assertEqual(ds.ledger.stats()["n_ledger"], 3)
        self.assertEqual(ds.ledger.stats(make(9))["program"], ds.ledger.trials()["program"].iloc[2])
        with self.assertRaisesRegex(ValueError, "no counted trial of `rules`"):
            ds.ledger.stats(make(11))
        with self.assertRaisesRegex(ValueError, "no run in the ledger has the tag"):
            ds.ledger.stats(tag="other")


# =====================================================================================================================
class Statistics(Case):
    def trials(self, ds, n, seed=0, a=0, b=None, rho=0.5):
        """Hand-made trials on the grid's periods [a, b)."""
        us = ds._grid().labels(ds._rows.us)[a:b]
        rng = np.random.default_rng(seed)
        common = rng.normal(0, 0.01, len(us))
        return [(us, math.sqrt(rho) * common + math.sqrt(1 - rho) * rng.normal(0.0002, 0.01, len(us)))
                for _ in range(n)]

    def test_the_pool_is_the_joint_draws(self):
        """Runs in any order, repeats, one-trial runs and views: the pooled maxima are those of one matrix of every
        trial, at every block size."""
        for block in (1, 10):
            with self.subTest(block=block):
                ds = self.track(bars(300), block=block)
                runs = [self.trials(ds, 40, 1, rho=0.9), self.trials(ds, 1, 2), self.trials(ds, 7, 3, 113, 240),
                        self.trials(ds, 1, 4, 55), self.trials(ds, 40, 1, rho=0.9)]
                every = [t for run in runs[:4] for t in run]
                labels = ds._grid().labels(ds._rows.us).tolist()
                want = joint_maxima(every, seed_of(ds), block, labels, labels[0])
                for order in ([0, 1, 2, 3, 4], [3, 4, 2, 1]):
                    for k in order:
                        by_hand(ds, "sweep", runs[k])
                    np.testing.assert_allclose(pooled(self), want, atol=1e-6)
                    shutil.rmtree(os.path.join(self.side, "maxima"))
                with seen():
                    self.assertEqual(ds.ledger.stats()["n_ledger"], 49)
                shutil.rmtree(self.side)

    def test_a_views_run_uses_its_own_periods(self):
        ds = self.track(bars(1200, freq="8h"), block=7)
        view = ds.between("2020-03-05 08:00", "2020-11-02")
        got = []
        for d in (ds, view):
            res = make().backtest(d)
            got.append(d._grid().returns(res.equity))
        labels = ds._grid().labels(ds._rows.us).tolist()
        self.assertLessEqual(set(got[1][0].tolist()), set(labels))
        np.testing.assert_allclose(pooled(self), joint_maxima(got, seed_of(ds), 7, labels, labels[0]), atol=1e-6)
        tr = ds.ledger.trials()
        self.assertEqual(tr["periods"].tolist(), [399, len(got[1][1])])
        self.assertTrue(np.isfinite(tr["sharpe"]).all())
        self.assertEqual(ds.ledger.stats(make())["periods"], 399)  # the program's longest
        self.assertEqual(json.loads(self.lines()[2])["from"], "2020-03-05T08:00:00.000000Z")

    def test_the_grid_grows(self):
        """Rows appended to the file leave every period's multipliers and the stored maxima as they were."""
        for block in (1, 4):
            with self.subTest(block=block):
                whole = bars(420)
                ds = self.track(whole.iloc[:301], block=block)
                make().backtest(ds)
                first, kept = ds._grid().returns(make().backtest(ds).equity), pooled(self)
                mult = ledger._multipliers(seed_of(ds))
                starts = ledger._block_starts(first[0], block, **(ds._blocks("returns", block) or
                                                                  {"grid": None, "first": 0}))
                before = mult.rows(np.unique(starts)).copy()
                with seen() as said:
                    ds = self.open(whole)
                self.assertEqual(said, [])  # rows added at the end aren't a revision
                self.assertEqual(json.loads(self.lines()[-1])["change"], "appended")
                np.testing.assert_array_equal(pooled(self), kept)
                res = make(9).backtest(ds)
                second = ds._grid().returns(res.equity)
                ledger._MULTIPLIERS.clear()
                again = ledger._block_starts(first[0], block, **(ds._blocks("returns", block) or
                                                                 {"grid": None, "first": 0}))
                np.testing.assert_array_equal(again, starts)
                np.testing.assert_array_equal(ledger._multipliers(seed_of(ds)).rows(np.unique(starts)), before)
                labels = ds._grid().labels(ds._rows.us).tolist()
                np.testing.assert_allclose(pooled(self), joint_maxima([first, second], seed_of(ds), block, labels,
                                                                      labels[0]), atol=1e-6)
                shutil.rmtree(self.side)

    def test_known_answers(self):
        ds = self.track(bars(300))
        a, b, c = self.trials(ds, 30, 1), self.trials(ds, 5, 2, 100, 220), self.trials(ds, 1, 3)
        by_hand(ds, "sweep", a)
        by_hand(ds, "sweep", b + a[:3])  # with repeats
        by_hand(ds, "backtest", c)
        every = a + b + c
        M = joint_maxima(every, seed_of(ds))
        sr = [r.mean() / r.std(ddof=1) for _, r in every]
        got = ds.ledger.stats()
        for k, v in reference(every, int(np.argmax(sr)), M).items():
            self.assertAlmostEqual(got[k], v, delta=1e-5 * max(1, abs(v)) if k != "p_max_ledger" else 2e-4, msg=k)
        self.assertEqual(got["looks"], 3)
        # a chosen trial, on the view: with the length and the moments of its own periods
        k = 30 + int(np.argmax(sr[30:35]))
        read = ds.ledger._read()
        row = read[1][2][0][k - 30]
        got = ds.ledger._stats(read, chosen=row)
        self.assertEqual(got["periods"], 120)
        for name, v in reference(every, k, M).items():
            self.assertAlmostEqual(got[name], v, delta=1e-5 * max(1, abs(v)) if name != "p_max_ledger" else 2e-4,
                                   msg=name)

    def test_ties_go_to_the_first(self):
        """Trials that only rounding tells apart: the first is the best, as ``deflated_sharpe`` and ``sw.best()`` say."""
        ds = self.track(bars(300))
        us, r = self.trials(ds, 1, 4)[0]
        ratio = lambda x: float(ledger._row(None, None, (us, x))["sharpe"])  # noqa: E731
        twin = next(x for x in (r * (k / 7.0) for k in range(1, 400)) if ratio(x) > ratio(r))
        self.assertLess(ratio(twin) - ratio(r), 1e-12)
        by_hand(ds, "sweep", [(us, r), (us, twin)])
        self.assertEqual(ds.ledger.stats()["n_ledger"], 2)
        self.assertEqual(ds.ledger.stats()["sharpe"], ratio(r))
        self.assertEqual(weir.research.deflated_sharpe(pd.DataFrame({"a": r, "b": twin}))["best"], "a")

    def test_the_report_is_of_the_setting_the_sweep_picks(self):
        """The sweep's own periods can put another setting first than the dataset's."""
        for seed in range(60):
            ds = self.track(bars(400, seed=seed), freq="W")
            sw = weir.sweep(make, ds, grid={"fast": [3, 5, 9, 12]}, workers=1, periods=365, freq="D")
            row = ds.ledger.trials().iloc[int(sw.best().name)]
            other = ds.ledger.trials()["sharpe"].max() != row["sharpe"]
            if other:
                rep = sw.report(draws=50, blocks=4)
                want = ds.ledger.stats(sw.program(int(sw.best().name)))
                self.assertEqual({k: rep[k] for k in ("dsr_ledger", "p_max_ledger")},
                                 {k: want[k] for k in ("dsr_ledger", "p_max_ledger")})
                break
            shutil.rmtree(self.side)
        self.assertTrue(other)

    def test_a_sweep_that_never_trades(self):
        ds = self.track()
        make().backtest(ds)
        rep = weir.sweep(lambda n: flat(), ds, grid={"n": [1, 2]}, workers=1).report(draws=50, blocks=4)
        self.assertEqual((rep["n_ledger"], rep["n_all"]), (1, 2))
        self.assertTrue(math.isnan(rep["dsr_ledger"]))

    def test_too_few_blocks(self):
        """Below ten blocks the figures that read them are NaN, as ``deflated_sharpe``'s are (W0977)."""
        for n, few in ((301, False), (300, True)):
            ds = self.track(bars(n), block=30)
            with seen("W0977") as said:
                make().backtest(ds)
                got = ds.ledger.stats()
            self.assertEqual(len(said), int(few))
            for k in ("p_max_ledger", "n_eff_ledger", "dsr_eff_ledger"):
                self.assertEqual(math.isnan(got[k]), few, k)
            self.assertFalse(math.isnan(got["dsr_ledger"]))
            shutil.rmtree(self.side)

    def test_the_report(self):
        ds = self.track()
        with seen("W0929") as said:
            sw = weir.sweep(make, ds, grid={"fast": [3, 5, 9]}, workers=1, periods=365, freq="D")
            alone = sw.report(draws=200, blocks=4)
        self.assertEqual(said, [])  # the ledger holds nothing else
        for f in (15, 17):
            make(f).backtest(ds)
        weir.sweep(make, ds, grid={"slow": [50, 60]}, workers=1, periods=365, freq="D")
        with seen("W0929") as said:
            rep = sw.report(draws=200, blocks=4)
            sw.deflated_sharpe(draws=50)
        self.assertEqual(len(said), 2)
        self.assertIn("count its 3 settings; bars.pkl's ledger holds 7 trials", said[0])
        self.assertEqual((rep["trials"], rep["n_ledger"], rep["n_all"], rep["looks"]), (3, 7, 7, 4))
        self.assertEqual({k: rep[k] for k in ("dsr", "p_max", "n_eff", "best")},
                         {k: alone[k] for k in ("dsr", "p_max", "n_eff", "best")})  # the sweep's own are as they were
        want = ds.ledger.stats(sw.program(int(rep["best"])))
        for k in ("dsr_ledger", "p_max_ledger", "n_eff_ledger", "dsr_eff_ledger"):
            self.assertEqual(rep[k], want[k])
        self.assertTrue(any("valid for one look; the ledger has 4 so far" in n for n in rep["notes"]))
        plain = weir.sweep(make, bars(seed=9), grid={"fast": [3]}, workers=1).report(draws=50, blocks=4)
        self.assertNotIn("n_ledger", plain.index)


# =====================================================================================================================
class Integrity(Case):
    def setUp(self):
        super().setUp()
        self.ds = self.track()
        for f in (3, 5, 9):
            make(f).backtest(self.ds)
        weir.sweep(make, self.ds, grid={"fast": [4, 6]}, workers=1)

    def said(self):
        with seen("W0926") as said:
            self.ds.ledger.stats()
        return said

    def test_a_whole_ledger_says_nothing(self):
        self.assertEqual(self.said(), [])

    def test_damage(self):
        good, last = self.lines(), self.last()
        maxima = os.path.join(self.side, "maxima", "returns.f32")
        with open(maxima, "rb") as f:
            kept = f.read()
        edited = good[2].replace(b'"trades":', b'"trades":1')
        self.assertNotEqual(edited, good[2])
        for name, lines, says in (
                ("an edited line", good[:2] + [edited] + good[3:], "line 3 was edited"),
                ("the last line edited", good[:-1] + [good[-1].replace(b'"rows":', b'"rows":1')], "line 5 was edited"),
                ("a removed line", good[:2] + good[3:], "line 3 doesn't follow line 2"),
                ("two swapped lines", good[:2] + [good[3], good[2]] + good[4:], "line 3 doesn't follow line 2"),
                ("the first line removed", good[1:], "first lines are missing")):
            with self.subTest(name):
                self.put_lines(lines)
                self.assertTrue(any(says in s for s in self.said()), self.said())
                self.put_lines(good)
                self.assertEqual(self.said(), [])
        with open(maxima, "wb") as f:
            f.write(np.full(DRAWS, -9, dtype="<f4").tobytes())
        self.assertTrue(any("maxima/returns.f32" in s for s in self.said()))
        # the next run doesn't vouch for it
        with seen("W0926") as said:
            make(11).backtest(self.ds)
        self.assertEqual(len(said), 1)
        self.assertTrue(any("maxima/returns.f32" in s for s in self.said()))
        self.put_lines(good), self.last(last)
        with open(maxima, "wb") as f:
            f.write(kept)
        for name in ("runs/000005.npz", "manifest.json"):
            path = os.path.join(self.side, *name.split("/"))
            with open(path, "rb") as f:
                data = f.read()
            with open(path, "wb") as f:
                f.write(data[:-1] + b" ")
            self.assertTrue(self.said(), name)
            with open(path, "wb") as f:
                f.write(data)
        self.assertEqual(self.said(), [])

    def test_a_torn_line(self):
        good = self.lines()
        self.put_lines(good[:-1] + [good[-1][:-30]])
        self.assertTrue(any("cut off" in x for x in self.said()))
        self.assertTrue(any("ends at line 4, and had 5" in x for x in self.said()))  # it had been written whole
        with seen():
            self.assertEqual(self.ds.ledger.stats()["n_ledger"], 3)  # the sweep's line is lost
        with seen("W0926") as said:
            make(12).backtest(self.ds)
        self.assertTrue(any("line 5 was cut off" in x for x in said), said)
        self.assertEqual(json.loads(self.lines()[-1])["id"], 5)
        self.assertTrue(self.said())  # still said, until acknowledged
        self.ds.ledger.acknowledge(reason="the machine lost power")
        self.assertEqual(self.said(), [])
        make(13).backtest(self.ds)
        self.assertEqual(self.said(), [])

    def test_acknowledge(self):
        good = self.lines()
        os.remove(os.path.join(self.side, "runs", "000005.npz"))
        os.remove(os.path.join(self.side, "maxima", "returns.f32"))
        self.put_lines(good[:1] + good[2:])
        self.assertGreater(len(self.said()), 1)
        with self.assertRaisesRegex(ValueError, "reason="):
            self.ds.ledger.acknowledge(reason=" ")
        self.ds.ledger.acknowledge(reason="restored from an old copy")
        self.assertEqual(self.said(), [])
        last = json.loads(self.lines()[-1])
        self.assertEqual((last["kind"], last["reason"]), ("acknowledge", "restored from an old copy"))
        make(14).backtest(self.ds)
        self.assertEqual(self.said(), [])
        lines = self.lines()
        self.put_lines(lines[:1] + lines[2:])  # something else changes: said again
        self.assertTrue(self.said())

    def test_after_an_edited_last_line_the_numbers_go_on(self):
        good = self.lines()
        self.put_lines(good[:-1] + [good[-1].replace(b'"rows":', b'"rows":1')])
        make(20).backtest(self.ds)
        self.assertEqual(json.loads(self.lines()[-1])["id"], 6)
        self.assertTrue(os.path.exists(os.path.join(self.side, "runs", "000005.npz")))
        self.assertEqual(sum("line 5 was edited" in s for s in self.said()), 1)

    def test_a_write_that_fails_gives_no_result(self):
        real = os.write
        before, maxima = self.lines(), pooled(self)
        runs = sorted(os.listdir(os.path.join(self.side, "runs")))

        def full(fd, data):
            real(fd, data[:50])
            raise OSError(28, "No space left on device")
        for run in (lambda: make(30).backtest(self.ds),
                    lambda: weir.sweep(make, self.ds, grid={"fast": [31, 32]}, workers=1)):
            for how in (full, lambda fd, data: real(fd, data[:50])):
                got = None
                with mock.patch.object(ledger.os, "write", how), self.assertRaisesRegex(OSError, "nothing is returned"):
                    got = run()
                self.assertIsNone(got)
                self.assertEqual(self.lines(), before)
                np.testing.assert_array_equal(pooled(self), maxima)
                self.assertEqual(sorted(os.listdir(os.path.join(self.side, "runs"))), runs)
        self.assertEqual(self.said(), [])

    def test_the_line_is_written_before_the_result_is_given(self):
        n, order = len(self.lines()), []
        real = ledger._Store.append

        def append(store, *a, **k):
            order.append("line")
            return real(store, *a, **k)
        with mock.patch.object(ledger._Store, "append", append):
            make(33).backtest(self.ds)
            order.append("result")
        self.assertEqual(order, ["line", "result"])
        self.assertEqual(len(self.lines()), n + 1)


def _dies_in_its_line(path):
    ds = weir.dataset(path, loader=pd.read_pickle)
    real = os.write

    def write(fd, data):
        real(fd, data[:len(data) // 2])
        os._exit(9)
    os.write = write
    make().backtest(ds)


def _writer(path, offset, n):
    ds = weir.dataset(path, loader=pd.read_pickle)
    for k in range(n):
        make(3 + offset + 2 * k, 200).backtest(ds)


class Concurrency(Case):
    def test_two_processes(self):
        ds = self.track(bars(120))
        ctx = multiprocessing.get_context("spawn" if os.name == "nt" or sys.platform == "darwin" else "fork")
        workers = [ctx.Process(target=_writer, args=(self.path, k, 50)) for k in range(2)]
        for w in workers:
            w.start()
        for w in workers:
            w.join(300)
            self.assertEqual(w.exitcode, 0)
        lines = [json.loads(x) for x in self.lines()]
        self.assertEqual([x["id"] for x in lines], list(range(1, 102)))
        with seen() as said:
            got = ds.ledger.stats()
        self.assertEqual(said, [])
        self.assertEqual((got["n_all"], got["looks"]), (100, 100))
        every = [ds._grid().returns(make(3 + k, 200).backtest(ds.frame()).equity) for k in range(100)]
        np.testing.assert_allclose(pooled(self), joint_maxima(every, seed_of(ds)), atol=1e-6)


# =====================================================================================================================
class Opening(Case):
    def test_untracked_writes_nothing(self):
        ds = self.open(bars())
        self.assertFalse(ds.tracked)
        make().backtest(ds), weir.sweep(make, ds.between("2020-02-01", "2020-12-01"), grid={"fast": [3]}, workers=1)
        self.assertEqual(os.listdir(self.dir), ["bars.pkl"])
        with self.assertRaisesRegex(ValueError, "isn't tracked"):
            ds.ledger
        for kw in ({"freq": "D"}, {"who": "x"}, {"tag": "x"}):
            with self.assertRaisesRegex(ValueError, "add track=True"):
                self.open(**kw)

    def test_who(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("WEIR_WHO", None)
            with self.assertRaisesRegex(ValueError, "WEIR_WHO"):
                self.track(who=None)
            self.assertFalse(os.path.exists(self.side))
            os.environ["WEIR_WHO"] = "cd"
            self.track(who=None)
        self.assertEqual(json.loads(self.lines()[0])["who"], "cd")

    def test_the_grid_is_fixed(self):
        self.track(block=3)
        ds = self.open(track=True, freq="D", periods=365, block=3)
        self.assertTrue(ds.tracked)
        for k, v in (("freq", "B"), ("periods", 252), ("block", 1)):
            with self.assertRaisesRegex(ValueError, f"tracked with {k}="):
                self.open(**{k: v})

    def test_revised_data(self):
        df = bars()
        ds = self.track(df)
        make().backtest(ds)
        old, changed = ds.fingerprint, df.copy()
        changed.iloc[50, 3] += 0.5
        with seen("W0925") as said:
            new = self.open(changed)
        self.assertEqual(len(said), 1)
        self.assertIn(old, said[0])
        self.assertIn(new.fingerprint, said[0])
        with seen("W0925") as said:
            new = self.open()
        self.assertEqual(said, [])  # once: the ledger has the new one
        make().backtest(new)
        self.assertEqual(new.ledger.stats()["n_ledger"], 2)
        self.assertEqual(new.ledger.entries()["kind"].tolist(), ["declare", "backtest", "revise", "backtest"])

    def test_ledger_dir(self):
        """A ledger kept elsewhere is refused on other data, and follows a revision of its own."""
        away = os.path.join(self.dir, "ledgers")
        os.mkdir(away)
        self.enterContext(mock.patch.object(ledger.secrets, "token_hex", lambda n: "00" * n))  # the same marks always
        self.track(ledger_dir=away)
        self.assertEqual(os.listdir(away), ["bars.pkl.weir"])
        self.assertFalse(os.path.exists(self.side))
        fp = self.open(ledger_dir=away).fingerprint
        with self.assertRaisesRegex(ValueError, f"other data.*{fp}") as e:
            self.open(bars(seed=9), ledger_dir=away)
        self.assertIn(ledger._Rows.of(bars(seed=9), "").fingerprint()[:16], str(e.exception))
        df = bars()
        df.iloc[7, 3] += 1
        with seen("W0925") as said:
            self.open(df, ledger_dir=away)
        self.assertEqual(len(said), 1)

    def test_files(self):
        df = bars(60)
        csv = os.path.join(self.dir, "b.csv")
        df.to_csv(csv)
        want = self.open(df).fingerprint
        self.assertEqual(weir.dataset(csv).fingerprint, want)  # pandas writes every digit
        with contextlib.suppress(ImportError):
            import pyarrow  # noqa: F401
            pq = os.path.join(self.dir, "b.parquet")
            df.to_parquet(pq)
            self.assertEqual(weir.dataset(pq).fingerprint, want)
        with self.assertRaisesRegex(ValueError, "loader="):
            weir.dataset(self.path)
        with self.assertRaisesRegex(ValueError, "no timestamps"):
            self.open(df.reset_index(drop=True))
        with self.assertRaisesRegex(TypeError, "not a pandas"):
            weir.dataset(self.path, loader=lambda p: 3)

    def test_the_frame_is_a_copy(self):
        ds = self.track()
        f = ds.frame()
        f.iloc[0, 0] = -1.0
        self.assertNotEqual(ds.frame().iloc[0, 0], -1.0)
        self.assertEqual(ds.fingerprint, ledger._Rows.of(ds.frame(), "").fingerprint()[:16])

    def test_a_manifest_that_is_gone(self):
        ds = self.track()
        make().backtest(ds)
        os.remove(os.path.join(self.side, "manifest.json"))
        with self.assertRaisesRegex(ValueError, "no manifest.json"):
            self.track()
        self.put_lines(self.lines()[:1])
        with self.assertRaisesRegex(ValueError, "no manifest.json"):
            self.track()  # its maxima say there were runs
        shutil.rmtree(self.side)
        self.track()
        os.remove(os.path.join(self.side, "manifest.json"))  # a declaration cut short before its manifest: made again
        self.assertTrue(self.track().tracked)
        with seen() as said:
            self.open()
        self.assertEqual(said, [])

    def test_views(self):
        ds = self.track(panel())
        v = ds.between("2020-02-01", "2020-03-01")
        f = v.frame()
        t = f.index.get_level_values(0)
        self.assertEqual((t.min(), t.max()), (pd.Timestamp("2020-02-01"), pd.Timestamp("2020-02-29")))
        self.assertEqual(len(v.between("2020-02-10", "2021-01-01")), 3 * 20)
        with self.assertRaisesRegex(ValueError, "no rows"):
            ds.between("1999-01-01", "1999-02-01")


# =====================================================================================================================
@contextlib.contextmanager
def received():
    """The times and instruments of the rows each run in here lays out."""
    from weir import frames, panel
    got, source, from_long = [], frames.source, panel.from_long

    def one(data):
        out = source(data)
        if isinstance(out[1], pd.Index):
            got.append((out[1], None))
        return out

    def many(df, cols):
        got.append((df.index.get_level_values(0), df.index))
        return from_long(df, cols)
    with mock.patch.object(frames, "source", one), mock.patch.object(panel, "from_long", many):
        yield got


CUT = "2020-10-01"


class Held(Case):
    def hold(self, df=None, **kw):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ds = self.track(df, holdout=CUT, **kw)
        self.printed = out.getvalue()
        return ds


class TypesOfTime(Held):
    """The same data is the same dataset, whatever type holds its times."""

    def test_one_instrument(self):
        df = bars()
        ds = self.hold(df)
        make().backtest(ds)
        weir.sweep(make, ds, grid={"fast": [5]}, workers=1, freq="D")
        fp, held, maxima = ds.fingerprint, ds._manifest["holdouts"][0]["fingerprint"], pooled(self)
        want = make().backtest(ds).equity
        for name, index in other_times(df.index).items():
            with self.subTest(name):
                other = df.set_axis(index)
                with seen() as said:
                    ds = self.open(other)
                    res = make().backtest(ds)
                    weir.sweep(make, ds, grid={"fast": [5]}, workers=1, freq="D")
                self.assertEqual([m for m in said if m[:5] in ("W0925", "W0926", "W0927")], [])
                self.assertEqual((ds.fingerprint, len(ds)), (fp, 274))
                np.testing.assert_array_equal(res.equity.to_numpy(), want.to_numpy())
                self.assertEqual(ds.ledger.stats()["n_ledger"], 1)  # one trial, however often and in whatever type
                np.testing.assert_array_equal(pooled(self), maxima)
                self.assertIs(type(ds.frame().index), type(index))
                with seen("W0927") as said:
                    make().backtest(other)
                self.assertEqual(len(said), 1)
        with seen("W0926") as said:
            h = ds.unlock(make(), reason="x", who="ab")
        self.assertIs(h.record["holdout"]["as_declared"], True)
        self.assertEqual(h.record["holdout"]["data"], held)
        self.assertEqual(said, [])

    def test_panels_and_signals(self):
        df = panel()
        times = df.index.get_level_values(0)
        want = ledger._Rows.of(df, "x").fingerprint()
        ic = weir.research.ic_series(df["close"].unstack().pct_change().shift(-1), horizon=1)
        ds = self.track(df)
        weir.sweep(score_of, ds, grid={"n": [3]}, score=ic, workers=1)
        sha = ds.ledger.trials()["returns"].iloc[0]
        for name, index in other_times(times).items():
            with self.subTest(name):
                other = df.set_axis(pd.MultiIndex.from_arrays([index, df.index.get_level_values(1)],
                                                              names=["time", "instrument"]))
                self.assertEqual(ledger._Rows.of(other, "x").fingerprint(), want)
                ds = self.open(other)
                weir.sweep(score_of, ds, grid={"n": [3]}, score=ic, workers=1)
                self.assertEqual(ds.ledger.trials()["returns"].iloc[-1], sha)
                self.assertEqual(ds.ledger.stats()["n_ledger"], 1)

    def test_a_score_on_the_datas_own_index(self):
        df = bars()
        def own(values):  # a score that keeps the signal's index, which is the data's
            return values.clip(-1.0, 1.0)
        for index in (df.index, *other_times(df.index).values()):
            ds = self.open(df.set_axis(index), track=True, who="ab")
            weir.sweep(score_of, ds, grid={"n": [3]}, score=own, workers=1)
        self.assertEqual(ds.ledger.stats()["n_ledger"], 1)
        trial = bars()["close"].pipe(lambda c: c / c.shift(3) - 1.0).dropna()
        np.testing.assert_allclose(pooled(self, "own"), joint_maxima(
            [(trial.index.as_unit("us").asi8, trial.clip(-1.0, 1.0).to_numpy())], seed_of(ds)), atol=1e-6)

    def test_columns(self):
        """A column of times too, and of two columns that share a name neither is lost."""
        df = bars(30)
        prints = {ledger._Rows.of(df.assign(at=np.asarray(x)), "x").fingerprint()
                  for x in other_times(df.index).values()}
        prints |= {ledger._Rows.of(df.assign(at=pd.Series(x, index=df.index)), "x").fingerprint()
                   for x in other_times(df.index).values()}
        self.assertEqual(len(prints), 1)
        two = pd.concat([df, df[["close"]] + 1.0], axis=1)
        self.assertEqual(len({ledger._Rows.of(x, "x").fingerprint() for x in (df, two, two.iloc[:, [0, 1, 2, 5, 4]])}), 3)

    def test_the_wrong_way_round(self):
        with self.assertRaisesRegex(ValueError, "indexed by instrument, then time"):
            self.track(panel().swaplevel().sort_index())
        self.assertFalse(os.path.exists(self.side))

    def test_a_parts_periods_are_the_wholes(self):
        """Bins shorter than a day, and several days, count from the dataset's first day, in every time zone."""
        for tz in (None, "UTC", "America/New_York"):
            index = pd.date_range("2024-03-07 05:00", periods=24 * 12, freq="h", tz=tz)
            for freq in ("7h", "90min", "3D", "D"):
                with self.subTest(tz=tz, freq=freq):
                    ds = self.track(bars(24 * 12).set_axis(index), freq=freq)
                    part = ds.between("2024-03-11 04:00", "2024-03-15")
                    got = [set(x._grid().labels(x._rows.us, index.tz)) for x in (part, ds)]
                    self.assertLessEqual(*got)
                    self.assertGreater(len(got[0]), 1)
                    shutil.rmtree(self.side)

    def test_days_count_from_the_origin(self):
        """Several days a bin, by hand: whole steps from the origin, whatever day the rows start on. pandas 3.0 drops
        an origin that comes with days, so it is only ever given one with a fixed length of time."""
        from weir.relative import resampled
        given, real = [], pd.Series.resample

        def resample(s, freq, **kw):
            given.append((pd.tseries.frequencies.to_offset(freq), kw))
            return real(s, freq, **kw)
        origin, day = pd.Timestamp("2024-03-07"), pd.Timedelta("1D")
        for n in (1, 2, 3, 7):
            for first in range(8):
                index = pd.date_range(origin + first * day + pd.Timedelta("5h"), periods=24 * 20, freq="h")
                s = pd.Series(np.arange(float(len(index))), index=index)
                bins = origin + (index - origin) // (n * day) * (n * day)
                with self.subTest(n=n, first=first), mock.patch.object(pd.Series, "resample", resample), \
                        warnings.catch_warnings():
                    warnings.simplefilter("error")
                    for how in ("last", "min", "count"):
                        got = resampled(s, f"{n}D", how, origin)
                        want = getattr(s.groupby(bins), how)()
                        self.assertEqual(list(got.index), list(want.index))
                        self.assertEqual(got.tolist(), want.tolist())
        self.assertEqual(len(given), 4 * 8 * 3)
        for freq, kw in given:
            self.assertEqual(kw, {"origin": origin})
            self.assertNotIsInstance(freq, pd.offsets.Day)

    def clocks(self):
        """Name -> 40 days of hourly times, around what the clocks do in them."""
        for name, tz, start in (("no zone", None, "2024-02-25 05:00"), ("UTC", "UTC", "2024-02-25 05:00"),
                                ("forward", "America/New_York", "2024-02-25 05:00"),
                                ("back", "America/New_York", "2024-10-20 04:00"),
                                ("no midnight", "America/Sao_Paulo", "2018-10-20 03:00"),
                                ("it starts on a day without one", "America/Sao_Paulo", "2018-11-04 03:00"),
                                ("midnight twice", "America/Havana", "2018-10-20 04:00"),
                                ("half an hour off", "Asia/Kolkata", "2024-02-25 05:00")):
            index = pd.date_range(start, periods=24 * 40, freq="h", tz="UTC")
            yield name, index.tz_localize(None) if tz is None else index.tz_convert(tz)

    @staticmethod
    def periods_of(index, first, n):
        """Each time's period, by hand: its date, in whole steps of ``n`` days from ``first``'s."""
        return np.array([(t.date() - first.date()).days // n for t in index])

    def test_local_days_count_from_the_datasets_first(self):
        """From any row on, in any zone: the bins are the whole's, whatever the clocks do."""
        from weir.relative import resampled
        for name, index in self.clocks():
            s = pd.Series(np.arange(float(len(index))), index=index)
            origin = ledger._start_of_day(ledger._Rows(pd.DataFrame(index=index), ledger._index_us(index, "")).first, index.tz)
            origin = pd.Timestamp(origin, unit="us")
            for n in (2, 3, 7):
                for at in (0, 1, 19, 24, 50, 200, 335, 342, 700):
                    part = s.iloc[at:]
                    by = self.periods_of(part.index, index[0], n)
                    with self.subTest(name, n=n, at=at):
                        for how in ("last", "min", "count"):
                            got = resampled(part, f"{n}D", how, origin)
                            self.assertEqual(got.tolist(), getattr(part.groupby(by), how)().tolist())
                        days = [(x.date() - index[0].date()).days for x in got.index]
                        self.assertEqual(days, (np.unique(by) * n).tolist())
                        for x in got.index:  # the first instant of its day
                            self.assertNotEqual((x - pd.Timedelta("1us")).date(), x.date())

    def check_parts(self, df, start, view, freq="3D", periods_of=None, make=make):
        """The figures, in periods of several units, of a view and of an unlocked holdout, by hand from the equity."""
        periods_of = periods_of or (lambda index, first: self.periods_of(index, first, 3))
        whole = self.track(df, freq=freq, holdout=start)
        res = make().backtest(df)
        times = res.equity.index
        first = times[0]
        by = periods_of(times, first)
        r = res.equity.groupby(by).last().pct_change()
        r = r[r.index > by[times < start].max()]  # the periods that begin in the holdout
        h = whole.unlock(make(), reason="x", who="ab")
        self.assertGreater(len(r), 3)
        self.assertAlmostEqual(h.stats["sharpe"], r.mean() / r.std(ddof=1) * math.sqrt(365), places=8)
        shutil.rmtree(self.side)
        ds = self.track(df, freq=freq)
        part = ds.between(*view)
        res = make().backtest(part)
        r = res.equity.groupby(periods_of(res.equity.index, first)).last().pct_change().iloc[1:]
        got = ds.ledger.trials().iloc[-1]
        self.assertEqual(got["periods"], len(r))
        self.assertAlmostEqual(got["sharpe"], r.mean() / r.std(ddof=1), places=10)
        weir.sweep(make, part, grid={"fast": [5]}, workers=1, freq=freq)
        self.assertEqual(ds.ledger.trials()["returns"].nunique(), 1)  # a sweep's setting has the same periods
        shutil.rmtree(self.side)
        return h.stats["sharpe"]

    def test_several_days_a_period_from_a_part(self):
        """A view's periods and an unlocked holdout's are the dataset's, wherever in one they start."""
        sharpes = []
        for tz in (None, "UTC", "America/New_York"):
            df = bars(400) if tz is None else bars(400).tz_localize(tz)
            with self.subTest("daily", tz=tz):
                sharpes.append(self.check_parts(df, pd.Timestamp("2021-01-05", tz=tz),
                                                [pd.Timestamp(x, tz=tz) for x in ("2020-02-05", "2020-10-01")]))
        self.assertEqual(len(sharpes), 3)
        self.assertEqual(len(set(sharpes)), 1)  # the same prices: the zone changes nothing
        for name, index in self.clocks():
            for at in (24 * 25, 24 * 25 + 24, 24 * 25 + 55):  # the start of a day, the next, the middle of a third
                with self.subTest(name, at=at):
                    self.check_parts(bars(len(index)).set_axis(index), index[at], (index[at - 24 * 20], index[at + 24 * 10]))

    def units(self):
        """frequency -> (each date's unit, whether a period is named after its last unit)."""
        def business(d):  # the last business day that had begun
            return int(np.busday_count("1970-01-01", d + dt.timedelta(days=1)))
        return {"W": (lambda d: (d.toordinal() - 1) // 7, True), "W-WED": (lambda d: (d.toordinal() - 4) // 7, True),
                "B": (business, False),
                "ME": (lambda d: d.year * 12 + d.month, True), "MS": (lambda d: d.year * 12 + d.month, False),
                "QE": (lambda d: d.year * 4 + (d.month - 1) // 3, True),
                "QS": (lambda d: d.year * 4 + (d.month - 1) // 3, False),
                "QE-FEB": (lambda d: (d.year * 12 + d.month - 3) // 3, True),
                "YE": (lambda d: d.year, True), "YS": (lambda d: d.year, False)}

    def by_units(self, unit, n):
        """Each time's period, by hand: ``n`` units from the dataset's first one on. pandas ends a period that is named
        after its last unit there, so its first one holds one unit."""
        of, last = self.units()[unit]

        def periods(index, first):
            u = np.array([of(t.date()) for t in index]) - of(first.date())
            return -(-u // n) if last else u // n
        return periods

    def test_calendar_units_count_from_the_datasets_first(self):
        """Several weeks, months, quarters or years a period: a part has the whole's, and so do older rows."""
        from weir.relative import resampled
        for tz in (None, "America/New_York"):
            index = pd.date_range("2017-01-01", "2024-06-30", freq="D").tz_localize(tz, nonexistent="shift_forward")
            s = pd.Series(np.arange(float(len(index))), index=index)
            for unit in self.units():
                for n in (2, 3):
                    for start in (366, 367, 370, 396, 424, 500):  # a Tuesday, a month's end, a weekend, ...
                        by, freq = self.by_units(unit, n), named(n, unit)
                        origin = index[start] if tz is None else index[start].tz_convert("UTC").tz_localize(None)
                        whole = resampled(s.iloc[start:], freq, "last")
                        for at in (start, start + 1, start + 9, start + 45, start + 400, start - 1, start - 20, 0):
                            part = s.iloc[at:]
                            with self.subTest(tz=tz, freq=freq, start=start, at=at):
                                got = resampled(part, freq, "last", origin)
                                k = by(part.index, index[start])
                                want = part.groupby(k).last()
                                self.assertEqual(got.tolist(), want.tolist())
                                self.assertEqual(resampled(part, freq, "min", origin).tolist(),
                                                 part.groupby(k).min().tolist())
                                self.assertEqual(resampled(part, freq, "count", origin).tolist(),
                                                 part.groupby(k).count().tolist())
                                if at >= start:  # the names are those of the whole, as pandas gives them
                                    self.assertEqual(list(got.index), list(whole.index[want.index]))
                                else:
                                    self.assertEqual(list(got.index[want.index >= 0]), list(whole.index))

    def test_calendar_units_where_midnights_are_skipped(self):
        """São Paulo and Havana: a part's periods are the whole's own, as pandas or Weir makes them for it."""
        from weir.relative import resampled
        for tz in ("America/Sao_Paulo", "America/Havana"):
            index = pd.date_range("2017-01-01", periods=8 * 900, freq="3h", tz="UTC").tz_convert(tz)
            s = pd.Series(np.arange(float(len(index))), index=index)
            origin = s.index[0].tz_localize(None).normalize().tz_localize(tz).tz_convert("UTC").tz_localize(None)
            for unit in self.units():
                whole = resampled(s, named(2, unit), "last")
                for at in (1, 11, 700, 2292, 2300, 3001):
                    with self.subTest(tz=tz, unit=unit, at=at):
                        got = resampled(s.iloc[at:], named(2, unit), "last", origin)
                        self.assertEqual(got.tolist(), whole.tolist()[-len(got):])
                        self.assertEqual(list(got.index), list(whole.index[-len(got):]))
                        self.assertLess(whole.tolist()[-len(got) - 1] if len(got) < len(whole) else -1, at)

    def test_rows_with_gaps_and_by_the_hour(self):
        """A part that starts in a gap, with empty periods inside it, and hourly rows."""
        from weir.relative import resampled
        index = pd.date_range("2023-01-04 07:00", periods=24 * 300, freq="h", tz="UTC").tz_convert("America/New_York")
        s = pd.Series(np.arange(float(len(index))), index=index)
        s = s[(index.month != 4) & (index.month != 5) & (index.dayofweek < 5)]
        s.iloc[::7] = np.nan
        origin = pd.Timestamp("2023-01-04 05:00")
        for unit in self.units():
            by = self.by_units(unit, 2)(s.index, index[0])
            for at in (0, 31, 500, 1500, len(s) - 30):
                with self.subTest(unit, at=at):
                    got = resampled(s.iloc[at:], named(2, unit), "last", origin)
                    want = s.iloc[at:].groupby(by[at:]).last().reindex(range(by[at], by[-1] + 1))
                    np.testing.assert_array_equal(got.to_numpy(), want.to_numpy())

    def test_several_calendar_units_from_a_part(self):
        """The ledger's figures of a view and an unlocked holdout, in periods of several weeks, business days, months."""
        for tz in (None, "America/New_York"):
            df = bars(1600) if tz is None else bars(1600).tz_localize(tz)
            at = lambda x: pd.Timestamp(x, tz=tz)  # noqa: E731
            # views that start in the other unit of a period, where pandas' own count from there would be off
            for unit, n, start in (("W", 2, "2020-02-17"), ("B", 3, "2020-02-13"), ("B", 2, "2020-02-13"),
                                   ("ME", 2, "2020-02-12"), ("MS", 3, "2020-02-12"), ("QE", 2, "2020-04-01")):
                with self.subTest(tz=tz, unit=unit, n=n):
                    self.check_parts(df, at("2021-02-10"), (at(start), at("2024-01-20")), named(n, unit),
                                     self.by_units(unit, n))
            with self.subTest("a day", tz=tz):
                self.check_parts(df, at("2023-02-10"), (at("2020-02-12"), at("2022-01-20")), "2D",
                                 lambda index, first: self.periods_of(index, first, 2))

    def test_a_panel_whose_instruments_start_on_different_days(self):
        """The dataset's first row is the grid's start, whichever instrument has it, and a view may not hold that one."""
        df = panel(700)
        t, who = df.index.get_level_values(0), df.index.get_level_values(1)
        late = {"A": 0, "B": 11, "C": 38}
        df = df[(t - t[0]).days.to_numpy() >= np.array([late[x] for x in who])]
        df = df[~((who[(t - t[0]).days.to_numpy() >= np.array([late[x] for x in who])] == "A")
                  & (df.index.get_level_values(0) > pd.Timestamp("2020-02-10"))
                  & (df.index.get_level_values(0) < pd.Timestamp("2020-06-01")))]
        for unit, n, start in (("W", 2, "2020-03-17"), ("B", 3, "2020-03-12"), ("ME", 2, "2020-04-02")):
            with self.subTest(unit):
                self.check_parts(df, pd.Timestamp("2021-02-10"), (start, "2021-10-20"), named(n, unit),
                                 self.by_units(unit, n), make=lambda fast=5: make(fast, sleeves=3))

    def test_older_rows_at_the_front(self):
        """Older rows added to a tracked file: W0925, and the periods stay where they were, with new ones before them."""
        df = bars(500)
        for freq, at, by in (("2W", 103, self.by_units("W", 2)), ("3B", 103, self.by_units("B", 3)),
                             (named(2, "ME"), 100, self.by_units("ME", 2)),
                             ("3D", 100, lambda index, first: self.periods_of(index, first, 3))):
            with self.subTest(freq):
                ds = self.track(df.iloc[at:], freq=freq)
                make().backtest(ds)
                before = ds._grid().labels(ds._rows.us)
                with seen("W0925") as said:
                    more = self.open(df)
                self.assertEqual(len(said), 1)
                after = more._grid().labels(more._rows.us)
                self.assertEqual(after[-len(before):].tolist(), before.tolist())
                self.assertGreater(len(after), len(before))
                part = more.between(df.index[at], df.index[-1] + pd.Timedelta("1D"))
                make().backtest(part)
                e = make().backtest(more).equity
                t = more.ledger.trials()
                self.assertEqual(t["returns"].iloc[0], t["returns"].iloc[1])  # the same rows: the same trial
                self.assertEqual(more.ledger.stats()["n_ledger"], 2)
                r = e.groupby(by(df.index, df.index[at])).last().pct_change().iloc[1:]
                self.assertEqual(t["periods"].iloc[-1], len(r))
                self.assertAlmostEqual(t["sharpe"].iloc[-1], r.mean() / r.std(ddof=1), places=10)
                shutil.rmtree(self.side)

    def test_business_hours_are_refused(self):
        for freq in ("bh", "2bh", "cbh", "BH", "2BH", "CBH", "3CBH"):  # pandas 3 doesn't know the capitals
            with self.subTest(freq), warnings.catch_warnings(), self.assertRaises(ValueError) as e:
                warnings.simplefilter("ignore", FutureWarning)  # pandas 2 says they will go
                self.track(freq=freq)
            self.assertEqual(str(e.exception), f"freq={freq!r} counts business hours, and those periods would differ "
                             "between the data and a part of it. Use hours (\"h\") or business days (\"B\")")
            self.assertFalse(os.path.exists(os.path.join(self.side, "manifest.json")))
        for freq in ("nonsense", "BHX", "XD"):
            with self.subTest(freq), self.assertRaisesRegex(ValueError, "must be a pandas frequency"):
                self.track(freq=freq)

    def test_a_midnight_the_clocks_skip(self):
        """São Paulo's 4 November 2018 has no midnight: the ledger's periods are ``stats()``'s own there too."""
        from weir.sweep import period_returns
        index = pd.date_range("2018-11-04 03:00", periods=24 * 40, freq="h", tz="UTC").tz_convert("America/Sao_Paulo")
        for freq in ("D", "6h", "W"):
            with self.subTest(freq=freq):
                ds = self.track(bars(24 * 40).set_axis(index), freq=freq)
                res = make().backtest(ds)
                want = period_returns(res.equity, freq).dropna()
                us, r = ds._grid().returns(res.equity)
                np.testing.assert_array_equal(r, want.to_numpy())
                np.testing.assert_array_equal(us, want.index.as_unit("us").asi8)
                part = ds.between("2018-11-20", "2018-12-01")
                self.assertLessEqual(set(part._grid().labels(part._rows.us, index.tz)),
                                     set(ds._grid().labels(ds._rows.us, index.tz)))
                shutil.rmtree(self.side)


class Holdout(Held):
    def test_no_run_receives_a_holdout_row(self):
        last = pd.Timestamp("2020-09-30")
        for df, prog, factory in ((bars(), make(), make), (panel(), make(sleeves=3), None), (panel(), book(), None)):
            df = df[df.index.get_level_values(0) < "2020-10-20"]
            ds = self.hold(df)
            with received() as got:
                prog.backtest(ds)
                prog.backtest(ds.between("2020-08-01", "2021-08-01"))
                score_of().backtest(ds)
                weir.sweep(factory or (lambda fast, p=prog: p), ds, grid={"fast": [3, 5]}, workers="threads:2").result(1)
                if factory:
                    weir.research.random_entry_control(prog, ds, runs=2)
            self.assertGreaterEqual(len(got), 5)
            for times, index in got:
                self.assertEqual(times.max(), last)
                if index is not None:  # on every instrument, and none left in the index's labels
                    self.assertEqual(set(index.get_level_values(1)[times == last]), {"A", "B", "C"})
                    self.assertEqual(index.levels[0].max(), last)
            self.assertEqual(ds.frame().index.get_level_values(0).max(), last)
            with self.assertRaisesRegex(ValueError, "is locked"):
                ds.holdout_frame()
            with self.assertRaisesRegex(ValueError, "no rows"):
                ds.between(CUT, "2021-01-01")
            shutil.rmtree(self.side)

    def test_the_declaration(self):
        df = bars()
        ds = self.hold(df)
        away = df[df.index >= CUT]
        line = json.loads(self.lines()[0])
        self.assertEqual((line["kind"], line["who"], line["rows"]), ("declare", "ab", len(df) - len(away)))
        self.assertEqual(line["holdout"]["fingerprint"], ledger._Rows.of(away, "").fingerprint())
        self.assertEqual((line["holdout"]["rows"], line["holdout"]["periods"]), (len(away), len(away)))
        fp = ds._manifest["fingerprints"]
        self.assertEqual(fp["visible"], ledger._Rows.of(df[df.index < CUT], "").fingerprint())
        self.assertEqual(fp["all"], ledger._Rows.of(df, "").fingerprint())
        sharpe = 1.96 * math.sqrt(365 / len(away))
        self.assertIn(f"with {len(away)} holdout periods, an annualised Sharpe ratio below about {sharpe:.2f} can't",
                      self.printed)
        self.assertIn("holdout from 2020-10-01, locked", self.printed)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(len(self.open()), len(ds))
            self.assertEqual(len(self.open(holdout=CUT)), len(ds))
        self.assertEqual(out.getvalue(), "")
        for other in ("2020-09-01", "2020-11-01"):
            with self.assertRaisesRegex(ValueError, "starts at 2020-10-01.*can't be moved"):
                self.open(holdout=other)
        with self.assertRaisesRegex(ValueError, "add track=True"):
            weir.dataset(self.path, holdout=CUT, loader=pd.read_pickle, ledger_dir=os.path.join(self.dir, "x"))
        shutil.rmtree(self.side)
        with self.assertRaisesRegex(ValueError, "every row"):
            self.track(holdout="2019-01-01")

    def test_rows_that_come_later_are_locked_too(self):
        whole = bars(420)
        self.hold(whole.iloc[:300])
        with seen() as said:
            ds = self.open(whole)
        self.assertEqual(said, [])
        self.assertEqual(ds.frame().index.max(), pd.Timestamp("2020-09-30"))
        self.assertEqual(ds._manifest["holdouts"][0]["rows"], 300 - len(ds))
        # the file may also end before the holdout, and grow up to it
        shutil.rmtree(self.side)
        self.hold(whole.iloc[:200])
        self.assertIn("no rows yet", self.printed)
        with self.assertRaisesRegex(ValueError, "nothing to test"):
            self.open().unlock(make(), reason="x", who="ab")
        with seen() as said:
            self.assertEqual(self.open(whole).frame().index.max(), pd.Timestamp("2020-09-30"))
        self.assertEqual(said, [])

    def test_a_late_holdout(self):
        whole = bars(420)
        ds = self.track(whole.iloc[:200])
        make().backtest(ds)
        last = whole.index[199]
        ds = self.open(whole)
        for start in (last - pd.Timedelta("9D"), last):
            with self.assertRaisesRegex(ValueError, f"read bars.pkl up to {last.date()}"):
                self.open(holdout=start, who="ab")
        n = len(self.lines())
        with contextlib.redirect_stdout(io.StringIO()):
            late = self.open(holdout=whole.index[200], who="ab")
        self.assertEqual(len(self.lines()), n + 1)
        self.assertEqual(late.frame().index.max(), last)
        with self.assertRaisesRegex(ValueError, "declared on bars.pkl after this dataset was opened"):
            make().backtest(ds)  # opened before, it holds every row
        with self.assertRaisesRegex(ValueError, "after this dataset was opened"):
            weir.sweep(make, ds, grid={"fast": [3]}, workers=1)
        self.assertEqual(len(self.lines()), n + 1)
        make().backtest(ds.between("2020-01-01", "2020-04-01"))
        make().backtest(late)

    def test_a_holdout_declared_while_a_run_is_going(self):
        ds = self.track()

        def factory(fast):
            if not self.open()._manifest["holdouts"]:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.open(holdout=CUT, who="ab")
            return make(fast)
        with self.assertRaisesRegex(ValueError, "after this dataset was opened"):
            weir.sweep(factory, ds, grid={"fast": [3, 5]}, workers=1)
        self.assertEqual([json.loads(x)["kind"] for x in self.lines()], ["declare", "declare"])

    def test_who_is_asked_before_anything_happens(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("WEIR_WHO", None)
            ds = self.track()
            with self.assertRaisesRegex(ValueError, "WEIR_WHO"):
                self.open(holdout=CUT)
            shutil.rmtree(self.side)
            ds = self.hold()
            with self.assertRaisesRegex(ValueError, "WEIR_WHO"):
                ds.unlock(make(), reason="x")
            self.assertEqual(len(self.lines()), 1)


class Unlocking(Held):
    def setUp(self):
        super().setUp()
        ledger._SAID.clear()

    def test_the_result_is_a_run_on_every_row_cut_to_the_holdout(self):
        for df, prog, start in ((bars(), make(), CUT), (panel(420), make(sleeves=3), CUT), (panel(420), book(), CUT),
                                (bars(1600, freq="6h"), make(), "2020-10-01 11:00")):
            with self.subTest(prog=prog.name, rows=len(df)):
                with contextlib.redirect_stdout(io.StringIO()):
                    ds = self.track(df, holdout=start)
                h = ds.unlock(prog, reason="chosen first", who="cd")
                res = prog.backtest(df)
                daily = res.equity.resample("D").last().ffill()
                whole = pd.Timestamp(start).ceil("D")  # a day the holdout starts in the middle of is not its own
                r = daily.pct_change()[whole:]
                self.assertEqual(len(r), h.record["holdout"]["rows"] and len(daily[whole:]))
                self.assertAlmostEqual(h.stats["sharpe"], r.mean() / r.std(ddof=1) * math.sqrt(365), places=9)
                before = daily[:whole - pd.Timedelta("1D")].iloc[-1]
                self.assertAlmostEqual(h.stats["return_pct"], (daily.iloc[-1] / before - 1) * 100, places=9)
                closed = [t for t in res.trades["exit_time"] if t >= whole] if len(res.trades) else []
                self.assertEqual(h.stats["trades"], len(closed))
                curve = daily[whole - pd.Timedelta("1D"):]
                self.assertAlmostEqual(h.stats["max_drawdown_pct"], ((curve / curve.cummax()) - 1).min() * 100, places=9)
                self.assertIsNone(h.p_max)
                self.assertIn("unlock of bars.pkl's holdout", repr(h))
                shutil.rmtree(self.side)

    def test_ruined_before_it_or_without_a_price(self):
        def look(equity, trades=()):
            """``_holdout_stats`` of an account with this equity."""
            class Res:
                capital = 1000.0
            Res.equity = pd.Series(equity, index=bars(len(equity)).index)
            Res.trades = pd.DataFrame({"pnl": [], "exit_time": []})
            rows = ledger._Rows.of(bars(len(equity)), "x")
            grid = ledger._Grid("D", int(rows.us[0]))
            with seen():
                return ledger._holdout_stats(Res, grid, int(rows.us[60]), rows, 365)
        up = 1000.0 + np.arange(100.0)
        gone = up.copy()
        gone[20] = -5.0  # below zero once, and above it again: gone for good
        st, part = look(gone)
        self.assertIsNotNone(st["ruined"])
        self.assertEqual(st["max_drawdown_pct"], -100.0)
        blank = up.copy()
        blank[:70] = np.nan
        blank[70:] = np.linspace(900.0, 950.0, 30)
        st, part = look(blank)  # it opens the holdout with its capital, so the first loss counts
        self.assertAlmostEqual(st["max_drawdown_pct"], -10.0)
        self.assertAlmostEqual(st["return_pct"], -5.0)
        st, part = look(up)
        self.assertAlmostEqual(st["return_pct"], (up[-1] / up[59] - 1) * 100)

    def test_the_record(self):
        ds = self.hold()
        make().backtest(ds)
        make(9).backtest(ds)
        before = {f: ds.ledger.stats(make(f)) for f in (5, 9)}
        h = ds.unlock([make(5), make(9), make(13)], reason="the three finalists", who="cd")
        line = json.loads(self.lines()[-1])
        self.assertEqual({k: v for k, v in h.record.items() if k != "n"}, {k: v for k, v in line.items() if k != "sha256"})
        self.assertEqual((line["kind"], line["who"], line["reason"]), ("unlock", "cd", "the three finalists"))
        self.assertEqual(line["holdout"]["start"][:10], CUT)
        self.assertIs(line["holdout"]["as_declared"], True)
        self.assertEqual([p["seen"] for p in line["programs"]], [True, True, False])
        for p, prog in zip(line["programs"], (make(5), make(9), make(13))):
            with open(os.path.join(self.side, *p["ir"].split("/")), "rb") as f:
                self.assertEqual(f.read().decode(), prog.program_text())
            self.assertIn(p["program"], p["ir"])
        for f, p in zip((5, 9), line["programs"]):  # the ledger's figures as they were before the look
            for k in ("dsr_ledger", "p_max_ledger", "n_ledger", "n_all", "looks", "sharpe"):
                self.assertEqual(p["ledger"][k], before[f][k], k)
        self.assertEqual(line["programs"][2]["ledger"]["n_ledger"], 2)
        self.assertEqual([st["sharpe"] for st in h.stats], [p["holdout"]["sharpe"] for p in line["programs"]])
        df = bars()
        R = pd.DataFrame({f: make(f).backtest(df).equity.pct_change()[CUT:] for f in (5, 9, 13)})
        self.assertEqual(h.p_max, weir.research.deflated_sharpe(R)["p_max"])
        self.assertEqual(h.p_max, line["p_max"])
        self.assertEqual(ds.ledger.stats()["n_ledger"], 3)  # the third is a trial now

    def test_once(self):
        ds = self.hold()
        other = self.open()
        for bad, error in (((), ValueError), ([], ValueError), (3, TypeError), ("x", TypeError), (score_of(), TypeError)):
            with self.assertRaises(error):
                ds.unlock(bad, reason="x", who="ab")
        with self.assertRaisesRegex(ValueError, "reason="):
            ds.unlock(make(), reason="", who="ab")
        with self.assertRaisesRegex(ValueError, "not a view"):
            ds.between("2020-01-01", "2020-05-01").unlock(make(), reason="x", who="ab")

        @strategy(size=notional(5_000), capital=10_000)
        def needs(open: Price, high: Price, low: Price, close: Price, other: Ratio) -> Orders:
            return Orders(entry=other > 0.0)
        with self.assertRaises(KeyError):  # a program that fails spends nothing
            ds.unlock([make(), needs], reason="x", who="ab")
        self.assertEqual(len(self.lines()), 1)
        self.assertEqual(ds._manifest["holdouts"][0]["state"], "locked")
        ds.unlock(make(), reason="x", who="ab")
        for handle in (ds, other, self.open()):
            with self.assertRaisesRegex(ValueError, "was unlocked on"):
                handle.unlock(make(9), reason="x", who="ab")
        self.assertEqual(sum(json.loads(x)["kind"] == "unlock" for x in self.lines()), 1)

    def test_an_unlock_cut_short_before_the_manifest_is_still_the_unlock(self):
        ds = self.hold()
        path = os.path.join(self.side, "manifest.json")
        with open(path, "rb") as f:
            old = f.read()
        ds.unlock(make(), reason="x", who="ab")
        with open(path, "rb") as f:
            new = f.read()
        with open(path, "wb") as f:
            f.write(old)
        with seen() as said:
            ds = self.open()
        self.assertEqual(said, [])
        with open(path, "rb") as f:
            self.assertEqual(f.read(), new)
        with self.assertRaisesRegex(ValueError, "was unlocked on"):
            ds.unlock(make(), reason="x", who="ab")

    def test_a_write_that_fails_gives_no_look(self):
        ds = self.hold()
        with mock.patch.object(ledger.os, "write", side_effect=OSError(28, "No space left on device")), \
                self.assertRaisesRegex(OSError, "nothing is returned"):
            ds.unlock(make(), reason="x", who="ab")
        self.assertEqual(self.open()._manifest["holdouts"][0]["state"], "locked")
        self.assertEqual(os.listdir(os.path.join(self.side, "unlocked")), [])

    def ruined(self):
        """Prices that jump in the holdout, and a short that is ruined by it (W0910)."""
        df = bars()
        df.loc["2020-12-01":, ["open", "high", "low", "close"]] *= 20.0

        @strategy(size=notional(5_000), capital=10_000)
        def short(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=where(close > 0.0, -1.0, 0.0))
        return df, short

    def test_an_unlock_that_fails_shows_nothing_of_the_holdout(self):
        df, short = self.ruined()

        @strategy(size=notional(5_000), capital=10_000)
        def needs(open: Price, high: Price, low: Price, close: Price, vix: Ratio) -> Orders:
            return Orders(entry=vix > 0.0)
        ds = self.hold(df)
        out = io.StringIO()
        for filters in ("always", "error"):
            with warnings.catch_warnings(record=True) as said, contextlib.redirect_stdout(out), \
                    contextlib.redirect_stderr(out):
                warnings.simplefilter(filters, WeirWarning)
                with self.assertRaisesRegex(KeyError, "vix"):
                    ds.unlock([short, needs], reason="x", who="ab")
                with mock.patch.object(ledger.os, "write", side_effect=OSError(28, "No space left on device")), \
                        self.assertRaisesRegex(OSError, "nothing is returned") as e:
                    ds.unlock(short, reason="x", who="ab")
            self.assertEqual([str(w.message) for w in said], [])
            self.assertNotRegex(str(e.exception), "equity|W0910|2020-1")
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(len(self.lines()), 1)
        self.assertEqual(self.open()._manifest["holdouts"][0]["state"], "locked")
        # on the record, the same warning is given, at the caller's line
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            h = ds.unlock(short, reason="x", who="ab")
        said = [w for w in said if "W0910" in str(w.message)]
        self.assertEqual(len(said), 1)
        self.assertEqual(os.path.basename(said[0].filename), "test_ledger.py")
        self.assertIsNotNone(h.stats["ruined"])

    def test_a_warning_made_an_error_does_not_take_the_result(self):
        df, short = self.ruined()
        ds = self.hold(df)
        with warnings.catch_warnings():
            warnings.simplefilter("error", WeirWarning)
            h = ds.unlock(short, reason="x", who="ab")
        self.assertIsNotNone(h.stats["ruined"])
        self.assertEqual(json.loads(self.lines()[-1])["kind"], "unlock")

    def test_an_error_from_the_holdouts_rows_is_not_quoted(self):
        import traceback

        @strategy(size=notional(5_000), capital=10_000)
        def ticked(open: Price(tick=0.25), high: Price(tick=0.25), low: Price(tick=0.25),
                   close: Price(tick=0.25)) -> Orders:
            return Orders(entry=where(close > lag(close, 1), 1.0, -1.0), when_in_position="reverse")
        df = bars()
        df[["open", "high", "low", "close"]] = (df[["open", "high", "low", "close"]] * 4).round() / 4
        df.loc["2020-11-05", ["high", "close"]] = 777.77
        with self.assertRaisesRegex(ValueError, "777.77"):
            ticked.backtest(df)
        ds = self.hold(df)
        with seen() as said, self.assertRaises(ValueError) as e:
            ds.unlock([make(), ticked], reason="x", who="ab")
        text = "".join(traceback.format_exception(e.exception))
        self.assertIn("`ticked` runs on the rows before the holdout, but not on the holdout's (ValueError)", text)
        self.assertNotIn("777", text)
        self.assertIsNone(e.exception.__context__)  # nor can it be read off the error
        self.assertIsNone(e.exception.__cause__)
        self.assertEqual(said, [])
        self.assertEqual(len(self.lines()), 1)
        self.assertEqual(self.open()._manifest["holdouts"][0]["state"], "locked")

    def test_a_holdout_that_changed(self):
        df = bars()
        self.hold(df)
        df.iloc[-1, 3] += 0.01
        with seen("W0925") as said:
            h = self.open(df).unlock(make(), reason="x", who="ab")
        self.assertEqual(said, [])  # the visible rows are as they were
        self.assertIs(h.record["holdout"]["as_declared"], False)
        self.assertIn("NOT the ones that were locked", repr(h))
        shutil.rmtree(self.side)
        self.hold(df)
        h = self.open(pd.concat([df, bars(30, start="2021-02-05")])).unlock(make(), reason="x", who="ab")
        self.assertIs(h.record["holdout"]["as_declared"], True)  # rows added after it don't change it

    def test_after_it(self):
        ds = self.hold(bars(2000, freq="6h"))
        make().backtest(ds)
        weir.sweep(make, ds, grid={"fast": [3, 9]}, workers=1, freq="D")
        before, M = ds.ledger.stats(), pooled(self)
        view = ds.between("2020-02-01", "2020-06-01")
        ds.unlock(make(), reason="x", who="ab")
        self.assertEqual(ds.frame().shape, bars(2000, freq="6h").shape)
        self.assertEqual(ds.holdout_frame().index.min(), pd.Timestamp(CUT))
        self.assertIn("spent on", repr(ds))
        with seen("W0928") as said:
            make().backtest(view)
        self.assertEqual(said, [])  # it reads none of it
        with seen("W0928") as said:
            make().backtest(ds)
            weir.sweep(make, ds, grid={"fast": [3, 9]}, workers=1, freq="D")
            make().backtest(self.open())
        self.assertEqual(len(said), 1)
        self.assertIn("results over periods from 2020-10-01 are in sample", said[0])
        got = ds.ledger.entries()
        self.assertEqual(got["spent"].tolist(), [False] * 5 + [True] * 3)
        self.assertEqual(got["kind"].tolist()[3:5], ["unlock", "backtest"])
        # the same programs: on the grid they had, they are the trials they were
        after = ds.ledger.stats()
        self.assertEqual((before["holdout"], after["holdout"]), ("locked", "spent"))
        self.assertEqual(after["n_ledger"], before["n_ledger"] + 1)  # the view's
        self.assertEqual(after["sharpe"], before["sharpe"])
        shared = joint_maxima([ds._grid().returns(make().backtest(view._rows.frame).equity)], seed_of(ds))
        np.testing.assert_allclose(pooled(self), np.maximum(M, shared), atol=1e-6)

    def test_the_next_holdout(self):
        whole = bars(420)
        ds = self.hold(whole.iloc[:300])
        with self.assertRaisesRegex(ValueError, "still locked"):
            ds.declare_next_holdout(who="ab")
        ds.unlock(make(), reason="x", who="ab")
        ds = self.open(whole.iloc[:310])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            ds.declare_next_holdout(who="ab")
        self.assertIn("locked, 10 rows", out.getvalue())
        self.assertEqual(ds.frame().index.max(), whole.index[299])  # the last row present at the unlock
        ds = self.open(whole)
        self.assertEqual(ds.frame().index.max(), whole.index[299])
        with self.assertRaisesRegex(ValueError, "is locked"):
            ds.holdout_frame()
        with seen("W0928") as said:
            make().backtest(ds)
        self.assertEqual(len(said), 1)
        h = ds.unlock(make(9), reason="new data", who="ab")
        self.assertEqual(h.record["holdout"]["rows"], 120)
        self.assertEqual(ds.holdout_frame().index.min(), whole.index[300])
        self.assertEqual(len(ds), 420)
        with seen("W0926") as said:
            ds.ledger.stats()
        self.assertEqual(said, [])

    def test_the_next_holdout_starts_after_what_was_read(self):
        whole = bars(420)
        ds = self.hold(whole.iloc[:300])
        ds.unlock(make(), reason="x", who="ab")
        ds = self.open(whole.iloc[:350])
        with seen():
            make().backtest(ds)
        with contextlib.redirect_stdout(io.StringIO()):
            ds.declare_next_holdout(who="ab")
        self.assertEqual(self.open(whole).frame().index.max(), whole.index[349])


# =====================================================================================================================
class Interrupted(Held):
    """A manifest that isn't replaced after its line: a crash, a full disk, a file another program holds."""

    def failing(self, name):
        """``os.replace`` onto ``name`` fails, as Windows refuses it while the file is in use."""
        real = os.replace

        def replace(a, b):
            if os.path.basename(b) == name:
                raise PermissionError(13, "Access is denied", b)
            return real(a, b)
        return mock.patch.object(ledger.os, "replace", replace)

    def test_an_unlock_gives_its_result_once_it_is_recorded(self):
        ds = self.hold()
        with self.failing("manifest.json"), seen() as said:
            h = ds.unlock(make(), reason="x", who="ab")
            self.assertEqual(ds.ledger.stats()["holdout"], "spent")
            with self.assertRaisesRegex(ValueError, "was unlocked on"):
                self.open().unlock(make(), reason="x", who="ab")
            ledger._SAID.clear()
            make(9).backtest(self.open())
        self.assertEqual([m[:5] for m in said], ["W0928"])
        self.assertTrue(math.isfinite(h.stats["sharpe"]))
        self.assertTrue(os.path.exists(os.path.join(self.side, "manifest.json.next")))
        with seen() as said:
            ds = self.open()  # the file is free again: the step is finished
        self.assertEqual(said, [])
        self.assertFalse(os.path.exists(os.path.join(self.side, "manifest.json.next")))
        self.assertEqual(ds._manifest["holdouts"][0]["state"], "spent")

    def test_a_disk_that_is_full_for_the_new_manifest_spends_nothing(self):
        ds = self.hold()
        before = self.lines()

        def full(path, mode="r", *a, **k):
            if "w" in mode and os.path.basename(path) == "manifest.json.next":
                raise OSError(28, "No space left on device")
            return open(path, mode, *a, **k)
        with mock.patch.object(ledger, "open", full, create=True), \
                self.assertRaisesRegex(OSError, "nothing is returned"):
            ds.unlock(make(), reason="x", who="ab")
        self.assertEqual(self.lines(), before)
        self.assertEqual([n for _, _, names in os.walk(self.side) for n in names if n.endswith(".next")], [])
        self.assertTrue(math.isfinite(ds.unlock(make(), reason="x", who="ab").stats["sharpe"]))

    def test_a_crash_while_a_holdout_is_added(self):
        for how in ("before the last step", "the old file put back", "and rows added since"):
            with self.subTest(how):
                ds = self.track()
                path = os.path.join(self.side, "manifest.json")
                with open(path, "rb") as f:
                    old = f.read()
                with contextlib.redirect_stdout(io.StringIO()):
                    if how == "before the last step":
                        with self.failing("manifest.json"):
                            self.open(holdout=CUT, who="ab")
                        with self.assertRaisesRegex(ValueError, "after this dataset was opened"):
                            make().backtest(ds)
                    else:
                        self.open(holdout=CUT, who="ab")
                        with open(path, "wb") as f:
                            f.write(old)
                with seen() as said:
                    ds = self.open(bars(420) if "added" in how else None)
                # with other rows the manifest can't be made again to the byte, and the ledger says so; it is locked all the same
                self.assertEqual([m[:5] for m in said], ["W0926"] if "added" in how else [])
                self.assertEqual(ds.frame().index.max(), pd.Timestamp("2020-09-30"))
                if "added" not in how:
                    with seen() as said:
                        ds.ledger.stats()
                    self.assertEqual(said, [])
                with self.assertRaisesRegex(ValueError, "can't be moved"):
                    self.open(holdout="2020-11-01", who="ab")
                shutil.rmtree(self.side)

    def test_a_crash_while_tracking_starts(self):
        with self.failing("manifest.json"):
            make().backtest(self.track())
        with seen() as said:
            self.assertEqual(self.open().ledger.stats()["n_ledger"], 1)
        self.assertEqual(said, [])


class Checkout(Held):
    @unittest.skipUnless(shutil.which("git"), "git isn't installed")
    def test_a_windows_checkout_keeps_the_ledger(self):
        ds = self.track()
        for f in (3, 5, 9):
            make(f).backtest(ds)
        want = ds.ledger.stats()
        env = {**{k: v for k, v in os.environ.items() if not k.startswith("GIT_")}, "GIT_CONFIG_GLOBAL": os.devnull,
               "GIT_CONFIG_NOSYSTEM": "1"}
        there = os.path.join(self.dir, "there")
        with open(os.path.join(self.dir, "plain.txt"), "wb") as f:
            f.write(b"a\nb\n")

        def git(*args):
            subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *args], cwd=self.dir, env=env,
                           check=True, capture_output=True)
        git("init", "-q"), git("add", "."), git("commit", "-qm", "x")
        git("clone", "-q", "-c", "core.autocrlf=true", self.dir, there)
        with open(os.path.join(there, "plain.txt"), "rb") as f:
            self.assertEqual(f.read(), b"a\r\nb\r\n")  # git does change other files here
        with seen() as said:
            copy = weir.dataset(os.path.join(there, "bars.pkl"), loader=pd.read_pickle)
            self.assertEqual(copy.ledger.stats(), want)
        self.assertEqual(said, [])

    def test_no_holdout_while_lines_cannot_be_read(self):
        ds = self.track()
        for f in (3, 5):
            make(f).backtest(ds)
        good = self.lines()
        for name, lines in (("line ends changed", [x.replace(b"\n", b"\r\n") for x in good]),
                            ("a line edited", good[:1] + [good[1].replace(b'"rows":', b'"rows":1')] + good[2:]),
                            ("a line removed", good[:1] + good[2:])):
            with self.subTest(name), seen():
                self.put_lines(lines)
                n = len(self.lines())
                for _ in range(2):
                    with self.assertRaisesRegex(ValueError, "holdout is refused: the ledger's"):
                        self.open(holdout="2021-01-20", who="ab")
                    self.open().ledger.acknowledge(reason="seen")  # which doesn't say what they read
                self.assertEqual(sum(b'"holdout"' in x for x in self.lines()), 0)
                self.assertEqual(len(self.lines()), n + 2)


    def test_no_holdout_after_lines_were_cut_from_the_end(self):
        """The files the missing lines named are the sign."""
        def trades():
            for f in (3, 5, 9):
                make(f).backtest(self.open())

        def sweep():
            weir.sweep(make, self.open(), grid={"fast": [3, 5]}, workers=1)
        for name, runs, keep in (("all of them", trades, 1), ("some", trades, 2), ("a sweep", sweep, 1)):
            for then in (lambda: None, lambda: make(11).backtest(self.open()),
                         lambda: weir.sweep(make, self.open(), grid={"fast": [12]}, workers=1),
                         lambda: self.open().ledger.acknowledge(reason="seen")):
                with self.subTest(name), seen("W0926") as said:
                    self.track()
                    runs()
                    good = self.lines()
                    self.put_lines(good[:keep])
                    for _ in range(2):  # at once, and after another run has written over the traces, or a reader's note
                        n = len(self.lines())
                        with self.assertRaisesRegex(ValueError, "a holdout is refused.*isn't known"):
                            self.open(holdout="2021-01-20", who="ab")
                        self.assertEqual(len(self.lines()), n)
                        then()
                    self.put_lines(good)
                self.assertTrue(said)
                shutil.rmtree(self.side)

    def test_both_files_put_back(self):
        """An older ledger.jsonl with its own ledger-last.json: the file of the sweep it doesn't name is the sign."""
        ds = self.track()
        old = self.lines(), self.last()
        weir.sweep(make, ds, grid={"fast": [3, 5]}, workers=1)
        os.remove(os.path.join(self.side, "maxima", "returns.f32"))
        self.put_lines(old[0]), self.last(old[1])
        with seen("W0926") as said:
            ds.ledger.stats()
        self.assertEqual(len(said), 1)
        self.assertIn("no line of the ledger names runs/000002.npz: lines were removed", said[0])

    def test_a_run_killed_before_its_line_leaves_no_sign(self):
        """What it wrote waits under another name, so the ledger is whole and a holdout can still be declared."""
        ds = self.track(bars().iloc[:300])
        make().backtest(ds)
        M = pooled(self)

        class Killed(BaseException):
            pass

        def write(fd, data):
            raise Killed
        for run in (lambda: make(9).backtest(ds), lambda: weir.sweep(make, ds, grid={"fast": [2, 4]}, workers=1)):
            with mock.patch.object(ledger.os, "write", write), mock.patch.object(ledger.os, "remove"), \
                    self.assertRaises(Killed):
                run()
        self.assertTrue(os.path.exists(os.path.join(self.side, "runs", "000003.npz.next")))
        np.testing.assert_array_equal(pooled(self), M)
        with seen() as said, contextlib.redirect_stdout(io.StringIO()):
            self.open(bars(), holdout=bars().index[300], who="ab").ledger.stats()
        self.assertEqual(said, [])

    def test_a_file_in_use_after_the_line(self):
        """Its last step waits; every reader and the next run have it all the same."""
        ds = self.track()
        real = os.replace

        def replace(a, b):
            if b.endswith((".npz", ".f32")):
                raise PermissionError(13, "Access is denied", b)
            return real(a, b)
        runs = [ds._grid().returns(make(f).backtest(bars(400)).equity) for f in (3, 5, 9)]
        before = len(self.lines())
        with mock.patch.object(ledger.os, "replace", replace), mock.patch.object(ledger.time, "sleep"), seen() as said:
            weir.sweep(make, ds, grid={"fast": [3, 5]}, workers=1, freq="D")
            make(9).backtest(ds)
            self.assertEqual(ds.ledger.stats()["n_ledger"], 3)
        self.assertEqual(len(self.lines()), before + 2)
        with seen() as said2:
            self.assertEqual(ds.ledger.stats()["n_ledger"], 3)
        self.assertEqual(said + said2, [])
        np.testing.assert_allclose(pooled(self), joint_maxima(runs, seed_of(ds)), atol=1e-6)


    def test_the_last_lines_file(self):
        """Runs that leave no other trace (a repeat, a flat trial, a signal without a score) are missed too."""
        for name, runs in (("a repeat", lambda ds: make().backtest(ds)), ("flat", lambda ds: flat().backtest(ds)),
                           ("no score", lambda ds: score_of().backtest(ds))):
            for then in (lambda ds: None, lambda ds: make().backtest(ds),
                         lambda ds: ds.ledger.acknowledge(reason="seen")):
                with self.subTest(name):
                    ds = self.track()
                    make().backtest(ds)
                    good = self.lines()
                    runs(ds)
                    self.put_lines(good)
                    with seen("W0926") as said:
                        ds.ledger.stats()
                    self.assertEqual(len(said), 1)
                    self.assertIn("the ledger ends at line 2, and had 3: lines were cut from its end", said[0])
                    with seen():
                        then(ds)
                        with self.assertRaisesRegex(ValueError, "a holdout is refused: the ledger ends at line 2"):
                            self.open(holdout="2021-01-20", who="ab")
                    shutil.rmtree(self.side)

    def test_the_last_lines_file_put_wrong(self):
        ds = self.track()
        for f in (3, 5, 9):
            make(f).backtest(ds)
        path, good, last = os.path.join(self.side, "ledger-last.json"), self.lines(), self.last()
        self.assertEqual(json.loads(last), {"line": 4, "sha256": hashlib.sha256(good[3][:-1]).hexdigest()})
        for what, says in ((None, "missing"), (b"", "damaged"), (b"{}", "damaged"), (b"[4]", "damaged"),
                           (last.replace(b"4", b"6", 1), "had 6")):
            with self.subTest(what):
                os.remove(path) if what is None else self.last(what)
                with seen("W0926") as said:
                    ds.ledger.stats()
                self.assertEqual(len(said), 1)
                self.assertIn(says, said[0])
                with seen(), self.assertRaisesRegex(ValueError, "a holdout is refused"):
                    self.open(holdout="2021-01-20", who="ab")
                self.last(last)
        # missing, then a run: it is made again, and what was found stays on the record until acknowledged
        os.remove(path)
        with seen("W0926") as said:
            make(11).backtest(ds)
        self.assertEqual(len(said), 1)
        self.assertEqual(json.loads(self.last())["line"], 5)
        for expect in (1, 0):
            with seen("W0926") as said:
                ds.ledger.stats()
            self.assertEqual(len(said), expect)
            ds.ledger.acknowledge(reason="seen")
        # two cut, and as many written instead: another line has the number
        self.put_lines(good), self.last(last)
        shutil.copytree(self.side, self.side + ".copy")
        self.put_lines(good[:3])
        os.remove(path)
        self.last(json.dumps({"line": 3, "sha256": json.loads(good[3])["prev"]}).encode())
        make(12).backtest(ds)
        self.last(last)
        with seen("W0926") as said:
            ds.ledger.stats()
        self.assertTrue(any("line 4 isn't the one that was written" in x for x in said), said)

    def test_behind_is_no_sign(self):
        """It is written after the line, so it can be behind; a copy of the directory is as whole as the directory."""
        ds = self.track()
        make().backtest(ds)
        old = self.last()
        make(9).backtest(ds)
        self.last(old)
        with seen() as said:
            ds.ledger.stats()
            make(11).backtest(ds)
            self.assertEqual(json.loads(self.last())["line"], 4)
            there = os.path.join(self.dir, "there")
            os.mkdir(there)
            shutil.copy(self.path, there), shutil.copytree(self.side, os.path.join(there, "bars.pkl.weir"))
            copy = weir.dataset(os.path.join(there, "bars.pkl"), loader=pd.read_pickle)
            self.assertEqual(copy.ledger.stats(), ds.ledger.stats())
        self.assertEqual(said, [])
        self.assertLess("ledger-last.json", "ledger.jsonl")  # copied by name, it is the older of the two

    def test_a_file_that_is_being_replaced(self):
        """On Windows it can't be opened for a moment: it is tried again there, and an error elsewhere."""
        self.track()
        path, real, count = os.path.join(self.side, "ledger-last.json"), open, [0]

        def busy(*a, **k):
            count[0] += 1
            if count[0] < 3:
                raise PermissionError(13, "Permission denied", path)
            return real(*a, **k)
        for name, tries in (("nt", 3), ("posix", 1)):
            count = [0]
            with self.subTest(name), mock.patch.object(ledger.os, "name", name), \
                    mock.patch.object(ledger.time, "sleep"), mock.patch("builtins.open", busy):
                if name == "nt":
                    self.assertTrue(ledger._contents(path))
                else:
                    self.assertRaises(PermissionError, ledger._contents, path)
            self.assertEqual(count, [tries])

    def test_both_files_gone(self):
        """The manifest is written after the first line: with it there and no line, lines are missing."""
        ds = self.track()
        score_of().backtest(ds)
        os.remove(os.path.join(self.side, "ledger.jsonl")), os.remove(os.path.join(self.side, "ledger-last.json"))
        for then in (lambda: None, lambda: score_of().backtest(ds), lambda: ds.ledger.acknowledge(reason="seen")):
            with seen("W0926") as said:
                self.open()
                then()
                with self.assertRaisesRegex(ValueError, "a holdout is refused: ledger-last.json is missing"):
                    self.open(holdout="2021-01-20", who="ab")
            self.assertTrue(said)

    def without_the_lock(self):
        """A reader's store where the directory can't be written."""
        store = ledger._Store(self.side)
        store.lock = mock.Mock(side_effect=PermissionError(13, "Permission denied"))
        return store

    def test_a_run_written_while_a_reader_without_the_lock_reads(self):
        """Between any two of its reads of the files: no line seems cut."""
        ds, store = self.track(), self.without_the_lock()
        make().backtest(ds)
        real, count = ledger._contents, [0]
        for at in range(1, 9):
            count = [0]

            def contents(path, at=at):
                count[0] += 1
                if count[0] == at:
                    with mock.patch.object(ledger, "_contents", real):
                        make(20 + at).backtest(ds)
                        weir.sweep(make, ds, grid={"fast": [40 + at, 60 + at]}, workers=1)
                return real(path)
            with mock.patch.object(ledger, "_contents", contents):
                lines, problems = store.read()
            self.assertEqual(problems, [], at)
        raw = store._raw

        def lines_later():
            make(9).backtest(ds)
            return raw()
        with mock.patch.object(store, "_raw", lines_later), mock.patch.object(ledger, "READS_AGAIN", 1):
            self.assertEqual([p for p in store.read()[1] if "cut" in p], [])
        with mock.patch.object(store, "_raw", side_effect=lambda: (raw(), make(11).backtest(ds))[0]), \
                mock.patch.object(ledger, "READS_AGAIN", 1):  # one look, and a run after its lines: none seems cut
            self.assertEqual([p for p in store.read()[1] if "cut" in p], [])
        self.put_lines(self.lines()[:-1])
        self.assertIn("lines were cut", " ".join(store.read()[1]))  # and what is wrong is still said

    def test_a_reader_without_the_lock_beside_a_busy_writer(self):
        ds, store = self.track(), self.without_the_lock()
        stop = threading.Event()

        def writes():
            for i in range(10_000):
                if stop.is_set():
                    return
                by_hand(ds, "sweep", [(np.arange(3) * 86_400_000_000, np.array([0.01, 0.02, 0.001 * i]))])
        writer = threading.Thread(target=writes)
        writer.start()
        try:
            wrong, reads = [], 0
            while len(self.lines()) < 150 or reads < 50:
                wrong, reads = wrong + store.read()[1], reads + 1
        finally:
            stop.set()
            writer.join()
        self.assertEqual(wrong, [])

    def test_a_disk_that_fails_after_the_line(self):
        """The line is written, so the result is given; the file is behind until the next line."""
        ds = self.track()
        real = ledger._Store._note_last
        with mock.patch.object(ledger._Store, "_note_last", side_effect=OSError(28, "No space left on device")), \
                seen() as said:
            make().backtest(ds)
            ds.ledger.stats()
        self.assertEqual(said, [])
        self.assertEqual(json.loads(self.last())["line"], 1)
        self.assertIs(ledger._Store._note_last, real)
        make(9).backtest(ds)
        self.assertEqual(json.loads(self.last())["line"], 3)

    def test_killed_at_every_step(self):
        """A process that dies before any one of its writes, or halfway through the line: nothing is said to be wrong,
        what was locked stays locked, and a look that is recorded is the only one."""
        whole = bars()

        def declare():
            self.open(whole, track=True, who="ab", freq="D")

        def add():
            self.open(holdout="2021-01-20", who="ab")
        jobs = {"tracking starts": (None, declare),
                "a backtest": (lambda: self.track(whole), lambda: make().backtest(self.open())),
                "a sweep": (lambda: self.track(whole),
                            lambda: weir.sweep(make, self.open(), grid={"fast": [3, 5]}, workers=1)),
                "a holdout": (lambda: self.track(whole), add),
                "an unlock": (lambda: self.hold(whole), lambda: self.open().unlock(make(), reason="x", who="ab")),
                "acknowledged": (lambda: self.track(whole), lambda: self.open().ledger.acknowledge(reason="x")),
                "revised": (lambda: self.track(whole), lambda: self.open(bars(430)))}
        for name, (before, job) in jobs.items():
            shutil.rmtree(self.side, True)
            self.write(whole)
            if before is not None:
                before()
            n = len(self.lines()) if before is not None else 0
            left = self.left_at_every_step(job)
            halves = 0
            for step, there in enumerate(left, 1):
                shutil.rmtree(self.side, True)
                if os.path.exists(there):
                    shutil.copytree(there, self.side)
                ledger._OPEN.clear()  # as in a new process
                with self.subTest(name, step=step), seen() as said:
                    again = {"track": True, "who": "ab", "freq": "D"} if before is None else {}
                    ds = self.open(**again)
                    ds.ledger.stats()
                    kinds = [json.loads(x)["kind"] for x in self.lines() if x.endswith(b"\n")]
                    held = ds._manifest["holdouts"]
                    if name == "a holdout":  # recorded, and so locked; or not at all
                        self.assertEqual(len(held), int("declare" in kinds[n:]))
                    if name == "an unlock":
                        self.assertEqual(held[0]["state"], "spent" if "unlock" in kinds else "locked")
                        self.assertEqual(len(ds), 400 if "unlock" in kinds else 274)
                    make(17).backtest(ds.between("2020-02-01", "2020-06-01"))
                    ds.ledger.stats()
                bad = [m for m in said if m.startswith("W0926")]
                if bad and all("was cut off" in m for m in bad):  # half a line was written: that is said (D10)
                    halves += 1
                else:
                    self.assertEqual(bad, [], (name, step))
            self.assertGreaterEqual(len(left), 5, name)
            self.assertEqual(halves, int(before is not None), name)

    def left_at_every_step(self, job) -> list:
        """What a process that dies in ``job`` leaves of the directory: a copy of it just before each write, or once half
        the line is written, and one when the job is done. What a process hasn't flushed is in neither. Copies, and not
        processes that die: a forked one can crash on macOS in the libraries' own threads, and a new one for each step
        takes minutes."""
        copies = os.path.join(self.dir, "left")
        shutil.rmtree(copies, True)
        left, copying = [], [False]

        def copy():
            left.append(os.path.join(copies, str(len(left) + 1)))
            copying[0] = True  # the copy's own writes aren't steps
            try:
                if os.path.exists(self.side):  # Windows can't read a lock that is held, and an empty file says nothing
                    shutil.copytree(self.side, left[-1], ignore=shutil.ignore_patterns(".lock"))
            finally:
                copying[0] = False

        def watched(real, half):
            def call(*a, **k):
                if not copying[0]:
                    if half:
                        fd, data = a
                        at = os.lseek(fd, 0, os.SEEK_CUR)
                        real(fd, data[:len(data) // 2])
                        copy()
                        os.ftruncate(fd, at)
                        os.lseek(fd, at, os.SEEK_SET)
                    else:
                        copy()
                return real(*a, **k)
            return call
        names = [("replace", False), ("fsync", False), ("remove", False), ("write", True), ("makedirs", False)]
        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()):
            for name, half in names:
                stack.enter_context(mock.patch.object(ledger.os, name, watched(getattr(os, name), half)))
            job()
        copy()
        return left

    def test_a_process_that_dies_drops_the_lock(self):
        """Killed while it writes its line: the next one isn't kept waiting, and the half line is said."""
        ds = self.track()
        p = multiprocessing.get_context("spawn").Process(target=_dies_in_its_line, args=(self.path,))
        p.start()
        p.join(120)
        self.assertEqual(p.exitcode, 9)
        self.assertFalse(self.lines()[-1].endswith(b"\n"))
        with seen("W0926") as said:
            make().backtest(ds)
        self.assertEqual(len(said), 1)
        self.assertIn("was cut off", said[0])
        self.assertEqual([json.loads(x)["id"] for x in self.lines()], [1, 2])


class Copies(Held):
    def test_pickle(self):
        ds = self.hold()
        sw = weir.sweep(make, ds, grid={"fast": [3, 5]}, workers=1)
        view = pickle.loads(pickle.dumps(ds.between("2020-02-01", "2020-06-01")))
        copy = pickle.loads(pickle.dumps(ds))
        make().backtest(copy), make().backtest(view)
        self.assertEqual(ds.ledger.stats()["looks"], 3)
        self.assertEqual(copy.fingerprint, ds.fingerprint)
        self.assertEqual(copy.frame().index.max(), pd.Timestamp("2020-09-30"))
        self.assertNotIn(np.float64(bars()["close"].iloc[-1]).tobytes(), pickle.dumps(ds))  # no locked row goes along
        self.assertEqual(pickle.loads(pickle.dumps(sw)).report(draws=50, blocks=4)["n_ledger"], 3)
        self.assertTrue(math.isfinite(copy.unlock(make(), reason="x", who="ab").stats["sharpe"]))
        shutil.rmtree(self.side)
        with contextlib.redirect_stdout(io.StringIO()):
            ds = weir.dataset(self.path, track=True, holdout=CUT, who="ab", loader=lambda p: pd.read_pickle(p))
        copy = pickle.loads(pickle.dumps(ds))
        make().backtest(copy)
        with self.assertRaisesRegex(ValueError, "loader="):
            copy.unlock(make(), reason="x", who="ab")

    def test_a_spawned_pool(self):
        ds = self.track(bars(150))
        with multiprocessing.get_context("spawn").Pool(2) as pool:
            got = pool.map(_sharpe, [(ds, f) for f in (3, 5, 9)])
        self.assertEqual(got, [make(f).backtest(bars(150)).stats(365, "D")["sharpe"] for f in (3, 5, 9)])
        self.assertEqual(ds.ledger.stats()["looks"], 6)  # three there, and the three just now, recognised


def _sharpe(job):
    ds, fast = job
    return make(fast).backtest(ds).stats(365, "D")["sharpe"]


class LongGrids(Case):
    def test_more_periods_than_are_kept(self):
        """Kept, drawn again or drawn on several threads, a period's multipliers are the same."""
        starts = [int(x) for x in np.arange(700) * 86_400_000_000]
        want = np.stack([draws_of(9, x) for x in starts])
        with mock.patch.object(ledger, "_CACHED", 300):
            m = ledger._Multipliers(9)
            for part in (slice(0, 100), slice(0, 700), slice(250, 320), slice(400, 700), slice(None, None, -1)):
                np.testing.assert_array_equal(m.rows(starts[part]), want[part])
            self.assertEqual(len(m.at), 300)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                ds = self.track(bars(310))
            self.assertIn("bars.pkl has 310 periods, more than Weir keeps random numbers for (300)", out.getvalue())
            make().backtest(ds)
            trial = ds._grid().returns(make().backtest(ds._rows.frame).equity)
        np.testing.assert_allclose(pooled(self), joint_maxima([trial], seed_of(ds)), atol=1e-6)

    def test_several_datasets_keep_theirs(self):
        first, second = ledger._multipliers(101), ledger._multipliers(102)
        day = 86_400_000_000
        with mock.patch.object(ledger, "_CACHED", 50):
            for m in (first, second):
                m.rows([k * day for k in range(20)])
            ledger._forget_multipliers()
            self.assertIs(ledger._multipliers(101), first)
            self.assertIs(ledger._multipliers(102), second)
            ledger._multipliers(103).rows([k * day for k in range(20)])
            ledger._forget_multipliers()  # more than one may have: the one used longest ago goes
        self.assertEqual(list(ledger._MULTIPLIERS)[-2:], [102, 103])
        self.assertNotIn(101, ledger._MULTIPLIERS)

    def test_each_row_a_period(self):
        """``freq=None`` is an answer, not the default."""
        ds = self.track(bars(300, freq="6h"), freq=None)
        self.assertIsNone(ds._manifest["freq"])
        make().backtest(ds)
        self.assertEqual(ds.ledger.trials()["periods"].tolist(), [299])
        self.open(freq=None)
        with self.assertRaisesRegex(ValueError, "tracked with freq=None"):
            self.open(freq="D")
        shutil.rmtree(self.side)
        self.assertEqual(self.open(track=True, who="ab")._manifest["freq"], "B")
        with self.assertRaisesRegex(ValueError, "tracked with freq='B', not None"):
            self.open(freq=None)


class Recognition(Held):
    def kinds(self):
        return [json.loads(x)["kind"] for x in self.lines()]

    def test_plain_frames_of_the_data_are_recorded(self):
        for df, prog in ((bars(), make()), (panel(), make(sleeves=3)), (panel(), book()), (panel(), score_of())):
            ds = self.track(df)
            prog.backtest(ds)
            for frame in (ds.frame(), pd.read_pickle(self.path), df.iloc[len(df) // 3:], df[["open", "high", "low", "close"]],
                          df.set_axis(df.index if isinstance(df.index, pd.MultiIndex) else df.index.tz_localize("UTC"))):
                prog.backtest(frame)
            self.assertEqual(self.kinds(), ["declare"] + ["backtest"] * 6)
            lines = [json.loads(x) for x in self.lines()]
            self.assertEqual(lines[2]["data"], lines[1]["data"])
            self.assertEqual(lines[4]["data"], ledger._Rows.of(df.iloc[len(df) // 3:], "").fingerprint())
            if prog.name != "momentum":  # the same frame is the same trial; its last two thirds are another
                self.assertEqual(ds.ledger.stats()["n_ledger"], 2)
            sw = weir.sweep(lambda n, p=prog: p, ds.frame(), grid={"n": [1]}, workers=1, score=lambda x: x.groupby(
                level=0).mean())
            self.assertEqual(self.kinds()[-1], "sweep")
            self.assertIn("n_ledger", sw.report(draws=50, blocks=4))
            shutil.rmtree(self.side)

    def test_other_libraries(self):
        df = bars()
        self.hold(df)
        with contextlib.suppress(ImportError):
            import pyarrow as pa
            table = pa.Table.from_pandas(df.reset_index(), preserve_index=False)
            make().backtest(table.slice(0, 200))
            with seen("W0927") as said:
                make().backtest(table)
            self.assertEqual(len(said), 1)
            self.assertEqual(self.kinds(), ["declare", "backtest", "untracked"])

    def test_a_locked_holdout_is_seen(self):
        df = bars()
        ds = self.hold(df)
        make().backtest(ds)
        whole, tail = pd.read_pickle(self.path), df[CUT:]
        for k, run in enumerate((lambda: make().backtest(whole), lambda: make().backtest(tail),
                                 lambda: weir.sweep(make, whole, grid={"fast": [3, 5]}, workers=1),
                                 lambda: weir.sweep(make, whole, grid={"fast": [3, 5]}, workers=2)), 1):
            with seen("W0927") as said:
                run()
            self.assertEqual(len(said), 1)
            self.assertIn("rows of bars.pkl's locked holdout (from 2020-10-01); recorded as an untracked look", said[0])
            self.assertEqual(self.kinds()[2:], ["untracked"] * k)
            self.assertEqual(ds.ledger.stats()["untracked"], k)
        got = ds.ledger.stats()
        self.assertEqual((got["looks"], got["holdout"]), (1, "locked"))
        # what they made before the holdout are trials like any other: make(5)'s is the one there was, make(3)'s is new
        self.assertEqual(got["n_ledger"], 2)
        rep = weir.sweep(make, ds, grid={"fast": [3]}, workers=1).report(draws=50, blocks=4)
        self.assertEqual(rep["untracked"], 4)
        with self.assertRaisesRegex(ValueError, "still locked"):
            ds.declare_next_holdout(who="ab")

    def test_rows_that_came_after_the_declaration(self):
        whole = bars(420)
        self.hold(whole.iloc[:300])
        with seen("W0927") as said:
            make().backtest(pd.concat([whole[:"2020-09-30"], whole.iloc[310:]]))
        self.assertEqual(len(said), 1)

    def test_the_file_opened_without_its_ledger(self):
        """A ledger kept elsewhere is found only if ``ledger_dir=`` says where; its rows are recognised all the same."""
        away = os.path.join(self.dir, "ledgers")
        self.hold(ledger_dir=away)
        plain = self.open()
        self.assertFalse(plain.tracked)
        self.side = os.path.join(away, "bars.pkl.weir")
        with seen("W0927") as said:
            make().backtest(plain)
            weir.sweep(make, plain, grid={"fast": [3]}, workers=1)
        self.assertEqual(len(said), 2)
        make().backtest(plain.between("2020-01-01", "2020-08-01"))
        self.assertEqual(self.kinds(), ["declare", "untracked", "untracked", "backtest"])

    def test_only_rows_added_since_the_declaration(self):
        whole = bars(60_000, freq="h")  # so many that the evenly spaced samples miss a few rows at the end
        old, new = whole.iloc[:59_950], whole.iloc[59_980:59_998]
        with contextlib.redirect_stdout(io.StringIO()):
            self.track(old, holdout=whole.index[5_000])
        self.open(whole)
        with seen("W0927") as said:
            make(2, 4).backtest(new)
        self.assertEqual(len(said), 1)
        shutil.rmtree(self.side)
        self.track(old)
        self.open(whole)
        make(2, 4).backtest(new)
        self.assertEqual(self.kinds(), ["declare", "revise", "backtest"])

    def test_columns_in_other_shapes(self):
        df = bars()
        ds = self.hold(df)
        four = ["open", "high", "low", "close"]
        seen_ = df[:"2020-09-30"]
        shapes = {"series": lambda d: {c: d[c] for c in four}, "arrays": lambda d: {c: d[c].to_numpy() for c in four}}
        want = make().backtest(ds).equity.to_numpy()
        sha = ds.ledger.trials()["returns"].iloc[0]
        for name, shape in shapes.items():
            for how, run in (("dict", lambda x: make().backtest(x)), ("keywords", lambda x: make().backtest(**x)),
                             ("sweep", lambda x: weir.sweep(make, x, grid={"fast": [5]}, workers=1).result(0)),
                             ("sweep columns", lambda x: weir.sweep(make, None, columns=x, grid={"fast": [5]},
                                                                    workers=1).result(0))):
                with self.subTest(name, how=how):
                    with seen("W0927") as said:
                        np.testing.assert_array_equal(run(shape(seen_)).equity.to_numpy(), want)
                    self.assertEqual(said, [])
                    self.assertIn(self.kinds()[-1], ("backtest", "sweep"))
                    self.assertEqual(ds.ledger.trials()["returns"].iloc[-1], sha)  # the same trial
                    with seen("W0927") as said:
                        run(shape(df))
                    self.assertEqual(len(said), 1)
                    self.assertEqual(self.kinds()[-1], "untracked")
        n = len(self.lines())
        with seen("W0927"):
            make().backtest(df.reset_index()), make().backtest(df.reset_index(drop=True))
        self.assertEqual(self.kinds()[n:], ["untracked"] * 2)
        shutil.rmtree(self.side)
        long = panel()
        self.hold(long)
        wide = {c: long[c].unstack() for c in four}
        with seen("W0927") as said:
            make(sleeves=3).backtest(**wide), make(sleeves=3).backtest(wide)
        self.assertEqual(len(said), 2)
        make(sleeves=3).backtest(**{c: v[:"2020-09-30"] for c, v in wide.items()})
        self.assertEqual(self.kinds(), ["declare", "untracked", "untracked", "backtest"])

    def test_the_same_file_under_two_ledgers(self):
        df = bars()
        one = self.track(df)
        away = os.path.join(self.dir, "other")
        self.hold(df, ledger_dir=away, freq="W")
        sides = (self.side, os.path.join(away, "bars.pkl.weir"))
        for k, run in enumerate((lambda: make().backtest(df), lambda: make().backtest(one),
                                 lambda: weir.sweep(make, one, grid={"fast": [3, 5]}, workers=1, freq="D"),
                                 lambda: weir.sweep(make, df, grid={"fast": [3, 5]}, workers=2, freq="W")), 1):
            with seen("W0927") as said:
                run()
            self.assertEqual(len(said), 1)
            got = []
            for self.side in sides:
                got.append(self.kinds())
            self.assertEqual((len(got[0]), got[1]), (k + 1, ["declare"] + ["untracked"] * k))
        self.assertNotIn("untracked", got[0])
        self.assertEqual(one.ledger.trials()["periods"].unique().tolist(), [399])
        both = self.open(ledger_dir=away)
        self.assertEqual(both.ledger.trials()["periods"].unique().tolist(), [39])  # whole weeks before the holdout
        self.assertEqual((one.ledger.stats()["n_ledger"], both.ledger.stats()["n_ledger"]), (2, 2))

    def test_an_untracked_look_is_a_read(self):
        """A run on a plain frame counts for the late-holdout rule (D6)."""
        whole = bars(420)
        self.track(whole.iloc[:200])
        make().backtest(whole.iloc[:250])
        self.open(whole)
        with self.assertRaisesRegex(ValueError, f"up to {whole.index[249].date()}"):
            self.open(holdout=whole.index[220], who="ab")

    def test_after_the_unlock(self):
        ledger._SAID.clear()
        ds = self.hold()
        ds.unlock(make(), reason="x", who="ab")
        with seen() as said:
            make(9).backtest(ds.holdout_frame())
        self.assertEqual([m[:5] for m in said], ["W0928"])
        self.assertEqual(self.kinds()[-1], "backtest")
        self.assertIs(json.loads(self.lines()[-1])["spent"], True)

    def test_what_is_not_the_data(self):
        df = bars()
        self.hold(df)
        n = len(self.lines())
        other = bars(seed=9)
        rounded = df.copy()
        rounded[["open", "high", "low", "close"]] = rounded[["open", "high", "low", "close"]].round(2)

        @signal
        def renamed(px: Price) -> Ratio:
            return px / lag(px, 1)

        @signal
        def by_volume(volume: weir.Volume) -> weir.Volume:
            return volume - lag(volume, 1)
        with seen("W0927") as said:
            make().backtest(other)  # `volume` is the same constant in both: that says nothing
            make().backtest(rounded)
            by_volume.backtest(other[["volume"]])
            renamed.backtest(df[["close"]].rename(columns={"close": "px"}))
            make().backtest(other.reset_index(drop=True))
            make().backtest({c: other[c].to_numpy() for c in other})
            make().backtest({c: df[c].to_numpy()[7:] for c in df})  # no times, and not as many rows as the data
            make().backtest(df.set_axis(df.index + pd.Timedelta("1h")))
        self.assertEqual(said, [])
        self.assertEqual(len(self.lines()), n)

    def test_a_flag_that_agrees_is_not_the_data(self):
        """Other prices beside another random 0/1 column, or beside the same calendar column."""
        @signal
        def scaled(px: Price, risk: Ratio) -> Ratio:
            return risk

        @signal
        def other(close: Price, risk: Ratio) -> Ratio:
            return risk
        for k in range(20):
            rng = np.random.default_rng(k)
            df = bars(400)
            ours = pd.DataFrame({"px": df["close"], "risk": rng.integers(0, 2, 400).astype(float),
                                 "weekday": df.index.dayofweek.astype(float)})
            self.hold(ours)
            theirs = bars(400, seed=k + 50)[["close"]].assign(risk=rng.integers(0, 2, 400).astype(float))
            with seen("W0927") as said:
                other.backtest(theirs), other.backtest(theirs.assign(risk=ours["risk"]))
                other.backtest(theirs.assign(risk=ours["weekday"], weekday=ours["weekday"]))
            self.assertEqual(said, [])
            self.assertEqual(self.kinds(), ["declare"])
            with seen("W0927") as said:
                scaled.backtest(ours)
            self.assertEqual(len(said), 1)
            shutil.rmtree(self.side)

    def test_one_ledger_that_cannot_be_written(self):
        df = bars()
        one = self.track(df)
        two = self.track(df, ledger_dir=os.path.join(self.dir, "other"))
        real = ledger._Store.append

        def broken(*stores):
            def append(store, *a, **k):
                if store.dir in stores:
                    raise OSError(28, "No space left on device")
                return real(store, *a, **k)
            return mock.patch.object(ledger._Store, "append", append)
        a, b = one._store.dir, two._store.dir
        for down in (a, b):
            for run in (lambda: make().backtest(one), lambda: weir.sweep(make, df, grid={"fast": [3, 5]}, workers=1)):
                with broken(down), seen("W0926") as said:
                    got = run()
                self.assertEqual(len(said), 1)
                self.assertIn(f"this run is not in bars.pkl's ledger in {down} (but in another of", said[0])
                self.assertIn("No space left on device", said[0])
                if isinstance(got, weir.SweepResult):
                    self.assertGreaterEqual(got.report(draws=50, blocks=4)["n_ledger"], 2)
        self.assertEqual((one.ledger.stats()["looks"], two.ledger.stats()["looks"]), (2, 2))
        with broken(a, b), self.assertRaises(OSError):  # counted nowhere: no result
            make().backtest(df)

    def test_weirs_own_runs_are_not_recognised(self):
        ds = self.track()
        frame = ds.frame()
        sw = weir.sweep(make, frame, grid={"fast": [3, 5]}, workers=2)
        n = len(self.lines())
        self.assertEqual(n, 2)
        sw.result(0), sw.random_entry_control(runs=2, workers=2), make().live().warmup(frame)
        self.assertEqual(len(self.lines()), n)
        weir.research.random_entry_control(make(), frame, runs=3)
        self.assertEqual(len(self.lines()), n + 1)
        rep = weir.research.fragility(make(), frame, costs=(2,), workers=1)
        rep.result("baseline")
        self.assertEqual(len(self.lines()), n + 2)

    def test_nothing_is_checked_when_nothing_is_open(self):
        with mock.patch.object(ledger, "_recognise", side_effect=AssertionError("checked")):
            self.assertEqual(ledger._OPEN, {})
            make().backtest(bars())
            self.open(bars())  # untracked
            make().backtest(bars())
            weir.sweep(make, bars(), grid={"fast": [3]}, workers=1)
        self.track()
        with mock.patch.object(ledger, "_recognise", side_effect=AssertionError("checked")), \
                self.assertRaisesRegex(AssertionError, "checked"):
            make().backtest(bars(seed=4))

    def test_a_directory_that_is_gone_is_forgotten(self):
        self.track()
        shutil.rmtree(self.side)
        make().backtest(bars())
        self.assertEqual(ledger._OPEN, {})

    def test_turning_it_off_is_on_the_record(self):
        self.addCleanup(ledger._LOOKING.__setitem__, 0, True)
        ds = self.hold()
        weir.ledger.recognise(True)  # it is on
        self.assertEqual(self.kinds(), ["declare"])
        weir.ledger.recognise(False)
        with seen("W0927") as said:
            make().backtest(bars())
        self.assertEqual(said, [])
        first, self.path = self.path, os.path.join(self.dir, "second.pkl")
        self.side = self.path + ".weir"
        self.track(bars(seed=5)), self.open()  # opened while it is off: said there too, once
        self.assertEqual(self.kinds(), ["declare", "recognise"])
        weir.ledger.recognise(True)
        self.assertEqual(self.kinds(), ["declare", "recognise", "recognise"])
        self.side = first + ".weir"
        self.assertEqual(self.kinds(), ["declare", "recognise", "recognise"])
        self.assertEqual(ds.ledger.entries()["reason"].tolist()[1:], ["recognition turned off", "recognition turned on"])
        make().backtest(ds)
        with self.assertRaises(TypeError):
            weir.ledger.recognise(0)


# =====================================================================================================================
class Sample(Held):
    """What the manifest keeps of the data: a mark of 4 bits for each of some rows (question 8)."""

    def closes(self, n=2000, seed=0):
        """One column of prices on a grid of cents: the easiest to guess."""
        return (bars(n, seed=seed)[["close"]] * 100).round() / 100

    def one_price(self, n):
        """Bars that hold one price each: no harder to guess, and a strategy can run on them."""
        close = self.closes(n)["close"]
        return pd.DataFrame({c: close for c in ("open", "high", "low", "close")})

    def test_no_value_can_be_read_back(self):
        """Whoever holds the directory has the salt, and can try every price: each mark still fits one in sixteen."""
        df = self.closes(6000)
        ds = self.track(df)
        with open(os.path.join(self.side, "manifest.json")) as f:
            m = json.load(f)
        sample = m["sample"]
        self.assertEqual(set(sample), {"t", "columns", "marks"})
        self.assertEqual((len(sample["t"]), len(sample["marks"])), (16, 16))
        self.assertRegex(sample["marks"], "^[0-9a-f]{16}$")
        self.assertGreaterEqual(np.diff(sample["t"]).min(), 250 * 86_400_000_000)
        marks = np.array(list(self.marks_of(np.arange(5_000, 15_000) / 100.0, m["id"])))
        for mark in "0123456789abcdef":
            self.assertGreater(np.count_nonzero(marks == mark), 500)  # of 10,000 prices tried
        at = np.flatnonzero(np.isin(ds._rows.us, sample["t"]))
        self.assertEqual(ledger._marks(ds._rows, at, ["close"], m["id"]), sample["marks"])
        with open(os.path.join(self.side, "manifest.json"), "rb") as f:
            text = f.read()
        for x in df["close"].iloc[at]:
            self.assertNotIn(np.float64(x).tobytes().hex().encode(), text)
            self.assertNotIn(repr(float(x)).encode(), text)

    @staticmethod
    def marks_of(prices, salt):
        """The mark of every price in a file of closes alone."""
        rows = ledger._Rows.of(pd.DataFrame({"close": prices}, index=pd.date_range("2000", periods=len(prices), freq="s")),
                               "x")
        return ledger._marks(rows, np.arange(len(prices)), ["close"], salt)

    def followed(self, n, ticks, seed):
        """How many marked closes the likeliest path of prices through the marks finds, for a close that moves
        ``ticks`` cents a day: ``(found, marked)``. The attacker knows that number, and the level within 40 dollars."""
        cents = 10_000 + np.cumsum(np.rint(np.random.default_rng(seed).normal(0, ticks, n))).astype(int)
        df = pd.DataFrame({"close": cents / 100.0}, index=pd.date_range("2000-01-03", periods=n))
        sample = ledger._marked(ledger._Rows.of(df, "x"), f"{seed:016x}")
        at = np.searchsorted(df.index.as_unit("us").asi8, sample["t"])
        grid = np.arange(cents.min() - 2000, cents.max() + 2001)
        marks = np.array(list(self.marks_of(grid / 100.0, f"{seed:016x}")))
        fits = [marks == c for c in sample["marks"]]
        f = np.fft.rfftfreq(2 * len(grid))

        def step(p, days):  # the prices some days later: a normal move
            blur = np.exp(-2 * (np.pi * f * ticks) ** 2 * days)
            return np.maximum(np.fft.irfft(np.fft.rfft(p, 2 * len(grid)) * blur)[:len(grid)], 0)
        ahead = [fits[0] / fits[0].sum()]
        for i in range(1, len(at)):
            p = step(ahead[-1], at[i] - at[i - 1]) * fits[i]
            ahead.append(p / p.sum())
        back, found = np.ones(len(grid)), 0
        for i in range(len(at) - 1, -1, -1):
            found += grid[np.argmax(ahead[i] * back)] == cents[at[i]]
            if i:
                back = step(back * fits[i], at[i] - at[i - 1])
                back /= back.max()
        return found, len(at)

    def test_prices_cannot_be_followed_from_mark_to_mark(self):
        """A price that moves little from one row to the next: neighbouring marks would tell its path."""
        with mock.patch.object(ledger, "MARKS", 1024), mock.patch.object(ledger, "APART", 1):  # the attack works
            found, marked = np.sum([self.followed(1000, 2, seed) for seed in range(2)], axis=0)
        self.assertGreater(found / marked, 0.7)
        for n in (1000, 4000, 20_000):
            with self.subTest(n):
                found, marked = np.sum([self.followed(n, 2, seed) for seed in range(25)], axis=0)
                self.assertLess(found / marked, 0.08)

    def test_older_manifests_add_nothing_near(self):
        """The marks of every version of the manifest together (as git keeps them) are as far apart as one's."""
        df, seen_at = self.closes(3000), set()
        for n in (400, 450, 700, 1000, 1001, 1300, 2000, 2990, 3000):
            now = df.iloc[:n] if n != 2000 else df.iloc[:n] * 2.0  # and one revision
            with seen():
                self.track(now) if n == 400 else self.open(now)
            with open(os.path.join(self.side, "manifest.json")) as f:
                sample = json.load(f)["sample"]
            self.assertLessEqual(seen_at, set(sample["t"]))  # those that were marked stay
            seen_at |= set(sample["t"])
        self.assertGreater(len(seen_at), 5)
        self.assertGreaterEqual(np.diff(sorted(seen_at)).min(), 250 * 86_400_000_000)
        rows = ledger._Rows.of(panel(3000), "x")
        sample = ledger._marked(rows, "00")
        self.assertEqual(len(sample["t"]), 12)
        self.assertGreater(len(set(sample["instrument"])), 1)

    def kept(self):
        """Every byte the directory holds, a sweep's file unpacked."""
        out = []
        for folder, _, names in os.walk(self.side):
            for name in names:
                with open(os.path.join(folder, name), "rb") as f:
                    data = f.read()
                if name.endswith(".npz"):
                    with np.load(io.BytesIO(data)) as z:
                        data = b"".join(z[k].tobytes() for k in z)
                out.append(data)
        return b"".join(out)

    def test_few_rows_have_no_fingerprint(self):
        """The sha256 of a day's rows is found by trying each price: none is kept, of a run or of a holdout."""
        df = self.one_price(400)
        day = df.index[200]

        def tried(rows, at):  # one row's fingerprint, whatever its price
            one = rows.iloc[[at]].copy()
            for cents in range(-300, 301):
                yield ledger._Rows.of(one + cents / 100.0, "").fingerprint()
        ds = self.track(df)

        @strategy(size=weir.percent_of_equity(100), capital=10_000.0)
        def held(open: Price, high: Price, low: Price, close: Price) -> weir.Orders:
            return weir.Orders(entry=close / close)
        for d in (day, df.index[201]):
            held.backtest(ds.between(d, d + pd.Timedelta("1D")))
        held.backtest(ds.between(day, day + pd.Timedelta("2D")))
        with contextlib.redirect_stdout(io.StringIO()) as said:
            ds = self.open(holdout=df.index[-1], who="ab")
        self.assertIn("locked, 1 row;", said.getvalue())
        kept = self.kept()
        for at in (200, 201, 399):
            for sha in tried(df, at):
                self.assertNotIn(sha.encode(), kept)
        self.assertNotIn(ledger._Rows.of(df, "").fingerprint(), json.dumps(ds._manifest))  # it, and all before it
        self.assertIn(ds._sha().encode(), kept)  # many rows keep theirs
        # what read them still works: runs on different rows are different, and a repeat is one
        e = ds.ledger.entries()
        self.assertEqual(e["data"].tolist()[1:4], [""] * 3)
        self.assertEqual(ds.ledger.stats()["n_all"], 3)
        held.backtest(ds.between(day, day + pd.Timedelta("2D")))
        self.assertEqual(ds.ledger.stats()["n_all"], 3)
        ones = ds.ledger.trials()["returns"].tolist()
        self.assertEqual([x is None for x in ones[:2]], [False, False])  # flat on their one day: nothing to find
        h = ds.unlock(held, reason="x", who="ab")
        self.assertIsNone(h.record["holdout"]["as_declared"])
        self.assertNotIn("NOT the ones", repr(h))

    def test_a_single_return_has_no_hash(self):
        one = ledger._row(1, None, (np.array([0]), np.array([0.0123])))
        self.assertFalse(one["returns"].any())
        self.assertTrue(ledger._row(1, None, (np.array([0, 1]), np.array([0.0123, 0.0])))["returns"].any())

    def test_what_few_rows_are(self):
        """64 rows that differ from the one before: rows alone don't count, as a price that stands still tells itself."""
        def told(values):
            x = pd.DataFrame({"close": values}, index=pd.date_range("2020", periods=len(values)))
            rows = ledger._Rows.of(x, "x")
            self.assertIn(rows.told(), (None, rows.fingerprint()))
            return rows.told() is not None
        self.assertTrue(told(np.arange(65.0)))
        self.assertFalse(told(np.arange(64.0)))
        self.assertFalse(told(np.repeat(np.arange(64.0), 10)))
        self.assertFalse(told(np.full(1000, np.nan)))
        self.assertTrue(told([str(x) for x in range(65)]))
        self.assertFalse(told(["a"] * 1000))

    def test_a_holdout_of_few_rows_that_changed(self):
        """Without a fingerprint a changed value isn't known; a changed number of rows is."""
        df = self.one_price(400)
        for name, other, says in (("the same", df, None), ("a value", df.copy(), None),
                                  ("a row gone", df.drop(df.index[395]), False)):
            if name == "a value":
                other.iloc[395] += 1.0
            with self.subTest(name), contextlib.redirect_stdout(io.StringIO()), seen():
                self.track(df, holdout=df.index[390])
                h = self.open(other).unlock(flat(), reason="x", who="ab")
                self.assertIs(h.record["holdout"]["as_declared"], says)
                shutil.rmtree(self.side)

    def test_a_short_file(self):
        """Too few rows for a fingerprint: added rows and another number of rows are still seen."""
        df = self.closes(400)
        self.track(df.iloc[:40])
        for now, n, kind in ((40, 0, None), (50, 0, "appended"), (48, 1, "revised"), (300, 0, "appended")):
            with seen("W0925") as said:
                ds = self.open(df.iloc[:now])
            with self.subTest(now):
                self.assertEqual(len(said), n)
                if kind:
                    self.assertEqual(json.loads(self.lines()[-1])["change"], kind)
            if n:
                self.assertIn("(50 rows, 2020-01-01 to 2020-02-19 is now 48 rows, 2020-01-01 to 2020-02-17)", said[0])
        self.assertEqual(len(ds.ledger.entries()), 4)

    def test_nothing_of_a_holdouts_rows(self):
        """Two files that differ in the holdout alone: only its fingerprint and that of the whole differ."""
        kept = []
        for seed in (1, 2):
            df = bars()
            df.loc[CUT:] = bars(seed=seed)[CUT:].to_numpy()
            with mock.patch.object(ledger.secrets, "token_hex", lambda n: "00" * n), \
                    mock.patch.object(ledger, "_now", lambda: "2026-12-27T00:00:00Z"), \
                    mock.patch.object(ledger.secrets, "randbits", lambda n: 1):
                self.hold(df)
            with open(os.path.join(self.side, "manifest.json")) as f:
                m = json.load(f)
            self.assertLess(max(m["sample"]["t"]), pd.Timestamp(CUT).value // 1000)
            kept.append(m)
            shutil.rmtree(self.side)
        a, b = kept
        for m in kept:
            del m["fingerprints"]["holdout"], m["fingerprints"]["all"], m["holdouts"][0]["fingerprint"]
        self.assertEqual(a, b)

    def test_a_holdout_over_marked_rows(self):
        """Declared at the start or later: the marks of its rows go, and none is made there."""
        df = self.closes(3000)
        for late in (False, True):
            with self.subTest(late), contextlib.redirect_stdout(io.StringIO()):
                if late:
                    self.track(df)
                    self.open(holdout=df.index[1500], who="ab")
                else:
                    self.track(df, holdout=df.index[1500])
                with open(os.path.join(self.side, "manifest.json")) as f:
                    t = json.load(f)["sample"]["t"]
                self.assertEqual(len(t), 6)
                self.assertLess(max(t), df.index[1500].value // 1000)
                shutil.rmtree(self.side)

    def test_revised_or_other_data(self):
        """With ``ledger_dir=``: a file that is at least half the same, by the marked rows, is a revision."""
        df = bars(5000)
        self.enterContext(mock.patch.object(ledger.secrets, "token_hex", lambda n: "00" * n))  # the same marks always
        away = os.path.join(self.dir, "ledgers")
        rng = np.random.default_rng(0)

        def changed(share):
            out = df.copy()
            at = rng.choice(len(df), int(share * len(df)), replace=False)
            out.iloc[at, 3] += 0.01
            return out
        text = df.assign(sector="tech")
        noise = df * (1 + 1e-15 * rng.standard_normal(df.shape))
        self.assertFalse(noise.equals(df))
        ours = {"one value": changed(0.003), "two rows in five": changed(0.4), "rows removed": df.iloc[::2],
                "a column added": df.assign(vwap=df["close"] + 0.5), "and a value revised": changed(0.1).assign(x=1.0),
                "the columns in another order": changed(0.01)[df.columns[::-1]],
                "a column removed": df.drop(columns="volume"), "a column renamed": df.rename(columns={"close": "Close"}),
                "rows added and one revised": pd.concat([changed(0.003), bars(30, start="2033-09-09")]),
                "as 32-bit floats": df.astype("float32"), "noise in the last digits": noise}
        others = {"other prices": bars(seed=9), "other days": df.set_axis(df.index + pd.Timedelta("1000D")),
                  "nine rows in ten": changed(0.9), "a panel": panel(400),
                  "a column in other units": df.assign(volume=df["volume"] / 1000)}
        for name, other in {**ours, **others}.items():
            with self.subTest(name):
                self.track(df, ledger_dir=away)
                if name in ours:
                    with seen("W0925") as said:
                        self.open(other, ledger_dir=away)
                    self.assertEqual(len(said), 1)
                else:
                    with self.assertRaisesRegex(ValueError, "may be of other data"):
                        self.open(other, ledger_dir=away)
                shutil.rmtree(away)
        for name, first, other, same in (("text", text, text.assign(sector=["tech"] * 4999 + ["oil"]), True),
                                         ("other text", text, text.assign(sector="oil"), False),
                                         ("panel", panel(1000), panel(1000).assign(extra=1.0), True),
                                         ("other panel", panel(1000), panel(1000, names="XYZ"), False)):
            with self.subTest(name), seen("W0925") as said:
                self.track(first, ledger_dir=away)
                if same:
                    self.open(other, ledger_dir=away)
                else:
                    with self.assertRaisesRegex(ValueError, "may be of other data"):
                        self.open(other, ledger_dir=away)
                shutil.rmtree(away)

    def test_one_revision_after_another(self):
        """Each is told from the one before: the marks are those of the last version."""
        self.enterContext(mock.patch.object(ledger.secrets, "token_hex", lambda n: "00" * n))
        df, away = bars(5000), os.path.join(self.dir, "ledgers")
        self.track(df, ledger_dir=away)
        other = np.random.default_rng(0).permutation(len(df)) % 3
        for third in range(3):
            df = df.copy()
            df.iloc[other == third, 3] += 0.01
            with seen() as said:
                self.open(df, ledger_dir=away)
                self.open(df, ledger_dir=away).ledger.stats()
            self.assertEqual([x[:5] for x in said], ["W0925"])

    def test_rows_added_say_nothing(self):
        away = os.path.join(self.dir, "ledgers")
        self.track(bars(420).iloc[:400], ledger_dir=away)
        with seen() as said:
            self.open(bars(420), ledger_dir=away)
        self.assertEqual(said, [])


# =====================================================================================================================
class Privacy(Case):
    def test_what_the_files_hold(self):
        host = "the-name-of-this-machine"
        for where in ("socket.gethostname", "platform.node"):
            patch = mock.patch(where, lambda: host)
            patch.start()
            self.addCleanup(patch.stop)
        ds = self.track(who="somebody")
        make().backtest(ds)
        weir.sweep(make, ds, grid={"fast": [3, 5]}, workers=1)

        def fails(how):
            if how == "path":
                raise OSError(2, "No such file or directory", os.path.join(self.dir, "some file.csv"))

            @signal
            def the_users_own_source(close: Price) -> Ratio:
                return weir.lead(close, 1) / close
            return the_users_own_source
        weir.sweep(fails, ds, grid={"how": ["path", "compile"]}, workers=1, score=lambda x: x)
        errors = ds.ledger.trials()["error"].dropna().tolist()
        self.assertIn("some file.csv", errors[0])
        self.assertIn("W0101", errors[1])
        self.open(bars(410))
        with contextlib.redirect_stdout(io.StringIO()):
            held = self.open(bars(450), holdout=bars(450).index[430], who="somebody")
        held.unlock(make(), reason="done", who="somebody")
        ds.ledger.acknowledge(reason="a look")
        for folder, _, names in os.walk(self.side):
            for name in names:
                with open(os.path.join(folder, name), "rb") as f:
                    data = f.read()
                if name.endswith(".npz"):
                    with np.load(io.BytesIO(data)) as z:
                        data = b"".join(z[k].tobytes() for k in z)
                    self.assertNotIn(self.dir.encode("utf-32-le"), data)
                    self.assertNotIn("weir.lead".encode("utf-32-le"), data)  # numpy's strings
                for secret in (os.path.abspath(self.dir), os.path.realpath(self.dir), host, "weir.lead"):
                    self.assertNotIn(secret.encode(), data, name)
        for x in map(json.loads, self.lines()):
            self.assertEqual("who" in x, x["kind"] in ("declare", "unlock"))
            self.assertLessEqual(set(x), {
                "id", "time", "kind", "weir", "data", "rows", "from", "to", "measure", "trial", "runs", "runs_sha256",
                "who", "reason", "tag", "maxima", "manifest", "change", "was", "seen", "ledger", "without", "problems",
                "prev", "sha256", "block", "holdout", "programs", "p_max", "trials", "spent", "on"})
        with open(os.path.join(self.side, ".gitattributes"), "rb") as f:
            self.assertEqual(f.read(), b"* -text\n")

    def test_an_error_keeps_no_folder(self):
        for text, want in (("OSError: [Errno 2] No such file: '/home/al/my, dir/x.csv'", "OSError: [Errno 2] No such file: 'x.csv'"),
                           ("ValueError: bad clients/acme/a.csv, or ../k/z.csv", "ValueError: bad a.csv, or z.csv"),
                           ("ValueError: BTC/USD isn't at https://a.org/b/c.html", "ValueError: BTC/USD isn't at https://a.org/b/c.html")):
            self.assertEqual(ledger._said(text), want)

    def test_a_setting_keeps_no_folder(self):
        ds = self.track()
        given = {"/home/alice/secret/client.csv": "client.csv", "C:\\Users\\alice\\x.csv": "x.csv",
                 "\\\\server\\alice\\x.csv": "x.csv", "file:///home/alice/x.csv": "x.csv", "in:/home/alice/x": "in:x",
                 "https://example.org/a/b": "https://example.org/a/b", "3/4 of a/b": "3/4 of a/b",
                 "../clients/acme/a.csv": "a.csv", "clients/acme/a.csv": "a.csv", "~/acme/a.csv": "a.csv",
                 "/home/al/my, dir/x.csv": "x.csv", "BTC/USD": "BTC/USD", "clients/acme": "clients/acme"}
        weir.sweep(lambda file: make(), ds, grid={"file": list(given)}, workers=1)
        with np.load(os.path.join(self.side, "runs", "000002.npz")) as z:
            self.assertEqual([json.loads(x) for x in z["settings"][:, 0]], list(given.values()))


class ShadowRun(unittest.TestCase):
    def test_research_is_untouched(self):
        """The bull-flag shadow run hashes research.py: this design doesn't edit it."""
        with open(weir.research.__file__, "rb") as f:
            self.assertEqual(hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest(), RESEARCH_SHA256)


RESEARCH_SHA256 = "4e84ec5d89e76247c95b9298e7f195cdcdab1bf3ceb7582fb52cf744da2a267b"


# =====================================================================================================================
class Calibration(unittest.TestCase):
    """§5.2 at 1,000 repetitions: ten sweeps of twenty settings with no edge, and a researcher who stops at the first
    whose own p-value is below 5%. The ledger's p-value, read once after all ten, rejects at its stated rate."""

    REPS, T, SWEEPS, SETTINGS, B = 1000, 500, 10, 20, 2000

    def rates(self, within, between, seed):
        rng = np.random.default_rng(seed)
        G = sums.aligned((self.T, self.B), np.float32)
        rng.standard_normal(dtype=np.float32, out=G)
        stopped = once = 0
        many = 10  # repetitions per matrix product: small products crawl when several tests share the cores
        for _ in range(self.REPS // many):
            shape = (self.T, many, self.SWEEPS, self.SETTINGS)
            r = rng.standard_normal(shape, dtype=np.float32) * math.sqrt(1 - within)
            own = rng.standard_normal(shape[:3], dtype=np.float32)[..., None]
            shared = rng.standard_normal((self.T, many, 1, 1), dtype=np.float32)
            r += math.sqrt(within) * (math.sqrt(1 - between) * own + math.sqrt(between) * shared)
            mean, sd = r.mean(axis=0), r.std(axis=0, ddof=1)
            sr = mean / sd
            Z = (r - mean) / (sd * math.sqrt(self.T * (self.T - 1)))
            Y = overfitting._grid_projections(Z.reshape(self.T, -1), np.arange(self.T), lambda s: G, self.T)
            M = Y.reshape(*shape[1:], self.B).max(axis=2)  # each sweep's own maxima
            for k in range(many):
                stopped += any((1 + np.count_nonzero(M[k, j] >= sr[k, j].max())) / (self.B + 1) < 0.05
                               for j in range(self.SWEEPS))
                got = overfitting._ledger_statistics(sr[k].reshape(-1), M[k].max(axis=0).astype(np.float64),
                                                     (float(sr[k].max()), self.T, 0.0, 3.0))
                once += got["p_max_ledger"] < 0.05
        return stopped / self.REPS, once / self.REPS

    def test_independent(self):
        self.check(0.0, 0.0, 11)

    def test_correlated_within(self):
        self.check(0.8, 0.0, 12)

    def test_correlated_between(self):
        self.check(0.8, 0.5, 13, stops=0.2)  # §5.2 measured 26% here, 41% in the other two

    def check(self, within, between, seed, stops=0.3):
        stopped, once = self.rates(within, between, seed)
        self.assertLessEqual(abs(once - 0.05), 3 * math.sqrt(0.05 * 0.95 / self.REPS), (stopped, once))
        self.assertGreater(stopped, stops, (stopped, once))


if __name__ == "__main__":
    unittest.main()
