"""Sparse panels (LUC-57): a panel backtest's memory grows with its rows
(the present cells), not timestamps x instruments.

Backtests run on the *long layout*: each engine takes the present cells,
timestamp-major, with each cell's grid row and lane (``batch_panel_long``),
and returns one output row per cell. The dense grid (``batch_panel``) stays
as an entry point and is the oracle here:

- **dense == long, bit for bit**, on both engines, through the whole
  backtest (outputs, trades, equity, the account): random panel signals
  with ``cs_*`` ops, every ``cs_*`` op with ``by=`` / ``among=``, panel
  strategies with delistings and gaps, portfolios, and reversing strategies
  (two exits per bar). The dense run is the layout before LUC-57: the cells
  laid out on the (T, N) grid, the dense engine call, gathered back.
- **Rust == Python on the long path**, and rows not in time order (the
  engines' cells are reordered timestamp-major and the outputs put back).
- **Memory**: the same rows over twice the timestamps grow the peak of a
  backtest by much less than double (and the dense layout's by about double).
- **Planted bugs** in the Python engine's long layout, each caught and
  reverted: a row-to-lane map off by one, and a ``cs_*`` op reading another
  timestamp's rows. (The Rust engine's twins are in ``engine/src/panel_tests.rs``.)
"""

import contextlib
import gc
import tracemalloc
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

import test_cross_section as xs
import test_panel_strategies as ps
import test_portfolio as pt
import test_two_exits as te
import weir
from weir import engine_py, panel
from weir.diagnostics import WeirWarning

HAS_RUST = weir.engine() == "rust"
ENGINES = ["python"] + (["rust"] if HAS_RUST else [])
if HAS_RUST:
    from weir import engine_rust


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return fn(*args, **kwargs)


def _via_grid(self, columns, t, lane, lanes, rows, cells=None, absent_fills=None):
    """``batch_panel_long`` as it was done before LUC-57: the cells laid out
    on the dense (T, N) grid, the dense engine call, gathered back. A
    portfolio's fills in absent lanes (LUC-172) come from the Python engine's
    dense run, on either engine: Rust's dense entry point doesn't give them."""
    g = panel.Grid(t, lane, [None] * lanes, np.zeros(rows))
    labels = g.rows if cells is None else np.where(g.rows >= 0, np.asarray(cells)[np.maximum(g.rows, 0)], -1)
    out = self.batch_panel([panel.lay_out(g, c) for c in columns], g.presence, labels)
    if absent_fills is not None:
        quiet(engine_py.PyProgram(self.ir).batch_panel, [panel.lay_out(g, c) for c in columns], g.presence, labels,
              absent_fills)
    return panel.gather(g, out)


@contextlib.contextmanager
def dense_layout():
    """Backtests through the dense grid, on both engines."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(engine_py.PyProgram, "batch_panel_long", _via_grid))
        if HAS_RUST:
            stack.enter_context(mock.patch.object(engine_rust.RustProgram, "batch_panel_long", _via_grid))
        yield


def bits_equal(a, b) -> bool:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and np.array_equal(a.view(np.uint64), b.view(np.uint64))


def frame_mismatch(a, b) -> str | None:
    """Two backtest results (Series, DataFrame, PanelResult or PortfolioResult): where they differ."""
    if isinstance(a, (pd.Series, pd.DataFrame)):
        if not a.index.equals(b.index):
            return "index"
        return None if bits_equal(a.to_numpy(dtype=float), b.to_numpy(dtype=float)) else "values"
    if not a.bars.index.equals(b.bars.index) or list(a.bars.columns) != list(b.bars.columns):
        return "bars index or columns"
    if not bits_equal(a.bars.to_numpy(dtype=float), b.bars.to_numpy(dtype=float)):
        return "bars"
    for what in ("equity", "cash"):
        x, y = getattr(a, what), getattr(b, what)
        if not x.index.equals(y.index) or not bits_equal(x.to_numpy(), y.to_numpy()):
            return what
    try:
        pd.testing.assert_frame_equal(a.trades, b.trades, check_exact=True)
    except AssertionError as e:
        return f"trades: {e}"
    if a.open_trades.keys() != b.open_trades.keys():
        return "open trades"
    if repr(a.open_trades) != repr(b.open_trades):
        return "open trades"
    if hasattr(a, "fills"):
        try:
            pd.testing.assert_frame_equal(a.fills, b.fills, check_exact=True)
        except AssertionError as e:
            return f"fills: {e}"
    sa, sb = quiet(a.stats), quiet(b.stats)
    if repr(sa) != repr(sb):
        return "stats"
    return None


# --- the corpus -------------------------------------------------------------------
N = 12


def signal_cases():
    """(name, program, frame): random panel signals, and every cs op with by= / among=."""
    out = [(f"random_{s}", xs.random_panel_signal(s), xs.program_panel(s)) for s in range(N)]
    out += [(f"cs_ops_{by}_{among}_{s}", sig, xs.cs_panel(s)) for (by, among), sig in xs.SIGNALS.items()
            for s in range(3)]
    return out


def strategy_cases():
    """(name, program, frame): panel strategies (delistings, gaps), portfolios, reversing strategies."""
    out = [(f"strategy_{seed}", s, df) for seed, s, _, df in ps.CASES[:N]]
    out += [(f"portfolio_{seed}", pf, df) for seed, pf, df in pt.CASES[:N]]
    out += [(f"reversing_{seed}", s, df) for seed, s, df, _ in te.panel_corpus()[:N]]
    return out


def transcendental(program) -> bool:
    return any(n.op in ("log", "exp", "pow") for n in program.ir.walk())


def layout_mismatches(cases, engines=ENGINES) -> list:
    """Every case on each engine through the long layout and through the dense grid: where they differ."""
    out = []
    for name, prog, df in cases:
        for engine in engines:
            try:
                long = quiet(prog.backtest, df, engine=engine)
            except Exception as e:  # noqa: BLE001 (a planted bug may crash the long layout)
                out.append((name, engine, f"long layout raised {type(e).__name__}: {e}"))
                continue
            with dense_layout():
                dense = quiet(prog.backtest, df, engine=engine)
            m = frame_mismatch(long, dense)
            if m:
                out.append((name, engine, m))
    return out


def by_instrument(df: pd.DataFrame) -> pd.DataFrame:
    """The same rows sorted by instrument, then time: each instrument's rows stay in time order,
    but the frame is no longer timestamp-major."""
    inst = df.index.get_level_values(1).astype(str)
    return df.iloc[np.lexsort((np.arange(len(df)), inst))]


class LongEqualsDense(unittest.TestCase):
    def test_signals(self):
        self.assertEqual(layout_mismatches(signal_cases()), [])

    def test_strategies_portfolios_and_two_exits(self):
        self.assertEqual(layout_mismatches(strategy_cases()), [])

    def test_rows_out_of_time_order(self):
        cases = [(n, p, by_instrument(df)) for n, p, df in signal_cases()[:6] + strategy_cases()[::4]]
        self.assertTrue(any(not df.index.get_level_values(0).is_monotonic_increasing for _, _, df in cases))
        self.assertEqual(layout_mismatches(cases), [])
        # and each row's result is the one it gets in a frame sorted by time
        for name, prog, df in cases:
            a = quiet(prog.backtest, df)
            b = quiet(prog.backtest, df.sort_index(level=0, sort_remaining=False, kind="stable"))
            a, b = (a, b) if isinstance(a, (pd.Series, pd.DataFrame)) else (a.bars, b.bars)
            self.assertTrue(bits_equal(a.reindex(b.index).to_numpy(dtype=float), b.to_numpy(dtype=float)), name)

    def test_the_engines_get_the_cells_timestamp_major(self):
        seen = []
        real = engine_py.PyProgram.batch_panel_long

        def spy(self, columns, t, lane, lanes, rows, cells=None):
            seen.append((np.asarray(t), np.asarray(lane), lanes, rows, sum(len(c) for c in columns)))
            return real(self, columns, t, lane, lanes, rows, cells)

        name, prog, df = signal_cases()[0]
        with mock.patch.object(engine_py.PyProgram, "batch_panel_long", spy):
            quiet(prog.backtest, by_instrument(df), engine="python")
        (t, lane, lanes, rows, values), = seen
        self.assertTrue((np.diff(t) >= 0).all())
        self.assertEqual(len(t), len(df))
        self.assertEqual(values, len(df) * len(prog.ir.inputs))  # no column is ever (T, N)
        self.assertEqual(len(set(zip(t.tolist(), lane.tolist()))), len(df))


# --- every presence (LUC-71) ------------------------------------------------------
PRESENCES = (1.0, 0.92, 0.50, 0.15)


def presence_frame(presence: float, N: int = 12, T: int = 80, seed: int = 0, gap=None) -> pd.DataFrame:
    """A daily OHLC long frame holding about ``presence`` of the T x N cells, timestamp-major: each
    instrument listed over one span, 1% of its bars missing below 100%. ``gap`` = (instrument, rows):
    that instrument is also absent on those rows (a stretch in the middle of its history)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2020-01-02", periods=T, tz="UTC")
    span = min(T, int(round(presence * T)))
    present = np.zeros((T, N), dtype=bool)
    for j in range(N):
        start = int(rng.integers(0, T - span + 1))
        present[start:start + span, j] = True
        if presence < 1.0:
            present[:, j] &= rng.random(T) >= 0.01
    if gap is not None:
        present[gap[1], gap[0]] = False
    t, i = np.nonzero(present)  # row-major: timestamp-major
    close = np.round(100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, (T, N)), axis=0))[t, i], 2)
    open_ = np.round(close * np.exp(rng.normal(0, 0.002, len(t))), 2)
    names = np.array([f"S{j:02d}" for j in range(N)], dtype=object)
    index = pd.MultiIndex.from_arrays([days[t], names[i]], names=["date", "symbol"])
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) + 0.05,
                         "low": np.minimum(open_, close) - 0.05, "close": close}, index=index)


def presence_programs():
    """A plain signal (stateful kernels of several kinds), a cs_* signal, a strategy with sleeves and a portfolio."""
    from weir import (Orders, Price, Ratio, Time, Weights, cs_rank, cs_sum, cs_zscore, cumsum, ema, lag,
                      percent_of_equity, portfolio, rolling_mean, rolling_std, signal, strategy, weekday, where)

    @signal
    def plain(close: Price) -> Ratio:
        return (ema(close, 5) - rolling_mean(close, 10)) / rolling_std(close, 7) + cumsum(close / lag(close, 1) - 1.0)

    @signal
    def xs_sig(close: Price) -> Ratio:
        return cs_zscore(close / lag(close, 5) - 1.0)

    @strategy(size=percent_of_equity(10), capital=120_000.0, sleeves=12)
    def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
        a = rolling_mean(high - low, 5)
        return Orders(entry=where(close > ema(close, 10) + a, 1.0, where(close < ema(close, 10) - a, -1.0, 0.0)),
                      exit=abs(close - ema(close, 5)) < 0.1 * a, when_in_position="ignore")

    @portfolio(capital=1_000_000.0)
    def top(t: Time, open: Price, close: Price) -> Weights:
        pick = where(cs_rank(close / lag(close, 5) - 1.0, pct=True) > 0.7, 1.0, 0.0)
        return Weights(pick / cs_sum(pick), rebalance=weekday(t, "UTC") == 0)

    return [plain, xs_sig, trend, top]


class LongEqualsDenseAtEveryPresence(unittest.TestCase):
    """LUC-71: dense == long, bit for bit, on both engines, at 100%, 92%, 50% and 15% presence, and
    with an instrument absent for a stretch in the middle of its history."""

    def test_every_presence(self):
        for presence in PRESENCES:
            df = presence_frame(presence)
            share = len(df) / (12 * 80)
            self.assertLess(abs(share - presence), 0.05, f"{presence:.0%}: {share:.1%}")
            cases = [(f"{p.name}@{presence:.0%}", p, df) for p in presence_programs()]
            self.assertEqual(layout_mismatches(cases), [])

    def test_an_instrument_absent_mid_history(self):
        df = presence_frame(1.0, gap=(3, slice(30, 45)))
        self.assertFalse(any(s == "S03" for s in df.loc[df.index.levels[0][30]:df.index.levels[0][44]]
                             .index.get_level_values(1)))
        cases = [(p.name, p, df) for p in presence_programs()]
        self.assertEqual(layout_mismatches(cases), [])
        # and a signal without cs_* ops gives S03 exactly what it gives on S03's own rows
        plain = presence_programs()[0]
        for engine in ENGINES:
            got = quiet(plain.backtest, df, engine=engine).xs("S03", level=1)
            alone = quiet(plain.backtest, df.xs("S03", level=1), engine=engine)
            self.assertTrue(bits_equal(got.to_numpy(), np.asarray(alone, dtype=float)), engine)


@unittest.skipUnless(HAS_RUST, "Rust engine not built")
class RustEqualsPython(unittest.TestCase):
    def test_on_the_long_path(self):
        bad = []
        for name, prog, df in signal_cases() + strategy_cases():
            if transcendental(prog):
                continue  # libm's log / exp / pow may differ from Python's by an ulp
            for frame in (df, by_instrument(df)):
                m = frame_mismatch(quiet(prog.backtest, frame, engine="python"), quiet(prog.backtest, frame, engine="rust"))
                if m:
                    bad.append((name, m))
        self.assertEqual(bad, [])


# --- memory -----------------------------------------------------------------------
def sparse_panel(T: int, N: int = 40, per_lane: int = 600, seed: int = 0) -> pd.DataFrame:
    """N instruments with `per_lane` bars each, spread over T timestamps from staggered listings:
    the same rows whatever T is."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2021-01-01", periods=T, freq="15min", tz="UTC")
    parts = []
    for j in range(N):
        start = int(j * (T // 2) / N)
        rows = start + np.sort(rng.choice(T - start, size=per_lane, replace=False)) if T - start > per_lane else \
            np.arange(start, start + per_lane)
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, per_lane)))
        parts.append(pd.DataFrame({"date": times[rows], "instrument": f"C{j:02d}", "open": c, "high": c * 1.01,
                                   "low": c * 0.99, "close": c}))
    return pd.concat(parts).set_index(["date", "instrument"]).sort_index()


def peak_bytes(fn) -> int:
    """The peak while ``fn`` runs, with pandas' copy-on-write: always on from pandas 3, an option before it, where the
    default copies the trade table once more and so measures pandas' own copies."""
    if int(pd.__version__.split(".")[0]) < 3:
        with pd.option_context("mode.copy_on_write", True):
            return _peak_bytes(fn)
    return _peak_bytes(fn)


def _peak_bytes(fn) -> int:
    gc.collect()
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        fn()
        return tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()


@unittest.skipUnless(HAS_RUST, "Rust engine not built")
class Memory(unittest.TestCase):
    """The Python-side peak (numpy reports its buffers to tracemalloc); the
    Rust engine's own buffers are measured in ``engine/tests/panel_memory.rs``."""

    def test_doubling_the_timestamps_with_the_same_rows(self):
        strat = ps.with_sleeves(ps.momentum, 40)
        sig = xs.SIGNALS[(False, False)]
        small, large = sparse_panel(4_000), sparse_panel(8_000)
        self.assertEqual(len(small), len(large))
        for prog, cols in ((strat, None), (sig, {"close": "a"})):
            def run(df, prog=prog, cols=cols):
                d = df if cols is None else df.rename(columns=cols).assign(
                    s=0.0, f=1.0)
                return lambda: quiet(prog.backtest, d)
            a, b = peak_bytes(run(small)), peak_bytes(run(large))
            self.assertLess(b, 1.25 * a, f"{prog.name}: {a:,} bytes, then {b:,} over twice the timestamps")
            with dense_layout():
                da, db = peak_bytes(run(small)), peak_bytes(run(large))
            self.assertGreater(db, 1.6 * da, f"{prog.name}: the dense grid, {da:,} then {db:,} bytes")
            self.assertGreater(da, 2 * a, f"{prog.name}: dense {da:,} bytes, long {a:,}")


# --- planted bugs -----------------------------------------------------------------
class PlantedBugs(unittest.TestCase):
    """Each planted bug in the Python engine's long layout is caught by long ==
    dense (and Rust == Python), and the check passes again once reverted."""

    def check(self):
        cases = signal_cases()[:N] + strategy_cases()[:4] + strategy_cases()[N:N + 4]
        return layout_mismatches(cases, engines=["python"])

    def assert_caught(self, patch):
        self.assertEqual(self.check(), [], "fails before planting")
        with patch:
            caught = self.check()
        self.assertNotEqual(caught, [], "the planted bug went unnoticed")
        self.assertEqual(self.check(), [], "still failing after reverting")
        return caught

    def test_row_to_lane_map_off_by_one(self):
        real = engine_py.lane_cells

        def off_by_one(lane, n):  # each cell is put in the lane of the cell before it
            lane = np.asarray(lane)
            return real(np.concatenate([lane[:1], lane[:-1]]), n)

        self.assert_caught(mock.patch.object(engine_py, "lane_cells", off_by_one))

    def test_cs_op_reading_another_timestamps_rows(self):
        real = engine_py.row_cells

        def previous_row(t, lane, present, T):  # each cell read at its lane's previous row
            return [[(j, max(p - 1, 0)) for j, p in pairs] for pairs in real(t, lane, present, T)]

        self.assert_caught(mock.patch.object(engine_py, "row_cells", previous_row))


if __name__ == "__main__":
    unittest.main()
