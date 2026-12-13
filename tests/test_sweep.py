"""Parameter sweeps (design 0017, phase 2): ``weir.sweep``.

* **Each row is its setting alone (D13):** on factories built from the random
  generators (test_orders' strategies with their windows, widths, costs and
  sizing as parameters, random programs, test_two_exits' two-exit brokers,
  random portfolios, signals with a score, settings with columns of their
  own), on single instruments and on random panels (listings, delistings,
  gaps, NaN bars, coarse prices; long and wide), every row's ``stats()``,
  per-period returns, trade P&L and kept curve equal
  ``make(**s).backtest(data)``'s, bit for bit, on both engines; and the Rust
  table equals the Python one.
* **Workers:** the table, the returns and the kept curves are identical with
  1, 2 and 7 worker processes, threads, ``fork`` and ``spawn``, and with the
  settings shuffled (then unshuffled by row).
* **Dedupe, errors, the reference, keep, best, report, batch == live** for
  sampled rows.
* **Planted bugs** (§6, §12), each caught: rows assembled in completion
  order, and a layout shared between settings with different inputs.
"""

import math
import multiprocessing as mp
import os
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import sweep_factories as F  # noqa: E402
import weir  # noqa: E402
from test_guarantees import same  # noqa: E402
from weir import WeirWarning  # noqa: E402
from weir.research import integers, random_settings, uniform  # noqa: E402

S = sys.modules["weir.sweep"]
HAS_RUST = weir.engine() == "rust"
ENGINES = ["python", "rust"] if HAS_RUST else ["python"]
HAS_FORK = "fork" in mp.get_all_start_methods()
STATS = S.STATS


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return fn(*args, **kwargs)


def same_value(a, b) -> bool:
    if a is None or b is None or isinstance(a, (pd.Timestamp, str)):
        return a is None and b is None or a == b
    if isinstance(a, tuple):
        return isinstance(b, tuple) and len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, np.integer)) and not isinstance(a, bool):
        return int(a) == int(b)
    return same([a], [b])


def expected_returns(equity, freq):
    """§4.1's per-period returns, computed here with pandas alone; a ruined
    account (equity at or below zero) returns -100% in the ruin's period and
    nothing after it."""
    e = equity
    if isinstance(e.index, pd.DatetimeIndex) and freq:
        e = e.resample(freq).last()
    r = e.ffill().pct_change()
    below = np.flatnonzero(equity.to_numpy() <= 0.0)
    if len(below):
        at = equity.index[below[0]]
        p = int(r.index.searchsorted(at, side="right")) - 1 if isinstance(r.index, pd.DatetimeIndex) and freq \
            else int(below[0])
        r.iloc[p] = -1.0
        r.iloc[p + 1:] = 0.0
    return r


def row_mismatch(sw, data, engine, cols=None, rows=None, score=None) -> str | None:
    """None if every row (or ``rows``) is bit for bit its setting run alone."""
    for i in (range(len(sw)) if rows is None else rows):
        try:
            prog, extra = S._build(sw._make, sw.settings[i])
            res = quiet(prog.backtest, data, engine=engine, **{**(cols or {}), **extra})
        except Exception as e:  # noqa: BLE001 - must have failed in the sweep too
            if sw.table.at[i, "error"] is None:
                return f"row {i}: alone it raises {type(e).__name__}: {e}, but the sweep ran it"
            continue
        if sw.table.at[i, "error"] is not None:
            return f"row {i}: the sweep reports {sw.table.at[i, 'error']!r}, but alone it runs"
        col = sw.returns[i].dropna()
        if sw.kind == "signal":
            series = pd.Series(score(res)).astype(float)
            if not (col.index.equals(series.dropna().index) and same(col, series.dropna())):
                return f"row {i}: the score series differs"
            continue
        st = res.stats(sw.periods, sw.freq)
        for k in STATS:
            if not same_value(st[k], sw.table.at[i, k]):
                return f"row {i} {sw.settings[i]}: {k} is {sw.table.at[i, k]!r}, alone {st[k]!r}"
        r = expected_returns(res.equity, sw.freq)
        if not (r.index.equals(sw.returns.index) and same(r, sw.returns[i])):
            return f"row {i}: the per-period returns differ"
        counts = sw.trade_counts()[i]
        if int(counts.sum()) != len(res.trades):
            return f"row {i}: {int(counts.sum())} trades counted, {len(res.trades)} alone"
        if not len(res.trades):
            exits = pd.Series(0, index=sw.returns.index)
        elif sw.freq and isinstance(sw.returns.index, pd.DatetimeIndex):
            exits = pd.Series(1, index=pd.DatetimeIndex(res.trades["exit_time"])).resample(sw.freq).sum()
            exits = exits.reindex(sw.returns.index, fill_value=0)
        else:
            exits = pd.Series(np.bincount(res.trades["exit_bar"].to_numpy(dtype=np.int64), minlength=len(counts)),
                              index=sw.returns.index)
        if not (exits.to_numpy() == counts.to_numpy()).all():
            return f"row {i}: the trades closed per period differ"
        if i in sw.kept:
            c = sw.curve(i)
            if not (c.index.equals(res.equity.index) and same(c, res.equity)):
                return f"row {i}: the kept curve differs"
    return None


def table_mismatch(a, b) -> str | None:
    """None if two tables are the same, bit for bit."""
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return "different shapes"
    for c in a.columns:
        for i in range(len(a)):
            x, y = a[c].iloc[i], b[c].iloc[i]
            if x is pd.NA or y is pd.NA or x is None or y is None:
                if not (x is y or (x is pd.NA and y is pd.NA)):
                    return f"row {i} column {c}: {x!r} != {y!r}"
            elif isinstance(x, str) or isinstance(y, str):
                if x != y:
                    return f"row {i} column {c}: {x!r} != {y!r}"
            elif not same_value(x, y):
                return f"row {i} column {c}: {x!r} != {y!r}"
    return None


def returns_mismatch(a, b) -> str | None:
    if not (a.index.equals(b.index) and a.shape == b.shape):
        return "different returns grids"
    return None if same(a.to_numpy(), b.to_numpy()) else "different returns"


def run(make, data, **kw):
    return quiet(weir.sweep, make, data, **kw)


# ============================================================================================
class Rows(unittest.TestCase):
    """D13: every row is its setting alone, bit for bit."""

    def check(self, sw, data, engine, **kw):
        self.assertTrue(sw.table["error"].isna().any(), "nothing ran")
        self.assertIsNone(row_mismatch(sw, data, engine, **kw))

    def test_single_instrument(self):
        for engine in ENGINES:
            T, n = (300, 8) if engine == "python" else (2_000, 40)
            df = F.single(T=T, seed=1, nan_rate=0.01)
            settings = F.random_grid(11, n, seed=list(range(8)), fast=[2, 3, 5, 8], slow=[10, 21, 34],
                                     comm=[0.0, 0.05, 0.2], width=[0.004, 0.01, 0.02], pct=[10.0, 50.0])
            for freq, periods in (("D", 365), (None, 252)):
                with self.subTest(engine=engine, freq=freq):
                    sw = run(F.orders_factory, df, settings=settings, engine=engine, freq=freq, periods=periods,
                             workers=1, keep=5)
                    self.check(sw, df, engine)
                    self.assertEqual(sum(sw.table.at[i, "same_as"] is pd.NA for i in sw.kept), 5)

    def test_single_instrument_with_sleeves(self):
        df = F.single(T=800, seed=5)
        for engine in ENGINES:
            sw = run(F.orders_factory, df, grid={"seed": [0, 1, 4, 6], "sleeves": [1, 3]}, engine=engine, freq="D",
                     workers=1)
            with self.subTest(engine=engine):
                self.check(sw, df, engine)  # one instrument trades capital / sleeves

    def test_random_programs(self):
        for engine in ENGINES:
            df = F.single(T=300 if engine == "python" else 1_500, seed=2)
            sw = run(F.program_factory, df, grid={"seed": list(range(6 if engine == "python" else 30))},
                     engine=engine, freq="B", workers=1)
            with self.subTest(engine=engine):
                self.check(sw, df, engine)

    def test_two_exit_brokers(self):
        for engine in ENGINES:
            for seed in range(2 if engine == "python" else 4):
                df = F.two_exit_single(seed)
                sw = run(F.reversing_factory, df, grid={"seed": [seed, seed + 10, seed + 20]}, engine=engine,
                         freq="D", workers=1)
                with self.subTest(engine=engine, seed=seed):
                    self.check(sw, df, engine)
        # the corpus must hold second exits, so the check above isn't vacuous
        res = quiet(F.reversing_factory(0).backtest, F.two_exit_single(0))
        self.assertGreater(int(res.bars["exit2_price"].notna().sum()), 0)

    def test_panels_with_sleeves(self):
        for engine in ENGINES:
            for seed in (3, 8):
                df = F.a_panel(seed, n=5, T=120 if engine == "python" else 200)
                n = df.index.get_level_values(1).nunique()
                settings = F.random_grid(seed, 4 if engine == "python" else 12, seed=list(range(8)),
                                         fast=[2, 4, 7], slow=[12, 20], comm=[0.0, 0.1], sleeves=[n, n + 2])
                for data, label in ((df, "long"), (F.wide(df), "wide")):
                    with self.subTest(engine=engine, seed=seed, panel=label):
                        sw = run(F.orders_factory, data, settings=settings, engine=engine, freq="D", workers=1)
                        self.check(sw, data, engine)

    def test_two_exit_panels(self):
        for engine in ENGINES:
            df = F.two_exit_panel(1)
            n = df.index.get_level_values(1).nunique()
            sw = run(F.reversing_factory, df, grid={"seed": [1, 5, 9], "sleeves": [n]}, engine=engine, freq="D",
                     workers=1)
            with self.subTest(engine=engine):
                self.check(sw, df, engine)

    def test_portfolios(self):
        for engine in ENGINES:
            df = F.portfolio_panel(4)
            grid = {"kind": ["top", "z", "const", "rank"], "k": [1, 2], "fee": [0.0, 0.2],
                    "fills": ["tradingview", "close"]}
            if engine == "python":
                grid = {"kind": ["top", "z"], "k": [2], "fee": [0.1], "fills": ["tradingview", "close"]}
            sw = run(F.portfolio_factory, df, grid=grid, engine=engine, freq="D", workers=1)
            with self.subTest(engine=engine):
                self.check(sw, df, engine)
                self.assertGreater(sw.table["trades"].sum(), 0)
            # lots and a minimum order (design 0015, phase 3)
            sw = run(F.portfolio_factory, df, grid={"kind": ["top", "rank"], "lot": [None, 1, 5],
                                                     "min_notional": [0.0, 2_000.0]},
                     engine=engine, freq="D", workers=1)
            with self.subTest(engine=engine, lots=True):
                self.check(sw, df, engine)
                self.assertGreater(sw.table["sharpe"].astype(float).nunique(), 4)

    def test_signals_with_a_score(self):
        df = F.a_panel(6, n=6, T=150)
        score = F.NextReturnScore(df["close"])
        for engine in ENGINES:
            sw = run(F.momentum_signal, df, grid={"n": [1, 2, 3, 5]}, score=score, engine=engine, workers=1)
            with self.subTest(engine=engine):
                self.check(sw, df, engine, score=score)
                self.assertIn("score_mean", sw.table.columns)
        one = F.single(T=400, seed=3)
        score = F.NextReturnScore(one["close"])
        sw = run(F.plain_signal, one, grid={"n": [3, 9]}, score=score, workers=1)
        self.assertIsNone(row_mismatch(sw, one, None, score=score))

    def test_settings_with_their_own_columns(self):
        df = F.column_data()
        for engine in ENGINES:
            sw = run(F.column_factory, df, grid={"shift": [1, 2, 5], "scale": [1.0, -1.0]}, engine=engine, freq="D",
                     workers=1)
            with self.subTest(engine=engine):
                self.check(sw, df, engine)
                # six programs from two texts: only the columns differ, so nothing is merged
                self.assertEqual(sw.table["fingerprint"].nunique(), 1)
                self.assertTrue(sw.table["same_as"].isna().all())

    def test_layouts_per_input_set(self):
        """The same columns in another order, or fewer of them: each input set has its own layout."""
        df = F.order_data()
        for engine in ENGINES:
            sw = run(F.order_factory, df, grid={"swap": [False, True], "only_a": [False, True], "k": [1.0, 2.0]},
                     engine=engine, freq="h", workers=1)
            with self.subTest(engine=engine):
                self.check(sw, df, engine)
                self.assertGreater(sw.table["sharpe"].astype(float).nunique(), 2)
        other = run(F.order_factory, df, grid={"swap": [False, True], "only_a": [False, True], "k": [1.0, 2.0]},
                    freq="h", workers=2)
        self.assertIsNone(table_mismatch(sw.table, other.table))

    def test_ruined_settings(self):
        df = F.single(T=1_500, seed=1, nan_rate=0.0)
        for engine in ENGINES:
            sw = run(F.ruin_factory, df, grid={"n": [0.1, 2.0, 50.0, 400.0]}, engine=engine, freq="h",
                     periods=24 * 365, workers=1, keep=4)
            with self.subTest(engine=engine):
                self.check(sw, df, engine)
                ruined = [i for i in range(len(sw)) if sw.table.at[i, "ruined"] is not None]
                self.assertTrue(ruined and 0 not in ruined, ruined)
                for i in ruined:
                    r = sw.returns[i]
                    p = int(np.flatnonzero(r.to_numpy() == -1.0)[0])
                    self.assertTrue((r.iloc[p + 1:] == 0.0).all())  # the account is gone: no returns after
                    self.assertEqual(sw.table.at[i, "max_drawdown_pct"], -100.0)
                    if i in sw.kept:  # equity curves stay as they are
                        self.assertTrue(same(sw.curve(i), sw.result(i).equity))

    @unittest.skipUnless(HAS_RUST, "Rust engine not built")
    def test_rust_table_equals_python(self):
        df = F.single(T=300, seed=4)
        settings = F.random_grid(5, 6, seed=list(range(8)), fast=[2, 5], slow=[12, 30], comm=[0.0, 0.1])
        a = run(F.orders_factory, df, settings=settings, engine="python", freq="D", workers=1)
        b = run(F.orders_factory, df, settings=settings, engine="rust", freq="D", workers=1)
        self.assertIsNone(table_mismatch(a.table, b.table))
        self.assertIsNone(returns_mismatch(a.returns, b.returns))
        p = F.a_panel(3, n=4, T=100)
        n = p.index.get_level_values(1).nunique()
        a = run(F.orders_factory, p, grid={"seed": [0, 1, 2], "sleeves": [n]}, engine="python", workers=1)
        b = run(F.orders_factory, p, grid={"seed": [0, 1, 2], "sleeves": [n]}, engine="rust", workers=1)
        self.assertIsNone(table_mismatch(a.table, b.table))

    @unittest.skipUnless(HAS_RUST, "Rust engine not built")
    def test_batch_equals_live_on_sampled_rows(self):
        df = F.single(T=800, seed=6)
        sw = run(F.orders_factory, df, grid={"seed": [0, 2, 5], "fast": [3, 8]}, freq="D", workers=1, keep=6)
        for i in (0, 3, 5):
            live = quiet(sw.program(i).live().warmup, df)  # bar by bar: the row schedule
            self.assertTrue(same(live.equity, sw.curve(i)), i)
            self.assertEqual(len(live.trades), sw.table.at[i, "trades"])


# ============================================================================================
def _shuffled_mismatch(make, data, settings, base, workers, start_method=None, **kw) -> str | None:
    """The sweep of the settings shuffled, unshuffled by row, against ``base``."""
    perm = np.random.default_rng(len(settings)).permutation(len(settings))
    sw = run(make, data, settings=[settings[j] for j in perm], workers=workers, start_method=start_method, **kw)
    back = np.argsort(perm)
    t = sw.table.iloc[back].reset_index(drop=True)
    t.index = base.table.index
    if (m := table_mismatch(t.drop(columns="same_as"), base.table.drop(columns="same_as"))) is not None:
        return m
    r = sw.returns.iloc[:, back]
    r.columns = base.returns.columns
    if (m := returns_mismatch(r, base.returns)) is not None:
        return m
    kept = sorted(perm[i] for i in sw.kept)
    s = sorted(base.table["sharpe"].astype(float).dropna(), reverse=True)
    tie = len(s) > base.keep and s[base.keep - 1] == s[base.keep]  # a tie at the edge: kept by row, which moved
    if kept != sorted(base.kept) and not tie:
        return f"kept {kept}, expected {sorted(base.kept)}"
    for i in sw.kept:
        if perm[i] in base.kept and not same(sw.curve(i), base.curve(perm[i])):
            return f"kept curve of row {perm[i]} differs"
    return None


class Workers(unittest.TestCase):
    """The table doesn't depend on the workers, their start method, or the order the settings come in."""

    @classmethod
    def setUpClass(cls):
        cls.df = F.single(T=1_500, seed=7)
        cls.settings = F.random_grid(3, 24, seed=list(range(10)), fast=[2, 3, 5, 8], slow=[12, 20, 34],
                                     comm=[0.0, 0.05], width=[0.005, 0.01])
        # duplicates in the table only make `same_as` depend on the order: drop them
        seen, unique = set(), []
        for s in cls.settings:
            key = tuple(sorted(s.items()))
            if key not in seen:
                seen.add(key)
                unique.append(s)
        cls.settings = unique
        cls.kw = dict(freq="D", periods=365, keep=4, chunk=2)
        cls.base = run(F.orders_factory, cls.df, settings=cls.settings, workers=1, **cls.kw)

    def test_rows_equal_alone(self):
        self.assertIsNone(row_mismatch(self.base, self.df, None))

    def test_processes_threads_and_order(self):
        cases = [(2, None), (7, None), ("threads:3", None), (1, None)]
        if HAS_FORK:
            cases.append((3, "fork"))
        cases.append((2, "spawn"))
        for workers, method in cases:
            with self.subTest(workers=workers, start_method=method):
                self.assertIsNone(_shuffled_mismatch(F.orders_factory, self.df, self.settings, self.base, workers,
                                                     method, **self.kw))

    def test_panel_under_spawn(self):
        df = F.a_panel(3, n=5, T=150)
        n = df.index.get_level_values(1).nunique()
        grid = {"seed": [0, 1, 2, 4], "fast": [3, 6], "sleeves": [n]}
        base = run(F.orders_factory, df, grid=grid, workers=1, freq="D")
        other = run(F.orders_factory, df, grid=grid, workers=2, start_method="spawn", freq="D")
        self.assertIsNone(table_mismatch(base.table, other.table))
        self.assertIsNone(returns_mismatch(base.returns, other.returns))

    def test_columns_and_portfolios_on_processes(self):
        df = F.column_data()
        grid = {"shift": [1, 2, 3, 5], "scale": [1.0, -1.0]}
        base = run(F.column_factory, df, grid=grid, workers=1, freq="D")
        for workers in (3, "threads:2"):
            other = run(F.column_factory, df, grid=grid, workers=workers, freq="D")
            self.assertIsNone(table_mismatch(base.table, other.table), workers)
        p = F.portfolio_panel(4)
        grid = {"kind": ["top", "z", "rank"], "fee": [0.0, 0.2]}
        base = run(F.portfolio_factory, p, grid=grid, workers=1, freq="D")
        other = run(F.portfolio_factory, p, grid=grid, workers=2, freq="D")
        self.assertIsNone(table_mismatch(base.table, other.table))

    def test_spawn_needs_importable_functions(self):
        def make(fast=3):  # a closure: spawn can't send it
            return F.orders_factory(0, fast=fast)

        with self.assertRaises(TypeError) as cm:
            run(make, self.df, grid={"fast": [2, 3, 4, 5]}, workers=2, start_method="spawn")
        self.assertIn("importable", str(cm.exception))
        # threads and this process take any function
        sw = run(make, self.df, grid={"fast": [2, 3]}, workers="threads:2", freq="D")
        self.assertIsNone(row_mismatch(sw, self.df, None))


# ============================================================================================
class Dedupe(unittest.TestCase):
    def test_equal_programs_run_once(self):
        df = F.single(T=600, seed=8)
        runs = []
        real = S._run_one

        def counting(ctx, row, setting, built, threshold):
            runs.append(row)
            return real(ctx, row, setting, built, threshold)

        with mock.patch.object(S, "_run_one", counting):
            sw = run(F.unused_factory, df, grid={"fast": [3, 5], "unused": [0, 1, 2]}, workers=1, freq="D")
        self.assertEqual(sorted(runs), [0, 3])
        self.assertEqual(list(sw.table["same_as"].astype("float").fillna(-1)), [-1, 0, 0, -1, 3, 3])
        self.assertIsNone(row_mismatch(sw, df, None))
        self.assertTrue(same(sw.returns[1], sw.returns[0]))
        self.assertEqual(sw.report()["programs"], 2)

    def test_identical_trading_counted_once(self):
        df = F.single(T=800, seed=9)
        sw = run(F.branch_factory, df, grid={"fast": [5, 9], "k": [2.0, 3.0, 4.0]}, workers=1, freq="h")
        self.assertTrue(sw.table["same_as"].isna().all())  # six different programs
        self.assertEqual(sw.table["fingerprint"].nunique(), 6)
        self.assertEqual(sw.deflated_sharpe(draws=200)["n"], 2)  # ... trading as two

    def test_fingerprint_collision_is_not_merged(self):
        df = F.single(T=400, seed=10)
        with mock.patch.object(S, "_ir_fingerprint", lambda text: 42):
            sw = run(F.orders_factory, df, grid={"seed": [0, 1], "fast": [3, 5]}, workers=1, freq="D")
        self.assertEqual(set(sw.table["fingerprint"]), {f"{42:016x}"})
        self.assertTrue(sw.table["same_as"].isna().all())
        self.assertIsNone(row_mismatch(sw, df, None))

    def test_outside_the_text_is_not_merged(self):
        df = F.single(T=600, seed=8)
        sw = run(F.recapitalised_factory, df, grid={"capital": [10_000.0, 25_000.0]}, workers=1, freq="D")
        self.assertEqual(sw.table.at[0, "fingerprint"], sw.table.at[1, "fingerprint"])  # one program text
        self.assertTrue(sw.table["same_as"].isna().all())
        self.assertNotEqual(sw.table.at[0, "return_pct"], sw.table.at[1, "return_pct"])
        self.assertIsNone(row_mismatch(sw, df, None))

    def test_same_setting_twice(self):
        df = F.single(T=400, seed=10)
        sw = run(F.orders_factory, df, settings=[{"fast": 3}, {"fast": 4}, {"fast": 3}], workers=1, freq="D")
        self.assertEqual(sw.table.at[2, "same_as"], 0)


# ============================================================================================
class Api(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = F.single(T=1_200, seed=12)
        cls.grid = {"seed": [0, 1, 2, 3], "fast": [2, 4, 8], "slow": [20, 30]}
        cls.sw = run(F.orders_factory, cls.df, grid=cls.grid, reference={"seed": 1, "fast": 4, "slow": 20},
                     freq="h", periods=24 * 365, workers=1, keep=3)

    def test_grid_order(self):
        sw = self.sw
        self.assertEqual(len(sw), 24)
        self.assertEqual(sw.settings[0], {"seed": 0, "fast": 2, "slow": 20})
        self.assertEqual(sw.settings[1], {"seed": 0, "fast": 2, "slow": 30})  # the last key varies fastest
        self.assertEqual(sw.settings[6], {"seed": 1, "fast": 2, "slow": 20})
        self.assertEqual(list(sw.table.columns[:3]), ["seed", "fast", "slow"])
        self.assertEqual(sw.returns.shape[1], 24)

    def test_reference(self):
        sw = self.sw
        self.assertEqual(sw.reference, 8)
        s = sw.table["sharpe"].astype(float)
        self.assertEqual(sw.percentile(8), float((s.drop(index=8).dropna() < s[8]).mean() * 100))
        self.assertEqual(sw.report()["reference_percentile"], sw.percentile(8))
        out = run(F.orders_factory, self.df, grid={"fast": [3, 5]}, reference={"fast": 4}, workers=1)
        self.assertEqual(len(out), 3)  # appended as the last row
        self.assertEqual(out.settings[2], {"fast": 4})
        self.assertEqual(out.reference, 2)

    def test_best_and_ties(self):
        sw = self.sw
        b = sw.best()
        s = sw.table["sharpe"].astype(float)
        self.assertEqual(b.name, int(s.idxmax()))
        tied = run(F.unused_factory, self.df, grid={"fast": [3], "unused": [0, 1, 2]}, workers=1)
        self.assertEqual(tied.best().name, 0)

    def test_keep(self):
        sw = self.sw
        s = sw.table["sharpe"].astype(float)
        order = sorted(s.dropna().index, key=lambda i: (-s[i], i))
        self.assertEqual(sw.kept, order[:3])
        for i in sw.kept:
            self.assertTrue(same(sw.curve(i), sw.result(i).equity))
        other = next(i for i in range(len(sw)) if i not in sw.kept)
        with self.assertRaises(KeyError):
            sw.curve(other)
        none = run(F.orders_factory, self.df, grid={"fast": [3, 5]}, keep=0, workers=1)
        self.assertEqual(none.kept, [])

    def test_result_and_program(self):
        sw = self.sw
        res = sw.result(5)
        self.assertEqual(res.stats(24 * 365, "h")["sharpe"], sw.table.at[5, "sharpe"])
        prog = sw.program(5)
        self.assertEqual(f"{weir.snapshot.fingerprint(prog.saved_ir()):016x}", sw.table.at[5, "fingerprint"])
        with self.assertRaises(IndexError):
            sw.program(99)

    def test_random_settings(self):
        space = {"fast": integers(2, 9), "width": uniform(0.004, 0.02)}
        settings = random_settings(space, n=6, seed=3)
        sw = run(F.orders_factory, self.df, settings=settings, workers=1, freq="D")
        self.assertEqual(len(sw), 6)
        self.assertEqual(sw.table["fast"].tolist(), settings["fast"].tolist())
        self.assertIsNone(row_mismatch(sw, self.df, None))

    def test_statistics_and_report(self):
        sw = self.sw
        rep = sw.report(train=100, test=50, draws=500)
        for k in ("settings", "programs", "trials", "n_eff", "best", "best_sharpe", "best_sharpe_ci", "dsr",
                  "dsr_eff", "p_max", "pbo", "reference_percentile", "walk_forward_sharpe"):
            self.assertIn(k, rep.index)
        self.assertEqual(rep["settings"], 24)
        d = sw.deflated_sharpe(draws=500)
        self.assertEqual(rep["dsr"], d["dsr"])
        wf = sw.walk_forward(train=100, test=50, min_trades=1)
        self.assertGreater(len(wf["windows"]), 0)
        counts = sw.trade_counts()
        self.assertEqual(counts.shape, sw.returns.shape)
        self.assertEqual(int(counts[3].sum()), sw.table.at[3, "trades"])
        short = run(F.orders_factory, F.single(T=200, seed=1), grid={"fast": [3, 5]}, workers=1, freq="D")
        self.assertTrue(math.isnan(short.report(draws=100)["dsr"]))  # 3 periods: too few, noted
        self.assertTrue(short.report(draws=100)["notes"])

    def test_errors(self):
        df = self.df
        sw = run(F.failing_factory, df, grid={"fast": [3, 0, -1, 5]}, workers=1, freq="D")
        err = sw.table["error"]
        self.assertIsNone(err[0])
        self.assertIn("WeirError", err[1])
        self.assertIn("negative", err[2])
        self.assertTrue(math.isnan(sw.table.at[2, "sharpe"]))
        self.assertTrue(sw.returns[2].isna().all())
        self.assertEqual(sw.report()["errors"], 2)
        with self.assertRaises(ValueError):
            run(F.failing_factory, df, grid={"fast": [3, -1]}, workers=1, errors="raise")
        # a run-time error: more instruments than sleeves
        p = F.a_panel(3, n=5, T=60)
        n = p.index.get_level_values(1).nunique()
        sw = run(F.orders_factory, p, grid={"sleeves": [n, 1]}, workers=1)
        self.assertIsNone(sw.table.at[0, "error"])
        self.assertIn("sleeves", sw.table.at[1, "error"])
        with self.assertRaises(ValueError):
            run(F.orders_factory, p, grid={"sleeves": [1]}, workers=1, errors="raise")

    def test_refusals(self):
        df = self.df
        with self.assertRaises(TypeError):
            weir.sweep(F.orders_factory, df)
        with self.assertRaises(TypeError):
            weir.sweep(F.orders_factory, df, grid={"fast": [3]}, settings=[{"fast": 3}])
        with self.assertRaises(ValueError):
            weir.sweep(F.orders_factory, df, settings=[{"trades": 3}])
        with self.assertRaises(TypeError):  # a signal needs score=
            weir.sweep(F.plain_signal, df, grid={"n": [3]}, workers=1)
        with self.assertRaises(ValueError):
            weir.sweep(F.orders_factory, df, grid={"fast": [3]}, workers=0)
        with self.assertRaises(TypeError):
            weir.sweep(lambda fast: 3, df, grid={"fast": [3]}, workers=1, errors="raise")

    def test_warnings_once(self):
        # two instruments that never share a timestamp: every cross-section holds one (W0902)
        t = pd.date_range("2024-01-01", periods=60, freq="1h")
        rows = [(t[i], "A" if i % 2 else "B") for i in range(60)]
        c = 100.0 + np.cumsum(np.random.default_rng(0).normal(0, 1, 60))
        p = pd.DataFrame({"close": c}, index=pd.MultiIndex.from_tuples(rows, names=["t", "inst"]))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            weir.sweep(F.momentum_signal, p, grid={"n": [1, 2, 3]}, score=F.NextReturnScore(p["close"]), workers=1)
        codes = [str(x.message)[:5] for x in w if issubclass(x.category, WeirWarning)]
        self.assertEqual(codes.count("W0902"), 1)  # three programs warn alike; the sweep says it once
        self.assertIn("2 more of the sweep's settings", next(str(x.message) for x in w if "W0902" in str(x.message)))

    def test_warnings_once_per_code(self):
        df = F.single(T=1_500, seed=1, nan_rate=0.0)
        for workers in (1, 2):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                weir.sweep(F.ruin_factory, df, grid={"n": [0.1, 200.0, 400.0, 800.0]}, freq="h", workers=workers)
            ruin = [str(x.message) for x in w if str(x.message).startswith("W0910")]
            self.assertEqual(len(ruin), 1, workers)  # different texts (each its own bar), one code
            self.assertIn("setting 1, and 2 more", ruin[0])
        p = F.portfolio_panel(4)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            weir.sweep(F.portfolio_factory, p, grid={"kind": ["top", "z"], "fills": ["close"]}, workers=1, freq="D")
        texts = [str(x.message) for x in w if issubclass(x.category, WeirWarning)]
        self.assertEqual(sum(t.startswith("W0907") for t in texts), 1)
        self.assertIn("1 more", next(t for t in texts if t.startswith("W0907")))

    def test_odd_grid_trade_counts(self):
        """A row on a grid of its own: its returns and its trades' periods land on the union of the grids."""
        a = S._Assembly(2, 0)
        i1 = pd.date_range("2024-01-01", periods=3, freq="D")
        i2 = pd.date_range("2024-01-02", periods=3, freq="D")
        r0 = {"stats": {"sharpe": 1.0}, "ret_index": i1, "ret": np.array([0.1, 0.2, 0.3]),
              "exits": (np.array([2], np.int32), np.array([1], np.int32))}
        r1 = {"stats": {"sharpe": 1.0}, "ret_index": i2, "ret": np.array([1.0, 2.0, 3.0]),
              "exits": (np.array([2], np.int32), np.array([5], np.int32))}
        a.place(0, r0)
        a.place(1, r1)
        sw = S.SweepResult._assemble(F.orders_factory, None, {}, None, None, 252, "D", "strategy",
                                     [{"fast": 3}, {"fast": 4}], ["fast"], None, [r0, r1], [None, None],
                                     [None, None], [None, None], a)
        self.assertEqual(len(sw.returns), 4)
        self.assertTrue(same(sw.returns[1], [np.nan, 1.0, 2.0, 3.0]))
        counts = sw.trade_counts()
        self.assertEqual(counts[0].tolist(), [0, 0, 1, 0])
        self.assertEqual(counts[1].tolist(), [0, 0, 0, 5])  # its third period is the union's fourth

    def test_no_context_file_left_behind(self):
        """The spawn context file is removed when the sweep ends, fails, or can't start its pool."""
        import glob
        import tempfile
        pattern = os.path.join(tempfile.gettempdir(), "weir-sweep-*.pickle")
        before = set(glob.glob(pattern))
        df = F.single(T=300, seed=1)
        run(F.orders_factory, df, grid={"fast": [2, 3, 4]}, workers=2, start_method="spawn")
        self.assertEqual(set(glob.glob(pattern)) - before, set())

        def refuse(*args, **kwargs):
            raise ValueError("planted: the pool can't start")

        held = []  # the dispatcher, kept alive: its finalizer must not be what removes the file
        real_start = S._Dispatcher._start

        def start(self):
            held.append(self)
            return real_start(self)

        with mock.patch.object(S, "ProcessPoolExecutor", refuse), mock.patch.object(S._Dispatcher, "_start", start):
            with self.assertRaises(ValueError):
                run(F.orders_factory, df, grid={"fast": [2, 3, 4]}, workers=2, start_method="spawn")
        self.assertTrue(held)
        self.assertEqual(set(glob.glob(pattern)) - before, set())

        def dispatcher():
            return S._Dispatcher(S._Context("t", F.orders_factory, df, {}, None, None, 252, "B", 0, True),
                                 "processes", 2, "spawn", None, 4, S._Assembly(4, 0), [None] * 4, [None] * 4,
                                 "record", [{}] * 4, S._Warnings())

        # _start itself removes the file when the pool can't start, before any close()
        d = dispatcher()
        made = []
        real_mkstemp = __import__("tempfile").mkstemp

        def mkstemp(*a, **k):
            made.append(real_mkstemp(*a, **k))
            return made[-1]

        with mock.patch.object(S, "ProcessPoolExecutor", refuse), mock.patch("tempfile.mkstemp", mkstemp):
            with self.assertRaises(ValueError):
                d._start()
        self.assertTrue(made)
        self.assertFalse(os.path.exists(made[0][1]))
        self.assertIsNone(d.ctx_file)

        # a dispatcher collected without close(): its finalizer removes the file
        d = S._Dispatcher(S._Context("t", F.orders_factory, df, {}, None, None, 252, "B", 0, True), "processes", 2,
                          "spawn", None, 4, S._Assembly(4, 0), [None] * 4, [None] * 4, "record", [{}] * 4,
                          S._Warnings())
        with mock.patch.object(S, "ProcessPoolExecutor", lambda *a, **k: object()):
            d._start()
        path = d.ctx_file
        self.assertTrue(os.path.exists(path))
        del d
        import gc
        gc.collect()
        self.assertFalse(os.path.exists(path))

    def test_spawn_without_a_main_guard(self):
        """A script that starts a spawn sweep at its top level: the error says how to fix it."""
        import subprocess
        import tempfile
        here = os.path.dirname(os.path.abspath(__file__))
        code = (f"import sys\nsys.path[:0] = [{here!r}, {os.path.join(here, '..', 'python')!r}]\n"
                "import weir, sweep_factories as F\n"
                "weir.sweep(F.orders_factory, F.single(T=20_000), grid={'fast': [2, 3, 4, 5]}, workers=2, "
                "start_method='spawn')\n")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "unguarded.py")
            with open(path, "w") as f:
                f.write(code)
            try:
                out = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=60)
            except subprocess.TimeoutExpired as e:  # say what the script printed before it hung
                err = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
                self.fail(f"the unguarded script still runs after 60 s; its stderr:\n{err[-4000:]}")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn('if __name__ == "__main__":', out.stderr)
        # the worker refused before making a pool of its own (a pool there hangs on Windows)
        self.assertIn("while a worker process was importing the main script", out.stderr)
        # and the parent says so too. The data is larger than a pipe's buffer, so starting the worker blocks
        # on writing it until the worker dies: the broken pipe Windows hit, which used to hang the parent
        self.assertIn("RuntimeError: a sweep worker process died", out.stderr)


# ============================================================================================
def _completion_order_take(ctx, got, assembly, results, errs, errors, rows):
    """Planted bug: rows assembled in the order results arrive."""
    for res in got:
        i = _completion_order_take.next
        _completion_order_take.next += 1
        res = dict(res, row=i)
        if "error" in res:
            errs[i] = res["error"]
            continue
        curve = res.pop("curve", None)
        assembly.place(i, res)
        results[i] = res
        assembly.offer(i, res["stats"]["sharpe"], curve)


def _shared_layout(ctx, prog, extra, digest):
    """Planted bug: one layout per input set, whatever the setting's own columns."""
    return S.__dict__["_real_layout"](ctx, prog, extra, b"")


class PlantedBugs(unittest.TestCase):
    """§6's planted bugs for phase 2, each caught by the tests above (and reverted)."""

    def test_rows_in_completion_order(self):
        df = F.single(T=600, seed=13)
        settings = F.random_grid(4, 12, seed=list(range(6)), fast=[2, 4, 8], slow=[15, 30])
        _completion_order_take.next = 0
        with mock.patch.object(S, "_take", _completion_order_take):
            sw = run(F.orders_factory, df, settings=settings, workers=2, chunk=2, freq="D")
        self.assertIsNotNone(row_mismatch(sw, df, None))

    def test_layout_shared_between_settings(self):
        df = F.column_data()
        S._real_layout = S._layout
        try:
            with mock.patch.object(S, "_layout", _shared_layout):
                sw = run(F.column_factory, df, grid={"shift": [1, 2, 5]}, workers=1, freq="D")
        finally:
            del S._real_layout
        self.assertIsNotNone(row_mismatch(sw, df, None))


if __name__ == "__main__":
    unittest.main()
