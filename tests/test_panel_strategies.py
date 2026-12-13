"""Strategies on many instruments (design 0004, phase 5: D7).

A ``@strategy(sleeves=n)`` on a panel gives each instrument its own broker
(the #14 kernel, one per lane) and a fixed sleeve of ``capital / n``; the
account is every sleeve's latest equity / cash summed in lane order
(``cs_account``). Checked here:

* **Rust == Python** bit for bit on random panel strategies and random OHLC
  panels (listings, delistings, gaps, NaN bars), and **backtest == live**:
  the Rust live panel fed one cross-section at a time (lanes added as they
  list) and an independent Python row schedule equal the backtest.
* **One instrument**: a panel strategy on a one-lane panel equals today's
  single-instrument strategy bit for bit.
* **Sleeves**: each instrument's broker columns equal the strategy run alone
  on that instrument's own rows with ``capital / n``, and the account equals
  an independent lane-order sum of the sleeves.
* **Absent bars, late listings, delistings**, long and wide frames, errors,
  save / load through ``weir-run --panel``, ``random_entry_control``.
* **Planted bugs**, each caught and reverted (the Rust ones are planted in
  ``engine/src/panel_tests.rs``).
"""

import math
import os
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
from test_guarantees import TRANSCENDENTAL  # noqa: E402
from test_guarantees import same  # noqa: E402
from test_orders import program_strategy, random_strategy  # noqa: E402
from weir import (Costs, Orders, Price, Ratio, WeirError, WeirWarning, engine_py, from_entry, lag,  # noqa: E402
                  orders, panel, percent_of_equity, strategy, units, where)
from weir.expr import Expr  # noqa: E402
from weir.orders import BROKER_OUTPUTS, PanelResult, Strategy, delist_flags  # noqa: E402
from weir.units import Bool, Category  # noqa: E402

HAS_RUST = weir.engine() == "rust"
ENGINES = ["python", "rust"] if HAS_RUST else ["python"]
N_SEEDS = int(os.environ.get("WEIR_PANEL_STRATEGIES", "24"))
K = len(BROKER_OUTPUTS)  # the broker's columns; the account's two follow


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return fn(*args, **kwargs)


def ohlc_panel(seed: int, n: int | None = None, T: int | None = None) -> pd.DataFrame:
    """A long OHLC panel: 1 to 8 instruments listing and delisting at random
    rows, missing bars, a few NaN bars, consistent bars (low <= open, close
    <= high), coarse prices half the time (ties between levels and bars).
    Rows are timestamp-major with instruments shuffled, or instrument-major."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 9)) if n is None else n
    T = int(rng.choice([1, 30, 90, 200])) if T is None else T
    coarse = bool(rng.integers(2))
    times = pd.date_range("2024-01-02", periods=T, freq="1h")
    keys, vals = [], []
    for j in range(n):
        name = f"X{int(rng.integers(0, 90)):02d}{j}"
        a, b = sorted(int(v) for v in rng.integers(0, T + 1, 2))
        if rng.random() < 0.35:
            a = 0
        if rng.random() < 0.35:
            b = T
        b = max(b, a + 1) if a < T else b
        miss = rng.random(T) < rng.choice([0.0, 0.1, 0.3])
        px = 50.0 + 100.0 * rng.random()
        for t in range(a, b):
            px = max(1.0, px * math.exp(rng.normal(0, 0.02)))
            if miss[t] and t != a:
                continue
            c = px
            o = c * math.exp(rng.normal(0, 0.01))
            h, lo = max(o, c) * math.exp(abs(rng.normal(0, 0.01))), min(o, c) * math.exp(-abs(rng.normal(0, 0.01)))
            if coarse:
                o, h, lo, c = (round(x * 2) / 2 for x in (o, h, lo, c))
                h, lo = max(h, o, c), min(lo, o, c)
            if rng.random() < 0.01:
                o = h = lo = c = math.nan
            keys.append((times[t], name))
            vals.append((o, h, lo, c))
    order = np.arange(len(keys))
    if rng.random() < 0.5:
        order = sorted(order, key=lambda i: keys[i][0])  # timestamp-major (stable: instruments as drawn)
    idx = pd.MultiIndex.from_tuples([keys[i] for i in order], names=["t", "inst"]) if keys else \
        pd.MultiIndex.from_arrays([pd.DatetimeIndex([]), pd.Index([], dtype=object)], names=["t", "inst"])
    arr = np.array([vals[i] for i in order], dtype=float).reshape(-1, 4)
    return pd.DataFrame(arr, index=idx, columns=["open", "high", "low", "close"])


def with_sleeves(s: Strategy, sleeves: int, capital=None) -> Strategy | None:
    """The same rules as a panel strategy, or None if they can't have sleeves. A reversing one has two exit
    slots (design 0016); tests/test_two_exits.py checks those on a corpus biased towards two-exit bars."""
    try:
        return Strategy(s.fn, f"{s.name}_x{sleeves}", size=s.size, costs=s.costs,
                        capital=s.capital if capital is None else capital, sleeves=sleeves)
    except WeirError:
        return None


def panel_case(seed: int):
    """(panel strategy, plain strategy with the same rules and capital / n, panel), or None."""
    base = (random_strategy if seed % 2 else program_strategy)(seed)
    df = ohlc_panel(seed)
    n = df.index.get_level_values(1).nunique() + int(np.random.default_rng(seed).integers(0, 3))
    n = max(n, 1)
    s = with_sleeves(base, n)
    if s is None:
        return None
    plain = Strategy(base.fn, f"{base.name}_plain", size=base.size, costs=base.costs, capital=base.capital / n)
    return s, plain, df


def grids_of(s: Strategy, df: pd.DataFrame):
    """The engine's input grids for a panel strategy: (grid, grids, long)."""
    long = panel.from_long(df, {})
    g = panel.grid(long)
    long.src[Strategy.DELIST_INPUT] = delist_flags(g)
    grids = [panel.lay_out(g, np.asarray(long.src[name], dtype=float)) for name, _ in s.inputs]
    return g, grids, long


def bars_matrix(res) -> np.ndarray:
    """The engine's outputs, (k, R) in the panel's row order (``bars`` also has a 15-output broker's
    empty second exit slot, design 0016, D3)."""
    return res.bars[list(res.strategy.output_names)].to_numpy().T


def to_long(out: np.ndarray, g) -> np.ndarray:
    """(k, T, N) -> (k, R) in the long row order."""
    res = np.empty((out.shape[0], len(g.t)))
    res[:, g.rows[g.presence]] = out[:, g.presence]
    return res


def rust_live(s: Strategy, df: pd.DataFrame) -> np.ndarray:
    """The Rust live panel, one cross-section per grid row, a lane added
    (fresh state, its own sleeve) where its instrument first appears."""
    from weir import engine_rust
    g, grids, _ = grids_of(s, df)
    T, N = g.presence.shape
    stream = s._program(engine_rust).panel_stream()
    out = np.full((len(s.ir.outputs), T, N), np.nan)
    lanes = 0
    for t in range(T):
        present = np.flatnonzero(g.presence[t])
        lanes = max(lanes, int(present[-1]) + 1)
        values = np.stack([gr[t, :lanes] for gr in grids], axis=1)
        out[:, t, :lanes] = stream.update(values, g.presence[t, :lanes]).T
    return to_long(out, g)


def row_schedule(s: Strategy, df: pd.DataFrame) -> np.ndarray:
    """A second schedule written independently of the engine's: grid row by
    grid row, every node in order; per-lane kernels (the broker among them)
    step only for present lanes, a lane's kernels are created when it first
    appears, a `cs_*` op reads every present lane, and the account sums every
    lane's latest value."""
    g, grids, _ = grids_of(s, df)
    T, N = g.presence.shape
    nodes = s.ir.nodes
    kernels: list = [None] * N
    vals = [[math.nan] * len(nodes) for _ in range(N)]
    held = {i: [math.nan] * N for i, n in enumerate(nodes) if n.op == "cs_account"}
    out = np.full((len(s.ir.outputs), T, N), np.nan)
    for t in range(T):
        lanes = [j for j in range(N) if g.presence[t, j]]
        for j in lanes:
            if kernels[j] is None:  # a listing: fresh kernels
                kernels[j] = [None if n.op in ("input", "const", "slot") or n.op in engine_py.CS_OPS
                              else engine_py.make_multi(n) if (n.n_out > 1 or n.op == "scan")
                              else engine_py._node_fn(n.op, n.params) for n in nodes]
        for i, node in enumerate(nodes):
            if node.op == "cs_account":
                h = held[i]
                for j in lanes:
                    if not math.isnan(vals[j][node.args[0]]):
                        h[j] = vals[j][node.args[0]]
                acc, m = engine_py._Neumaier(), 0
                for v in h:  # lane order
                    if not math.isnan(v):
                        acc.add(v)
                        m += 1
                if node.params[0] > m:
                    acc.add(float(int(node.params[0]) - m) * node.params[1])
                for j in lanes:
                    vals[j][i] = acc.value()
                continue
            if node.op in engine_py.CS_OPS:
                has_by, has_among = engine_py.cs_slots(nodes, node)
                col = lambda a: [vals[j][a] if g.presence[t, j] else math.nan for j in range(N)]  # noqa: E731
                r = engine_py.cs_row(node.op, node.params, col(node.args[0]), col(node.args[1]) if has_by else None,
                                     col(node.args[2]) if has_among else None, list(g.presence[t]))
                for j in lanes:
                    vals[j][i] = r[j]
                continue
            for j in lanes:
                v = vals[j]
                if node.op == "input":
                    v[i] = grids[int(node.params[0])][t, j]
                elif node.op == "const":
                    v[i] = node.params[0]
                elif node.op == "slot":
                    pass
                elif node.n_out > 1 or node.op == "scan":
                    r = kernels[j][i].step([v[a] for a in node.args])
                    v[i:i + len(r)] = r
                else:
                    v[i] = kernels[j][i](*[v[a] for a in node.args])
        for j in lanes:
            out[:, t, j] = [vals[j][o] for o in s.ir.outputs]
    return to_long(out, g)


def transcendental(s: Strategy) -> bool:
    return any(n.op in TRANSCENDENTAL for n in s.ir.walk())


def sleeve_mismatch(s: Strategy, plain: Strategy, df: pd.DataFrame, engine: str) -> str | None:
    """Each instrument's broker columns must equal (a) the panel strategy run
    alone on its own rows (with its delisting flag), and (b) the plain
    strategy with capital / n on its own rows, except on the bar it delists."""
    res = quiet(s.backtest, df, engine=engine)
    g = panel.grid(panel.from_long(df, {}))
    flags = delist_flags(g)
    for name in res.instruments:
        mine = res[name].bars
        rows = res._rows[name]
        one = df.iloc[rows].droplevel(1)
        alone = quiet(s.backtest, one, engine=engine, _delist=flags[rows])
        if not same(mine.to_numpy(), alone.bars[list(BROKER_OUTPUTS)].to_numpy()):
            return f"{name}: differs from the panel strategy alone"
        base = quiet(plain.backtest, one, engine=engine)
        keep = len(rows) - int(flags[rows][-1] if len(rows) else 0)
        if not same(mine.to_numpy()[:keep], base.bars.to_numpy()[:keep]):
            return f"{name}: differs from the plain strategy alone with capital / n"
        if not (np.isnan(mine["equity"].iloc[0]) or res[name].capital == s.capital / s.sleeves):
            return f"{name}: wrong sleeve"
    return None


def account_mismatch(s: Strategy, df: pd.DataFrame, engine: str) -> str | None:
    """The account, recomputed from the instruments' own columns: each
    sleeve's latest non-NaN equity / cash in lane order, Neumaier-summed,
    plus a sleeve for each sleeve no instrument holds yet."""
    res = quiet(s.backtest, df, engine=engine)
    g = panel.grid(panel.from_long(df, {}))
    T, N = g.presence.shape
    for acct, src in ((res.equity, "equity"), (res.cash, "cash")):
        grid = panel.lay_out(g, res.bars[src].to_numpy())
        held = [math.nan] * N
        want = []
        for t in range(T):
            for j in range(N):
                if g.presence[t, j] and not math.isnan(grid[t, j]):
                    held[j] = grid[t, j]
            acc, m = engine_py._Neumaier(), 0
            for v in held:
                if not math.isnan(v):
                    acc.add(v)
                    m += 1
            if s.sleeves > m:
                acc.add(float(s.sleeves - m) * s.sleeve)
            want.append(acc.value())
        if not same(acct.to_numpy(), np.array(want)):
            return f"account {src} is not the sum of the sleeves"
        if T and acct.iloc[0] != acct.iloc[0]:
            return "NaN account"
    return None


def delisting_mismatch(s: Strategy, df: pd.DataFrame, engine: str) -> str | None:
    """An instrument that delists with a position open is closed at its last
    close (reason "close") and left flat."""
    res = quiet(s.backtest, df, engine=engine)
    g = panel.grid(panel.from_long(df, {}))
    T = g.presence.shape[0]
    for j, name in enumerate(res.instruments):
        rows = res._rows[name]
        last_t = np.flatnonzero(g.presence[:, j])[-1]
        if last_t == T - 1:
            continue
        b = res[name].bars
        c = b["close"] if "close" in b else df["close"].iloc[rows]
        if b["position"].iloc[-1] != 0.0 and not np.isnan(c.iloc[-1]):
            return f"{name} delisted at row {last_t} with a position open"
        if name in res.open_trades and not np.isnan(df["close"].iloc[rows[-1]]):
            return f"{name} has an open trade after delisting"
    return None


# --- tests ---------------------------------------------------------------------------
def cases(n=N_SEEDS):
    out = []
    seed = 0
    while len(out) < n:
        c = panel_case(seed)
        if c is not None and len(c[2]):
            out.append((seed, *c))
        seed += 1
    return out


CASES = cases()


class Guarantees(unittest.TestCase):
    @unittest.skipUnless(HAS_RUST, "Rust engine not built")
    def test_rust_equals_python_bit_for_bit(self):
        compared = 0
        for seed, s, _, df in CASES:
            if transcendental(s):
                continue
            with self.subTest(seed=seed):
                py = bars_matrix(quiet(s.backtest, df, engine="python"))
                rs = bars_matrix(quiet(s.backtest, df, engine="rust"))
                self.assertTrue(same(py, rs), s.explain())
            compared += 1
        self.assertGreater(compared, N_SEEDS // 2)

    @unittest.skipUnless(HAS_RUST, "Rust engine not built")
    def test_backtest_equals_live_feeding_cross_sections(self):
        for seed, s, _, df in CASES:
            batch = bars_matrix(quiet(s.backtest, df, engine="rust"))
            with self.subTest(seed=seed):
                self.assertTrue(same(batch, quiet(rust_live, s, df)))
                if not transcendental(s):
                    self.assertTrue(same(batch, quiet(row_schedule, s, df)))

    def test_python_backtest_equals_its_row_schedule(self):
        for seed, s, _, df in CASES[:8]:
            if transcendental(s):
                continue
            with self.subTest(seed=seed):
                self.assertTrue(same(bars_matrix(quiet(s.backtest, df, engine="python")), quiet(row_schedule, s, df)))

    def test_each_sleeve_is_the_strategy_alone_with_its_capital(self):
        for seed, s, plain, df in CASES:
            for engine in ENGINES:
                with self.subTest(seed=seed, engine=engine):
                    self.assertIsNone(sleeve_mismatch(s, plain, df, engine))

    def test_the_account_is_the_sum_of_the_sleeves(self):
        for seed, s, _, df in CASES:
            for engine in ENGINES:
                with self.subTest(seed=seed, engine=engine):
                    self.assertIsNone(account_mismatch(s, df, engine))

    def test_delisted_positions_are_closed(self):
        for seed, s, _, df in CASES:
            for engine in ENGINES:
                with self.subTest(seed=seed, engine=engine):
                    self.assertIsNone(delisting_mismatch(s, df, engine))

    def test_strategies_that_compare_instruments(self):
        """A `cs_*` op before the brokers (top-N momentum): Rust == Python, and both live schedules."""
        from weir import cs_top

        @strategy(size=percent_of_equity(90), costs=Costs(commission_pct=0.1), capital=80_000.0, sleeves=8)
        def top(open: Price, high: Price, low: Price, close: Price) -> Orders:
            leader = cs_top(close / lag(close, 5), 2)
            return Orders(entry=where(leader, 1.0, 0.0), exit=~leader, stop=from_entry(-0.05))

        for seed in range(12):
            df = ohlc_panel(seed, n=8)
            with self.subTest(seed=seed):
                py = bars_matrix(quiet(top.backtest, df, engine="python"))
                self.assertTrue(same(py, quiet(row_schedule, top, df)))
                self.assertIsNone(account_mismatch(top, df, "python"))
                if HAS_RUST:
                    self.assertTrue(same(py, bars_matrix(quiet(top.backtest, df, engine="rust"))))
                    self.assertTrue(same(py, quiet(rust_live, top, df)))

    def test_cases_cover_what_matters(self):
        """Delistings with a position open, orders pending across a gap, late listings, unused sleeves."""
        delist_closes = pending_gaps = late = spare = 0
        for seed, s, _, df in CASES:
            res = quiet(s.backtest, df, engine="python")
            g = panel.grid(panel.from_long(df, {}))
            spare += int(len(res.instruments) < s.sleeves)
            for j, name in enumerate(res.instruments):
                present = np.flatnonzero(g.presence[:, j])
                late += int(present[0] > 0)
                b = res[name].bars
                gaps = np.flatnonzero(np.diff(present) > 1)
                waiting = (b["next_entry"].to_numpy()[gaps] != 0) | (b["next_exit"].to_numpy()[gaps] != 0)
                pending_gaps += int(waiting.sum())
                delist_closes += int((b["exit_reason"] == 5.0).iloc[-1] and present[-1] < g.presence.shape[0] - 1)
        self.assertGreaterEqual(delist_closes, 3)
        self.assertGreaterEqual(pending_gaps, 3)
        self.assertGreaterEqual(late, 5)
        self.assertGreaterEqual(spare, 3)


@strategy(size=units(10), costs=Costs(commission_per_order=1.0, slippage=0.5), capital=30_000.0, sleeves=3)
def momentum(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=where(close > lag(close, 1), 1.0, 0.0), exit=close < lag(close, 1))


def frame(rows) -> pd.DataFrame:
    """(hour, instrument, open, high, low, close) rows -> a long frame."""
    t0 = pd.Timestamp("2024-01-01")
    idx = pd.MultiIndex.from_tuples([(t0 + pd.Timedelta(hours=h), i) for h, i, *_ in rows], names=["t", "inst"])
    return pd.DataFrame([r[2:] for r in rows], index=idx, columns=["open", "high", "low", "close"])


class Hand(unittest.TestCase):
    def test_pending_order_waits_for_the_next_present_bar(self):
        """An absent bar leaves the broker untouched: an entry decided at a
        close fills at the instrument's next present open, however many
        timestamps it misses."""
        df = frame([(0, "A", 10, 10, 10, 10), (0, "B", 5, 5, 5, 5),
                    (1, "A", 10, 11, 10, 11), (1, "B", 5, 5, 5, 5),  # A: up close -> buy next bar
                    (2, "B", 5, 5, 5, 5), (3, "B", 5, 5, 5, 5),     # A absent for two bars
                    (4, "A", 20, 21, 19, 21), (4, "B", 5, 5, 5, 5)])
        for engine in ENGINES:
            res = momentum.backtest(df, engine=engine)
            a = res["A"].bars
            self.assertEqual(a["next_entry"].iloc[1], 1.0)
            self.assertEqual(a["entry_price"].iloc[2], 20.5)  # the open of its next bar, plus slippage
            self.assertEqual(a["position"].iloc[2], 10.0)
            # while A is absent the account holds its last equity (the sleeve, flat)
            np.testing.assert_array_equal(res.equity.iloc[:4], [30_000.0] * 4)
            self.assertEqual(res.equity.iloc[4], 30_000.0 - 1.0 + 10 * (21 - 20.5))

    def test_late_listing_starts_fresh_with_its_sleeve(self):
        df = frame([(0, "A", 10, 10, 10, 10), (1, "A", 10, 11, 10, 11), (2, "A", 11, 12, 11, 12),
                    (2, "B", 50, 50, 50, 50), (3, "A", 12, 12, 12, 12), (3, "B", 50, 51, 50, 51)])
        for engine in ENGINES:
            res = momentum.backtest(df, engine=engine)
            self.assertEqual(res.instruments, ["A", "B"])
            b = res["B"].bars
            self.assertEqual(b["cash"].iloc[0], 10_000.0)
            self.assertEqual(b["position"].iloc[0], 0.0)
            self.assertEqual(b["next_entry"].iloc[0], 0.0)  # no lag of A's closes leaks into B
            self.assertEqual(b["next_entry"].iloc[1], 1.0)
            # two sleeves in use, one still cash
            self.assertEqual(res.equity.iloc[0], 30_000.0)

    def test_delisting_closes_at_the_last_close(self):
        """LUC-35's rule: a position open when the instrument delists exits at its last close (with costs)."""
        df = frame([(0, "A", 10, 10, 10, 10), (0, "B", 5, 5, 5, 5),
                    (1, "A", 10, 11, 10, 11), (1, "B", 5, 5, 5, 5),
                    (2, "A", 11, 13, 11, 12), (2, "B", 5, 5, 5, 5),   # A's last bar: filled at the open, closed at 12
                    (3, "B", 5, 5, 5, 5)])
        for engine in ENGINES:
            res = momentum.backtest(df, engine=engine)
            a = res["A"].bars
            self.assertEqual(a["on_close"].iloc[-1], 1.0)
            self.assertEqual((a["entry_price"].iloc[-1], a["exit_price"].iloc[-1]), (11.5, 11.5))
            self.assertEqual(a["exit_reason"].iloc[-1], 5.0)
            self.assertEqual(a["position"].iloc[-1], 0.0)
            t = res.trades.set_index("instrument").loc["A"]
            self.assertEqual((t["reason"], t["exit_price"], t["pnl"]), ("close", 11.5, -2.0))
            self.assertNotIn("A", res.open_trades)
            self.assertEqual(res.equity.iloc[-1], 30_000.0 - 2.0)
        # B never delists (its last row is the panel's last): still open at the end if it held one
        self.assertEqual(list(delist_flags(panel.grid(panel.from_long(df, {})))), [0, 0, 0, 0, 1, 0, 0])

    def test_explicit_delist_column_wins(self):
        df = frame([(0, "A", 10, 10, 10, 10), (1, "A", 10, 11, 10, 11), (2, "A", 11, 13, 11, 12),
                    (2, "B", 5, 5, 5, 5)])
        res = momentum.backtest(df.assign(_delist=0.0))
        self.assertEqual(res["A"].bars["position"].iloc[-1], 10.0)
        self.assertIn("A", res.open_trades)

    def test_one_instrument_equals_todays_strategy(self):
        """A panel strategy (one sleeve) on a one-lane panel is today's strategy, bit for bit."""
        for seed in range(10):
            base = (random_strategy if seed % 2 else program_strategy)(seed)
            s = with_sleeves(base, 1)
            if s is None:
                continue
            df = ohlc_panel(seed, n=1, T=150)
            one = df.droplevel(1)
            for engine in ENGINES:
                with self.subTest(seed=seed, engine=engine):
                    res = quiet(s.backtest, df, engine=engine)
                    old = quiet(base.backtest, one, engine=engine)
                    self.assertTrue(same(res.bars[list(BROKER_OUTPUTS)].to_numpy(), old.bars.to_numpy()))
                    self.assertTrue(same(res.equity.to_numpy(), old.equity.ffill().fillna(base.capital).to_numpy()))
                    pd.testing.assert_frame_equal(res[res.instruments[0]].trades, old.trades)
                    single = quiet(s.backtest, one, engine=engine)  # the panel strategy on a plain frame
                    self.assertTrue(same(single.bars.to_numpy(), res.bars.to_numpy()))
                    self.assertEqual(res.stats()["trades"], old.stats()["trades"])

    def test_long_and_wide_frames_agree(self):
        for seed, s, _, df in CASES[:6]:
            df = df.dropna(how="all")  # in a wide frame a bar with no values is absent by definition
            wide = {c: df[c].unstack().sort_index() for c in ("open", "high", "low", "close")}
            for engine in ENGINES:
                with self.subTest(seed=seed, engine=engine):
                    a, b = quiet(s.backtest, df, engine=engine), quiet(s.backtest, engine=engine, **wide)
                    self.assertTrue(same(a.equity.to_numpy(), b.equity.to_numpy()))
                    self.assertEqual(a.instruments, b.instruments)
                    pd.testing.assert_frame_equal(a.trades, b.trades)

    def test_result_shapes(self):
        df = ohlc_panel(3, n=4, T=60)
        s = with_sleeves(momentum, 5)
        res = quiet(s.backtest, df)
        self.assertIsInstance(res, PanelResult)
        self.assertEqual(list(res.bars.columns), list(BROKER_OUTPUTS) + list(orders.ACCOUNT_OUTPUTS))
        self.assertTrue(res.bars.index.equals(df.index))
        self.assertEqual(len(res.equity), df.index.get_level_values(0).nunique())
        self.assertTrue(res.equity.index.is_monotonic_increasing)
        self.assertEqual(list(res.trades.columns[:3]), ["instrument", "entry_bar", "entry_time"])
        st = res.stats()
        self.assertEqual(st["trades"], len(res.trades))
        self.assertAlmostEqual(st["return_pct"], (res.equity.iloc[-1] / s.capital - 1) * 100)
        self.assertIsNone(st.pop("ruined"))   # LUC-69: the account never reaches zero here
        self.assertTrue(all(type(v) in (float, int, tuple) for v in st.values()), st)
        self.assertNotIn("np.", repr(st))
        with self.assertRaises(KeyError):
            res["nope"]
        self.assertIn("panel result", repr(res))


class Errors(unittest.TestCase):
    def test_a_panel_needs_sleeves(self):
        plain = Strategy(momentum.fn, "plain", size=units(1))
        with self.assertRaisesRegex(ValueError, "sleeves=n"):
            plain.backtest(ohlc_panel(1, n=3, T=10))

    def test_more_instruments_than_sleeves(self):
        df = ohlc_panel(2, n=5, T=10)
        with self.assertRaisesRegex(ValueError, "3 sleeves, but the panel has 5 instruments"):
            quiet(momentum.backtest, df)

    def test_reverse_has_two_exit_slots(self):
        """Design 0016: a reversing panel strategy has a second exit slot, on both engines
        (tests/test_two_exits.py checks it)."""
        def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=where(close > lag(close, 1), 1.0, -1.0), when_in_position="reverse")
        s = Strategy(rules, "rev", sleeves=2)
        self.assertTrue(s.ir.two_exits)
        # the engine's 18 broker outputs (design 0021's four more are a capacity broker's only)
        self.assertEqual(list(s.output_names), list(BROKER_OUTPUTS[:18]) + list(orders.ACCOUNT_OUTPUTS))
        self.assertFalse(Strategy(rules, "rev").ir.two_exits)  # no market-on-close without sleeves

    def test_bad_sleeves(self):
        for bad in (0, -1, 2.5, True, "3"):
            with self.assertRaises(ValueError):
                Strategy(momentum.fn, "x", sleeves=bad)

    def test_static_universe_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "static `universe=`"):
            momentum.backtest(ohlc_panel(1, n=2, T=10), universe=["A", "B"])


class LiveAndSaved(unittest.TestCase):
    def test_single_instrument_live_with_delisting(self):
        df = ohlc_panel(5, n=1, T=80).droplevel(1)
        flags = np.zeros(len(df))
        flags[-1] = 1.0
        for engine in ENGINES:
            with self.subTest(engine=engine):
                batch = momentum.backtest(df, engine=engine, _delist=flags)
                live = momentum.live(engine=engine)
                rows = []
                for t in range(len(df)):
                    kw = {c: df[c].iloc[t] for c in ("open", "high", "low", "close")}
                    if flags[t]:
                        kw["_delist"] = True
                    rows.append(list(live.update(**kw).values.values()))
                self.assertTrue(same(np.array(rows).T, batch.bars.to_numpy().T))
                self.assertEqual(batch.bars["position"].iloc[-1], 0.0)

    def test_ir_is_version_8_and_names_the_delisting_input(self):
        text = momentum.saved_ir()
        self.assertTrue(text.startswith("weir-ir 8\n"))
        self.assertIn("\ninput 4 _delist Bool\n", text)
        self.assertIn("\noutput 15 account_equity Notional\noutput 16 account_cash Notional\n", text)
        self.assertIn("\ncs_account 3 ", text)
        self.assertTrue(momentum.ir.to_text().startswith("weir-ir 8\ninput 0 open Price\n"))
        self.assertIn("live state:", momentum.explain())

    @unittest.skipUnless(HAS_RUST, "Rust engine not built")
    def test_saved_panel_strategies_run_in_rust(self):
        from test_saved import run_panel, weir_run_path
        if weir_run_path() is None:
            self.skipTest("weir-run not built")
        with tempfile.TemporaryDirectory() as d:
            for seed, s, _, df in CASES[:6]:
                path = os.path.join(d, f"s{seed}.weir-ir")
                s.save(path)
                g, grids, _ = grids_of(s, df)
                k = len(s.ir.outputs)
                live = to_long(run_panel(path, k, g.presence, grids), g)
                batch = to_long(run_panel(path, k, g.presence, grids, "--backtest"), g)
                with self.subTest(seed=seed):
                    self.assertTrue(same(live, batch))
                    self.assertTrue(same(live, bars_matrix(quiet(s.backtest, df, engine="rust"))))
                    if not transcendental(s):
                        self.assertTrue(same(live, bars_matrix(quiet(s.backtest, df, engine="python"))))


class RandomEntries(unittest.TestCase):
    def test_random_entry_control_on_panels(self):
        """Random entries are drawn per instrument, at positions among its own
        bars, so a long frame and the same panel as wide frames draw alike."""
        from weir.research import random_entry_control
        s = with_sleeves(momentum, 6)
        df = ohlc_panel(7, n=5, T=200).dropna(how="all")  # in a wide frame a bar with no values is absent
        a = quiet(random_entry_control, s, df, runs=6, seed=3)
        b = quiet(random_entry_control, s, df, runs=6, seed=3)
        np.testing.assert_array_equal(a["runs"], b["runs"])
        self.assertEqual(a["entries"], int(quiet(s.backtest, df).bars["entry_price"].notna().sum()))
        wide = {c: df[c].unstack().sort_index() for c in ("open", "high", "low", "close")}
        c = quiet(random_entry_control, s, None, runs=6, seed=3, **wide)
        np.testing.assert_array_equal(a["runs"], c["runs"])
        self.assertTrue(np.isfinite(a["runs"]).any())


# --- planted bugs ------------------------------------------------------------------
_real_account_sum = engine_py.account_sum
_real_make_multi = engine_py.make_multi
ORDER_SENSITIVE = [2.0 ** 106, 2.0 ** 53, 2.0 ** -55, 2.0 ** -60, 0.5, 1.0]


def _value_order_account(held, n_sleeves, sleeve):
    """Adds the sleeves smallest first instead of in lane order."""
    return _real_account_sum(sorted(held, key=lambda v: (math.isnan(v), v)), n_sleeves, sleeve)


def _shared_broker():
    """Every lane after the first gets the first lane's broker (its state included), not a fresh one."""
    shared = {}

    def make(node, overflow=None):
        if node.op != "broker":
            return _real_make_multi(node, overflow)
        if id(node) not in shared:
            shared[id(node)] = _real_make_multi(node, overflow)
        return shared[id(node)]
    return make


def account_order_mismatch() -> str | None:
    """`cs_account` over an input on a cross-section whose compensated sum
    depends on the order of the terms, against a lane-order oracle."""
    def prog(x: Ratio):
        nan = (Expr("const", (), (math.nan,), Category, None), Expr("const", (), (math.nan,), Bool, None))
        return Expr("cs_account", (x, *nan), (6.0, 0.0), Ratio, None)

    sig = weir.signal(prog)
    idx = pd.MultiIndex.from_product([[pd.Timestamp("2024-01-01")], [f"I{j}" for j in range(6)]])
    got = quiet(sig.backtest, pd.DataFrame({"x": ORDER_SENSITIVE}, index=idx), engine="python").to_numpy()
    acc = engine_py._Neumaier()
    for v in ORDER_SENSITIVE:
        acc.add(v)
    return None if same(got, np.full(6, acc.value())) else f"{got[0]} != {acc.value()}"


class PlantedBugs(unittest.TestCase):
    """Bugs planted in the Python engine and the strategy layer (the Rust
    engine's, including an absent lane's broker stepped, are planted in
    `engine/src/panel_tests.rs`)."""

    def assert_caught(self, patch, check):
        self.assertIsNone(check(), "fails before planting")
        with patch:
            caught = check()
        self.assertIsNotNone(caught, "the planted bug went unnoticed")
        self.assertIsNone(check(), "still failing after reverting")

    def test_sleeves_summed_in_value_order(self):
        self.assert_caught(mock.patch.object(engine_py, "account_sum", _value_order_account), account_order_mismatch)

    def test_new_lane_with_non_fresh_broker(self):
        def check():
            for seed, s, plain, df in CASES[:10]:
                m = sleeve_mismatch(s, plain, df, "python")
                if m:
                    return m
            return None
        self.assert_caught(mock.patch.object(engine_py, "make_multi", _shared_broker()), check)

    def test_delisted_position_left_open(self):
        def check():
            for seed, s, _, df in CASES:
                m = delisting_mismatch(s, df, "python")
                if m:
                    return m
            return None
        self.assert_caught(mock.patch.object(orders, "delist_flags", lambda g: np.zeros(len(g.t))), check)

    def test_absent_lane_broker_stepped(self):
        """A lane stepped on an absent row with its last bar again (a
        forward-filled gap), planted by filling the panel's gaps before the
        engine sees them: the pending-order hand case catches it. (The Rust
        engine's version, in its live schedule only, is in panel_tests.rs.)"""
        def ffilled(g, arrays):  # the engine's cells: every lane's gaps filled with its last bar
            first = np.argmax(g.presence, axis=0)
            last = g.presence.shape[0] - 1 - np.argmax(g.presence[::-1], axis=0)
            rows = np.arange(g.presence.shape[0])[:, None]
            fill = (rows >= first) & (rows <= last)  # every lane steps through its gaps
            src = np.maximum.accumulate(np.where(g.rows >= 0, g.rows, -1), axis=0)
            ti, li = np.nonzero(fill)  # timestamp-major
            return [np.asarray(a)[src[ti, li]] for a in arrays], ti, li, g.rows[ti, li]

        def from_engine(out, cells):  # the real cells back to the long rows; the filled ones dropped
            keep = cells >= 0
            res = np.empty((out.shape[0], int(keep.sum())))
            res[:, cells[keep]] = out[:, keep]
            return res

        def check():
            try:
                Hand("test_pending_order_waits_for_the_next_present_bar").test_pending_order_waits_for_the_next_present_bar()
            except AssertionError as e:
                return str(e)
            return None

        self.assert_caught(mock.patch.multiple(panel, to_engine=ffilled, from_engine=from_engine), check)


if __name__ == "__main__":
    unittest.main()
