"""A delisting closes the position whatever the strategy's rule says (LUC-64).

With sleeves, the broker's market-on-close argument is "the delisting, or else
the rule": ``where(_delist, true, exit_on_close)``. It used to be
``exit_on_close | _delist``, and Weir's ``|`` is NaN when either side is, so a
rule that was NaN on the delisting bar (``open < lag(close, 1) * 0.995`` after
a bar with no prices) left the position open after the instrument had gone.
A portfolio's ``Weights(delist=...)`` had the same shape. Checked here, on both
engines, backtest and live:

* **The reproduction**: a non-reversing panel strategy whose ``exit_on_close``
  is NaN on the delisting bar closes at that bar's close.
* **Random panel strategies** whose rule is NaN exactly where instruments
  delist (and at random elsewhere): each sleeve equals the plain strategy run
  alone on that instrument with ``exit_on_close`` set to the delisting flag
  where it delists, on every row, the delisting bar included.
* **Portfolios**: a ``Weights(delist=...)`` that is NaN on the delisting bars
  changes nothing.
* **Old saved programs keep their meaning**: a program saved with ``|`` still
  holds the position (Rust runs the file through ``weir-run``, both
  schedules), and its fingerprint differs from the recompiled program's, so
  its live snapshots are refused (``WrongProgramError``).
* **Planted bug**: ``delisting_wins`` reverted to ``|`` is caught by each of
  the above.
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
from test_live_panel import feed  # noqa: E402
from test_guarantees import same  # noqa: E402
from test_orders import program_strategy, random_strategy  # noqa: E402
from test_panel_strategies import ohlc_panel, rust_live, transcendental  # noqa: E402
from test_portfolio import random_panel, row_schedule_mismatch, run_captured  # noqa: E402
from weir import (Costs, Orders, Price, Ratio, Time, WeirError, WeirWarning, Weights, cs_rank, isnan, lag,  # noqa: E402
                  orders, panel, portfolio, strategy, units, where)
from weir.expr import Expr  # noqa: E402
from weir.orders import BROKER_OUTPUTS, Strategy, delist_flags  # noqa: E402
from weir.units import Bool  # noqa: E402

HAS_RUST = weir.engine() == "rust"
ENGINES = ["python", "rust"] if HAS_RUST else ["python"]
N_SEEDS = int(os.environ.get("WEIR_DELISTING_SEEDS", "24"))
CLOSE = 5.0  # exit_reason: market-on-close


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return fn(*args, **kwargs)


def ored(delist, rule):
    """The bug: ``rule | delist``, NaN wherever the rule is."""
    return Expr("or", (rule, delist), (), Bool, None)


PLANTED = mock.patch.object(orders, "delisting_wins", ored)


# --- the reproduction --------------------------------------------------------------
def gap_exit(sleeves=2):
    @strategy(size=units(10), costs=Costs(commission_per_order=1.0), capital=20_000.0, sleeves=sleeves)
    def gap_exit(open: Price, high: Price, low: Price, close: Price) -> Orders:
        return Orders(entry=where(close > lag(close, 1), 1.0, 0.0), exit_on_close=open < lag(close, 1) * 0.995)

    return gap_exit


def gap_panel() -> pd.DataFrame:
    """A buys at hour 2's open (11), has a bar with no prices at hour 3, and
    delists at hour 4 (its last row; B trades on). The rule reads hour 3's
    close there: NaN."""
    t0 = pd.Timestamp("2024-01-01")
    nan = math.nan
    rows = [(0, "A", 10, 10, 10, 10), (0, "B", 5, 5, 5, 5),
            (1, "A", 10, 11, 10, 11), (1, "B", 5, 5, 5, 5),
            (2, "A", 11, 12, 11, 12), (2, "B", 5, 5, 5, 5),
            (3, "A", nan, nan, nan, nan), (3, "B", 5, 5, 5, 5),
            (4, "A", 12, 14, 12, 13), (4, "B", 5, 5, 5, 5),
            (5, "B", 5, 5, 5, 5)]
    idx = pd.MultiIndex.from_tuples([(t0 + pd.Timedelta(hours=h), i) for h, i, *_ in rows], names=["t", "inst"])
    return pd.DataFrame([r[2:] for r in rows], index=idx, columns=["open", "high", "low", "close"], dtype=float)


def reproduction_mismatch() -> str | None:
    """A's position closes at its delisting bar's close, on both engines, in
    the backtest, the Python live panel and the Rust panel stream."""
    s, df = gap_exit(), gap_panel()
    for engine in ENGINES:
        res = quiet(s.backtest, df, engine=engine)
        a = res["A"].bars
        if a["position"].iloc[2] != 10.0:
            return f"{engine}: A never held the position the case needs"
        if not math.isnan(a["exit_price"].iloc[3]):
            return f"{engine}: A exited on its bar with no prices"
        got = (a["on_close"].iloc[-1], a["exit_price"].iloc[-1], a["exit_reason"].iloc[-1], a["position"].iloc[-1])
        if not same(got, (1.0, 13.0, CLOSE, 0.0)):
            return f"{engine}: A's delisting bar gives (on_close, exit_price, reason, position) = {got}"
        if "A" in res.open_trades or list(res.trades["instrument"]) != ["A"]:
            return f"{engine}: A's trade is still open"
        if res.equity.iloc[-1] != 20_000.0 - 2.0 + 10 * (13 - 11):
            return f"{engine}: account {res.equity.iloc[-1]}"
        batch = res.bars.to_numpy().T  # every bar column (design 0016, D3), as live gives them
        live, _, lp = quiet(feed, s, df, engine)
        if not same(live, batch):
            return f"{engine}: the live panel differs from the backtest"
        if lp.universe != ["B"]:
            return f"{engine}: A did not leave the live universe"
        if engine == "rust" and not same(quiet(rust_live, s, df), res.bars[list(s.output_names)].to_numpy().T):
            return "rust: the panel stream differs from the backtest"
    return None


def single_live_mismatch() -> str | None:
    """One instrument with sleeves, live, `_delist=True` on its last bar: the
    position closes there although the rule is NaN."""
    s, df = gap_exit(), gap_panel().xs("A", level=1)
    flags = np.zeros(len(df))
    flags[-1] = 1.0
    for engine in ENGINES:
        batch = quiet(s.backtest, df, engine=engine, _delist=flags)
        live = s.live(engine=engine)
        rows = []
        for t in range(len(df)):
            kw = {c: df[c].iloc[t] for c in ("open", "high", "low", "close")}
            if flags[t]:
                kw["_delist"] = True
            rows.append(list(quiet(live.update, **kw).values.values()))
        if not same(np.array(rows).T, batch.bars.to_numpy().T):
            return f"{engine}: live differs from the backtest"
        if batch.bars["position"].iloc[-1] != 0.0:
            return f"{engine}: position {batch.bars['position'].iloc[-1]} after the delisting"
    return None


# --- random panel strategies ---------------------------------------------------------
def gated_rules(base: Strategy):
    """``base``'s rules, with an ``exit_on_close`` (``base``'s own, or a gap
    rule) made NaN after each NaN in the ``gate`` column."""
    def rules(open: Price, high: Price, low: Price, close: Price, gate: Ratio) -> Orders:
        o = base.fn(open, high, low, close)
        rule = o.exit_on_close if o.exit_on_close is not None else open < lag(close, 1) * 0.995
        o.exit_on_close = rule & (lag(gate, 1) > -1.0)  # NaN on the bar after a NaN gate
        return o

    return rules


def reference_rules(base: Strategy):
    """The gated rules alone on one instrument, with ``exit_on_close`` set to
    true where it delists: ``nxt`` is 1 on the row before the instrument's
    delisting row (a lag of it is the delisting flag, known before the close)."""
    gated = gated_rules(base)

    def rules(open: Price, high: Price, low: Price, close: Price, gate: Ratio, nxt: Ratio) -> Orders:
        o = gated(open, high, low, close, gate)
        d = lag(nxt, 1)
        o.exit_on_close = where(isnan(d), o.exit_on_close, where(d > 0.0, True, o.exit_on_close))
        return o

    return rules


def gate_panel(seed: int):
    """``ohlc_panel(seed)`` with a ``gate`` that is NaN on the row before each
    delisting (so the rule is NaN on the delisting bar) and on 10% of the other
    rows, and ``nxt``. Returns (df, delisting flags in df's row order)."""
    rng = np.random.default_rng(seed + 64)
    df = ohlc_panel(seed)
    g = panel.grid(panel.from_long(df, {}))
    flags = delist_flags(g)
    gate = np.where(rng.random(len(df)) < 0.1, np.nan, 1.0)
    nxt = np.zeros(len(df))
    for j in range(g.presence.shape[1]):
        rows = g.rows[g.presence[:, j], j]
        if len(rows) >= 2 and flags[rows[-1]]:
            gate[rows[-2]] = np.nan
            nxt[rows[-2]] = 1.0
    return df.assign(gate=gate, nxt=nxt), flags


def strategy_case(seed: int):
    """(panel strategy, plain reference strategy with capital / n, df, flags), or None."""
    base = (random_strategy if seed % 2 else program_strategy)(seed)
    df, flags = gate_panel(seed)
    n = max(df.index.get_level_values(1).nunique() + int(np.random.default_rng(seed).integers(0, 3)), 1)
    try:
        s = Strategy(gated_rules(base), f"gated{seed}", size=base.size, costs=base.costs, capital=base.capital,
                     sleeves=n)
        ref = Strategy(reference_rules(base), f"ref{seed}", size=base.size, costs=base.costs,
                       capital=base.capital / n)
    except WeirError:
        return None
    if s.ir.two_exits:  # reversing with sleeves: design 0016, Python only until its phase 2 (test_two_exits.py)
        return None
    return s, ref, df, flags


def strategy_cases(n=N_SEEDS):
    out, seed = [], 0
    while len(out) < n:
        c = strategy_case(seed)
        if c is not None and len(c[2]):
            out.append((seed, *c))
        seed += 1
    return out


def sleeve_mismatch(s, ref, df, flags, engine) -> str | None:
    """Every row of every sleeve equals the reference alone on its instrument
    (single-row instruments that delist are left out: there the reference's
    lag can't know the flag, and nothing can be held)."""
    cols = ["open", "high", "low", "close", "gate"]
    res = quiet(s.backtest, df[cols], engine=engine)
    for name in res.instruments:
        rows = res._rows[name]
        if len(rows) < 2 and flags[rows].any():
            continue
        alone = quiet(ref.backtest, df.iloc[rows].droplevel(1), engine=engine)
        if not same(res[name].bars[list(BROKER_OUTPUTS)].to_numpy(), alone.bars[list(BROKER_OUTPUTS)].to_numpy()):
            return f"{name}: differs from the plain strategy alone with exit_on_close set where it delists"
        if flags[rows[-1]] and res[name].bars["position"].iloc[-1] != 0.0 and not np.isnan(df["close"].iloc[rows[-1]]):
            return f"{name}: delisted with a position open"
    return None


def held_at_nan_delistings(s, df, flags) -> int:
    """Delisting bars where the rule is NaN and a position is open into the close."""
    res = quiet(s.backtest, df[["open", "high", "low", "close", "gate"]], engine="python")
    n = 0
    for name in res.instruments:
        rows = res._rows[name]
        b = res[name].bars
        if len(rows) >= 2 and flags[rows[-1]] and b["exit_reason"].iloc[-1] == CLOSE \
                and not np.isnan(df["close"].iloc[rows[-1]]):
            n += 1
    return n


CASES = strategy_cases()


# --- portfolios ----------------------------------------------------------------------
def nan_delist_portfolio(seed: int, extra: bool):
    """A rank portfolio; with ``extra``, ``Weights(delist=d > 0.0)`` too."""
    rng = np.random.default_rng(seed)
    kw = dict(fills=str(rng.choice(["tradingview", "close"])), long_only=bool(rng.random() < 0.5),
              costs=Costs(commission_pct=float(rng.choice([0.0, 0.1])), slippage=float(rng.choice([0.0, 0.05]))),
              capital=10_000.0)

    @portfolio(name=f"nan_delist{seed}{'x' if extra else ''}", **kw)
    def pf(t: Time, open: Price, close: Price, x: Ratio, d: Ratio) -> Weights:
        w = cs_rank(x, pct=True) - 0.5
        return Weights(w, delist=d > 0.0) if extra else Weights(w)

    return pf


def portfolio_panel(seed: int):
    """``random_panel(seed)`` with ``d``: NaN on every delisting row, NaN or 0 elsewhere."""
    rng = np.random.default_rng(seed + 640)
    df = random_panel(seed)
    flags = delist_flags(panel.grid(panel.from_long(df, {})))
    d = np.where(rng.random(len(df)) < 0.2, np.nan, 0.0)
    d[flags != 0] = np.nan
    return df[["open", "close", "x"]].assign(d=d), flags


def portfolio_mismatch(seeds=range(N_SEEDS)) -> str | None:
    """A ``delist=`` that is NaN on the delisting bars (and never true) changes
    nothing, on both engines and both live schedules; at least some cases
    delist with units held."""
    held = 0
    for seed in seeds:
        df, flags = portfolio_panel(seed)
        if not len(df):
            continue
        a, b = nan_delist_portfolio(seed, True), nan_delist_portfolio(seed, False)
        for engine in ENGINES:
            ra, rb = quiet(a.backtest, df, engine=engine), quiet(b.backtest, df, engine=engine)
            if not same(ra.bars.to_numpy(), rb.bars.to_numpy()):
                return f"seed {seed} {engine}: a NaN `delist=` on the delisting bars changes the result"
        res, cap = run_captured(a, df)
        m = row_schedule_mismatch(a, cap)
        if m is None and HAS_RUST:
            from weir import engine_rust
            m = row_schedule_mismatch(a, cap, a._program(engine_rust).panel_stream())
        if m is not None:
            return f"seed {seed}: live: {m}"
        held += int(np.sum((flags != 0) & (np.nan_to_num(res.bars["delist_qty"].to_numpy()) != 0)))
    return None if held >= 3 else f"only {held} delistings with units held"


# --- tests ---------------------------------------------------------------------------
class Reproduction(unittest.TestCase):
    def test_a_nan_rule_on_the_delisting_bar_closes_the_position(self):
        self.assertIsNone(reproduction_mismatch())

    def test_single_instrument_live_with_a_nan_rule(self):
        self.assertIsNone(single_live_mismatch())

    def test_ir_uses_where_and_keeps_its_version(self):
        """The fix is `where` and a constant (IR 1 ops): no new op, and the program stays IR 8."""
        s = gap_exit()
        text = s.saved_ir()
        self.assertTrue(text.startswith("weir-ir 8\n"))
        broker = next(n for n in s.ir.nodes if n.op == "broker")
        moc = s.ir.nodes[broker.args[9]]  # open, high, low, close, entry, exit, stop, target, limit, on close
        self.assertEqual(moc.op, "where")
        self.assertEqual(s.ir.nodes[moc.args[0]].op, "input")  # _delist
        self.assertEqual(tuple(s.ir.nodes[moc.args[1]].params), (1.0,))
        self.assertNotIn("\nor ", text)
        with PLANTED:
            self.assertIn("\nor ", gap_exit().saved_ir())


class OldSavedPrograms(unittest.TestCase):
    """A program saved before the fix holds `or` in its text and keeps that
    meaning: no file is reinterpreted (no IR version change). Python has no
    loader for saved text (only Rust reads it), so on Python the check runs
    the IR that wrote the file."""

    def old_and_new(self):
        with PLANTED:
            old = gap_exit()  # compiled as before the fix
        return old, gap_exit()

    def test_an_old_saved_program_keeps_its_old_meaning(self):
        old, new = self.old_and_new()
        text = old.saved_ir()
        self.assertTrue(text.startswith("weir-ir 8\n"))
        self.assertIn("\nor ", text)
        df = gap_panel()
        last_a = int(np.flatnonzero(df.index.get_level_values(1) == "A")[-1])
        py_old = quiet(old.backtest, df, engine="python").bars[list(old.output_names)].to_numpy().T
        self.assertEqual(py_old[0, last_a], 10.0)  # position: still open after A delisted
        self.assertTrue(math.isnan(py_old[list(BROKER_OUTPUTS).index("exit_price"), last_a]))
        self.assertEqual(quiet(new.backtest, df, engine="python").bars["position"].iloc[last_a], 0.0)
        if not HAS_RUST:
            return
        from test_panel_strategies import grids_of, to_long
        from test_saved import run_panel, weir_run_path
        if weir_run_path() is None:
            self.skipTest("weir-run not built")
        g, grids, _ = grids_of(old, df)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "old.weir-ir")
            with open(path, "w") as f:
                f.write(text)
            k = len(old.ir.outputs)
            for flags in ((), ("--backtest",)):
                with self.subTest(schedule=flags or "live"):
                    rs = to_long(run_panel(path, k, g.presence, grids, *flags), g)
                    self.assertTrue(same(rs, py_old))

    def test_the_fingerprint_changes_so_old_snapshots_are_refused(self):
        """A live snapshot of the old program is refused by the recompiled strategy (WrongProgramError)."""
        from weir.live import load_state
        from weir.snapshot import WrongProgramError
        old, new = self.old_and_new()
        self.assertNotEqual(old._program(None).fingerprint, new._program(None).fingerprint)
        for engine in ENGINES:
            with self.subTest(engine=engine):
                live = old.live(universe=["A", "B"], engine=engine)
                bar = {"open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0}
                live.update(pd.Timestamp("2024-01-01"), {"A": bar, "B": bar})
                state = live.state_bytes()
                load_state(old, state, universe=["A", "B"], instruments=["A", "B"], engine=engine)  # its own: fine
                with self.assertRaises(WrongProgramError):
                    load_state(new, state, universe=["A", "B"], instruments=["A", "B"], engine=engine)


class RandomStrategies(unittest.TestCase):
    def test_each_sleeve_is_the_strategy_alone_closing_where_it_delists(self):
        for seed, s, ref, df, flags in CASES:
            for engine in ENGINES:
                with self.subTest(seed=seed, engine=engine):
                    self.assertIsNone(sleeve_mismatch(s, ref, df, flags, engine))

    @unittest.skipUnless(HAS_RUST, "Rust engine not built")
    def test_rust_equals_python_and_live_equals_backtest(self):
        for seed, s, _, df, _ in CASES:
            d = df[["open", "high", "low", "close", "gate"]]
            rs = quiet(s.backtest, d, engine="rust").bars[list(s.output_names)].to_numpy().T
            with self.subTest(seed=seed):
                if not transcendental(s):
                    self.assertTrue(same(quiet(s.backtest, d, engine="python").bars[list(s.output_names)].to_numpy().T, rs))
                self.assertTrue(same(quiet(rust_live, s, d), rs))
                self.assertTrue(same(quiet(feed, s, d, "rust")[0],
                                     quiet(s.backtest, d, engine="rust").bars.to_numpy().T))

    def test_python_live_equals_backtest(self):
        for seed, s, _, df, _ in CASES[:8]:
            d = df[["open", "high", "low", "close", "gate"]]
            with self.subTest(seed=seed):
                self.assertTrue(same(quiet(feed, s, d, "python")[0],
                                     quiet(s.backtest, d, engine="python").bars.to_numpy().T))

    def test_cases_hold_positions_into_nan_delistings(self):
        self.assertGreaterEqual(sum(held_at_nan_delistings(s, df, flags) for _, s, _, df, flags in CASES), 3)


class Portfolios(unittest.TestCase):
    def test_a_nan_delist_on_the_delisting_bars_changes_nothing(self):
        self.assertIsNone(portfolio_mismatch())

    def test_hand_case(self):
        """A is held from day 1 and delists on day 2 with `delist=` NaN there: its units are sold at the close."""
        @portfolio(capital=1000.0)
        def hand(open: Price, close: Price, w: Ratio, d: Ratio) -> Weights:
            return Weights(w, delist=d > 0.0)

        d0 = pd.Timestamp("2024-01-01", tz="UTC")
        rows = [(0, "A", 10.0, 10.0, 0.5, 0.0), (0, "B", 20.0, 20.0, 0.5, 0.0),
                (1, "A", 10.0, 10.0, 0.5, 0.0), (1, "B", 20.0, 20.0, 0.5, 0.0),
                (2, "A", 10.0, 12.0, 0.5, math.nan), (2, "B", 20.0, 20.0, 0.5, 0.0),
                (3, "B", 20.0, 20.0, 0.5, 0.0)]
        idx = pd.MultiIndex.from_tuples([(d0 + r[0] * pd.Timedelta(days=1), r[1]) for r in rows], names=["t", "inst"])
        df = pd.DataFrame([r[2:] for r in rows], index=idx, columns=["open", "close", "w", "d"])
        for engine in ENGINES:
            with self.subTest(engine=engine):
                res = quiet(hand.backtest, df, engine=engine)
                f = res.fills
                self.assertEqual(f[f["instrument"] == "A"]["reason"].iloc[-1], "delist")
                self.assertEqual(f[f["instrument"] == "A"]["price"].iloc[-1], 12.0)
                self.assertEqual(res["A"]["units"].to_numpy()[-1], 0.0)


class PlantedBug(unittest.TestCase):
    """`delisting_wins` reverted to `rule | delist` (the bug): each check catches it."""

    def assert_caught(self, check):
        self.assertIsNone(check(), "fails before planting")
        with PLANTED:
            self.assertIsNotNone(check(), "the planted bug went unnoticed")
        self.assertIsNone(check(), "still failing after reverting")

    def test_reproduction(self):
        self.assert_caught(reproduction_mismatch)

    def test_single_instrument_live(self):
        self.assert_caught(single_live_mismatch)

    def test_random_strategies(self):
        def check():
            for seed, *_ in CASES[:12]:
                s, ref, df, flags = strategy_case(seed)  # compiled under the patch
                m = sleeve_mismatch(s, ref, df, flags, "python")
                if m:
                    return m
            return None

        self.assert_caught(check)

    def test_portfolios(self):
        self.assert_caught(lambda: portfolio_mismatch(range(12)))

    def test_luc54_delisting_check(self):
        """Design 0016's delisting check, which skipped delistings after a bar with no prices until this fix,
        catches the bug on its reversing panel corpus."""
        import test_two_exits as t

        def check():
            clear = getattr(t.panel_corpus, "cache_clear", None)
            if clear:
                clear()  # recompile under the current rule
            try:
                for _, s, df, res in t.panel_corpus():
                    bad = t.delisting_failures(s, df, res)
                    if bad:
                        return bad[0]
                return None
            finally:
                if clear:
                    clear()

        self.assert_caught(check)


if __name__ == "__main__":
    unittest.main()
