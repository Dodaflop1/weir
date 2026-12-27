"""Two exits in one bar (design 0016: phase 1, the Python reference engine;
phase 2, the Rust engine and IR 10).

A stop-and-reverse strategy with a market-on-close argument (``exit_on_close=``
or sleeves, whose delisting closes are market-on-close exits) can reverse at a
bar's open and close the new position at that bar's close. Its broker has a
second exit slot, ``exit2_price``, ``exit2_reason``, ``exit2_pnl``.

* **A biased random corpus**: reversing strategies with random
  ``exit_on_close=`` (constants, clock rules, lagged random Bools, rules on
  this bar's open) on single instruments, and reversing panel strategies on
  random panels (listings, delistings right after flips, gaps, NaN bars,
  coarse prices), every sizing and cost. The corpus must hold a few hundred
  two-exit bars of each kind, so nothing below is checked vacuously.
* On every run: **Rust == Python** bit for bit (bars and trades), **batch ==
  live** on both engines (``LiveStrategy``, ``LivePanelStrategy`` and
  ``backtest(live.log)``, and the independent row schedule), **causality**,
  §3.2's invariants, §3.3's P&L identity, no delisted sleeve with a position,
  and **each sleeve equals its instrument run alone with ``exit_on_close=``
  set to its ``_delist`` flags, on every bar** (D6).
* **The replay**: an independent matcher executes the live intents and
  market-on-close orders and must reproduce the trade list and each trade's
  P&L.
* **Compatibility**: every strategy without a second exit slot saves the same
  text and gives the same outputs and trades as before
  (``tests/fixtures/two_exits_compat.json``, written by main before LUC-54).
* Hand cases worked out by hand on both engines, saved IR 10, snapshots, the
  refusals, and §6's planted bugs in the Python reference, each caught and then
  reverted (the Rust ones are planted behind ``cfg(test)`` in
  ``engine/src/broker.rs``'s unit tests).
"""

import functools
import io
import json
import math
import os
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

os.environ["NO_COLOR"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

from test_guarantees import same  # noqa: E402
from test_live_panel import check_live, feed  # noqa: E402
from test_orders import naive_replay, ohlc  # noqa: E402
from test_panel_strategies import bars_matrix, ohlc_panel, row_schedule  # noqa: E402
import weir  # noqa: E402
from weir import (Bool, Costs, Orders, Price, Ratio, Time, WeirError, WeirWarning, contracts, ema,  # noqa: E402
                  engine_py, from_entry, hour, lag, limit, load_state, notional, orders, panel,
                  percent_of_equity, risk, rolling_max, rolling_min, strategy, units, where)
from weir.orders import BROKER_OUTPUTS, PanelResult, Strategy, delist_flags  # noqa: E402

REVERSE, CLOSE = engine_py.REVERSE, engine_py.CLOSE
N_SINGLE = int(os.environ.get("WEIR_TWO_EXITS_SINGLE", "48"))
N_PANEL = int(os.environ.get("WEIR_TWO_EXITS_PANEL", "64"))


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return fn(*args, **kwargs)


# --- the corpus ------------------------------------------------------------------------
def reversing_strategy(seed, *, sleeves=None, capital=None, alone=False, clock=None):
    """A random stop-and-reverse strategy. Entries come from ``sig`` (a data
    column biased to flip sides) or an EMA cross; ``exit_on_close=`` is drawn
    from constants, ``lag(flag, 1)``, rules on this bar's open, a clock rule
    (``clock=True``, single instruments: needs a ``t`` input) or nothing.
    ``alone=True``: the same rules without sleeves, with the market-on-close
    ``where(lag(dn, 1) > 0.5, True, rule)``, where ``dn`` is the delisting
    flag moved one bar earlier: the instrument's delisting as a market-on-close
    known before the close, winning over the rule as with sleeves (D6's
    single-instrument rule; LUC-64)."""
    rng = np.random.default_rng(seed)
    entry_kind = int(rng.integers(3))      # sig, sig as a side on every bar, an EMA cross
    moc_kind = int(rng.integers(7))        # True, False, lag(flag), open rule, both, clock, none
    if clock is None:
        clock = sleeves is None and not alone and bool(rng.integers(2))
    if moc_kind == 5 and not clock:
        moc_kind = 2
    level_kind = int(rng.integers(4))      # none, absolute, relative, mixed
    size = [units(3), contracts(2, point_value=5.0), notional(5_000), percent_of_equity(30),
            risk(50.0)][rng.integers(5)]
    if size.mode == 3.0 and level_kind == 0:
        level_kind = 2
    costs = Costs(commission_pct=float(rng.choice([0.0, 0.05])), commission_per_unit=float(rng.choice([0.0, 0.1])),
                  commission_per_order=float(rng.choice([0.0, 1.0])), slippage=float(rng.choice([0.0, 0.2])),
                  half_spread=float(rng.choice([0.0, 0.05])))
    use_exit, frozen, use_be = bool(rng.integers(3) == 0), bool(rng.integers(2)), bool(rng.integers(4) == 0)
    fast, slow = int(rng.integers(2, 6)), int(rng.integers(6, 20))

    def orders_of(t, open, high, low, close, sig, flag, dn):
        f, s = ema(close, fast), ema(close, slow)
        if entry_kind == 0:
            entry = sig
        elif entry_kind == 1:
            entry = where(sig > 0.0, 1.0, where(sig < 0.0, -1.0, where(close > open, 1.0, -1.0)))
        else:
            entry = where(f > s, 1.0, -1.0)
        moc = {0: True, 1: False, 2: lag(flag, 1), 3: (open > lag(high, 1)) | (open < lag(low, 1)),
               4: lag(flag, 1) & (open < lag(close, 1)), 5: None if t is None else (hour(t, "UTC") == 7.0) | (hour(t, "UTC") == 15.0),
               6: None}[moc_kind]
        if dn is not None:
            known = lag(dn, 1) > 0.5
            moc = known if moc is None else (known if moc is False else (where(known, True, moc) if moc is not True else True))
        stop = target = None
        if level_kind == 1:
            stop, target = rolling_min(low, slow), rolling_max(high, slow) * 1.01
        elif level_kind == 2:
            stop, target = from_entry(-0.01), from_entry(0.015)
        elif level_kind == 3:
            stop = from_entry(-0.008)
        kw = {}
        if moc is not None:
            kw["exit_on_close"] = moc
        if use_exit:
            kw["exit"] = abs(close - f) / close > 0.012
        if use_be:
            kw["breakeven"] = from_entry(-0.004)
        return Orders(entry=entry, stop=stop, target=target, frozen=frozen, when_in_position="reverse", **kw)

    if clock:
        def rules(t: Time, open: Price, high: Price, low: Price, close: Price, sig: Ratio, flag: Bool) -> Orders:
            return orders_of(t, open, high, low, close, sig, flag, None)
    elif alone:
        def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio, flag: Bool,
                  dn: Ratio) -> Orders:
            return orders_of(None, open, high, low, close, sig, flag, dn)
    else:
        def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio, flag: Bool) -> Orders:
            return orders_of(None, open, high, low, close, sig, flag, None)

    capital = 100_000.0 if capital is None else capital
    return Strategy(rules, f"rev{seed}", size=size, costs=costs, capital=capital, sleeves=sleeves)


def flipping(rng, n, p_signal):
    """Entry signals biased to flip: a signal on a bar with probability
    ``p_signal``, the opposite of the last one 80% of the time."""
    out, last = np.zeros(n), 1.0
    for i in np.flatnonzero(rng.random(n) < p_signal):
        last = -last if rng.random() < 0.8 else last
        out[i] = last
    return out


def single_data(seed):
    rng = np.random.default_rng(10_000 + seed)
    df = ohlc(T=int(rng.choice([500, 1000])), seed=10_000 + seed, nan_rate=0.01 * (seed % 3))
    df["sig"] = flipping(rng, len(df), float(rng.choice([0.25, 0.5])))
    df["flag"] = (rng.random(len(df)) < float(rng.choice([0.3, 0.6]))).astype(float)
    df["t"] = df.index
    return df


def panel_data(seed):
    """A random panel (test_panel_strategies.ohlc_panel) with ``sig`` and
    ``flag`` columns, the signal on each delisting instrument's second-to-last
    bar the opposite of its last one, so delistings often follow a flip."""
    rng = np.random.default_rng(20_000 + seed)
    df = ohlc_panel(20_000 + seed, T=int(rng.choice([120, 240])))
    df["sig"] = flipping(rng, len(df), float(rng.choice([0.25, 0.5])))
    df["flag"] = (rng.random(len(df)) < float(rng.choice([0.1, 0.4]))).astype(float)
    if len(df):
        g = panel.grid(panel.from_long(df, {}))
        flags = delist_flags(g)
        sig = df["sig"].to_numpy().copy()
        for j in range(len(g.lanes)):
            rows = g.rows[g.presence[:, j], j]
            if len(rows) >= 3 and flags[rows[-1]]:
                last = next((sig[r] for r in rows[-3::-1] if sig[r] != 0.0), 1.0)
                sig[rows[-2]] = -last
        df["sig"] = sig
    return df


def two_exit_bars(bars) -> int:
    return int(bars["exit2_price"].notna().sum())


@functools.lru_cache(maxsize=None)
def single_corpus():
    """(seed, strategy, data, result on the Python reference engine)."""
    out = []
    for seed in range(N_SINGLE):
        s, df = reversing_strategy(seed), single_data(seed)
        out.append((seed, s, df, quiet(s.backtest, df, engine="python")))
    return out


@functools.lru_cache(maxsize=None)
def panel_corpus():
    out = []
    seed = 0
    while len(out) < N_PANEL:
        df = panel_data(seed)
        n = df.index.get_level_values(1).nunique()
        if n:
            s = reversing_strategy(seed, sleeves=n, capital=25_000.0 * n)
            out.append((seed, s, df, quiet(s.backtest, df, engine="python")))
        seed += 1
    return out


def engines():
    """The engines to check: the Python reference, and Rust where it is built."""
    from weir import engine_rust
    return ["python", "rust"] if engine_rust.available() else ["python"]


# --- checks shared by the tests and the planted bugs ------------------------------------
def comm(s: Strategy, q, px) -> float:
    c = s.costs
    a = abs(q)
    return ((a * s.size.point_value) * px) * (c.commission_pct / 100.0) + a * c.commission_per_unit \
        + c.commission_per_order


def invariant_failures(s: Strategy, res, df=None) -> list:
    """§3.2 on every bar, §3.3's P&L identity, and the trade list around each two-exit bar."""
    b, t = res.bars, res.trades
    bad = []
    e2 = b["exit2_price"].notna().to_numpy()
    if not np.array_equal(e2, b["exit2_reason"].to_numpy() != 0.0):
        bad.append("exit2_reason set without exit2_price, or the reverse")
    if not s.ir.two_exits and e2.any():
        bad.append("a 15-output broker with a second exit")
    if e2.any():
        sub = b[e2]
        if not ((sub["exit_reason"] == REVERSE).all() and sub["entry_price"].notna().all()
                and (sub["exit2_reason"] == CLOSE).all() and (sub["position"] == 0.0).all()
                and (sub["equity"] == sub["cash"]).all()):
            bad.append("a second exit that isn't a reversal, an entry, then a market-on-close")
    # the P&L identity: cash = capital + closed trades' P&L - the open trade's entry commission
    open_comm = 0.0 if res.open_trade is None else comm(s, res.open_trade["qty"], res.open_trade["entry_price"])
    want = res.capital + t["pnl"].sum() - open_comm
    if len(b) and not math.isclose(b["cash"].iloc[-1], want, rel_tol=1e-9, abs_tol=1e-6):
        bad.append(f"cash {b['cash'].iloc[-1]!r} != capital + trade P&L {want!r}")
    if len(b) and res.open_trade is None and not np.isnan(b["equity"].iloc[-1]) \
            and b["equity"].iloc[-1] != b["cash"].iloc[-1]:
        bad.append("flat at the end, but equity != cash")
    # each two-exit bar: one trade closed by the reversal there, one opened and closed (market-on-close) there
    ends = set(zip(t["exit_bar"].tolist(), t["reason"].tolist()))
    round_trips = set(t.loc[(t["entry_bar"] == t["exit_bar"]) & (t["reason"] == "close"), "entry_bar"].tolist())
    for i in np.flatnonzero(e2).tolist():
        if (i, "reverse") not in ends or i not in round_trips:
            bad.append(f"bar {i}: the trade list lost a leg of the two-exit bar")
            break
    if len(t) and not (t["entry_bar"].to_numpy()[1:] >= t["exit_bar"].to_numpy()[:-1]).all():
        bad.append("overlapping trades")
    return bad


def replay_failures(s: Strategy, df, steps, res) -> list:
    """The live intents and on-close orders through test_orders' independent
    matcher: the same trades, and each trade's P&L recomputed from its fills."""
    if s.size.mode == 3.0:  # risk sizing can refuse an entry (zero distance); not modelled by the matcher
        return []
    adv = s.costs.slippage + s.costs.half_spread
    got = naive_replay(df, steps, adv)
    t = res.trades
    want = list(zip(t.entry_bar, t.side, t.entry_price, t.exit_bar, t.exit_price, t.reason))
    if got != want:
        first = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
        return [f"replay: trade {first} differs ({len(got)} vs {len(want)} trades)"]
    pv = s.size.point_value
    for r in t.itertuples():
        q = r.qty
        pnl = (r.side * q * pv) * (r.exit_price - r.entry_price) - comm(s, q, r.exit_price) - comm(s, q, r.entry_price)
        if not math.isclose(pnl, r.pnl, rel_tol=1e-9, abs_tol=1e-7):
            return [f"replay: trade at bar {r.entry_bar} has P&L {r.pnl!r}, its fills give {pnl!r}"]
    return []


def live_steps(s, df, engine="python"):
    live = s.live(engine=engine)
    names = [n for n, _ in s.inputs]
    return [live.update(**{n: row[n] for n in names}) for row in df[names].to_dict("records")]


def delisting_failures(s: Strategy, df, res) -> list:
    """No sleeve keeps a position after its delisting bar (unless that bar has no prices).

    Delistings right after a bar with no prices are checked too: there the
    strategy's own ``exit_on_close`` rule can be NaN (it reads the last bar),
    and the delisting wins over it (LUC-64)."""
    g = panel.grid(panel.from_long(df, {}))
    flags = delist_flags(g)
    c, o = df["close"].to_numpy(), df["open"].to_numpy()
    bad = []
    for name in res.instruments:
        rows = res._rows[name]
        if flags[rows[-1]] and not np.isnan(c[rows[-1]]) and not np.isnan(o[rows[-1]]):
            if res[name].bars["position"].iloc[-1] != 0.0 or name in res.open_trades:
                bad.append(f"{name} delisted with a position open")
    return bad


def sleeve_alone_failures(seed, s: Strategy, df, res) -> list:
    """D6: each sleeve equals its instrument run alone (no sleeves, capital =
    the sleeve) with ``exit_on_close=`` = its ``_delist`` flags, on every bar."""
    alone = reversing_strategy(seed, alone=True, capital=s.sleeve)
    g = panel.grid(panel.from_long(df, {}))
    flags = delist_flags(g)
    bad = []
    for name in res.instruments:
        rows = res._rows[name]
        if len(rows) == 1:  # lag(dn, 1) can't carry a delisting on the first bar (no position is possible there)
            continue
        one = df.iloc[rows].droplevel(1).copy()
        one["dn"] = np.r_[flags[rows][1:], 0.0]  # the delisting flag one bar earlier
        mine, other = res[name], quiet(alone.backtest, one, engine="python")
        cols = list(BROKER_OUTPUTS)
        if not same(mine.bars[cols].to_numpy(), other.bars[cols].to_numpy()):
            bad.append(f"{name}: the sleeve differs from the instrument alone")
        elif not mine.trades.equals(other.trades):
            bad.append(f"{name}: the sleeve's trades differ from the instrument alone")
    return bad


# --- tests -------------------------------------------------------------------------------
class Corpus(unittest.TestCase):
    def test_the_corpus_has_hundreds_of_two_exit_bars(self):
        single = sum(two_exit_bars(r.bars) for *_, r in single_corpus())
        panels = sum(two_exit_bars(r.bars) for *_, r in panel_corpus())
        on_delisting = 0
        for _, s, df, res in panel_corpus():
            flags = delist_flags(panel.grid(panel.from_long(df, {})))
            on_delisting += int((res.bars["exit2_price"].notna().to_numpy() & (flags == 1.0)).sum())
        print(f"\ntwo-exit bars: {single} single-instrument, {panels} panel ({on_delisting} on a delisting bar)")
        self.assertGreaterEqual(single, 300)
        self.assertGreaterEqual(panels, 300)
        self.assertGreaterEqual(on_delisting, 20)
        self.assertTrue(all(s.ir.two_exits for _, s, _, _ in panel_corpus()))
        self.assertGreater(sum(not s.ir.two_exits for _, s, _, _ in single_corpus()), 2)  # 15-output ones too


class SingleInstrument(unittest.TestCase):
    def test_rust_equals_python(self):
        if "rust" not in engines():
            self.skipTest("the Rust engine is not built")
        for seed, s, df, res in single_corpus():
            rust = quiet(s.backtest, df, engine="rust")
            with self.subTest(seed=seed):
                self.assertTrue(same(rust.bars.to_numpy(), res.bars.to_numpy()))
                pd.testing.assert_frame_equal(rust.trades, res.trades)
                self.assertTrue(same(quiet(s.backtest, df).bars.to_numpy(), res.bars.to_numpy()))  # "auto"

    def test_batch_equals_live(self):
        for engine in engines():
            for seed, s, df, res in single_corpus():
                steps = live_steps(s, df, engine)
                with self.subTest(engine=engine, seed=seed):
                    self.assertEqual(list(res.bars.columns), list(BROKER_OUTPUTS))
                    self.assertTrue(same(pd.DataFrame([x.values for x in steps]).to_numpy(), res.bars.to_numpy()))
                    # a live fill has its order's id too (design 0031), which no column holds: test_order_ids.py checks it
                    timed = any(ty.is_time for _, ty in s.inputs)
                    self.assertTrue(all(("id" in f) == timed for x in steps for f in x.expected_fills))
                    self.assertEqual([[{k: v for k, v in f.items() if k != "id"} for f in x.expected_fills] for x in steps],
                                     [orders.fills(v) for v in res.bars.to_dict("records")])
                    warm = s.live(engine=engine).warmup(df)
                    self.assertTrue(same(warm.bars.to_numpy(), res.bars.to_numpy()))
                    self.assertTrue(warm.trades.equals(res.trades))

    def test_causality(self):
        rng = np.random.default_rng(3)
        for seed, s, df, res in single_corpus()[:20]:
            k = int(rng.integers(20, len(df) - 20))
            noisy = df.copy()
            other = ohlc(T=len(df), seed=900 + seed)
            other["sig"] = flipping(rng, len(df), 0.4)
            other["flag"] = (rng.random(len(df)) < 0.5).astype(float)
            cols = ["open", "high", "low", "close", "sig", "flag"]
            noisy.iloc[k + 1:, [df.columns.get_loc(c) for c in cols]] = other[cols].to_numpy()[k + 1:]
            for engine in engines():
                with self.subTest(seed=seed, k=k, engine=engine):
                    self.assertTrue(same(res.bars.to_numpy()[:k + 1],
                                         quiet(s.backtest, noisy, engine=engine).bars.to_numpy()[:k + 1]))

    def test_invariants_and_pnl_identity(self):
        for seed, s, df, res in single_corpus():
            with self.subTest(seed=seed):
                self.assertEqual(invariant_failures(s, res), [])

    def test_replay(self):
        n = 0
        for seed, s, df, res in single_corpus():
            with self.subTest(seed=seed):
                self.assertEqual(replay_failures(s, df, live_steps(s, df), res), [])
            n += len(res.trades) if s.size.mode != 3.0 else 0
        self.assertGreater(n, 1000)


class Panels(unittest.TestCase):
    def test_rust_equals_python(self):
        if "rust" not in engines():
            self.skipTest("the Rust engine is not built")
        for seed, s, df, res in panel_corpus():
            rust = quiet(s.backtest, df, engine="rust")
            with self.subTest(seed=seed):
                self.assertTrue(same(bars_matrix(rust), bars_matrix(res)))
                self.assertTrue(same(rust.equity.to_numpy(), res.equity.to_numpy()))
                pd.testing.assert_frame_equal(rust.trades, res.trades)

    def test_batch_equals_live_and_backtest_of_the_log(self):
        cases = [(seed, s, df) for seed, s, df, _ in panel_corpus()]
        for engine in engines():
            with self.subTest(engine=engine):
                self.assertEqual(quiet(check_live, cases, engine), [])

    def test_live_trades_and_fills(self):
        for engine in engines():
            for seed, s, df, res in panel_corpus()[:12]:
                _, _, live = quiet(feed, s, df, engine)
                with self.subTest(seed=seed, engine=engine):
                    again = quiet(s.backtest, live.log, engine=engine)
                    pd.testing.assert_frame_equal(again.trades, res.trades)

    def test_the_row_schedule(self):
        for seed, s, df, res in panel_corpus()[:16]:
            with self.subTest(seed=seed):
                self.assertTrue(same(bars_matrix(res), quiet(row_schedule, s, df)))

    def test_causality(self):
        rng = np.random.default_rng(4)
        for seed, s, df, res in panel_corpus()[:16]:
            times = df.index.get_level_values(0)
            cut = np.sort(times.unique())[int(rng.integers(0, times.nunique()))]
            later = np.asarray(times > cut)
            noisy = df.copy()
            other = np.random.default_rng(seed)
            noisy.loc[later, ["sig"]] = flipping(other, int(later.sum()), 0.5)
            noisy.loc[later, ["open", "high", "low", "close"]] *= 1.0 + 0.05 * other.random((int(later.sum()), 1))
            noisy.loc[later, "low"] = noisy.loc[later, ["open", "high", "low", "close"]].min(axis=1)
            noisy.loc[later, "high"] = noisy.loc[later, ["open", "high", "low", "close"]].max(axis=1)
            for engine in engines():
                with self.subTest(seed=seed, engine=engine):
                    self.assertTrue(same(res.bars.to_numpy()[~later],
                                         quiet(s.backtest, noisy, engine=engine).bars.to_numpy()[~later]))

    def test_invariants_delistings_and_each_sleeve_alone(self):
        for seed, s, df, res in panel_corpus():
            with self.subTest(seed=seed):
                for name in res.instruments:
                    self.assertEqual(invariant_failures(s, res[name]), [], name)
                self.assertEqual(delisting_failures(s, df, res), [])
                self.assertEqual(sleeve_alone_failures(seed, s, df, res), [])

    def test_the_account_is_the_sum_of_the_sleeves(self):
        for seed, s, df, res in panel_corpus()[:12]:
            eq = res.bars["equity"].unstack(level=1).ffill()
            eq = eq[res.instruments].fillna(s.sleeve)
            total = eq.sum(axis=1) + (s.sleeves - len(res.instruments)) * s.sleeve
            with self.subTest(seed=seed):
                np.testing.assert_allclose(res.equity.ffill().to_numpy(), total.to_numpy(), rtol=1e-12)


# --- hand cases ----------------------------------------------------------------------------
@strategy(size=units(3), costs=Costs(commission_pct=0.07, commission_per_unit=0.013, commission_per_order=0.7,
                                     slippage=0.03), capital=10_000.0)
def flip_on_close(open: Price, high: Price, low: Price, close: Price, sig: Ratio, flag: Bool) -> Orders:
    return Orders(entry=sig, exit_on_close=lag(flag, 1), when_in_position="reverse")


class Hand(unittest.TestCase):
    """A two-exit bar worked out by hand, from §3.1's arithmetic."""

    rows = [  # open, high, low, close, sig, flag
        [100.1, 100.9, 99.7, 100.3, 1.0, 0.0],    # 0: signal long
        [100.37, 101.9, 100.2, 101.71, -1.0, 1.0],  # 1: long fills at the open; signal short; MOC due on bar 2
        [101.21, 101.5, 98.6, 98.83, 0.0, 0.0],   # 2: reverse at the open, short, closed at the close
        [99.0, 99.5, 98.5, 99.2, 0.0, 0.0],
    ]

    def frame(self):
        return pd.DataFrame(self.rows, columns=["open", "high", "low", "close", "sig", "flag"])

    def expected(self):
        a, q, cap = 0.03, 3.0, 10_000.0

        def c(px):
            return ((q * 1.0) * px) * (0.07 / 100.0) + q * 0.013 + 0.7

        o1, o2, c2 = self.rows[1][0], self.rows[2][0], self.rows[2][3]
        e1 = o1 + a
        cash1 = cap - c(e1)
        x1 = o2 - a                       # the reversal's close of the long
        pnl1 = (q * 1.0) * (x1 - e1) - c(x1)
        cash_a = cash1 + pnl1
        e2 = o2 - a                       # the short's entry
        ce2 = c(e2)
        cash_b = cash_a - ce2
        x2 = c2 + a                       # the market-on-close of the short
        pnl2 = (-q * 1.0) * (x2 - e2) - c(x2)
        cash2 = cash_b + pnl2
        other_order = cash_a + (pnl2 - ce2)  # §6's planted bug: the cash in another order
        return dict(cash1=cash1, cash2=cash2, x1=x1, x2=x2, e2=e2, t1=pnl1 - c(e1), t2=pnl2 - ce2,
                    other_order=other_order)

    def test_a_reversal_then_a_market_on_close(self):
        for engine in engines():
            with self.subTest(engine=engine):
                self.check(engine)

    def check(self, engine):
        x = self.expected()
        self.assertNotEqual(x["cash2"], x["other_order"])  # so the order of the operations is tested
        res = flip_on_close.backtest(self.frame(), engine=engine)
        b = res.bars
        self.assertTrue(flip_on_close.ir.two_exits)
        self.assertEqual(b["cash"].iloc[1], x["cash1"])
        self.assertEqual((b["exit_price"].iloc[2], b["exit_reason"].iloc[2], b["trade_pnl"].iloc[2]),
                         (x["x1"], REVERSE, x["t1"]))
        self.assertEqual((b["entry_price"].iloc[2], b["entry_qty"].iloc[2]), (x["e2"], -3.0))
        self.assertEqual((b["exit2_price"].iloc[2], b["exit2_reason"].iloc[2], b["exit2_pnl"].iloc[2]),
                         (x["x2"], CLOSE, x["t2"]))
        self.assertEqual((b["cash"].iloc[2], b["equity"].iloc[2], b["position"].iloc[2]), (x["cash2"], x["cash2"], 0.0))
        self.assertEqual(b["cash"].iloc[3], x["cash2"])
        self.assertTrue(b["exit2_price"].drop(index=2).isna().all())
        self.assertTrue((b["exit2_reason"].drop(index=2) == 0.0).all())
        t = res.trades
        self.assertEqual(list(zip(t.entry_bar, t.exit_bar, t.side, t.reason)), [(1, 2, 1, "reverse"), (2, 2, -1, "close")])
        self.assertEqual(list(t.pnl), [x["t1"], x["t2"]])
        live = flip_on_close.live(engine=engine)
        steps = [live.update(*r) for r in self.rows]
        self.assertEqual(steps[2].expected_fills, [
            {"kind": "reverse", "price": x["x1"], "pnl": x["t1"]},
            {"kind": "entry", "price": x["e2"], "qty": -3.0},
            {"kind": "close", "price": x["x2"], "pnl": x["t2"]}])
        self.assertEqual(steps[2].on_close, [{"type": "market_on_close", "reason": "close"}])
        self.assertEqual(steps[1].intents, [{"type": "market", "side": -1, "reason": "entry"}])

    def test_a_nan_bar_with_a_reversal_pending(self):
        rows = [r[:] for r in self.rows]
        rows.insert(2, [math.nan] * 4 + [0.0, 1.0])  # the reversal waits; the MOC flag is read on the next bar
        df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "sig", "flag"])
        for engine in engines():
            b = flip_on_close.backtest(df, engine=engine).bars
            with self.subTest(engine=engine):
                self.assertTrue(np.isnan(b["exit_price"].iloc[2]) and b["exit2_reason"].iloc[2] == 0.0)
                self.assertEqual((b["exit_reason"].iloc[3], b["exit2_reason"].iloc[3], b["position"].iloc[3]),
                                 (REVERSE, CLOSE, 0.0))

    def test_a_reversal_on_a_delisting_bar(self):
        """A delisting closes the position just reversed into: a round trip with two commissions (D6)."""
        @strategy(size=units(1), costs=Costs(commission_per_order=1.0), capital=20_000.0, sleeves=2)
        def rev(open: Price, high: Price, low: Price, close: Price, sig: Ratio) -> Orders:
            return Orders(entry=sig, when_in_position="reverse")

        t = pd.date_range("2024-01-01", periods=4, freq="D")
        rows = [(t[0], "A", 10, 11, 9, 10, 1), (t[1], "A", 10, 12, 9, 11, -1), (t[2], "A", 12, 13, 10, 11, 0),
                (t[0], "B", 5, 5, 5, 5, 0), (t[1], "B", 5, 5, 5, 5, 0), (t[2], "B", 5, 5, 5, 5, 0),
                (t[3], "B", 5, 5, 5, 5, 0)]
        df = pd.DataFrame([r[2:] for r in rows], columns=["open", "high", "low", "close", "sig"],
                          index=pd.MultiIndex.from_tuples([r[:2] for r in rows], names=["t", "inst"])).astype(float)
        for engine in engines():
            with self.subTest(engine=engine):
                self.delisting_case(rev, df, t, engine)

    def delisting_case(self, rev, df, t, engine):
        res = rev.backtest(df, engine=engine)
        self.assertIsInstance(res, PanelResult)
        a = res["A"]
        self.assertEqual(list(a.trades.reason), ["reverse", "close"])
        self.assertEqual(list(a.trades.pnl), [(12.0 - 10.0) - 1.0 - 1.0, -(11.0 - 12.0) - 1.0 - 1.0])
        self.assertEqual(a.bars["position"].iloc[-1], 0.0)
        self.assertEqual(res.open_trades, {})
        # A: long at 10 (commission 1), reversed at 12 (+2 - 1), short at 12 (commission 1), closed at 11 (+1 - 1)
        self.assertEqual(res.equity.iloc[-1], 20_000.0 - 1.0)
        live = rev.live(universe=["A", "B"], engine=engine)
        for when, group in df.groupby(level=0):
            rows_ = {inst: {**r, "_delist": inst == "A" and when == t[2]} for inst, r in
                     group.droplevel(0).to_dict("index").items()}
            step = live.update(when, rows_)
            if when == t[2]:
                self.assertEqual([f["kind"] for f in step["A"].expected_fills], ["reverse", "entry", "close"])
                self.assertEqual(step["A"].on_close, [{"type": "market_on_close", "reason": "close",
                                                       "id": step["A"].expected_fills[2]["id"]}])
        pd.testing.assert_frame_equal(rev.backtest(live.log, engine=engine).trades, res.trades)


    def test_a_reversal_pending_on_a_delisting_bar_with_a_nan_exit_on_close(self):
        """LUC-64 with design 0016: the reversal is signalled two bars before A's delisting, waits through a
        bar with no prices, and fills at the delisting bar's open. ``exit_on_close`` reads the bar with no
        prices, so it is NaN there, but the delisting closes the new position anyway: two exits, the same
        bits on both engines."""
        @strategy(size=percent_of_equity(40), costs=Costs(commission_pct=0.1, commission_per_order=1.0,
                                                          slippage=0.05), capital=20_000.0, sleeves=2)
        def rev_nan(open: Price, high: Price, low: Price, close: Price, sig: Ratio) -> Orders:
            return Orders(entry=sig, exit_on_close=open < lag(close, 1), when_in_position="reverse")

        nan = math.nan
        t = pd.date_range("2024-01-01", periods=5, freq="D")
        rows = [(t[0], "A", 10, 11, 9, 10.5, 1), (t[1], "A", 10.75, 12, 10, 11.5, -1),
                (t[2], "A", nan, nan, nan, nan, 0), (t[3], "A", 12.5, 13, 11, 11.75, 0),
                *[(t[i], "B", 5, 5.5, 4.5, 5 + i / 8, 0) for i in range(5)]]
        df = pd.DataFrame([r[2:] for r in rows], columns=["open", "high", "low", "close", "sig"],
                          index=pd.MultiIndex.from_tuples([r[:2] for r in rows], names=["t", "inst"])).astype(float)
        results = {engine: quiet(rev_nan.backtest, df, engine=engine) for engine in engines()}
        for engine, res in results.items():
            a = res["A"].bars
            with self.subTest(engine=engine):
                self.assertTrue(np.isnan(a["on_close"].iloc[-1]) or a["on_close"].iloc[-1] == 1.0)
                self.assertEqual((a["exit_reason"].iloc[-1], a["exit2_reason"].iloc[-1], a["position"].iloc[-1]),
                                 (REVERSE, CLOSE, 0.0))
                self.assertEqual(list(res["A"].trades.reason), ["reverse", "close"])
                self.assertEqual(res.open_trades, {})
        if "rust" in results:
            py, rs = results["python"], results["rust"]
            self.assertTrue(same(bars_matrix(rs), bars_matrix(py)))
            self.assertTrue(same(rs.equity.to_numpy(), py.equity.to_numpy()))
            pd.testing.assert_frame_equal(rs.trades, py.trades)


class BothEngines(unittest.TestCase):
    """Phase 2: two-exit programs have IR 10 text, run on Rust ("auto" picks it) and snapshot."""

    def test_auto_runs_them_on_rust(self):
        df = Hand().frame()
        want = flip_on_close.backtest(df, engine="python").bars.to_numpy()
        for engine in ["auto", *engines()]:
            with self.subTest(engine=engine):
                self.assertTrue(same(flip_on_close.backtest(df, engine=engine).bars.to_numpy(), want))
        if "rust" in engines():
            from weir import engine_rust
            from weir.compiler import _engine
            self.assertIs(_engine("auto", flip_on_close.ir), engine_rust)

    def test_saved_as_ir_10(self):
        text = flip_on_close.saved_ir()
        self.assertTrue(text.startswith("weir-ir 10\n"))
        self.assertIn("output 17 exit2_pnl Notional", text)
        self.assertTrue(flip_on_close.ir.to_text().startswith("weir-ir 10\n"))
        self.assertEqual(flip_on_close.program_text(), text)

    def test_ir_10_only_for_two_exit_brokers(self):
        def make(policy, moc):
            def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
                kw = {} if moc is None else {"exit_on_close": moc}
                return Orders(entry=where(close > open, 1.0, -1.0), when_in_position=policy, **kw)
            return Strategy(rules, f"{policy}_{moc}")

        for policy, moc, version in [("reverse", None, 7), ("reverse", True, 10), ("ignore", True, 7)]:
            with self.subTest(policy=policy, moc=moc):
                self.assertTrue(make(policy, moc).saved_ir().startswith(f"weir-ir {version}\n"))

    def test_snapshots(self):
        """A two-exit program's live state round-trips, and continues bit for bit on either engine."""
        for engine in engines():
            live = flip_on_close.live(engine=engine)
            steps = [live.update(*row) for row in Hand.rows[:2]]
            buf = io.BytesIO()
            live.save_state(buf)
            for other in engines():
                again = load_state(flip_on_close, buf.getvalue(), engine=other)
                with self.subTest(saved=engine, restored=other):
                    rest = [again.update(*row) for row in Hand.rows[2:]]
                    whole = flip_on_close.live(engine="python")
                    want = [whole.update(*row) for row in Hand.rows]
                    self.assertEqual([x.expected_fills for x in steps + rest], [x.expected_fills for x in want])
                    self.assertTrue(same(pd.DataFrame([x.values for x in steps + rest]).to_numpy(),
                                         pd.DataFrame([x.values for x in want]).to_numpy()))


class Refusals(unittest.TestCase):
    def test_which_brokers_have_two_exit_slots(self):
        def make(policy, moc):
            def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
                kw = {} if moc is None else {"exit_on_close": moc}
                return Orders(entry=where(close > open, 1.0, -1.0), when_in_position=policy, **kw)
            return Strategy(rules, f"{policy}_{moc}")

        for policy, moc, two in [("reverse", None, False), ("reverse", True, True), ("reverse", False, True),
                                 ("ignore", True, False), ("ignore", None, False)]:
            s = make(policy, moc)
            with self.subTest(policy=policy, moc=moc):
                self.assertEqual(s.ir.two_exits, two)
                self.assertEqual(len(s.output_names), 18 if two else 15)
                broker = next(n for n in s.ir.nodes if n.op == "broker")
                self.assertEqual(broker.n_out, 18 if two else 15)
                res = s.backtest(ohlc(T=200, seed=1))
                self.assertEqual(list(res.bars.columns), list(BROKER_OUTPUTS))  # one schema (D3)
                if not two:
                    self.assertTrue(res.bars["exit2_price"].isna().all() and (res.bars["exit2_reason"] == 0).all())
                    s.saved_ir()  # saves as before

    def test_a_reversing_limit_entry_is_still_refused(self):
        def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close > open, entry_type=limit(close), when_in_position="reverse",
                          exit_on_close=open > lag(close, 1))

        with self.assertRaises(WeirError) as e:
            Strategy(rules, "limit_rev")
        self.assertEqual(e.exception.codes, ["W0405"])
        self.assertIn("a reversing limit entry is not supported", str(e.exception))
        self.assertIn("when_in_position=\"ignore\"", str(e.exception))
        params = [1.0, 0.0, 1.0, 1.0, 1e4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        with self.assertRaisesRegex(ValueError, "reversing limit entry"):
            engine_py.Broker(params)
        params[12], params[14] = 0.0, 1.0
        self.assertEqual(engine_py.Broker(params).n_out, 18)

    def test_the_w0405_explanation(self):
        from weir.diagnostics import EXPLANATIONS
        text = EXPLANATIONS["W0405"]
        self.assertIn("0016", text)
        self.assertNotIn("could hold two exits", text)


def compat_fixture(luc64=True) -> dict:
    """The digests on main before LUC-54, with LUC-64's deliberate changes laid over them (``luc64``)."""
    with open(os.path.join(HERE, "fixtures", "two_exits_compat.json")) as f:
        before = json.load(f)
    if luc64:
        with open(os.path.join(HERE, "fixtures", "two_exits_compat_luc64.json")) as f:
            for name, d in json.load(f).items():
                before[name] = {**before[name], **d}
    return before


class Compatibility(unittest.TestCase):
    def test_with_the_old_delisting_rule_nothing_changed(self):
        """With LUC-64 reverted (the delisting ORed into the rule), every digest is the first fixture's: the
        overlay holds only what LUC-64 changes."""
        import two_exits_compat
        from test_delisting_rule import PLANTED
        before = compat_fixture(luc64=False)
        with PLANTED:
            now = two_exits_compat.digests()
        for name, d in now.items():
            for key, want in before[name].items():
                if key in d or not key.endswith("_rust"):
                    with self.subTest(name=name, key=key):
                        self.assertEqual(d.get(key), want)

    def test_luc64_changes_only_on_close_on_flat_delisting_bars(self):
        """Each program whose outputs LUC-64 changes differs from its run under the old rule only in
        ``on_close``, 0 -> 1, on delisting bars where the sleeve is flat, on both engines."""
        import two_exits_compat
        from test_delisting_rule import PLANTED
        with open(os.path.join(HERE, "fixtures", "two_exits_compat_luc64.json")) as f:
            luc64 = json.load(f)
        self.assertEqual(len(luc64), 23)
        changed = {n for n, d in luc64.items() if "bars_python" in d}
        self.assertEqual(len(changed), 5)
        with PLANTED:
            old = {n: s for n, s, _ in two_exits_compat.cases() if n in changed}
        for name, s, df in two_exits_compat.cases():
            if name not in changed:
                continue
            flags = delist_flags(panel.grid(panel.from_long(df, {})))
            for engine in (["python", "rust"] if weir.engine() == "rust" else ["python"]):
                with self.subTest(name=name, engine=engine):
                    a = quiet(old[name].backtest, df, engine=engine)
                    b = quiet(s.backtest, df, engine=engine)
                    x, y = (r.bars[list(s.output_names)].to_numpy() for r in (a, b))
                    diff = ~((x == y) | (np.isnan(x) & np.isnan(y)))
                    rows, cols = np.nonzero(diff)
                    self.assertGreater(len(rows), 0)
                    self.assertEqual({s.output_names[c] for c in cols}, {"on_close"})
                    self.assertTrue(flags[rows].all())
                    self.assertTrue((x[rows, cols] == 0.0).all() and (y[rows, cols] == 1.0).all())
                    self.assertTrue((b.bars["position"].to_numpy()[rows] == 0.0).all())
                    self.assertTrue(a.trades.equals(b.trades))

    def test_programs_without_a_second_exit_slot_are_unchanged(self):
        """Unchanged since main before LUC-54, but for LUC-64's deliberate changes (the overlay)."""
        import two_exits_compat
        before = compat_fixture()
        now = two_exits_compat.digests()
        self.assertEqual(sorted(now), sorted(before))
        for name, d in now.items():
            for key, want in before[name].items():  # bars_rust / trades_rust only where the engine is built
                if key in d or not key.endswith("_rust"):
                    with self.subTest(name=name, key=key):
                        self.assertEqual(d.get(key), want, f"{name}: `{key}` differs from main before LUC-54 (+ LUC-64)")
        self.assertGreater(sum("bars_python" in d for d in before.values()), 80)  # outputs, not only text


# --- planted bugs (design 0016, §6), each caught and then reverted ---------------------------
# In the Python reference engine, so every check here runs on it. Rust's are in engine/src/broker.rs.
def buggy_close(bug):
    """``engine_py.Broker._close`` with one of §6's bugs planted."""
    def _close(self, raw, reason, out):
        side = 1.0 if self.qty > 0.0 else -1.0
        if bug == "moc_skipped" and reason == CLOSE and self.exits == 1:
            return False
        px = self._fill_price(raw, -side * self.adv)
        if self.tick and math.isnan(px):
            return False
        gross = self._money_move(self.qty, px)
        if bug == "new_entry_comm" and reason == REVERSE:  # the new entry's commission, as if it filled first
            new_px = self._fill_price(raw, self.pend * self.adv)
            pnl = gross - self._comm(self._size(self.pend, new_px, math.nan), new_px)
        else:
            pnl = gross - self._comm(self.qty, px)
        if bug == "cash_order" and self.exits == 1:
            self.cash = self._before_entry + (pnl - self.entry_comm)
        else:
            self.cash = self.cash + pnl
        if reason == REVERSE:
            self._before_entry = self.cash
        if bug == "overwrite":
            slot = 5
        elif bug == "close_in_slot_2" and reason == CLOSE and self.n_out == 18:
            slot = 15
        else:
            slot = 5 if self.exits == 0 else 15
        out[slot], out[slot + 1], out[slot + 2] = px, reason, pnl - self.entry_comm
        self.exits += 1
        self.qty, self.avg, self.entry_comm = 0.0, math.nan, 0.0
        self.stop = self.target = math.nan
        self.pinned = False
        return True
    return _close


def slot2_before_entry(bars):
    """``trades_from_bars`` with a bar's second exit walked before its entry."""
    rows, cur = [], None
    e, x, x2 = (bars[c].to_numpy() for c in ("entry_price", "exit_price", "exit2_price"))
    for t in np.flatnonzero(~(np.isnan(e) & np.isnan(x))).tolist():
        why, why2 = bars["exit_reason"].iloc[t], bars["exit2_reason"].iloc[t]
        on_close = why == CLOSE
        if not math.isnan(x[t]) and not on_close and cur is not None:
            rows.append({**cur, "exit_bar": t, "exit_price": x[t], "reason": orders.EXIT_REASONS[why],
                         "pnl": bars["trade_pnl"].iloc[t]})
            cur = None
        if not math.isnan(x2[t]) and cur is not None:
            rows.append({**cur, "exit_bar": t, "exit_price": x2[t], "reason": orders.EXIT_REASONS[why2],
                         "pnl": bars["exit2_pnl"].iloc[t]})
            cur = None
        if not math.isnan(e[t]):
            q = bars["entry_qty"].iloc[t]
            cur = {"entry_bar": t, "side": 1 if q > 0 else -1, "qty": abs(q), "entry_price": e[t]}
        if not math.isnan(x[t]) and on_close and cur is not None:
            rows.append({**cur, "exit_bar": t, "exit_price": x[t], "reason": "close", "pnl": bars["trade_pnl"].iloc[t]})
            cur = None
    cols = ["entry_bar", "exit_bar", "side", "qty", "entry_price", "exit_price", "reason", "pnl"]
    types = {"entry_bar": np.int64, "exit_bar": np.int64, "side": np.int64, "reason": object}
    df = pd.DataFrame({c: np.array([r[c] for r in rows], dtype=types.get(c, float)) for c in cols})
    if not isinstance(bars.index, pd.RangeIndex):
        df.insert(1, "entry_time", bars.index[df["entry_bar"].to_numpy()])
        df.insert(3, "exit_time", bars.index[df["exit_bar"].to_numpy()])
    if not len(df):  # the type a table with trades has
        df["reason"] = df["reason"].astype(pd.DataFrame({"x": np.array(["x"], dtype=object)})["x"].dtype)
    return df, cur


def all_failures(n_single=12, n_panel=10) -> dict:
    """Every check on a fresh part of the corpus (nothing cached): {check: failures}."""
    out = {"invariants": [], "replay": [], "delisting": [], "sleeve alone": [], "hand": []}
    for seed in range(n_single):
        s, df = reversing_strategy(seed), single_data(seed)
        res = quiet(s.backtest, df, engine="python")
        out["invariants"] += invariant_failures(s, res)
        out["replay"] += replay_failures(s, df, live_steps(s, df), res)
    seed, done = 0, 0
    while done < n_panel:
        df = panel_data(seed)
        n = df.index.get_level_values(1).nunique()
        if n:
            s = reversing_strategy(seed, sleeves=n, capital=25_000.0 * n)
            res = quiet(s.backtest, df, engine="python")
            for name in res.instruments:
                out["invariants"] += invariant_failures(s, res[name])
            out["delisting"] += delisting_failures(s, df, res)
            done += 1
        seed += 1
    hand = Hand()
    hand.failureException = AssertionError
    try:
        hand.check("python")
    except AssertionError as e:
        out["hand"].append(str(e)[:200])
    return {k: v for k, v in out.items() if v}


class PlantedBugs(unittest.TestCase):
    def test_the_checks_pass_without_a_bug(self):
        self.assertEqual(all_failures(), {})

    def caught(self, patch, by):
        with patch:
            found = all_failures()
        self.assertTrue(found, "the bug went unnoticed")
        self.assertTrue(set(by) & set(found), f"caught only by {sorted(found)}")
        return found

    def test_the_second_exit_written_over_slot_1(self):
        self.caught(mock.patch.object(engine_py.Broker, "_close", buggy_close("overwrite")), {"invariants", "hand"})

    def test_the_market_on_close_skipped_after_a_reversal(self):
        self.caught(mock.patch.object(engine_py.Broker, "_close", buggy_close("moc_skipped")),
                    {"delisting", "replay"})

    def test_every_close_put_in_slot_2(self):
        self.caught(mock.patch.object(engine_py.Broker, "_close", buggy_close("close_in_slot_2")),
                    {"invariants", "replay"})

    def test_the_reversal_charged_the_new_entrys_commission(self):
        self.caught(mock.patch.object(engine_py.Broker, "_close", buggy_close("new_entry_comm")), {"replay", "hand"})

    def test_the_cash_updated_in_another_order(self):
        self.caught(mock.patch.object(engine_py.Broker, "_close", buggy_close("cash_order")), {"hand"})

    def test_slot_2_before_the_entry_in_the_trade_list(self):
        self.caught(mock.patch.object(orders, "trades_from_bars", slot2_before_entry), {"replay", "invariants"})


if __name__ == "__main__":
    unittest.main()
