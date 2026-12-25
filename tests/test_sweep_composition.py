"""Composition (design 0017, phase 3): walk-forward switching costs from
holdings, the best-vs-best random-entry control, and W0908.

* **Switching costs, known answers (§4.5, D11):** hand-built settings that
  enter once and hold (long, short, contracts with a point value, prices on a
  tick grid), picks forced window by window, and every switching cost
  computed here from the prices alone: the units traded at the boundary
  close, the commission at the fill price, the adverse move, one order or
  two for a reversal, over the switching account's equity.
* **No lookahead, and when the cost is charged:** truncating the data leaves
  every earlier out-of-sample return and switching cost unchanged, bit for
  bit (single instruments and panels); the cost lands on the first period of
  the new window only; the holdings a switch reads are the full run's at the
  boundary bar. Zero costs give the no-cost series bit for bit.
* **The control (D12, §4.6):** the sample (seeded; distinct settings only),
  the real best among the sample, each run's maximum recomputed here from
  independent draws, settings without entries skipped, workers and engines.
* **W0908**, and Rust == Python for everything a sweep runs here.
* **Planted bugs**, kept as tests with ``mock``.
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
from weir import WeirWarning  # noqa: E402
from weir.diagnostics import explain_error  # noqa: E402
from weir.research import random_entry_control, walk_forward  # noqa: E402

S = sys.modules["weir.sweep"]
HAS_RUST = weir.engine() == "rust"
ENGINES = ["python", "rust"] if HAS_RUST else ["python"]
HAS_FORK = "fork" in mp.get_all_start_methods()

CAPITAL = 10_000.0
RATE, UNIT, ORDER = 0.001, 0.01, 1.0  # F.HAND_COSTS as the broker reads them


def run(make, data, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        return weir.sweep(make, data, **kw)


def quiet(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return fn(*args, **kw)


# ----------------------------------------------------------------------------- the hand model
def adverse(s):
    return 0.5 if s.get("ticked") else 0.07


def hand_equity(s, close, b):
    """Setting ``s`` of ``F.hold_factory`` at bar ``b >= 1``: entered at bar 1's open (100.5) moved by the
    adverse move, so its equity is capital, less the entry's commission, plus the move since the fill."""
    side, n, pv = s.get("side", 1.0), s.get("n", 1.0), s.get("pv", 1.0)
    if side == 0.0:
        return CAPITAL, 0.0
    fill = 100.5 + side * adverse(s)
    comm = n * pv * fill * RATE + n * UNIT + ORDER
    return CAPITAL - comm + side * n * pv * (close[b] - fill), side * n


def hand_cost(old, new, close, b):
    """§4.5 by hand: the switching account is the old pick's (the new one's from cash); the new pick's units
    are scaled to that account's equity; the trade is costed with the new pick's costs (the old one's to
    cash), at bar ``b``'s close."""
    e_old, u_old = hand_equity(old, close, b) if old is not None else (math.nan, 0.0)
    e_new, u_new = hand_equity(new, close, b) if new is not None else (math.nan, 0.0)
    acct = e_old if old is not None else e_new
    pv_old = old.get("pv", 1.0) if old is not None else 1.0
    c = new if new is not None else old
    pv = c.get("pv", 1.0)
    x_old = u_old * pv_old
    x_new = u_new * new.get("pv", 1.0) * acct / e_new if new is not None else 0.0
    d = x_new - x_old
    if d == 0.0:
        return 0.0
    q = abs(d) / pv
    adv = adverse(c)
    fill = close[b] + math.copysign(adv, d)
    orders = 2 if x_old != 0.0 and x_new != 0.0 and (x_old > 0) != (x_new > 0) else 1
    money = q * pv * fill * RATE + q * UNIT + orders * ORDER + q * pv * adv
    return money / acct


def expected_cost(sw, results, old, new, label, data):
    """§4.5 from the full results (``sw.result(i)``), for panels and portfolios: per instrument, its units
    after the last bar before ``label`` and its close there (a portfolio's mark), the account's equity; the
    new pick's units scaled to the switching account's equity; the deployed pick's costs."""

    def held(row):
        if row not in results:
            results[row] = quiet(sw.result, row)
        res = results[row]
        e = res.equity[res.equity.index < label].dropna()
        e = e.iloc[-1] if len(e) else math.nan
        units, price = {}, {}
        is_pf = "units" in res.bars.columns
        for name in res.bars.index.get_level_values(1).unique():
            rows = res.bars.xs(name, level=1)
            rows = rows[rows.index < label]
            units[name] = (rows["units"] if is_pf else rows["position"]).iloc[-1] if len(rows) else 0.0
            if is_pf:
                px = rows["mark"].dropna()
            else:
                px = data.xs(name, level=1)["close"]
                px = px[px.index < label].dropna()
            price[name] = px.iloc[-1] if len(px) else math.nan
        if not e > 0:
            units = {n: 0.0 for n in units}
        prog = sw.program(row)
        return (e, units, price, prog.costs, getattr(getattr(prog, "size", None), "point_value", 1.0),
                2 if hasattr(prog, "with_entries") else 1)  # a reversal: a strategy's close and open, a portfolio's one fill

    o = held(old) if old is not None else None
    n = held(new) if new is not None else None
    acct = o[0] if o is not None else n[0]
    c, pv, reversal = (n if n is not None else o)[3:6]
    adv = c.slippage + c.half_spread
    names = set((o or n)[1]) | set((n or o)[1])
    money = 0.0
    for name in names:
        x_old = o[1].get(name, 0.0) * o[4] if o is not None else 0.0
        x_new = n[1].get(name, 0.0) * n[4] * acct / n[0] if n is not None else 0.0
        d = x_new - x_old
        if d == 0.0:
            continue
        px = (n if n is not None else o)[2][name]
        if math.isnan(px) and o is not None:
            px = o[2][name]
        q = abs(d) / pv
        orders = reversal if x_old != 0.0 and x_new != 0.0 and (x_old > 0) != (x_new > 0) else 1
        money += (q * pv * (px + math.copysign(adv, d)) * c.commission_pct / 100.0 + q * c.commission_per_unit
                  + orders * c.commission_per_order + q * pv * adv)
    return money / acct


class ForcedPicks:
    """A ``select=`` that picks by window: anchored windows of ``train + k * test`` training rows; the plan's
    last pick holds for the windows after it."""

    def __init__(self, plan, train, test):
        self.plan, self.train, self.test = plan, train, test

    def __call__(self, frame):
        return self.plan[min((len(frame) - self.train) // self.test, len(self.plan) - 1)]


# ----------------------------------------------------------------------------- switching costs
class SwitchCosts(unittest.TestCase):
    """Known answers: every cost computed by hand (§4.5)."""

    SETTINGS = [{"side": 1.0, "n": 2.0}, {"side": -1.0, "n": 1.0}, {"side": 1.0, "n": 3.0},
                {"side": 0.0, "n": 1.0}, {"side": -1.0, "n": 4.0}]
    PLAN = [0, 1, 1, None, 0, 2, 4, 3, 0]  # long 2, short 1, (same), cash, long 2, long 3, short 4, flat, long 2

    def check(self, settings, plan, data, train=5, test=5, engine=None):
        sw = run(F.hold_factory, data, settings=settings, workers=1, periods=365, freq="D", engine=engine)
        close = data["close"].to_numpy()
        for i, s in enumerate(settings):  # the hand model is the broker's
            if s.get("side", 1.0) != 0.0:
                eq = sw.result(i).equity.to_numpy()
                for b in (1, 7, len(close) - 1):
                    self.assertAlmostEqual(hand_equity(s, close, b)[0], eq[b], delta=1e-9)
        wf = sw.walk_forward(train=train, test=test, select=ForcedPicks(plan, train, test))
        self.assertEqual(wf["switch_cost_model"], "holdings")
        w = wf["windows"]
        R = sw.returns.dropna(how="all")
        oos = wf["returns"]
        prev = None
        for k, row in w.iterrows():
            pick = None if pd.isna(row["pick"]) else int(row["pick"])
            a = R.index.get_loc(row["test_start"])
            b = data.index.get_loc(row["test_start"]) - 1  # the boundary close: the bar before the window
            want = 0.0 if k == 0 or pick == prev else hand_cost(
                None if prev is None else settings[prev], None if pick is None else settings[pick], close, b)
            self.assertAlmostEqual(row["switch_cost"], want, delta=1e-14 + 1e-12 * abs(want), msg=f"window {k}")
            # charged on the first period of the window, compounded, and nowhere else
            raw = R.iloc[a:a + int(row["test_periods"])][pick].to_numpy() if pick is not None else \
                np.zeros(int(row["test_periods"]))
            got = oos.loc[row["test_start"]:row["test_end"]].to_numpy()
            self.assertEqual(got[0], (1.0 - row["switch_cost"]) * (1.0 + raw[0]) - 1.0)
            np.testing.assert_array_equal(got[1:], raw[1:])
            prev = pick
        return sw, wf

    def test_known_answers(self):
        sw, wf = self.check(self.SETTINGS, self.PLAN, F.hand_data())
        w = wf["windows"]
        self.assertTrue((w["switch_cost"] > 0).sum() >= 6)
        self.assertEqual(w.at[1, "switch_orders"], 2)  # long 2 -> short: a reversal, two orders
        self.assertEqual(w.at[5, "switch_orders"], 1)  # long 2 -> long 3: one order
        self.assertEqual(w.at[2, "switch_cost"], 0.0)  # the same pick: nothing traded

    def test_a_worked_switch(self):
        """Long 2 to short 1, written out. The first period is day 1 (day 0 has no return), so with five
        training periods window 1 starts on day 11 (12 January) and the boundary is day 10's close, 105. The short
        account is scaled to the long one's equity, and the sale crosses zero."""
        sw, wf = self.check(self.SETTINGS, [0, 1], F.hand_data(T=16))
        self.assertEqual(wf["windows"].at[1, "test_start"], pd.Timestamp("2024-01-12", tz="UTC"))
        e_long = CAPITAL - (2 * 100.57 * RATE + 2 * UNIT + ORDER) + 2 * (105.0 - 100.57)
        e_short = CAPITAL - (1 * 100.43 * RATE + UNIT + ORDER) - (105.0 - 100.43)
        q = e_long / e_short + 2.0
        want = (q * (105.0 - 0.07) * RATE + q * UNIT + 2 * ORDER + q * 0.07) / e_long
        self.assertAlmostEqual(wf["windows"].at[1, "switch_cost"], want, delta=1e-15)

    def test_point_value_and_ticks(self):
        settings = [{"side": 1.0, "n": 2.0, "pv": 5.0}, {"side": -1.0, "n": 1.0, "pv": 5.0},
                    {"side": 1.0, "n": 1.0, "pv": 20.0}]
        self.check(settings, [0, 1, 2, 0, None, 1], F.hand_data())
        ticked = [{"side": 1.0, "n": 2.0, "ticked": True}, {"side": -1.0, "n": 3.0, "ticked": True}]
        self.check(ticked, [0, 1, None, 1, 0], F.hand_data())

    def test_panels_and_portfolios(self):
        """Panel strategies and portfolios: every switching cost recomputed from the full results (each
        instrument's units after the boundary bar's close, its close or mark, the account's equity), on
        both engines; and Rust == Python, bit for bit."""
        cases = [(F.orders_factory, F.a_panel(3, n=5, T=200),
                  F.random_grid(11, 6, seed=list(range(6)), fast=[2, 4, 8], sleeves=[5], comm=[0.05, 0.3])),
                 (F.portfolio_factory, F.portfolio_panel(),
                  [{"kind": "top", "k": 1}, {"kind": "top", "k": 2}, {"kind": "z", "scale": 0.3, "long_only": False},
                   {"kind": "rank", "fee": 0.3, "long_only": False}, {"kind": "const", "scale": 0.2}])]
        for make, data, settings in cases:
            got = {}
            for engine in ENGINES:
                sw = run(make, data, settings=settings, workers=1, periods=24 * 365, freq="h", engine=engine)
                wf = sw.walk_forward(train=20, test=8)
                w = wf["windows"]
                results = {}
                prev = None
                for k, row in w.iterrows():
                    pick = None if pd.isna(row["pick"]) else int(row["pick"])
                    want = 0.0 if k == 0 or pick == prev else expected_cost(
                        sw, results, prev, pick, row["test_start"], data)
                    self.assertAlmostEqual(row["switch_cost"], want, delta=1e-15 + 1e-12 * abs(want),
                                           msg=f"{make.__name__}, window {k}")
                    prev = pick
                self.assertGreater((w["switch_cost"] > 0).sum(), 1, make.__name__)
                got[engine] = wf
            if len(got) == 2:
                pd.testing.assert_series_equal(got["python"]["returns"], got["rust"]["returns"], check_exact=True)
                pd.testing.assert_frame_equal(got["python"]["windows"], got["rust"]["windows"], check_exact=True)

    def test_portfolio_reversal_is_one_order(self):
        """A portfolio switching an instrument from long to short pays one per-order commission for it (its
        broker fills each instrument once per row), not two as a strategy's reversal does. Written out here
        from the results: the units, marks and equity at the boundary, the deployed portfolio's costs."""
        data = F.portfolio_panel()
        settings = [{"kind": "const", "scale": 0.3, "long_only": False, "per_order": 5.0, "fee": 0.0},
                    {"kind": "const", "scale": -0.3, "long_only": False, "per_order": 5.0, "fee": 0.0}]
        for engine in ENGINES:
            sw = run(F.portfolio_factory, data, settings=settings, workers=1, periods=24 * 365, freq="h",
                     engine=engine)
            wf = sw.walk_forward(train=40, test=20, select=ForcedPicks([0, 1], 40, 20))
            row = wf["windows"].iloc[1]
            label = row["test_start"]
            held = []
            for i in (0, 1):
                res = quiet(sw.result, i)
                e = res.equity[res.equity.index < label].dropna().iloc[-1]
                units, marks = {}, {}
                for name in res.bars.index.get_level_values(1).unique():
                    b = res.bars.xs(name, level=1)
                    b = b[b.index < label]
                    units[name] = b["units"].iloc[-1] if len(b) else 0.0
                    m = b["mark"].dropna()
                    marks[name] = m.iloc[-1] if len(m) else math.nan
                held.append((e, units, marks))
            (e_old, u_old, _), (e_new, u_new, marks) = held
            flips = [n for n in u_old if u_old[n] > 0 and u_new[n] * e_old / e_new < 0]
            self.assertGreater(len(flips), 1)  # instruments that go from long to short
            changed = [n for n in u_old if u_new[n] * e_old / e_new != u_old[n]]
            want = 5.0 * len(changed) / e_old  # no rate, no adverse move: the per-order commissions alone
            self.assertAlmostEqual(row["switch_cost"], want, delta=1e-15)
            self.assertEqual(row["switch_orders"], len(changed))

    def test_ruined_accounts_hold_nothing(self):
        """A setting whose account is ruined (equity at or below zero, LUC-69) holds nothing at a switch: from
        it, the switch only buys the new pick's units on the new account; to it, the old pick's units are
        sold. Its broker still reports a position, which must not be traded."""
        data = F.hand_data()
        settings = [{"side": 1.0, "n": 2.0}, {"side": -1.0, "n": 20.0, "capital": 150.0}]
        sw = run(F.hold_factory, data, settings=settings, workers=1, periods=365, freq="D")
        close = data["close"].to_numpy()
        eq = sw.result(1).equity.to_numpy()
        self.assertLessEqual(eq[25], 0.0)  # short 20 from 100.43 on 150: ruined by day 25
        self.assertEqual(sw.result(1).bars["position"].iloc[25], -20.0)  # and still holding, per its broker
        wf = sw.walk_forward(train=25, test=10, select=ForcedPicks([1, 0, 1], 25, 10))
        w = wf["windows"]
        b1 = data.index.get_loc(w.at[1, "test_start"]) - 1  # ruined short -> long 2: buy 2 on the long's account
        e_long, _ = hand_equity(settings[0], close, b1)
        want = (2 * (close[b1] + 0.07) * RATE + 2 * UNIT + ORDER + 2 * 0.07) / e_long
        self.assertAlmostEqual(w.at[1, "switch_cost"], want, delta=1e-15)
        b2 = data.index.get_loc(w.at[2, "test_start"]) - 1  # long 2 -> ruined short: sell the 2
        e_long, _ = hand_equity(settings[0], close, b2)
        want = (2 * (close[b2] - 0.07) * RATE + 2 * UNIT + ORDER + 2 * 0.07) / e_long
        self.assertAlmostEqual(w.at[2, "switch_cost"], want, delta=1e-15)

    def test_engines_agree(self):
        if not HAS_RUST:
            self.skipTest("the Rust engine is not built")
        a = self.check(self.SETTINGS, self.PLAN, F.hand_data(), engine="python")[1]
        b = self.check(self.SETTINGS, self.PLAN, F.hand_data(), engine="rust")[1]
        pd.testing.assert_series_equal(a["returns"], b["returns"], check_exact=True)
        pd.testing.assert_frame_equal(a["windows"], b["windows"], check_exact=True)

    def test_given_costs_and_models(self):
        sw = run(F.hold_factory, F.hand_data(), settings=self.SETTINGS, workers=1, periods=365, freq="D")
        sel = ForcedPicks(self.PLAN, 5, 5)
        free = sw.walk_forward(train=5, test=5, select=sel, switch_cost=None)
        self.assertEqual(free["switch_cost_model"], "none")
        self.assertTrue((free["windows"]["switch_cost"] == 0).all())
        flat = sw.walk_forward(train=5, test=5, select=sel, switch_cost=0.01)
        self.assertEqual(flat["switch_cost_model"], "given")
        plain = walk_forward(sw.returns, train=5, test=5, select=sel, switch_cost=0.01, periods=365)
        self.assertEqual(plain["switch_cost_model"], "given")
        pd.testing.assert_series_equal(flat["returns"], plain["returns"], check_exact=True)
        with self.assertRaises(ValueError):
            walk_forward(sw.returns, train=5, test=5, switch_cost="holdings")
        with self.assertRaises(ValueError):
            sw.walk_forward(train=5, test=5, switch_cost="turnover")

    def test_zero_costs_cost_nothing(self):
        """A strategy without costs switches for free: the series is the no-cost one, bit for bit, though
        units change hands."""
        no_slip = run(F.hold_factory, F.hand_data(), settings=[{"side": 1.0, "n": 2.0}, {"side": -1.0}],
                      workers=1, periods=365, freq="D")
        with mock.patch.object(S, "_cost_spec", lambda prog: {"pv": 1.0, "adv": 0.0, "rate": 0.0, "unit": 0.0,
                                                             "order": 0.0, "tick": None, "reversal_orders": 2,
                                                             "fsum": 0.0}):
            zero = no_slip.walk_forward(train=5, test=5, select=ForcedPicks([0, 1, 0, 1], 5, 5))
        base = no_slip.walk_forward(train=5, test=5, select=ForcedPicks([0, 1, 0, 1], 5, 5), switch_cost=None)
        pd.testing.assert_series_equal(zero["returns"], base["returns"], check_exact=True)
        self.assertGreater(zero["windows"]["switch_traded"].sum(), 0.0)
        self.assertEqual(zero["switch_cost_model"], "holdings")

    def test_signals_have_no_holdings(self):
        p = F.a_panel(3, n=5, T=200)
        score = F.NextReturnScore(p["close"])
        sw = run(F.momentum_signal, p, grid={"n": [2, 3, 5, 8]}, score=score, workers=1, periods=24 * 365, freq="h")
        wf = sw.walk_forward(train=60, test=30)
        self.assertEqual(wf["switch_cost_model"], "none")
        with self.assertRaises(ValueError):
            sw.walk_forward(train=60, test=30, switch_cost="holdings")

    def test_report(self):
        sw = run(F.hold_factory, F.hand_data(), settings=self.SETTINGS, workers=1, periods=365, freq="D")
        rep = quiet(sw.report, train=10, test=10, draws=200)
        self.assertEqual(rep["walk_forward_switch_cost"], "holdings")
        wf = sw.walk_forward(train=10, test=10)
        self.assertEqual(rep["walk_forward_switch_costs"], float(wf["windows"]["switch_cost"].sum()))
        self.assertEqual(rep["walk_forward_sharpe"], wf["stats"]["sharpe"])
        self.assertEqual(quiet(sw.report, train=10, test=10, draws=200, switch_cost=None)["walk_forward_switch_cost"],
                         "none")


# ----------------------------------------------------------------------------- no lookahead
def perturbed(data, cut, seed=0):
    """``data`` with every price from ``cut`` on moved by a random walk (open, high, low and close of a row by
    one factor), every row kept: what happens after ``cut`` changes, the instruments' listings don't."""
    t = data.index.get_level_values(0) if isinstance(data.index, pd.MultiIndex) else data.index
    times = pd.Index(t.unique()).sort_values()
    after = times[times >= cut]
    walk = pd.Series(np.exp(np.cumsum(np.random.default_rng(seed).normal(0.0, 0.02, len(after)))), index=after)
    f = walk.reindex(t).fillna(1.0).to_numpy()
    out = data.copy()
    for c in ("open", "high", "low", "close"):
        out[c] = out[c] * f
    return out


def _truncated_equal(case, make, full, changed, settings, train, test, freq, periods, engine=None, cut=None):
    a = run(make, full, settings=settings, workers=1, periods=periods, freq=freq, engine=engine)
    b = run(make, changed, settings=settings, workers=1, periods=periods, freq=freq, engine=engine)
    wa, wb = a.walk_forward(train=train, test=test), b.walk_forward(train=train, test=test)
    # compare what lies before the change: a truncated series' last period may be partial
    last = b.returns.index[-1] if cut is None else cut
    ra, rb = wa["returns"], wb["returns"]
    ra, rb = ra[ra.index < last], rb[rb.index < last]
    case.assertGreater(len(rb), 0)
    pd.testing.assert_series_equal(ra, rb, check_exact=True)
    ca = wa["windows"][wa["windows"]["test_start"] < last][["pick", "switch_cost", "switch_traded"]]
    cb = wb["windows"][wb["windows"]["test_start"] < last][["pick", "switch_cost", "switch_traded"]]
    pd.testing.assert_frame_equal(ca.reset_index(drop=True), cb.reset_index(drop=True), check_exact=True)
    return int((cb["switch_cost"] > 0).sum())  # the switches the comparison covered


class NoLookahead(unittest.TestCase):
    """A selection at a boundary reads only the periods before it, and a switching cost only the holdings
    at the boundary close: truncating the data after it, or changing its prices, changes neither."""

    def test_single_instrument(self):
        df = F.single(T=700, seed=3)
        settings = F.random_grid(2, 12, seed=list(range(8)), fast=[2, 3, 5, 8], slow=[10, 20], comm=[0.05, 0.2])
        for engine in ENGINES:
            switches = 0
            for m in (450, 523, 611):
                with self.subTest(engine=engine, cut=m):
                    switches += _truncated_equal(self, F.orders_factory, df, df.iloc[:m], settings, 12, 4, "h",
                                                 24 * 365, engine=engine)
                    switches += _truncated_equal(self, F.orders_factory, df, perturbed(df, df.index[m]), settings,
                                                 12, 4, "h", 24 * 365, engine=engine, cut=df.index[m])
            self.assertGreater(switches, 3)  # the comparisons covered real switches

    def test_panel(self):
        p = F.a_panel(3, n=5, T=200)
        times = p.index.get_level_values(0).unique()
        settings = F.random_grid(5, 8, seed=list(range(6)), fast=[2, 4, 8], sleeves=[5])
        for engine in ENGINES:
            switches = 0
            for m in (100, 140, 171):  # truncating a panel would delist an instrument with a later gap: perturb
                with self.subTest(engine=engine, cut=m):
                    switches += _truncated_equal(self, F.orders_factory, p, perturbed(p, times[m]), settings, 40,
                                                 15, "h", 24 * 365, engine=engine, cut=times[m])
            self.assertGreater(switches, 0)

    def test_holdings_are_the_full_runs(self):
        """The holdings a switch reads equal the full ``Result``'s at the boundary bar: the position after
        that bar's close, the account's equity, and the close (single instrument and panel; both engines)."""
        df = F.single(T=500, seed=6)
        p = F.a_panel(3, n=5, T=200)
        for engine in ENGINES:
            sw = run(F.orders_factory, df, grid={"seed": [0, 1, 4], "fast": [3, 6]}, workers=1, periods=24 * 365,
                     freq="h", engine=engine)
            for row in range(len(sw)):
                h = S._Holdings(sw, row)
                bars = sw.result(row).bars
                for label in sw.returns.index[[2, 17, 60, -1]]:
                    b = int(np.searchsorted(df.index, label)) - 1
                    e, u, px = h.at(label)
                    self.assertEqual(u[0], bars["position"].iloc[b])
                    eq = bars["equity"].iloc[:b + 1].dropna()
                    self.assertEqual(e, eq.iloc[-1])
                    self.assertEqual(px[0], df["close"].iloc[:b + 1].dropna().iloc[-1])
            psw = run(F.orders_factory, p, grid={"seed": [0, 2], "sleeves": [5]}, workers=1, periods=24 * 365, freq="h",
                      engine=engine)
            for row in range(len(psw)):
                h = S._Holdings(psw, row)
                res = psw.result(row)
                for label in psw.returns.index[[3, 50, 120]]:
                    e, u, px = h.at(label)
                    self.assertEqual(e, res.equity[res.equity.index < label].dropna().iloc[-1])
                    for lane, name in enumerate(res.instruments):
                        rows = res.bars.xs(name, level=1)
                        before = rows[rows.index < label]
                        self.assertEqual(u[lane], before["position"].iloc[-1] if len(before) else 0.0)
                        mine = p.xs(name, level=1)["close"]
                        mine = mine[mine.index < label].dropna()
                        if len(mine):
                            self.assertEqual(px[lane], mine.iloc[-1])
                        else:
                            self.assertTrue(math.isnan(px[lane]))


# ----------------------------------------------------------------------------- the control
def shift_u(seed, j):
    """§17.3: run j's draw, from (seed, j) alone."""
    return int(np.random.default_rng([seed, j]).integers(2 ** 62))


def shifted_entries(res, start, u):
    """§17.3 recomputed here, bar by bar: per instrument, each fill's entry on the bar whose decision it
    executes (walking back from the fill to the first bar with prices, i.e. a finite equity), with the side of
    the quantity filled; with ``u``, moved within the room (the instrument's bars from ``start`` that have prices,
    but for the last of them, R in all) by 1 + (u mod (R - 1)) places, wrapping round; a bar before ``start``
    counts back from the room's first. Written in time order."""
    entry = np.zeros(len(res.bars))
    filled = ~np.isnan(res.bars["entry_price"].to_numpy())
    qty = res.bars["entry_qty"].to_numpy()
    equity = res.bars["equity"].to_numpy()
    lanes = [res._rows[n] for n in res.instruments] if hasattr(res, "instruments") else [np.arange(len(res.bars))]
    for rows in lanes:
        ok = [b for b in range(len(rows)) if not math.isnan(equity[rows[b]])]
        room = [b for b in ok if b >= start][:-1]
        R = len(room)
        for b in range(1, len(rows)):
            if not filled[rows[b]]:
                continue
            bar = b - 1
            while math.isnan(equity[rows[bar]]):
                bar -= 1
            if u is not None:
                place = ok.index(bar) - ok.index(room[0])
                bar = room[(place % R + 1 + u % (R - 1)) % R]
            entry[rows[bar]] = np.sign(qty[rows[b]])
    return entry


def independent_runs(sw, rows, runs, seed, start=0):
    """§17 recomputed here: for each sampled row with entries, the Sharpe of its unshifted rerun, and in each
    run j its real entries shifted by run j's draw; each run's maximum over the rows. Returns (maxima, number of
    rows with entries, {row: rerun Sharpe})."""
    per, own = [], {}
    for row in rows:
        prog, extra = S._build(sw._make, sw.settings[row])
        res = quiet(prog.backtest, sw._data, engine=sw._engine, **{**sw._cols, **extra})
        if not np.isfinite(res.bars["entry_price"].to_numpy()).any():
            continue
        probe = prog.with_entries()

        def sharpe(entry):
            col = pd.Series(entry, index=res.bars.index) if hasattr(res, "instruments") else entry
            if sw._data is None:  # a wide panel: the entries as a wide frame too
                col = col.unstack(level=1).sort_index()
            r = quiet(probe.backtest, sw._data, engine=sw._engine, **{**sw._cols, **extra, probe.ENTRY_INPUT: col})
            return r.stats(periods=sw.periods, freq=sw.freq)["sharpe"]

        own[row] = sharpe(shifted_entries(res, start, None))
        per.append([sharpe(shifted_entries(res, start, shift_u(seed, j))) for j in range(runs)])
    return np.nanmax(np.array(per), axis=0), len(per), own


FORK_LOOP = """
import faulthandler, os, signal, sys, time, warnings, multiprocessing as mp
faulthandler.register(signal.SIGUSR1)  # the workers inherit it: the test asks for every stack on a timeout
began = time.monotonic()
def progress(what):
    print(f"{{time.monotonic() - began:.1f}} s: {{what}}", file=sys.stderr, flush=True)
sys.path[:0] = [os.path.join({root!r}, "python"), os.path.join({root!r}, "tests")]
warnings.simplefilter("ignore")
import weir, sweep_factories as F
sw = weir.sweep(F.orders_factory, F.single(T=300, seed=8), grid={{"seed": [0, 1, 2, 3, 4, 5]}}, workers=1,
                periods=24 * 365, freq="h")
controls = sweeps = 0
progress("imported")
for i in range(200):
    if i % 20 == 0:
        progress(f"{{i}} controls")
    try:
        sw.random_entry_control(runs=2, sample=None, start=10_000, workers=2, start_method="fork")
    except ValueError:
        controls += 1
for i in range(20):
    if i % 5 == 0:
        progress(f"{{i}} sweeps")
    try:  # the last setting's factory raises once the pool is running: the sweep's own failure path
        weir.sweep(F.failing_factory, F.single(T=300, seed=8), grid={{"fast": [2, 3, 4, 5, 6, 7, 8, 9, 10, -1]}},
                   workers=2, start_method="fork", chunk=1, errors="raise", periods=24 * 365, freq="h")
    except ValueError:
        sweeps += 1
progress("the working ones")
c = sw.random_entry_control(runs=2, sample=None, workers=2, start_method="fork")
ok = weir.sweep(F.orders_factory, F.single(T=300, seed=8), grid={{"seed": [0, 1, 2, 3]}}, workers=2,
                start_method="fork", periods=24 * 365, freq="h")
assert len(c["runs"]) == 2 and len(ok) == 4
print("ok", controls, sweeps, flush=True)
"""


def group_of(leader):
    """The processes in ``leader``'s process group, the leader first (only the leader where there is no /proc)."""
    pids = [leader]
    for name in os.listdir("/proc") if os.path.isdir("/proc") else ():
        try:
            if name.isdigit() and int(name) != leader and os.getpgid(int(name)) == leader:
                pids.append(int(name))
        except (ProcessLookupError, PermissionError):  # it ended, or isn't ours
            pass
    return pids


def run_or_dump(code, seconds):
    """Run a script in a process group of its own: (return code, stdout, stderr). If it takes longer than
    ``seconds``: (None, stdout, stderr), after SIGUSR1 to the script and its forked workers, which must have
    registered faulthandler on it, so that stderr ends with their stacks. The group is then killed."""
    import signal
    import subprocess
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         start_new_session=True)
    try:
        try:
            out, err = p.communicate(timeout=seconds)
            return p.returncode, out, err
        except subprocess.TimeoutExpired:
            pass
        for pid in group_of(p.pid):  # one at a time: they share stderr, and would write over each other
            try:
                os.kill(pid, signal.SIGUSR1)
                p.communicate(timeout=2)  # time to write its stacks; the script is still stuck
            except (subprocess.TimeoutExpired, ProcessLookupError):
                pass
        os.killpg(p.pid, signal.SIGKILL)
        return (None, *p.communicate())
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):  # nothing left (macOS says so with EPERM)
            pass
        p.wait()


class watch_pools:
    """Records each process pool the sweep module starts: its workers and its management thread."""

    def __enter__(self):
        self.pools = []
        pools = self.pools
        real = S.ProcessPoolExecutor

        class Watched(real):
            def submit(self, *a, **k):
                f = super().submit(*a, **k)
                if not any(p[0] is self for p in pools):
                    pools.append([self, [], None])
                entry = next(p for p in pools if p[0] is self)
                entry[1] = list(dict.fromkeys(entry[1] + list((self._processes or {}).values())))
                entry[2] = self._executor_manager_thread or entry[2]
                return f

        self.patch = mock.patch.object(S, "ProcessPoolExecutor", Watched)
        self.patch.start()
        self.view = []
        return self.view

    def __exit__(self, *exc):
        self.patch.stop()
        self.view.extend((workers, thread) for _, workers, thread in self.pools)
        return False


class Control(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = F.single(T=500, seed=8)
        settings = F.random_grid(7, 14, seed=list(range(10)), fast=[2, 3, 5, 8], slow=[10, 20, 30])
        settings += [dict(settings[0]), dict(settings[3])]  # repeated programs: never sampled
        cls.sws = {engine: run(F.orders_factory, cls.df, settings=settings, workers=1, periods=24 * 365, freq="h",
                               engine=engine) for engine in ENGINES}
        cls.sw = cls.sws[ENGINES[0]]

    def distinct(self):
        t = self.sw.table
        return [i for i in range(len(t)) if pd.isna(t.at[i, "same_as"]) and t.at[i, "error"] is None]

    def test_sample(self):
        sw = self.sw
        distinct = self.distinct()
        self.assertLess(len(distinct), len(sw))
        c = quiet(sw.random_entry_control, runs=2, sample=5, seed=4, workers=1)
        self.assertEqual(c["sample"], sorted(np.random.default_rng(4).choice(distinct, size=5, replace=False)))
        self.assertTrue(set(c["sample"]) <= set(distinct))
        again = quiet(sw.random_entry_control, runs=2, sample=5, seed=4, workers=1)
        self.assertEqual(c["sample"], again["sample"])
        np.testing.assert_array_equal(c["runs"], again["runs"])
        self.assertEqual(quiet(sw.random_entry_control, runs=1, sample=None, workers=1)["sample"], distinct)
        self.assertEqual(quiet(sw.random_entry_control, runs=1, sample=10_000, workers=1)["sample"], distinct)

    def test_best_vs_best(self):
        """Each run's statistic is the maximum over the sampled settings of their own random runs, recomputed
        here; the real best is the best among the same sample, not of the whole sweep."""
        runs = {}
        for engine, sw in self.sws.items():
            for seed in (0, 3):
                with self.subTest(engine=engine, seed=seed):
                    runs[engine, seed] = self.check_best_vs_best(sw, seed)
        for seed in (0, 3):
            if HAS_RUST:  # Rust == Python, bit for bit
                np.testing.assert_array_equal(runs["python", seed], runs["rust", seed])
        sw = self.sw
        everyone = quiet(sw.random_entry_control, runs=1, sample=None, workers=1)
        overall = everyone["best"]
        outside = next(s for s in range(20) if overall not in
                       quiet(sw.random_entry_control, runs=1, sample=3, seed=s, workers=1)["sample"])
        c = quiet(sw.random_entry_control, runs=1, sample=3, seed=outside, workers=1)
        self.assertNotEqual(c["best"], overall)

    def check_best_vs_best(self, sw, seed):
        c = quiet(sw.random_entry_control, runs=4, sample=4, seed=seed, workers=1)
        want, k, own = independent_runs(sw, c["sample"], 4, seed)
        np.testing.assert_array_equal(c["runs"], want)
        self.assertEqual(c["with_entries"], k)
        self.assertEqual(c["backtests"], 5 * k)  # each run, and the unshifted rerun
        reruns = pd.Series(own)
        self.assertEqual(c["best"], int(reruns.idxmax()))  # the best unshifted rerun, among the sample
        self.assertEqual(c["sharpe"], reruns[c["best"]])
        self.assertEqual(c["table_sharpe"], float(sw.table.at[c["best"], "sharpe"]))
        self.assertEqual(c["percentile"], float((c["runs"] < c["sharpe"]).mean() * 100))
        return c["runs"]

    def test_threads_leave_warnings_alone(self):
        """``warnings.catch_warnings`` is process-wide: threads must not enter it. After a threaded control the
        filters are unchanged and a warning still reaches a fresh ``catch_warnings`` and the default display."""
        before = list(warnings.filters)
        show = warnings.showwarning
        impl = getattr(warnings, "_showwarnmsg_impl", None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", WeirWarning)
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            inner = list(warnings.filters)
            self.sw.random_entry_control(runs=3, sample=None, workers="threads:8")
            self.assertEqual(warnings.filters, inner)
        self.assertEqual(warnings.filters, before)
        self.assertIs(warnings.showwarning, show)
        self.assertIs(getattr(warnings, "_showwarnmsg_impl", None), impl)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            warnings.warn("W0999: still shown", WeirWarning)
        self.assertEqual([str(w.message) for w in caught], ["W0999: still shown"])
        shown = []
        with warnings.catch_warnings():  # the display path: what a script without pytest prints
            warnings.simplefilter("always")
            warnings.showwarning = lambda message, *a, **k: shown.append(str(message))
            warnings.warn("W0999: shown", WeirWarning)
        self.assertEqual(shown, ["W0999: shown"])

    def test_a_failure_stops_the_workers(self):
        """A failing setting raises, and the pool's own workers and its management thread are gone when the
        call returns (not merely "soon": a thread left running can deadlock the next fork)."""
        modes = [dict(workers=1), dict(workers="threads:2")]
        if HAS_FORK:
            modes.append(dict(workers=2, start_method="fork"))
        for kw in modes:
            with self.subTest(**kw):
                import threading
                threads = set(threading.enumerate())
                with watch_pools() as pools, self.assertRaisesRegex(ValueError, "room"):
                    quiet(self.sw.random_entry_control, runs=50, sample=None, start=10_000, **kw)
                self.assertEqual(set(threading.enumerate()) - threads, set())  # no worker thread left running
                for workers, thread in pools:  # recorded when the call returned
                    self.assertTrue(workers)
                    for w in workers:
                        self.assertFalse(w.is_alive())
                        self.assertIsNotNone(w.exitcode)
                    self.assertFalse(thread is not None and thread.is_alive())
                self.assertEqual(len(pools), 1 if "start_method" in kw else 0)
        if HAS_FORK:  # the sweep's own failure path (phase 2's dispatcher): the last setting's factory raises
            with watch_pools() as pools, self.assertRaises(ValueError):
                run(F.failing_factory, self.df, grid={"fast": [2, 3, 4, 5, 6, 7, 8, 9, 10, -1]}, workers=2,
                    start_method="fork", chunk=1, errors="raise", periods=24 * 365, freq="h")
            self.assertEqual(len(pools), 1)
            for workers, thread in pools:
                self.assertFalse(any(w.is_alive() for w in workers))
                self.assertFalse(thread is not None and thread.is_alive())

    @unittest.skipUnless(HAS_FORK, "needs fork")
    def test_a_failure_doesnt_wait_for_slow_tasks(self):
        """Processes: the first sampled setting fails while another, which takes a minute, is running. The call
        raises without waiting for it: no slow setting finished, and every worker was ended by the first signal (one
        that had to be killed was waited for). It doesn't time the call, which a busy computer makes slower."""
        import signal
        import time
        first = self.distinct()[0]
        real = S._control_runs
        running, finished = mp.get_context("fork").Event(), mp.get_context("fork").Value("i", 0, lock=False)

        def runs(token, row, *a):  # inherited by the forked workers
            if row == first:
                if not running.wait(50):
                    raise RuntimeError("no slow setting began")
                raise ValueError("planted failure")
            running.set()
            time.sleep(60)
            finished.value = 1
            return real(token, row, *a)

        with mock.patch.object(S, "_control_runs", runs), watch_pools() as pools:
            with self.assertRaisesRegex(ValueError, "planted"):
                quiet(self.sw.random_entry_control, runs=1, sample=6, seed=0, workers=2, start_method="fork")
        self.assertIn(first, sorted(np.random.default_rng(0).choice(self.distinct(), 6, replace=False)))
        self.assertEqual(finished.value, 0)
        self.assertEqual(len(pools), 1)
        for workers, thread in pools:
            self.assertEqual([w.exitcode for w in workers], [-signal.SIGTERM] * 2)
            self.assertFalse(thread is not None and thread.is_alive())

    @unittest.skipUnless(HAS_FORK, "needs fork")
    def test_forks_after_failures(self):
        """Regression: a pool stopped after a failure must leave no thread that the next fork copies with a
        lock held. 200 failing forked controls and 20 failing forked sweeps, then working ones, in a fresh
        process with a time limit, so a deadlock fails the test instead of stalling the suite. (About 5 s.
        With the management thread left running, 3 of 5 such loops hung; the deterministic check is
        test_a_failure_stops_the_workers.)"""
        code = FORK_LOOP.format(root=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        returncode, out, err = run_or_dump(code, 180)
        if returncode is None:
            self.fail("a forked control or sweep after failed ones hung (more than 180 s). How far it got (steady "
                      f"progress means a slow machine), then the stacks of the script and its workers:\n{err}")
        self.assertEqual(returncode, 0, err[-2000:])
        self.assertIn("ok 200 20", out)

    @unittest.skipUnless(HAS_FORK, "needs fork")
    def test_a_stuck_script_shows_its_stacks(self):
        """run_or_dump: a script that hangs with a forked child gives its output so far and both stacks."""
        code = ("import faulthandler, os, signal, sys, time\nfaulthandler.register(signal.SIGUSR1)\n"
                "def stuck_child(): time.sleep(600)\ndef stuck_parent(): time.sleep(600)\n"
                "pid = os.fork()\nif pid == 0: stuck_child()\nprint('began', file=sys.stderr, flush=True)\nstuck_parent()")
        returncode, _, err = run_or_dump(code, 10)
        self.assertIsNone(returncode)
        for text in ("began", "in stuck_parent") + (("in stuck_child",) if os.path.isdir("/proc") else ()):
            self.assertIn(text, err)

    @unittest.skipUnless(HAS_FORK, "needs fork")
    def test_a_failure_while_a_result_is_being_sent(self):
        """A worker ended halfway through sending its result leaves a partial message in the pipe. The management
        thread must not wait for the rest: it stayed (the call took 30 s), and the program never exited. Here
        every worker stops halfway through its first result, and only then does the failure come."""
        import multiprocessing as mp
        import threading
        import time
        from multiprocessing import connection
        half_sent = mp.get_context("fork").Event()

        def send_half(self, buf, write=None):
            os.write(self.fileno(), bytes(buf)[:len(buf) // 2])
            half_sent.set()
            time.sleep(600)

        init_worker = S._init_worker

        def init(*a):  # inherited by the forked workers
            connection.Connection._send = send_half
            init_worker(*a)

        def factory(fast):
            if fast < 0:  # called here, in the parent, once the pool is running
                self.assertTrue(half_sent.wait(60))
                raise ValueError("planted failure")
            return F.orders_factory(1, fast=fast)

        threads = set(threading.enumerate())
        with mock.patch.object(S, "_init_worker", init), watch_pools() as pools:
            t0 = time.perf_counter()
            with self.assertRaisesRegex(ValueError, "planted"):
                run(factory, self.df, grid={"fast": [2, 3, 4, 5, 6, 7, 8, 9, 10, -1]}, workers=2, start_method="fork",
                    chunk=1, errors="raise", periods=24 * 365, freq="h")
            elapsed = time.perf_counter() - t0
        self.assertEqual(len(pools), 1)
        self.assertFalse(any(w.is_alive() for workers, _ in pools for w in workers))
        self.assertEqual(set(threading.enumerate()) - threads, set())
        self.assertLess(elapsed, 25.0)  # it was 30 s, the time the call waited for the thread

    @unittest.skipUnless(HAS_FORK, "needs fork")
    def test_a_worker_that_ignores_sigterm_is_killed(self):
        """A forked worker inherits the program's SIGTERM handler, so ``terminate`` may not end it."""
        import signal
        import threading
        import time
        first = self.distinct()[0]

        def runs(token, row, *a):
            if row == first:
                time.sleep(0.5)  # the other worker has a task by now
                raise ValueError("planted failure")
            time.sleep(600)

        threads = set(threading.enumerate())
        before = signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            with mock.patch.object(S, "_control_runs", runs), mock.patch.object(S, "_STOP_SECONDS", 0.5), \
                    watch_pools() as pools, self.assertRaisesRegex(ValueError, "planted"):
                quiet(self.sw.random_entry_control, runs=1, sample=None, workers=2, start_method="fork")
        finally:
            signal.signal(signal.SIGTERM, before)
        self.assertEqual(len(pools), 1)
        self.assertFalse(any(w.is_alive() for workers, _ in pools for w in workers))
        self.assertEqual(set(threading.enumerate()) - threads, set())

    def test_a_failure_cancels_queued_tasks(self):
        """On one thread, the first sampled setting fails: the tasks still queued never start (at most the one
        the thread had already taken)."""
        import time
        started = []
        real = S._control_runs

        def runs(token, row, *a):
            started.append(row)
            if len(started) == 1:
                raise ValueError("planted failure")
            time.sleep(0.3)
            return real(token, row, *a)

        import threading
        threads = set(threading.enumerate())
        with mock.patch.object(S, "_control_runs", runs):
            with self.assertRaisesRegex(ValueError, "planted"):
                quiet(self.sw.random_entry_control, runs=1, sample=None, workers="threads:1")
        self.assertLessEqual(len(started), 2)
        self.assertEqual(set(threading.enumerate()) - threads, set())  # the running task was waited for
        self.assertGreater(len(self.distinct()), 4)

    def test_workers_dont_matter(self):
        base = quiet(self.sw.random_entry_control, runs=3, sample=6, seed=1, workers=1)
        modes = [dict(workers="threads:3")]
        if HAS_FORK:
            modes.append(dict(workers=2, start_method="fork"))
        modes.append(dict(workers=2, start_method="spawn"))
        for kw in modes:
            with self.subTest(**kw):
                got = quiet(self.sw.random_entry_control, runs=3, sample=6, seed=1, **kw)
                np.testing.assert_array_equal(got["runs"], base["runs"])
                for key in ("percentile", "sharpe", "table_sharpe", "best", "backtests"):
                    self.assertEqual(got[key], base[key])

    def test_settings_without_entries(self):
        settings = [{"side": 1.0, "n": 2.0}, {"side": 0.0}, {"side": -1.0}, {"side": 1.0, "n": 5.0}]
        sw = run(F.hold_factory, F.hand_data(), settings=settings, workers=1, periods=365, freq="D")
        c = quiet(sw.random_entry_control, runs=3, sample=None, workers=1)
        self.assertEqual(c["with_entries"], 3)
        want, _, _ = independent_runs(sw, [0, 2, 3], 3, 0)
        np.testing.assert_array_equal(c["runs"], want)
        none = run(F.hold_factory, F.hand_data(), settings=[{"side": 0.0}, {"side": 0.0, "n": 2.0}], workers=1,
                   periods=365, freq="D")
        with self.assertRaises(ValueError):
            quiet(none.random_entry_control, runs=2, workers=1)

    def test_panel_and_engines(self):
        p = F.a_panel(3, n=5, T=200)
        settings = F.random_grid(9, 5, seed=list(range(5)), fast=[2, 4, 8], sleeves=[5])
        got = {}
        for engine in ENGINES:
            sw = run(F.orders_factory, p, settings=settings, workers=1, periods=24 * 365, freq="h", engine=engine)
            c = quiet(sw.random_entry_control, runs=3, sample=3, seed=2, workers=1)
            want, _, _ = independent_runs(sw, c["sample"], 3, 2)
            np.testing.assert_array_equal(c["runs"], want)
            got[engine] = c
        if len(got) == 2:
            np.testing.assert_array_equal(got["python"]["runs"], got["rust"]["runs"])
            self.assertEqual(got["python"]["sharpe"], got["rust"]["sharpe"])

    def test_wide_panel(self):
        p = F.a_panel(3, n=5, T=200)
        long_ = run(F.orders_factory, p, grid={"seed": [0, 1], "sleeves": [5]}, workers=1, periods=24 * 365, freq="h")
        wide = run(F.orders_factory, None, grid={"seed": [0, 1], "sleeves": [5]}, workers=1, periods=24 * 365, freq="h",
                   columns=F.wide(p))
        for sw in (long_, wide):
            c = quiet(sw.random_entry_control, runs=2, workers=1)
            np.testing.assert_array_equal(c["runs"], independent_runs(sw, c["sample"], 2, 0)[0])
        self.assertEqual(long_.table["sharpe"].tolist(), wide.table["sharpe"].tolist())

    def test_refusals(self):
        pf = run(F.portfolio_factory, F.portfolio_panel(), grid={"k": [1, 2]}, workers=1, freq="D")
        with self.assertRaises(ValueError):
            pf.random_entry_control(runs=1)
        p = F.a_panel(3, n=5, T=200)
        sig = run(F.momentum_signal, p, grid={"n": [2, 3]}, score=F.NextReturnScore(p["close"]), workers=1)
        with self.assertRaises(ValueError):
            sig.random_entry_control(runs=1)
        for bad in (dict(runs=0), dict(sample=0), dict(runs=True)):
            with self.assertRaises(ValueError):
                self.sw.random_entry_control(**bad)

    def test_report(self):
        rep = quiet(self.sw.report, draws=200, control_runs=2, control_sample=4, workers=1)
        c = quiet(self.sw.random_entry_control, runs=2, sample=4, workers=1)
        self.assertEqual(rep["control_percentile"], c["percentile"])
        self.assertEqual(rep["control_sample"], 4)
        self.assertEqual(rep["control_best"], c["best"])
        self.assertEqual(rep["control_best_sharpe"], c["sharpe"])
        self.assertEqual(rep["control_best_table_sharpe"], c["table_sharpe"])
        self.assertNotIn("control_percentile", quiet(self.sw.report, draws=200).index)

    def test_report_says_when_the_rerun_differs(self):
        """A limit entry can rest, so its rerun on rebuilt entries differs from its backtest (§17.3): the
        report gives both Sharpe ratios, and a note."""
        df = F.single(T=500, seed=8)
        for seed in range(40):
            sw = run(F.orders_factory, df, grid={"seed": [seed]}, workers=1, periods=24 * 365, freq="h")
            c = quiet(sw.random_entry_control, runs=1, workers=1)
            if c["sharpe"] != c["table_sharpe"]:
                break
        else:
            self.fail("no structure whose rerun differs")
        rep = quiet(sw.report, draws=200, control_runs=1, workers=1)
        self.assertEqual(rep["control_best_sharpe"], c["sharpe"])
        self.assertEqual(rep["control_best_table_sharpe"], c["table_sharpe"])
        self.assertTrue(any("rerun on its rebuilt entries" in n for n in rep["notes"]))
        same = quiet(self.sw.report, draws=200, control_runs=1, control_sample=4, workers=1)
        if same["control_best_sharpe"] == same["control_best_table_sharpe"]:
            self.assertFalse(any("rebuilt entries" in n for n in same["notes"]))


# ----------------------------------------------------------------------------- the shared shift (§17)
MARKS = {3: 1.0, 7: -1.0, 12: 1.0, 20: -1.0}  # entry signals on bars 3, 7, 12, 20: fills on 4, 8, 13, 21


def column_of(entry):
    return {int(b): float(entry[b]) for b in np.flatnonzero(entry)}


def recorded_runs(fn, *args, **kw):
    """``fn`` with ``_control_runs`` recorded: ({row: (rerun Sharpe, runs)}, fn's result). Inline only."""
    seen = {}
    real = S._control_runs

    def record(token, row, *a):
        got = real(token, row, *a)
        if got[1] is not None:
            seen[row] = got[1]
        return got

    with mock.patch.object(S, "_control_runs", record):
        out = quiet(fn, *args, **kw)
    return seen, out


def calibration(experiments=40, runs=10):
    """§17.4 in small: structure 3 (always in the market, reversing on every signal, no stops) on a 3 x 3 grid
    whose entries come from an independent price path, so entry timing carries nothing. Returns the real best's
    percentiles, one per experiment."""
    kw = dict(workers=4, start_method="fork") if HAS_FORK else dict(workers=1)
    out = []
    for e in range(experiments):
        sw = run(F.null_factory, F.null_data(e, T=400), grid={"fast": [3, 7, 11], "slow": [15, 30, 45]},
                 periods=24 * 365 * 4, freq="h", **kw)
        out.append(quiet(sw.random_entry_control, runs=runs, sample=None, seed=e, **kw)["percentile"])
    return np.array(out)


class SharedShift(unittest.TestCase):
    """The control's random entries (design 0017, §17): one shared circular shift per run."""

    def test_known_answers(self):
        """A hand-built setting's entries, rebuilt from its fills, and its shifted columns by hand: start 5 on
        60 bars, so the room is bars 5 to 58 (R = 54), and the entry on bar 3 sits at offset 52 (it wraps)."""
        prog = F.marks_factory()
        res = quiet(prog.backtest, F.marks_data(MARKS))
        self.assertEqual(np.flatnonzero(np.isfinite(res.bars["entry_price"].to_numpy())).tolist(), [4, 8, 13, 21])
        (rows, room, at, offsets, sides), = S._shift_plan(res, 5, 1)
        self.assertEqual(room.tolist(), list(range(5, 59)))
        self.assertEqual(at.tolist(), [3, 7, 12, 20])
        self.assertEqual(offsets.tolist(), [52, 2, 7, 15])
        self.assertEqual(sides.tolist(), [1.0, -1.0, 1.0, -1.0])
        self.assertEqual(column_of(S._shifted([(rows, room, at, offsets, sides)], 60, None)), MARKS)
        plan = S._shift_plan(res, 5, 1)
        # u = 0: s = 1. Offsets 53, 3, 8, 16: bars 58, 8, 13, 21
        self.assertEqual(column_of(S._shifted(plan, 60, 0)), {58: 1.0, 8: -1.0, 13: 1.0, 21: -1.0})
        # u = 52: s = 53. Offsets 51, 1, 6, 14: bars 56, 6, 11, 19 (each wraps round the end of the room)
        self.assertEqual(column_of(S._shifted(plan, 60, 52)), {56: 1.0, 6: -1.0, 11: 1.0, 19: -1.0})
        # u = 53: s = 1 + (53 mod 53) = 1, as u = 0; never a shift of 0
        self.assertEqual(column_of(S._shifted(plan, 60, 53)), column_of(S._shifted(plan, 60, 0)))
        for u in range(200):
            self.assertNotEqual(column_of(S._shifted(plan, 60, u)), MARKS)
        # a collision: marks on bars 3 and 57 both sit at offset 52; shifted, they land on one row and the later
        # (bar 57's short) is kept
        both = quiet(prog.backtest, F.marks_data({3: 1.0, 57: -1.0}))
        clash = S._shift_plan(both, 5, 1)
        self.assertEqual(clash[0][3].tolist(), [52, 52])
        self.assertEqual(column_of(S._shifted(clash, 60, 0)), {58: -1.0})
        self.assertEqual(column_of(S._shifted(clash, 60, None)), {3: 1.0, 57: -1.0})
        # start 0: no wrap from before start; R = 59, u = 57: s = 58, offsets 3, 7, 12, 20 -> 2, 6, 11, 19
        self.assertEqual(column_of(S._shifted(S._shift_plan(res, 0, 1), 60, 57)),
                         {2: 1.0, 6: -1.0, 11: 1.0, 19: -1.0})

    def test_known_answers_end_to_end(self):
        """The control's runs are the backtests of those columns, its real side the unshifted rerun, which here
        is the backtest itself."""
        for engine in ENGINES:
            with self.subTest(engine=engine):
                sw = run(F.marks_factory, F.marks_data(MARKS), settings=[{"k": 1.0}], workers=1, periods=365,
                         freq="D", engine=engine)
                c = quiet(sw.random_entry_control, runs=5, seed=7, start=5, workers=1)
                prog = F.marks_factory()
                probe = prog.with_entries()
                want = []
                for j in range(5):
                    s = 1 + shift_u(7, j) % 53
                    entry = np.zeros(60)
                    for b, side in MARKS.items():
                        entry[5 + ((b - 5) % 54 + s) % 54] = side
                    r = quiet(probe.backtest, F.marks_data(MARKS), engine=engine, **{probe.ENTRY_INPUT: entry})
                    want.append(r.stats(periods=365, freq="D")["sharpe"])
                np.testing.assert_array_equal(c["runs"], want)
                self.assertEqual(c["sharpe"], c["table_sharpe"])
                self.assertEqual(c["table_sharpe"], float(sw.table.at[0, "sharpe"]))

    def test_run_count(self):
        """R - 1 distinct shifts: 53 runs are allowed on a room of 54 bars, 54 are refused, saying why."""
        sw = run(F.marks_factory, F.marks_data(MARKS), settings=[{"k": 1.0}], workers=1, periods=365, freq="D")
        self.assertEqual(len(quiet(sw.random_entry_control, runs=53, start=5, workers=1)["runs"]), 53)
        with self.assertRaisesRegex(ValueError, r"54 bars, so it allows 53 distinct shifts.*runs=54"):
            quiet(sw.random_entry_control, runs=54, start=5, workers=1)

    def rerun_is_backtest(self, prog, df, at, sides, engine):
        """The plan's entries, their sides, and the unshifted rerun's equity against the backtest's, bit for bit."""
        res = quiet(prog.backtest, df, engine=engine)
        (_, _, got_at, _, got_sides), = S._shift_plan(res, 0, 1)
        self.assertEqual(got_at.tolist(), at)
        self.assertEqual(got_sides.tolist(), sides)
        probe = prog.with_entries()
        rerun = quiet(probe.backtest, df, engine=engine, **{probe.ENTRY_INPUT: S._shifted(S._shift_plan(res, 0, 1),
                                                                                           len(df), None)})
        np.testing.assert_array_equal(rerun.equity.to_numpy(), res.equity.to_numpy())

    def test_exit_on_the_fill_bar(self):
        """A trade that also closes at its fill bar's close (a market-on-close exit) leaves a position of 0 after
        the fill; its entry keeps the side of the quantity filled, so the rerun is the backtest."""
        prog = F.marks_factory(on_close=True)
        df = F.marks_data({3: 1.0, 7: -1.0, 12: 1.0}).copy()
        df["open"] -= 0.25  # each bar rises 0.25 from open to close, so a trade within its fill bar makes or loses
        for engine in ENGINES:
            with self.subTest(engine=engine):
                res = quiet(prog.backtest, df, engine=engine)
                fills = np.flatnonzero(np.isfinite(res.bars["entry_price"].to_numpy()))
                self.assertEqual(fills.tolist(), [4, 8, 13])
                self.assertEqual(res.bars["position"].to_numpy()[fills].tolist(), [0.0, 0.0, 0.0])
                self.assertEqual(res.bars["exit_reason"].to_numpy()[fills].tolist(), [5.0, 5.0, 5.0])
                self.rerun_is_backtest(prog, df, [3, 7, 12], [1.0, -1.0, 1.0], engine)
                sw = run(F.marks_factory, df, settings=[{"on_close": True}], workers=1, periods=365, freq="D",
                         engine=engine)
                c = quiet(sw.random_entry_control, runs=4, seed=2, workers=1)
                self.assertEqual(c["sharpe"], c["table_sharpe"])
                np.testing.assert_array_equal(c["runs"], independent_runs(sw, [0], 4, 2)[0])

    def test_a_missing_bar_before_the_fill(self):
        """Bar 11 has no prices, so the mark on bar 10 is decided there and fills on bar 12: the entry goes on
        bar 10, the last bar before the fill with prices, not on bar 11 (where the engine makes no decision)."""
        prog = F.marks_factory()
        df = F.marks_data({3: 1.0, 10: -1.0, 20: 1.0}, missing=(11,))
        for engine in ENGINES:
            with self.subTest(engine=engine):
                res = quiet(prog.backtest, df, engine=engine)
                fills = np.flatnonzero(np.isfinite(res.bars["entry_price"].to_numpy()))
                self.assertEqual(fills.tolist(), [4, 12, 21])
                self.rerun_is_backtest(prog, df, [3, 10, 20], [1.0, -1.0, 1.0], engine)
                sw = run(F.marks_factory, df, settings=[{"k": 1.0}], workers=1, periods=365, freq="D", engine=engine)
                c = quiet(sw.random_entry_control, runs=4, seed=2, start=5, workers=1)
                self.assertEqual(c["sharpe"], c["table_sharpe"])
                np.testing.assert_array_equal(c["runs"], independent_runs(sw, [0], 4, 2, start=5)[0])

    def test_reruns_on_gapped_data(self):
        """On data with 5% of bars missing, the rebuilt entries rerun the backtest exactly for most structures
        (placing the entry on the bar before the fill, even when it had no prices, failed on 38 of 40)."""
        df = F.single(T=2000, seed=8, nan_rate=0.05)
        same = naive = 0
        for s in range(40):
            prog = F.orders_factory(s)
            res = quiet(prog.backtest, df)
            probe = prog.with_entries()

            def reproduces(column):
                rerun = quiet(probe.backtest, df, **{probe.ENTRY_INPUT: column})
                return np.array_equal(rerun.equity.to_numpy(), res.equity.to_numpy(), equal_nan=True)

            same += reproduces(S._shifted(S._shift_plan(res, 0, 1), len(df), None))
            fills = np.flatnonzero(np.isfinite(res.bars["entry_price"].to_numpy()))
            column = np.zeros(len(df))  # the bar just before each fill, priced or not
            column[fills - 1] = np.sign(res.bars["entry_qty"].to_numpy()[fills])
            naive += reproduces(column)
        self.assertGreaterEqual(same, 29)  # measured: 29 of 40
        self.assertLessEqual(naive, 5)     # measured: 1 of 40

    def test_panel_known_answers(self):
        """One u for every instrument. A and C have the same room (bars 5 to 58, R = 54), so the same shift: their
        entries on the same timestamps stay together. B lists on bar 10 (its room is its own bars 5 to 48,
        R = 44) and gets its own shift from the same u."""
        marks = {"A": {3: 1.0, 30: -1.0}, "B": {12: 1.0, 25: -1.0}, "C": {3: 1.0, 30: -1.0}}
        p = F.marks_panel(marks, listed={"B": 10})
        prog = F.marks_factory(sleeves=3)
        res = quiet(prog.backtest, p)
        ts = p.index.get_level_values(0).unique().sort_values()

        def shifted(u):
            col = pd.Series(S._shifted(S._shift_plan(res, 5, 1), len(res.bars), u), index=res.bars.index)
            return {(int(ts.get_loc(t)), name): v for (t, name), v in col[col != 0].items()}

        self.assertEqual(shifted(None), {(3, "A"): 1.0, (30, "A"): -1.0, (12, "B"): 1.0, (25, "B"): -1.0,
                                         (3, "C"): 1.0, (30, "C"): -1.0})
        # u = 0: s = 1 for both rooms. A, C: offsets 52, 25 -> 53, 26: bars 58, 31. B: own bars 2, 15 at offsets
        # 41, 10 -> 42, 11: own bars 47, 16, which are bars 57, 26.
        self.assertEqual(shifted(0), {(58, "A"): 1.0, (31, "A"): -1.0, (57, "B"): 1.0, (26, "B"): -1.0,
                                      (58, "C"): 1.0, (31, "C"): -1.0})
        # u = 100: A, C: s = 1 + 100 mod 53 = 48: offsets 46, 19, bars 51, 24. B: s = 1 + 100 mod 43 = 15:
        # offsets 12, 25, own bars 17, 30, bars 27, 40.
        self.assertEqual(shifted(100), {(51, "A"): 1.0, (24, "A"): -1.0, (27, "B"): 1.0, (40, "B"): -1.0,
                                        (51, "C"): 1.0, (24, "C"): -1.0})
        for engine in ENGINES:
            with self.subTest(engine=engine):
                sw = run(F.marks_factory, p, settings=[{"k": 1.0, "sleeves": 3}], workers=1, periods=365, freq="D",
                         engine=engine)
                c = quiet(sw.random_entry_control, runs=4, seed=3, start=5, workers=1)
                np.testing.assert_array_equal(c["runs"], independent_runs(sw, [0], 4, 3, start=5)[0])
                self.assertEqual(len(quiet(sw.random_entry_control, runs=43, start=5, workers=1)["runs"]), 43)
                with self.assertRaisesRegex(ValueError, r"instrument 'B'.*44 bars.*43 distinct shifts"):
                    quiet(sw.random_entry_control, runs=44, start=5, workers=1)

    def test_identical_settings(self):
        """Different programs that trade identically get the same column in every run, so the maximum is one
        setting's shifted run: the control of the grid equals the control of one of them."""
        df = F.single(T=400, seed=8)
        grid = run(F.branch_factory, df, grid={"k": [2.0, 3.0, 4.0]}, workers=1, periods=24 * 365, freq="h")
        self.assertEqual(grid.table["same_as"].notna().sum(), 0)  # three distinct programs
        one = run(F.branch_factory, df, grid={"k": [2.0]}, workers=1, periods=24 * 365, freq="h")
        seen, c = recorded_runs(grid.random_entry_control, runs=6, sample=None, seed=5, workers=1)
        alone = quiet(one.random_entry_control, runs=6, sample=None, seed=5, workers=1)
        self.assertEqual(sorted(seen), [0, 1, 2])
        for row in (1, 2):
            np.testing.assert_array_equal(seen[row][1], seen[0][1])
            self.assertEqual(seen[row][0], seen[0][0])
        np.testing.assert_array_equal(c["runs"], alone["runs"])
        self.assertEqual(c["sharpe"], alone["sharpe"])
        self.assertEqual(c["percentile"], alone["percentile"])

    def test_the_sample_doesnt_matter(self):
        """A setting's runs depend only on (seed, run): the same whichever other settings were sampled."""
        sw = run(F.orders_factory, F.single(T=500, seed=8),
                 settings=F.random_grid(7, 10, seed=list(range(10)), fast=[2, 3, 5, 8], slow=[10, 20, 30]),
                 workers=1, periods=24 * 365, freq="h")
        everyone, _ = recorded_runs(sw.random_entry_control, runs=3, sample=None, seed=2, workers=1)
        samples = set()
        for sample in (2, 3, 5):
            some, c = recorded_runs(sw.random_entry_control, runs=3, sample=sample, seed=2, workers=1)
            samples.add(tuple(c["sample"]))
            self.assertTrue(some)
            for row, (own, out) in some.items():
                self.assertEqual(own, everyone[row][0])
                np.testing.assert_array_equal(out, everyone[row][1])
        self.assertEqual(len(samples), 3)

    def test_calibration(self):
        """§17.4 in small: under a true null the real best's mean percentile is within three standard errors of
        50% (40 experiments, 10 runs each). The as-built control gave about 7% on this structure."""
        p = calibration()
        se = p.std(ddof=1) / math.sqrt(len(p))
        self.assertLess(abs(p.mean() - 50.0), 3 * se, f"mean percentile {p.mean():.1f}% (se {se:.1f})")


# ----------------------------------------------------------------------------- W0908
class W0908(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = F.single(T=500, seed=8)
        cls.sw = run(F.orders_factory, cls.df, grid={"seed": [0, 1, 2], "fast": [3, 5]}, workers=1,
                     reference={"seed": 0, "fast": 5}, periods=24 * 365, freq="h")

    def codes(self, fn, *args, **kw):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fn(*args, **kw)
        return [str(w.message) for w in caught if str(w.message).startswith("W0908")]

    def test_a_selected_setting_warns(self):
        sr = self.sw.table["sharpe"].astype(float).drop(index=self.sw.reference)
        best = int(sr.idxmax())  # the best selected setting (the reference, fixed beforehand, doesn't warn)
        prog = self.sw.program(best)
        got = self.codes(random_entry_control, prog, self.df, runs=2, periods=24 * 365, freq="h")
        self.assertEqual(len(got), 1)
        self.assertIn("selected among 6", got[0])
        self.assertIn(f"row {best}", got[0])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            random_entry_control(prog, self.df, runs=1)
        w = next(w for w in caught if str(w.message).startswith("W0908"))
        self.assertEqual(os.path.abspath(w.filename), os.path.abspath(__file__))  # points at the caller
        self.assertIn("random-entry control on a setting selected from a sweep", explain_error("W0908"))
        self.assertEqual(explain_error("w0908"), explain_error("W0908"))

    def test_what_doesnt_warn(self):
        ref = self.sw.reference
        self.assertEqual(self.codes(random_entry_control, self.sw.program(ref), self.df, runs=1), [])
        self.assertEqual(self.codes(random_entry_control, F.orders_factory(1, fast=3), self.df, runs=1), [])
        self.assertEqual(self.codes(self.sw.random_entry_control, runs=1, workers=1), [])
        one = run(F.orders_factory, self.df, grid={"seed": [1]}, workers=1, freq="h")
        self.assertEqual(self.codes(random_entry_control, one.program(0), self.df, runs=1), [])
        same = run(F.unused_factory, self.df, grid={"unused": [0, 1, 2]}, workers=1, freq="h")  # one program
        self.assertEqual(self.codes(random_entry_control, same.program(2), self.df, runs=1), [])


# ----------------------------------------------------------------------------- planted bugs
def _at_wrong_bar(self, label):
    """Planted: the holdings read at the close of the window's first bar, not the boundary's."""
    b = int(self.labels.searchsorted(label, side="right"))
    nxt = self.labels[b] if b < len(self.labels) else label
    return _REAL_AT(self, nxt)


_REAL_AT = S._Holdings.at
_REAL_CALL = S._SwitchCost.__call__
_REAL_MAP = S._control_map


def _new_for_old(self, k, old, new, boundary):
    """Planted: the new pick's holdings used for the old one's."""
    return _REAL_CALL(self, k, new if new is not None else old, new, boundary)


def _single_run(ctx, mode, n, method, tasks):
    """Planted: each run compared with one random run (the first sampled setting's), not the best."""
    got = _REAL_MAP(ctx, mode, n, method, tasks)
    first = next(i for i, (_, out, _) in enumerate(got) if out is not None)
    return [g if i == first else (g[0], None, g[2]) for i, g in enumerate(got)]


def _as_built_draw(plan, res, data, cols, seed, j, row):
    """Planted: phase 3's draw (§15), random entries per setting from default_rng([seed, j, row]), independent
    across settings."""
    rng = np.random.default_rng([seed, j, row])
    entry = np.zeros(len(res.bars))
    for _, room, _, _, sides in plan:
        entry[rng.choice(room, size=len(sides), replace=False)] = rng.permutation(sides)
    return S._entry_input(entry, res, data, cols)


def _shift_per_setting(plan, res, data, cols, seed, j, row):
    """Planted: the shift drawn per setting, (seed, j, row), not shared by the run."""
    u = int(np.random.default_rng([seed, j, row]).integers(2 ** 62))
    return S._entry_input(S._shifted(plan, len(res.bars), u), res, data, cols)


_REAL_SHIFTED = S._shifted


def _shift_of_zero_allowed(plan, n, u):
    """Planted: s = u mod R, so a run can be the real entries."""
    if u is None:
        return _REAL_SHIFTED(plan, n, None)
    entry = np.zeros(n)
    for _, room, _, offsets, sides in plan:
        entry[room[(offsets + u % len(room)) % len(room)]] = sides
    return entry


class PlantedBugs(unittest.TestCase):
    """Planted bugs for phase 3, each caught by the tests above (and reverted)."""

    def caught(self, test):
        with self.assertRaises(AssertionError):
            test()

    def test_cost_read_on_the_wrong_bar(self):
        with mock.patch.object(S._Holdings, "at", _at_wrong_bar):
            self.caught(lambda: SwitchCosts("test_known_answers").test_known_answers())

    def test_new_holdings_for_old(self):
        with mock.patch.object(S._SwitchCost, "__call__", _new_for_old):
            self.caught(lambda: SwitchCosts("test_known_answers").test_known_answers())

    def test_control_against_a_single_run(self):
        with mock.patch.object(S, "_control_map", _single_run):
            case = Control("test_best_vs_best")
            Control.setUpClass()
            self.caught(case.test_best_vs_best)

    def test_as_built_draw(self):
        """Phase 3's independent draws: the calibration test fails (the mean percentile falls about five
        standard errors below 50%), and so does the identical-settings test."""
        with mock.patch.object(S, "_control_column", _as_built_draw):
            self.caught(SharedShift("test_calibration").test_calibration)
            self.caught(SharedShift("test_identical_settings").test_identical_settings)

    def test_shift_per_setting(self):
        if not hasattr(Control, "sws"):
            Control.setUpClass()
        with mock.patch.object(S, "_control_column", _shift_per_setting):
            self.caught(SharedShift("test_identical_settings").test_identical_settings)
            self.caught(Control("test_best_vs_best").test_best_vs_best)

    def test_shift_of_zero(self):
        with mock.patch.object(S, "_shifted", _shift_of_zero_allowed):
            self.caught(SharedShift("test_known_answers").test_known_answers)


if __name__ == "__main__":
    unittest.main()
