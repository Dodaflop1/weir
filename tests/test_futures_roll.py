"""Design 0038 phase 2: trading the roll in the Python broker (``weir.futures``, the broker's roll block).

- Compatibility: programs without ``futures=`` and futures signals keep every digest recorded on main before
  this phase (``futures_roll_compat.py``); the only changes are this phase's explanations.
- The broker, hand cases with every number written out: §4.2's (one NQ, ``from_entry(-0.02)``, r = 1.01), with
  its planted bug (``avg`` set to the new leg's fill); a long and a short rolled with levels landing between
  ticks; a ``from_entry`` stop left alone; a pending limit rescaled; a roll bar with a pending exit; a gap
  through the stop on the old contract's open; a stop hit after the roll on the same bar; costs on both legs,
  ``roll_costs`` and ``roll_fill="spread"``; margin per contract, with the roll's costs breaching maintenance;
  expiry (W0967) and the entries it blocks; whole contracts.
- Account rules (design 0037, §9.2 / D10): a roll's costs count toward the daily loss (the new leg flattened
  at the same open), a contract limit never cuts a roll, a flat-by flatten at the open replaces the roll.
- Invariants on random chains and strategies: equity changes by the roll's costs alone at each roll, the side
  and count are unchanged, no position past its contract's deadline, the P&L identity, every fill at its own
  contract's open or inside its bar.
- batch == live, ``backtest(live.log)`` == live, and the log's stage columns equal a recomputation from the
  contract bars received; MNQ against NQ (exactly one tenth on identical prices).
- Refusals: capacity, financing, a non-whole ``contracts(n)``, W0242, series in ``roll_costs``, the options
  without ``futures=``, IR text, snapshots and the Rust engine.
- Planted bugs, each caught, then reverted.

Inputs are exact across platforms: integer tick walks, ``lo + (hi - lo) * rng.random()``, no libm.
"""

import itertools
import json
import math
import os
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
import weir.futures as wf  # noqa: E402
from weir import (Costs, Orders, Price, Time, WeirError, WeirWarning, adjusted, as_traded, contracts, ema,  # noqa: E402
                  from_entry, limit, percent_of_equity, rolling_max, rolling_min, signal, stop_limit, strategy,
                  where, Margin, Ratio, lag, Capacity, trail, Breakeven)
from weir import engine_py  # noqa: E402
from weir.account_rules import AccountRules, DailyLoss, MaxDrawdown, before_close  # noqa: E402
from weir.ticks import level_to_ticks  # noqa: E402

from test_futures import CME, US_H, grid, last_of, make_bars, nq, table, us  # noqa: E402

P = Price(tick=0.25)
CHI_TZ = "America/Chicago"
ZH = ("NQZ26", "NQH27")


def python_reference(fn):
    """Design 0038, phase 3: a planted bug patches the Python reference engine, which futures programs no longer
    run on by default (the Rust engine does, bit for bit): run the test on it."""
    return mock.patch("weir.compiler._engine", lambda engine=None, ir=None: None)(fn)


def caught(fn, *a, **k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", WeirWarning)
        out = fn(*a, **k)
    return out, [str(x.message) for x in w if issubclass(x.category, WeirWarning)]


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        return fn(*a, **k)


# --- hand chains ---------------------------------------------------------------------------------------------------
# Z26's default roll (§3.3): decided on 10 December 2026 at the hourly bar ending 08:30 Chicago (07:30's), filled at
# the 08:30 open. Rows from 04:30 to 10:30 Chicago that day.
HOURS = ["04:30", "05:30", "06:30", "07:30", "08:30", "09:30", "10:30"]
DECIDE, FILL = 3, 4


def hand_chain(rows, names=ZH, tb=None, day="2026-12-10"):
    """``rows``: per hour of ``HOURS``, ``{contract: (open, high, low, close)}`` (a contract left out has no bar)."""
    tb = table() if tb is None else tb
    out = []
    for hhmm, bars in zip(HOURS, rows):
        t = pd.Timestamp(us(f"{day} {hhmm}"), unit="us", tz="UTC")
        for name, (o, h, lo, c) in bars.items():
            out.append((t, name, float(o), float(h), float(lo), float(c), 1000.0))
    df = pd.DataFrame(out, columns=["t", "contract", "open", "high", "low", "close", "volume"])
    return wf.Chain(df, tb)


def flat(o, c=None):
    c = o if c is None else c
    return (o, max(o, c), min(o, c), c)


def two(z, h):
    return {"NQZ26": z, "NQH27": h}


def hand_case_rows(fill_old=21000.0, fill_new=21210.0, low_new=None):
    """§4.2: long at 20,000 (row 1's open); the decision closes are 21,000 and 21,210 (r = 1.01); the fill opens
    are the same."""
    ln = fill_new if low_new is None else low_new
    return [two(flat(19990), flat(20190)),
            two(flat(20000, 20500), flat(20200, 20700)),
            two(flat(20500, 20800), flat(20700, 21010)),
            two(flat(20800, 21000), flat(21010, 21210)),
            two(flat(fill_old), (fill_new, fill_new, ln, fill_new)),
            two(flat(21000), flat(21210)),
            two(flat(21000), flat(21210))]


def long_from_entry(frozen=False, **kw):
    kw = {"size": contracts(1), "capital": 100_000, **kw}

    @strategy(futures=nq(), **kw)
    def hold(open: P, high: P, low: P, close: P) -> Orders:
        return Orders(entry=1.0, stop=from_entry(-0.02), frozen=frozen)
    return hold


def listed(step):
    """Every order of a step: its intents, then ``roll["orders"]``, each marked ``valid`` with its case."""
    cases = step.roll["orders"] if step.roll is not None else {}
    return step.intents + [{**x, "valid": case} for case, orders in cases.items() for x in orders]


def col(res, name):
    return res.bars[name].to_numpy(dtype=np.float64)


# =====================================================================================================================
class Compatibility(unittest.TestCase):
    NEW = {"p1_explain_W0242", "p1_explain_W0967"}
    NEW.add("p1_explain_W0977")  # design 0030's phase 2, merged since: a score's interval assumes independence
    NEW |= {"p1_explain_" + c for c in ("W0108", "W0109", "W0110", "W0978", "W0979", "W0981", "W0982")}  # design 0030: training sets
    NEW |= {f"p1_explain_W0{c}" for c in (226, 227, 228, 229, 921, 922)}  # design 0024: cross-sectional research
    NEW |= {"p1_explain_W0923", "p1_explain_W0924"}  # design 0026's fragility report (phase 1)
    NEW.add("p1_explain_W0243")  # design 0038's phase 3: a chain that disagrees with the program's contract table
    NEW.add("p1_explain_W0980")  # LUC-165: an old exchange_calendars closes the CME day late
    NEW.add("p1_explain_W0948")  # LUC-179: a paper run's bars that never came
    NEW |= {"p1_explain_W0945", "p1_explain_W0946"}  # design 0031: real fills against the model's
    NEW |= {f"p1_explain_W0{c}" for c in (925, 926, 927, 928, 929)}  # design 0027's dataset ledger
    NEW |= {f"p1_explain_{c}" for c in ("W0233", "W0952", "W0953", "W0954")}  # design 0036's phase 3: sizing
    NEW |= {f"p1_explain_{c}" for c in ("W0230", "W0231")}  # design 0036's phase 4: trade state
    NEW |= {f"p1_explain_{c}" for c in ("W0956",)}  # design 0036's phase 5: scaling
    NEW |= {f"p1_explain_{c}" for c in ("W0949", "W0957")}  # design 0036, §18: a trade without its stop, a dead entry
    NEW.add("p1_explain_W0947")  # design 0034, phase 3: a run that was halted
    NEW.add("p1_explain_W0985")  # design 0034, phase 3: a position without its stop
    NEW.add("p1_explain_W0986")  # design 0034, phase 3: the broker's position isn't the record's
    NEW |= {"p1_explain_W0917", "p1_explain_W0919"}  # the documentation check before 0.9.0: two live warnings had no explanation
    NEW |= {f"p1_explain_W0{c}" for c in (937, 938, 939, 983, 984)}  # how a table is laid out
    NEW |= {"p1_explain_W0935", "p1_explain_W0936"}  # design 0028's calendar checks (phase 2)
    # this phase's wording: W0217 no longer concerns futures strategies, W0964 names a position held across a roll
    # with no factor, W0969 the expiry it can end in
    CHANGED = {"p1_explain_W0217", "p1_explain_W0964", "p1_explain_W0969"}
    CHANGED |= {"p1_explain_W0220", "p1_explain_W0221"}  # LUC-150: they name where `restated=` really is
    CHANGED.add("p1_explain_W0219")  # design 0020's phase 4, merged since: a dividend pushed twice too
    CHANGED |= {f"p1_explain_W021{c}" for c in (4, 5, 6)}  # design 0020's phase 5: back-adjusted prices
    # design 0036's phase 5 adds a paragraph to each: test_scaling checks the rest
    CHANGED |= {"p1_explain_W0232", "p1_explain_W0405"}
    CHANGED |= {"p1_explain_W0913"}  # W0913 names liquidations too (0022 §13)
    # the documentation check before 0.9.0 corrects these explanations
    CHANGED |= {f"p1_explain_W{c:04}" for c in (105, 212, 301, 401, 402, 501, 934, 240)}
    CHANGED |= {"p1_explain_W0903"}  # W0903: a tick the live panel already had
    CHANGED |= {"p1_explain_W0209"}  # W0209 says when a Category column must hold codes
    CHANGED |= {f"p1_explain_W0{c}" for c in (930, 931, 932, 933)}  # and the data checks' say that a signal skips them

    def test_programs_without_futures_and_futures_signals_are_unchanged(self):
        import futures_roll_compat
        with open(os.path.join(HERE, "fixtures", "futures_roll_compat.json")) as f:
            before = json.load(f)
        now = json.loads(json.dumps(futures_roll_compat.digests(), default=lambda v: None if v != v else v))
        import test_calendars
        other = "ar_signal_cal_noxc" if test_calendars.xc is not None else "ar_signal_cal_xc"
        before = {k: v for k, v in before.items() if not k.startswith(other)}
        self.assertEqual(sorted(set(now) - set(before)), sorted(self.NEW))
        self.assertEqual(sorted(set(before) - set(now)), [])
        self.assertTrue(any(k.startswith("fut_") for k in before))
        for name in before:
            if name in self.CHANGED:
                continue
            with self.subTest(name=name):
                self.assertEqual(now[name], before[name])


# =====================================================================================================================
class HandCases(unittest.TestCase):
    def test_the_designs_hand_case(self):
        """§4.2: the old leg sells at 21,000 (+$20,000), avg becomes 20,200, the stop 19,796, the new leg buys at
        21,210 (cash -$20,200), and equity at 21,210 is unchanged by the roll; the next close's from_entry stop
        is 20,200 · 0.98 = 19,796, the same."""
        res = quiet(long_from_entry().backtest, hand_chain(hand_case_rows()))
        cash, avg, stop, eq = col(res, "cash"), col(res, "avg_price"), col(res, "stop"), col(res, "equity")
        self.assertEqual(col(res, "entry_price")[1], 20000.0)
        self.assertEqual(stop[DECIDE], 19600.0)
        self.assertAlmostEqual(res.futures.rolls["factor"][0], 1.01, places=15)
        self.assertEqual(col(res, "roll_old_price")[FILL], 21000.0)
        self.assertEqual(col(res, "roll_new_price")[FILL], 21210.0)
        self.assertEqual(col(res, "roll_cost")[FILL], 0.0)
        self.assertAlmostEqual(avg[FILL], 20200.0, places=8)
        self.assertEqual(stop[FILL], 19796.0)
        self.assertAlmostEqual(cash[FILL] - cash[DECIDE], 20_000.0 - 20_200.0, places=6)
        before = cash[DECIDE] + 20.0 * (21000.0 - 20000.0)   # marked at the old open, just before
        self.assertAlmostEqual(cash[FILL] + 20.0 * (21210.0 - avg[FILL]), before, places=6)
        self.assertAlmostEqual(eq[FILL], before, places=6)
        self.assertEqual(col(res, "position")[FILL], 1.0)
        tr = res.open_trade
        self.assertEqual((tr["rolls"], tr["entry_contract"]), (1, "NQZ26"))

    def test_risk_sizing_counts_the_point_value(self):
        """``risk(amount)``: hitting the stop of the entry at 20,000, 400 points away, loses 400 · 20 = $8,000 an NQ and
        400 · 2 = $800 an MNQ, so $20,000 buys 2 NQ (2.5, whole contracts) or 25 MNQ. On both engines."""
        for spec, qty in ((wf.NQ, 2.0), (wf.MNQ, 25.0)):
            @strategy(futures=nq(spec=spec), size=weir.risk(20_000), capital=1_000_000)
            def hold(open: P, high: P, low: P, close: P) -> Orders:
                return Orders(entry=1.0, stop=from_entry(-0.02))
            names = {"NQZ26": spec.root + "Z26", "NQH27": spec.root + "H27"}
            rows = [{names[k]: v for k, v in row.items()} for row in hand_case_rows()]
            ch = hand_chain(rows, tb=table(spec=spec))
            for engine in ("python", "rust") if weir.engine() == "rust" else ("python",):
                with self.subTest(spec.root, engine=engine):
                    res = quiet(hold.backtest, ch, engine=engine)
                    self.assertEqual((col(res, "entry_price")[1], col(res, "stop")[1]), (20000.0, 19600.0))
                    self.assertEqual(col(res, "position")[1], qty)

    @python_reference
    def test_the_hand_cases_planted_bug_is_caught(self):
        """``avg`` set to the new leg's fill: the next close's from_entry stop is 21,210 · 0.98 = 20,785.75 (on the
        grid), about 1,000 points tighter."""
        orig_legs = engine_py.Broker._roll_legs

        def legs(self, r, old_open, o, out):
            ok = orig_legs(self, r, old_open, o, out)
            if ok:
                self.avg = o
            return ok
        with mock.patch.object(engine_py.Broker, "_roll_legs", legs):
            res = quiet(long_from_entry().backtest, hand_chain(hand_case_rows()))
        self.assertEqual(col(res, "stop")[FILL], 20785.75)
        self.assertNotEqual(col(res, "stop")[FILL], 19796.0)

    def test_a_short_with_levels_between_ticks(self):
        """A short and a long rolled with r = 21,113 / 21,000: a stop and a target times r land between ticks and
        go back on the grid by direction (0002 D7): a short's stop up, its target down; a long's the reverse."""
        rows = hand_case_rows()
        rows[DECIDE] = two(flat(20800, 21000), flat(21010, 21113))
        rows[FILL] = two(flat(21000), flat(21113))
        r = 21113.0 / 21000.0
        for side in (1.0, -1.0):
            @strategy(futures=nq(), size=contracts(2), capital=100_000)
            def s(open: P, high: P, low: P, close: P) -> Orders:
                return Orders(entry=side, stop=20000.0 - side * 1501.0, target=20000.0 + side * 3333.25, frozen=True)
            res = quiet(s.backtest, hand_chain(rows))
            stop0, tgt0 = col(res, "stop")[DECIDE], col(res, "target")[DECIDE]
            up_stop, up_tgt = side < 0, side > 0
            want_s = level_to_ticks(stop0 * r, 1, 4, up_stop) / 4
            want_t = level_to_ticks(tgt0 * r, 1, 4, up_tgt) / 4
            self.assertNotEqual(stop0 * r * 4, round(stop0 * r * 4))  # between ticks
            self.assertEqual(col(res, "stop")[FILL], want_s)
            self.assertEqual(col(res, "target")[FILL], want_t)
            self.assertEqual(col(res, "position")[FILL], 2.0 * side)

    def test_a_from_entry_stop_is_left_alone(self):
        """A frozen ``from_entry`` stop is a price fixed at the fill, rescaled with the others; a pending
        ``from_entry`` ratio (decided at the roll's decision close, filled in the new contract) is unchanged and
        priced from the new fill."""
        rows = hand_case_rows()

        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def late(open: P, high: P, low: P, close: P) -> Orders:   # decided at the roll's decision close (21,000)
            return Orders(entry=where(close >= 20999.0, 1.0, 0.0), stop=from_entry(-0.02), frozen=True)
        res = quiet(late.backtest, hand_chain(rows))
        self.assertEqual(col(res, "entry_price")[FILL], 21210.0)
        self.assertEqual(col(res, "stop")[FILL + 1], level_to_ticks(21210.0 * 0.98, 1, 4, False) / 4)

    def test_a_pending_limit_is_rescaled(self):
        """Flat, a resting limit entry at 20,600 across the roll becomes 20,600 · r on the grid (a buy limit
        rounds down), and fills in the new contract."""
        rows = hand_case_rows()
        rows[FILL + 1] = two(flat(21000), (21210.0, 21210.0, 20700.0, 21000.0))

        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def lim(open: P, high: P, low: P, close: P) -> Orders:   # placed at the decision close, resting from the fill
            return Orders(entry=where((close >= 20999.0) & (close <= 21001.0), 1.0, 0.0), entry_type=limit(20600.0))
        res = quiet(lim.backtest, hand_chain(rows))
        r = 1.01
        want = level_to_ticks(20600.0 * r, 1, 4, False) / 4
        self.assertEqual(col(res, "entry_limit")[FILL], want)
        self.assertEqual(col(res, "entry_price")[FILL + 1], want)
        self.assertTrue(np.isnan(col(res, "roll_old_price")).all())   # flat: nothing to roll

    def test_a_pending_exit_replaces_the_roll(self):
        """An exit decided at the roll's decision close: the old contract is closed at its open (reason exit), no
        roll legs; a reversal opens the new position in the new contract."""
        rows = hand_case_rows()

        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def out(open: P, high: P, low: P, close: P) -> Orders:   # the exit decided at the decision close (21,000)
            return Orders(entry=where(close < 20999.0, 1.0, 0.0), exit=close >= 20999.0)
        res = quiet(out.backtest, hand_chain(rows))
        self.assertEqual(col(res, "exit_price")[FILL], 21000.0)
        self.assertEqual(col(res, "exit_reason")[FILL], engine_py.EXIT)
        self.assertTrue(np.isnan(col(res, "roll_old_price")[FILL]))
        self.assertEqual(res.trades["exit_contract"].iloc[0], "NQZ26")
        self.assertEqual(res.trades["rolls"].iloc[0], 0)

        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def rev(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=where(close < 20999.0, 1.0, -1.0), when_in_position="reverse")
        res = quiet(rev.backtest, hand_chain(rows))
        self.assertEqual(col(res, "exit_price")[FILL], 21000.0)
        self.assertEqual(col(res, "exit_reason")[FILL], engine_py.REVERSE)
        self.assertEqual(col(res, "entry_price")[FILL], 21210.0)
        self.assertEqual(col(res, "position")[FILL], -1.0)
        self.assertEqual(list(res.trades["exit_contract"]), ["NQZ26"])
        self.assertEqual(res.open_trade["entry_contract"], "NQH27")

    def test_a_gap_through_the_stop_on_the_old_open(self):
        """§4.1 step 0: the old contract opens at 19,500, through the stop at 19,600: one stop exit there, no roll
        legs, and nothing at the new open."""
        rows = hand_case_rows(fill_old=19500.0)
        res = quiet(long_from_entry().backtest, hand_chain(rows))
        self.assertEqual(col(res, "exit_price")[FILL], 19500.0)
        self.assertEqual(col(res, "exit_reason")[FILL], engine_py.STOP)
        self.assertTrue(np.isnan(col(res, "roll_old_price")[FILL]))
        self.assertEqual(res.trades["exit_contract"].iloc[0], "NQZ26")
        self.assertAlmostEqual(res.trades["pnl"].iloc[0], 20.0 * (19500.0 - 20000.0))

    def test_a_stop_hit_after_the_roll_on_the_same_bar(self):
        """Rolled at the open, the new contract trades down through the rescaled stop (19,796) on the same bar:
        the roll's legs, then a stop exit at 19,796 in slot 1."""
        rows = hand_case_rows(low_new=19700.0)
        res = quiet(long_from_entry().backtest, hand_chain(rows))
        self.assertEqual(col(res, "roll_new_price")[FILL], 21210.0)
        self.assertEqual(col(res, "exit_price")[FILL], 19796.0)
        self.assertEqual(col(res, "exit_reason")[FILL], engine_py.STOP)
        tr = res.trades.iloc[0]
        self.assertEqual((tr["rolls"], tr["entry_contract"], tr["exit_contract"]), (1, "NQZ26", "NQH27"))
        # the trade's P&L is its real fills: +1,000 points on Z26, then 19,796 - 21,210 on H27
        self.assertAlmostEqual(tr["pnl"], 20.0 * ((21000.0 - 20000.0) + (19796.0 - 21210.0)), places=6)

    def test_costs_on_both_legs_roll_costs_and_spread(self):
        """Legs: each pays the strategy's costs (2.50 a contract, 1 tick); ``roll_costs`` replaces them; a spread
        pays ``roll_costs`` once, on the new leg."""
        rows = hand_case_rows()
        base = Costs(commission_per_unit=2.5, slippage_ticks=1)
        rc = Costs(commission_per_unit=1.0, slippage_ticks=2)
        cases = [({}, 21000.0 - 0.25, 21210.0 + 0.25, 2 * (2 * 2.5 + 2 * 5.0)),
                 ({"roll_costs": rc}, 21000.0 - 0.5, 21210.0 + 0.5, 2 * (2 * 1.0 + 2 * 10.0)),
                 ({"roll_costs": rc, "roll_fill": "spread"}, 21000.0, 21210.0 + 0.5, 2 * (1.0 + 10.0))]
        for kw, old, new, cost in cases:
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                s = long_from_entry(costs=base, size=contracts(2), **kw)
                res = quiet(s.backtest, hand_chain(rows))
                self.assertEqual(col(res, "roll_old_price")[FILL], old)
                self.assertEqual(col(res, "roll_new_price")[FILL], new)
                self.assertAlmostEqual(col(res, "roll_cost")[FILL], cost, places=9)
                eq = col(res, "equity")
                before = col(res, "cash")[DECIDE] + 40.0 * (21000.0 - col(res, "avg_price")[DECIDE])
                after = col(res, "cash")[FILL] + 40.0 * (21210.0 - col(res, "avg_price")[FILL])
                self.assertAlmostEqual(after, before - cost, places=6)
                self.assertAlmostEqual(eq[FILL], after, places=6)
                self.assertAlmostEqual(res.open_trade["roll_costs"], cost, places=9)

    def test_margin_per_contract_and_a_roll_that_breaches_maintenance(self):
        """``Margin.per_contract`` is ``dollars / (close · point_value)``, read at the close of the contract held
        next (the new one's on the decision bar); a roll whose costs take equity below maintenance is liquidated
        on the fill bar by 0022's rule."""
        rows = hand_case_rows()
        m = Margin.per_contract(initial=20_000, maintenance=19_000)
        s = long_from_entry(margin=m, capital=40_000)
        res = quiet(s.backtest, hand_chain(rows))
        maint = col(res, "maintenance")
        self.assertAlmostEqual(maint[DECIDE + 1], 19_000.0 * 21210.0 / 21210.0, places=6)
        self.assertEqual(col(res, "position")[FILL], 1.0)
        # costs of $21,500 at the roll leave less than $19,000 a contract: liquidated on the fill bar
        s = long_from_entry(margin=m, capital=40_000, roll_costs=Costs(commission_per_order=21_500.0))
        res = quiet(s.backtest, hand_chain(rows))
        self.assertEqual(col(res, "roll_new_price")[FILL], 21210.0)
        self.assertEqual(col(res, "exit_reason")[FILL], engine_py.LIQUIDATION)
        self.assertEqual(col(res, "position")[FILL], 0.0)

    def test_whole_contracts(self):
        """percent_of_equity sizes floor to whole contracts; a size that floors to 0 places nothing, counted."""
        rows = hand_case_rows()

        @strategy(futures=nq(), size=percent_of_equity(100), capital=1_000_000)
        def big(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=1.0)
        res = quiet(big.backtest, hand_chain(rows))
        self.assertEqual(col(res, "entry_qty")[1], float(math.floor(1_000_000 / (20000.0 * 20.0))))

        @strategy(futures=nq(), size=percent_of_equity(100), capital=100_000)
        def small(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=1.0)
        res = quiet(small.backtest, hand_chain(rows))
        self.assertEqual(col(res, "position").max(), 0.0)
        self.assertGreater(res.futures.zero_size, 0)


# =====================================================================================================================
class ReviewFixes(unittest.TestCase):
    """The review of the first push: each case fails without its fix."""

    def exit_rows(self):
        """§4.2's chain, the fill row with H27's open only (no high, low or close)."""
        rows = hand_case_rows()
        rows[FILL] = two(flat(21000), (21210.0, math.nan, math.nan, math.nan))
        return rows

    def test_a_pending_exit_on_a_fill_row_without_prices_fills_at_the_old_open(self):
        """The exit decided at the 21,000 close fills at the old contract's open on the fill row (+$20,000), not at
        the next row's open in H27 against the old average (+$24,200, the carry booked as profit)."""
        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def out(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=where(close < 20999.0, 1.0, 0.0), exit=close >= 20999.0)
        res = quiet(out.backtest, hand_chain(self.exit_rows()))
        self.assertEqual(col(res, "exit_price")[FILL], 21000.0)
        self.assertEqual(col(res, "exit_reason")[FILL], engine_py.EXIT)
        tr = res.trades.iloc[0]
        self.assertEqual((tr["pnl"], tr["exit_contract"], tr["rolls"]), (20_000.0, "NQZ26", 0))
        self.assertEqual(col(res, "equity")[FILL + 1], 120_000.0)

    def test_a_pending_reversal_on_a_fill_row_without_prices(self):
        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def rev(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=where(close < 20999.0, 1.0, -1.0), when_in_position="reverse")
        res = quiet(rev.backtest, hand_chain(self.exit_rows()))
        self.assertEqual(col(res, "exit_price")[FILL], 21000.0)
        self.assertEqual(col(res, "exit_reason")[FILL], engine_py.REVERSE)
        self.assertEqual(col(res, "entry_price")[FILL], 21210.0)
        self.assertEqual(col(res, "position")[FILL], -1.0)
        tr = res.trades.iloc[0]
        self.assertEqual((tr["pnl"], tr["exit_contract"]), (20_000.0, "NQZ26"))
        self.assertEqual(res.open_trade["entry_contract"], "NQH27")

    def test_a_non_whole_contract_limit(self):
        """``max_contracts=2.5`` is refused on a futures strategy; and the broker truncates the cut all the same."""
        rules = AccountRules(calendar=CME, max_contracts=2.5)
        with self.assertRaisesRegex(ValueError, "max_contracts=2.5"):
            long_from_entry(bar="1h", size=contracts(3), account_rules=rules)
        import weir.orders as orders
        with mock.patch.object(orders, "_whole_contract_limit", lambda *a: None):
            s = long_from_entry(bar="1h", size=contracts(3), account_rules=rules)
        res = quiet(s.backtest, hand_chain(hand_case_rows()))
        pos = col(res, "position")
        self.assertEqual(pos[FILL], 2.0)
        self.assertTrue(np.all(pos == np.trunc(pos)))

    @python_reference
    def test_per_contract_margin_holds_its_dollars_across_a_roll(self):
        """Option A (owner, LUC-145): each rate is read at the held contract's own close, and divided by r at the
        roll's fill. Margin.per_contract(12,000, 10,000), long 1 NQ from 20,000 on $20,000.

        - The decision bar's maintenance is $10,000 (it was $9,900.99 at the next contract's close), and the level
          for the fill bar's step 0 is where equity on the OLD contract meets $10,000 at 21,000: (400,000 - 20,000)
          / (20 - 10,000 / 21,000), rounded up to the grid, 19,463.50.
        - After the legs (cash 19,800, avg 20,200), the level on the NEW contract is (404,000 - 19,800) / (20 - 10,000
          / 21,210), 19,673.8...: the fill bar's low of 19,676 doesn't reach it. Without the division by r the rate
          would stay at 21,000's, the level 19,678.5..., and the same low would liquidate."""
        rows = hand_case_rows(low_new=19676.0)
        m = Margin.per_contract(initial=12_000, maintenance=10_000)

        @strategy(futures=nq(), size=contracts(1), capital=20_000, margin=m)
        def s(open: P, high: P, low: P, close: P) -> Orders:   # no stop: only the margin level can close it
            return Orders(entry=1.0)

        def check():
            res = quiet(s.backtest, hand_chain(rows))
            maint, liq, pos = col(res, "maintenance"), col(res, "liq_price"), col(res, "position")
            assert abs(maint[DECIDE] - 10_000.0) < 1e-6, maint[DECIDE]
            old_level = (400_000.0 - 20_000.0) / (20.0 - 10_000.0 / 21_000.0)
            assert liq[DECIDE] == level_to_ticks(old_level, 1, 4, True) / 4, liq[DECIDE]
            assert pos[FILL] == 1.0, "liquidated on the fill bar"
            assert abs(maint[FILL] - 10_000.0) < 1e-6, maint[FILL]
            new_level = (404_000.0 - 19_800.0) / (20.0 - 10_000.0 / 21_210.0)
            assert liq[FILL] == level_to_ticks(new_level, 1, 4, True) / 4, liq[FILL]
        check()
        with mock.patch.object(engine_py.Broker, "_roll_rates", lambda self, r: None):
            with self.assertRaises(AssertionError):
                check()

    def test_a_live_reversal_on_the_decision_bar_names_both_contracts(self):
        """A reversal pending into a roll's fill: close NQZ26 at its open, enter short in NQH27."""
        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def rev(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=where(close < 20999.0, 1.0, -1.0), when_in_position="reverse")
        ch = hand_chain(hand_case_rows())
        res = quiet(rev.backtest, ch)
        _, steps = quiet(feed_live, rev, ch, table())
        orders_ = [(i["type"], i["side"], i["contract"], i["reason"]) for i in listed(steps[DECIDE])]
        self.assertEqual(orders_, [("market", -1, "NQZ26", "reverse"), ("market", -1, "NQH27", "entry"),
                                   ("market", -1, "NQZ26", "entry")])  # the last if only the old contract opens
        self.assertFalse(any(i["reason"] == "roll" for i in listed(steps[DECIDE])))
        # following them gives the backtest's fills: the close in NQZ26 at 21,000, the short in NQH27 at 21,210
        fills = [(f["kind"], f["contract"], f["price"]) for f in steps[FILL].expected_fills]
        self.assertEqual(fills, [("reverse", "NQZ26", 21000.0), ("entry", "NQH27", 21210.0)])
        self.assertEqual(col(res, "exit_price")[FILL], 21000.0)


# =====================================================================================================================
class Expiry(unittest.TestCase):
    def last_contract(self):
        """Z26 alone (no next contract), hourly from Thursday 17 December 12:30 Chicago: its deadline is Friday 18
        December 08:30, so the last bar that ends by then (07:00's: the bars start at the 17:00 session open) closes
        the position at its open; then no entry fills."""
        tb = table().iloc[[1]].reset_index(drop=True)
        times = grid("2026-12-17 12:30", "2026-12-18 07:30", US_H)
        out = []
        for i, t in enumerate(times):
            o = 20000.0 + 10 * i
            out.append((pd.Timestamp(int(t), unit="us", tz="UTC"), "NQZ26", o, o + 5, o - 5, o + 2, 1000.0))
        df = pd.DataFrame(out, columns=["t", "contract", "open", "high", "low", "close", "volume"])
        return wf.Chain(df, tb)

    def test_the_last_contract_expires(self):
        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def hold(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=1.0)
        res, w = caught(hold.backtest, self.last_contract())
        ex = res.futures.frame["_expire"].to_numpy()
        n = len(ex) - 1
        self.assertEqual(list(np.flatnonzero(ex)), [n])
        self.assertEqual(res.futures.frame.index[n].tz_convert(CHI_TZ).strftime("%d %H:%M"), "18 07:00")
        self.assertEqual(col(res, "exit_reason")[n], engine_py.EXPIRY)
        self.assertEqual(col(res, "exit_price")[n], 20000.0 + 10 * n)
        self.assertEqual(col(res, "position")[n], 0.0)
        self.assertEqual(res.trades["reason"].iloc[0], "expiry")
        self.assertTrue(np.isnan(col(res, "entry_price")[n]))
        self.assertEqual(sum(m.startswith("W0967: `hold`: 1 position closed at expiry") for m in w), 1)
        self.assertIn("W0967", weir.diagnostics.EXPLANATIONS)

    @python_reference
    def test_no_position_held_past_the_deadline_planted(self):
        """Planted bug: the expiry ignored, the position is held into the deadline."""
        with mock.patch.object(engine_py.Broker, "_expire_open", lambda self, o, out: None):
            @strategy(futures=nq(), size=contracts(1), capital=100_000)
            def hold(open: P, high: P, low: P, close: P) -> Orders:
                return Orders(entry=1.0)
            res = quiet(hold.backtest, self.last_contract())
        self.assertEqual(col(res, "position")[-1], 1.0)


# =====================================================================================================================
class AccountRulesAndRolls(unittest.TestCase):
    def rules(self, **kw):
        return AccountRules(calendar=CME, **kw)

    def test_roll_costs_count_toward_the_daily_loss(self):
        """A $1,000 daily loss and $600 of costs on each leg: the roll's costs reach the limit, so the new leg is
        flattened at the same open (reason account), after both legs (indivisible)."""
        rows = [two(flat(20000), flat(20000))] * len(HOURS)   # no carry: a factor of exactly 1, still two legs
        s = long_from_entry(bar="1h", account_rules=self.rules(daily_loss=DailyLoss(1000)),
                            roll_costs=Costs(commission_per_order=600.0))
        res = quiet(s.backtest, hand_chain(rows))
        self.assertEqual(col(res, "roll_new_price")[FILL], 20000.0)
        self.assertEqual(col(res, "exit_reason")[FILL], engine_py.ACCOUNT_EXIT)
        self.assertEqual(col(res, "position")[FILL], 0.0)
        self.assertAlmostEqual(col(res, "roll_cost")[FILL], 1200.0)
        # without the limit the same roll is held
        s = long_from_entry(bar="1h", roll_costs=Costs(commission_per_order=600.0))
        self.assertEqual(col(quiet(s.backtest, hand_chain(rows)), "position")[FILL], 1.0)

    def test_a_contract_limit_never_cuts_a_roll(self):
        rows = hand_case_rows()
        s = long_from_entry(bar="1h", size=contracts(2), account_rules=self.rules(max_contracts=2))
        res = quiet(s.backtest, hand_chain(rows))
        self.assertEqual(col(res, "position")[FILL], 2.0)
        self.assertEqual(col(res, "rule_cut").max(), 0.0)

    def test_a_flat_by_flatten_at_the_open_replaces_the_roll(self):
        """A flat-by at 08:00 Chicago: the 08:30 fill bar starts after it, so 0037 flattens at the open, in the old
        contract at its open, and no new leg is opened."""
        rows = hand_case_rows()
        s = long_from_entry(bar="1h", account_rules=self.rules(flat_by="09:00"))
        res = quiet(s.backtest, hand_chain(rows))
        reason = col(res, "exit_reason")
        k = int(np.flatnonzero(reason == engine_py.FLAT_TIME)[0])
        self.assertLessEqual(k, FILL)
        if k == FILL:
            self.assertEqual(col(res, "exit_price")[FILL], 21000.0)
            self.assertTrue(np.isnan(col(res, "roll_old_price")[FILL]))


# =====================================================================================================================
def random_chain(seed, *, carry=None, names_n=None, missing=0.03, bar="1h"):
    """2 to 5 contracts of NQ on hourly bars, carry positive, negative or zero, a few bars missing."""
    rng = np.random.default_rng(seed)
    tb = table("2026-06", "2028-06")
    n = int(rng.integers(2, 6)) if names_n is None else names_n
    names = list(tb["contract"][1:1 + n])
    lt = last_of(tb)
    end = pd.Timestamp(lt[names[-2]], unit="us", tz="UTC").tz_convert("America/Chicago") + pd.Timedelta(days=3)
    times = grid("2026-08-25 00:00", end.strftime("%Y-%m-%d %H:%M"), US_H)
    c = int(rng.choice([1100, -600, 0])) if carry is None else carry
    df = make_bars(times, names, rng, carry=c, last=lt)
    keep = np.array([0.0 + (1.0 - 0.0) * rng.random() >= missing for _ in range(len(df))])
    return wf.Chain(df[keep].reset_index(drop=True), tb)


def random_strategy(seed, reverse=None, **kw):
    rng = np.random.default_rng(10_000 + seed)
    k = int(rng.integers(3, 12))
    stop_k = 0.005 + (0.03 - 0.005) * rng.random()
    flip = bool(rng.random() < 0.5)
    reverse = flip if reverse is None else reverse
    kw = {"size": contracts(int(rng.integers(1, 4))), "capital": 1_000_000,
          "costs": Costs(commission_per_unit=2.5, slippage_ticks=int(rng.integers(0, 3))), **kw}

    @strategy(futures=nq(), **kw)
    def rs(t: Time, open: P, high: P, low: P, close: P) -> Orders:
        a = adjusted(close)
        up = a > ema(a, k)
        return Orders(entry=where(up, 1.0, -1.0) if reverse else where(up, 1.0, 0.0),
                      exit=a < ema(a, 2 * k) if not reverse else None,
                      stop=from_entry(-stop_k) if not reverse else as_traded(rolling_min(adjusted(low), k)),
                      target=from_entry(2 * stop_k) if not reverse else None,
                      when_in_position="reverse" if reverse else "ignore")
    return rs


def feed_live(program, chain, tb=None):
    lv = program.live(contracts=tb if tb is not None else chain_table(chain))
    outs = []
    for i in range(len(chain)):
        a, b = chain.starts[i], chain.starts[i + 1]
        bars = {chain.contracts[int(chain.k[j])]: {c: float(chain.values[c][j]) for c in wf.RAW} for j in range(a, b)}
        outs.append(lv.update(float(chain.times[i]), bars=bars))
    return lv, outs


def chain_table(chain):
    return pd.DataFrame({"contract": chain.contracts, "last_trade": chain.last_trade.astype(np.int64),
                         "first_notice": chain.first_notice})


class Invariants(unittest.TestCase):
    def test_on_random_chains(self):
        for seed in range(10):
            with self.subTest(seed=seed):
                ch = random_chain(seed)
                s = random_strategy(seed)
                res = quiet(s.backtest, ch)
                fr = res.futures.frame
                b = res.bars
                pos, cash, avg = col(res, "position"), col(res, "cash"), col(res, "avg_price")
                old, new, cost = col(res, "roll_old_price"), col(res, "roll_new_price"), col(res, "roll_cost")
                ropen = fr["_roll_old_open"].to_numpy()
                o = fr["open"].to_numpy()
                pv = 20.0
                for i in np.flatnonzero(~np.isnan(old)):
                    q = pos[i - 1]
                    self.assertNotEqual(q, 0.0)
                    eb = cash[i - 1] + q * pv * (ropen[i] - avg[i - 1])
                    # after both legs, before anything else on the bar: rebuild from the legs' outputs
                    side = 1.0 if q > 0 else -1.0
                    cash_after = (cash[i - 1] + q * pv * (old[i] - avg[i - 1]) - 2.5 * abs(q)
                                  + q * pv * (avg[i - 1] * fr["_roll"].iloc[i] - new[i]) - 2.5 * abs(q))
                    ea = cash_after + q * pv * (o[i] - avg[i - 1] * fr["_roll"].iloc[i])
                    self.assertAlmostEqual(ea, eb - cost[i], delta=1e-6 * max(1.0, abs(eb)))
                    self.assertTrue(side * (old[i] - ropen[i]) <= 0 and side * (new[i] - o[i]) >= 0)
                    if b["exit_price"].isna().iloc[i] and b["entry_price"].isna().iloc[i]:
                        self.assertEqual(pos[i], q)   # side and count unchanged by a roll
                # no position held on a bar ending past its contract's deadline
                k = fr["_contract"].to_numpy().astype(int)
                t = np.asarray((fr.index - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(1, "us"), dtype=np.int64)
                ends = t + US_H
                held = pos != 0.0
                self.assertFalse((held & (ends > ch.last_trade[k])).any())
                # the P&L identity: final equity = capital + Σ trade P&L + the open trade's mark
                eq = col(res, "equity")
                last = int(np.flatnonzero(~np.isnan(eq))[-1])
                open_val = eq[last] - cash[last] if res.open_trade is not None else 0.0
                open_val += (cash[last] - 1_000_000.0 - res.trades["pnl"].sum()) if res.open_trade is not None else 0
                if res.open_trade is None:
                    self.assertAlmostEqual(eq[last], 1_000_000.0 + res.trades["pnl"].sum(), delta=1e-4)
                # every fill at its own contract's open or inside its bar
                h, lo = fr["high"].to_numpy(), fr["low"].to_numpy()
                for name in ("entry_price", "exit_price"):
                    px = col(res, name)
                    m = ~np.isnan(px) & (np.isnan(ropen) | (name == "entry_price"))
                    slack = 0.25 * 2
                    self.assertTrue(((px[m] >= lo[m] - slack) & (px[m] <= h[m] + slack)).all())


class ExitBeforeZero(unittest.TestCase):
    """`exit_before=0` (§3.3): the backstop's session ends after the contract's deadline, so the deadline itself is the
    cutoff. A position the backstop can't roll before the deadline is closed by it, with a live order."""

    ENGINES = ("python", "rust") if weir.engine() == "rust" else ("python",)

    def chain(self, deadline, bar="1h", first_notice=None):
        """Z26 and H27 around Friday 18 December 2026; Z26's volume is always the larger, so the volume rule never
        fires. H27 trades on, and so does Z26 when the deadline is its first notice."""
        tb = table()
        i = tb.index[tb["contract"] == "NQZ26"][0]
        tb.loc[i, "last_trade"] = us("2026-12-21 10:00" if first_notice else deadline)
        if first_notice:
            tb.loc[i, "first_notice"] = us(deadline)
        times = grid("2026-12-14 00:00", "2026-12-22 00:00", wf._bar_us(bar))
        df = make_bars(times, ["NQZ26", "NQH27"], np.random.default_rng(5), last=last_of(tb))
        df["volume"] = np.where(df["contract"] == "NQZ26", 1000.0, 10.0)
        return tb, wf.Chain(df, tb)

    def steps(self, s, tb, ch, engine, every=7):
        """The live steps of ``s``, restored on the other engine now and then."""
        live, steps = s.live(contracts=tb, engine=engine), []
        for i in range(len(ch)):
            if i % every == 3:
                engine = self.ENGINES[i % len(self.ENGINES)]
                live = weir.load_state(s, live.state_bytes(), contracts=tb, engine=engine)
            bars = {ch.contracts[int(ch.k[j])]: {c: float(ch.values[c][j]) for c in wf.RAW}
                    for j in range(ch.starts[i], ch.starts[i + 1])}
            steps.append(quiet(live.update, float(ch.times[i]), bars=bars))
        return [x for x in steps if x is not None]  # None: a row the program doesn't get

    def runs(self, tb, ch, bar="1h"):
        """A long position always wanted: the backtest and the live steps, the same on both engines."""
        @strategy(futures=nq(wf.Roll.volume(exit_before=0), bar=bar), size=contracts(1), capital=1_000_000)
        def hold(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=1.0)
        out = []
        for engine in self.ENGINES:
            res = quiet(hold.backtest, ch, engine=engine)
            steps = self.steps(hold, tb, ch, engine)
            for c in ("position", "cash", "equity", "exit_reason"):
                np.testing.assert_array_equal(col(res, c), [s.values[c] for s in steps], c)
            out.append((res, steps))
        for res, steps in out[1:]:
            pd.testing.assert_frame_equal(res.bars, out[0][0].bars)
            self.assertEqual([s.intents for s in steps], [s.intents for s in out[0][1]])
            self.assertEqual([repr(s.roll) for s in steps], [repr(s.roll) for s in out[0][1]])  # a factor may be NaN
        return out[0]

    def at(self, res, when):
        return res.futures.frame.index.get_loc(pd.Timestamp(us(when), unit="us", tz="UTC"))

    def test_a_deadline_at_a_bars_end(self):
        """The backstop decides at the last bar ending by the deadline, too late to trade before it: the position is
        closed at that bar's open, the only order at the close before. The chain is in the next contract from the
        deadline's bar on, and the strategy enters again there."""
        for deadline, last, after in (("2026-12-18 10:00", "2026-12-18 09:00", "2026-12-18 10:00"),
                                      ("2026-12-18 16:00", "2026-12-18 15:00", "2026-12-20 17:00")):
            for notice in (False, True):
                with self.subTest(deadline=deadline, first_notice=notice):
                    res, steps = self.runs(*self.chain(deadline, first_notice=notice))
                    k, n = self.at(res, last), self.at(res, after)
                    self.assertEqual(n, k + 1)
                    self.assertEqual(list(res.trades["reason"]), ["expiry"])
                    self.assertEqual(col(res, "exit_reason")[k], engine_py.EXPIRY)
                    self.assertEqual(col(res, "exit_price")[k], res.futures.frame["open"].iloc[k])
                    self.assertEqual(steps[k - 1].intents, [{"type": "market", "side": -1, "qty": 1.0,
                                                             "reason": "expiry", "contract": "NQZ26"}])
                    self.assertIsNone(steps[k - 1].roll)
                    self.assertFalse(np.isnan(col(res, "equity")).any())
                    self.assertEqual(list(col(res, "position")[k - 1:n + 1]), [1.0, 0.0, 1.0])
                    r = res.futures.rolls.iloc[0]
                    self.assertEqual((r["reason"], int(r["filled_row"])), ("backstop", n))
                    self.assertEqual([(x["side"], x["contract"]) for x in listed(steps[k])], [(1, "NQH27")])

    def test_a_deadline_inside_a_bar(self):
        """The roll is decided at the last close before the deadline and fills at the open there, before it."""
        for deadline, bar, fill in (("2026-12-18 08:30", "1h", "2026-12-18 08:00"),
                                    ("2026-12-18 08:30", "1D", "2026-12-17 17:00")):
            with self.subTest(bar=bar):
                res, _ = self.runs(*self.chain(deadline, bar), bar=bar)
                self.assertEqual((len(res.trades), len(res.futures.rolls)), (0, 1))
                r = res.futures.rolls.iloc[0]
                self.assertEqual((r["reason"], int(r["filled_row"])), ("backstop", self.at(res, fill)))
                self.assertFalse(math.isnan(col(res, "roll_old_price")[int(r["filled_row"])]))

    def test_a_missing_last_bar(self):
        """Z26 has no 09:00 bar: the close is at its last close, on that row."""
        tb, _ = self.chain("2026-12-18 10:00")
        times = grid("2026-12-14 00:00", "2026-12-22 00:00", US_H)
        df = make_bars(times, ["NQZ26", "NQH27"], np.random.default_rng(5), last=last_of(tb))
        df["volume"] = np.where(df["contract"] == "NQZ26", 1000.0, 10.0)
        gone = (df["contract"] == "NQZ26") & (df["t"] == pd.Timestamp(us("2026-12-18 09:00"), unit="us", tz="UTC"))
        res, _ = self.runs(tb, wf.Chain(df[~gone].reset_index(drop=True), tb))
        k = self.at(res, "2026-12-18 09:00")
        self.assertEqual((col(res, "exit_reason")[k], col(res, "exit_price")[k]),
                         (engine_py.EXPIRY, res.futures.frame["close"].iloc[k - 1]))

    def test_random_chains(self):
        """No contract is held on a bar that starts at its deadline or later; the engines agree, and live gives the
        backtest."""
        expired = 0
        for seed in range(24):
            rng = np.random.default_rng(900 + seed)
            base = random_chain(seed, missing=0.05)
            tb = table("2026-06", "2028-06")
            tb["last_trade"] += int(rng.choice([0, -30, 90, 270, 450])) * 60_000_000  # 08:30, 08:00, 10:00, 13:00, 16:00
            last = last_of(tb)
            at = np.repeat(np.asarray(base.times, dtype=np.int64), np.diff(base.starts))
            df = pd.DataFrame({"t": pd.to_datetime(at, unit="us", utc=True),
                               "contract": [base.contracts[int(k)] for k in base.k],
                               **{c: base.values[c] for c in wf.RAW}})
            df = df[[t < last[c] for t, c in zip(at, df["contract"])]].reset_index(drop=True)
            ch = wf.Chain(df, tb)
            rule = [wf.Roll.volume(confirm=9, exit_before=0), wf.Roll.volume(exit_before=0),
                    wf.Roll.before_expiry(days=0, at="16:00", exit_before=0)][seed % 3]
            s = strategy(futures=nq(rule), size=contracts(1), capital=1_000_000)(random_strategy(seed).fn)
            with self.subTest(seed=seed):
                res = [quiet(s.backtest, ch, engine=e) for e in self.ENGINES]
                for other in res[1:]:
                    pd.testing.assert_frame_equal(res[0].bars, other.bars)
                f = res[0].futures.frame
                late = f.index.as_unit("us").asi8 >= np.asarray(ch.last_trade)[f["_contract"].to_numpy().astype(int)]
                self.assertFalse(((col(res[0], "position") != 0.0) & late).any())
                expired += res[0].futures.expired
                if seed < 6:
                    steps = self.steps(s, tb, ch, "python", every=300)
                    np.testing.assert_array_equal(col(res[0], "equity"), [x.values["equity"] for x in steps])
        self.assertGreater(expired, 5)

    def test_the_saved_file_keeps_its_cutoffs(self):
        """The engines cap the cutoff themselves: a program's text and fingerprint are what they were."""
        f = nq(wf.Roll.volume(exit_before=0))
        stage = wf.ChainStage(f, *wf.table_arrays(wf.program_table(f)))
        for k in range(1, 5):
            self.assertEqual(stage.session_cutoff(k) - stage.deadline[k], 7.5 * US_H)
            self.assertEqual(stage.cutoff(k), stage.deadline[k])


class BatchLiveReplay(unittest.TestCase):
    def test_batch_equals_live_and_replay(self):
        for seed in range(4):
            with self.subTest(seed=seed):
                ch = random_chain(100 + seed)
                kw = {} if seed % 2 == 0 else {"roll_costs": Costs(commission_per_unit=1.0, slippage_ticks=1),
                                                "roll_fill": "spread"}
                s = random_strategy(seed, **kw)
                res = quiet(s.backtest, ch)
                lv, steps = quiet(feed_live, s, ch)
                vals = pd.DataFrame([x.values for x in steps if x is not None])
                self.assertEqual(len(vals), len(res.bars))
                cols = list(res.bars.columns)
                np.testing.assert_array_equal(vals[cols].to_numpy(), res.bars[cols].to_numpy())
                rep = quiet(s.backtest, lv.log)
                np.testing.assert_array_equal(rep.bars.to_numpy(), res.bars.to_numpy())
                pd.testing.assert_frame_equal(rep.trades, res.trades)
                again = wf.run(s.futures, lv.chain)
                stage = ["_roll", "_roll_old_open", "_contract", "_margin_close", "_expire"]
                np.testing.assert_array_equal(again.frame[stage].to_numpy(), lv.log[stage].to_numpy())

    def test_live_intents_and_fills_name_contracts(self):
        rows = hand_case_rows()
        ch = hand_chain(rows)
        s = long_from_entry(costs=Costs(commission_per_unit=2.5))
        lv, steps = quiet(feed_live, s, ch, table())
        dec = steps[DECIDE]
        self.assertEqual(dec.roll["from"], "NQZ26")
        legs = [i for i in listed(dec) if i["reason"] == "roll"]
        self.assertEqual([(x["side"], x["contract"]) for x in legs], [(-1, "NQZ26"), (1, "NQH27")])
        self.assertTrue(all("contract" in i for i in listed(dec)))
        fills = [f for f in steps[FILL].expected_fills if f["kind"] == "roll"]
        self.assertEqual([(f["contract"], f["price"], f["qty"]) for f in fills],
                         [("NQZ26", 21000.0, -1.0), ("NQH27", 21210.0, 1.0)])
        self.assertEqual(steps[FILL].contract, "NQH27")
        spread = long_from_entry(roll_costs=Costs(commission_per_unit=1.0), roll_fill="spread")
        _, steps = quiet(feed_live, spread, ch, table())
        legs = [i for i in listed(steps[DECIDE]) if i["reason"] == "roll"]
        self.assertEqual(len(legs), 1)
        self.assertEqual((legs[0]["type"], legs[0]["contract"], legs[0]["to"]), ("calendar_spread", "NQZ26", "NQH27"))

    def test_a_resting_entry_is_listed_at_its_level_in_the_next_contract(self):
        """D5: a pending level moves with the roll. On the decision bar the entry is named in the next contract, so its
        price is that contract's: a buy stop 100 above Z26's 21,000 is one at 21,311 on H27, which opens at 21,210,
        not one at 21,100, which would fill there. The level listed is the one the broker holds after the roll."""
        tb, seen = table(), 0
        for factor_row in ((21000.0, 21210.0), (21000.0, 20907.25)):  # carry above and below 0
            rows = hand_case_rows()
            z, h = factor_row
            rows[DECIDE], rows[FILL] = two(flat(z), flat(h)), two(flat(z), flat(h))
            rows[FILL + 1:] = [two(flat(z), flat(h))] * len(rows[FILL + 1:])
            ch = hand_chain(rows)
            for side, kind in itertools.product((1.0, -1.0), ("stop", "limit", "stop_limit")):
                @strategy(futures=nq(), size=contracts(1), capital=100_000)
                def rest(open: P, high: P, low: P, close: P) -> Orders:
                    there = close == 21000.0
                    now = there & ~lag(there, 1)
                    far = close + side * 100.25
                    level = {"stop": weir.stop(far), "limit": weir.limit(close - side * 100.25),
                             "stop_limit": weir.stop_limit(far, far)}[kind]
                    return Orders(entry=where(now, side, 0.0), entry_type=level)
                for engine in ("python", "rust") if weir.engine() == "rust" else ("python",):
                    with self.subTest(kind=kind, side=side, to=h, engine=engine):
                        live = rest.live(contracts=tb, engine=engine)
                        steps = [quiet(live.update, float(ch.times[i]),
                                       bars={ch.contracts[int(ch.k[j])]: {c: float(ch.values[c][j]) for c in wf.RAW}
                                             for j in range(ch.starts[i], ch.starts[i + 1])}) for i in range(len(ch))]
                        (it, old), after = listed(steps[DECIDE]), steps[FILL].values
                        self.assertEqual((it["type"], it["contract"], it["valid"]), (kind, "NQH27", "both_open"))
                        self.assertEqual((old["type"], old["contract"], old["valid"]), (kind, "NQZ26", "only_old_open"))
                        self.assertEqual(old["price"], 21000 + (1 if kind != "limit" else -1) * side * 100.25)
                        held = [after[c] for c in ("entry_stop", "entry_limit") if not math.isnan(after[c])]
                        self.assertEqual([it[k] for k in ("price", "limit") if k in it], held)
                        self.assertLess(abs(held[0] - h * (z + (1 if kind != "limit" else -1) * side * 100.25) / z), 0.25)
                        self.assertEqual(steps[FILL].expected_fills, [])
                        seen += 1
        self.assertGreaterEqual(seen, 12)

    def both(self, s, rows, tb=None, chain=None):
        """The steps of ``s`` on ``rows`` (or ``chain``), on each engine."""
        ch = hand_chain(rows) if chain is None else chain
        for engine in ("python", "rust") if weir.engine() == "rust" else ("python",):
            live = s.live(contracts=table() if tb is None else tb, engine=engine)
            yield [quiet(live.update, float(ch.times[i]),
                         bars={ch.contracts[int(ch.k[j])]: {c: float(ch.values[c][j]) for c in wf.RAW}
                               for j in range(ch.starts[i], ch.starts[i + 1])}) for i in range(len(ch))]

    def test_a_rolled_position_lists_its_levels_in_the_next_contract(self):
        """§4.1 step 4: the stop and target act in the new contract from the roll's open on, so they are listed there on
        the decision bar, at the levels the broker holds after the roll. The old contract's are marked as ending."""
        seen = 0
        for side, h in itertools.product((1.0, -1.0), (21113.0, 20907.25)):
            rows = hand_case_rows()
            rows[DECIDE], rows[FILL] = two(flat(20800, 21000), flat(h)), two(flat(21000), flat(h))
            for kind in ("levels", "trail", "breakeven", "spread"):
                kw = {"roll_costs": Costs(slippage_ticks=1), "roll_fill": "spread"} if kind == "spread" else {}

                @strategy(futures=nq(), size=contracts(2), capital=1_000_000, **kw)
                def s(open: P, high: P, low: P, close: P) -> Orders:
                    stop = {"trail": trail(1500.25)}.get(kind, 20000.0 - side * 1501.0)
                    return Orders(entry=side, stop=stop, target=20000.0 + side * 3333.25, frozen=True,
                                  breakeven=Breakeven(from_entry(0.001), offset=-1200.5) if kind == "breakeven" else None)
                for steps in self.both(s, rows):
                    dec, after = steps[DECIDE], steps[FILL].values
                    found = {v: {x["reason"]: x for x in listed(dec) if x.get("valid") == v}
                              for v in ("until_roll", "after_roll")}
                    for why in ("stop", "target"):
                        old, new = (found[v][why] for v in ("until_roll", "after_roll"))
                        self.assertEqual((old["contract"], old["price"]), ("NQZ26", dec.values[why]))
                        self.assertEqual(new["contract"], "NQH27")
                        if (kind, why) == ("trail", "stop"):  # the fill bar's close can only tighten it (§9.1)
                            self.assertTrue(0 <= side * (after[why] - new["price"]) < 20)
                        else:
                            self.assertEqual(new["price"], after[why])
                        self.assertNotEqual(old["price"], new["price"])
                        self.assertEqual((new["side"], new["qty"], new["type"]), (old["side"], old["qty"], old["type"]))
                        seen += 1
                    self.assertEqual({x["valid"] for x in listed(dec) if x["reason"] == "roll"}, {"both_open"})
                    self.assertTrue(all("valid" not in x for x in listed(steps[FILL])))
        self.assertGreaterEqual(seen, 32)

    def test_an_exit_that_replaces_the_roll_lists_nothing_else(self):
        @strategy(futures=nq(), size=contracts(1), capital=1_000_000)
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=1.0, stop=from_entry(-0.1), exit=close == 21000.0)
        for steps in self.both(s, hand_case_rows()):
            self.assertEqual(listed(steps[DECIDE]), [{"type": "market", "side": -1, "reason": "exit", "contract": "NQZ26"}])

    def test_the_account_level_after_the_roll_is_an_estimate(self):
        """The rules' level depends on the prices and costs the roll fills at. At opens equal to the closes and with no
        costs the estimate is the level the broker then holds, to a tick; the intent says it is one."""
        rules = AccountRules(calendar=CME, daily_loss=DailyLoss(30_000))
        s = long_from_entry(size=contracts(2), bar="1h", account_rules=rules)
        for steps in self.both(s, hand_case_rows()):
            old, new = (next(x for x in listed(steps[DECIDE]) if x["reason"] == "account" and x["valid"] == v)
                        for v in ("until_roll", "after_roll"))
            self.assertEqual((old["contract"], new["contract"], new["estimate"]), ("NQZ26", "NQH27", True))
            self.assertNotIn("estimate", old)
            self.assertLessEqual(abs(new["price"] - steps[FILL].values["rule_level"]), 0.25)
            self.assertGreater(abs(new["price"] - old["price"]), 200)

    def expiring(self, names):
        """Hourly bars into Z26's last hour (08:30 on 18 December), H27 with closes but no open after the decision."""
        out = []
        for h in range(-15, 9):
            t = pd.Timestamp(us("2026-12-18 00:00") + h * US_H, unit="us", tz="UTC")
            if h != -8:  # 16:00: between two sessions
                out += [(t, n, *((21000.0,) * 4 if n == "NQZ26" else (math.nan,) * 3 + (21210.0,)), 10.0) for n in names]
        return pd.DataFrame(out, columns=["t", "contract", "open", "high", "low", "close", "volume"])

    def test_an_expiry_is_ordered(self):
        """§3.3: decided at the close before the last bar, filled at its open. With no next contract the close lists it
        as the only order. With a roll still waiting it is for an open of the old contract alone: if both open, the
        position rolls."""
        tb = table()
        last = tb[tb["contract"].isin(["NQU26", "NQZ26"])].reset_index(drop=True)

        @strategy(futures=nq(), size=contracts(1), capital=1_000_000)
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=1.0, stop=from_entry(-0.1))
        want = {"type": "market", "side": -1, "qty": 1.0, "reason": "expiry", "contract": "NQZ26"}
        for names, t in ((["NQZ26"], last), (["NQZ26", "NQH27"], tb)):
            for steps in self.both(s, None, t, wf.Chain(self.expiring(names), t)):
                at = next(i for i, x in enumerate(steps) if any(f["kind"] == "expiry" for f in x.expected_fills))
                if len(names) == 1:
                    self.assertEqual(listed(steps[at - 1]), [want])
                else:
                    self.assertEqual([(x["reason"], x["valid"]) for x in listed(steps[at - 1])], [
                        ("stop", "until_roll"), ("roll", "both_open"), ("roll", "both_open"),
                        ("expiry", "only_old_open"), ("stop", "after_roll")])
                    self.assertEqual(steps[at - 1].roll["orders"]["only_old_open"], [want])
                self.assertNotIn("expiry", [x["reason"] for x in listed(steps[at - 2])])
                after = [x["contract"] for step in steps[at:] for x in listed(step)]
                if len(names) == 1:
                    self.assertEqual(after, [])            # nothing more to trade
                else:                                      # the next contract, on its first open
                    self.assertEqual(set(after), {"NQH27"})
                    self.assertTrue(all("valid" not in x for step in steps[at:] for x in listed(step)))

    def reversal(self, rows):
        """Long one Z26; a reversal is decided on the roll's decision bar."""
        @strategy(futures=nq(), size=contracts(1), capital=1_000_000)
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=where(close == 21000.0, -1.0, where(close == 19990.0, 1.0, 0.0)), when_in_position="reverse")
        return self.both(s, rows)

    def test_a_reversal_while_only_the_new_contract_opens(self):
        """The old contract has no bar for two rows: nothing trades there, in the backtest or by the orders."""
        rows = hand_case_rows()
        rows[FILL] = rows[FILL + 1] = {"NQH27": flat(21210)}
        want = [("market", -1, "NQZ26", "reverse", None), ("market", -1, "NQH27", "entry", "both_open"),
                ("market", -1, "NQZ26", "entry", "only_old_open")]
        for steps in self.reversal(rows):
            for k in (DECIDE, FILL, FILL + 1):
                self.assertEqual([(x["type"], x["side"], x["contract"], x["reason"], x.get("valid"))
                                  for x in listed(steps[k])], want, k)
            self.assertEqual([len(x.expected_fills) for x in steps[FILL:]], [0, 0, 2])
            self.assertEqual([(f["kind"], f["contract"]) for f in steps[FILL + 2].expected_fills],
                             [("reverse", "NQZ26"), ("entry", "NQH27")])

    def test_a_reversal_while_only_the_old_contract_opens(self):
        """It turns round in the old contract, and the new position's roll is listed next."""
        rows = hand_case_rows()
        rows[FILL] = {"NQZ26": flat(21000)}
        for steps in self.reversal(rows):
            self.assertEqual([(f["kind"], f["contract"]) for f in steps[FILL].expected_fills],
                             [("reverse", "NQZ26"), ("entry", "NQZ26")])
            self.assertEqual(steps[FILL].values["position"], -1.0)
            legs = [(x["side"], x["contract"], x["valid"]) for x in listed(steps[FILL]) if x["reason"] == "roll"]
            self.assertEqual(legs, [(1, "NQZ26", "both_open"), (-1, "NQH27", "both_open")])

    def test_the_account_level_after_a_roll_with_no_factor(self):
        """Nothing gives the distance between the contracts before they open, so the order has no price: it is the old
        level + the new open - the old open. Here 19,000 + 20,200 - 20,000, and the position is sold there."""
        rules = AccountRules(calendar=CME, max_drawdown=MaxDrawdown(20_000, trail="none"))

        @strategy(futures=nq(roll=wf.Roll.before_expiry(days=1)), size=contracts(1), capital=100_000, bar="1h",
                  account_rules=rules)
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=1.0)
        tb = table()
        times = pd.date_range("2026-12-17 16:00", "2026-12-17 22:00", freq="1h", tz="UTC")
        raw = [(t, "NQZ26", *flat(20000), 10.0) for t in times]
        first = [(t, "NQH27", 20200.0, 20200.0, 18900.0, 20200.0, 10.0) for t in times[-1:]]
        ch = wf.Chain(pd.DataFrame(raw + first, columns=["t", "contract", "open", "high", "low", "close", "volume"]), tb)
        for steps in self.both(s, None, tb, ch):
            at = next(i for i, x in enumerate(steps) if any(f["kind"] == "roll" for f in x.expected_fills))
            before = steps[at - 1]
            self.assertTrue(math.isnan(before.roll["factor"]))
            old, new = [x for x in listed(before) if x["reason"] == "account"]
            self.assertEqual((old["price"], old["valid"]), (19000.0, "until_roll"))
            self.assertEqual((new["price"], new["valid"], new["estimate"], new["contract"]),
                             (None, "after_roll", True, "NQH27"))
            last = steps[at].expected_fills[-1]
            self.assertEqual((last["kind"], last["price"]), ("account", old["price"] + 20200 - 20000))

    def test_a_restored_live_object_lists_the_same_orders(self):
        tb = table()
        ch = wf.Chain(self.expiring(["NQZ26", "NQH27"]), tb)
        s = long_from_entry()
        engines = ("python", "rust") if weir.engine() == "rust" else ("python",)
        for steps in self.both(s, None, tb, ch):
            live = s.live(contracts=tb, engine=engines[0])
            for i in range(len(ch)):
                live = weir.load_state(s, live.state_bytes(), contracts=tb, engine=engines[i % len(engines)])
                step = quiet(live.update, float(ch.times[i]), bars={ch.contracts[int(ch.k[j])]: {
                    c: float(ch.values[c][j]) for c in wf.RAW} for j in range(ch.starts[i], ch.starts[i + 1])})
                self.assertEqual((step.intents, step.roll), (steps[i].intents, steps[i].roll))
                again = weir.load_state(s, live.state_bytes(), contracts=tb, engine=engines[i % len(engines)])
                self.assertEqual({k: v for k, v in (again.roll or {}).items() if k not in ("legs", "orders")},
                                 {k: v for k, v in (step.roll or {}).items() if k not in ("legs", "orders")})

    def test_carried_legs_are_listed_again(self):
        rows = hand_case_rows()
        rows[FILL] = {"NQZ26": flat(21000)}            # no new open: the fill waits (W0969)
        ch = hand_chain(rows)
        _, steps = quiet(feed_live, long_from_entry(), ch, table())
        self.assertEqual(steps[FILL].roll["carried"], 1)
        self.assertEqual(len([i for i in listed(steps[FILL]) if i["reason"] == "roll"]), 2)

    def test_signals_live(self):
        @signal(futures=nq())
        def ret(t: Time, close: P) -> Ratio:
            return adjusted(close) / lag(adjusted(close), 1)
        ch = random_chain(7)
        batch = quiet(ret.backtest, ch)
        lv, outs = quiet(feed_live, ret, ch)
        got = np.array([o for o in outs if o is not None], dtype=np.float64)
        np.testing.assert_array_equal(got, np.asarray(batch, dtype=np.float64))
        np.testing.assert_array_equal(np.asarray(ret.backtest(lv.log), dtype=np.float64), got)

    def test_a_pushed_action_is_refused(self):
        """The chain's rolls are the only actions, also when nothing uses the adjusted price."""
        @strategy(futures=nq(), size=contracts(1), capital=1_000_000)
        def unread(t: Time, open: P, high: P, low: P, close: P) -> Orders:
            a = adjusted(close)  # noqa: F841
            return Orders(entry=1.0)

        @strategy(futures=nq(), size=contracts(1), capital=1_000_000)
        def read(t: Time, open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=where(adjusted(close) / lag(adjusted(close), 1) > 0.0, 1.0, 0.0))
        for s in (unread, read):
            with self.assertRaisesRegex(ValueError, "actions are the chain's rolls"):
                s.live(contracts=table()).event("actions", known_at=us("2026-12-10"), effective=us("2026-12-10"), split=2.0)

    def test_an_adjusted_price_nothing_uses(self):
        """The strategy runs as it does without the line: a backtest, live, its log, a sweep, and a signal."""
        def rules(unused):
            @strategy(futures=nq(), size=contracts(1), capital=1_000_000)
            def s(t: Time, open: P, high: P, low: P, close: P) -> Orders:
                if unused:
                    adjusted(close)
                return Orders(entry=where(close > open, 1.0, -1.0), stop=from_entry(-0.002))
            return s

        @signal(futures=nq())
        def sig(t: Time, close: P) -> P:
            adjusted(close)
            return close
        with_it, without = rules(True), rules(False)
        for seed in (3, 8):
            ch = random_chain(seed)
            want = quiet(without.backtest, ch).bars
            lv, _ = quiet(feed_live, with_it, ch)
            for got in (quiet(with_it.backtest, ch), quiet(with_it.backtest, ch, engine="python"),
                        quiet(with_it.backtest, lv.log)):
                pd.testing.assert_frame_equal(got.bars, want, check_exact=True)
            rows = [quiet(weir.sweep, lambda k, s=s: s, ch, grid={"k": [1]}, workers=1) for s in (with_it, without)]
            pd.testing.assert_frame_equal(*(r.table.drop(columns="fingerprint") for r in rows), check_exact=True)
            self.assertEqual(len(quiet(sig.backtest, ch)), len(want))

    def test_mnq_is_one_tenth_of_nq(self):
        ch = random_chain(21, names_n=3)
        df = pd.DataFrame({"t": pd.to_datetime(ch.t.astype(np.int64), unit="us", utc=True),
                           "contract": ["M" + ch.contracts[k] for k in ch.k],
                           **{c: ch.values[c] for c in wf.RAW}})
        mini = wf.Chain(df, table("2026-06", "2028-06", spec=wf.MNQ))
        s = random_strategy(3, reverse=True, costs=Costs())
        a = quiet(s.backtest, ch)
        b = quiet(s.with_futures(nq(spec=wf.MNQ)).backtest, mini)
        self.assertGreater(len(a.trades), 3)
        self.assertGreater(a.trades["rolls"].sum(), 0)
        np.testing.assert_array_equal(a.trades["entry_price"], b.trades["entry_price"])
        np.testing.assert_array_equal(a.trades["exit_price"], b.trades["exit_price"])
        np.testing.assert_allclose(b.trades["pnl"], a.trades["pnl"] / 10.0, rtol=1e-12)


# =====================================================================================================================
class Refusals(unittest.TestCase):
    def rules(self, open: P, high: P, low: P, close: P) -> Orders:
        return Orders(entry=1.0)

    def test_refused(self):
        def make(**kw):
            def fn(open: P, high: P, low: P, close: P) -> Orders:
                return Orders(entry=1.0)
            return strategy(**kw)(fn)
        with self.assertRaisesRegex(ValueError, "capacity"):
            make(futures=nq(), capacity=Capacity(max_participation=0.1))
        with self.assertRaisesRegex(ValueError, "borrow_pct"):
            make(futures=nq(), borrow_pct=5.0)
        with self.assertRaisesRegex(ValueError, "whole"):
            make(futures=nq(), size=contracts(1.5))
        with self.assertRaises(WeirError) as cm:
            make(futures=nq(), roll_fill="spread")
        self.assertEqual(cm.exception.codes, ["W0242"])
        with self.assertRaisesRegex(ValueError, "needs a futures chain"):
            make(roll_costs=Costs())
        with self.assertRaisesRegex(ValueError, "needs a futures chain"):
            make(margin=Margin.per_contract(initial=1000, maintenance=900))
        with self.assertRaisesRegex(ValueError, "roll_fill"):
            make(futures=nq(), roll_fill="calendar")
        # design 0038, phase 3 lifts the rest: IR text, saving, the Rust engine and snapshots
        s = make(futures=nq())
        self.assertTrue(s.ir.to_text().startswith("weir-ir 26\n"))
        self.assertTrue(s.saved_ir().startswith("weir-ir 26\n"))
        ch = hand_chain(hand_case_rows())
        np.testing.assert_array_equal(quiet(s.backtest, ch, engine="rust").bars.to_numpy(),
                                      quiet(s.backtest, ch, engine="python").bars.to_numpy())
        lv = s.live(contracts=table())
        self.assertIsInstance(lv.state_bytes(), bytes)

    def test_live_checks_before_any_change(self):
        lv = long_from_entry().live(contracts=table())
        t = us("2026-12-10 04:30")
        with self.assertRaisesRegex(KeyError, "isn't in the contract table"):
            lv.update(t, bars={"NQX99": {"open": 1, "high": 1, "low": 1, "close": 1, "volume": 1}})
        with self.assertRaisesRegex(ValueError, "off NQ's tick grid"):
            lv.update(t, bars={"NQZ26": {"open": 1.1, "high": 2, "low": 1, "close": 1, "volume": 1}})
        self.assertEqual(lv.stage.row, -1)


# =====================================================================================================================
class PlantedBugs(unittest.TestCase):
    """Each bug is patched in, the check that should catch it fails, and the patch is reverted. The bugs are the
    Python reference engine's (``python_reference``); Rust == Python is checked in ``test_futures_rust.py``."""

    def setUp(self):
        patch = mock.patch("weir.compiler._engine", lambda engine=None, ir=None: None)
        patch.start()
        self.addCleanup(patch.stop)

    def hand(self, **kw):
        """§4.2's hand case with the stop frozen at the fill (19,600), so only the roll moves it."""
        return quiet(long_from_entry(frozen=True, **kw).backtest, hand_chain(hand_case_rows()))

    def check_hand(self, res):
        assert col(res, "stop")[FILL] == 19796.0, "stop"
        assert abs(col(res, "avg_price")[FILL] - 20200.0) < 1e-6, "avg"
        eq0 = col(res, "cash")[DECIDE] + 20.0 * (21000.0 - 20000.0)
        assert abs(col(res, "equity")[FILL] - eq0) < 1e-6, "equity"

    def caught(self, target, attr, new, check):
        with mock.patch.object(target, attr, new):
            with self.assertRaises(AssertionError):
                check()
        check()   # reverted: passes again

    def test_levels_not_rescaled(self):
        orig = engine_py.Broker._roll_level
        self.caught(engine_py.Broker, "_roll_level", lambda self, x, r, up: x,
                    lambda: self.check_hand(self.hand()))
        del orig

    def test_levels_rescaled_by_the_difference(self):
        def diff(self, x, r, up):
            return x if math.isnan(x) else self._round_level(self._price(x) + 210.0, up)
        self.caught(engine_py.Broker, "_roll_level", diff, lambda: self.check_hand(self.hand()))

    def test_cash_adjustment_left_out(self):
        orig = engine_py.Broker._money_move

        def legs(self, r, old_open, o, out):
            q = self.qty
            self.cash += self._money_move(q, old_open)
            self._rescale(r, True)
            out[self.o_roll], out[self.o_roll + 1], out[self.o_roll + 2] = old_open, o, 0.0
            return True
        self.caught(engine_py.Broker, "_roll_legs", legs, lambda: self.check_hand(self.hand()))
        del orig

    def test_old_leg_at_the_new_open(self):
        orig = engine_py.Broker._roll_legs
        self.caught(engine_py.Broker, "_roll_legs", lambda self, r, oo, o, out: orig(self, r, o, o, out),
                    lambda: self.check_hand(self.hand()))

    def test_roll_costs_on_one_leg_only(self):
        orig = engine_py.Broker._rc_comm

        def check():
            res = self.hand(size=contracts(2), roll_costs=Costs(commission_per_unit=1.0))
            assert col(res, "roll_cost")[FILL] == 4.0
            eq0 = col(res, "cash")[DECIDE] + 40.0 * (21000.0 - 20000.0)
            assert abs(col(res, "equity")[FILL] - (eq0 - 4.0)) < 1e-6
        calls = {"n": 0}

        def one(self, q, px):
            calls["n"] += 1
            return orig(self, q, px) if calls["n"] % 2 else 0.0
        self.caught(engine_py.Broker, "_rc_comm", one, check)

    def test_gap_through_the_stop_ignored(self):
        def check():
            res = quiet(long_from_entry().backtest, hand_chain(hand_case_rows(fill_old=19500.0)))
            assert col(res, "exit_price")[FILL] == 19500.0
        self.caught(engine_py, "tv_exit_fill", lambda *a, **k: (None, 0.0), check)

    def test_best_or_stop_limit_rounding(self):
        """A buy stop-limit with limit = stop keeps limit = stop after the roll; rounding the limit as a plain limit
        (down) would put it below its stop."""
        rows = hand_case_rows()

        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def sl(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=where((close >= 20999.0) & (close <= 21001.0), 1.0, 0.0),
                          entry_type=stop_limit(30001.25, 30001.25))

        def check():
            res = quiet(sl.backtest, hand_chain(rows))
            assert col(res, "entry_limit")[FILL] == col(res, "entry_stop")[FILL]
        orig = engine_py.Broker._rescale

        def bad(self, r, held):
            trig, lim = self.pend_trigger, self.pend_limit
            orig(self, r, held)
            if not math.isnan(lim):
                self.pend_limit = self._roll_level(lim, r, False)
        self.caught(engine_py.Broker, "_rescale", bad, check)

    def test_roll_leg_written_to_an_exit_slot(self):
        orig = engine_py.Broker._roll_legs

        def bad(self, r, oo, o, out):
            ok = orig(self, r, oo, o, out)
            out[5], out[6] = out[self.o_roll], engine_py.ROLL
            return ok

        def check():
            res = self.hand()
            assert np.isnan(col(res, "exit_price")).all()
            assert len(res.trades) == 0
        self.caught(engine_py.Broker, "_roll_legs", bad, check)

    def test_stage_columns_taken_from_the_program_on_replay(self):
        ch = hand_chain(hand_case_rows())
        s = long_from_entry()
        lv, steps = quiet(feed_live, s, ch, table())

        def check():
            rep = quiet(s.backtest, lv.log)
            assert rep.bars["roll_old_price"].iloc[FILL] == 21000.0
        orig = wf.replay

        def bad(program, frame, cols, eng=None):   # the old leg's price from the program's own `open`, not the log's
            f = frame.copy()
            m = f["_roll_old_open"].notna()
            f.loc[m, "_roll_old_open"] = f.loc[m, "open"]
            return orig(program, f, cols, eng)
        self.caught(wf, "replay", bad, check)


if __name__ == "__main__":
    unittest.main()
