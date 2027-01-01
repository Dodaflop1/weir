"""Design 0031, phase 2: measured costs fed back by hand. Simulated fills only."""

import dataclasses
import math
import os
import re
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
import weir.reconcile as R  # noqa: E402
from reconcile_mutants import mutant  # noqa: E402
from test_reconcile import ROUND_TRIP, fill, flip_log, hand, hand_ids, hand_log, quiet, record  # noqa: E402
from weir import Capacity, Costs, Orders, Price, Ratio, Volume, strategy, units  # noqa: E402
from weir.reconcile import SimBroker, reconcile  # noqa: E402
from weir.run import program as programs  # noqa: E402


def setUpModule():
    patch = mock.patch("socket.socket", side_effect=AssertionError("the reconciliation opened a socket"))
    patch.start()
    unittest.addModuleCleanup(patch.stop)


def flips(costs=None, **kw):
    @strategy(name="flips", size=units(100), sleeves=8, costs=costs or Costs(slippage=0.01), **kw)
    def rules(open: Price, high: Price, low: Price, close: Price, go: Ratio) -> Orders:
        return Orders(entry=go, when_in_position="reverse")
    return rules


def capped(impact=0.02, participation=0.1):
    @strategy(name="capped", size=units(1000), sleeves=8, costs=Costs(slippage=0.01), capital=1e7,
              capacity=Capacity(max_participation=participation, impact=impact))
    def rules(open: Price, high: Price, low: Price, close: Price, volume: Volume, go: Ratio) -> Orders:
        return Orders(entry=weir.where(go > 0.0, 1.0, 0.0), exit=go < 0.0)
    return rules


def capped_log(sessions=25, seed=0):
    """Eight stocks from $2 to $20 (a decade, as the bull flag's), with volumes from thin to deep."""
    names = list("ABCDEFGH")
    df = flip_log(sessions, 6, names)
    rng = np.random.default_rng(seed)
    who = np.array([names.index(i) for i in df.index.get_level_values(1)])
    price = np.round(np.geomspace(2.0, 20.0, 8), 2)[who]
    volume = np.round(10.0 ** rng.uniform(3.6, 6.0, len(df)))
    return df.assign(open=price, high=price, low=price, close=price, volume=volume)


def check_impact(R):
    """§6: the fit gives back ``k`` and ``s0``, in price units, on prices spread over a decade."""
    s, df = capped(), capped_log()
    prop = R.reconcile(s, df, R.SimBroker(0.017, impact=0.035).fills(s, df)).costs()
    t = prop.table
    assert abs(t.loc["slippage", "estimate"] - 0.017) < 1e-9, t
    assert abs(t.loc["impact", "estimate"] - 0.035) < 1e-9, t


def check_floor(R):
    s, df = flips(), flip_log(25)
    prop = quiet(R.reconcile, s, df, R.SimBroker(-0.02, tail="normal", noise=0.001).fills(s, df)).costs()
    assert prop.table.loc["slippage", "estimate"] < -0.019
    assert prop.costs.slippage == 0.0 and prop.table.loc["slippage", "proposed"] == 0.0
    assert "floored at 0" in prop.table.loc["slippage", "note"] and "floored at 0" in prop.provenance


def ticked(costs=None):
    @strategy(name="ticked", size=units(100), sleeves=3, costs=costs or Costs(slippage_ticks=1))
    def rules(open: Price(tick=0.01), high: Price(tick=0.01), low: Price(tick=0.01), close: Price(tick=0.01),
              go: Ratio) -> Orders:
        return Orders(entry=go, when_in_position="reverse")
    return rules


def check_ticks(R):
    s, df = ticked(), flip_log(25)
    prop = R.reconcile(s, df, R.SimBroker(0.0213, session_sd=0.001).fills(s, df)).costs()
    assert (prop.costs.slippage_ticks, prop.costs.slippage, prop.costs.half_spread_ticks) == (3, 0.0, 0), prop.costs
    assert prop.table.loc["slippage", "proposed"] == 0.03 and prop.table.loc["slippage", "current"] == 0.01


def check_nothing_written(R):
    """§6: the strategy, its costs and its fingerprint are what they were, until it is built again."""
    s, df = flips(), flip_log(25)
    before = programs.fingerprint(s), repr(s.costs), s.ir.to_text()
    prop = R.reconcile(s, df, R.SimBroker(0.04).fills(s, df)).costs()
    assert (programs.fingerprint(s), repr(s.costs), s.ir.to_text()) == before
    assert programs.fingerprint(flips(prop.costs)) != before[0]


class Proposals(unittest.TestCase):
    def test_the_upper_bound(self):
        s, df = flips(), flip_log(30)
        rec = reconcile(s, df, SimBroker(0.03, session_sd=0.006, tail="t3", noise=0.01, seed=1).fills(s, df))
        prop, plain = rec.costs(), rec.costs(pick="estimate")
        row = prop.table.loc["slippage"]
        mean, se, n = R._mean(rec.orders["session"][rec.orders["a"].notna()], rec.orders["q_real"].dropna()[rec.orders["a"].notna()],
                              rec.orders["a"].dropna())
        self.assertEqual((row["estimate"], row["proposed"], n), (mean, mean + R._t(30, 0.95) * se, 30))
        self.assertAlmostEqual(R._t(30, 0.95), 1.699127, places=6)
        self.assertGreater(row["proposed"], row["estimate"])
        self.assertEqual((prop.costs.slippage, prop.costs.half_spread, prop.capacity), (row["proposed"], 0.0, None))
        self.assertEqual(plain.costs.slippage, mean)
        self.assertIn("not the upper bound", plain.provenance)
        self.assertLess(rec.costs(level=0.8).costs.slippage, prop.costs.slippage)

    def test_the_other_fields_stay(self):
        s = flips(Costs(commission_per_unit=0.005, commission_per_order=1.0, slippage=0.004, half_spread=0.006))
        df = flip_log(25)
        prop = reconcile(s, df, SimBroker(0.03).fills(s, df)).costs()
        self.assertAlmostEqual(prop.costs.slippage, 0.03, places=12)
        self.assertEqual(dataclasses.replace(prop.costs, slippage=0.0), Costs(commission_per_unit=0.005, commission_per_order=1.0))
        self.assertEqual(prop.table.loc["half_spread", ["current", "proposed"]].tolist(), [0.006, 0.0])
        self.assertIn("no quotes", prop.table.loc["half_spread", "note"])

    def test_percent_costs_become_an_amount(self):
        """A constant per unit stands for the whole move (§10): the strategy's percents go to 0, and the table says so.
        Where a percent explains the fills better, the note says that."""
        s = flips(Costs(slippage_pct=0.1))
        df = flip_log(25)
        rec = reconcile(s, df, SimBroker().fills(s, df))   # filled as the model: 0.1% of prices from 50 to 150
        prop = rec.costs()
        self.assertEqual((prop.costs.slippage_pct, prop.table.loc["slippage_pct", "current"]), (0.0, 0.1))
        self.assertRegex(prop.table.loc["slippage", "note"], r"^a percent of the price, 0\.1%, is closer")
        flat = reconcile(s, df, SimBroker(0.03).fills(s, df)).costs()
        self.assertEqual(flat.table.loc["slippage", "note"], "")

    def test_quotes_split_the_spread(self):
        s, df = flips(), flip_log(25)
        rec = reconcile(s, df, SimBroker(0.03, half_spread=0.012, session_sd=0.001).fills(s, df))
        prop = rec.costs()
        self.assertAlmostEqual(prop.costs.half_spread, 0.012, places=12)
        self.assertAlmostEqual(prop.costs.half_spread + prop.costs.slippage, rec.costs().estimates.loc["all", "high"], places=12)
        self.assertIn("half spread 0.012", prop.provenance)
        # one execution without a quote: nothing to split by
        cells = [dict(zip(R.FILL_COLUMNS, c)) for c in rec.fills._cells()]
        cells[0]["bid"] = ""
        prop = reconcile(s, df, record(cells)).costs()
        self.assertEqual(prop.costs.half_spread, 0.0)
        self.assertIn("not every fill", prop.table.loc["half_spread", "note"])
        # a spread wider than what was paid
        prop = reconcile(s, df, SimBroker(0.003, half_spread=0.012).fills(s, df)).costs()
        self.assertEqual((prop.costs.slippage, round(prop.costs.half_spread, 12)), (0.0, 0.012))

    def test_whole_ticks_rounded_up(self):
        check_ticks(R)
        s, df = ticked(), flip_log(25)
        prop = reconcile(s, df, SimBroker(0.02).fills(s, df)).costs()   # two ticks exactly, not three
        self.assertEqual(prop.costs.slippage_ticks, 2)
        ticked(prop.costs)

    def test_a_price_improvement_is_floored(self):
        check_floor(R)

    def test_nothing_is_written(self):
        check_nothing_written(R)

    def test_by_group(self):
        s, df = flips(), flip_log(25)
        rec = reconcile(s, df, SimBroker({"A": 0.02, "B": 0.05, "C": 0.11}).fills(s, df))
        prop = rec.costs(by="instrument")
        self.assertTrue(np.allclose(prop.estimates.loc[["A", "B", "C"], "a"], [0.02, 0.05, 0.11], atol=1e-12))
        self.assertAlmostEqual(prop.costs.slippage, 0.06, delta=0.002)
        # a group with too few fills has its counts and no number
        few = rec.costs(by="instrument", min_fills=250)
        self.assertTrue(few.estimates.loc[["A", "B", "C"], "a"].isna().all())
        self.assertGreater(few.estimates.loc["A", "fills"], 100)
        self.assertGreater(few.costs.slippage, 0.0)

    def test_the_comment(self):
        s, df = flips(), flip_log(25)
        f = SimBroker(0.03, session_sd=0.006, book="paper").fills(s, df)
        rec = reconcile(s, df, f)
        prop = rec.costs()
        self.assertRegex(prop.provenance, re.compile(
            r"^# measured 2024-01-02\.\.2024-01-26 \(25 sessions, \d+ fills, book \"paper\"\): slippage 0\.0\d+ per unit,\n"
            r"#   95% upper 0\.0\d+ \(estimate \+ t\(24\) x session-bootstrap SE, 10000 resamples, seed 0\);\n"
            rf"#   fills sha256 {f.sha256[:16]}; weir\.reconcile 1$"))
        self.assertEqual(prop.provenance, reconcile(s, df, f).costs().provenance)

    def test_it_can_be_pasted(self):
        s, df = flips(), flip_log(25)
        prop = reconcile(s, df, SimBroker(0.03, session_sd=0.006).fills(s, df)).costs()
        there = {}
        exec(f"from weir import Costs\n{prop.provenance}\ncosts = {prop.costs!r}", there)  # noqa: S102
        self.assertEqual(there["costs"], prop.costs)

    def test_options(self):
        s, df = flips(), flip_log(2)
        rec = reconcile(s, df, SimBroker(0.03).fills(s, df))
        for kw in (dict(pick="median"), dict(level=0.5), dict(level=1.0), dict(by="hour")):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                rec.costs(**kw)


class TooFew(unittest.TestCase):
    def rec(self, sessions, bars=8):
        s, df = flips(), flip_log(sessions, bars)
        return reconcile(s, df, SimBroker(0.03, session_sd=0.001).fills(s, df))

    def test_sessions(self):
        rec = self.rec(19)
        with self.assertRaises(weir.WeirError) as e:
            rec.costs()
        self.assertEqual(e.exception.codes, ["W0945"])
        self.assertRegex(str(e.exception), r"\d+ fills in 19 sessions are too few")
        with self.assertWarnsRegex(weir.WeirWarning, "^W0945: .* 19 sessions"):
            prop = rec.costs(force=True)
        self.assertRegex(prop.provenance, r"W0945: .*\(forced\)")
        self.assertGreater(prop.costs.slippage, 0.0)
        self.assertEqual(rec.costs(min_sessions=19).costs, prop.costs)

    def test_fills(self):
        s = flips()
        df = flip_log(25)
        rec = reconcile(s, df, SimBroker(0.03).fills(s, df))
        with self.assertRaises(weir.WeirError):
            rec.costs(min_fills=len(rec.orders) + 1)

    def test_one_session_or_none(self):
        with self.assertRaises(weir.WeirError):
            self.rec(1).costs(force=True)
        s, df = flips(), flip_log(25)
        with self.assertRaises(weir.WeirError):
            quiet(reconcile, s, df, record([])).costs(force=True)

    def test_enough(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", weir.WeirWarning)
            self.rec(20).costs()


class RoundTrip(unittest.TestCase):
    def test_the_proposal_closes_the_gap(self):
        """The planted truth, reconciled again under the proposed costs: the mean error is inside its interval of 0 (with
        ``pick="estimate"``), and slightly below 0 with the upper bound, by design."""
        df = flip_log(40)
        truth = dict(adverse=0.031, session_sd=0.006, tail="t3", noise=0.008)
        first = reconcile(flips(), df, SimBroker(**truth, seed=1).fills(flips(), df))
        for pick in ("estimate", "upper"):
            again = flips(first.costs(pick=pick).costs)
            rec = reconcile(again, df, SimBroker(**truth, seed=2).fills(again, df))
            o = rec.orders[rec.orders["err"].notna()]
            mean, se, n = R._mean(o["session"], o["q_real"], o["err"])
            wide = 2 * R._t(n, 0.975) * se   # two samples' noise: the proposal's and the new one's
            self.assertLess(abs(mean), wide)
            if pick == "upper":
                self.assertLess(mean, high)
            high = mean
        # and before the proposal the model was plainly wrong
        o = first.orders[first.orders["err"].notna()]
        mean, se, n = R._mean(o["session"], o["q_real"], o["err"])
        self.assertGreater(mean, 3 * R._t(n, 0.975) * se)


class AgainstCapacity(unittest.TestCase):
    def test_impact_is_recovered(self):
        check_impact(R)

    def test_with_noise_inside_its_interval(self):
        """Per seed, ``k`` and ``s0`` within their one-sided bounds, each on both sides (so 90% of the time)."""
        s, df = capped(), capped_log()
        inside = {"slippage": 0, "impact": 0}
        with mock.patch.object(R, "RESAMPLES", 500):
            for seed in range(60):
                rec = reconcile(s, df, SimBroker(0.017, impact=0.035, session_sd=0.002, tail="t3", noise=0.004,
                                                 seed=seed).fills(s, df))
                t = rec.costs().table
                for name, truth in (("slippage", 0.017), ("impact", 0.035)):
                    inside[name] += t.loc[name, "low"] <= truth <= t.loc[name, "high"]
        for name, n in inside.items():
            self.assertLessEqual(abs(n / 60 - 0.9), 3 * math.sqrt(0.9 * 0.1 / 60), name)

    def test_the_proposal_has_both(self):
        s, df = capped(), capped_log()
        prop = reconcile(s, df, SimBroker(0.017, impact=0.035, session_sd=0.001).fills(s, df)).costs()
        self.assertEqual(prop.capacity.max_participation, 0.1)
        self.assertEqual((prop.capacity.impact, prop.costs.slippage),
                         (prop.table.loc["impact", "high"], prop.table.loc["slippage", "high"]))
        self.assertIn("impact 0.03", prop.provenance)
        self.assertEqual(prop.table.loc["impact", "current"], 0.02)

    def test_one_participation_cant_be_fitted(self):
        """The same part of every bar: a constant and a square root can't be told apart, so ``k`` stays."""
        s, df = capped(), capped_log().assign(open=5.0, high=5.0, low=5.0, close=5.0, volume=20_000.0)
        prop = reconcile(s, df, SimBroker(0.017, impact=0.02).fills(s, df)).costs()
        self.assertEqual((prop.capacity.impact, prop.table.loc["impact", "note"]), (0.02, "kept: not measured"))
        self.assertAlmostEqual(prop.costs.slippage, 0.017, places=9)
        self.assertIn("kept, not measured", prop.provenance)

    def test_the_table(self):
        """The real fill rate is the planted chance in every bin, and the model's is 0021's cap."""
        s, df = capped(), capped_log(60)
        rec = quiet(reconcile, s, df, SimBroker(0.017, impact=0.035, fill_prob=0.7, seed=3).fills(s, df))
        t = rec.capacity
        self.assertEqual(list(t.index), ["0-1%", "1-2%", "2-5%", "5-10%"])
        self.assertEqual(int(t["orders"].sum()), int((rec.orders["q_model"] > 0).sum()))
        for name, r in t.iterrows():
            n = r["orders"]
            self.assertAlmostEqual(r["real_missed"], 0.3, delta=4 * math.sqrt(0.21 / n))
            self.assertAlmostEqual(r["fill_real"] / r["fill_model"], 1.0 - r["real_missed"], delta=0.12)
            self.assertGreater(r["a"], r["a_model"])
        self.assertEqual(t.loc["0-1%", "fill_model"], 1.0)
        self.assertLess(t.loc["5-10%", "fill_model"], 1.0)
        self.assertIn("## Against the capacity model", rec.to_markdown())
        self.assertIsNone(reconcile(flips(), flip_log(1), SimBroker().fills(flips(), flip_log(1))).capacity)

    def test_more_than_the_cap_allowed(self):
        s, df = capped(), capped_log(2)
        cells = [dict(zip(R.FILL_COLUMNS, c)) for c in SimBroker(0.017).fills(s, df)._cells()]
        m = R._Model(s, df)
        cut = {o.base for o in m.orders.values() if o.fills and o.reason == "entry" and abs(o.fills[0].qf) < 1000.0}
        for c in cells:
            if c["order_id"].split(".")[0] in cut:
                c["qty"] = "1000"
        rec = quiet(reconcile, s, df, record(cells))
        self.assertEqual(rec.outcomes["over"], len(cut))
        self.assertGreater(len(cut), 3)
        self.assertGreater(rec.capacity.loc["5-10%", "over"], 0.0)


class Commissions(unittest.TestCase):
    def rates(self, paid):
        log = hand_log(ROUND_TRIP)
        ids, t = hand_ids(log)
        rows = [fill(ids["entry"] + ".0", "buy", 100, "10.51", t[1], "1", commission=paid[0]),
                fill(ids["exit"] + ".0", "sell", 60, "10.79", t[3], "2", commission=paid[1])]
        return quiet(reconcile, hand, log, record(rows)).commissions

    def test_which_rate(self):
        for paid, good in ((("35", "21"), "commission_per_unit"), (("1.051", "0.6474"), "commission_pct"),
                           (("1", "1"), "commission_per_order")):
            t = self.rates(paid)
            self.assertEqual(list(t.index[t["reproduces"]]), [good], t)
        t = self.rates(("0.35", "0.21"))
        self.assertAlmostEqual(t.loc["commission_per_unit", "implied"], 0.0035, places=12)
        self.assertEqual(t["current"].tolist(), [0.0, 0.005, 0.0])
        self.assertFalse(self.rates(("5", "0.1"))["reproduces"].any())

    def test_none_given(self):
        s, df = flips(), flip_log(1)
        self.assertIsNone(reconcile(s, df, SimBroker(commission=None).fills(s, df)).commissions)


class PlantedBugs(unittest.TestCase):
    def caught(self, check, *edits):
        with self.assertRaises((AssertionError, ValueError, KeyError)):
            check(mutant(*edits))

    def test_the_intercept_as_a_fraction_of_the_price(self):
        self.caught(check_impact, ('_impact_fit(fit["session"], fit["q_real"], fit["a"], x[fit.index], seed)',
                                   '_impact_fit(fit["session"], fit["q_real"], fit["a"] / fit["raw"], '
                                   'x[fit.index] / fit["raw"], seed)'))

    def test_a_negative_bound_proposed(self):
        self.caught(check_floor, ("        if value < 0.0:\n", "        if False:\n"))

    def test_ticks_rounded_down(self):
        self.caught(check_ticks, ("ticks = math.ceil(dec(value) / tick - Fraction(1, 10 ** 9))",
                                  "ticks = math.floor(dec(value) / tick)"))

    def test_the_proposal_written_into_the_strategy(self):
        self.caught(check_nothing_written, (
            "    return ProposedCosts(Costs(**values), capacity, frame,",
            "    rec.program.costs = Costs(**values)\n    return ProposedCosts(Costs(**values), capacity, frame,"))

    def test_the_checks_pass_without_them(self):
        for check in (check_impact, check_floor, check_ticks, check_nothing_written):
            check(mutant())


if __name__ == "__main__":
    unittest.main()
