"""Live orders of a strategy with account rules, in three rare places.

- **``step.on_close`` lists every flat-by close.** When a futures position was stopped out at a roll's
  open, the bar's only exit column was taken: the close of the position opened after it was in no column, and the order
  was missing. Checked against the broker itself, on random data too.
- **The README's sums for a day whose last bar is missing** give the limits the engine uses on the next bar.
- **An open through the account rules' stop on a roll's bar**: the backtest rolls, then closes in the new contract.
"""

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
from test_futures import CME, nq  # noqa: E402
from test_futures_roll import FILL, P, feed_live, flat, hand_chain, two  # noqa: E402
from test_trades_after_account_close import bar, frame, kinds, program  # noqa: E402
from test_trades_at_rolls import gapped_chain  # noqa: E402
from weir import (Costs, Orders, Price, Ratio, Time, adjusted, contracts, ema, engine_py, from_entry, lag,  # noqa: E402
                  limit, strategy, where)
from weir.account_rules import AccountRules, DailyLoss, MaxDrawdown  # noqa: E402
from weir.orders import Strategy  # noqa: E402

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
FLAT = {"type": "market_on_close", "reason": "flat_time"}


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def fed(s, df, engine):
    live, steps = s.live(engine=engine), []
    for t, r in zip(df.index, df.to_dict("records")):
        steps.append(quiet(live.update, **r, _t=t))
    return steps


def fed_chain(s, chain, engine):
    make = type(s).live
    with mock.patch.object(type(s), "live", lambda self, **k: make(self, engine=engine, **k)):
        return quiet(feed_live, s, chain)[1]


# --- the flat-by close ---------------------------------------------------------------------------------------------
def roll_day(low=21000):
    """Long NQZ26 at 20,500; it opens at 19,500 on the roll's bar, through the stop, and an entry fills in NQH27."""
    return hand_chain([two(flat(20500), flat(20700)), two(flat(20500), flat(20700)), two(flat(20500), flat(20700)),
                       two(flat(20500), flat(20700)), two(flat(19500), (21000, 21000, low, low)),
                       two(flat(19500), flat(21000)), two(flat(19500), flat(21000))])


def buyer(flat_by, fill_bar=False, **rules):
    @strategy(futures=nq(), size=contracts(1), capital=100_000, bar="1h",
              account_rules=AccountRules(calendar=CME, flat_by=flat_by, **rules))
    def buy(open: P, high: P, low: P, close: P) -> Orders:
        return Orders(entry=1.0, entry_type=limit(close + 1_000.0), stop=from_entry(-0.02), exits_on_fill_bar=fill_bar)
    return buy


class FlatBy(unittest.TestCase):
    def test_on_a_rolls_bar(self):
        """The roll's bar runs from 08:30 to 09:30 Chicago time. With 10:00 the next bar would end too late."""
        for engine in ENGINES:
            for flat_by, closes in (("10:00", [FLAT]), ("12:00", [])):
                with self.subTest(engine, flat_by=flat_by):
                    step = fed_chain(buyer(flat_by), roll_day(), engine)[FILL]
                    self.assertEqual(kinds(step), ["stop", "entry"] + ["unknown"] * len(closes))
                    self.assertEqual(step.values["position"], 0.0 if closes else 1.0)
                    self.assertEqual(step.on_close, closes)

    def test_a_position_that_ended_inside_the_bar_needs_no_order(self):
        """Its own stop closed it before the close: nothing is left for the rule."""
        for engine in ENGINES:
            step = fed_chain(buyer("10:00", fill_bar=True), roll_day(low=20000), engine)[FILL]
            self.assertEqual((kinds(step), step.on_close), (["stop", "entry", "unknown"], []))

    def test_an_account_stop_at_the_bars_last_price_is_not_taken_for_it(self):
        """The new position hits the drawdown limit at 20,950, which is also the bar's close: an order that worked
        inside the bar, with or without a flat-by time later on."""
        for engine in ENGINES:
            for flat_by in (None, "12:00"):
                step = fed_chain(buyer(flat_by, max_drawdown=MaxDrawdown(21_000)), roll_day(low=20950), engine)[FILL]
                self.assertEqual((kinds(step), step.values["rule_fill"]), (["stop", "entry", "unknown"], 20950.0))
                self.assertEqual(step.on_close, [])

    def test_every_close_the_broker_makes_is_listed(self):
        """Random futures chains and random bars: ``on_close`` lists a flat-by close exactly where the broker makes one,
        and both engines list the same."""
        made, made_by = [], engine_py.Broker._flat_close

        def watched(broker, c, t, out):
            held = broker.qty
            made_by(broker, c, t, out)
            made.append(held != 0.0 and broker.qty == 0.0)

        def check(steps, seed):
            hidden = 0
            with_prices = [s for s in steps if s is not None and not math.isnan(s.values["equity"])]
            self.assertEqual(len(with_prices), len(made))
            for i, (s, close) in enumerate(zip(with_prices, made)):
                self.assertEqual(FLAT in s.on_close, close, (seed, i, kinds(s)))
                hidden += close and "unknown" in kinds(s)
            return hidden
        found, closes = [0, 0], 0  # hidden closes, on bars and on chains
        for seed in range(150):
            s, data = random_futures(seed) if seed % 3 == 0 else random_bars(seed)
            run = fed_chain if seed % 3 == 0 else fed
            made.clear()
            with mock.patch.object(engine_py.Broker, "_flat_close", watched):
                steps = run(s, data, "python")
            found[seed % 3 == 0] += check(steps, seed)
            closes += sum(made)
            for engine in ENGINES[1:]:
                self.assertEqual([x and x.on_close for x in run(s, data, engine)], [x and x.on_close for x in steps])
        self.assertGreater(closes, 500)
        self.assertGreater(found[1], 0)
        self.assertEqual(found[0], 0)  # without a roll the rules let no entry follow another exit on such a bar


def random_futures(seed):
    rng = np.random.default_rng(seed)
    rules = AccountRules(calendar=CME, flat_by=str(rng.choice(["10:00", "12:00", "14:00"])),
                         daily_loss=DailyLoss(1_500) if seed % 2 else None)
    d = float(rng.choice([0.0005, 0.001, 0.005]))
    target = from_entry(2 * d) if seed % 4 == 0 else None

    @strategy(futures=nq(), bar="1h", size=contracts(1), capital=1_000_000, account_rules=rules)
    def s(t: Time, open: P, high: P, low: P, close: P) -> Orders:
        side = where(adjusted(close) > ema(adjusted(close), 4), 1.0, -1.0)
        return Orders(entry=side, entry_type=limit(where(side > 0, close + 30.0, close - 30.0)),
                      exits_on_fill_bar=seed % 5 == 0, stop=from_entry(-d), target=target)
    return s, gapped_chain(seed)


def random_bars(seed):
    """Hourly bars, some missing and some blank. The borrow breaks the daily limit at some days' last close."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("2024-01-02", periods=480, freq="1h", tz="UTC")
    t = t[rng.random(len(t)) > 0.04]
    n = len(t)
    c = 1000 + rng.normal(0, 2, n).cumsum()
    o = np.r_[c[0], c[:-1]] + rng.normal(0, 1, n)
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c) + rng.random(n), "low": np.minimum(o, c) - rng.random(n),
                       "close": c, "sig": rng.choice([1.0, -1.0], n), "moc": rng.random(n) < 0.05}, index=t)
    df.iloc[rng.random(n) < 0.02, :4] = np.nan
    resting = seed % 3 == 1

    def fn(open: Price, high: Price, low: Price, close: Price, sig: Ratio, moc: Ratio) -> Orders:
        more = {"entry_type": limit(where(sig > 0, close + 1.0, close - 1.0))} if resting else {
            "when_in_position": "reverse"}
        if seed % 7 == 0:
            more["exit_on_close"] = lag(moc, 1) == 1.0
        return Orders(entry=sig, stop=from_entry(-0.01), exits_on_fill_bar=seed % 4 == 0, **more)
    rules = AccountRules(calendar="24/7", flat_by=["01:30", "05:00", "20:00"][seed % 3 if seed % 5 else 0],
                         daily_loss=DailyLoss(30.0))
    return Strategy(fn, "p", size=contracts(10), capital=50_000.0, bar="1h", borrow_pct=float(rng.choice([500, 3000])),
                    account_rules=rules), df


# --- the README's sums ---------------------------------------------------------------------------------------------
class MissingLastBar(unittest.TestCase):
    """README, "The day's last bar is missing": the two limits, from the last close's equity."""

    def test_the_sums_are_the_engines(self):
        start, loss, dd = 50_000.0, 1_500.0, 2_000.0
        higher = same = capped = 0
        for trail in ("eod", "intraday", "none"):
            for lock_at in ("start", None, 50_500.0):
                rules = AccountRules(calendar="24/7", daily_loss=DailyLoss(loss),
                                     max_drawdown=MaxDrawdown(dd, trail=trail, lock_at=lock_at))
                s = program(rules=rules, borrow=None, costs=Costs(commission_per_unit=1.0))
                for gain in (-20.0, 5.0, 80.0, 180.0):
                    df = frame([bar(18000, sig=1), bar(18000), *[bar(18000 + gain)] * 2], "2024-01-02 19:00")
                    df.index = [*df.index[:3], pd.Timestamp("2024-01-03 00:00", tz="UTC")]  # no 22:00 and 23:00
                    for engine in ENGINES:
                        with self.subTest(trail, lock_at=lock_at, gain=gain, engine=engine):
                            *_, last, new = fed(s, df, engine)
                            equity, old = last.values["equity"], last.evaluation["dd_threshold"]
                            threshold = old
                            if trail == "eod":
                                cap = {"start": start, None: math.inf}.get(lock_at, lock_at)
                                threshold = max(old, min(equity - dd, cap))
                            self.assertEqual(new.evaluation["day"], last.evaluation["day"] + 1)
                            self.assertAlmostEqual(new.evaluation["dd_threshold"], threshold)
                            self.assertAlmostEqual(new.evaluation["daily_floor"], equity - loss)
                            limit_ = max(threshold, equity - loss)
                            stop = 18000.0 - (last.values["cash"] - limit_) / (10.0 * 2.0)  # the commission is paid
                            self.assertAlmostEqual(new.evaluation["level"], stop)
                            higher += threshold > old
                            same += threshold == old
                            capped += trail == "eod" and lock_at is not None and threshold == cap
        self.assertGreater(min(higher, same, capped), 0)

    def test_the_account_fails_there(self):
        """1,500 up at the last close: the threshold goes from 48,000 to 49,500, and the backtest stops there."""
        s = program(rules=AccountRules(calendar="24/7", max_drawdown=MaxDrawdown(2_000)), borrow=None)
        df = frame([bar(18000, sig=1), bar(18000), bar(18075), bar(18075, 18075, 17950, 18000)], "2024-01-02 19:00")
        df.index = [*df.index[:3], pd.Timestamp("2024-01-03 00:00", tz="UTC")]
        for engine in ENGINES:
            *_, last, new = fed(s, df, engine)
            self.assertEqual((last.evaluation["dd_threshold"], last.evaluation["level"]), (48_000.0, 17_900.0))
            self.assertEqual([(f["kind"], f["price"]) for f in new.expected_fills], [("account", 17_975.0)])
            self.assertEqual(new.evaluation["state"], "failed")


# --- the account rules' stop on a roll's bar -----------------------------------------------------------------------
class AccountStopAtARoll(unittest.TestCase):
    def test_the_backtest_rolls_then_closes(self):
        """The README says so. The strategy's own stop closes in the old contract, with nothing rolled."""
        chain = hand_chain([two(flat(20500), flat(20700))] * 4 + [two(flat(19500), flat(19700))] * 3)

        def hold(**kw):
            rules = AccountRules(calendar=CME, max_drawdown=MaxDrawdown(10_000))

            @strategy(futures=nq(), size=contracts(1), capital=100_000, bar="1h", account_rules=rules,
                      roll_costs=Costs(commission_per_order=50.0))
            def h(open: P, high: P, low: P, close: P) -> Orders:
                return Orders(entry=1.0, **kw)
            return h
        for engine in ENGINES:
            *_, before, step, _, _ = fed_chain(hold(), chain, engine)
            stops = [(x["contract"], x["price"], x["valid"]) for x in before.intents if x["reason"] == "account"]
            self.assertEqual(stops, [("NQZ26", 20000.0, "until_roll")])  # Z26 opens at 19,500, through it
            self.assertEqual([(f["kind"], f["contract"], f["price"]) for f in step.expected_fills],
                             [("roll", "NQZ26", 19500.0), ("roll", "NQH27", 19700.0), ("account", "NQH27", 19700.0)])
            self.assertEqual(step.values["roll_cost"], 100.0)
            step = fed_chain(hold(stop=from_entry(-0.02)), chain, engine)[FILL]
            self.assertEqual([(f["kind"], f["contract"], f["price"]) for f in step.expected_fills],
                             [("stop", "NQZ26", 19500.0)])


if __name__ == "__main__":
    unittest.main()
