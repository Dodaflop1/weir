"""A market order that waits for the next open is listed again after every row without prices.

The backtest fills it at the next open with prices, however many rows without them come first. A live account that
cancels what is no longer listed must see it on each of those rows. An account rule's close was dropped from
``step.intents``: a cost taken at a close breaks a limit, the close waits for the next open, and after a row without
prices only the stop at the account's level was listed.

``Scan`` checks every waiting market order (entries, exits, reversals, ``session_close``, account and flat-by closes) of
random strategies against what fills, on both engines, live and restored; ``Portfolios`` a portfolio's orders.
"""

import csv
import glob
import math
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

from test_trades_after_account_close import ENGINES, bar, frame, live_run, program, quiet  # noqa: E402
from lost_ids import besides_ids  # noqa: E402
from weir import (Bool, Capacity, Costs, Margin, Orders, Price, Ratio, Time, Volume, Weights, contracts,  # noqa: E402
                  from_entry, limit, load_state, portfolio, session_close, stop, units, where)
from weir.account_rules import AccountRules, DailyLoss, MaxDrawdown  # noqa: E402
from weir.orders import Strategy  # noqa: E402

nan = math.nan
BLANK = bar(nan, nan, nan, nan)


def waits(rules, sig=0.0, blanks=3):
    """Short ten at 18,000, down 965 at the day's last close, where an hour's borrow (41) breaks a limit of 1,000. Then
    rows without prices, and one with."""
    rows = [bar(18000, sig=-1), bar(18000, 18048.25, 18000, 18048.25, sig=sig), *[BLANK] * blanks, bar(18060), bar(18060)]
    return program(rules=rules), frame(rows)


RULES = {"daily": {"daily_loss": DailyLoss(1000)}, "daily that fails": {"daily_loss": DailyLoss(1000, fails=True)},
         **{f"drawdown, {t}": {"max_drawdown": MaxDrawdown(1000, trail=t)} for t in ("none", "eod", "intraday")}}


class Hand(unittest.TestCase):
    CLOSE = [{"type": "market", "side": 1, "qty": 10.0, "reason": "account"}]

    def test_listed_until_it_fills(self):
        for name, kw in RULES.items():
            s, df = waits(AccountRules(calendar="24/7", **kw))
            for e in ENGINES:
                b = quiet(s.backtest, df, engine=e).bars
                self.assertEqual((b["exit_reason"].iat[5], b["exit_price"].iat[5]), (8.0, 18060.0), name)
                for restore in (False, True):
                    live = s.live(engine=e)
                    for i, (t, r) in enumerate(zip(df.index, df.to_dict("records"))):
                        if restore:
                            live = load_state(s, live.state_bytes(), engine=e)
                        step = quiet(live.update, **r, _t=t)
                        if 1 <= i <= 4:
                            self.assertEqual(besides_ids(step.intents), self.CLOSE, (name, e, restore, i))
                    self.assertEqual(step.intents, [])

    def test_with_a_reversal_waiting_too(self):
        """The reversal is the order, as before: it closes the position and opens the other. The backtest does both
        at that open."""
        s, df = waits(AccountRules(calendar="24/7", daily_loss=DailyLoss(1000)), sig=1)
        steps = live_run(s, df)
        for i in range(1, 5):
            self.assertEqual(besides_ids(steps[i].intents), [{"type": "market", "side": 1, "reason": "entry"}])
        self.assertEqual([f["kind"] for f in steps[5].expected_fills], ["account", "entry"])

    def test_past_the_flat_by_time(self):
        """Both rules close it: the broken limit comes first."""
        s, df = waits(AccountRules(calendar="24/7", daily_loss=DailyLoss(1000), flat_by="12:00"))
        df.index = pd.date_range("2024-01-02 09:00", periods=len(df), freq="1h", tz="UTC")
        for step in live_run(s, df)[2:5]:
            self.assertEqual(besides_ids(step.intents), self.CLOSE)

    def test_a_close_whose_price_overflows(self):
        """``test_account_rules``' case 23: it is tried again at the next open, so it is listed for it."""
        M = float(2 ** 53)
        P = Price(tick=1.0)

        def fn(open: P, high: P, low: P, close: P, sig: Ratio) -> Orders:
            return Orders(entry=sig)
        s = Strategy(fn, "far", size=contracts(1, point_value=1.0), capital=50_000.0, bar="1h",
                     costs=Costs(slippage_ticks=1), account_rules=AccountRules(calendar="24/7", daily_loss=DailyLoss(1001)))
        rows = [bar(M - 1000, sig=-1), bar(M - 1000, M, M - 1100, M - 1050), bar(M, M, M - 60, M - 50),
                bar(M - 1050)]
        steps = live_run(s, frame(rows, "2024-01-02 20:00")[["open", "high", "low", "close", "sig"]])
        for step in steps[1:3]:  # the second row's open is too high to fill at, too
            self.assertEqual(besides_ids(step.intents), [{"type": "market", "side": 1, "qty": 1.0, "reason": "account"}])
        self.assertEqual([[f["kind"] for f in step.expected_fills] for step in steps[2:]], [[], ["account"]])

    def test_a_paper_run(self):
        """One order, listed on each row under one id, and filled under it."""
        from weir.run import CsvBars, Runner, replay
        s, df = waits(AccountRules(calendar="24/7", daily_loss=DailyLoss(1000)))
        with tempfile.TemporaryDirectory() as d:
            run = os.path.join(d, "run")
            quiet(lambda: Runner(s, bars=CsvBars(df.reset_index(names="t")), run_dir=run).until_end())
            quiet(replay, run, s)
            rows = []
            for path in sorted(glob.glob(os.path.join(run, "**", "steps", "*.csv"), recursive=True)):
                with open(path) as f:
                    rows += list(csv.DictReader(x for x in f if not x.startswith("#")))
        orders = [r["id"] for r in rows if (r["kind"], r["reason"], r["type"]) == ("order", "account", "market")]
        fill, = [r["id"] for r in rows if (r["kind"], r["reason"]) == ("fill", "account")]
        self.assertEqual(len(orders), 4)
        self.assertEqual({x.rsplit(".", 1)[0] for x in orders}, {fill.rsplit(".", 1)[0]})
        self.assertEqual(orders[-1], fill)


class WhatTheReadmeSays(unittest.TestCase):
    """README, "When live orders can differ from the backtest"."""

    def test_the_limits_price_for_a_new_trade(self):
        """A new trade can hit an account limit on the bar it fills. No stop is listed for it, and
        ``evaluation["level"]`` is empty, but the price follows from the step before: the fill's price, less what the
        account can lose from there per point."""
        from test_flat_by_missing_rows import random_case
        from test_flat_by_missing_rows import program as gap
        seen = after_the_day = 0
        for seed in range(150):
            sp, s, df = random_case(seed)
            daily, dd = sp["daily"], sp["dd"]
            if not (daily or dd):
                continue
            s = gap(s.account_rules, "ignore", n=sp["n"], costs=Costs(commission_per_unit=0.5, slippage=0.25))
            live, before = s.live(engine=ENGINES[seed % len(ENGINES)]), None
            for i, (t, r) in enumerate(zip(df.index, df.to_dict("records"))):
                step = quiet(live.update, **r, _t=t)
                if [f["kind"] for f in step.expected_fills] == ["entry", "account"]:
                    e, said = step.expected_fills[0], before.evaluation
                    self.assertTrue(math.isnan(said["level"]), (seed, i))
                    self.assertFalse([x for x in before.intents if x["reason"] == "account"])
                    cash = before.values["cash"]
                    new_day = step.evaluation["day"] != said["day"]
                    floor = (cash - daily if new_day else said["daily_floor"]) if daily else -math.inf
                    limit_ = max(floor, said["dd_threshold"] if dd else -math.inf)
                    side = math.copysign(1.0, e["qty"])
                    room = cash - 0.5 * abs(e["qty"]) - limit_
                    price = e["price"] - side * room / (abs(e["qty"]) * 2.0)
                    # filled there, or at the open when the open is already past it; less the slippage
                    first = min(price, r["open"]) if side > 0 else max(price, r["open"])
                    self.assertAlmostEqual(step.expected_fills[1]["price"], first - side * 0.25, 6, (seed, i))
                    seen, after_the_day = seen + 1, after_the_day + new_day
                before = step
        self.assertGreater(seen, 30)
        self.assertGreater(after_the_day, 2)

    def test_an_entry_listed_over_rows_without_prices_and_refused(self):
        """Rows without prices run into a new day: an entry is listed for it. The next row with prices comes in the new
        day's flat-by window, or the old day has just passed the evaluation: it is refused."""
        from test_flat_by_missing_rows import NY, day
        from test_flat_by_missing_rows import frame as gap_frame
        from test_flat_by_missing_rows import program as gap
        times = day("2024-03-08", last="14:30").append(day("2024-03-11"))
        for target, blank, flat_by, state in ((None, range(11, 23), "15:30", 1.0), (10, range(11, 13), None, 4.0)):
            p = np.arange(100.0, 100.0 + len(times))
            p[list(blank)] = nan
            df = gap_frame(times, p, sig={2: 1, 10: 1}, ex=[8])
            s = gap(AccountRules(calendar=NY, flat_by=flat_by, target=target, max_contracts=9))
            steps = []
            live = s.live(engine=ENGINES[-1])
            for t, r in zip(df.index, df.to_dict("records")):
                steps.append(quiet(live.update, **r, _t=t))
            last = blank[-1]
            self.assertEqual([x["reason"] for x in steps[last].intents], ["entry"])
            self.assertEqual(steps[last + 1].expected_fills, [])
            self.assertEqual(steps[last + 1].values["eval_state"], state)


# --- every waiting market order ------------------------------------------------------------------------------------
FEATURES = ("plain", "capacity", "margin", "borrow", "rules", "rules and borrow", "session close")


def drawn(seed):
    r = np.random.default_rng(seed)
    pick = lambda xs: xs[int(r.integers(len(xs)))]  # noqa: E731
    feature, kind = FEATURES[seed % len(FEATURES)], pick(["market", "market", "limit", "stop"])
    policy = pick(["ignore", "reverse"]) if kind == "market" else "ignore"
    kw = {"size": units(50) if feature == "capacity" else contracts(2, point_value=2.0)}
    if feature == "capacity":
        kw["capacity"] = Capacity(0.1)
    if feature == "margin":
        kw["margin"] = Margin(0.9, 0.6, 0.5)
    if "borrow" in feature:
        kw["borrow_pct"] = 20_000.0
    if "rules" in feature:
        kw["account_rules"] = AccountRules(
            calendar="24/7", daily_loss=DailyLoss(80, fails=bool(r.random() < 0.3)) if r.random() < 0.7 else None,
            max_drawdown=MaxDrawdown(400, trail=pick(["none", "eod", "intraday"])), max_trades_per_day=pick([None, 3]),
            flat_by=pick([None, "21:30"]), target=pick([None, 100]), on_pass="continue")

    def fn(t: Time, open: Price, high: Price, low: Price, close: Price, volume: Volume, sig: Ratio, ex: Bool) -> Orders:
        how = {}
        if kind != "market":
            up = where(sig > 0.0, close + 3.0, close - 3.0)
            how["entry_type"] = stop(up) if kind == "stop" else limit(where(sig > 0.0, close - 3.0, close + 3.0))
        if feature == "session close":
            how["exit_on_close"] = session_close(t, "16:00", "UTC", bar="1h")
        if feature != "plain":
            how.update(stop=from_entry(-0.01), target=from_entry(0.01))
        return Orders(entry=sig, exit=ex, when_in_position=policy, **how)
    s = Strategy(fn, "scan", capital=20_000.0, bar="1h", **kw)
    T = 150
    c = 1_000.0 + np.cumsum(np.round(r.normal(0.0, 4.0, T)))
    o = np.r_[c[0], c[:-1]] + np.round(r.normal(0.0, 2.0, T))
    t = pd.date_range("2024-01-02", periods=T, freq="1h", tz="UTC")
    df = pd.DataFrame({"t": t, "open": o, "high": np.maximum(o, c) + r.integers(0, 5, T),
                       "low": np.minimum(o, c) - r.integers(0, 5, T), "close": c,
                       "volume": r.choice([0.0, 100.0, 400.0, 1000.0], T),
                       "sig": np.where(r.random(T) < 0.5, np.where(r.random(T) < 0.5, 1.0, -1.0), 0.0),
                       "ex": r.random(T) < 0.15}, index=t)
    blank = np.zeros(T, dtype=bool)
    for i in np.flatnonzero(r.random(T) < 0.12):
        blank[max(i, 2):i + int(r.integers(1, 4))] = True
    df.loc[blank, ["open", "high", "low", "close"]] = nan
    return s, df, blank


FILLS = {"entry": ("entry", "reverse", "account"), "exit": ("exit", "rest"), "account": ("account",),
         "flat_time": ("flat_time",)}


class Scan(unittest.TestCase):
    def test_what_is_listed_is_what_fills(self):
        seen = dict.fromkeys(FILLS, 0)
        for seed in range(420):
            s, df, blank = drawn(seed)
            live, before = s.live(engine=ENGINES[seed % len(ENGINES)]), None
            for i, r in enumerate(df.to_dict("records")):
                if seed % 5 == 0 and i and blank[i - 1]:
                    live = load_state(s, live.state_bytes(), engine=ENGINES[i % len(ENGINES)])
                step = quiet(live.update, **r)
                if i and blank[i - 1] and not blank[i]:
                    listed = [x for x in before.intents if x["type"] == "market"]
                    fills = [f["kind"] for f in step.expected_fills]
                    if not listed:  # then nothing that only a market order could do
                        self.assertFalse(set(fills[:1]) & {"exit", "reverse", "rest"}, (seed, i, fills))
                        self.assertEqual(step.values.get("flat_gap", 0.0) if step.evaluation else 0.0, 0.0, (seed, i))
                    elif listed[0].get("max_qty") != 0.0:  # with capacity: no volume to fill against
                        why = listed[0]["reason"]
                        self.assertIn(fills[0] if fills else None, FILLS[why], (seed, i, why, fills))
                        seen[why] += 1
                before = step
        self.assertGreater(min(seen.values()), 5, seen)


class Portfolios(unittest.TestCase):
    def test_what_is_listed_is_what_fills(self):
        """A portfolio's order is for the next row only: on a row without prices it is missed, in the backtest too, and
        isn't listed again before the next rebalance."""
        names, missed = ["A", "B", "C"], 0
        for seed in range(24):
            r = np.random.default_rng(seed)

            @portfolio(capital=10_000.0)
            def p(open: Price, high: Price, low: Price, close: Price, w: Ratio, go: Bool) -> Weights:
                return Weights(w, rebalance=go)
            live, last, before = p.live(universe=names, engine=ENGINES[seed % len(ENGINES)]), dict.fromkeys(names, 100.0), {}
            for t in pd.date_range("2024-01-01", periods=60, freq="D", tz="UTC"):
                rows, go = {}, bool(r.random() < 0.3)
                for n in names:
                    o = last[n] * (1 + r.normal(0.0, 0.01))
                    c = last[n] = o * (1 + r.normal(0.0, 0.01))
                    x = [nan] * 4 if r.random() < 0.25 else [o, max(o, c), min(o, c), c]
                    rows[n] = dict(zip(("open", "high", "low", "close"), x), w=float(r.choice([0.0, 0.3, 0.2])), go=go)
                step = quiet(live.update, t, rows)
                for n in names:
                    blank = math.isnan(rows[n]["open"])
                    self.assertEqual(n in step.expected_fills, n in before and not blank, (seed, t, n))
                    missed += n in before and blank
                before = step.intents
        self.assertGreater(missed, 20)


if __name__ == "__main__":
    unittest.main()
