"""The order of the fills on a bar where an account rule closes a position at the open and an entry fills after it.

A cost charged at a close (borrow, funding) can break the daily loss there. The position is closed at the next open
(reason ``account``), and an entry asked for at that same close can fill on that bar too, in either direction, at the
open or inside the bar. The exit came first. The trade table took it for the new position's, so it listed one trade that
never happened instead of two; the cash was right.

It is the only such case without a futures roll (``test_trades_at_rolls.py``): on any other bar with an entry, a
position held before it is closed by an exit with a reason of its own (``reverse``), and an exit by a level, at a
close or by a rule belongs to the new position.

The reports: ``res.trades``, ``open_trade``, ``carried_in``, ``stats()``, ``costs()``, ``excursions()``, sweeps, a live
strategy's ``expected_fills`` and a paper run's files. The random runs check them against the cash, which the engines book.
"""

import csv
import glob
import math
import os
import sys
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from lost_ids import besides_ids  # noqa: E402
from weir import (Bool, Calendar, Costs, Orders, Price, Ratio, contracts, from_entry, limit, load_state, orders,  # noqa: E402
                  stop as stop_entry, where)
from weir.account_rules import AccountRules, DailyLoss  # noqa: E402
from weir.orders import Strategy  # noqa: E402

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
nan = math.nan
TRADE = ["entry_bar", "exit_bar", "side", "entry_price", "exit_price", "reason"]


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def program(kind="market", policy="reverse", rules=None, stop=None, fill_bar=False, costs=None, n=10.0, borrow=100.0):
    """``sig`` asks for an entry (+1 or -1): at the market, or at the limit or stop ``lvl``."""
    def fn(open: Price, high: Price, low: Price, close: Price, sig: Ratio, ex: Bool, lvl: Price) -> Orders:
        how = {} if kind == "market" else {"entry_type": (limit if kind == "limit" else stop_entry)(lvl)}
        return Orders(entry=sig, exit=ex, when_in_position=policy, stop=None if stop is None else from_entry(-stop),
                      exits_on_fill_bar=fill_bar, **how)
    return Strategy(fn, "acc", size=contracts(n, point_value=2.0), capital=50_000.0, bar="1h", borrow_pct=borrow,
                    costs=costs or Costs(), account_rules=rules or AccountRules(calendar="24/7", daily_loss=DailyLoss(1000)))


def frame(rows, start="2024-01-02 22:00"):
    """(open, high, low, close, sig, ex, lvl) per hour."""
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "sig", "ex", "lvl"], dtype=float,
                      index=pd.date_range(start, periods=len(rows), freq="1h", tz="UTC"))
    return df.astype({"ex": bool})


def bar(o, h=None, l=None, c=None, sig=0.0, ex=False, lvl=nan):
    c = o if c is None else c
    return (o, max(o, c) if h is None else h, min(o, c) if l is None else l, c, sig, ex, lvl)


def breach(sig, lvl=nan, after=()):
    """Short ten at 18,000 on the day's last bar. It closes at 18,048.25 (-965), and an hour's borrow (41.18) breaks
    the 1,000 limit there. The next row is the next day's first."""
    return frame([bar(18000, sig=-1, lvl=18000), bar(18000, 18048.25, 18000, 18048.25, sig=sig, lvl=lvl), *after])


def live_run(s, df, restore=False):
    live, steps = s.live(engine=ENGINES[-1]), []
    for i, (t, r) in enumerate(zip(df.index, df.to_dict("records"))):
        if restore:
            live = load_state(s, live.state_bytes(), engine=ENGINES[i % len(ENGINES)])
        steps.append(quiet(live.update, **r, _t=t))
    return steps


def kinds(step):
    return [f["kind"] for f in step.expected_fills]


class Hand(unittest.TestCase):
    def check(self, s, df, trades, fills, bar_=2):
        for e in ENGINES:
            res = quiet(s.backtest, df, engine=e)
            self.assertEqual(res.trades[TRADE].values.tolist(), trades)
            total = res.trades["pnl"].sum()
            self.assertAlmostEqual(total, res.bars["cash"].iloc[-1] - 50_000.0, 6)
        for restore in (False, True):
            self.assertEqual(kinds(live_run(s, df, restore)[bar_]), fills)
        return res

    END = (bar(18060, ex=True), bar(18060))

    def test_a_reversal(self):
        df = breach(1, after=(bar(18048.25), *self.END))
        res = self.check(program(), df, [[1, 2, -1, 18000.0, 18048.25, "account"], [2, 4, 1, 18048.25, 18060.0, "exit"]],
                         ["account", "entry"])
        self.assertAlmostEqual(res.trades["pnl"].iloc[0], -965.0 - 41.177846, 5)
        self.assertEqual(res.trades["pnl"].iloc[1], 235.0)
        s = quiet(res.stats)
        self.assertEqual((s["trades"], s["win_rate_pct"]), (2, 50.0))
        x = res.excursions(df)
        self.assertEqual((x["mae"].tolist(), x["mfe"].tolist()), ([18048.25, 18048.25], [18000.0, 18060.0]))

    def test_the_new_position_still_open(self):
        for e in ENGINES:
            res = quiet(program().backtest, breach(1, after=(bar(18048.25), bar(18050))), engine=e)
            self.assertEqual(res.trades[TRADE].values.tolist(), [[1, 2, -1, 18000.0, 18048.25, "account"]])
            self.assertEqual((res.open_trade["entry_bar"], res.open_trade["side"]), (2, 1))

    def test_a_resting_entry_in_the_same_direction(self):
        """A limit fills inside the bar, after the close at its open: another short."""
        s = program("limit", "ignore")
        df = breach(-1, 18060.0, after=(bar(18048.25, 18070, 18048.25, 18050), *self.END))
        self.check(s, df, [[1, 2, -1, 18000.0, 18048.25, "account"], [2, 4, -1, 18060.0, 18060.0, "exit"]],
                   ["account", "entry"])

    def test_the_new_position_closes_on_the_same_bar(self):
        """With "reverse" the second exit has its own columns. With one exit slot no column shows it: the trade has the
        P&L the cash shows, no exit price and the reason ``unknown``, as at a futures roll."""
        day = bar(18048.25, 18070, 17900, 17950)
        s = program(stop=0.003, fill_bar=True)
        self.check(s, breach(1, after=(day, *self.END)), [[1, 2, -1, 18000.0, 18048.25, "account"],
                                                       [2, 2, 1, 18048.25, 17998.25, "account"]],
                   ["account", "entry", "account"])
        s = program("limit", "ignore", stop=0.003, fill_bar=True, costs=Costs(commission_per_unit=1.0))
        df = breach(1, 18000.0, after=(day, *self.END))
        for e in ENGINES:
            res = quiet(s.backtest, df, engine=e)
            self.assertEqual(res.trades["reason"].tolist(), ["account", "unknown"])
            self.assertTrue(math.isnan(res.trades["exit_price"].iloc[1]))
            self.assertAlmostEqual(res.trades["pnl"].sum(), res.bars["cash"].iloc[-1] - 50_000.0, 6)
            x, c = res.excursions(df), res.costs()
            self.assertEqual(x["mae"].isna().tolist(), [False, True])
            self.assertEqual(c["total"].iloc[0], 20.0)
            self.assertTrue(math.isnan(c["total"].iloc[1]))
        for restore in (False, True):
            self.assertEqual(kinds(live_run(s, df, restore)[2]), ["account", "entry", "unknown"])

    def test_an_account_close_of_the_new_position_stays_after_its_entry(self):
        """Flat before the bar: the rule closes the position that bar's entry opened."""
        rows = [bar(18000, sig=1), bar(18000, 18000, 17900, 17900), bar(17900), bar(17900)]
        self.check(program(), frame(rows, "2024-01-02 10:00"), [[1, 1, 1, 18000.0, 17950.0, "account"]],
                   ["entry", "account"], 1)

    def test_a_second_warmup(self):
        """The position begins before the part: it is in ``carried_in``, and the new one is a trade."""
        df = breach(1, after=(bar(18048.25), *self.END))
        for k in (1, 2):
            live = program().live(engine=ENGINES[-1])
            quiet(live.warmup, df.iloc[:k])
            res = quiet(live.warmup, df.iloc[k:])
            self.assertEqual(res.trades["reason"].tolist(), ["exit"] if k == 2 else ["account", "exit"])
            if k == 2:
                c = res.carried_in
                self.assertEqual((c["exit_bar"].tolist(), c["exit_price"].tolist(), c["reason"].tolist()),
                                 ([0], [18048.25], ["account"]))


class LateReversal(unittest.TestCase):
    """With ``flat_by``, a reversal over missing rows closes a late position itself and marks the bar in ``flat_gap``.
    If the new position is flattened at that bar's close, that flatten is not the one at the open."""

    def test_the_close_is_a_close(self):
        ny = Calendar.session("America/New_York", "09:30", "16:00", start="2024-01-01", end="2024-12-31")
        s = program(rules=AccountRules(calendar=ny, flat_by="15:30"), borrow=None)
        s = Strategy(s.fn, "late", size=contracts(1), capital=50_000.0, bar="30min", account_rules=s.account_rules)
        t = pd.DatetimeIndex(["2024-03-08 10:00", "2024-03-08 10:30", "2024-03-08 11:00", "2024-03-11 15:00",
                              "2024-03-11 15:30"], tz="America/New_York")
        df = frame([bar(100, sig=1), bar(100), bar(100, sig=-1), bar(110, 120, 105, 115), bar(115)]).set_axis(t)
        for e in ENGINES:
            res = quiet(s.backtest, df, engine=e)
            self.assertEqual(res.trades[TRADE].values.tolist(), [[1, 3, 1, 100.0, 110.0, "reverse"],
                                                                [3, 3, -1, 110.0, 115.0, "flat_time"]])
            self.assertEqual(res.bars["flat_gap"].iat[3], 1.0)
            x = res.excursions(df)
            self.assertEqual((x["mae"].iloc[1], x["mfe"].iloc[1]), (120.0, 105.0))
        step = live_run(s, df)[3]
        self.assertEqual(kinds(step), ["reverse", "entry", "flat_time"])
        self.assertEqual(besides_ids(step.on_close), [{"type": "market_on_close", "reason": "flat_time"}])
        fills = paper(self, s, df)[0]
        self.assertEqual([f["order_type"] for f in fills], ["market", "market", "market", "moc"])


def paper(test, s, df):
    """A paper run's fills and trades; its replay must agree."""
    from weir.run import CsvBars, Runner, replay
    with tempfile.TemporaryDirectory() as d:
        data = df.reset_index(names="t")
        run = os.path.join(d, "run")
        quiet(lambda: Runner(s, bars=CsvBars(data), run_dir=run).until_end())
        quiet(replay, run, s)  # raises where they differ
        out = []
        for name in ("fills", "trades"):
            path, = glob.glob(os.path.join(run, "**", f"{name}.csv"), recursive=True)
            with open(path) as f:
                out.append(list(csv.DictReader(line for line in f if not line.startswith("#"))))
        return out


# --- random runs ---------------------------------------------------------------------------------------------------
def drawn(seed):
    """Short days (six-hour sessions) with a high borrow rate and a tight daily loss: many breaches at a close, and
    entries of every type asked for there."""
    rng = np.random.default_rng(4_000 + seed)
    kind = ("market", "limit", "stop")[seed % 3]
    cal = Calendar.session("UTC", "08:00", "14:00", start="2024-01-01", end="2024-12-31")
    rules = AccountRules(calendar=cal, daily_loss=DailyLoss(float(rng.choice([60, 150]))))
    s = program(kind, "reverse" if kind == "market" and seed % 2 else "ignore", rules, n=float(rng.integers(1, 4)),
                stop=[None, 0.001, 0.0004][int(rng.integers(0, 3))], fill_bar=bool(rng.random() < 0.7), borrow=60_000.0,
                costs=Costs(commission_per_unit=0.5, slippage=0.25) if seed % 4 else Costs())
    t = [d + pd.Timedelta(hours=h) for d in pd.bdate_range("2024-03-01", periods=40, tz="UTC") for h in range(8, 14)]
    T = len(t)
    c = 5_000.0 + np.cumsum(np.round(rng.normal(0.0, 6.0, T)))
    o = np.r_[c[0], c[:-1]] + np.round(rng.normal(0.0, 4.0, T))
    h, lo = np.maximum(o, c) + rng.integers(0, 12, T), np.minimum(o, c) - rng.integers(0, 12, T)
    sig = np.where(rng.random(T) < 0.6, np.where(rng.random(T) < 0.4, 1.0, -1.0), 0.0)
    away = {"market": 0.0, "limit": -2.0, "stop": 2.0}[kind]
    df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "sig": sig, "ex": rng.random(T) < 0.05,
                       "lvl": c + away * sig}, index=pd.DatetimeIndex(t))
    return s, df


class Random(unittest.TestCase):
    def test_every_report_has_the_trades_the_cash_shows(self):
        swapped = unknown = 0
        for seed in range(60):
            s, df = drawn(seed)
            res = quiet(s.backtest, df, engine=ENGINES[seed % len(ENGINES)])
            b, tr = res.bars, res.trades
            with self.subTest(seed=seed):
                # each entry is a trade, and at every close without a position the trades' results are the account's
                last = [] if res.open_trade is None else [res.open_trade["entry_bar"]]
                self.assertEqual(tr["entry_bar"].tolist() + last, np.flatnonzero(b["entry_price"].notna()).tolist())
                self.assertTrue((tr["entry_bar"].to_numpy()[1:] >= tr["exit_bar"].to_numpy()[:-1]).all())
                booked = np.zeros(len(b))
                np.add.at(booked, tr["exit_bar"].to_numpy(), tr["pnl"].to_numpy())
                flat = b["position"].to_numpy() == 0.0
                np.testing.assert_allclose(b["cash"].to_numpy()[flat], (50_000.0 + np.cumsum(booked))[flat], atol=1e-6)
                # the other reports
                row = quiet(weir.sweep, lambda k, s=s: s, df, grid={"k": [1]}, workers=1).table.iloc[0]
                stats = quiet(res.stats)
                for name in ("trades", "win_rate_pct", "profit_factor"):
                    np.testing.assert_equal(row[name], stats[name])
                costs = res.costs()
                self.assertEqual(costs[~costs["open"]][["entry_bar", "exit_bar"]].values.tolist(),
                                 tr[["entry_bar", "exit_bar"]].values.tolist())
                blank = (tr["reason"] == "unknown").to_numpy()
                self.assertEqual(costs["total"].isna().tolist()[:len(tr)], blank.tolist())
                x = res.excursions(df)
                self.assertEqual(x["mae"].isna().tolist(), blank.tolist())
                for restore in (False, True)[:1 + (seed % 6 == 0)]:
                    got, held = [], None
                    for t, step in enumerate(live_run(s, df, restore)):
                        for f in step.expected_fills:
                            if f["kind"] == "entry":
                                self.assertIsNone(held)
                                held = (t, f["price"])
                            else:
                                got.append([held[0], t, held[1], f["kind"]])
                                held = None
                    self.assertEqual(got, tr[["entry_bar", "exit_bar", "entry_price", "reason"]].values.tolist())
            swapped += len(set(tr["exit_bar"][(tr["reason"] == "account")]) & set(tr["entry_bar"]) - set(
                tr["entry_bar"][tr["entry_bar"] == tr["exit_bar"]]))
            unknown += int(blank.sum())
        self.assertGreater(min(swapped, unknown), 5, (swapped, unknown))

    def test_a_paper_runs_trades(self):
        """The runner keeps only the open trade's bars, and lists the backtest's trades to the bit."""
        unknown = 0
        for seed in range(40):
            s, df = drawn(seed)
            tr = quiet(s.backtest, df).trades
            with self.subTest(seed=seed):
                got = paper(self, s, df)[1]
                self.assertEqual([(g["reason"], float(g["pnl"])) for g in got], list(zip(tr["reason"], tr["pnl"])))
            unknown += int((tr["reason"] == "unknown").sum())
        self.assertGreater(unknown, 2)


class NothingElseChanges(unittest.TestCase):
    def test_only_with_account_rules_or_rolls(self):
        """The same columns without ``flat_gap`` take the code they took before."""
        cols = {k: np.array(v, dtype=float) for k, v in {
            "entry_price": [100, 110], "exit_price": [nan, 90], "exit_reason": [0, 8], "trade_pnl": [nan, -10],
            "cash": [100, 90], "position": [1, 1]}.items()}
        self.assertIsNone(orders.roll_fills(cols.get))
        self.assertEqual(orders.roll_fills({**cols, "flat_gap": np.zeros(2)}.get).first.tolist(), [False, True])


if __name__ == "__main__":
    unittest.main()
